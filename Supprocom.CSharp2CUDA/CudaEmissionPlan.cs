using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.Emission;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA;

internal sealed partial class CudaEmissionPlan
{
    public const int MaximumFixedLocalElementCount = 1024;

    internal const string ExternalAttributeName = "Supprocom.CSharp2CUDA.CudaExternalAttribute";
    internal const string ExternalDeviceAttributeName =
        "Supprocom.CSharp2CUDA.CudaExternalDeviceAttribute";
    internal const string InlineArrayStructAttributeName =
        "System.Runtime.CompilerServices.InlineArrayAttribute";
    internal const string ConstantAttributeName = "Supprocom.CSharp2CUDA.CudaConstantAttribute";
    internal const string ParameterAttributeName = "Supprocom.CSharp2CUDA.CudaParameterAttribute";
    internal const string InlineHintAttributeName = "Supprocom.CSharp2CUDA.CudaInlineHintAttribute";
    internal const string MethodImplAttributeName = "System.Runtime.CompilerServices.MethodImplAttribute";
    internal const string DeviceAttributeName = "Supprocom.CSharp2CUDA.CudaDeviceAttribute";
    internal const string GlobalAttributeName = "Supprocom.CSharp2CUDA.CudaGlobalAttribute";
    internal const string ReadOnlyAttributeName = "Supprocom.CSharp2CUDA.CudaReadOnlyAttribute";
    internal const string StructLayoutAttributeName =
        "System.Runtime.InteropServices.StructLayoutAttribute";
    internal const string FieldOffsetAttributeName =
        "System.Runtime.InteropServices.FieldOffsetAttribute";
    private static readonly HashSet<SyntaxKind> UnitModifiers =
    [
        SyntaxKind.InternalKeyword,
        SyntaxKind.PublicKeyword,
        SyntaxKind.StaticKeyword,
        SyntaxKind.UnsafeKeyword
    ];

    private static readonly HashSet<SyntaxKind> StructModifiers =
    [
        SyntaxKind.InternalKeyword,
        SyntaxKind.PrivateKeyword,
        SyntaxKind.PublicKeyword,
        SyntaxKind.ProtectedKeyword,
        SyntaxKind.ReadOnlyKeyword,
        SyntaxKind.UnsafeKeyword
    ];

    private static readonly HashSet<SyntaxKind> MethodModifiers =
    [
        SyntaxKind.InternalKeyword,
        SyntaxKind.PrivateKeyword,
        SyntaxKind.PublicKeyword,
        SyntaxKind.ProtectedKeyword,
        SyntaxKind.ReadOnlyKeyword,
        SyntaxKind.StaticKeyword,
        SyntaxKind.UnsafeKeyword
    ];

    private static readonly HashSet<SyntaxKind> FieldModifiers =
    [
        SyntaxKind.InternalKeyword,
        SyntaxKind.PrivateKeyword,
        SyntaxKind.PublicKeyword,
        SyntaxKind.ProtectedKeyword,
        SyntaxKind.ReadOnlyKeyword,
        SyntaxKind.FixedKeyword
    ];

    private static readonly HashSet<SyntaxKind> ConstantFieldModifiers =
    [
        SyntaxKind.InternalKeyword,
        SyntaxKind.PrivateKeyword,
        SyntaxKind.PublicKeyword,
        SyntaxKind.ProtectedKeyword,
        SyntaxKind.ReadOnlyKeyword,
        SyntaxKind.StaticKeyword
    ];

    [ThreadStatic]
    private static ImmutableArray<Diagnostic>.Builder? threadDiagnostics;
    [ThreadStatic]
    private static Dictionary<int, string>? threadUnsupportedTypeKeys;
    [ThreadStatic]
    private static HashSet<string>? threadReportedTypes;

    private static readonly AsyncLocal<bool> SuppressCallPlanSideEffectsLocal = new();
    private static int suppressCallPlanSideEffectsActiveCount;

    private static readonly CachedCallPlan NullCallPlan = new(null, CallPlanFlags.None, null, null);

    private static readonly string[] StructAllowedAttributes =
    [
        ExternalAttributeName,
        StructLayoutAttributeName,
        InlineArrayStructAttributeName,
        FunctionsAlignAttributeName
    ];

    private static readonly string[] FieldAllowedAttributes =
    [
        FieldOffsetAttributeName,
        FunctionsNoUniqueAddressAttributeName
    ];

    private static readonly string[] MethodAllowedAttributes =
    [
        ExternalAttributeName,
        ExternalDeviceAttributeName,
        DeviceAttributeName,
        GlobalAttributeName,
        InlineHintAttributeName,
        MethodImplAttributeName,
        LaunchBoundsAttributeName,
        MaxRegistersAttributeName,
        CudaFunctionQualifiers.ClusterDimsAttributeName,
        CudaFunctionQualifiers.CutileHintAttributeName,
        NvPureAttributeName,
        NvAbiAttributeName,
        MmaThroughputAttributeName,
        AsmAttributeName,
        "System.ObsoleteAttribute",
        "System.Diagnostics.CodeAnalysis.SuppressMessageAttribute"
    ];

    private static readonly string[] ParameterAllowedAttributes =
    [
        ReadOnlyAttributeName,
        RestrictAttributeName,
        AsmOperandAttributeName,
        FunctionsTemplateArgumentAttributeName
    ];

    private readonly CSharpCompilation compilation;
    private readonly IReadOnlyList<TypeDeclarationSyntax> topLevelStructs;
    private readonly CudaTranspilationOptions options;
    private readonly ImmutableArray<Diagnostic>.Builder diagnostics;
    private readonly CudaCompilationAnalysis? compilationAnalysis;
    private readonly CudaSymbolCatalog symbols;
    private readonly ConcurrentDictionary<string, byte> dotNetHelpers = new(StringComparer.Ordinal);
    private readonly Dictionary<ISymbol, string> identifierNames =
        new(SymbolEqualityComparer.Default);
    private readonly HashSet<string> usedIdentifierNames = new(StringComparer.Ordinal);
    private readonly Dictionary<IMethodSymbol, CudaFunctionPlan> functionPlans =
        new(SymbolEqualityComparer.Default);
    private readonly HashSet<IMethodSymbol> plannedFunctionDefinitions =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<INamedTypeSymbol, CudaStructPlan> structPlans =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IFieldSymbol, CudaFieldPlan> fieldPlans =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IPropertySymbol, CudaPropertyPlan> propertyPlans =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<SyntaxNode, ImmutableArray<CudaArrayHolder>> loopRows =
        new(SyntaxNodeReferenceComparer.Instance);
    private readonly HashSet<ISymbol> arrayHolders = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<SyntaxNode, CudaFixedLocalArrayPlan> fixedLocalArrays =
        new(SyntaxNodeReferenceComparer.Instance);
    private readonly Dictionary<IFieldSymbol, CudaConstantArrayPlan> constantArrayPlans =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IFieldSymbol, CudaParameterPlan> parameterPlans =
        new(SymbolEqualityComparer.Default);
    private readonly HashSet<IMethodSymbol> pureFunctions =
        new(SymbolEqualityComparer.Default);
    private readonly HashSet<IParameterSymbol> writableViewParameters =
        new(SymbolEqualityComparer.Default);
    private readonly HashSet<string> reportedTypes = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<SyntaxTree, SemanticModel> semanticModels = new();
    private readonly ConcurrentDictionary<(ITypeSymbol Type, bool DeepReadOnly), string> formattedTypes =
        new(FormattedTypeKeyComparer.Instance);
    private readonly ConcurrentDictionary<(ISymbol Symbol, string MetadataName), AttributeData?> attributeCache =
        new(SymbolStringKeyComparer.Instance);
    private readonly ConcurrentDictionary<IMethodSymbol, CachedCallPlan> externalCallPlanCache =
        new(SymbolEqualityComparer.Default);
    private readonly ConcurrentDictionary<IMethodSymbol, CudaCallPlan> plannedCallPlans =
        new(SymbolEqualityComparer.Default);
    private readonly ConcurrentDictionary<IMethodSymbol, bool> onlyReadsCache =
        new(SymbolEqualityComparer.Default);
    private readonly ConcurrentDictionary<IMethodSymbol, bool> canReturnAddressCache =
        new(SymbolEqualityComparer.Default);
    private readonly ConcurrentDictionary<ITypeSymbol, bool> canHoldAddressCache =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IMethodSymbol, ImmutableArray<CudaCallSite>> callSitesCache =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<INamedTypeSymbol, CudaStructPlan> structPlansByDefinition =
        new(SymbolEqualityComparer.Default);
    private HashSet<string>? overloadedFunctionNames;
    private HashSet<INamedTypeSymbol>? kernelAbiTypes;
    private CudaLayoutEngine? layoutEngine;
    private bool structPlansByDefinitionDirty;
    private bool plannedCallPlansReady;
    private bool hasTileFunctions;
    private bool hasPlainExternalFunctions;
    private bool hasClosureFunctions;

    private CudaEmissionPlan(
        CSharpCompilation compilation,
        IReadOnlyList<ClassDeclarationSyntax> units,
        IReadOnlyList<TypeDeclarationSyntax> topLevelStructs,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics,
        CudaCompilationAnalysis? compilationAnalysis = null)
    {
        this.compilation = compilation;
        this.topLevelStructs = topLevelStructs;
        this.options = options;
        this.diagnostics = diagnostics;
        this.compilationAnalysis = compilationAnalysis;
        symbols = new CudaSymbolCatalog(compilation);
        var unitPlans = ImmutableArray.CreateBuilder<CudaUnitPlan>(units.Count);
        for (var index = 0; index < units.Count; index++)
        {
            var unit = units[index];
            unitPlans.Add(new CudaUnitPlan(unit, GetSemanticModel(unit)));
        }
        Units = unitPlans.MoveToImmutable();
    }

    public CudaCompilationAnalysis? CompilationAnalysis => compilationAnalysis;

    public ImmutableArray<CudaUnitPlan> Units { get; }

    public ImmutableArray<CudaStructPlan> Structs { get; private set; } = [];

    public ImmutableArray<CudaFunctionPlan> Functions { get; private set; } = [];

    public ImmutableArray<CudaConstantArrayPlan> ConstantArrays { get; private set; } = [];

    public ImmutableArray<CudaParameterPlan> Parameters { get; private set; } = [];

    public bool TryGetParameter(IFieldSymbol field, out CudaParameterPlan parameter) =>
        parameterPlans.TryGetValue(field, out parameter!);

    public bool UsesVolatileMappedMemory { get; }

    private volatile bool usesGlobalTimer;
    private volatile bool usesHalfHeader;
    private volatile bool usesBFloat16Header;
    private volatile bool usesCudaAtomicHeader;
    private volatile bool usesTileHeader;

    public bool UsesGlobalTimer
    {
        get => usesGlobalTimer;
        private set => usesGlobalTimer = value;
    }

    public bool UsesHalfHeader
    {
        get => usesHalfHeader;
        private set => usesHalfHeader = value;
    }

    public bool UsesBFloat16Header
    {
        get => usesBFloat16Header;
        private set => usesBFloat16Header = value;
    }

    public bool UsesCudaAtomicHeader
    {
        get => usesCudaAtomicHeader;
        private set => usesCudaAtomicHeader = value;
    }

    public bool UsesTileHeader
    {
        get => usesTileHeader;
        private set => usesTileHeader = value;
    }

    private readonly ConcurrentDictionary<string, byte> systemHeaders = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, byte> floatFtzHelpers = new(StringComparer.Ordinal);

    public IEnumerable<string> SystemHeaders
    {
        get
        {
            if (systemHeaders.IsEmpty)
                return [];
            return systemHeaders.Keys.OrderBy(static header => header, StringComparer.Ordinal);
        }
    }

    public ICollection<string> FloatFtzHelpers => floatFtzHelpers.Keys;

    private volatile bool usesAtomics;
    private volatile bool usesReadOnly;
    private volatile bool usesPointerComparison;

    public void RequireAtomics() => usesAtomics = true;

    public void RequirePointerComparison() => usesPointerComparison = true;

    public void RequireHalfHeader() => usesHalfHeader = true;

    public void RequireBFloat16Header() => usesBFloat16Header = true;

    public void RequireCudaAtomicHeader() => usesCudaAtomicHeader = true;

    public void RequireTileHeader() => usesTileHeader = true;

    public void RequireSystemHeader(string header) => systemHeaders.TryAdd(header, 0);

    private void AddDiagnostic(Diagnostic diagnostic)
    {
        if (threadDiagnostics is { } sink)
            sink.Add(diagnostic);
        else
            diagnostics.Add(diagnostic);
    }

    public void RecordFloatFtzHelpers(CudaFloatFtzPlan plan) =>
        CudaFloatFtzMetadata.CollectHelperDependencies(
            plan,
            helperKey => floatFtzHelpers.TryAdd(helperKey, 0));

    public void RecordFunctionsTypeHeaders(ITypeSymbol? type)
    {
        if (type is null)
            return;
        while (type is IPointerTypeSymbol pointer)
            type = pointer.PointedAtType;
        if (CudaFunctionsMetadata.IsAtomicRefType(type))
        {
            UsesCudaAtomicHeader = true;
            if (type is INamedTypeSymbol { TypeArguments: [var element] })
                RecordFunctionsTypeHeaders(element);
            return;
        }
        if (CudaFunctionsMetadata.IsBarrierType(type))
        {
            RequireSystemHeader("<cuda/barrier>");
            return;
        }
        if (CudaFunctionsMetadata.IsPipelineSharedStateType(type))
        {
            RequireSystemHeader("<cuda/pipeline>");
            return;
        }
        if (CudaFunctionsMetadata.IsTilePtrType(type) || CudaFunctionsMetadata.IsSystemMemoryType(type))
        {
            UsesTileHeader = true;
            if (type is INamedTypeSymbol { TypeArguments: [var element] })
                RecordFunctionsTypeHeaders(element);
            return;
        }
        if (CudaFunctionsMetadata.TryGetBuiltInTypeName(type, out var name))
        {
            CudaFunctionsMetadata.CollectHeadersForTypeName(name, this);
            if (type is INamedTypeSymbol { IsGenericType: true } generic)
            {
                foreach (var arg in generic.TypeArguments)
                    RecordFunctionsTypeHeaders(arg);
            }
        }
    }

    private string? TryFormatFunctionsType(ITypeSymbol type, Location location, ref bool errorOccurred)
    {
        if (CudaFunctionsMetadata.IsAtomicRefType(type))
        {
            UsesCudaAtomicHeader = true;
            var element = FormatTypeInternal(((INamedTypeSymbol)type).TypeArguments[0], false, location, ref errorOccurred);
            return $"cuda::atomic_ref<{element}>";
        }
        if (CudaFunctionsMetadata.IsBarrierType(type))
        {
            RequireSystemHeader("<cuda/barrier>");
            return "cuda::barrier<cuda::thread_scope_block>";
        }
        if (CudaFunctionsMetadata.IsPipelineSharedStateType(type))
        {
            RequireSystemHeader("<cuda/pipeline>");
            return "cuda::pipeline_shared_state<cuda::thread_scope_block, 1>";
        }
        if (CudaFunctionsMetadata.IsTilePtrType(type) || CudaFunctionsMetadata.IsSystemMemoryType(type))
        {
            UsesTileHeader = true;
            var element = FormatTypeInternal(((INamedTypeSymbol)type).TypeArguments[0], false, location, ref errorOccurred);
            return $"{element}*";
        }
        if (CudaFunctionsMetadata.TryGetBuiltInTypeName(type, out var functionsTypeName))
        {
            if (functionsTypeName is "cuda::binary_semaphore" or "cuda::counting_semaphore" or "cuda::aligned_size_t")
            {
                errorOccurred = true;
                AddDiagnostic(Diagnostic.Create(
                    CudaDiagnostics.InvalidTemplateArgument,
                    location,
                    functionsTypeName));
                return "csharp2cuda_invalid";
            }
            CudaFunctionsMetadata.CollectHeadersForTypeName(functionsTypeName, this);
            if (type is INamedTypeSymbol { IsGenericType: true } generic)
            {
                var typeArguments = generic.TypeArguments;
                var args = new string[typeArguments.Length];
                var index = 0;
                foreach (var typeArgument in typeArguments)
                    args[index++] = FormatTypeInternal(typeArgument, false, location, ref errorOccurred);
                return $"{functionsTypeName}<{string.Join(", ", args)}>";
            }
            return functionsTypeName;
        }
        return null;
    }

    public bool UsesDotNetHelper(string name) => dotNetHelpers.ContainsKey(name);

    public static CudaEmissionPlan Create(
        CSharpCompilation compilation,
        IReadOnlyList<ClassDeclarationSyntax> units,
        IReadOnlyList<TypeDeclarationSyntax> topLevelStructs,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics,
        CudaCompilationAnalysis? compilationAnalysis = null)
    {
        var plan = new CudaEmissionPlan(
            compilation,
            units,
            topLevelStructs,
            options,
            diagnostics,
            compilationAnalysis);
        plan.Build();
        return plan;
    }

    // One model for each file: a model keeps what it has bound, a new one binds the whole member again.
    public SemanticModel GetSemanticModel(SyntaxNode node) =>
        GetSemanticModel(node.SyntaxTree);

    public SemanticModel GetSemanticModel(SyntaxTree tree) =>
        compilationAnalysis is not null
            ? compilationAnalysis.GetSemanticModel(tree)
            : semanticModels.GetOrAdd(
                tree,
                static (syntaxTree, targetCompilation) =>
                    targetCompilation.GetSemanticModel(syntaxTree, ignoreAccessibility: true),
                compilation);

    public string GetIdentifier(ISymbol symbol) =>
        identifierNames.TryGetValue(symbol, out var name) ? name : symbol.Name;

    public bool TryGetIdentifier(ISymbol? symbol, out string name)
    {
        if (symbol is not null && identifierNames.TryGetValue(symbol, out name!))
            return true;
        name = string.Empty;
        return false;
    }

    public bool TryGetFunction(IMethodSymbol method, out CudaFunctionPlan function) =>
        functionPlans.TryGetValue(NormalizeMethod(method), out function!);

    private static bool HasTypeParameters(CudaFunctionPlan function) =>
        !function.DefinitionSymbol.TypeParameters.IsEmpty ||
        !function.DefinitionSymbol.ContainingType.TypeParameters.IsEmpty;

    public IMethodSymbol ResolveMethod(IMethodSymbol method, CudaFunctionPlan caller)
    {
        method = NormalizeMethod(method);
        if (!method.IsGenericMethod)
            return method;
        if (!method.ContainingType.IsGenericType && !HasTypeParameters(caller))
            return method;

        var typeArguments = method.TypeArguments;
        var arguments = new ITypeSymbol[typeArguments.Length];
        var hasTypeParameter = false;
        var index = 0;
        foreach (var typeArgument in typeArguments)
        {
            var substituted = SubstituteType(typeArgument, caller);
            arguments[index++] = substituted;
            if (substituted.TypeKind == TypeKind.TypeParameter)
                hasTypeParameter = true;
        }
        return hasTypeParameter ? method : method.OriginalDefinition.Construct(arguments);
    }

    // A call through a constraint, x.Bump() or T.F() with T a type parameter, is a call of the implementing type's own method.
    public IMethodSymbol InvokedMethod(IInvocationOperation invocation, CudaFunctionPlan caller)
    {
        var member = invocation.TargetMethod;
        if (member.ContainingType.TypeKind != TypeKind.Interface)
            return member;
        if (!member.IsStatic)
        {
            var receiver = invocation.Instance;
            while (receiver is IConversionOperation conversion)
                receiver = conversion.Operand;
            return receiver?.Type is ITypeParameterSymbol parameter &&
                SubstituteType(parameter, caller) is INamedTypeSymbol { TypeKind: TypeKind.Struct } structure &&
                structure.FindImplementationForInterfaceMember(member) is IMethodSymbol
                {
                    ContainingType.TypeKind: TypeKind.Struct
                } implementation
                    ? implementation
                    : member;
        }
        var targetType = invocation.ConstrainedToType ??
            (invocation.Syntax is InvocationExpressionSyntax { Expression: MemberAccessExpressionSyntax access }
                ? GetSemanticModel(access.Expression).GetSymbolInfo(access.Expression).Symbol as ITypeSymbol
                : null);
        return targetType is not null &&
            SubstituteType(targetType, caller) is INamedTypeSymbol resolved &&
            resolved.FindImplementationForInterfaceMember(member) is IMethodSymbol staticImplementation
                ? staticImplementation
                : member;
    }

    // A property access through a constraint, v.Val or T.V with T a type parameter, resolves to the implementing accessor.
    public IMethodSymbol InvokedAccessor(
        IPropertyReferenceOperation property,
        IMethodSymbol accessor,
        CudaFunctionPlan caller)
    {
        if (accessor.ContainingType.TypeKind != TypeKind.Interface)
            return accessor;
        if (!accessor.IsStatic)
        {
            var receiver = property.Instance;
            while (receiver is IConversionOperation conversion)
                receiver = conversion.Operand;
            return receiver?.Type is ITypeParameterSymbol parameter &&
                SubstituteType(parameter, caller) is INamedTypeSymbol { TypeKind: TypeKind.Struct } structure &&
                structure.FindImplementationForInterfaceMember(accessor) is IMethodSymbol
                {
                    ContainingType.TypeKind: TypeKind.Struct
                } implementation
                    ? implementation
                    : accessor;
        }
        var targetType = property.Syntax is MemberAccessExpressionSyntax access
            ? GetSemanticModel(access.Expression).GetSymbolInfo(access.Expression).Symbol as ITypeSymbol
            : null;
        return targetType is not null &&
            SubstituteType(targetType, caller) is INamedTypeSymbol resolved &&
            resolved.FindImplementationForInterfaceMember(accessor) is IMethodSymbol staticImplementation
                ? staticImplementation
                : accessor;
    }

    public bool IsBuiltInNumericInterfaceOperator(IMethodSymbol method, CudaFunctionPlan caller)
    {
        if (!method.IsStatic ||
            method.ContainingType.TypeKind != TypeKind.Interface ||
            !string.Equals(method.ContainingNamespace?.ToDisplayString(), "System.Numerics", StringComparison.Ordinal))
        {
            return false;
        }
        var interfaceName = method.ContainingType.OriginalDefinition.MetadataName;
        var kind = (interfaceName, method.Name) switch
        {
            ("IAdditionOperators`3", "op_Addition") or
                ("ISubtractionOperators`3", "op_Subtraction") or
                ("IMultiplyOperators`3", "op_Multiply") or
                ("IDivisionOperators`3", "op_Division") or
                ("IModulusOperators`3", "op_Modulus") or
                ("IBitwiseOperators`3", "op_BitwiseAnd" or "op_BitwiseOr" or "op_ExclusiveOr") => 1,
            ("IComparisonOperators`3", "op_LessThan" or "op_LessThanOrEqual" or "op_GreaterThan" or "op_GreaterThanOrEqual") or
                ("IEqualityOperators`3", "op_Equality" or "op_Inequality") => 2,
            ("IShiftOperators`3", "op_LeftShift" or "op_RightShift" or "op_UnsignedRightShift") => 3,
            ("IUnaryPlusOperators`2", "op_UnaryPlus") or
                ("IUnaryNegationOperators`2", "op_UnaryNegation") or
                ("IBitwiseOperators`3", "op_OnesComplement") or
                ("IIncrementOperators`1", "op_Increment") or
                ("IDecrementOperators`1", "op_Decrement") => 4,
            _ => 0
        };
        if (kind == 0)
            return false;
        var returnType = SubstituteType(method.ReturnType, caller).SpecialType;
        var first = method.Parameters.Length > 0 ? SubstituteType(method.Parameters[0].Type, caller).SpecialType : SpecialType.None;
        var second = method.Parameters.Length > 1 ? SubstituteType(method.Parameters[1].Type, caller).SpecialType : SpecialType.None;
        return kind switch
        {
            1 => method.Parameters.Length == 2 && IsCoreNumeric(first) && first == second && first == returnType,
            2 => method.Parameters.Length == 2 && IsCoreNumeric(first) && first == second && returnType == SpecialType.System_Boolean,
            3 => method.Parameters.Length == 2 && IsCoreInteger(first) && second == SpecialType.System_Int32 && first == returnType,
            4 => method.Parameters.Length == 1 && IsCoreNumeric(first) && first == returnType &&
                (!string.Equals(method.Name, "op_OnesComplement", StringComparison.Ordinal) || IsCoreInteger(first)),
            _ => false
        };

        static bool IsCoreInteger(SpecialType type) => type is
            SpecialType.System_Int32 or SpecialType.System_UInt32 or
            SpecialType.System_Int64 or SpecialType.System_UInt64;

        static bool IsCoreNumeric(SpecialType type) =>
            IsCoreInteger(type) || type is SpecialType.System_Single or SpecialType.System_Double;
    }

    public ITypeSymbol SubstituteType(ITypeSymbol type, CudaFunctionPlan function)
    {
        if (!HasTypeParameters(function))
            return type;

        if (type is ITypeParameterSymbol parameter)
        {
            for (var index = 0; index < function.DefinitionSymbol.TypeParameters.Length; index++)
            {
                if (SymbolEqualityComparer.Default.Equals(
                        parameter,
                        function.DefinitionSymbol.TypeParameters[index]))
                {
                    return function.Symbol.TypeArguments[index];
                }
            }

            var definitionType = function.DefinitionSymbol.ContainingType;
            var constructedType = function.Symbol.ContainingType;
            for (var index = 0; index < definitionType.TypeParameters.Length; index++)
            {
                if (SymbolEqualityComparer.Default.Equals(
                        parameter,
                        definitionType.TypeParameters[index]))
                {
                    return constructedType.TypeArguments[index];
                }
            }
            return type;
        }

        if (type is IArrayTypeSymbol array)
        {
            var element = SubstituteType(array.ElementType, function);
            return SymbolEqualityComparer.Default.Equals(element, array.ElementType)
                ? array
                : compilation.CreateArrayTypeSymbol(element, array.Rank);
        }

        if (type is IPointerTypeSymbol pointer)
        {
            var element = SubstituteType(pointer.PointedAtType, function);
            return SymbolEqualityComparer.Default.Equals(element, pointer.PointedAtType)
                ? pointer
                : compilation.CreatePointerTypeSymbol(element);
        }

        if (type is INamedTypeSymbol { IsGenericType: true } named)
        {
            var typeArguments = named.TypeArguments;
            var arguments = new ITypeSymbol[typeArguments.Length];
            var changed = false;
            var index = 0;
            foreach (var original in typeArguments)
            {
                var substituted = SubstituteType(original, function);
                arguments[index++] = substituted;
                if (!SymbolEqualityComparer.Default.Equals(substituted, original))
                    changed = true;
            }
            return changed ? named.OriginalDefinition.Construct(arguments) : named;
        }

        return type;
    }

    public bool TryGetStruct(INamedTypeSymbol type, out CudaStructPlan structure)
    {
        if (structPlans.TryGetValue(type, out structure!))
            return true;
        if (structPlansByDefinitionDirty)
            RebuildStructPlansByDefinition();
        return structPlansByDefinition.TryGetValue(type.OriginalDefinition, out structure!);
    }

    private void EnsureStructPlansByDefinition()
    {
        if (structPlansByDefinitionDirty)
            RebuildStructPlansByDefinition();
    }

    private void RebuildStructPlansByDefinition()
    {
        structPlansByDefinition.Clear();
        foreach (var item in structPlans.Values)
            structPlansByDefinition.TryAdd(item.DefinitionSymbol, item);
        structPlansByDefinitionDirty = false;
    }

    private void RemapStructPlan(INamedTypeSymbol symbol, CudaStructPlan canonical)
    {
        structPlans[symbol] = canonical;
        structPlansByDefinitionDirty = true;
        formattedTypes.Clear();
    }

    // True when the field is an inline array buffer in the struct that is emitted for its type. An
    // external view may declare the same field as a plain pointer, so the field is also looked up
    // by name in the canonical plan the view was bound to.
    public bool IsInlineArrayBufferField(IFieldSymbol field)
    {
        if (TryGetField(field, out var fieldPlan) &&
            fieldPlan.InlineArrayLength > 0 &&
            fieldPlan.Symbol.Type is IPointerTypeSymbol)
        {
            return true;
        }
        if (field.ContainingType is not { } type ||
            !structPlans.TryGetValue(type, out var structure) ||
            SymbolEqualityComparer.Default.Equals(structure.Symbol, type))
        {
            return false;
        }
        foreach (ref readonly var candidate in CollectionsMarshal.AsSpan(structure.Fields))
        {
            if (!candidate.Symbol.IsStatic &&
                string.Equals(candidate.Symbol.Name, field.Name, StringComparison.Ordinal) &&
                candidate.InlineArrayLength > 0 &&
                candidate.Symbol.Type is IPointerTypeSymbol)
            {
                return true;
            }
        }
        return false;
    }

    public bool TryGetField(IFieldSymbol field, out CudaFieldPlan fieldPlan) =>
        fieldPlans.TryGetValue(field, out fieldPlan!);

    public bool TryGetProperty(IPropertySymbol property, out CudaPropertyPlan propertyPlan) =>
        propertyPlans.TryGetValue(property, out propertyPlan!);

    public bool TryGetFixedLocalArray(
        LocalDeclarationStatementSyntax declaration,
        out CudaFixedLocalArrayPlan fixedArray) =>
        fixedLocalArrays.TryGetValue(declaration, out fixedArray!);

    [System.Diagnostics.CodeAnalysis.SuppressMessage("Performance", "CA1822:Mark members as static", Justification = "Retained as an instance helper for CudaMemoryWarningAnalysis callers.")]
    public bool TryGetStorageDeclaration(
        LocalDeclarationStatementSyntax declaration,
        out CudaStoragePlan storage)
    {
        _ = declaration;
        storage = null!;
        return false;
    }

    public bool TryGetConstantArray(IFieldSymbol field, out CudaConstantArrayPlan constant) =>
        constantArrayPlans.TryGetValue(field, out constant!);

    private void RebuildOverloadedFunctionNames()
    {
        HashSet<string>? overloaded = null;
        var seen = new HashSet<string>(Functions.Length, StringComparer.Ordinal);
        foreach (var function in Functions)
        {
            if (!seen.Add(function.EmittedName))
            {
                overloaded ??= new HashSet<string>(StringComparer.Ordinal);
                overloaded.Add(function.EmittedName);
            }
        }
        overloadedFunctionNames = overloaded;
    }

    private ImmutableArray<string?> GetOverloadCasts(CudaFunctionPlan function)
    {
        if (overloadedFunctionNames is null || !overloadedFunctionNames.Contains(function.EmittedName))
            return default;
        var casts = ImmutableArray.CreateBuilder<string?>();
        if (function.HasInstance)
            casts.Add(null);
        foreach (var parameter in function.Symbol.Parameters)
        {
            var type = parameter.Type;
            var scalar = type.TypeKind == TypeKind.Enum ||
                type.SpecialType is >= SpecialType.System_Boolean and <= SpecialType.System_UInt64 or
                    SpecialType.System_Single or SpecialType.System_Double;
            casts.Add(parameter.RefKind == RefKind.None && scalar
                ? FormatType(type, false, function.Syntax.Identifier.GetLocation())
                : null);
        }
        return casts.ToImmutable();
    }

    private CudaCallPlan CreatePlannedCallPlan(CudaFunctionPlan function) =>
        new(CudaCallKind.PlannedFunction, function.EmittedName)
        {
            Casts = GetOverloadCasts(function)
        };

    public CudaCallPlan? GetCallPlan(IMethodSymbol method)
    {
        method = NormalizeMethod(method);
        if (functionPlans.TryGetValue(method, out var function))
        {
            return plannedCallPlansReady
                ? plannedCallPlans.GetOrAdd(
                    method,
                    static (_, state) => state.Plan.CreatePlannedCallPlan(state.Function),
                    (Plan: this, Function: function))
                : CreatePlannedCallPlan(function);
        }

        var cached = externalCallPlanCache.GetOrAdd(
            method,
            static (target, self) => self.ComputeExternalCallPlan(target),
            this);
        if (!ShouldSuppressCallPlanSideEffects())
            ApplyCallPlanSideEffects(cached);
        return cached.Plan;
    }

    private static bool ShouldSuppressCallPlanSideEffects() =>
        Volatile.Read(ref suppressCallPlanSideEffectsActiveCount) > 0 &&
        SuppressCallPlanSideEffectsLocal.Value;

    private CachedCallPlan ComputeExternalCallPlan(IMethodSymbol method)
    {
        if (symbols.IsCudaType(method.ContainingType))
            return GetIntrinsicCallPlan(method);

        var flags = CallPlanFlags.None;
        if (TryComputeSpanCallPlan(method, ref flags, out var spanPlan))
            return spanPlan;

        if (!CudaFunctionsMetadata.IsRefusedFunctionsCall(method) &&
            CudaFunctionsMetadata.TryGetMethodCallPlan(method, out var functionsCall))
        {
            return BuildFunctionsCallPlan(method, functionsCall, flags);
        }

        if (TryGetBuiltInLanguageCallPlan(method, out var languageCall))
        {
            if (languageCall.Kind is CudaCallKind.FunctionsVolatileLoad or CudaCallKind.FunctionsVolatileStore)
                flags |= CallPlanFlags.UsesReadOnly;
            if (languageCall.Kind is CudaCallKind.UnsafeAdd or CudaCallKind.UnsafeAreSame or
                CudaCallKind.UnsafeIsAddressLessThan or CudaCallKind.UnsafeByteOffset)
            {
                flags |= CallPlanFlags.UsesPointerComparison;
            }
            return new CachedCallPlan(languageCall, flags, null, null);
        }

        if (symbols.TryGetRuntimeMethod(method, out var mappedName))
            return CreateRuntimeCallPlan(mappedName, flags);

        return flags == CallPlanFlags.None ? NullCallPlan : new CachedCallPlan(null, flags, null, null);
    }

    private bool TryComputeSpanCallPlan(
        IMethodSymbol method,
        ref CallPlanFlags flags,
        out CachedCallPlan result)
    {
        if (symbols.IsSpanType(method.ContainingType, out var readOnlySpan))
        {
            flags |= CallPlanFlags.UsesArrayViews;
            if (string.Equals(method.Name, "Slice", StringComparison.Ordinal) &&
                method.Parameters.Length is 1 or 2 &&
                method.Parameters.All(static parameter =>
                    parameter.Type.SpecialType == SpecialType.System_Int32))
            {
                result = new CachedCallPlan(new CudaCallPlan(CudaCallKind.SliceView, "slice"), flags, null, null);
                return true;
            }
            if (!readOnlySpan && string.Equals(method.Name, "Clear", StringComparison.Ordinal) && method.Parameters.IsEmpty)
            {
                result = new CachedCallPlan(new CudaCallPlan(CudaCallKind.ClearView, "clear"), flags, null, null);
                return true;
            }
            if (!readOnlySpan && string.Equals(method.Name, "Fill", StringComparison.Ordinal) && method.Parameters.Length == 1)
            {
                result = new CachedCallPlan(new CudaCallPlan(CudaCallKind.FillView, "fill"), flags, null, null);
                return true;
            }
            if (string.Equals(method.Name, "CopyTo", StringComparison.Ordinal) && method.Parameters.Length == 1)
            {
                result = new CachedCallPlan(new CudaCallPlan(CudaCallKind.CopyView, "copy_to"), flags, null, null);
                return true;
            }
            if (string.Equals(method.Name, "TryCopyTo", StringComparison.Ordinal) && method.Parameters.Length == 1)
            {
                result = new CachedCallPlan(new CudaCallPlan(CudaCallKind.TryCopyView, "try_copy_to"), flags, null, null);
                return true;
            }
        }
        if (symbols.IsMemoryExtensionsType(method.ContainingType) &&
            string.Equals(method.Name, "AsSpan", StringComparison.Ordinal) &&
            method.IsGenericMethod &&
            method.Parameters.Length is >= 1 and <= 3 &&
            method.Parameters[0].Type is IArrayTypeSymbol { Rank: 1 } &&
            method.Parameters.Skip(1).All(static parameter =>
                parameter.Type.SpecialType == SpecialType.System_Int32))
        {
            flags |= CallPlanFlags.UsesArrayViews;
            result = new CachedCallPlan(new CudaCallPlan(CudaCallKind.AsSpanView, "as_span"), flags, null, null);
            return true;
        }
        result = null!;
        return false;
    }

    private static CachedCallPlan BuildFunctionsCallPlan(
        IMethodSymbol method,
        CudaCallPlan functionsCall,
        CallPlanFlags flags)
    {
        if (functionsCall.Kind == CudaCallKind.FunctionsAtomicRefMethod ||
            CudaFunctionsMetadata.IsAtomicTargetCall(functionsCall.Name))
        {
            flags |= CallPlanFlags.UsesAtomics;
        }
        if (functionsCall.Kind is CudaCallKind.FunctionsVolatileLoad or CudaCallKind.FunctionsVolatileStore ||
            (functionsCall.Kind == CudaCallKind.FunctionsCall &&
             CudaFunctionsMetadata.IsReadOnlyLoad(functionsCall.Name)) ||
            (functionsCall.Kind is CudaCallKind.FunctionsCall or CudaCallKind.FunctionsFloatFtz &&
             method.Parameters.Any(parameter => CudaFunctionsMetadata.IsWrittenRefParameter(functionsCall.Name, parameter))))
        {
            flags |= CallPlanFlags.UsesReadOnly;
        }
        CudaFloatFtzPlan? ftzPlan = null;
        if (functionsCall.Kind == CudaCallKind.FunctionsFloatFtz &&
            CudaFloatFtzMetadata.TryGetPlan(functionsCall.Name, out var foundFtz))
        {
            ftzPlan = foundFtz;
        }
        return new CachedCallPlan(functionsCall, flags, ftzPlan, null);
    }

    private void ApplyCallPlanSideEffects(CachedCallPlan cached)
    {
        var flags = cached.Flags;
        if (flags != CallPlanFlags.None)
        {
            if ((flags & CallPlanFlags.UsesArrayViews) != CallPlanFlags.None)
                usesArrayViews = true;
            if ((flags & CallPlanFlags.UsesAtomics) != CallPlanFlags.None)
                usesAtomics = true;
            if ((flags & CallPlanFlags.UsesReadOnly) != CallPlanFlags.None)
                usesReadOnly = true;
            if ((flags & CallPlanFlags.UsesPointerComparison) != CallPlanFlags.None)
                usesPointerComparison = true;
            if ((flags & CallPlanFlags.UsesGlobalTimer) != CallPlanFlags.None)
                usesGlobalTimer = true;
        }
        if (cached.FtzPlan is { } ftzPlan)
            RecordFloatFtzHelpers(ftzPlan);
        if (cached.DotNetHelperMethod is { } helperMethod)
        {
            dotNetHelpers.TryAdd(helperMethod, 0);
            if (string.Equals(helperMethod, "ieee_remainder", StringComparison.Ordinal))
                dotNetHelpers.TryAdd("is_negative", 0);
            else if (string.Equals(helperMethod, "ilogb", StringComparison.Ordinal))
                dotNetHelpers.TryAdd("is_normal", 0);
        }
    }

    private static bool TryGetBuiltInLanguageCallPlan(IMethodSymbol method, out CudaCallPlan call)
    {
        if (!method.IsStatic &&
            string.Equals(method.Name, nameof(IComparable.CompareTo), StringComparison.Ordinal) &&
            method.ReturnType.SpecialType == SpecialType.System_Int32 &&
            method.Parameters is [{ RefKind: RefKind.None } parameter] &&
            parameter.Type.SpecialType == method.ContainingType.SpecialType &&
            method.ContainingType.SpecialType is
                SpecialType.System_Boolean or SpecialType.System_SByte or SpecialType.System_Byte or
                SpecialType.System_Int16 or SpecialType.System_UInt16 or SpecialType.System_Char or
                SpecialType.System_Int32 or SpecialType.System_UInt32 or
                SpecialType.System_Int64 or SpecialType.System_UInt64 or
                SpecialType.System_Single or SpecialType.System_Double)
        {
            call = new CudaCallPlan(CudaCallKind.CompareTo, string.Empty);
            return true;
        }
        if (method.IsStatic &&
            method.IsGenericMethod &&
            method.TypeArguments.Length == 1 &&
            string.Equals(method.ContainingType.Name, "Unsafe", StringComparison.Ordinal) &&
            string.Equals(method.ContainingNamespace?.ToDisplayString(), "System.Runtime.CompilerServices", StringComparison.Ordinal))
        {
            var kind = method.Name switch
            {
                "SizeOf" when method.Parameters.IsEmpty && method.ReturnType.SpecialType == SpecialType.System_Int32 =>
                    CudaCallKind.SizeOf,
                "Add" when method.ReturnsByRef &&
                    method.Parameters is [{ RefKind: RefKind.Ref }, { RefKind: RefKind.None } offset] &&
                    offset.Type.SpecialType is SpecialType.System_Int32 or SpecialType.System_IntPtr or SpecialType.System_UIntPtr =>
                    CudaCallKind.UnsafeAdd,
                "AreSame" when method.ReturnType.SpecialType == SpecialType.System_Boolean &&
                    method.Parameters is [{ RefKind: RefKind.Ref or RefKind.RefReadOnly or RefKind.RefReadOnlyParameter or RefKind.In }, { RefKind: RefKind.Ref or RefKind.RefReadOnly or RefKind.RefReadOnlyParameter or RefKind.In }] =>
                    CudaCallKind.UnsafeAreSame,
                "IsAddressLessThan" when method.ReturnType.SpecialType == SpecialType.System_Boolean &&
                    method.Parameters is [{ RefKind: RefKind.Ref or RefKind.RefReadOnly or RefKind.RefReadOnlyParameter or RefKind.In }, { RefKind: RefKind.Ref or RefKind.RefReadOnly or RefKind.RefReadOnlyParameter or RefKind.In }] =>
                    CudaCallKind.UnsafeIsAddressLessThan,
                "ByteOffset" when method.ReturnType.SpecialType == SpecialType.System_IntPtr &&
                    method.Parameters is [{ RefKind: RefKind.Ref or RefKind.RefReadOnly or RefKind.RefReadOnlyParameter or RefKind.In }, { RefKind: RefKind.Ref or RefKind.RefReadOnly or RefKind.RefReadOnlyParameter or RefKind.In }] =>
                    CudaCallKind.UnsafeByteOffset,
                _ => CudaCallKind.PlannedFunction
            };
            if (kind != CudaCallKind.PlannedFunction)
            {
                call = new CudaCallPlan(kind, string.Empty);
                return true;
            }
        }
        if (method.IsStatic &&
            string.Equals(method.ContainingType.Name, "Volatile", StringComparison.Ordinal) &&
            string.Equals(method.ContainingNamespace?.ToDisplayString(), "System.Threading", StringComparison.Ordinal))
        {
            if (string.Equals(method.Name, "Read", StringComparison.Ordinal) &&
                method.Parameters is [{ RefKind: RefKind.Ref or RefKind.RefReadOnly or RefKind.RefReadOnlyParameter or RefKind.In } readLocation] &&
                !method.ReturnType.IsReferenceType &&
                !readLocation.Type.IsReferenceType)
            {
                call = new CudaCallPlan(CudaCallKind.FunctionsVolatileLoad, "volatile");
                return true;
            }
            if (string.Equals(method.Name, "Write", StringComparison.Ordinal) &&
                method.ReturnsVoid &&
                method.Parameters is [{ RefKind: RefKind.Ref } writeLocation, { RefKind: RefKind.None } writeValue] &&
                !writeLocation.Type.IsReferenceType &&
                !writeValue.Type.IsReferenceType)
            {
                call = new CudaCallPlan(CudaCallKind.FunctionsVolatileStore, "volatile");
                return true;
            }
        }
        call = null!;
        return false;
    }

    private static CachedCallPlan CreateRuntimeCallPlan(string name, CallPlanFlags flags)
    {
        // The name of a helper translated from .NET is csharp2cuda_net_, the type, then the method.
        var helperMethod = name.StartsWith("csharp2cuda_net_", StringComparison.Ordinal)
            ? name["csharp2cuda_net_f64_".Length..]
            : null;
        return new CachedCallPlan(new CudaCallPlan(CudaCallKind.Direct, name), flags, null, helperMethod);
    }

    private static CachedCallPlan GetIntrinsicCallPlan(IMethodSymbol method) =>
        method.Name switch
        {
            nameof(Cuda.GlobalTimer) => new CachedCallPlan(
                new CudaCallPlan(CudaCallKind.Direct, "csharp2cuda_global_timer"),
                CallPlanFlags.UsesGlobalTimer,
                null,
                null),
            nameof(Cuda.Unroll) => new CachedCallPlan(new CudaCallPlan(CudaCallKind.Unroll, string.Empty), CallPlanFlags.None, null, null),
            nameof(Cuda.AnyOrder) => new CachedCallPlan(new CudaCallPlan(CudaCallKind.AnyOrder, string.Empty), CallPlanFlags.None, null, null),
            _ => NullCallPlan
        };

    public bool IsPureCall(IMethodSymbol method)
    {
        if (functionPlans.ContainsKey(method))
            return pureFunctions.Contains(method);
        var call = GetCallPlan(method);
        return call is not null &&
            (call.Kind is CudaCallKind.SliceView or
                CudaCallKind.AsSpanView or
                CudaCallKind.CompareTo or
                CudaCallKind.SizeOf or
                CudaCallKind.UnsafeAdd or
                CudaCallKind.UnsafeAreSame or
                CudaCallKind.UnsafeIsAddressLessThan or
                CudaCallKind.UnsafeByteOffset ||
                call.Kind == CudaCallKind.Direct && !IsImpureIntrinsic(call.Name));
    }

    private static bool IsImpureIntrinsic(string name) =>
        string.Equals(name, "csharp2cuda_global_timer", StringComparison.Ordinal);

    public string FormatType(ITypeSymbol type, bool deepReadOnly, Location location)
    {
        var errorOccurred = false;
        return FormatTypeInternal(type, deepReadOnly, location, ref errorOccurred);
    }

    private string FormatTypeInternal(
        ITypeSymbol type,
        bool deepReadOnly,
        Location location,
        ref bool errorOccurred)
    {
        if (TryFastFormatType(type, deepReadOnly) is { } fast)
            return fast;
        var key = (type, deepReadOnly);
        if (formattedTypes.TryGetValue(key, out var cached))
            return cached;
        var localError = false;
        var formatted = FormatTypeCore(type, deepReadOnly, location, ref localError);
        if (localError)
            errorOccurred = true;
        else
            formattedTypes.TryAdd(key, formatted);
        return formatted;
    }

    private static string? TryFastFormatType(ITypeSymbol type, bool deepReadOnly)
    {
        var specialType = type.SpecialType;
        if (specialType != SpecialType.None)
            return TryFastFormatSpecialType(type, specialType);
        if (type is IPointerTypeSymbol pointer)
        {
            var pointed = pointer.PointedAtType;
            var pointedSpecial = pointed.SpecialType;
            if (pointedSpecial != SpecialType.None)
            {
                return deepReadOnly
                    ? TryFastFormatReadOnlySpecialPointerType(pointed, pointedSpecial)
                    : TryFastFormatMutableSpecialPointerType(pointed, pointedSpecial);
            }
        }
        return null;
    }

    private static string? TryFastFormatSpecialType(ITypeSymbol type, SpecialType specialType) =>
        specialType switch
        {
            SpecialType.System_Void => "void",
            SpecialType.System_Boolean => "bool",
            SpecialType.System_SByte => "signed char",
            SpecialType.System_Byte => "unsigned char",
            SpecialType.System_Int16 => "short",
            SpecialType.System_UInt16 or SpecialType.System_Char => "unsigned short",
            SpecialType.System_Int32 => "int",
            SpecialType.System_UInt32 => "unsigned int",
            SpecialType.System_Int64 => "long long",
            SpecialType.System_UInt64 => "unsigned long long",
            SpecialType.System_Single => "float",
            SpecialType.System_Double => "double",
            SpecialType.System_IntPtr when type.IsNativeIntegerType => "ptrdiff_t",
            SpecialType.System_UIntPtr when type.IsNativeIntegerType => "size_t",
            _ => null
        };

    private static string? TryFastFormatMutableSpecialPointerType(ITypeSymbol pointed, SpecialType specialType) =>
        specialType switch
        {
            SpecialType.System_Void => "void*",
            SpecialType.System_Boolean => "bool*",
            SpecialType.System_SByte => "signed char*",
            SpecialType.System_Byte => "unsigned char*",
            SpecialType.System_Int16 => "short*",
            SpecialType.System_UInt16 or SpecialType.System_Char => "unsigned short*",
            SpecialType.System_Int32 => "int*",
            SpecialType.System_UInt32 => "unsigned int*",
            SpecialType.System_Int64 => "long long*",
            SpecialType.System_UInt64 => "unsigned long long*",
            SpecialType.System_Single => "float*",
            SpecialType.System_Double => "double*",
            SpecialType.System_IntPtr when pointed.IsNativeIntegerType => "ptrdiff_t*",
            SpecialType.System_UIntPtr when pointed.IsNativeIntegerType => "size_t*",
            _ => null
        };

    private static string? TryFastFormatReadOnlySpecialPointerType(ITypeSymbol pointed, SpecialType specialType) =>
        specialType switch
        {
            SpecialType.System_Void => "const void*",
            SpecialType.System_Boolean => "const bool*",
            SpecialType.System_SByte => "const signed char*",
            SpecialType.System_Byte => "const unsigned char*",
            SpecialType.System_Int16 => "const short*",
            SpecialType.System_UInt16 or SpecialType.System_Char => "const unsigned short*",
            SpecialType.System_Int32 => "const int*",
            SpecialType.System_UInt32 => "const unsigned int*",
            SpecialType.System_Int64 => "const long long*",
            SpecialType.System_UInt64 => "const unsigned long long*",
            SpecialType.System_Single => "const float*",
            SpecialType.System_Double => "const double*",
            SpecialType.System_IntPtr when pointed.IsNativeIntegerType => "const ptrdiff_t*",
            SpecialType.System_UIntPtr when pointed.IsNativeIntegerType => "const size_t*",
            _ => null
        };

    private string FormatTypeCore(
        ITypeSymbol type,
        bool deepReadOnly,
        Location location,
        ref bool errorOccurred)
    {
        if (TryFormatFunctionsType(type, location, ref errorOccurred) is { } functionsType)
            return functionsType;

        if (type is IPointerTypeSymbol pointer)
        {
            var depth = 0;
            ITypeSymbol current = pointer;
            while (current is IPointerTypeSymbol currentPointer)
            {
                depth++;
                current = currentPointer.PointedAtType;
            }

            var baseType = FormatTypeInternal(current, false, location, ref errorOccurred);
            if (!deepReadOnly)
                return baseType + new string('*', depth);
            var result = "const " + baseType + "*";
            for (var index = 1; index < depth; index++)
                result += " const*";
            return result;
        }

        if (type is IArrayTypeSymbol { Rank: 1 } array)
        {
            UsesArrayViews = true;
            var viewName = deepReadOnly
                ? "csharp2cuda_readonly_array_view"
                : "csharp2cuda_array_view";
            return $"{viewName}<{FormatTypeInternal(array.ElementType, false, location, ref errorOccurred)}>";
        }

        if (type is INamedTypeSymbol view &&
            view.TypeArguments.Length == 1 &&
            symbols.IsSpanType(view, out var readOnlyView))
        {
            UsesArrayViews = true;
            var element = FormatTypeInternal(view.TypeArguments[0], false, location, ref errorOccurred);
            return readOnlyView
                ? $"csharp2cuda_readonly_array_view<{element}>"
                : $"csharp2cuda_array_view<{element}>";
        }

        if (type is INamedTypeSymbol { IsTupleType: true } tuple &&
            tuple.TupleElements.Length is >= 2 and <= 7)
        {
            UsesTupleTypes = true;
            var tupleElements = tuple.TupleElements;
            var elements = new string[tupleElements.Length];
            var index = 0;
            foreach (var tupleElement in tupleElements)
                elements[index++] = FormatTypeInternal(tupleElement.Type, false, location, ref errorOccurred);
            return $"csharp2cuda_tuple{tupleElements.Length}<" +
                string.Join(", ", elements) + ">";
        }

        if (type.SpecialType != SpecialType.None)
        {
            return type.SpecialType switch
            {
                SpecialType.System_Void => "void",
                SpecialType.System_Boolean => "bool",
                SpecialType.System_SByte => "signed char",
                SpecialType.System_Byte => "unsigned char",
                SpecialType.System_Int16 => "short",
                SpecialType.System_UInt16 => "unsigned short",
                SpecialType.System_Char => "unsigned short",
                SpecialType.System_Int32 => "int",
                SpecialType.System_UInt32 => "unsigned int",
                SpecialType.System_Int64 => "long long",
                SpecialType.System_UInt64 => "unsigned long long",
                SpecialType.System_Single => "float",
                SpecialType.System_Double => "double",
                _ => ReportUnsupportedType(type, location, ref errorOccurred)
            };
        }

        if (type is INamedTypeSymbol named && structPlans.TryGetValue(named, out var structure))
            return structure.EmittedName;

        if (type is INamedTypeSymbol { TypeKind: TypeKind.Enum } enumeration &&
            enumeration.EnumUnderlyingType is not null)
        {
            return FormatTypeInternal(enumeration.EnumUnderlyingType, false, location, ref errorOccurred);
        }

        return ReportUnsupportedType(type, location, ref errorOccurred);
    }

    public string FormatParameterType(CudaFunctionPlan function, int index)
    {
        var parameter = function.Symbol.Parameters[index];
        var syntax = function.Syntax.ParameterList.Parameters[index];
        var readOnly = HasAttribute(parameter, ReadOnlyAttributeName);
        if (readOnly)
            usesReadOnly = true;
        if (IsArrayViewType(parameter.Type))
            readOnly = !IsViewParameterWritable(parameter);
        var prefix = parameter.RefKind == RefKind.In ? "const " : string.Empty;
        var suffix = parameter.RefKind == RefKind.None ? string.Empty : "*";
        if (IsGridConstantParameter(function, parameter))
        {
            prefix = string.Empty;
            suffix = string.Empty;
        }
        return prefix + FormatType(
            parameter.Type,
            readOnly,
            syntax.Type?.GetLocation() ?? syntax.GetLocation()) + suffix;
    }

    public bool IsViewParameterWritable(IParameterSymbol parameter) =>
        writableViewParameters.Contains(parameter);

    public bool IsCudaType(ITypeSymbol? type) => symbols.IsCudaType(type);

    public bool IsIndexType(ITypeSymbol? type) => symbols.IsIndexType(type);

    public bool TryGetRuntimeField(IFieldSymbol field, out string? code) =>
        symbols.TryGetRuntimeField(field, out code);

    public ITypeSymbol? GetElementType(ITypeSymbol? type) => type switch
    {
        IArrayTypeSymbol array => array.ElementType,
        IPointerTypeSymbol pointer => pointer.PointedAtType,
        INamedTypeSymbol named when symbols.IsSpanType(named, out _) => named.TypeArguments[0],
        _ => null
    };

    public bool IsSpanType(ITypeSymbol? type, out bool readOnly)
    {
        var span = symbols.IsSpanType(type, out readOnly);
        if (span && readOnly && !ShouldSuppressCallPlanSideEffects())
            usesReadOnly = true;
        return span;
    }

    public bool RequiresAbiLayout(CudaStructPlan structure) =>
        IsKernelAbiType(structure.Symbol);

    public static bool IsUnionStruct(CudaStructPlan structure)
    {
        if (structure.Layout is not { IsExplicit: true, Fields.Length: > 1 } layout ||
            layout.Fields.Any(static field => field.Offset != 0 || field.Member.InlineArrayLength != 0))
        {
            return false;
        }
        var maxSize = 0;
        var maxAlignment = 1;
        foreach (var field in layout.Fields)
        {
            if (field.Size > maxSize)
                maxSize = field.Size;
            if (field.Alignment > maxAlignment)
                maxAlignment = field.Alignment;
        }
        var naturalSize = (maxSize + maxAlignment - 1) / maxAlignment * maxAlignment;
        return layout.Size == naturalSize && layout.Alignment == maxAlignment;
    }

    public bool TryGetExplicitFieldLayout(
        IFieldSymbol field,
        out CudaStructPlan structure,
        out CudaFieldLayout layout)
    {
        if (fieldPlans.TryGetValue(field, out var fieldPlan) &&
            structPlans.TryGetValue(field.ContainingType, out structure!) &&
            structure.Layout is { IsExplicit: true } explicitLayout)
        {
            layout = explicitLayout.Fields.First(item =>
                SymbolEqualityComparer.Default.Equals(
                    item.Member.Symbol,
                    fieldPlan.Symbol));
            return true;
        }
        structure = null!;
        layout = null!;
        return false;
    }

    public bool IsArrayViewType(ITypeSymbol? type) =>
        type is IArrayTypeSymbol { Rank: 1 } ||
        symbols.IsSpanType(type, out _);

    public static bool IsTupleType(ITypeSymbol? type) =>
        type is INamedTypeSymbol
        {
            IsTupleType: true,
            TupleElements.Length: >= 2 and <= 7
        };

    public bool HasAttribute(ISymbol symbol, string metadataName) =>
        GetAttribute(symbol, metadataName) is not null;

    public AttributeData? GetAttribute(ISymbol symbol, string metadataName)
    {
        if (symbol.GetAttributes().IsEmpty)
            return null;
        var key = (symbol, metadataName);
        if (attributeCache.TryGetValue(key, out var cached))
            return cached;
        var resolved = symbols.GetAttribute(symbol, metadataName);
        attributeCache.TryAdd(key, resolved);
        return resolved;
    }

    private volatile bool usesArrayViews;
    private volatile bool usesArrayRows;
    private volatile bool usesTupleTypes;
    private volatile bool usesInlineArrayIndex;

    public bool UsesArrayViews
    {
        get => usesArrayViews;
        private set => usesArrayViews = value;
    }

    public void RequireArrayViews() => usesArrayViews = true;

    public bool UsesArrayRows
    {
        get => usesArrayRows;
        private set => usesArrayRows = value;
    }

    public void RequireArrayRows() => usesArrayRows = true;

    public bool UsesTupleTypes
    {
        get => usesTupleTypes;
        private set => usesTupleTypes = value;
    }

    public bool UsesInlineArrayIndex
    {
        get => usesInlineArrayIndex;
        set => usesInlineArrayIndex = value;
    }

    private void Build()
    {
        var structures = new List<CudaStructPlan>();
        var functions = new List<CudaFunctionPlan>();
        var constants = new List<CudaConstantArrayPlan>();
        RegisterParameters();

        foreach (var unit in Units)
            RegisterUnitMembers(unit, structures, functions, constants);

        foreach (var structure in topLevelStructs)
            RegisterStruct(GetSemanticModel(structure), structure, structures);

        PreWarmFunctionOperations(functions);
        RegisterFunctionBodyDeclarations(functions);
        DiscoverReachableFunctions(functions);
        DiscoverReachableStructs(functions, structures);
        ValidateTileCrossKindCalls(functions);
        AnalyzeCaptures(functions);
        ValidateTableUnchanged();
        AnalyzeViewParameters(functions);
        QualifyCollidingFunctions(functions, structures, constants);

        foreach (ref readonly var structure in CollectionsMarshal.AsSpan(structures))
            ValidateStruct(structure);
        onlyReadsCache.Clear();
        BuildKernelAbiTypes();
        ValidateManagedVariableAddresses();
        FinalizeDeviceVariables();
        ValidateStructLayouts(structures);
        MergeIdenticalStructs(structures);
        EnsureStructPlansByDefinition();

        Structs = OrderStructs(structures).ToImmutableArray();
        Functions = SortFunctions(functions);
        RebuildOverloadedFunctionNames();
        ConstantArrays = constants.Count == 0
            ? []
            : constants
                .OrderBy(static constant => constant.EmittedName, StringComparer.Ordinal)
                .ToImmutableArray();

        ValidateFunctions();

        ValidateGlobalCollisions();
        ComputePureFunctions();
        if (boundStubs is not null)
        {
            // A bound stub declares nothing of its own; it is neither emitted nor listed.
            Functions = Functions.Where(function => !boundStubs.Contains(function)).ToImmutableArray();
            RebuildOverloadedFunctionNames();
        }

        EnsureLayoutEngine();
        plannedCallPlansReady = true;
        LowerBodies();
    }

    private void PreWarmFunctionOperations(List<CudaFunctionPlan> functions)
    {
        if (functions.Count == 0)
            return;

        if (functions.Count < 2)
        {
            WarmFunctionOperations(functions[0]);
            return;
        }

        _ = Parallel.For(0, functions.Count, index => WarmFunctionOperations(functions[index]));
    }

    private void WarmFunctionOperations(CudaFunctionPlan function)
    {
        if (function.IsExternal || function.HasAsmAttribute)
            return;

        if (compilationAnalysis is not null &&
            compilationAnalysis.TryGetOperationBlocks(function.DefinitionSymbol, out var blocks) &&
            !blocks.IsDefaultOrEmpty)
        {
            var rootMemberOp = compilationAnalysis.TryGetRootOperation(function.Syntax.Node, out var candidateRoot)
                ? candidateRoot
                : null;
            function.Syntax.AttachPreboundOperations(function.Model, rootMemberOp, blocks);
            return;
        }

        _ = function.Syntax.GetFlatOperations(function.Model);
    }

    private void ValidateFunctions()
    {
        if (Functions.Length < 2)
        {
            foreach (var function in Functions)
                ValidateFunction(function);
            return;
        }

        var perFunctionDiagnostics = new ImmutableArray<Diagnostic>.Builder?[Functions.Length];
        var perFunctionTypeKeys = new Dictionary<int, string>?[Functions.Length];
        Parallel.For(0, Functions.Length, index =>
        {
            var localDiagnostics = ImmutableArray.CreateBuilder<Diagnostic>();
            var previousDiagnostics = threadDiagnostics;
            var previousTypeKeys = threadUnsupportedTypeKeys;
            var previousReported = threadReportedTypes;
            threadDiagnostics = localDiagnostics;
            threadUnsupportedTypeKeys = null;
            threadReportedTypes = null;
            Dictionary<int, string>? localTypeKeys;
            try
            {
                ValidateFunction(Functions[index]);
                localTypeKeys = threadUnsupportedTypeKeys;
            }
            finally
            {
                threadDiagnostics = previousDiagnostics;
                threadUnsupportedTypeKeys = previousTypeKeys;
                threadReportedTypes = previousReported;
            }
            if (localDiagnostics.Count > 0)
            {
                perFunctionDiagnostics[index] = localDiagnostics;
                perFunctionTypeKeys[index] = localTypeKeys;
            }
        });
        MergeParallelDiagnostics(perFunctionDiagnostics, perFunctionTypeKeys);
    }

    private void LowerBodies()
    {
        if (HasErrors())
            return;

        var lowerable = new List<CudaFunctionPlan>(Functions.Length);
        var needsPreLoweringAddressAnalysis = fixedLocalArrays.Count > 0;
        var allStandardBodies = true;
        foreach (var function in Functions)
        {
            if (function.IsExternal)
                continue;
            lowerable.Add(function);
            if (function.HasAsmAttribute)
                continue;
            if (!needsPreLoweringAddressAnalysis &&
                function.Syntax.GetFeatures(function.Model).HasLocalArrayCreation)
            {
                needsPreLoweringAddressAnalysis = true;
            }
            if (allStandardBodies && !HasStandardBodyOperation(function))
                allStandardBodies = false;
        }

        ImmutableArray<Diagnostic>.Builder? addresses = null;
        CudaAddressAnalysis? analysis = null;
        if (needsPreLoweringAddressAnalysis)
        {
            addresses = ImmutableArray.CreateBuilder<Diagnostic>();
            analysis = RunAddressAnalysis(addresses);
            PlanLoopArrays(analysis.LocalArrays);
        }

        if (HasErrors())
            return;

        var hasInlineArrays = HasAnyInlineArrayStruct();
        var memoryWarnings = ImmutableArray.CreateBuilder<Diagnostic>();
        ExecuteLoweringAndAnalyses(
            lowerable,
            hasInlineArrays,
            allStandardBodies,
            ref analysis,
            ref addresses,
            memoryWarnings);

        // An atomic, a write, or a comparison of inline arrays is judged only in a module that the lowering accepts and that asks for it.
        // Missing CFGs affect the address analysis itself, including loop-array planning.
        if (!HasErrors())
        {
            if (analysis is null && (usesAtomics || usesReadOnly || usesPointerComparison || hasInlineArrays || !allStandardBodies))
            {
                addresses = ImmutableArray.CreateBuilder<Diagnostic>();
                analysis = RunAddressAnalysis(addresses);
            }
            if (analysis is not null)
            {
                diagnostics.AddRange(analysis.UnfollowedDiagnostics);
                if (usesAtomics || usesReadOnly || usesPointerComparison || hasInlineArrays)
                    diagnostics.AddRange(addresses!);
            }
        }
        if (!HasErrors())
            diagnostics.AddRange(memoryWarnings);
    }

    private void ExecuteLoweringAndAnalyses(
        List<CudaFunctionPlan> lowerable,
        bool hasInlineArrays,
        bool allStandardBodies,
        ref CudaAddressAnalysis? analysis,
        ref ImmutableArray<Diagnostic>.Builder? addresses,
        ImmutableArray<Diagnostic>.Builder memoryWarnings)
    {
        var runAddressConcurrently = analysis is null &&
            (usesAtomics || usesReadOnly || usesPointerComparison || hasInlineArrays || !allStandardBodies);
        if (lowerable.Count == 0)
        {
            if (runAddressConcurrently)
            {
                addresses = ImmutableArray.CreateBuilder<Diagnostic>();
                analysis = RunAddressAnalysis(addresses);
            }
            new CudaMemoryWarningAnalysis(this, memoryWarnings).Analyze();
            return;
        }
        if (runAddressConcurrently)
        {
            var concurrentAddresses = ImmutableArray.CreateBuilder<Diagnostic>();
            addresses = concurrentAddresses;
            CudaAddressAnalysis? concurrentAnalysis = null;
            Parallel.Invoke(
                () => LowerFunctionBodies(lowerable),
                () => concurrentAnalysis = RunAddressAnalysis(concurrentAddresses),
                () => new CudaMemoryWarningAnalysis(this, memoryWarnings).Analyze());
            analysis = concurrentAnalysis;
            return;
        }
        Parallel.Invoke(
            () => LowerFunctionBodies(lowerable),
            () => new CudaMemoryWarningAnalysis(this, memoryWarnings).Analyze());
    }

    private static ImmutableArray<CudaFunctionPlan> SortFunctions(List<CudaFunctionPlan> functions)
    {
        var count = functions.Count;
        if (count == 0)
            return [];
        if (count == 1)
            return [functions[0]];

        var indices = new int[count];
        for (var i = 0; i < count; i++)
            indices[i] = i;

        indices.AsSpan().Sort(new FunctionIndexComparer(functions));

        var builder = ImmutableArray.CreateBuilder<CudaFunctionPlan>(count);
        foreach (var index in indices)
            builder.Add(functions[index]);
        return builder.MoveToImmutable();
    }

    private bool HasAnyInlineArrayStruct()
    {
        foreach (var structure in Structs)
        {
            if (structure.InlineArrayLength > 0)
                return true;
            foreach (ref readonly var field in CollectionsMarshal.AsSpan(structure.Fields))
            {
                if (!field.Symbol.IsFixedSizeBuffer && field.InlineArrayLength > 0)
                    return true;
            }
        }
        return false;
    }

    private CudaAddressAnalysis RunAddressAnalysis(ImmutableArray<Diagnostic>.Builder addresses)
    {
        var analysis = new CudaAddressAnalysis(this, addresses);
        // The analysis asks for plans of calls too; only what the module and its lowering ask for counts below.
        _ = Interlocked.Increment(ref suppressCallPlanSideEffectsActiveCount);
        var previous = SuppressCallPlanSideEffectsLocal.Value;
        SuppressCallPlanSideEffectsLocal.Value = true;
        try
        {
            analysis.Analyze();
        }
        finally
        {
            SuppressCallPlanSideEffectsLocal.Value = previous;
            _ = Interlocked.Decrement(ref suppressCallPlanSideEffectsActiveCount);
        }
        return analysis;
    }

    private static bool HasStandardBodyOperation(CudaFunctionPlan function)
    {
        if (function.IsClosureFunction ||
            function.Syntax.InitializedRecord is not null ||
            function.Syntax.Node is not (MethodDeclarationSyntax or
                ConstructorDeclarationSyntax or
                OperatorDeclarationSyntax or
                ConversionOperatorDeclarationSyntax))
        {
            return false;
        }
        var operation = function.Syntax.GetRootMemberOperation(function.Model);
        while (operation?.Parent is { } parent)
            operation = parent;
        return operation is IMethodBodyOperation or IConstructorBodyOperation;
    }

    private void LowerFunctionBodies(List<CudaFunctionPlan> lowerable)
    {
        if (lowerable.Count < 2)
        {
            foreach (ref readonly var function in CollectionsMarshal.AsSpan(lowerable))
                function.Body = new CudaOperationLowerer(this, function, diagnostics).Lower();
            return;
        }

        var bodies = new CudaFunctionBodyIr?[lowerable.Count];
        var perFunctionDiagnostics = new ImmutableArray<Diagnostic>.Builder?[lowerable.Count];
        var perFunctionTypeKeys = new Dictionary<int, string>?[lowerable.Count];
        Parallel.For(0, lowerable.Count, index =>
        {
            var localDiagnostics = ImmutableArray.CreateBuilder<Diagnostic>();
            var previousDiagnostics = threadDiagnostics;
            var previousTypeKeys = threadUnsupportedTypeKeys;
            var previousReported = threadReportedTypes;
            threadDiagnostics = localDiagnostics;
            threadUnsupportedTypeKeys = null;
            threadReportedTypes = null;
            Dictionary<int, string>? localTypeKeys;
            try
            {
                bodies[index] = new CudaOperationLowerer(this, lowerable[index], localDiagnostics).Lower();
                localTypeKeys = threadUnsupportedTypeKeys;
            }
            finally
            {
                threadDiagnostics = previousDiagnostics;
                threadUnsupportedTypeKeys = previousTypeKeys;
                threadReportedTypes = previousReported;
            }
            if (localDiagnostics.Count > 0)
            {
                perFunctionDiagnostics[index] = localDiagnostics;
                perFunctionTypeKeys[index] = localTypeKeys;
            }
        });
        for (var index = 0; index < lowerable.Count; index++)
            lowerable[index].Body = bodies[index];
        MergeParallelDiagnostics(perFunctionDiagnostics, perFunctionTypeKeys);
    }

    private void MergeParallelDiagnostics(
        ImmutableArray<Diagnostic>.Builder?[] perFunctionDiagnostics,
        Dictionary<int, string>?[] perFunctionTypeKeys)
    {
        for (var index = 0; index < perFunctionDiagnostics.Length; index++)
        {
            var bucket = perFunctionDiagnostics[index];
            if (bucket is null || bucket.Count == 0)
                continue;
            var typeKeys = perFunctionTypeKeys[index];
            for (var diagIndex = 0; diagIndex < bucket.Count; diagIndex++)
            {
                if (typeKeys is not null &&
                    typeKeys.TryGetValue(diagIndex, out var typeKey) &&
                    !reportedTypes.Add(typeKey))
                {
                    continue;
                }
                diagnostics.Add(bucket[diagIndex]);
            }
        }
    }

    private void RegisterUnitMembers(
        CudaUnitPlan unit,
        List<CudaStructPlan> structures,
        List<CudaFunctionPlan> functions,
        List<CudaConstantArrayPlan> constants)
    {
        ValidateUnit(unit);
        foreach (var member in unit.Syntax.Members)
        {
            if (member is not (EnumDeclarationSyntax or DelegateDeclarationSyntax))
                RegisterUncalledKernels(unit.Model, member, functions);
            switch (member)
            {
                case StructDeclarationSyntax structure:
                    RegisterStruct(unit.Model, structure, structures);
                    break;
                case RecordDeclarationSyntax
                {
                    ClassOrStructKeyword.RawKind: (int)SyntaxKind.StructKeyword
                } record:
                    RegisterStruct(unit.Model, record, structures);
                    break;
                case MethodDeclarationSyntax method:
                    if ((method.AttributeLists.Count > 0 || method.Modifiers.Any(SyntaxKind.PartialKeyword)) &&
                        unit.Model.GetDeclaredSymbol(method) is { } methodSymbol &&
                        (method.TypeParameterList is null || HasAttribute(methodSymbol, GlobalAttributeName)) &&
                        HasCudaFunctionContract(methodSymbol))
                    {
                        RegisterFunction(
                            unit.Model,
                            CudaFunctionSource.Create(method),
                            functions,
                            isInferred: false);
                    }
                    break;
                case FieldDeclarationSyntax field:
                    if (field.AttributeLists.Count == 0)
                    {
                        TryRegisterPlainStaticReadOnlyScalar(unit.Model, field);
                    }
                    else if (HasCudaConstantContract(unit.Model, field))
                    {
                        if (ShouldRegisterConstantArray(unit.Model, field))
                            RegisterConstantArray(unit, field, constants);
                        else
                            RegisterDeviceVariable(unit.Model, field);
                    }
                    else if (HasDeviceVariableAttribute(unit.Model, field))
                    {
                        RegisterDeviceVariable(unit.Model, field);
                    }
                    break;
            }
        }
    }

    private bool HasErrors()
    {
        for (var index = 0; index < diagnostics.Count; index++)
        {
            if (diagnostics[index].Severity == DiagnosticSeverity.Error)
                return true;
        }
        return false;
    }

    /// <summary>The length of the array that a variable is declared with and keeps.</summary>
    public bool TryGetArrayLength(ILocalSymbol local, out int length)
    {
        CudaFixedLocalArrayPlan? array = null;
        foreach (var item in fixedLocalArrays.Values)
        {
            if (SymbolEqualityComparer.Default.Equals(item.Symbol, local))
            {
                array = item;
                break;
            }
        }
        length = array?.Length ?? 0;
        return array is not null && IsNeverRebound(local, GetSemanticModel(local.DeclaringSyntaxReferences[0].GetSyntax()));
    }

    /// <summary>What to compare with the rows of an array, for those that need more than one.</summary>
    public bool TryGetLoopRows(SyntaxNode creation, out ImmutableArray<CudaArrayHolder> holders) =>
        loopRows.TryGetValue(creation, out holders);

    /// <summary>Whether a variable is compared with the rows of an array, so it has to hold an address or nothing.</summary>
    public bool IsArrayHolder(ISymbol symbol) => arrayHolders.Contains(symbol);

    private void PlanLoopArrays(IReadOnlyDictionary<SyntaxNode, CudaLocalArrayUse> arrays)
    {
        var declared = new Dictionary<SyntaxNode, CudaFixedLocalArrayPlan>(
            fixedLocalArrays.Count,
            SyntaxNodeReferenceComparer.Instance);
        foreach (var (declaration, plan) in fixedLocalArrays)
        {
            var initializer = ((LocalDeclarationStatementSyntax)declaration).Declaration.Variables[0].Initializer!.Value;
            declared.Add(WithoutParentheses(initializer), plan);
        }
        foreach (var (creation, use) in arrays.OrderBy(static item => item.Key.SpanStart))
        {
            declared.TryGetValue(creation, out var array);
            if (array is not null)
                PlanDeclaredArray(creation, use, array);
            // Only an array of a declaration gets rows; a copy or an expanded argument is refused instead.
            else if (GetSemanticModel(creation) is { } creationModel &&
                !IsEmptyArray(creationModel.GetOperation(creation)) &&
                (IsLost(creation, use) ||
                    !CudaLoopArrays.Holders(creation, use, creationModel, GetElementType).IsEmpty))
            {
                ReportArrayEscape(creation, creation.ToString());
            }
        }
    }

    private void PlanDeclaredArray(SyntaxNode creation, CudaLocalArrayUse use, CudaFixedLocalArrayPlan array)
    {
        if (array.Length == 0)
            return;
        if (IsLost(creation, use))
        {
            ReportArrayEscape(creation, array.Symbol.Name);
            return;
        }

        var model = GetSemanticModel(creation);
        // Constants that nothing can write are the same every time, so one place for the whole call holds them. C#
        // keeps such a ReadOnlySpan for as long as it is used. A non-constant span of a collection expression also
        // reuses one storage array in C#, which must live at function scope when a holder outlives its step.
        var constant = array.IsReadOnly && !array.Initializers.IsEmpty &&
            array.Initializers.All(item => model.GetConstantValue(item).HasValue);
        var reuse = constant || use.ReusesMemory;
        var holders = CudaLoopArrays.Holders(creation, use, model, GetElementType);
        if (holders.IsEmpty)
            return;
        if (!reuse && holders.Any(item => item.Variable is { } variable && use.Moved.Contains(variable)))
        {
            ReportArrayEscape(creation, array.Symbol.Name);
            return;
        }

        var rows = reuse ? 1 : holders.Length + 1;
        var elements = (long)rows * (reuse ? array.Length : (long)array.Length + 1);
        if (elements > MaximumFixedLocalElementCount && !array.IsPointer)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.FixedLocalStorageLimit,
                creation.GetLocation(),
                array.Symbol.Name,
                elements,
                MaximumFixedLocalElementCount));
            return;
        }

        loopRows.Add(creation, reuse ? [] : holders);
        if (!reuse)
            arrayHolders.UnionWith(holders.Select(static item => item.Variable).OfType<ISymbol>());
    }

    // What cannot be counted matters where a later array can take the place of this one: in a loop, and in a local
    // function, which can run again while the variables of the method around it keep what it made.
    private static bool IsLost(SyntaxNode creation, CudaLocalArrayUse use) =>
        CudaLoopArrays.Repeats(creation) && (use.Uncounted || use.PassedOut) ||
        use.PassedOut && CudaLoopArrays.IsInLocalFunction(creation);

    private void ReportArrayEscape(SyntaxNode creation, string name) =>
        diagnostics.Add(Diagnostic.Create(CudaDiagnostics.LocalStorageEscape, creation.GetLocation(), name));

    public static ExpressionSyntax WithoutParentheses(ExpressionSyntax expression)
    {
        while (expression is ParenthesizedExpressionSyntax parenthesized)
            expression = parenthesized.Expression;
        return expression;
    }

    private static bool IsEmptyArray(IOperation? operation) => operation switch
    {
        ICollectionExpressionOperation { Elements.IsEmpty: true } => true,
        IArrayCreationOperation { DimensionSizes: [{ ConstantValue: { HasValue: true, Value: 0 } }] } => true,
        _ => false
    };

    private bool ShouldRegisterConstantArray(SemanticModel model, FieldDeclarationSyntax syntax)
    {
        if (syntax.Declaration.Variables.Count != 1)
            return syntax.Declaration.Type is ArrayTypeSyntax;
        var variable = syntax.Declaration.Variables[0];
        if (model.GetDeclaredSymbol(variable) is not IFieldSymbol { Type: IArrayTypeSymbol arrayType } symbol ||
            GetAttribute(symbol, ConstantAttributeName) is not { } constantAttribute)
        {
            return false;
        }
        if (GetOptionalNamedInt(constantAttribute, "Length") is not null)
            return false;
        if (symbol.IsStatic &&
            symbol.IsReadOnly &&
            arrayType.Rank == 1 &&
            arrayType.ElementType is { IsUnmanagedType: true, SpecialType: SpecialType.None, TypeKind: TypeKind.Struct })
        {
            return false;
        }
        return true;
    }

    private void RegisterConstantArray(
        CudaUnitPlan unit,
        FieldDeclarationSyntax syntax,
        List<CudaConstantArrayPlan> constants)
    {
        var hasConstantAttribute = syntax.Declaration.Variables
            .Select(variable => unit.Model.GetDeclaredSymbol(variable))
            .OfType<IFieldSymbol>()
            .Any(symbol => HasAttribute(symbol, ConstantAttributeName));
        if (!hasConstantAttribute)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedMember,
                syntax.GetLocation(),
                syntax.Kind().ToString()));
            return;
        }

        if (syntax.Declaration.Variables.Count != 1 ||
            syntax.Modifiers.Any(modifier => !ConstantFieldModifiers.Contains(modifier.Kind())) ||
            !syntax.Modifiers.Any(SyntaxKind.StaticKeyword) ||
            !syntax.Modifiers.Any(SyntaxKind.ReadOnlyKeyword) ||
            !HasOnlyAttributes(syntax.AttributeLists, ConstantAttributeName))
        {
            ReportInvalidStorage(syntax, "device constant array");
            return;
        }

        var variable = syntax.Declaration.Variables[0];
        if (unit.Model.GetDeclaredSymbol(variable) is not IFieldSymbol symbol)
            return;
        var name = RegisterIdentifier(
            symbol,
            variable.Identifier.ValueText,
            variable.Identifier.GetLocation());

        if (symbol.Type is not IArrayTypeSymbol { Rank: 1 } constantArray ||
            GetParameterClrType(constantArray.ElementType.SpecialType) is null)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidStorageType,
                syntax.Declaration.Type.GetLocation(),
                symbol.Type.ToDisplayString(),
                "device constant array"));
            return;
        }

        var constantElementType = ((IArrayTypeSymbol)symbol.Type).ElementType;
        if (!TryGetConstantValues(variable.Initializer?.Value, unit.Model, constantElementType, out var values) ||
            values.Length == 0)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidConstantInitializer,
                variable.Initializer?.GetLocation() ?? variable.GetLocation(),
                symbol.Name));
            return;
        }

        if (GetAttribute(symbol, ConstantAttributeName) is { } constantAttribute)
        {
            var declaredLength = GetOptionalNamedInt(constantAttribute, "Length");
            if (declaredLength is <= 0)
            {
                ReportInvalidDeviceVariable(variable, symbol.Name, "Length must be positive");
                return;
            }
            if (declaredLength is { } expected && expected != values.Length)
            {
                ReportInvalidDeviceVariable(
                    variable,
                    symbol.Name,
                    $"Length {expected} does not match initializer length {values.Length}");
                return;
            }
        }

        var constant = new CudaConstantArrayPlan(
            syntax,
            variable,
            symbol,
            name,
            constantElementType,
            FormatType(constantElementType, false, syntax.Declaration.Type.GetLocation()),
            values,
            false);
        constants.Add(constant);
        constantArrayPlans[symbol] = constant;
    }

    // Parameters are registered before any function: a function declared above a parameter may use it in a shape
    // position.
    private void RegisterParameters()
    {
        var parameters = new List<CudaParameterPlan>();
        foreach (var unit in Units)
        {
            foreach (var field in unit.Syntax.Members.OfType<FieldDeclarationSyntax>())
            {
                if (HasCudaParameterContract(unit.Model, field))
                    RegisterParameter(unit, field, parameters);
            }
        }
        Parameters = parameters
            .OrderBy(static parameter => parameter.ManagedName, StringComparer.Ordinal)
            .ToImmutableArray();
    }

    private bool HasCudaParameterContract(SemanticModel model, FieldDeclarationSyntax syntax) =>
        syntax.Declaration.Variables
            .Select(variable => model.GetDeclaredSymbol(variable))
            .OfType<IFieldSymbol>()
            .Any(symbol => GetAttribute(symbol, ParameterAttributeName) is not null);

    private static Type? GetParameterClrType(SpecialType type) => type switch
    {
        SpecialType.System_Boolean => typeof(bool),
        SpecialType.System_Byte => typeof(byte),
        SpecialType.System_SByte => typeof(sbyte),
        SpecialType.System_Int16 => typeof(short),
        SpecialType.System_UInt16 => typeof(ushort),
        SpecialType.System_Int32 => typeof(int),
        SpecialType.System_UInt32 => typeof(uint),
        SpecialType.System_Int64 => typeof(long),
        SpecialType.System_UInt64 => typeof(ulong),
        SpecialType.System_Single => typeof(float),
        SpecialType.System_Double => typeof(double),
        SpecialType.System_Char => typeof(char),
        _ => null
    };

    private static string GetParameterManagedName(IFieldSymbol field) =>
        field.ContainingType.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat) +
        "." + field.Name;

    private void RegisterParameter(
        CudaUnitPlan unit,
        FieldDeclarationSyntax syntax,
        List<CudaParameterPlan> parameters)
    {
        if (syntax.Declaration.Variables.Count != 1)
        {
            ReportInvalidStorage(syntax, "device parameter");
            return;
        }

        var variable = syntax.Declaration.Variables[0];
        if (unit.Model.GetDeclaredSymbol(variable) is not IFieldSymbol symbol)
            return;
        var arrayType = symbol.Type as IArrayTypeSymbol;
        var clrType = arrayType is { Rank: 1 }
            ? GetParameterClrType(arrayType.ElementType.SpecialType)
            : GetParameterClrType(symbol.Type.SpecialType);
        if (arrayType is not null && arrayType.Rank != 1)
            clrType = null;
        if (!symbol.IsStatic || symbol.IsConst || symbol.IsReadOnly || clrType is null)
        {
            ReportInvalidStorage(syntax, "device parameter");
            return;
        }

        var name = RegisterIdentifier(
            symbol,
            symbol.Name,
            variable.Identifier.GetLocation());
        var managedName = GetParameterManagedName(symbol);
        if (arrayType is not null)
        {
            RegisterArrayParameter(
                unit,
                syntax,
                variable,
                symbol,
                arrayType,
                clrType!,
                name,
                managedName,
                parameters);
            return;
        }

        var cudaType = FormatType(symbol.Type, false, syntax.Declaration.Type.GetLocation());

        object? value = null;
        if (options.Specializations.TryGetValue(managedName, out var specialized))
        {
            if (specialized is null || specialized.GetType() != clrType)
            {
                ReportSpecialization(
                    managedName,
                    specialized is null
                        ? "the value is null"
                        : $"the value has type '{specialized.GetType().Name}' but the parameter has type '{clrType.Name}'");
                return;
            }
            value = specialized;
        }
        else if (variable.Initializer is { } initializer &&
                 unit.Model.GetConstantValue(initializer.Value) is { HasValue: true, Value: { } constant })
        {
            value = clrType == typeof(char) || clrType == typeof(bool)
                ? constant
                : Convert.ChangeType(constant, clrType, System.Globalization.CultureInfo.InvariantCulture);
        }

        if (value is null)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.BakedParameterWithoutValue,
                variable.GetLocation(),
                managedName));
            return;
        }
        var literal = CudaOperationLowerer.FormatConstant(value, symbol.Type);

        var plan = new CudaParameterPlan(
            syntax,
            variable,
            symbol,
            name,
            managedName,
            cudaType,
            value,
            literal);
        parameters.Add(plan);
        parameterPlans[symbol] = plan;
    }

    private void RegisterArrayParameter(
        CudaUnitPlan unit,
        FieldDeclarationSyntax syntax,
        VariableDeclaratorSyntax variable,
        IFieldSymbol symbol,
        IArrayTypeSymbol arrayType,
        Type clrType,
        string name,
        string managedName,
        List<CudaParameterPlan> parameters)
    {
        var elementType = arrayType.ElementType;
        var elementCType = FormatType(elementType, false, syntax.Declaration.Type.GetLocation());
        ImmutableArray<object> values;
        if (options.Specializations.TryGetValue(managedName, out var specialized))
        {
            if (specialized is null || specialized.GetType() != clrType.MakeArrayType())
            {
                ReportSpecialization(
                    managedName,
                    specialized is null
                        ? "the value is null"
                        : $"the value has type '{specialized.GetType().Name}' but the parameter has type '{clrType.Name}[]'");
                return;
            }
            values = ((System.Collections.IEnumerable)specialized).Cast<object>().ToImmutableArray();
        }
        else if (variable.Initializer is null ||
                 !TryGetConstantValues(variable.Initializer.Value, unit.Model, elementType, out values))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.BakedParameterWithoutValue,
                variable.GetLocation(),
                managedName));
            return;
        }

        if (values.Length == 0)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidConstantInitializer,
                variable.Initializer?.GetLocation() ?? variable.GetLocation(),
                symbol.Name));
            return;
        }
        var literal = FormatConstantList(values, elementType);

        var plan = new CudaParameterPlan(
            syntax,
            variable,
            symbol,
            name,
            managedName,
            elementCType + "[]",
            values,
            literal,
            elementType,
            elementCType,
            values.Length);
        parameters.Add(plan);
        parameterPlans[symbol] = plan;
    }

    private void ReportSpecialization(string name, string reason) =>
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.InvalidSpecialization,
            Location.None,
            name,
            reason));

    private void ValidateSpecializationOptions()
    {
        if (options.Specializations.Count == 0)
            return;
        var parameterNames = new HashSet<string>(
            parameterPlans.Values.Select(static parameter => parameter.ManagedName),
            StringComparer.Ordinal);
        // A parameter that failed its own validation has no plan; it already has a diagnostic.
        foreach (var unit in Units)
        {
            foreach (var field in unit.Syntax.Members.OfType<FieldDeclarationSyntax>())
            {
                foreach (var variable in field.Declaration.Variables)
                {
                    if (unit.Model.GetDeclaredSymbol(variable) is IFieldSymbol symbol &&
                        GetAttribute(symbol, ParameterAttributeName) is not null)
                    {
                        parameterNames.Add(GetParameterManagedName(symbol));
                    }
                }
            }
        }

        foreach (var name in options.Specializations.Keys.OrderBy(static key => key, StringComparer.Ordinal))
        {
            if (!parameterNames.Contains(name))
                ReportSpecialization(name, "no parameter has this name");
        }
    }

    public bool TryGetCompileTimeInt(ExpressionSyntax expression, SemanticModel model, out int value) =>
        TryEvaluateInt(expression, model, out value);

    // Folds an int expression built from constants, baked parameters, parentheses, unary + and -, int casts and
    // the binary operators + - * / % << >> & | ^. Arithmetic is checked: an overflow or a division by zero is not
    // a constant.
    internal bool TryEvaluateInt(ExpressionSyntax expression, SemanticModel model, out int value)
    {
        value = 0;
        if (model.GetConstantValue(expression) is { HasValue: true, Value: int constant })
        {
            value = constant;
            return true;
        }

        switch (expression)
        {
            case ParenthesizedExpressionSyntax parenthesized:
                return TryEvaluateInt(parenthesized.Expression, model, out value);
            case IdentifierNameSyntax or MemberAccessExpressionSyntax:
                return TryGetBakedInt(expression, model, out value);
            case CastExpressionSyntax cast when
                model.GetTypeInfo(cast).Type?.SpecialType == SpecialType.System_Int32:
                return TryEvaluateInt(cast.Expression, model, out value);
            case PrefixUnaryExpressionSyntax unary when IsIntTyped(unary, model) &&
                TryEvaluateInt(unary.Operand, model, out var operand):
                return TryApplyUnary(unary.Kind(), operand, out value);
            case BinaryExpressionSyntax binary when IsIntTyped(binary, model) &&
                TryEvaluateInt(binary.Left, model, out var left) &&
                TryEvaluateInt(binary.Right, model, out var right):
                return TryApplyBinary(binary.Kind(), left, right, out value);
            default:
                return false;
        }
    }

    private static bool IsIntTyped(ExpressionSyntax expression, SemanticModel model) =>
        model.GetTypeInfo(expression).Type?.SpecialType == SpecialType.System_Int32;

    private bool TryGetBakedInt(ExpressionSyntax expression, SemanticModel model, out int value)
    {
        value = 0;
        if (expression is MemberAccessExpressionSyntax member &&
            model.GetSymbolInfo(expression).Symbol is IPropertySymbol
            {
                Name: "Length",
                ContainingType.SpecialType: SpecialType.System_Array
            } &&
            model.GetSymbolInfo(member.Expression).Symbol is IFieldSymbol arrayField &&
            parameterPlans.TryGetValue(arrayField, out var arrayParameter) &&
            arrayParameter is { IsArray: true })
        {
            value = arrayParameter.ArrayLength;
            return true;
        }

        if (expression is MemberAccessExpressionSyntax constantMember &&
            model.GetSymbolInfo(expression).Symbol is IPropertySymbol
            {
                Name: "Length",
                ContainingType.SpecialType: SpecialType.System_Array
            } &&
            model.GetSymbolInfo(constantMember.Expression).Symbol is IFieldSymbol constantField &&
            constantArrayPlans.TryGetValue(constantField, out var constantArray))
        {
            value = constantArray.Values.Length;
            return true;
        }

        if (model.GetSymbolInfo(expression).Symbol is not IFieldSymbol field ||
            !parameterPlans.TryGetValue(field, out var parameter))
        {
            return false;
        }

        switch (parameter.BakedValue)
        {
            case int number:
                value = number;
                return true;
            case short number:
                value = number;
                return true;
            case ushort number:
                value = number;
                return true;
            case sbyte number:
                value = number;
                return true;
            case byte number:
                value = number;
                return true;
            default:
                return false;
        }
    }

    private static bool TryApplyUnary(SyntaxKind kind, int operand, out int value)
    {
        value = 0;
        try
        {
            switch (kind)
            {
                case SyntaxKind.UnaryPlusExpression:
                    value = operand;
                    return true;
                case SyntaxKind.UnaryMinusExpression:
                    value = checked(-operand);
                    return true;
                default:
                    return false;
            }
        }
        catch (OverflowException)
        {
            return false;
        }
    }

    private static bool TryApplyBinary(SyntaxKind kind, int left, int right, out int value)
    {
        value = 0;
        try
        {
            switch (kind)
            {
                case SyntaxKind.AddExpression:
                    value = checked(left + right);
                    return true;
                case SyntaxKind.SubtractExpression:
                    value = checked(left - right);
                    return true;
                case SyntaxKind.MultiplyExpression:
                    value = checked(left * right);
                    return true;
                case SyntaxKind.DivideExpression:
                    value = checked(left / right);
                    return true;
                case SyntaxKind.ModuloExpression:
                    value = checked(left % right);
                    return true;
                case SyntaxKind.LeftShiftExpression:
                    value = left << (right & 31);
                    return true;
                case SyntaxKind.RightShiftExpression:
                    value = left >> (right & 31);
                    return true;
                case SyntaxKind.BitwiseAndExpression:
                    value = left & right;
                    return true;
                case SyntaxKind.BitwiseOrExpression:
                    value = left | right;
                    return true;
                case SyntaxKind.ExclusiveOrExpression:
                    value = left ^ right;
                    return true;
                default:
                    return false;
            }
        }
        catch (Exception exception) when (exception is OverflowException or DivideByZeroException)
        {
            return false;
        }
    }

    private void ValidateUnit(CudaUnitPlan unit)
    {
        var syntax = unit.Syntax;
        if (!syntax.Modifiers.Any(SyntaxKind.StaticKeyword) ||
            syntax.Modifiers.Any(modifier => !UnitModifiers.Contains(modifier.Kind())) ||
            syntax.TypeParameterList is not null ||
            syntax.BaseList is not null ||
            syntax.ConstraintClauses.Count != 0)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidTranslationUnit,
                syntax.Identifier.GetLocation(),
                syntax.Identifier.ValueText));
        }
    }

    // Device code finds the other methods of a nested type by their calls. Nothing calls a kernel.
    private void RegisterUncalledKernels(
        SemanticModel model,
        MemberDeclarationSyntax member,
        List<CudaFunctionPlan> functions)
    {
        if (member is TypeDeclarationSyntax type)
            RegisterNestedTypeKernels(model, type, functions);

        // A local function is no kernel of its own: CUDA has no kernel inside a function.
        ScanMemberForLocalKernels(model, member);
    }

    private void RegisterNestedTypeKernels(
        SemanticModel model,
        TypeDeclarationSyntax type,
        List<CudaFunctionPlan> functions)
    {
        foreach (var nested in type.Members)
        {
            if (nested is MethodDeclarationSyntax method)
            {
                if ((method.AttributeLists.Count > 0 || method.Modifiers.Any(SyntaxKind.PartialKeyword)) &&
                    model.GetDeclaredSymbol(method) is { } symbol &&
                    HasAttribute(symbol, GlobalAttributeName))
                {
                    RegisterFunction(model, CudaFunctionSource.Create(method), functions, isInferred: false);
                }
            }
            else if (nested is TypeDeclarationSyntax nestedType)
            {
                RegisterNestedTypeKernels(model, nestedType, functions);
            }
        }
    }

    private void ScanMemberForLocalKernels(SemanticModel model, MemberDeclarationSyntax member)
    {
        switch (member)
        {
            case BaseFieldDeclarationSyntax field:
                ScanVariableDeclarationForLocalKernels(model, field.Declaration);
                break;
            case ConstructorDeclarationSyntax constructor:
                if (constructor.Initializer is { } constructorInitializer)
                {
                    foreach (var argument in constructorInitializer.ArgumentList.Arguments)
                    {
                        if (argument.Expression is AnonymousFunctionExpressionSyntax initAnon)
                            ScanAnonymousFunctionForLocalKernels(model, initAnon);
                    }
                }
                if (constructor.Body is { } constructorBody)
                    ScanStatementForLocalKernels(model, constructorBody);
                else if (constructor.ExpressionBody?.Expression is AnonymousFunctionExpressionSyntax constructorAnon)
                    ScanAnonymousFunctionForLocalKernels(model, constructorAnon);
                break;
            case BaseMethodDeclarationSyntax method:
                if (method.Body is { } methodBody)
                    ScanStatementForLocalKernels(model, methodBody);
                else if (method.ExpressionBody?.Expression is AnonymousFunctionExpressionSyntax methodAnon)
                    ScanAnonymousFunctionForLocalKernels(model, methodAnon);
                break;
            case TypeDeclarationSyntax nestedType:
                foreach (var nestedMember in nestedType.Members)
                    ScanMemberForLocalKernels(model, nestedMember);
                break;
            case BasePropertyDeclarationSyntax property:
                ScanPropertyForLocalKernels(model, property);
                break;
            case EnumDeclarationSyntax or DelegateDeclarationSyntax:
                break;
            default:
                ScanFallbackLocalKernels(model, member);
                break;
        }
    }

    private void ScanPropertyForLocalKernels(SemanticModel model, BasePropertyDeclarationSyntax property)
    {
        if (property.AccessorList is { } accessorList)
        {
            foreach (var accessor in accessorList.Accessors)
            {
                if (accessor.Body is { } accessorBody)
                    ScanStatementForLocalKernels(model, accessorBody);
                else if (accessor.ExpressionBody?.Expression is AnonymousFunctionExpressionSyntax accessorAnon)
                    ScanAnonymousFunctionForLocalKernels(model, accessorAnon);
            }
        }
        if (property is PropertyDeclarationSyntax prop)
        {
            if (prop.ExpressionBody?.Expression is AnonymousFunctionExpressionSyntax propAnon)
                ScanAnonymousFunctionForLocalKernels(model, propAnon);
            if (prop.Initializer?.Value is AnonymousFunctionExpressionSyntax initAnon)
                ScanAnonymousFunctionForLocalKernels(model, initAnon);
        }
        else if (property is IndexerDeclarationSyntax indexer &&
            indexer.ExpressionBody?.Expression is AnonymousFunctionExpressionSyntax indexerAnon)
        {
            ScanAnonymousFunctionForLocalKernels(model, indexerAnon);
        }
    }

    private void ScanVariableDeclarationForLocalKernels(
        SemanticModel model,
        VariableDeclarationSyntax? declaration)
    {
        if (declaration is null)
            return;
        foreach (var variable in declaration.Variables)
        {
            if (variable.Initializer?.Value is AnonymousFunctionExpressionSyntax anon)
                ScanAnonymousFunctionForLocalKernels(model, anon);
        }
    }

    private void ScanAnonymousFunctionForLocalKernels(
        SemanticModel model,
        AnonymousFunctionExpressionSyntax anonymous)
    {
        if (anonymous.Body is BlockSyntax block)
            ScanStatementForLocalKernels(model, block);
        else if (anonymous.Body is AnonymousFunctionExpressionSyntax nested)
            ScanAnonymousFunctionForLocalKernels(model, nested);
    }

    private void ScanStatementForLocalKernels(SemanticModel model, StatementSyntax statement)
    {
        switch (statement)
        {
            case BlockSyntax block:
                foreach (var child in block.Statements)
                    ScanStatementForLocalKernels(model, child);
                break;
            case LocalFunctionStatementSyntax local:
                ReportLocalKernelIfGlobal(model, local);
                if (local.Body is { } localBody)
                    ScanStatementForLocalKernels(model, localBody);
                else if (local.ExpressionBody?.Expression is AnonymousFunctionExpressionSyntax localAnon)
                    ScanAnonymousFunctionForLocalKernels(model, localAnon);
                break;
            case LocalDeclarationStatementSyntax localDecl:
                ScanVariableDeclarationForLocalKernels(model, localDecl.Declaration);
                break;
            case ExpressionStatementSyntax exprStmt:
                if (exprStmt.Expression is AnonymousFunctionExpressionSyntax exprAnon)
                    ScanAnonymousFunctionForLocalKernels(model, exprAnon);
                break;
            case ReturnStatementSyntax returnStmt:
                if (returnStmt.Expression is AnonymousFunctionExpressionSyntax returnAnon)
                    ScanAnonymousFunctionForLocalKernels(model, returnAnon);
                break;
            case IfStatementSyntax ifStmt:
                ScanStatementForLocalKernels(model, ifStmt.Statement);
                if (ifStmt.Else is { } elseClause)
                    ScanStatementForLocalKernels(model, elseClause.Statement);
                break;
            case ForStatementSyntax forStmt:
                ScanVariableDeclarationForLocalKernels(model, forStmt.Declaration);
                ScanStatementForLocalKernels(model, forStmt.Statement);
                break;
            case CommonForEachStatementSyntax forEachStmt:
                ScanStatementForLocalKernels(model, forEachStmt.Statement);
                break;
            case WhileStatementSyntax whileStmt:
                ScanStatementForLocalKernels(model, whileStmt.Statement);
                break;
            case DoStatementSyntax doStmt:
                ScanStatementForLocalKernels(model, doStmt.Statement);
                break;
            default:
                ScanSecondaryStatementForLocalKernels(model, statement);
                break;
        }
    }

    private void ScanSecondaryStatementForLocalKernels(SemanticModel model, StatementSyntax statement)
    {
        switch (statement)
        {
            case SwitchStatementSyntax switchStmt:
                foreach (var section in switchStmt.Sections)
                {
                    foreach (var sectionStatement in section.Statements)
                        ScanStatementForLocalKernels(model, sectionStatement);
                }
                break;
            case TryStatementSyntax tryStmt:
                ScanStatementForLocalKernels(model, tryStmt.Block);
                foreach (var catchClause in tryStmt.Catches)
                    ScanStatementForLocalKernels(model, catchClause.Block);
                if (tryStmt.Finally is { } finallyClause)
                    ScanStatementForLocalKernels(model, finallyClause.Block);
                break;
            case UsingStatementSyntax usingStmt:
                ScanVariableDeclarationForLocalKernels(model, usingStmt.Declaration);
                ScanStatementForLocalKernels(model, usingStmt.Statement);
                break;
            case FixedStatementSyntax fixedStmt:
                ScanVariableDeclarationForLocalKernels(model, fixedStmt.Declaration);
                ScanStatementForLocalKernels(model, fixedStmt.Statement);
                break;
            case LockStatementSyntax lockStmt:
                ScanStatementForLocalKernels(model, lockStmt.Statement);
                break;
            case CheckedStatementSyntax checkedStmt:
                ScanStatementForLocalKernels(model, checkedStmt.Block);
                break;
            case UnsafeStatementSyntax unsafeStmt:
                ScanStatementForLocalKernels(model, unsafeStmt.Block);
                break;
            case LabeledStatementSyntax labeledStmt:
                ScanStatementForLocalKernels(model, labeledStmt.Statement);
                break;
            case YieldStatementSyntax yieldStmt:
                if (yieldStmt.Expression is AnonymousFunctionExpressionSyntax yieldAnon)
                    ScanAnonymousFunctionForLocalKernels(model, yieldAnon);
                break;
            case ThrowStatementSyntax throwStmt:
                if (throwStmt.Expression is AnonymousFunctionExpressionSyntax throwAnon)
                    ScanAnonymousFunctionForLocalKernels(model, throwAnon);
                break;
        }
    }

    private void ScanFallbackLocalKernels(SemanticModel model, MemberDeclarationSyntax member)
    {
        foreach (var local in member
                     .DescendantNodes(static node => node is not ExpressionSyntax || node is AnonymousFunctionExpressionSyntax)
                     .OfType<LocalFunctionStatementSyntax>())
        {
            ReportLocalKernelIfGlobal(model, local);
        }
    }

    private void ReportLocalKernelIfGlobal(SemanticModel model, LocalFunctionStatementSyntax local)
    {
        if (local.AttributeLists.Count > 0 &&
            model.GetDeclaredSymbol(local) is IMethodSymbol symbol &&
            HasAttribute(symbol, GlobalAttributeName))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedMember,
                local.Identifier.GetLocation(),
                symbol.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat)));
        }
    }

    private void RegisterStruct(
        SemanticModel model,
        TypeDeclarationSyntax syntax,
        ICollection<CudaStructPlan> structures,
        INamedTypeSymbol? constructedSymbol = null)
    {
        if (model.GetDeclaredSymbol(syntax) is not INamedTypeSymbol definitionSymbol)
            return;

        var symbol = constructedSymbol ?? definitionSymbol;
        if (structPlans.ContainsKey(symbol))
            return;

        var externalAttribute = GetAttribute(symbol, ExternalAttributeName);
        if (externalAttribute is not null && GetNamedBoolean(
                externalAttribute,
                nameof(CudaExternalAttribute.IsPure),
                false))
        {
            ReportUnsupportedSyntax(syntax);
        }
        var sourceName = symbol.IsGenericType
            ? CreateInferredTypeName(symbol)
            : syntax.Identifier.ValueText;
        var name = RegisterIdentifier(symbol, sourceName, syntax.Identifier.GetLocation());
        var structure = new CudaStructPlan(
            syntax,
            symbol,
            definitionSymbol,
            model,
            name,
            externalAttribute is not null);
        structures.Add(structure);
        structPlans[symbol] = structure;
        structPlansByDefinition.TryAdd(definitionSymbol, structure);
        if (syntax is RecordDeclarationSyntax record)
            RegisterPositionalRecordProperties(structure, record);
    }

    private void DiscoverReachableStructs(
        List<CudaFunctionPlan> functions,
        ICollection<CudaStructPlan> structures)
    {
        var queue = new Queue<ITypeSymbol>();
        var visited = new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
        foreach (ref readonly var variable in CollectionsMarshal.AsSpan(pendingDeviceVariables))
            EnqueueStructCandidate(variable.ElementType ?? variable.Symbol.Type, queue, visited);
        foreach (ref readonly var function in CollectionsMarshal.AsSpan(functions))
            EnqueueFunctionStructCandidates(function, queue, visited);

        while (queue.Count > 0)
        {
            var type = queue.Dequeue();
            switch (type)
            {
                case IPointerTypeSymbol pointer:
                    EnqueueStructCandidate(pointer.PointedAtType, queue, visited);
                    continue;
                case IArrayTypeSymbol array:
                    EnqueueStructCandidate(array.ElementType, queue, visited);
                    continue;
                case INamedTypeSymbol named when named.IsGenericType:
                    foreach (var argument in named.TypeArguments)
                        EnqueueStructCandidate(argument, queue, visited);
                    break;
            }

            if (type is not INamedTypeSymbol { TypeKind: TypeKind.Struct } structure ||
                structure.SpecialType != SpecialType.None ||
                CudaFunctionsMetadata.IsFunctionsNamedType(structure) ||
                structPlans.ContainsKey(structure))
            {
                continue;
            }

            var declaration = FindStructDeclaration(structure);
            if (declaration is null)
                continue;

            RegisterStruct(
                GetSemanticModel(declaration),
                declaration,
                structures,
                constructedSymbol: structure);
            EnqueueStructMemberTypes(structure, queue, visited);
        }
    }

    private static void EnqueueStructCandidate(
        ITypeSymbol type,
        Queue<ITypeSymbol> queue,
        HashSet<ITypeSymbol> visited)
    {
        if (!IsPrimitiveNonGenericType(type) && visited.Add(type))
            queue.Enqueue(type);
    }

    private void EnqueueFunctionStructCandidates(
        CudaFunctionPlan function,
        Queue<ITypeSymbol> queue,
        HashSet<ITypeSymbol> visited)
    {
        EnqueueStructCandidate(function.Symbol.ReturnType, queue, visited);
        foreach (var parameter in function.Symbol.Parameters)
            EnqueueStructCandidate(parameter.Type, queue, visited);

        if (function.HasAsmAttribute)
            return;

        var hasTypeParameters = HasTypeParameters(function);
        foreach (var operationType in function.Syntax.GetNonPrimitiveTypes(function.Model))
        {
            var resolved = hasTypeParameters ? SubstituteType(operationType, function) : operationType;
            EnqueueStructCandidate(resolved, queue, visited);
        }

        foreach (var invocation in function.Syntax.GetCallSites(function.Model))
        {
            var target = invocation.TargetMethod;
            if (target.IsGenericMethod &&
                CudaFunctionsMetadata.IsInFunctionsNamespace(target.ContainingType) &&
                CudaFunctionsMetadata.TryGetMethodCallPlan(target, out var functionsCall) &&
                functionsCall.Name is "sizeof" or "std::is_standard_layout_v" or "std::is_layout_compatible_v")
            {
                foreach (var argument in target.TypeArguments)
                {
                    var resolved = hasTypeParameters ? SubstituteType(argument, function) : argument;
                    EnqueueStructCandidate(resolved, queue, visited);
                }
            }
        }
    }

    private static void EnqueueStructMemberTypes(
        INamedTypeSymbol structure,
        Queue<ITypeSymbol> queue,
        HashSet<ITypeSymbol> visited)
    {
        var members = structure.GetMembers();
        foreach (var member in members)
        {
            if (member is IFieldSymbol { IsStatic: false } field)
                EnqueueStructCandidate(field.Type, queue, visited);
        }
        foreach (var member in members)
        {
            if (member is IPropertySymbol { IsStatic: false } property)
                EnqueueStructCandidate(property.Type, queue, visited);
        }
    }

    private static TypeDeclarationSyntax? FindStructDeclaration(INamedTypeSymbol structure)
    {
        var references = structure.DeclaringSyntaxReferences;
        if (references.IsEmpty)
            return null;
        if (references.Length == 1)
            return TryAsStructDeclaration(references[0].GetSyntax());

        return references
            .OrderBy(static reference => reference.SyntaxTree.FilePath, StringComparer.Ordinal)
            .ThenBy(static reference => reference.Span.Start)
            .Select(static reference => TryAsStructDeclaration(reference.GetSyntax()))
            .FirstOrDefault(static candidate => candidate is not null);
    }

    private static TypeDeclarationSyntax? TryAsStructDeclaration(SyntaxNode node) =>
        node is StructDeclarationSyntax ||
        node is RecordDeclarationSyntax
        {
            ClassOrStructKeyword.RawKind: (int)SyntaxKind.StructKeyword
        }
            ? (TypeDeclarationSyntax)node
            : null;

    private static bool IsPrimitiveNonGenericType(ITypeSymbol type) =>
        type.SpecialType is
            SpecialType.System_Void or
            SpecialType.System_Boolean or
            SpecialType.System_Char or
            SpecialType.System_SByte or
            SpecialType.System_Byte or
            SpecialType.System_Int16 or
            SpecialType.System_UInt16 or
            SpecialType.System_Int32 or
            SpecialType.System_UInt32 or
            SpecialType.System_Int64 or
            SpecialType.System_UInt64 or
            SpecialType.System_Single or
            SpecialType.System_Double or
            SpecialType.System_Decimal or
            SpecialType.System_String or
            SpecialType.System_Object or
            SpecialType.System_IntPtr or
            SpecialType.System_UIntPtr;

    private void RegisterFunction(
        SemanticModel model,
        CudaFunctionSource syntax,
        List<CudaFunctionPlan> functions,
        bool isInferred,
        IMethodSymbol? constructedSymbol = null,
        bool registerBodyNow = false)
    {
        var definitionSymbol = model.GetDeclaredSymbol(syntax.Node) as IMethodSymbol ??
            constructedSymbol?.OriginalDefinition;
        if (definitionSymbol is null)
            return;
        definitionSymbol = NormalizeMethod(definitionSymbol);
        var symbol = NormalizeMethod(constructedSymbol ?? definitionSymbol);
        if (functionPlans.ContainsKey(symbol))
            return;

        var externalAttribute = GetAttribute(symbol, ExternalAttributeName);
        var externalDevice = GetAttribute(symbol, ExternalDeviceAttributeName);
        var external = externalAttribute is not null || externalDevice is not null;
        var device = GetAttribute(symbol, DeviceAttributeName);
        var global = GetAttribute(symbol, GlobalAttributeName);
        var kind = isInferred || device is not null || externalDevice is not null
            ? CudaFunctionKind.Device
            : global is not null
                ? CudaFunctionKind.Global
                : CudaFunctionKind.External;
        var namingAttribute = device ?? global ?? externalDevice;
        var name = isInferred || (symbol.IsGenericMethod && !external)
            ? CreateInferredFunctionName(symbol)
            : DeclaredFunctionName(symbol, namingAttribute, external);
        var location = namingAttribute is null
            ? syntax.Identifier.GetLocation()
            : GetNameLocation(symbol, namingAttribute);
        name = RegisterIdentifier(symbol, name, location);
        var externC = global is not null &&
            GetNamedBoolean(global, nameof(CudaGlobalAttribute.ExternC), true);
        var function = new CudaFunctionPlan(
            syntax,
            symbol,
            definitionSymbol,
            model,
            name,
            kind,
            externC,
            external,
            (externalAttribute ?? externalDevice) is { } purityAttribute && GetNamedBoolean(
                purityAttribute,
                nameof(CudaExternalAttribute.IsPure),
                false),
            externalDevice is not null,
            device is not null,
            global is not null,
            externalDevice is not null,
            isInferred)
        {
            HasAsmAttribute = GetAttribute(symbol, AsmAttributeName) is not null,
            IsTile = HasTileFlag(global, device)
        };
        functions.Add(function);
        functionPlans[symbol] = function;
        plannedFunctionDefinitions.Add(definitionSymbol);
        if (function.IsTile)
            hasTileFunctions = true;
        if (IsPlainExternal(function))
            hasPlainExternalFunctions = true;
        if (function.IsClosureFunction)
            hasClosureFunctions = true;

        RegisterFunctionParameterIdentifiers(syntax, symbol, definitionSymbol);
        if (registerBodyNow)
        {
            WarmFunctionOperations(function);
            RegisterFunctionBodyDeclarations(function);
        }
    }

    private void RegisterFunctionParameterIdentifiers(
        CudaFunctionSource syntax,
        IMethodSymbol symbol,
        IMethodSymbol definitionSymbol)
    {
        if (symbol.Parameters.IsEmpty)
            return;

        var valueNames = new Dictionary<string, (ISymbol Symbol, Location Location, bool Mangled)>(
            symbol.Parameters.Length,
            StringComparer.Ordinal);
        foreach (var parameter in symbol.Parameters)
        {
            var parameterSyntax = syntax.ParameterList.Parameters[parameter.Ordinal];
            var rawName = parameterSyntax.Identifier.ValueText;
            var parameterLocation = parameterSyntax.Identifier.GetLocation();
            var parameterName = RegisterIdentifier(parameter, rawName, parameterLocation);
            RecordFunctionIdentifier(valueNames, parameter, rawName, parameterName, parameterLocation);
            identifierNames[definitionSymbol.Parameters[parameter.Ordinal]] = parameterName;
        }
    }

    private void RegisterFunctionBodyDeclarations(List<CudaFunctionPlan> functions)
    {
        foreach (ref readonly var function in CollectionsMarshal.AsSpan(functions))
            RegisterFunctionBodyDeclarations(function);
    }

    private void RegisterFunctionBodyDeclarations(CudaFunctionPlan function)
    {
        if (function.IsExternal || function.HasAsmAttribute)
            return;

        var localDeclarations = function.Syntax.GetLocalDeclarationOperations(function.Model);
        if (localDeclarations.IsEmpty)
            return;

        var valueNames = CreateParameterValueNames(function);
        List<(ILocalSymbol Local, string RawName, Location Location)>? loops = null;
        List<(ILabelSymbol Label, string RawName, Location Location)>? labels = null;
        List<(LocalDeclarationStatementSyntax Declaration, ILocalSymbol Local)>? fixedArrayCandidates = null;
        List<(ILocalSymbol Local, string RawName, Location Location)>? designations = null;

        foreach (var operation in localDeclarations)
        {
            switch (operation)
            {
                case IVariableDeclaratorOperation declarator:
                    CollectVariableDeclarator(declarator, valueNames, ref loops, ref fixedArrayCandidates);
                    break;
                case IForEachLoopOperation forEachLoop:
                    CollectForEachLoopLocals(forEachLoop, ref loops, ref designations);
                    break;
                case ILabeledOperation labeled:
                    CollectLabeledOperation(labeled, ref labels);
                    break;
                case IDeclarationExpressionOperation declarationExpression:
                    CollectDeclarationExpressionLocals(declarationExpression.Expression, ref designations);
                    break;
                case IDeclarationPatternOperation { DeclaredSymbol: ILocalSymbol declaredLocal } pattern:
                    AddDesignationLocal(declaredLocal, pattern.Syntax, ref designations);
                    break;
                case IRecursivePatternOperation { DeclaredSymbol: ILocalSymbol recursiveLocal } recursivePattern:
                    AddDesignationLocal(recursiveLocal, recursivePattern.Syntax, ref designations);
                    break;
                case IListPatternOperation { DeclaredSymbol: ILocalSymbol listLocal } listPattern:
                    AddDesignationLocal(listLocal, listPattern.Syntax, ref designations);
                    break;
                case ILocalReferenceOperation { IsDeclaration: true } localReference:
                    AddDesignationLocal(localReference.Local, localReference.Syntax, ref designations);
                    break;
            }
        }

        RegisterDeferredBodyDeclarations(
            function.Model,
            loops,
            labels,
            fixedArrayCandidates,
            designations,
            valueNames);
    }

    private Dictionary<string, (ISymbol Symbol, Location Location, bool Mangled)> CreateParameterValueNames(
        CudaFunctionPlan function)
    {
        var valueNames = new Dictionary<string, (ISymbol Symbol, Location Location, bool Mangled)>(
            function.Symbol.Parameters.Length,
            StringComparer.Ordinal);
        foreach (var parameter in function.Symbol.Parameters)
        {
            var parameterSyntax = function.Syntax.ParameterList.Parameters[parameter.Ordinal];
            var rawName = parameterSyntax.Identifier.ValueText;
            var emitted = GetIdentifier(parameter);
            if (string.Equals(emitted, "csharp2cuda_invalid_identifier", StringComparison.Ordinal))
                continue;
            var mangled = !string.Equals(rawName, emitted, StringComparison.Ordinal);
            valueNames.TryAdd(emitted, (parameter, parameterSyntax.Identifier.GetLocation(), mangled));
        }
        return valueNames;
    }

    private void CollectVariableDeclarator(
        IVariableDeclaratorOperation declarator,
        Dictionary<string, (ISymbol Symbol, Location Location, bool Mangled)> valueNames,
        ref List<(ILocalSymbol Local, string RawName, Location Location)>? loops,
        ref List<(LocalDeclarationStatementSyntax Declaration, ILocalSymbol Local)>? fixedArrayCandidates)
    {
        var local = declarator.Symbol;
        if (declarator.Syntax is ForEachStatementSyntax loop)
        {
            (loops ??= []).Add((local, loop.Identifier.ValueText, loop.Identifier.GetLocation()));
            return;
        }

        if (declarator.Syntax is VariableDeclaratorSyntax variable)
        {
            var rawName = variable.Identifier.ValueText;
            var variableLocation = variable.Identifier.GetLocation();
            var emitted = RegisterIdentifier(local, rawName, variableLocation);
            RecordFunctionIdentifier(valueNames, local, rawName, emitted, variableLocation);

            if (variable.Initializer?.Value is StackAllocArrayCreationExpressionSyntax or
                    ArrayCreationExpressionSyntax or
                    ImplicitArrayCreationExpressionSyntax or
                    CollectionExpressionSyntax &&
                variable.Parent?.Parent is LocalDeclarationStatementSyntax declaration &&
                declaration.Declaration.Variables.Count == 1 &&
                declaration.Declaration.Type is not IdentifierNameSyntax { Identifier.ValueText: "var" } &&
                TryGetFixedArrayElementType(local.Type, out _, out _))
            {
                (fixedArrayCandidates ??= []).Add((declaration, local));
            }
            return;
        }

        var fallbackName = local.Name;
        var fallbackLocation = local.Locations.Length > 0 ? local.Locations[0] : declarator.Syntax.GetLocation();
        var fallbackEmitted = RegisterIdentifier(local, fallbackName, fallbackLocation);
        RecordFunctionIdentifier(valueNames, local, fallbackName, fallbackEmitted, fallbackLocation);
    }

    private static void CollectForEachLoopLocals(
        IForEachLoopOperation forEachLoop,
        ref List<(ILocalSymbol Local, string RawName, Location Location)>? loops,
        ref List<(ILocalSymbol Local, string RawName, Location Location)>? designations)
    {
        if (forEachLoop.Syntax is ForEachStatementSyntax loopSyntax)
        {
            var loopLocal = forEachLoop.LoopControlVariable is IVariableDeclaratorOperation declarator
                ? declarator.Symbol
                : forEachLoop.Locals.Length > 0
                    ? forEachLoop.Locals[0]
                    : null;
            if (loopLocal is not null)
                (loops ??= []).Add((loopLocal, loopSyntax.Identifier.ValueText, loopSyntax.Identifier.GetLocation()));
            return;
        }

        CollectDeclarationExpressionLocals(forEachLoop.LoopControlVariable, ref designations);
        foreach (var local in forEachLoop.Locals)
            AddDesignationLocal(local, forEachLoop.Syntax, ref designations);
    }

    private static void CollectLabeledOperation(
        ILabeledOperation labeled,
        ref List<(ILabelSymbol Label, string RawName, Location Location)>? labels)
    {
        if (labeled.Syntax is LabeledStatementSyntax labeledSyntax)
        {
            (labels ??= []).Add((
                labeled.Label,
                labeledSyntax.Identifier.ValueText,
                labeledSyntax.Identifier.GetLocation()));
        }
    }

    private static void CollectDeclarationExpressionLocals(
        IOperation? operation,
        ref List<(ILocalSymbol Local, string RawName, Location Location)>? designations)
    {
        switch (operation)
        {
            case ILocalReferenceOperation { IsDeclaration: true } localRef:
                AddDesignationLocal(localRef.Local, localRef.Syntax, ref designations);
                break;
            case IDeclarationExpressionOperation nested:
                CollectDeclarationExpressionLocals(nested.Expression, ref designations);
                break;
            case ITupleOperation tuple:
                foreach (var element in tuple.Elements)
                    CollectDeclarationExpressionLocals(element, ref designations);
                break;
        }
    }

    private static void AddDesignationLocal(
        ILocalSymbol local,
        SyntaxNode operationSyntax,
        ref List<(ILocalSymbol Local, string RawName, Location Location)>? designations)
    {
        var (rawName, location) = GetDesignationNameAndLocation(local, operationSyntax);
        (designations ??= []).Add((local, rawName, location));
    }

    private static (string RawName, Location Location) GetDesignationNameAndLocation(
        ILocalSymbol local,
        SyntaxNode operationSyntax)
    {
        var designation = operationSyntax switch
        {
            SingleVariableDesignationSyntax single => single,
            DeclarationPatternSyntax { Designation: SingleVariableDesignationSyntax single } => single,
            VarPatternSyntax { Designation: SingleVariableDesignationSyntax single } => single,
            RecursivePatternSyntax { Designation: SingleVariableDesignationSyntax single } => single,
            ListPatternSyntax { Designation: SingleVariableDesignationSyntax single } => single,
            DeclarationExpressionSyntax { Designation: SingleVariableDesignationSyntax single } => single,
            _ => local.DeclaringSyntaxReferences.Length > 0
                ? local.DeclaringSyntaxReferences[0].GetSyntax() as SingleVariableDesignationSyntax
                : null
        };
        if (designation is not null)
            return (designation.Identifier.ValueText, designation.Identifier.GetLocation());
        return (local.Name, local.Locations.Length > 0 ? local.Locations[0] : operationSyntax.GetLocation());
    }

    private void RecordFunctionIdentifier(
        Dictionary<string, (ISymbol Symbol, Location Location, bool Mangled)> map,
        ISymbol symbol,
        string rawName,
        string emittedName,
        Location location)
    {
        if (string.Equals(emittedName, "csharp2cuda_invalid_identifier", StringComparison.Ordinal))
            return;
        var mangled = !string.Equals(rawName, emittedName, StringComparison.Ordinal);
        if (map.TryGetValue(emittedName, out var prior))
        {
            if (!SymbolEqualityComparer.Default.Equals(prior.Symbol, symbol) && (prior.Mangled || mangled))
                ReportCollision(emittedName, location, prior.Location);
            return;
        }
        map[emittedName] = (symbol, location, mangled);
    }

    private void RegisterDeferredBodyDeclarations(
        SemanticModel model,
        List<(ILocalSymbol Local, string RawName, Location Location)>? loops,
        List<(ILabelSymbol Label, string RawName, Location Location)>? labels,
        List<(LocalDeclarationStatementSyntax Declaration, ILocalSymbol Local)>? fixedArrayCandidates,
        List<(ILocalSymbol Local, string RawName, Location Location)>? designations,
        Dictionary<string, (ISymbol Symbol, Location Location, bool Mangled)> valueNames)
    {
        HashSet<ISymbol>? registeredSymbols = null;
        if (loops is not null)
        {
            registeredSymbols = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            foreach (ref readonly var loop in CollectionsMarshal.AsSpan(loops))
            {
                if (!registeredSymbols.Add(loop.Local))
                    continue;
                var emitted = RegisterIdentifier(loop.Local, loop.RawName, loop.Location);
                RecordFunctionIdentifier(valueNames, loop.Local, loop.RawName, emitted, loop.Location);
            }
        }
        if (labels is not null)
        {
            var labelNames = new Dictionary<string, (ISymbol Symbol, Location Location, bool Mangled)>(
                StringComparer.Ordinal);
            var registeredLabels = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            foreach (ref readonly var labeled in CollectionsMarshal.AsSpan(labels))
            {
                if (!registeredLabels.Add(labeled.Label))
                    continue;
                var emitted = RegisterIdentifier(labeled.Label, labeled.RawName, labeled.Location);
                RecordFunctionIdentifier(labelNames, labeled.Label, labeled.RawName, emitted, labeled.Location);
            }
        }
        if (fixedArrayCandidates is not null)
        {
            foreach (ref readonly var candidate in CollectionsMarshal.AsSpan(fixedArrayCandidates))
            {
                if (!fixedLocalArrays.ContainsKey(candidate.Declaration) &&
                    TryCreateFixedLocalArrayPlan(candidate.Declaration, candidate.Local, model, out var fixedArray))
                {
                    fixedLocalArrays.Add(candidate.Declaration, fixedArray);
                }
            }
        }
        if (designations is not null)
        {
            registeredSymbols ??= new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            foreach (ref readonly var designation in CollectionsMarshal.AsSpan(designations))
            {
                if (!registeredSymbols.Add(designation.Local))
                    continue;
                var emitted = RegisterIdentifier(designation.Local, designation.RawName, designation.Location);
                RecordFunctionIdentifier(valueNames, designation.Local, designation.RawName, emitted, designation.Location);
            }
        }
    }

    private void ValidateStruct(CudaStructPlan structure)
    {
        var syntax = structure.Syntax;
        var invalidDeclarationShape = syntax switch
        {
            StructDeclarationSyntax { ParameterList: not null } => true,
            RecordDeclarationSyntax record => !record.ClassOrStructKeyword.IsKind(SyntaxKind.StructKeyword),
            _ => false
        };
        if (!structure.IsExternal && !structure.Symbol.IsUnmanagedType)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidStructureLayout,
                syntax.Identifier.GetLocation(),
                structure.Symbol.ToDisplayString(),
                "the structure contains managed storage"));
        }
        if (syntax.Modifiers.Any(modifier => !StructModifiers.Contains(modifier.Kind())) ||
            invalidDeclarationShape ||
            !HasOnlyAttributes(syntax.AttributeLists, structure.Symbol, StructAllowedAttributes))
        {
            ReportUnsupportedSyntax(syntax);
        }

        ValidateFunctionsStructAlign(structure);

        if (structure.Symbol.IsGenericType &&
            structure.Symbol.TypeArguments.Any(static type =>
                type.TypeKind is TypeKind.TypeParameter or TypeKind.Error ||
                !type.IsUnmanagedType))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidGenericConstruction,
                syntax.Identifier.GetLocation(),
                structure.Symbol.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat)));
        }

        ValidateInlineArrayStruct(structure);

        // Checked here and not at registration: a type this names can be registered after the record.
        foreach (var property in structure.Properties.Where(static property => property.Declaration is ParameterSyntax))
            FormatType(property.Symbol.Type, false, property.TypeSyntax.GetLocation());
        foreach (var member in syntax.Members)
            ValidateStructMember(structure, member);
    }

    private static IFieldSymbol? FindInstanceField(INamedTypeSymbol symbol)
    {
        foreach (var member in symbol.GetMembers())
        {
            if (member is IFieldSymbol { IsStatic: false } candidate)
                return candidate;
        }

        return null;
    }
    private void ValidateInlineArrayStruct(CudaStructPlan structure)
    {
        var attribute = symbols.GetInlineArrayStructAttribute(structure.Symbol);
        if (attribute is null)
            return;
        structure.IsInlineArray = true;

        var name = structure.Symbol.ToDisplayString();
        var location = structure.Syntax.Identifier.GetLocation();
        var valid = true;
        if (symbols.GetStructLayoutAttribute(structure.Symbol) is
            { ConstructorArguments: [{ Value: int layoutKind and not 0 }] })
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidInlineArrayLayout,
                location,
                name,
                layoutKind switch { 2 => "explicit", 3 => "automatic", _ => "unsupported" }));
            valid = false;
        }

        var length = attribute.ConstructorArguments is [{ Value: int declaredLength }]
            ? declaredLength
            : 0;
        valid &= ValidateInlineArrayLength(name, length, location);

        var element = FindInstanceField(structure.Symbol);
        if (element is null)
        {
            ReportUnsupportedSyntax(structure.Syntax);
            valid = false;
        }
        else if (!IsSupportedInlineArrayStructElement(element.Type))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidInlineArrayElement,
                location,
                name,
                element.Type.ToDisplayString()));
            valid = false;
        }

        structure.InlineArrayLength = valid ? length : 0;
    }

    private bool ValidateInlineArrayLength(string name, int length, Location location)
    {
        if (length <= 0)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidInlineArrayLength,
                location,
                name,
                length));
            return false;
        }
        return true;
    }

    private void ValidateStructMember(CudaStructPlan structure, MemberDeclarationSyntax member)
    {
        if (member is OperatorDeclarationSyntax or ConversionOperatorDeclarationSyntax or IndexerDeclarationSyntax)
            return;

        if (member is BaseMethodDeclarationSyntax method &&
            structure.Model.GetDeclaredSymbol(method) is IMethodSymbol { MethodKind: not MethodKind.StaticConstructor })
        {
            return;
        }

        if (member is PropertyDeclarationSyntax property)
        {
            if (TryRegisterAutoProperty(structure, property))
                return;
            // An initializer of a property with accessors of its own would set storage that is not translated.
            if (property.Initializer is null &&
                structure.Model.GetDeclaredSymbol(property) is IPropertySymbol propertySymbol &&
                (IsPlannedProperty(propertySymbol) || !HasBackingField(structure, propertySymbol)))
            {
                return;
            }
        }

        if (member is not FieldDeclarationSyntax field ||
            field.Declaration.Variables.Count != 1)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedMember,
                member.GetLocation(),
                member.Kind().ToString()));
            return;
        }

        RegisterStructField(structure, field);
    }

    private static bool HasBackingField(CudaStructPlan structure, IPropertySymbol property) =>
        structure.DefinitionSymbol.GetMembers()
            .OfType<IFieldSymbol>()
            .Any(field => SymbolEqualityComparer.Default.Equals(field.AssociatedSymbol, property));

    private int ResolveStructFieldInlineArray(CudaStructPlan structure, FieldDeclarationSyntax field, IFieldSymbol symbol)
    {
        if (symbol.IsFixedSizeBuffer)
        {
            if (!structure.IsExternal &&
                symbol.Type is IPointerTypeSymbol fixedPointer &&
                IsSupportedInlineArrayElement(fixedPointer.PointedAtType))
            {
                if (ValidateInlineArrayLength(symbol.Name, symbol.FixedSize, field.GetLocation()))
                {
                    FormatType(fixedPointer.PointedAtType, false, field.Declaration.Type.GetLocation());
                    return symbol.FixedSize;
                }
                return 0;
            }
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidInlineArray,
                field.GetLocation(),
                symbol.Name));
            return 0;
        }
        if (structure.IsInlineArray && !symbol.IsStatic)
        {
            if (structure.InlineArrayLength > 0)
                FormatType(symbol.Type, false, field.Declaration.Type.GetLocation());
            return structure.InlineArrayLength;
        }
        FormatType(symbol.Type, false, field.Declaration.Type.GetLocation());
        return 0;
    }

    private void RegisterStructField(CudaStructPlan structure, FieldDeclarationSyntax field)
    {
        if (HasDeviceVariableAttribute(structure.Model, field))
        {
            RegisterDeviceVariable(structure.Model, field);
            return;
        }
        if (TryRegisterPlainStaticReadOnlyScalar(structure.Model, field))
            return;
        if (field.Modifiers.Any(modifier => !FieldModifiers.Contains(modifier.Kind())) ||
            !HasOnlyAttributes(field.AttributeLists, FieldAllowedAttributes))
        {
            ReportUnsupportedSyntax(field);
        }

        var variable = field.Declaration.Variables[0];
        if (structure.Model.GetDeclaredSymbol(variable) is not IFieldSymbol definitionField)
            return;
        var symbol = structure.Symbol.GetMembers(definitionField.Name)
            .OfType<IFieldSymbol>()
            .FirstOrDefault(candidate => SymbolEqualityComparer.Default.Equals(
                candidate.OriginalDefinition,
                definitionField)) ?? definitionField;
        if (structure.IsInlineArray &&
            !symbol.IsStatic &&
            CudaIdentifier.IsValidInlineArrayElement(variable.Identifier.ValueText))
        {
            // The element field of an [InlineArray] structure is never named by translated code.
            identifierNames[symbol] = variable.Identifier.ValueText;
            usedIdentifierNames.Add(variable.Identifier.ValueText);
        }
        else
        {
            RegisterIdentifier(symbol, variable.Identifier.ValueText, variable.Identifier.GetLocation());
        }
        identifierNames[definitionField] = GetIdentifier(symbol);
        var inlineArrayLength = ResolveStructFieldInlineArray(structure, field, symbol);

        var fieldPlan = new CudaFieldPlan(
            field,
            variable,
            symbol,
            inlineArrayLength);
        structure.Fields.Add(fieldPlan);
        fieldPlans[symbol] = fieldPlan;
        fieldPlans[definitionField] = fieldPlan;
        if (HasAttribute(symbol, FunctionsNoUniqueAddressAttributeName))
            RegisterNoUniqueAddressField(symbol, definitionField);

        // The initializers of a record run in its constructors.
        if (symbol.IsStatic || symbol.IsConst || symbol.IsVolatile ||
            variable.Initializer is not null && !RunsInitializers(structure))
        {
            ReportUnsupportedSyntax(field);
        }
    }

    // The constructors of a record and the declared constructors of a struct run the initializers. A struct with a
    // parameter list or in several parts has initializers that they do not reach.
    private static bool RunsInitializers(CudaStructPlan structure) =>
        structure.IsRecord ||
        structure.Syntax.ParameterList is null && structure.Symbol.DeclaringSyntaxReferences.Length == 1;

    private bool IsPlannedFunctionDefinition(IMethodSymbol method) =>
        plannedFunctionDefinitions.Contains(NormalizeMethod(method));

    private bool TryRegisterAutoProperty(
        CudaStructPlan structure,
        PropertyDeclarationSyntax property)
    {
        if (property.AccessorList is null ||
            property.ExpressionBody is not null ||
            property.AccessorList.Accessors.Any(static accessor =>
                accessor.Body is not null || accessor.ExpressionBody is not null) ||
            property.Modifiers.Any(static modifier => modifier.IsKind(SyntaxKind.StaticKeyword)) ||
            property.Initializer is not null && !RunsInitializers(structure) ||
            property.AttributeLists.SelectMany(static list => list.Attributes).Any())
        {
            return false;
        }

        if (structure.Model.GetDeclaredSymbol(property) is not IPropertySymbol definitionProperty)
            return false;
        var symbol = structure.Symbol.GetMembers(definitionProperty.Name)
            .OfType<IPropertySymbol>()
            .FirstOrDefault(candidate => SymbolEqualityComparer.Default.Equals(
                candidate.OriginalDefinition,
                definitionProperty)) ?? definitionProperty;
        var name = RegisterIdentifier(
            symbol,
            property.Identifier.ValueText,
            property.Identifier.GetLocation());
        identifierNames[definitionProperty] = name;
        FormatType(symbol.Type, false, property.Type.GetLocation());
        var propertyPlan = new CudaPropertyPlan(property, property.Type, symbol);
        structure.Properties.Add(propertyPlan);
        propertyPlans[symbol] = propertyPlan;
        propertyPlans[definitionProperty] = propertyPlan;

        if (IsKernelAbiType(structure.Symbol))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidStructureLayout,
                property.Identifier.GetLocation(),
                structure.Symbol.ToDisplayString(),
                "auto-properties cannot cross the kernel ABI"));
        }
        return true;
    }

    private void RegisterPositionalRecordProperties(
        CudaStructPlan structure,
        RecordDeclarationSyntax record)
    {
        if (record.ParameterList is null)
            return;
        foreach (var parameter in record.ParameterList.Parameters)
        {
            if (parameter.Type is null ||
                structure.Model.GetDeclaredSymbol(parameter) is not IParameterSymbol positional)
            {
                continue;
            }
            var definitionProperty = structure.DefinitionSymbol.GetMembers(positional.Name)
                .OfType<IPropertySymbol>()
                .FirstOrDefault(static property => !property.IsStatic);
            // A property that the record declares itself replaces the parameter's: it is stored or called as written.
            if (definitionProperty is null || definitionProperty.DeclaringSyntaxReferences.Any(
                    static reference => reference.GetSyntax() is PropertyDeclarationSyntax))
            {
                continue;
            }
            var symbol = structure.Symbol.GetMembers(positional.Name)
                .OfType<IPropertySymbol>()
                .FirstOrDefault(static property => !property.IsStatic) ?? definitionProperty;
            var name = RegisterIdentifier(
                symbol,
                parameter.Identifier.ValueText,
                parameter.Identifier.GetLocation());
            identifierNames[definitionProperty] = name;
            var propertyPlan = new CudaPropertyPlan(parameter, parameter.Type, symbol);
            structure.Properties.Add(propertyPlan);
            propertyPlans[symbol] = propertyPlan;
            propertyPlans[definitionProperty] = propertyPlan;
        }
    }

    private bool IsPlannedProperty(IPropertySymbol property)
    {
        var accessors = new[] { property.GetMethod, property.SetMethod }
            .OfType<IMethodSymbol>()
            .Where(HasSourceBody)
            .ToArray();
        return accessors.Length > 0 && accessors.All(accessor =>
            functionPlans.ContainsKey(NormalizeMethod(accessor)));
    }

    private void BuildKernelAbiTypes()
    {
        var result = new HashSet<INamedTypeSymbol>(SymbolEqualityComparer.Default);
        var queue = new Queue<ITypeSymbol>();
        foreach (var function in functionPlans.Values)
        {
            if (function.Kind != CudaFunctionKind.Global)
                continue;
            foreach (var parameter in function.Symbol.Parameters)
                queue.Enqueue(parameter.Type);
        }
        while (queue.Count > 0)
        {
            var type = queue.Dequeue();
            while (type is IPointerTypeSymbol pointer)
                type = pointer.PointedAtType;
            if (type is not INamedTypeSymbol { TypeKind: TypeKind.Struct } named || !result.Add(named))
                continue;
            if (!structPlans.TryGetValue(named, out var plan))
                continue;
            foreach (ref readonly var field in CollectionsMarshal.AsSpan(plan.Fields))
            {
                var fieldType = field.InlineArrayLength > 0 &&
                    field.Symbol.Type is IPointerTypeSymbol inlinePointer
                    ? inlinePointer.PointedAtType
                    : field.Symbol.Type;
                queue.Enqueue(fieldType);
            }
        }
        kernelAbiTypes = result;
    }

    private bool IsKernelAbiType(INamedTypeSymbol structure)
    {
        if (kernelAbiTypes is not null)
            return kernelAbiTypes.Contains(structure);
        foreach (var function in functionPlans.Values)
        {
            if (function.Kind != CudaFunctionKind.Global)
                continue;
            foreach (var parameter in function.Symbol.Parameters)
            {
                if (ContainsType(
                        parameter.Type,
                        structure,
                        new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default)))
                {
                    return true;
                }
            }
        }
        return false;
    }

    private bool ContainsType(
        ITypeSymbol type,
        INamedTypeSymbol expected,
        HashSet<ITypeSymbol> visited)
    {
        while (type is IPointerTypeSymbol pointer)
            type = pointer.PointedAtType;
        if (SymbolEqualityComparer.Default.Equals(type, expected))
            return true;
        if (type is not INamedTypeSymbol named ||
            named.TypeKind != TypeKind.Struct ||
            !visited.Add(named))
        {
            return false;
        }
        if (!structPlans.TryGetValue(named, out var plan))
            return false;
        foreach (ref readonly var field in CollectionsMarshal.AsSpan(plan.Fields))
        {
            var fieldType = field.InlineArrayLength > 0 &&
                field.Symbol.Type is IPointerTypeSymbol inlinePointer
                ? inlinePointer.PointedAtType
                : field.Symbol.Type;
            if (ContainsType(fieldType, expected, visited))
                return true;
        }
        return false;
    }

    private bool IsSupportedInlineArrayElement(ITypeSymbol elementType)
    {
        if (elementType.SpecialType is
            SpecialType.System_Boolean or
            SpecialType.System_SByte or
            SpecialType.System_Byte or
            SpecialType.System_Int16 or
            SpecialType.System_UInt16 or
            SpecialType.System_Char or
            SpecialType.System_Int32 or
            SpecialType.System_UInt32 or
            SpecialType.System_Int64 or
            SpecialType.System_UInt64 or
            SpecialType.System_Single or
            SpecialType.System_Double)
        {
            return true;
        }

        return elementType is INamedTypeSymbol named &&
            structPlans.TryGetValue(named, out var elementPlan) &&
            !elementPlan.IsExternal;
    }

    private bool IsSupportedInlineArrayStructElement(ITypeSymbol elementType) =>
        IsSupportedInlineArrayElement(elementType) ||
        elementType is INamedTypeSymbol
        {
            TypeKind: TypeKind.Enum,
            EnumUnderlyingType: { } underlyingType
        } &&
        IsSupportedInlineArrayElement(underlyingType);

    public bool HasInlineArrayLayout(CudaStructPlan structure) =>
        ContainsInlineArray(structure, new HashSet<INamedTypeSymbol>(SymbolEqualityComparer.Default));

    private bool ContainsInlineArray(
        CudaStructPlan structure,
        HashSet<INamedTypeSymbol> visited)
    {
        if (!visited.Add(structure.Symbol))
            return false;
        if (structure.IsInlineArray)
            return true;
        foreach (ref readonly var field in CollectionsMarshal.AsSpan(structure.Fields))
        {
            if (field.Symbol.IsFixedSizeBuffer ||
                field.ElementType is INamedTypeSymbol named &&
                structPlans.TryGetValue(named, out var nested) &&
                ContainsInlineArray(nested, visited))
            {
                return true;
            }
        }
        return false;
    }

    public bool TryGetInlineArray(
        ITypeSymbol? type,
        out CudaFieldPlan element,
        out int length)
    {
        if (type is INamedTypeSymbol named &&
            TryGetStruct(named, out var structure) &&
            structure.InlineArrayLength > 0)
        {
            foreach (ref readonly var field in CollectionsMarshal.AsSpan(structure.Fields))
            {
                if (field.IsInlineArrayElementField && !field.Symbol.IsStatic)
                {
                    element = field;
                    length = structure.InlineArrayLength;
                    return true;
                }
            }
        }
        element = null!;
        length = 0;
        return false;
    }

    private CudaLayoutEngine EnsureLayoutEngine() =>
        layoutEngine ??= new CudaLayoutEngine(symbols, structPlans);

    private void ValidateStructLayouts(IEnumerable<CudaStructPlan> structures)
    {
        var engine = EnsureLayoutEngine();
        foreach (var structure in structures.Where(static item => !item.IsExternal))
        {
            if (structure.IsInlineArray && structure.InlineArrayLength == 0)
                continue;
            // A structure with auto-properties that stays on the device needs its packing too. Where its layout cannot be
            // computed, that matters only if something depends on it: the kernel ABI, or a declared layout, Pack or Size.
            var optional = HasStoredProperties(structure) &&
                !IsKernelAbiType(structure.Symbol) &&
                !DeclaresLayout(structure);
            if (engine.TryGetLayout(structure, out var layout, out var reason))
            {
                structure.Layout = layout;
                continue;
            }
            if (optional)
                continue;
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidStructureLayout,
                structure.Syntax.Identifier.GetLocation(),
                structure.Symbol.ToDisplayString(),
                reason));
        }
    }

    // An unmanaged structure cannot contain itself by value, so the walk ends.
    private bool HasStoredProperties(CudaStructPlan structure) =>
        structure.Properties.Count > 0 ||
        structure.StorageMembers.Any(member =>
            member.ElementType is INamedTypeSymbol named &&
            structPlans.TryGetValue(named, out var nested) &&
            HasStoredProperties(nested));

    private bool DeclaresLayout(CudaStructPlan structure)
    {
        if (HasFunctionsLayoutAttribute(structure))
            return true;
        var attribute = symbols.GetStructLayoutAttribute(structure.Symbol);
        return attribute is not null &&
            (CudaLayoutEngine.GetLayoutKind(attribute) == LayoutKind.Explicit ||
             attribute.NamedArguments.Any(static argument => argument.Key is "Pack" or "Size"));
    }

    private void ValidateFunction(CudaFunctionPlan function)
    {
        if (function.Symbol.IsVararg)
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                function.Syntax.Identifier.GetLocation(),
                "__arglist"));
            return;
        }
        ValidateFunctionDeclaration(function);
        ValidateFunctionSignatureAndBody(function);
    }

    private void ValidateFunctionDeclaration(CudaFunctionPlan function)
    {
        var syntax = function.Syntax;
        var validInstanceMethod = !function.Symbol.IsStatic &&
            function.Symbol.ContainingType.TypeKind == TypeKind.Struct &&
            !function.Symbol.IsVirtual &&
            !function.Symbol.IsOverride &&
            !function.Symbol.IsAbstract;
        if ((!syntax.Modifiers.Any(SyntaxKind.StaticKeyword) &&
                !validInstanceMethod &&
                !function.IsLocalFunction &&
                !function.IsAnonymousFunction &&
                !function.IsConstructor) ||
            syntax.Modifiers.Any(modifier => !MethodModifiers.Contains(modifier.Kind())) ||
            syntax.ExplicitInterfaceSpecifier is not null ||
            (!function.IsInferred && !HasOnlyAttributes(
                syntax.AttributeLists,
                function.Symbol,
                MethodAllowedAttributes)))
        {
            ReportUnsupportedSyntax(syntax.Node);
        }

        if (function.Syntax.Node is OperatorDeclarationSyntax { CheckedKeyword.RawKind: not 0 } or
            ConversionOperatorDeclarationSyntax { CheckedKeyword.RawKind: not 0 } ||
            function.Symbol.Name is "op_True" or "op_False")
        {
            ReportUnsupportedSyntax(function.Syntax.Node);
        }

        if ((function.Symbol.IsGenericMethod &&
             function.Symbol.TypeArguments.Any(static type =>
                 type.TypeKind is TypeKind.TypeParameter or TypeKind.Error ||
                 !type.IsUnmanagedType)) ||
            (!function.Symbol.IsGenericMethod && syntax.TypeParameterList is not null))
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.InvalidGenericConstruction,
                syntax.Identifier.GetLocation(),
                function.Symbol.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat)));
        }

        ValidateFunctionQualifiersAndAsm(function);

        if (function.HasDeviceAttribute && function.HasGlobalAttribute)
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.ConflictingFunctionKinds,
                syntax.Identifier.GetLocation(),
                function.Symbol.Name));
        }
        else if (function.HasExternalDeviceAttribute &&
            (function.HasDeviceAttribute ||
             function.HasGlobalAttribute ||
             HasAttribute(function.Symbol, ExternalAttributeName)))
        {
            ReportUnsupportedSyntax(syntax.Node);
        }
        else if (!function.IsExternal &&
            !function.HasDeviceAttribute &&
            !function.HasGlobalAttribute &&
            !function.HasAsmAttribute &&
            !function.IsInferred)
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.MissingFunctionKind,
                syntax.Identifier.GetLocation(),
                function.Symbol.Name));
        }
        else if (function.IsExternal && !function.HasExternalDeviceAttribute &&
            (function.HasDeviceAttribute || function.HasGlobalAttribute))
        {
            ReportUnsupportedSyntax(syntax.Node);
        }
    }

    private void ValidateFunctionSignatureAndBody(CudaFunctionPlan function)
    {
        var syntax = function.Syntax;
        if (!function.IsExternal && !function.HasAsmAttribute && syntax.OperationRoots.Count == 0)
        {
            ReportUnsupportedSyntax(syntax.Node);
        }

        FormatType(
            function.IsConstructor ? function.Symbol.ContainingType : function.Symbol.ReturnType,
            false,
            syntax.ReturnType?.GetLocation() ?? syntax.Identifier.GetLocation());
        if ((function.Kind == CudaFunctionKind.Global || function.IsExternal) &&
            (ContainsDeviceInternalAbiType(function.Symbol.ReturnType) ||
             function.IsExternal && IsArrayViewType(function.Symbol.ReturnType)))
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.InvalidPortableAbiType,
                syntax.ReturnType?.GetLocation() ?? syntax.Identifier.GetLocation(),
                function.Symbol.ReturnType.ToDisplayString()));
        }
        foreach (var parameter in function.Symbol.Parameters)
            ValidateParameter(function, parameter);

        if (function.IsPureExternal)
        {
            foreach (var parameter in function.Symbol.Parameters.Where(parameter =>
                         parameter.Type is IPointerTypeSymbol &&
                         !HasAttribute(parameter, ReadOnlyAttributeName)))
            {
                ReportUnsupportedSyntax(
                    syntax.ParameterList.Parameters[parameter.Ordinal]);
            }
        }

        if (!function.IsExternal && !function.HasAsmAttribute && syntax.Body is not null)
        {
            foreach (var operation in syntax.GetLocalDeclarationOperations(function.Model))
            {
                if (operation is IVariableDeclaratorOperation
                    {
                        Syntax: VariableDeclaratorSyntax
                        {
                            Parent.Parent: LocalDeclarationStatementSyntax declaration
                        } variable
                    } declarator &&
                    ReferenceEquals(variable, declaration.Declaration.Variables[0]))
                {
                    ValidateLocalDeclaration(declaration, declarator.Symbol.Type, function);
                    if (fixedLocalArrays.TryGetValue(declaration, out var fixedArray))
                        ValidateFixedLocalArrayEscape(function, fixedArray);
                }
            }
        }
        if (!function.IsExternal && !function.HasAsmAttribute)
        {
            ValidateArrayRangeEscapes(function);
            ValidateExpandedParamsEscapes(function);
        }
    }

    private void ValidateArrayRangeEscapes(CudaFunctionPlan function)
    {
        if (!function.Syntax.GetFeatures(function.Model).HasArrayRanges)
            return;
        var root = function.Syntax.GetBodyRoot(function.Model);
        if (root is null)
            return;
        var operations = function.Syntax.GetBodyOperations(function.Model);
        foreach (var range in operations)
        {
            if (!IsArrayRangeOperation(range))
                continue;
            var aliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            var referenceAliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            DiscoverArrayRangeAliases(operations, range, function, aliases, referenceAliases);

            if (function.Syntax.Body is null &&
                (IsStorageHandleType(function.Symbol.ReturnType) &&
                    IsArrayRangeDerived(root, range, aliases, function) ||
                 (function.Symbol.ReturnsByRef || function.Symbol.ReturnsByRefReadonly) &&
                    IsArrayRangeReferenceDerived(
                        root,
                        range,
                        aliases,
                        referenceAliases,
                        function)))
            {
                ReportArrayRangeEscape(range.Syntax);
                continue;
            }

            foreach (var operation in operations)
            {
                var escapes = operation switch
                {
                    IReturnOperation { ReturnedValue: { } returned }
                        when (function.Symbol.ReturnsByRef ||
                              function.Symbol.ReturnsByRefReadonly) &&
                             IsArrayRangeReferenceDerived(
                                 returned,
                                 range,
                                 aliases,
                                 referenceAliases,
                                 function) => true,
                    IReturnOperation { ReturnedValue: { } returned }
                        when IsArrayRangeDerived(returned, range, aliases, function) => true,
                    ISimpleAssignmentOperation assignment
                        when assignment.Target is IFieldReferenceOperation or
                                IPropertyReferenceOperation &&
                             IsArrayRangeDerived(
                                 assignment.Value,
                                 range,
                                 aliases,
                                 function) => true,
                    IConversionOperation conversion
                        when conversion.Type?.IsReferenceType == true &&
                             !IsArrayViewType(conversion.Type) &&
                             IsArrayRangeDerived(
                                 conversion.Operand,
                                 range,
                                 aliases,
                                 function) => true,
                    IArgumentOperation argument
                        when IsArrayRangeDerived(
                                 argument.Value,
                                 range,
                                 aliases,
                                 function) &&
                             ArgumentMayEscape(argument, function) => true,
                    _ => false
                };
                if (!escapes)
                    continue;
                ReportArrayRangeEscape(operation.Syntax);
                break;
            }
        }
    }

    private void DiscoverArrayRangeAliases(
        ImmutableArray<IOperation> operations,
        IOperation range,
        CudaFunctionPlan function,
        HashSet<ISymbol> aliases,
        HashSet<ISymbol> referenceAliases)
    {
        bool changed;
        do
        {
            changed = false;
            foreach (var operation in operations)
            {
                ILocalSymbol? local;
                IOperation? value;
                switch (operation)
                {
                    case IVariableDeclaratorOperation
                    {
                        Symbol: ILocalSymbol declaredLocal,
                        Initializer.Value: { } initialValue
                    }:
                        local = declaredLocal;
                        value = initialValue;
                        break;
                    case ISimpleAssignmentOperation
                    {
                        Target: ILocalReferenceOperation target,
                        Value: { } assignedValue
                    }:
                        local = target.Local;
                        value = assignedValue;
                        break;
                    default:
                        continue;
                }

                if (local.RefKind != RefKind.None &&
                    IsArrayRangeReferenceDerived(
                        value,
                        range,
                        aliases,
                        referenceAliases,
                        function))
                {
                    changed |= referenceAliases.Add(local);
                }
                else if (local.RefKind == RefKind.None &&
                    IsStorageHandleType(local.Type) &&
                    IsArrayRangeDerived(value, range, aliases, function))
                {
                    changed |= aliases.Add(local);
                }
            }
        }
        while (changed);
    }

    private static bool IsArrayRangeOperation(IOperation operation) => operation switch
    {
        IArrayElementReferenceOperation
        {
            ArrayReference.Type: IArrayTypeSymbol { Rank: 1 },
            Indices: [IRangeOperation]
        } => true,
        IImplicitIndexerReferenceOperation
        {
            Instance.Type: IArrayTypeSymbol { Rank: 1 },
            Argument: IRangeOperation
        } => true,
        _ => false
    };

    private bool IsArrayRangeDerived(
        IOperation operation,
        IOperation range,
        ISet<ISymbol> aliases,
        CudaFunctionPlan function)
    {
        while (operation is IConversionOperation conversion &&
            IsStorageHandleType(conversion.Type))
        {
            operation = conversion.Operand;
        }
        if (ReferenceEquals(operation, range))
            return true;
        if (!IsStorageHandleType(operation.Type))
            return false;
        if (operation is ILocalReferenceOperation local)
            return aliases.Contains(local.Local);
        if (operation is IConditionalOperation conditional)
        {
            return IsArrayRangeDerived(conditional.WhenTrue, range, aliases, function) ||
                conditional.WhenFalse is not null &&
                IsArrayRangeDerived(conditional.WhenFalse, range, aliases, function);
        }
        if (operation is IInvocationOperation invocation)
        {
            if (invocation.Instance is not null &&
                IsArrayRangeDerived(invocation.Instance, range, aliases, function))
            {
                return true;
            }
            return invocation.Arguments.Any(argument =>
                IsArrayRangeDerived(argument.Value, range, aliases, function));
        }
        return false;
    }

    private bool IsArrayRangeReferenceDerived(
        IOperation operation,
        IOperation range,
        ISet<ISymbol> aliases,
        ISet<ISymbol> referenceAliases,
        CudaFunctionPlan function)
    {
        while (operation is IConversionOperation conversion)
            operation = conversion.Operand;
        if (operation is ILocalReferenceOperation local)
            return referenceAliases.Contains(local.Local);
        if (operation is IArrayElementReferenceOperation element)
            return IsArrayRangeDerived(element.ArrayReference, range, aliases, function);
        if (operation is IImplicitIndexerReferenceOperation indexer)
            return IsArrayRangeDerived(indexer.Instance, range, aliases, function);
        if (operation is IPropertyReferenceOperation
            {
                Property.IsIndexer: true,
                Instance: { } instance
            })
        {
            return IsArrayRangeDerived(instance, range, aliases, function);
        }
        if (operation is IFieldReferenceOperation { Instance: { } fieldInstance })
        {
            return IsArrayRangeReferenceDerived(
                fieldInstance,
                range,
                aliases,
                referenceAliases,
                function);
        }
        if (operation is IInvocationOperation invocation &&
            (invocation.TargetMethod.ReturnsByRef || invocation.TargetMethod.ReturnsByRefReadonly))
        {
            if (invocation.Instance is not null &&
                (IsArrayRangeReferenceDerived(
                     invocation.Instance,
                     range,
                     aliases,
                     referenceAliases,
                     function) ||
                 IsArrayRangeDerived(invocation.Instance, range, aliases, function)))
            {
                return true;
            }
            return invocation.Arguments.Any(argument =>
                IsArrayRangeReferenceDerived(
                    argument.Value,
                    range,
                    aliases,
                    referenceAliases,
                    function) ||
                IsArrayRangeDerived(argument.Value, range, aliases, function));
        }
        return false;
    }

    private void ReportArrayRangeEscape(SyntaxNode syntax) =>
        AddDiagnostic(Diagnostic.Create(
            CudaDiagnostics.UnsupportedRangeOperation,
            syntax.GetLocation(),
            syntax.ToString()));

    private void ValidateExpandedParamsEscapes(CudaFunctionPlan function)
    {
        if (!function.Syntax.GetFeatures(function.Model).HasExpandedParams)
            return;
        var root = function.Syntax.GetBodyRoot(function.Model);
        if (root is null)
            return;
        var operations = function.Syntax.GetBodyOperations(function.Model);
        foreach (var candidate in operations)
        {
            if (candidate is not IArgumentOperation
                {
                    ArgumentKind: ArgumentKind.ParamArray or ArgumentKind.ParamCollection,
                    Value: IArrayCreationOperation { Initializer.ElementValues.Length: > 0 } or
                        ICollectionExpressionOperation { Elements.Length: > 0 }
                } expanded)
            {
                continue;
            }
            var aliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            bool changed;
            do
            {
                changed = false;
                foreach (var operation in operations)
                {
                    switch (operation)
                    {
                        case IVariableDeclaratorOperation
                        {
                            Symbol: ILocalSymbol local,
                            Initializer.Value: { } value
                        } when IsStorageHandleType(local.Type) &&
                            IsArrayRangeDerived(value, expanded.Value, aliases, function):
                            changed |= aliases.Add(local);
                            break;
                        case ISimpleAssignmentOperation
                        {
                            Target: ILocalReferenceOperation target,
                            Value: { } value
                        } when IsStorageHandleType(target.Local.Type) &&
                            IsArrayRangeDerived(value, expanded.Value, aliases, function):
                            changed |= aliases.Add(target.Local);
                            break;
                    }
                }
            }
            while (changed);

            if (function.Syntax.Body is null &&
                IsStorageHandleType(function.Symbol.ReturnType) &&
                IsArrayRangeDerived(
                    root,
                    expanded.Value,
                    aliases,
                    function))
            {
                AddDiagnostic(Diagnostic.Create(
                    CudaDiagnostics.LocalStorageEscape,
                    root.Syntax.GetLocation(),
                    expanded.Parameter?.Name ?? "params"));
                continue;
            }

            foreach (var operation in operations)
            {
                var escapes = operation switch
                {
                    IReturnOperation { ReturnedValue: { } returned }
                        when IsArrayRangeDerived(
                            returned,
                            expanded.Value,
                            aliases,
                            function) => true,
                    ISimpleAssignmentOperation assignment
                        when assignment.Target is IFieldReferenceOperation or
                                IPropertyReferenceOperation &&
                             IsArrayRangeDerived(
                                 assignment.Value,
                                 expanded.Value,
                                 aliases,
                                 function) => true,
                    IConversionOperation conversion
                        when conversion.Type?.IsReferenceType == true &&
                             !IsArrayViewType(conversion.Type) &&
                             IsArrayRangeDerived(
                                 conversion.Operand,
                                 expanded.Value,
                                 aliases,
                                 function) => true,
                    IArgumentOperation argument
                        when IsArrayRangeDerived(
                                 argument.Value,
                                 expanded.Value,
                                 aliases,
                                 function) &&
                             ExpandedArgumentMayEscape(argument, function) => true,
                    _ => false
                };
                if (!escapes)
                    continue;
                AddDiagnostic(Diagnostic.Create(
                    CudaDiagnostics.LocalStorageEscape,
                    operation.Syntax.GetLocation(),
                    expanded.Parameter?.Name ?? "params"));
                break;
            }
        }
    }

    private bool ExpandedArgumentMayEscape(
        IArgumentOperation argument,
        CudaFunctionPlan caller)
    {
        if (argument.Parent is IInvocationOperation invocation)
        {
            var target = ResolveMethod(invocation.TargetMethod, caller);
            if (target.ReturnsByRef || target.ReturnsByRefReadonly)
                return true;
        }
        return ArgumentMayEscape(argument, caller);
    }

    private void ValidateFixedLocalArrayEscape(
        CudaFunctionPlan function,
        CudaFixedLocalArrayPlan fixedArray)
    {
        var operations = function.Syntax.GetBodyOperations(function.Model);
        if (operations.IsEmpty)
            return;
        var aliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default)
        {
            fixedArray.Symbol
        };
        var referenceAliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        DiscoverStorageAliases(function, operations, aliases, referenceAliases);
        if (ValidateStorageOperations(
                function,
                operations,
                fixedArray.Symbol,
                aliases,
                referenceAliases,
                allowUnknownExternalArguments: fixedArray.IsPointer))
        {
            return;
        }

        if (!hasClosureFunctions)
            return;

        foreach (var closure in functionPlans.Values)
        {
            if (!closure.IsClosureFunction ||
                !closure.Captures.Any(capture => aliases.Contains(capture.Symbol)))
            {
                continue;
            }
            var closureOperations = closure.Syntax.GetBodyOperations(closure.Model);
            if (closureOperations.IsEmpty)
                continue;
            var closureAliases = new HashSet<ISymbol>(aliases, SymbolEqualityComparer.Default);
            var closureReferenceAliases = new HashSet<ISymbol>(
                referenceAliases,
                SymbolEqualityComparer.Default);
            DiscoverStorageAliases(
                closure,
                closureOperations,
                closureAliases,
                closureReferenceAliases);
            if (ValidateStorageOperations(
                    closure,
                    closureOperations,
                    fixedArray.Symbol,
                    closureAliases,
                    closureReferenceAliases,
                    allowUnknownExternalArguments: fixedArray.IsPointer))
            {
                return;
            }
        }
    }

    private void DiscoverStorageAliases(
        CudaFunctionPlan function,
        ImmutableArray<IOperation> operations,
        HashSet<ISymbol> aliases,
        HashSet<ISymbol> referenceAliases)
    {
        bool changed;
        do
        {
            changed = false;
            foreach (var operation in operations)
            {
                switch (operation)
                {
                    case IVariableDeclaratorOperation
                    {
                        Symbol: ILocalSymbol local,
                        Initializer.Value: { } value
                    }:
                        if (local.RefKind != RefKind.None &&
                            IsStorageReferenceDerived(
                                value,
                                function,
                                aliases,
                                referenceAliases) &&
                            referenceAliases.Add(local))
                        {
                            changed = true;
                        }
                        else if (local.RefKind == RefKind.None &&
                            IsStorageHandleType(local.Type) &&
                            IsDerivedStorageValue(value, function, aliases) &&
                            aliases.Add(local))
                        {
                            changed = true;
                        }
                        break;
                    case ISimpleAssignmentOperation
                    {
                        Target: ILocalReferenceOperation target,
                        Value: { } value
                    }:
                        if (target.Local.RefKind != RefKind.None &&
                            IsStorageReferenceDerived(
                                value,
                                function,
                                aliases,
                                referenceAliases) &&
                            referenceAliases.Add(target.Local))
                        {
                            changed = true;
                        }
                        else if (target.Local.RefKind == RefKind.None &&
                            IsStorageHandleType(target.Local.Type) &&
                            IsDerivedStorageValue(value, function, aliases) &&
                            aliases.Add(target.Local))
                        {
                            changed = true;
                        }
                        break;
                }
            }
        }
        while (changed);
    }

    private bool ValidateStorageOperations(
        CudaFunctionPlan function,
        ImmutableArray<IOperation> operations,
        ISymbol storage,
        ISet<ISymbol> aliases,
        ISet<ISymbol> referenceAliases,
        bool allowUnknownExternalArguments)
    {
        foreach (var operation in operations)
        {
            if (operation is IReturnOperation { ReturnedValue: { } returned })
            {
                if ((function.Symbol.ReturnsByRef || function.Symbol.ReturnsByRefReadonly) &&
                    IsStorageReferenceDerived(
                        returned,
                        function,
                        aliases,
                        referenceAliases))
                {
                    AddDiagnostic(Diagnostic.Create(
                        CudaDiagnostics.InvalidReferenceEscape,
                        operation.Syntax.GetLocation(),
                        operation.Syntax.ToString()));
                    return true;
                }
                if (IsDerivedStorageValue(returned, function, aliases))
                {
                    ReportLocalStorageEscape(operation.Syntax, storage);
                    return true;
                }
            }

            SyntaxNode? offending = operation switch
            {
                ISimpleAssignmentOperation assignment
                    when assignment.Target is IFieldReferenceOperation or
                            IPropertyReferenceOperation &&
                         IsDerivedStorageValue(assignment.Value, function, aliases) =>
                    operation.Syntax,
                IConversionOperation conversion
                    when IsDerivedStorageValue(conversion.Operand, function, aliases) &&
                         conversion.Type?.IsReferenceType == true &&
                         !IsArrayViewType(conversion.Type) => operation.Syntax,
                IBinaryOperation binary
                    when binary.OperatorKind is BinaryOperatorKind.Equals or
                            BinaryOperatorKind.NotEquals &&
                         (IsManagedArrayIdentity(binary.LeftOperand, function, aliases) ||
                          IsManagedArrayIdentity(binary.RightOperand, function, aliases)) =>
                    operation.Syntax,
                IArgumentOperation argument
                    when IsDerivedStorageValue(argument.Value, function, aliases) &&
                         ArgumentMayEscape(
                             argument,
                             function,
                             allowUnknownExternalArguments) => operation.Syntax,
                _ => null
            };
            if (offending is null)
                continue;
            ReportLocalStorageEscape(offending, storage);
            return true;
        }
        return false;
    }

    private void ReportLocalStorageEscape(SyntaxNode syntax, ISymbol storage) =>
        AddDiagnostic(Diagnostic.Create(
            CudaDiagnostics.LocalStorageEscape,
            syntax.GetLocation(),
            storage.Name));

    private bool ArgumentMayEscape(
        IArgumentOperation argument,
        CudaFunctionPlan caller,
        bool allowUnknownExternal = false)
    {
        if (argument.Parent is IObjectCreationOperation creation && IsSpanType(creation.Type, out _))
            return false;
        if (argument.Parent is not IInvocationOperation invocation ||
            argument.Parameter is null)
        {
            return true;
        }
        var target = ResolveMethod(invocation.TargetMethod, caller);
        var call = GetCallPlan(target);
        if (call is { Kind: not CudaCallKind.PlannedFunction })
        {
            return TryGetFunction(target, out var directFunction) &&
                directFunction.IsExternal &&
                !allowUnknownExternal;
        }
        if (!TryGetFunction(target, out var function))
            return !allowUnknownExternal;
        if (function.IsExternal)
            return !allowUnknownExternal;
        if (function.Symbol.ReturnsByRef || function.Symbol.ReturnsByRefReadonly)
            return false;
        var ordinal = argument.Parameter.Ordinal;
        if (invocation.TargetMethod.ReducedFrom is not null)
            ordinal++;
        if ((uint)ordinal >= (uint)function.Symbol.Parameters.Length)
            return true;
        return ParameterEscapes(
            function,
            function.Symbol.Parameters[ordinal],
            new HashSet<string>(StringComparer.Ordinal),
            allowUnknownExternal);
    }

    private bool ParameterEscapes(
        CudaFunctionPlan function,
        IParameterSymbol parameter,
        ISet<string> visited,
        bool allowUnknownExternal)
    {
        var key = function.Symbol.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat) +
            "#" + parameter.Ordinal.ToString(System.Globalization.CultureInfo.InvariantCulture);
        if (!visited.Add(key))
            return false;
        var operations = function.Syntax.GetBodyOperations(function.Model);
        if (operations.IsEmpty)
            return true;
        var parameterAliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default) { parameter };
        var referenceAliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        DiscoverStorageAliases(function, operations, parameterAliases, referenceAliases);
        foreach (var operation in operations)
        {
            if (operation is ISimpleAssignmentOperation assignment &&
                assignment.Target is IFieldReferenceOperation or IPropertyReferenceOperation &&
                IsDerivedStorageValue(assignment.Value, function, parameterAliases))
            {
                return true;
            }
            if (operation is IArgumentOperation argument &&
                IsDerivedStorageValue(argument.Value, function, parameterAliases) &&
                argument.Parent is IInvocationOperation invocation &&
                argument.Parameter is { } targetParameter)
            {
                var target = ResolveMethod(invocation.TargetMethod, function);
                if (GetCallPlan(target) is { Kind: not CudaCallKind.PlannedFunction })
                {
                    if (TryGetFunction(target, out var directFunction) &&
                        directFunction.IsExternal &&
                        !allowUnknownExternal)
                    {
                        return true;
                    }
                    continue;
                }
                if (!TryGetFunction(target, out var targetFunction))
                    return !allowUnknownExternal;
                if (targetFunction.IsExternal)
                    return !allowUnknownExternal;
                var ordinal = targetParameter.Ordinal +
                    (invocation.TargetMethod.ReducedFrom is not null ? 1 : 0);
                if ((uint)ordinal >= (uint)targetFunction.Symbol.Parameters.Length ||
                    ParameterEscapes(
                        targetFunction,
                        targetFunction.Symbol.Parameters[ordinal],
                        visited,
                        allowUnknownExternal))
                {
                    return true;
                }
            }
        }
        return false;
    }

    private bool IsDerivedStorageValue(
        IOperation operation,
        CudaFunctionPlan function,
        ISet<ISymbol> symbols)
    {
        while (operation is IConversionOperation conversion &&
            IsStorageHandleType(conversion.Type))
        {
            operation = conversion.Operand;
        }
        if (!IsStorageHandleType(operation.Type))
            return false;
        if (operation is ILocalReferenceOperation local)
            return symbols.Contains(local.Local);
        if (operation is IParameterReferenceOperation parameter)
            return symbols.Contains(parameter.Parameter);
        if (operation is IIncrementOrDecrementOperation { Type: IPointerTypeSymbol } increment)
            return IsDerivedStorageValue(increment.Target, function, symbols);
        if (operation is ICompoundAssignmentOperation { Type: IPointerTypeSymbol } compound)
            return IsDerivedStorageValue(compound.Target, function, symbols);
        if (operation is IBinaryOperation binary && operation.Type is IPointerTypeSymbol)
        {
            return IsDerivedStorageValue(binary.LeftOperand, function, symbols) ||
                IsDerivedStorageValue(binary.RightOperand, function, symbols);
        }
        if (operation is IConditionalOperation conditional)
        {
            return IsDerivedStorageValue(conditional.WhenTrue, function, symbols) ||
                conditional.WhenFalse is not null &&
                IsDerivedStorageValue(conditional.WhenFalse, function, symbols);
        }
        if (operation is ISwitchExpressionOperation selection)
        {
            return selection.Arms.Any(arm =>
                IsDerivedStorageValue(arm.Value, function, symbols));
        }
        if (operation is IObjectCreationOperation creation && IsSpanType(creation.Type, out _))
        {
            return creation.Arguments.Any(argument =>
                IsDerivedStorageValue(argument.Value, function, symbols));
        }
        if (operation is IInvocationOperation invocation)
        {
            var target = ResolveMethod(invocation.TargetMethod, function);
            if (TryGetFunction(target, out var targetFunction) &&
                targetFunction.Captures.Any(capture => symbols.Contains(capture.Symbol)))
            {
                return true;
            }
            if (invocation.Instance is not null &&
                IsDerivedStorageValue(invocation.Instance, function, symbols))
            {
                return true;
            }
            return invocation.Arguments.Any(argument =>
                IsDerivedStorageValue(argument.Value, function, symbols));
        }
        return false;
    }

    private bool IsStorageReferenceDerived(
        IOperation operation,
        CudaFunctionPlan function,
        ISet<ISymbol> aliases,
        ISet<ISymbol> referenceAliases)
    {
        while (operation is IConversionOperation conversion)
            operation = conversion.Operand;
        if (operation is ILocalReferenceOperation local)
            return referenceAliases.Contains(local.Local);
        if (operation is IArrayElementReferenceOperation element)
            return IsDerivedStorageValue(element.ArrayReference, function, aliases);
        if (operation is IImplicitIndexerReferenceOperation indexer)
            return IsDerivedStorageValue(indexer.Instance, function, aliases);
        if (operation is IPropertyReferenceOperation
            {
                Property.IsIndexer: true,
                Instance: { } instance
            })
        {
            return IsDerivedStorageValue(instance, function, aliases);
        }
        if (operation is IFieldReferenceOperation { Instance: { } fieldInstance })
        {
            return IsStorageReferenceDerived(
                fieldInstance,
                function,
                aliases,
                referenceAliases);
        }
        if (operation is IInvocationOperation invocation &&
            (invocation.TargetMethod.ReturnsByRef || invocation.TargetMethod.ReturnsByRefReadonly))
        {
            var target = ResolveMethod(invocation.TargetMethod, function);
            if (TryGetFunction(target, out var targetFunction) &&
                targetFunction.Captures.Any(capture => aliases.Contains(capture.Symbol)))
            {
                return true;
            }
            if (invocation.Instance is not null &&
                (IsStorageReferenceDerived(
                     invocation.Instance,
                     function,
                     aliases,
                     referenceAliases) ||
                 IsDerivedStorageValue(invocation.Instance, function, aliases)))
            {
                return true;
            }
            return invocation.Arguments.Any(argument =>
                IsDerivedStorageValue(argument.Value, function, aliases));
        }
        if (operation.Syntax.IsKind(SyntaxKind.PointerIndirectionExpression) ||
            operation.Syntax.IsKind(SyntaxKind.ElementAccessExpression))
        {
            return operation.ChildOperations.Any(child =>
                IsDerivedStorageValue(child, function, aliases));
        }
        return false;
    }

    private bool IsManagedArrayIdentity(
        IOperation operation,
        CudaFunctionPlan function,
        ISet<ISymbol> aliases)
    {
        while (operation is IConversionOperation conversion)
            operation = conversion.Operand;
        return operation.Type is IArrayTypeSymbol &&
            IsDerivedStorageValue(operation, function, aliases);
    }

    private bool IsStorageHandleType(ITypeSymbol? type) =>
        type is IPointerTypeSymbol || IsArrayViewType(type);

    private void CollectDirectCaptures(
        CudaFunctionPlan[] localFunctions,
        Dictionary<CudaFunctionPlan, Dictionary<ISymbol, bool>> captures)
    {
        foreach (var localFunction in localFunctions)
        {
            var operations = localFunction.Syntax.GetBodyOperations(localFunction.Model);
            if (operations.IsEmpty)
                continue;
            foreach (var operation in operations)
            {
                ISymbol? symbol = operation switch
                {
                    ILocalReferenceOperation local => local.Local,
                    IParameterReferenceOperation parameter => parameter.Parameter,
                    _ => null
                };
                if (symbol is null ||
                    SymbolEqualityComparer.Default.Equals(
                        symbol.ContainingSymbol,
                        localFunction.Symbol))
                {
                    continue;
                }
                var byReference = RequiresReferenceCapture(operation) ||
                    IsAliasedInMember(symbol, localFunction);
                if (GetCaptureRefKind(symbol) != RefKind.None)
                {
                    byReference = true;
                }
                if (captures[localFunction].TryGetValue(symbol, out var existing))
                    captures[localFunction][symbol] = existing || byReference;
                else
                    captures[localFunction].Add(symbol, byReference);
            }
        }
    }

    private void AnalyzeCaptures(IEnumerable<CudaFunctionPlan> functions)
    {
        if (!hasClosureFunctions)
            return;
        var localFunctions = functions.Where(static function =>
            function.IsClosureFunction && !function.IsExternal).ToArray();
        if (localFunctions.Length == 0)
            return;
        var captures = localFunctions.ToDictionary(
            static function => function,
            static _ => new Dictionary<ISymbol, bool>(SymbolEqualityComparer.Default));

        CollectDirectCaptures(localFunctions, captures);

        bool changed;
        do
        {
            changed = false;
            foreach (var caller in localFunctions)
            {
                foreach (var callSite in EnumerateCallSites(caller))
                {
                    var target = ResolveMethod(callSite.Target, caller);
                    if (!functionPlans.TryGetValue(target, out var callee) ||
                        !captures.TryGetValue(callee, out var calleeCaptures))
                    {
                        continue;
                    }
                    foreach (var capture in calleeCaptures)
                    {
                        if (SymbolEqualityComparer.Default.Equals(
                                capture.Key.ContainingSymbol,
                                caller.Symbol))
                        {
                            continue;
                        }
                        if (captures[caller].TryGetValue(capture.Key, out var existing))
                        {
                            if (!existing && capture.Value)
                            {
                                captures[caller][capture.Key] = true;
                                changed = true;
                            }
                        }
                        else
                        {
                            captures[caller].Add(capture.Key, capture.Value);
                            changed = true;
                        }
                    }
                }
            }
        }
        while (changed);

        foreach (var function in localFunctions)
        {
            var ordered = captures[function]
                .OrderBy(static capture =>
                    capture.Key.Locations.FirstOrDefault()?.SourceSpan.Start ?? int.MaxValue)
                .ThenBy(static capture => capture.Key.Name, StringComparer.Ordinal)
                .Select((capture, index) => new CudaCapturePlan(
                    capture.Key,
                    GetCaptureType(capture.Key),
                    $"csharp2cuda_capture_{NormalizeIdentifierPart(capture.Key.Name)}_{index}",
                    capture.Value,
                    capture.Key is IParameterSymbol { RefKind: RefKind.In } ||
                    capture.Key is ILocalSymbol { RefKind: RefKind.RefReadOnly }))
                .ToImmutableArray();
            function.Captures = ordered;
            foreach (var capture in ordered)
            {
                FormatType(
                    capture.Type,
                    false,
                    capture.Symbol.Locations.FirstOrDefault() ?? function.Syntax.GetLocation());
            }
        }
    }

    // The device holds the values of the initializer, so a table that is not only read is refused.
    private void ValidateTableUnchanged()
    {
        if (constantArrayPlans.Count == 0)
            return;
        var source = new CudaSourceNames(compilation, compilationAnalysis);
        foreach (var table in constantArrayPlans.Keys)
        {
            var changes = CudaConstantArrayUses.FindChanges(source, table);
            foreach (var location in changes.Select(static node => node.GetLocation()).Distinct())
                diagnostics.Add(Diagnostic.Create(CudaDiagnostics.ConstantWrite, location, table.Name));
        }
    }

    private static ITypeSymbol GetCaptureType(ISymbol symbol) => symbol switch
    {
        ILocalSymbol local => local.Type,
        IParameterSymbol parameter => parameter.Type,
        _ => throw new InvalidOperationException($"Unsupported capture symbol '{symbol.Kind}'.")
    };

    private static RefKind GetCaptureRefKind(ISymbol symbol) => symbol switch
    {
        ILocalSymbol local => local.RefKind,
        IParameterSymbol parameter => parameter.RefKind,
        _ => RefKind.None
    };

    // A captured variable that has a second name (a ref, or a ref parameter of a local function) can change
    // while the local function runs, or be changed through it, so a copy taken at the call would not do.
    // C# does not allow a pointer to a captured variable (CS1686).
    private bool IsAliasedInMember(ISymbol symbol, CudaFunctionPlan localFunction)
    {
        var member = localFunction.Syntax.Node.Ancestors().FirstOrDefault(static node =>
            node is BaseMethodDeclarationSyntax or AccessorDeclarationSyntax);
        var root = member is null
            ? null
            : compilationAnalysis is not null && compilationAnalysis.TryGetRootOperation(member, out var preboundRoot)
                ? preboundRoot
                : localFunction.Model.GetOperation(member);
        return root is not null && root.DescendantsAndSelf().Any(operation =>
            SymbolEqualityComparer.Default.Equals(
                operation switch
                {
                    ILocalReferenceOperation local => local.Local,
                    IParameterReferenceOperation parameter => parameter.Parameter,
                    _ => null
                },
                symbol) &&
            IsAliasingUse(operation));
    }

    private static bool IsAliasingUse(IOperation reference)
    {
        if (IsBoundByRef(reference.Syntax))
            return true;
        for (var current = reference; current.Parent is { } parent; current = parent)
        {
            if (parent is IArgumentOperation
                {
                    Parameter.RefKind: RefKind.Ref or RefKind.Out,
                    Parent: IInvocationOperation { TargetMethod.MethodKind: MethodKind.LocalFunction }
                })
            {
                return true;
            }
            if (parent is not (IFieldReferenceOperation { Instance.Type.IsValueType: true } or
                IConversionOperation or IParenthesizedOperation))
            {
                break;
            }
        }
        return false;
    }

    // ref x, ref x.F and ref (c ? x : y): a ref local, a ref assignment, a ref return or a ref branch.
    private static bool IsBoundByRef(SyntaxNode syntax)
    {
        while (syntax.Parent is ParenthesizedExpressionSyntax ||
            syntax.Parent is MemberAccessExpressionSyntax member && member.Expression == syntax ||
            syntax.Parent is ConditionalExpressionSyntax conditional && conditional.Condition != syntax)
        {
            syntax = syntax.Parent;
        }
        return syntax.Parent is RefExpressionSyntax;
    }

    private static bool RequiresReferenceCapture(IOperation reference)
    {
        for (var current = reference; current.Parent is { } parent; current = parent)
        {
            if (parent is ISimpleAssignmentOperation assignment &&
                ContainsOperation(assignment.Target, current) ||
                parent is ICompoundAssignmentOperation compound &&
                ContainsOperation(compound.Target, current) ||
                parent is IIncrementOrDecrementOperation increment &&
                ContainsOperation(increment.Target, current) ||
                parent is IArgumentOperation argument &&
                argument.Parameter?.RefKind is RefKind.Ref or RefKind.Out ||
                parent is IAddressOfOperation ||
                parent is IDeconstructionAssignmentOperation deconstruction &&
                ContainsOperation(deconstruction.Target, current) ||
                parent is IInvocationOperation invocation &&
                ReferenceEquals(invocation.Instance, current) &&
                !invocation.TargetMethod.IsReadOnly ||
                parent is IPropertyReferenceOperation
                {
                    Property: { GetMethod.IsReadOnly: false, ContainingType: { IsValueType: true, IsReadOnly: false } }
                } property &&
                ReferenceEquals(property.Instance, current))
            {
                return true;
            }
            if (parent is ILocalFunctionOperation)
                break;
        }
        return false;
    }

    private static bool ContainsOperation(IOperation root, IOperation candidate) =>
        ReferenceEquals(root, candidate) ||
        root.ChildOperations.Any(child => ContainsOperation(child, candidate));

    private void ValidateParameter(CudaFunctionPlan function, IParameterSymbol parameter)
    {
        var syntax = function.Syntax.ParameterList.Parameters[parameter.Ordinal];
        var hasAttributes = !parameter.GetAttributes().IsEmpty;
        var readOnly = hasAttributes && HasAttribute(parameter, ReadOnlyAttributeName);
        var restrict = hasAttributes && HasAttribute(parameter, RestrictAttributeName);
        var gridConstant = IsGridConstantParameter(function, parameter);
        var asmOperand = hasAttributes && HasAttribute(parameter, AsmOperandAttributeName);
        if (readOnly)
            usesReadOnly = true;
        if (!HasOnlyAttributes(syntax.AttributeLists, parameter, ParameterAllowedAttributes) ||
            syntax.Type is null && !function.IsAnonymousFunction ||
            parameter.IsThis && !function.IsInferred ||
            syntax.Modifiers.Any(static modifier =>
                modifier.Kind() is not SyntaxKind.InKeyword and
                    not SyntaxKind.RefKeyword and
                    not SyntaxKind.OutKeyword and
                    not SyntaxKind.ParamsKeyword and
                    not SyntaxKind.ScopedKeyword and
                    not SyntaxKind.ThisKeyword))
        {
            ReportUnsupportedSyntax(syntax);
        }

        var isAbiBoundary = function.Kind == CudaFunctionKind.Global || function.IsExternal;
        if (isAbiBoundary && ContainsDeviceInternalAbiType(parameter.Type))
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.InvalidPortableAbiType,
                syntax.GetLocation(),
                parameter.Type.ToDisplayString()));
        }
        else if (function.Kind == CudaFunctionKind.Global &&
            ((parameter.RefKind != RefKind.None && !gridConstant) || IsArrayViewType(parameter.Type)))
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.InvalidKernelParameter,
                syntax.GetLocation(),
                parameter.Name,
                parameter.Type.ToDisplayString()));
        }
        else if (function.IsExternal &&
            (parameter.RefKind != RefKind.None || IsArrayViewType(parameter.Type)))
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.InvalidPortableAbiType,
                syntax.GetLocation(),
                parameter.Type.ToDisplayString()));
        }

        if (readOnly && parameter.Type is not IPointerTypeSymbol)
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.InvalidReadOnlyParameter,
                syntax.GetLocation(),
                syntax.Identifier.ValueText));
        }
        if (restrict && parameter.Type is not IPointerTypeSymbol)
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.InvalidRestrictParameter,
                syntax.GetLocation(),
                syntax.Identifier.ValueText));
        }
        if (asmOperand && !function.HasAsmAttribute)
        {
            ReportInvalidAsm(
                function,
                $"parameter '{parameter.Name}' cannot use CudaAsmOperand without CudaAsm");
        }

        if (parameter.RefKind != RefKind.None &&
            (IsArrayViewType(parameter.Type) || !parameter.Type.IsUnmanagedType))
        {
            ReportUnsupportedSyntax(syntax);
        }

        if (hasAttributes && HasAttribute(parameter, FunctionsTemplateArgumentAttributeName))
            ValidateTemplateArgumentParameter(function, parameter, syntax);

        FormatType(parameter.Type, readOnly, syntax.Type?.GetLocation() ?? syntax.GetLocation());
    }

    private bool ContainsDeviceInternalAbiType(
        ITypeSymbol type,
        HashSet<ITypeSymbol>? visited = null)
    {
        while (type is IPointerTypeSymbol pointer)
            type = pointer.PointedAtType;
        if (type is IArrayTypeSymbol array)
            return ContainsDeviceInternalAbiType(array.ElementType, visited);
        if (type is INamedTypeSymbol { IsTupleType: true })
            return true;
        if (type is not INamedTypeSymbol named || named.SpecialType != SpecialType.None)
            return false;
        if (CudaFunctionsMetadata.IsAtomicRefType(named))
            return true;
        if (CudaFunctionsMetadata.IsFunctionsNamedType(named))
            return false;
        if (!TryGetStruct(named, out var structure))
            return false;
        if (structure.IsRecord)
            return true;
        if (structure.Fields.Count == 0 && structure.Properties.Count == 0)
            return false;
        visited ??= new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
        if (!visited.Add(named))
            return false;
        foreach (ref readonly var field in CollectionsMarshal.AsSpan(structure.Fields))
        {
            var fieldType = field.InlineArrayLength > 0 && field.Symbol.Type is IPointerTypeSymbol inline
                ? inline.PointedAtType
                : field.Symbol.Type;
            if (ContainsDeviceInternalAbiType(fieldType, visited))
                return true;
        }
        foreach (ref readonly var property in CollectionsMarshal.AsSpan(structure.Properties))
        {
            if (ContainsDeviceInternalAbiType(property.Symbol.Type, visited))
                return true;
        }
        return false;
    }

    private void ValidateLocalDeclaration(
        LocalDeclarationStatementSyntax declaration,
        ITypeSymbol type,
        CudaFunctionPlan function)
    {
        if (HasUnsupportedLocalModifiers(declaration.Modifiers) ||
            declaration.UsingKeyword != default ||
            declaration.AwaitKeyword != default)
        {
            ReportUnsupportedSyntax(declaration);
        }

        if (fixedLocalArrays.ContainsKey(declaration))
            return;

        if (type.IsReferenceType && !IsArrayViewType(type) && !CudaFunctionsMetadata.IsFunctionsClassType(type))
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.ManagedAllocation,
                declaration.GetLocation(),
                declaration.Kind().ToString()));
            return;
        }
        ValidateLocalType(declaration, type, function);
    }

    private static bool HasUnsupportedLocalModifiers(SyntaxTokenList modifiers)
    {
        foreach (var modifier in modifiers)
        {
            if (modifier.Kind() is not SyntaxKind.ConstKeyword and not SyntaxKind.ScopedKeyword)
                return true;
        }
        return false;
    }

    private void ValidateLocalType(
        LocalDeclarationStatementSyntax declaration,
        ITypeSymbol type,
        CudaFunctionPlan function)
    {
        if (CudaFunctionsMetadata.IsTemplateConstructorType(type))
        {
            if (IsDirectTemplateConstructorLocal(declaration, function))
            {
                RecordFunctionsTypeHeaders(type);
                return;
            }
            CudaFunctionsMetadata.TryGetBuiltInTypeName(type, out var name);
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.InvalidTemplateArgument,
                declaration.Declaration.Type.GetLocation(),
                name));
            return;
        }
        FormatType(type, false, declaration.Declaration.Type.GetLocation());
    }

    private static bool IsDirectTemplateConstructorLocal(
        LocalDeclarationStatementSyntax declaration,
        CudaFunctionPlan function)
    {
        if (declaration.Declaration.Variables is not [{ Initializer.Value: { } init }])
            return false;
        while (init is ParenthesizedExpressionSyntax parenthesized)
            init = parenthesized.Expression;
        var operation = function.Syntax.TryGetSyntaxOperation(init, out var cached)
            ? cached
            : function.Model.GetOperation(init);
        return operation is IObjectCreationOperation creation &&
            CudaFunctionsMetadata.HasTemplateArgumentParameters(creation.Constructor);
    }

    private void AddParameterNames(Dictionary<string, Location> names)
    {
        foreach (var parameter in Parameters.Where(static parameter => parameter.IsArray))
            AddGlobalName(names, parameter.CudaName, parameter.Variable.Identifier.GetLocation());
    }

    private void AddGlobalName(Dictionary<string, Location> names, string name, Location location)
    {
        if (!names.TryGetValue(name, out var first))
            names.Add(name, location);
        else
            ReportCollision(name, location, first);
    }

    // C# keeps local functions of different methods apart, and overloads that C++ sees as one signature; CUDA C++ does
    // not. Only a local or inferred function that would collide gets the names of its containing members in front, so
    // that all other names stay as they are.
    private void QualifyCollidingFunctions(
        List<CudaFunctionPlan> functions,
        List<CudaStructPlan> structures,
        List<CudaConstantArrayPlan> constants)
    {
        var signatures = new string[functions.Count];
        var signatureCounts = new Dictionary<string, int>(functions.Count, StringComparer.Ordinal);
        for (var index = 0; index < functions.Count; index++)
        {
            var signature = GetSignatureKey(functions[index]);
            signatures[index] = signature;
            signatureCounts[signature] = signatureCounts.GetValueOrDefault(signature) + 1;
        }

        var declared = new HashSet<string>(StringComparer.Ordinal);
        foreach (ref readonly var structure in CollectionsMarshal.AsSpan(structures))
            declared.Add(structure.EmittedName);
        foreach (ref readonly var constant in CollectionsMarshal.AsSpan(constants))
            declared.Add(constant.EmittedName);

        var collidingList = new List<int>();
        for (var index = 0; index < functions.Count; index++)
        {
            var function = functions[index];
            if ((function.IsLocalFunction || function.IsInferred) &&
                !HasExplicitName(function.Symbol) &&
                (declared.Contains(function.EmittedName) || signatureCounts[signatures[index]] > 1))
            {
                collidingList.Add(index);
            }
        }
        if (collidingList.Count == 0)
            return;

        var colliding = collidingList
            .OrderBy(index => functions[index].Symbol.Locations[0].SourceTree?.FilePath, StringComparer.Ordinal)
            .ThenBy(index => functions[index].Symbol.Locations[0].SourceSpan.Start)
            .ToArray();

        var taken = new HashSet<string>(declared, StringComparer.Ordinal);
        foreach (ref readonly var function in CollectionsMarshal.AsSpan(functions))
            taken.Add(function.EmittedName);
        foreach (var index in colliding)
        {
            var function = functions[index];
            var qualified = function.EmittedName;
            for (var owner = function.Symbol.ContainingSymbol; owner is IMethodSymbol method; owner = method.ContainingSymbol)
                qualified = $"{NormalizeIdentifierPart(method.Name)}_{qualified}";
            var name = qualified;
            for (var number = 2; !taken.Add(name); number++)
                name = $"{qualified}_{number.ToString(CultureInfo.InvariantCulture)}";
            var renamed = function with
            {
                EmittedName = RegisterIdentifier(function.Symbol, name, function.Syntax.Identifier.GetLocation())
            };
            functions[index] = renamed;
            functionPlans[function.Symbol] = renamed;
        }

        bool HasExplicitName(IMethodSymbol symbol) =>
            GetAttribute(symbol, DeviceAttributeName) is { } attribute &&
            GetNamedString(attribute, nameof(CudaDeviceAttribute.Name)) is not null;
    }

    private void ValidateGlobalCollisions()
    {
        ValidateSpecializationOptions();
        var names = new Dictionary<string, Location>(StringComparer.Ordinal);
        foreach (var constant in ConstantArrays)
        {
            if (!names.TryGetValue(constant.EmittedName, out var first))
                names.Add(constant.EmittedName, constant.Variable.Identifier.GetLocation());
            else
                ReportCollision(constant.EmittedName, constant.Variable.Identifier.GetLocation(), first);
        }
        AddParameterNames(names);
        foreach (var structure in Structs)
        {
            if (!names.TryGetValue(structure.EmittedName, out var first))
                names.Add(structure.EmittedName, structure.Syntax.Identifier.GetLocation());
            else
                ReportCollision(structure.EmittedName, structure.Syntax.Identifier.GetLocation(), first);
        }

        var signatures = new Dictionary<string, CudaFunctionPlan>(StringComparer.Ordinal);
        var externCNames = new Dictionary<string, Location>(StringComparer.Ordinal);
        var boundExternals = new HashSet<CudaFunctionPlan>(ReferenceEqualityComparer.Instance);
        foreach (var function in Functions)
        {
            var signature = GetSignatureKey(function);
            if (!signatures.TryGetValue(signature, out var prior))
            {
                signatures.Add(signature, function);
            }
            else if (IsPlainExternal(function) || IsPlainExternal(prior))
            {
                // A stub binds to an identical definition (or to an identical earlier stub).
                var stub = IsPlainExternal(function) ? function : prior;
                var other = ReferenceEquals(stub, function) ? prior : function;
                if (string.Equals(FormatReturnType(stub), FormatReturnType(other), StringComparison.Ordinal))
                    boundExternals.Add(stub);
                else
                    ReportExternalMismatch(stub, other);
            }
            else
            {
                ReportCollision(
                    signature,
                    function.Syntax.Identifier.GetLocation(),
                    prior.Syntax.Identifier.GetLocation());
            }

            if (function.Kind == CudaFunctionKind.Global && function.ExternC &&
                !externCNames.TryAdd(function.EmittedName, function.Syntax.Identifier.GetLocation()))
            {
                ReportCollision(function.EmittedName, function.Syntax.Identifier.GetLocation());
            }

            if (names.TryGetValue(function.EmittedName, out var structureLocation))
                ReportCollision(function.EmittedName, function.Syntax.Identifier.GetLocation(), structureLocation);
        }

        ValidateExternalDeclarationGroups();

        if (boundExternals.Count > 0)
            boundStubs = boundExternals;
    }

    private void ValidateExternalDeclarationGroups()
    {
        if (!hasPlainExternalFunctions)
            return;
        var groups = Functions.GroupBy(static function => function.EmittedName, StringComparer.Ordinal).ToArray();
        // The same name with different parameters is never a legitimate stub of a definition.
        foreach (var group in groups)
        {
            var definition = group.FirstOrDefault(static function => !function.IsExternal);
            if (definition is null)
                continue;
            foreach (var stub in group.Where(IsPlainExternal))
            {
                if (!HasParameterKey(stub, definition))
                    ReportExternalMismatch(stub, definition);
            }
        }

        foreach (var group in groups)
        {
            // Plain externals of one name with no definition must still agree with each other.
            if (group.Any(static function => !function.IsExternal))
                continue;
            var stubs = group.Where(IsPlainExternal).ToArray();
            foreach (var stub in stubs.Skip(1))
            {
                if (!HasParameterKey(stub, stubs[0]))
                    ReportExternalMismatch(stub, stubs[0]);
            }
        }
    }

    private HashSet<CudaFunctionPlan>? boundStubs;

    private string GetSignatureKey(CudaFunctionPlan function)
    {
        var parameterCount = function.Symbol.Parameters.Length;
        if (parameterCount == 0)
            return $"{function.EmittedName}()";
        var types = new string[parameterCount];
        for (var index = 0; index < parameterCount; index++)
            types[index] = FormatParameterType(function, index);
        return $"{function.EmittedName}({string.Join(",", types)})";
    }

    private static bool IsPlainExternal(CudaFunctionPlan function) =>
        function.IsExternal && !function.EmitsDeclaration;

    private bool HasParameterKey(CudaFunctionPlan left, CudaFunctionPlan right) =>
        left.Symbol.Parameters.Length == right.Symbol.Parameters.Length &&
        Enumerable.Range(0, left.Symbol.Parameters.Length).All(index =>
            string.Equals(
                FormatParameterType(left, index),
                FormatParameterType(right, index),
                StringComparison.Ordinal));

    private string FormatReturnType(CudaFunctionPlan function) =>
        FormatType(
            function.IsConstructor ? function.Symbol.ContainingType : function.Symbol.ReturnType,
            false,
            function.Syntax.ReturnType?.GetLocation() ?? function.Syntax.Identifier.GetLocation());

    private void ReportExternalMismatch(CudaFunctionPlan stub, CudaFunctionPlan other) =>
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.ExternalDeclarationMismatch,
            stub.Syntax.Identifier.GetLocation(),
            [other.Syntax.Identifier.GetLocation()],
            stub.EmittedName));

    private void MergeIdenticalStructs(List<CudaStructPlan> structures)
    {
        if (structures.Count < 2)
            return;
        var seenNames = new HashSet<string>(structures.Count, StringComparer.Ordinal);
        var hasDuplicate = false;
        foreach (ref readonly var structure in CollectionsMarshal.AsSpan(structures))
        {
            if (!seenNames.Add(structure.EmittedName))
            {
                hasDuplicate = true;
                break;
            }
        }
        if (!hasDuplicate)
            return;

        var remapped = false;
        foreach (var group in structures
                     .GroupBy(static item => item.EmittedName, StringComparer.Ordinal)
                     .Where(static group => group.Count() > 1)
                     .ToArray())
        {
            var members = group
                .OrderBy(static item => item.Syntax.SyntaxTree.FilePath, StringComparer.Ordinal)
                .ThenBy(static item => item.Syntax.SpanStart)
                .ToArray();
            var definitions = members.Where(static item => !item.IsExternal).ToArray();
            var externals = members.Where(static item => item.IsExternal).ToArray();

            if (definitions.Length == 0)
            {
                MergeExternalViews(structures, externals);
                remapped = true;
                continue;
            }

            // Definitions must be identical, layout included. Otherwise the group stays and collides.
            var sameShape = definitions.Select(CreateStructShapeKey).Distinct(StringComparer.Ordinal).Count() == 1;
            var sameLayout = definitions.Select(CreateStructLayoutKey).Distinct(StringComparer.Ordinal).Count() == 1;
            if (!sameShape || !sameLayout)
                continue;

            var canonical = definitions[0];
            foreach (var duplicate in definitions.Skip(1))
            {
                structures.Remove(duplicate);
                RemapStructPlan(duplicate.Symbol, canonical);
                remapped = true;
            }

            // An external declaration is a partial view: each of its members must exist in the definition.
            var defined = GetStructMemberKeys(canonical).ToHashSet(StringComparer.Ordinal);
            // A view may spell an inline array field "T* name": element access works on both.
            foreach (var field in canonical.Fields.Where(static field =>
                         !field.Symbol.IsStatic && field.InlineArrayLength > 0))
            {
                defined.Add(GetIdentifier(field.Symbol) + "=" +
                    FormatType(field.ElementType, false, field.Declaration.GetLocation()) + "*/0");
            }
            foreach (var view in externals)
            {
                if (!GetStructMemberKeys(view).All(defined.Contains))
                {
                    ReportCollision(
                        canonical.EmittedName,
                        canonical.Syntax.Identifier.GetLocation(),
                        view.Syntax.Identifier.GetLocation());
                }
                structures.Remove(view);
                RemapStructPlan(view.Symbol, canonical);
                remapped = true;
            }
        }
        if (remapped)
            BuildKernelAbiTypes();
    }

    private void MergeExternalViews(List<CudaStructPlan> structures, CudaStructPlan[] views)
    {
        // Views of a struct with no definition emit nothing; they only have to agree with each other.
        var seen = new Dictionary<string, (string Key, Location Location)>(StringComparer.Ordinal);
        var canonical = views[0];
        foreach (var view in views)
        {
            foreach (var key in GetStructMemberKeys(view))
            {
                var name = key[..key.IndexOf('=', StringComparison.Ordinal)];
                if (!seen.TryGetValue(name, out var prior))
                {
                    seen.Add(name, (key, view.Syntax.Identifier.GetLocation()));
                }
                else if (!string.Equals(prior.Key, key, StringComparison.Ordinal))
                {
                    ReportCollision(
                        view.EmittedName,
                        view.Syntax.Identifier.GetLocation(),
                        prior.Location);
                }
            }
            if (!ReferenceEquals(view, canonical))
            {
                structures.Remove(view);
                RemapStructPlan(view.Symbol, canonical);
            }
        }
    }

    // One entry per emitted member: "name=type/inlineLength" (fields) or "name=p:type" (properties).
    private IEnumerable<string> GetStructMemberKeys(CudaStructPlan structure)
    {
        foreach (var field in structure.Fields.Where(static field => !field.Symbol.IsStatic))
        {
            yield return GetIdentifier(field.Symbol) + "=" +
                FormatType(field.ElementType, false, field.Declaration.GetLocation()) + "/" +
                field.InlineArrayLength.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        for (var index = 0; index < structure.Properties.Count; index++)
        {
            var property = structure.Properties[index];
            yield return GetIdentifier(property.Symbol) + "=p:" +
                FormatType(property.Symbol.Type, false, property.TypeSyntax.GetLocation());
        }
    }

    private string CreateStructShapeKey(CudaStructPlan structure)
    {
        var builder = new StringBuilder();
        builder.Append(structure.IsInlineArray).Append('/').Append(structure.InlineArrayLength);
        foreach (var field in structure.Fields.Where(static field => !field.Symbol.IsStatic))
        {
            builder.Append('|').Append(GetIdentifier(field.Symbol)).Append(':')
                .Append(FormatType(field.ElementType, false, field.Declaration.GetLocation()))
                .Append(':').Append(field.InlineArrayLength);
        }
        foreach (ref readonly var property in CollectionsMarshal.AsSpan(structure.Properties))
        {
            builder.Append("|p ").Append(GetIdentifier(property.Symbol)).Append(':')
                .Append(FormatType(property.Symbol.Type, false, property.TypeSyntax.GetLocation()));
        }
        return builder.ToString();
    }

    private static string CreateStructLayoutKey(CudaStructPlan structure)
    {
        if (structure.Layout is not { } layout)
            return "null";
        var builder = new StringBuilder();
        builder.Append(layout.Size).Append('/').Append(layout.Alignment).Append('/')
            .Append(layout.Pack).Append('/').Append(layout.IsExplicit);
        foreach (var field in layout.Fields)
        {
            builder.Append('|').Append(field.Offset).Append(',').Append(field.Size)
                .Append(',').Append(field.Alignment);
        }
        return builder.ToString();
    }

    private void ComputePureFunctions()
    {
        foreach (var function in Functions)
        {
            if (function.IsExternal && function.IsPureExternal)
                pureFunctions.Add(function.Symbol);
        }

        var unresolvedCounts = new Dictionary<IMethodSymbol, int>(SymbolEqualityComparer.Default);
        var dependents = new Dictionary<IMethodSymbol, List<IMethodSymbol>>(SymbolEqualityComparer.Default);
        var worklist = new Queue<IMethodSymbol>();

        foreach (var function in Functions)
        {
            if (function.IsExternal || function.HasAsmAttribute)
                continue;
            if (!TryCollectPurityDependencies(function, out var dependencies))
                continue;

            var remaining = 0;
            if (dependencies is not null)
            {
                foreach (var dependency in dependencies)
                {
                    if (pureFunctions.Contains(dependency))
                        continue;
                    remaining++;
                    if (!dependents.TryGetValue(dependency, out var callers))
                    {
                        callers = [];
                        dependents.Add(dependency, callers);
                    }
                    callers.Add(function.Symbol);
                }
            }

            if (remaining == 0)
            {
                if (pureFunctions.Add(function.Symbol))
                    worklist.Enqueue(function.Symbol);
            }
            else
            {
                unresolvedCounts[function.Symbol] = remaining;
            }
        }

        while (worklist.Count > 0)
        {
            var pureSymbol = worklist.Dequeue();
            if (!dependents.TryGetValue(pureSymbol, out var callers))
                continue;
            foreach (ref readonly var caller in CollectionsMarshal.AsSpan(callers))
            {
                var nextCount = unresolvedCounts[caller] - 1;
                unresolvedCounts[caller] = nextCount;
                if (nextCount == 0 && pureFunctions.Add(caller))
                    worklist.Enqueue(caller);
            }
        }
    }

    private void AnalyzeViewParameters(List<CudaFunctionPlan> functions)
    {
        var viewCandidates = new List<ViewCandidate>();
        Dictionary<IMethodSymbol, HashSet<ISymbol>>? writableViewCaptures = null;
        List<CudaFunctionPlan>? closureFunctions = null;

        foreach (ref readonly var function in CollectionsMarshal.AsSpan(functions))
        {
            if (function.IsExternal)
                continue;
            if (function.IsClosureFunction && !function.Captures.IsEmpty)
            {
                (closureFunctions ??= []).Add(function);
                (writableViewCaptures ??= new Dictionary<IMethodSymbol, HashSet<ISymbol>>(SymbolEqualityComparer.Default))
                    .Add(function.Symbol, new HashSet<ISymbol>(SymbolEqualityComparer.Default));
            }
            CollectFunctionViewCandidates(function, viewCandidates);
        }

        if (viewCandidates.Count == 0)
            return;

        writableViewCaptures ??= new Dictionary<IMethodSymbol, HashSet<ISymbol>>(SymbolEqualityComparer.Default);
        bool changed;
        do
        {
            changed = false;
            foreach (ref readonly var candidate in CollectionsMarshal.AsSpan(viewCandidates))
            {
                if (candidate.IsWritable ||
                    !RequiresWritableView(
                        candidate.Function,
                        candidate.Root,
                        candidate.Operations,
                        candidate.Aliases,
                        candidate.ReferenceAliases,
                        writableViewCaptures))
                {
                    continue;
                }
                candidate.IsWritable = true;
                if (candidate.Parameter is { } parameter)
                    changed |= writableViewParameters.Add(parameter);
                else if (writableViewCaptures.TryGetValue(candidate.Function.Symbol, out var functionCaptures))
                    changed |= functionCaptures.Add(candidate.Symbol);
            }
        }
        while (changed);

        if (closureFunctions is not null)
            ApplyWritableViewCaptures(closureFunctions, writableViewCaptures);
    }

    private static void ApplyWritableViewCaptures(
        List<CudaFunctionPlan> closureFunctions,
        Dictionary<IMethodSymbol, HashSet<ISymbol>> writableViewCaptures)
    {
        foreach (ref readonly var function in CollectionsMarshal.AsSpan(closureFunctions))
        {
            var functionCaptures = writableViewCaptures[function.Symbol];
            if (functionCaptures.Count == 0)
                continue;
            function.Captures = function.Captures
                .Select(capture => capture with
                {
                    IsWritableView = functionCaptures.Contains(capture.Symbol)
                })
                .ToImmutableArray();
        }
    }

    private void CollectFunctionViewCandidates(CudaFunctionPlan function, List<ViewCandidate> viewCandidates)
    {
        var hasWritableParam = false;
        foreach (var parameter in function.Symbol.Parameters)
        {
            if (IsWritableViewType(parameter.Type) && !writableViewParameters.Contains(parameter))
            {
                hasWritableParam = true;
                break;
            }
        }
        var hasWritableCapture = false;
        if (function.IsClosureFunction)
        {
            foreach (var capture in function.Captures)
            {
                if (IsWritableViewType(capture.Type))
                {
                    hasWritableCapture = true;
                    break;
                }
            }
        }
        if (!hasWritableParam && !hasWritableCapture)
            return;

        var root = function.Syntax.GetBodyRoot(function.Model);
        if (root is null)
            return;
        var operations = function.Syntax.GetBodyOperations(function.Model);
        if (hasWritableParam)
        {
            foreach (var parameter in function.Symbol.Parameters)
            {
                if (!IsWritableViewType(parameter.Type) || writableViewParameters.Contains(parameter))
                    continue;
                DiscoverViewAliases(function, operations, parameter, out var aliases, out var referenceAliases);
                viewCandidates.Add(new ViewCandidate(function, root, operations, parameter, parameter, aliases, referenceAliases));
            }
        }
        if (hasWritableCapture)
        {
            foreach (var capture in function.Captures)
            {
                if (!IsWritableViewType(capture.Type))
                    continue;
                DiscoverViewAliases(function, operations, capture.Symbol, out var aliases, out var referenceAliases);
                viewCandidates.Add(new ViewCandidate(function, root, operations, capture.Symbol, null, aliases, referenceAliases));
            }
        }
    }

    private bool IsWritableViewType(ITypeSymbol? type) =>
        type is IArrayTypeSymbol { Rank: 1 } ||
        symbols.IsSpanType(type, out var readOnly) && !readOnly;

    private void DiscoverViewAliases(
        CudaFunctionPlan function,
        ImmutableArray<IOperation> operations,
        ISymbol viewRoot,
        out HashSet<ISymbol> aliases,
        out HashSet<ISymbol> referenceAliases)
    {
        aliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default) { viewRoot };
        referenceAliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        bool changed;
        do
        {
            changed = false;
            foreach (var operation in operations)
            {
                switch (operation)
                {
                    case IVariableDeclaratorOperation
                    {
                        Symbol: ILocalSymbol local,
                        Initializer.Value: { } value
                    }:
                        if (local.RefKind != RefKind.None &&
                            IsViewReferenceDerived(
                                value,
                                function,
                                aliases,
                                referenceAliases))
                        {
                            changed |= referenceAliases.Add(local);
                        }
                        else if (local.RefKind == RefKind.None &&
                            IsArrayViewType(local.Type) &&
                            IsViewAliasDerived(value, function, aliases))
                        {
                            changed |= aliases.Add(local);
                        }
                        break;
                    case ISimpleAssignmentOperation
                    {
                        Target: ILocalReferenceOperation target,
                        Value: { } value
                    }:
                        if (target.Local.RefKind != RefKind.None &&
                            IsViewReferenceDerived(
                                value,
                                function,
                                aliases,
                                referenceAliases))
                        {
                            changed |= referenceAliases.Add(target.Local);
                        }
                        else if (target.Local.RefKind == RefKind.None &&
                            IsArrayViewType(target.Local.Type) &&
                            IsViewAliasDerived(value, function, aliases))
                        {
                            changed |= aliases.Add(target.Local);
                        }
                        break;
                }
            }
        }
        while (changed);
    }

    private bool RequiresWritableView(
        CudaFunctionPlan function,
        IOperation root,
        ImmutableArray<IOperation> operations,
        ISet<ISymbol> aliases,
        ISet<ISymbol> referenceAliases,
        IReadOnlyDictionary<IMethodSymbol, HashSet<ISymbol>> writableViewCaptures)
    {
        if (function.Syntax.Body is null &&
            IsWritableViewType(function.Symbol.ReturnType) &&
            IsViewAliasDerived(root, function, aliases))
        {
            return true;
        }

        foreach (var operation in operations)
        {
            if (operation is IVariableDeclaratorOperation
                {
                    Symbol: ILocalSymbol { RefKind: RefKind.Ref },
                    Initializer.Value: { } reference
                } &&
                IsViewReferenceDerived(
                    reference,
                    function,
                    aliases,
                    referenceAliases))
            {
                return true;
            }

            if (operation is IForEachLoopOperation loop &&
                loop.Syntax is ForEachStatementSyntax syntax &&
                function.Model.GetDeclaredSymbol(syntax) is ILocalSymbol
                {
                    RefKind: RefKind.Ref
                } &&
                IsViewAliasDerived(loop.Collection, function, aliases))
            {
                return true;
            }

            IOperation? writeTarget = operation switch
            {
                ISimpleAssignmentOperation assignment => assignment.Target,
                ICompoundAssignmentOperation assignment => assignment.Target,
                IIncrementOrDecrementOperation increment => increment.Target,
                IArgumentOperation argument when argument.Parameter?.RefKind is
                    RefKind.Ref or RefKind.Out => argument.Value,
                IReturnOperation returned when function.Symbol.ReturnsByRef =>
                    returned.ReturnedValue,
                IInvocationOperation { Instance: { } instance } memberCall
                    when IsWrittenReceiver(instance, memberCall.TargetMethod, function) => instance,
                IPropertyReferenceOperation { Instance: { } instance, Property.GetMethod: { } getter }
                    when IsWrittenReceiver(instance, getter, function) => instance,
                _ => null
            };
            if (writeTarget is not null &&
                IsViewWriteTargetDerived(
                    writeTarget,
                    function,
                    aliases,
                    referenceAliases))
            {
                return true;
            }

            if (operation is IReturnOperation { ReturnedValue: { } returnedView } &&
                IsWritableViewType(function.Symbol.ReturnType) &&
                IsViewAliasDerived(returnedView, function, aliases))
            {
                return true;
            }

            if (operation is IInvocationOperation invocation &&
                InvocationRequiresWritableView(
                    invocation,
                    function,
                    aliases,
                    writableViewCaptures))
            {
                return true;
            }
        }
        return false;
    }

    private bool InvocationRequiresWritableView(
        IInvocationOperation invocation,
        CudaFunctionPlan caller,
        ISet<ISymbol> aliases,
        IReadOnlyDictionary<IMethodSymbol, HashSet<ISymbol>> writableViewCaptures)
    {
        var target = TryGetDirectAnonymousFunction(invocation.Instance, out var anonymous)
            ? ResolveMethod(anonymous.Symbol, caller)
            : ResolveMethod(invocation.TargetMethod, caller);
        var call = GetCallPlan(target);
        if (call?.Kind == CudaCallKind.AsSpanView)
        {
            return InvocationViewInputs(invocation)
                .Any(value => IsViewAliasDerived(value, caller, aliases));
        }
        if (call?.Kind is CudaCallKind.ClearView or CudaCallKind.FillView)
        {
            return invocation.Instance is not null &&
                IsViewAliasDerived(invocation.Instance, caller, aliases);
        }
        if (call?.Kind is CudaCallKind.CopyView or CudaCallKind.TryCopyView)
        {
            return invocation.Arguments.Any(argument =>
                IsViewAliasDerived(argument.Value, caller, aliases));
        }
        if (!TryGetFunction(target, out var targetFunction))
            return false;

        if (writableViewCaptures.TryGetValue(
                targetFunction.Symbol,
                out var targetCaptures) &&
            targetFunction.Captures.Any(capture =>
                targetCaptures.Contains(capture.Symbol) &&
                aliases.Contains(capture.Symbol)))
        {
            return true;
        }

        var reduced = invocation.TargetMethod.ReducedFrom is not null;
        if (reduced &&
            invocation.Instance is not null &&
            targetFunction.Symbol.Parameters.Length > 0 &&
            writableViewParameters.Contains(targetFunction.Symbol.Parameters[0]) &&
            IsViewAliasDerived(invocation.Instance, caller, aliases))
        {
            return true;
        }
        foreach (var argument in invocation.Arguments)
        {
            if (argument.Parameter is null)
                continue;
            var ordinal = argument.Parameter.Ordinal + (reduced ? 1 : 0);
            if ((uint)ordinal < (uint)targetFunction.Symbol.Parameters.Length &&
                writableViewParameters.Contains(targetFunction.Symbol.Parameters[ordinal]) &&
                IsViewAliasDerived(argument.Value, caller, aliases))
            {
                return true;
            }
        }
        return false;
    }

    private static IEnumerable<IOperation> InvocationViewInputs(
        IInvocationOperation invocation)
    {
        if (invocation.Instance is not null)
            yield return invocation.Instance;
        foreach (var argument in invocation.Arguments)
            yield return argument.Value;
    }

    private bool IsViewAliasDerived(
        IOperation operation,
        CudaFunctionPlan function,
        ISet<ISymbol> aliases)
    {
        while (operation is IConversionOperation conversion)
            operation = conversion.Operand;
        if (!IsArrayViewType(operation.Type))
            return false;
        if (operation is ILocalReferenceOperation local)
            return aliases.Contains(local.Local);
        if (operation is IParameterReferenceOperation parameter)
            return aliases.Contains(parameter.Parameter);
        if (operation is IArrayElementReferenceOperation
            {
                ArrayReference: { } array,
                Indices: [IRangeOperation]
            })
        {
            return operation.Type is not IArrayTypeSymbol &&
                IsViewAliasDerived(array, function, aliases);
        }
        if (operation is IImplicitIndexerReferenceOperation
            {
                Instance: { } instance,
                Argument: IRangeOperation
            })
        {
            return operation.Type is not IArrayTypeSymbol &&
                IsViewAliasDerived(instance, function, aliases);
        }
        if (operation is IConditionalOperation conditional)
        {
            return IsViewAliasDerived(conditional.WhenTrue, function, aliases) ||
                conditional.WhenFalse is not null &&
                IsViewAliasDerived(conditional.WhenFalse, function, aliases);
        }
        if (operation is ICoalesceOperation coalesce)
        {
            return IsViewAliasDerived(coalesce.Value, function, aliases) ||
                IsViewAliasDerived(coalesce.WhenNull, function, aliases);
        }
        if (operation is IInvocationOperation invocation)
        {
            var target = ResolveMethod(invocation.TargetMethod, function);
            if (TryGetFunction(target, out var targetFunction) &&
                targetFunction.Captures.Any(capture => aliases.Contains(capture.Symbol)))
            {
                return true;
            }
            return InvocationViewInputs(invocation)
                .Any(value => IsViewAliasDerived(value, function, aliases));
        }
        return false;
    }

    private bool IsViewReferenceDerived(
        IOperation operation,
        CudaFunctionPlan function,
        ISet<ISymbol> aliases,
        ISet<ISymbol> referenceAliases)
    {
        while (operation is IConversionOperation conversion)
            operation = conversion.Operand;
        if (operation is ILocalReferenceOperation local)
            return referenceAliases.Contains(local.Local);
        if (operation is IArrayElementReferenceOperation element)
            return IsViewAliasDerived(element.ArrayReference, function, aliases);
        if (operation is IImplicitIndexerReferenceOperation indexer)
            return IsViewAliasDerived(indexer.Instance, function, aliases);
        if (operation is IPropertyReferenceOperation
            {
                Property.IsIndexer: true,
                Instance: { } instance
            })
        {
            return IsViewAliasDerived(instance, function, aliases);
        }
        if (operation is IFieldReferenceOperation { Instance: { } fieldInstance })
        {
            return IsViewReferenceDerived(
                fieldInstance,
                function,
                aliases,
                referenceAliases);
        }
        if (operation is IConditionalOperation conditional)
        {
            return IsViewReferenceDerived(
                    conditional.WhenTrue,
                    function,
                    aliases,
                    referenceAliases) ||
                conditional.WhenFalse is not null &&
                IsViewReferenceDerived(
                    conditional.WhenFalse,
                    function,
                    aliases,
                    referenceAliases);
        }
        if (operation is IInvocationOperation invocation &&
            (invocation.TargetMethod.ReturnsByRef || invocation.TargetMethod.ReturnsByRefReadonly))
        {
            return InvocationViewInputs(invocation).Any(value =>
                IsViewAliasDerived(value, function, aliases) ||
                IsViewReferenceDerived(value, function, aliases, referenceAliases));
        }
        return false;
    }

    // A member of a struct that writes changes what it is called on.
    private bool IsWrittenReceiver(IOperation instance, IMethodSymbol member, CudaFunctionPlan function) =>
        CudaStorageAnalysis.MayWriteReceiver(instance, member, function) && !OnlyReads(ResolveMethod(member, function));

    private bool IsViewWriteTargetDerived(
        IOperation operation,
        CudaFunctionPlan function,
        ISet<ISymbol> aliases,
        ISet<ISymbol> referenceAliases)
    {
        if (IsViewReferenceDerived(operation, function, aliases, referenceAliases))
            return true;
        return operation switch
        {
            IArrayElementReferenceOperation element =>
                IsViewAliasDerived(element.ArrayReference, function, aliases),
            IImplicitIndexerReferenceOperation indexer =>
                IsViewAliasDerived(indexer.Instance, function, aliases),
            IPropertyReferenceOperation { Instance: { } instance } =>
                IsViewWriteTargetDerived(instance, function, aliases, referenceAliases),
            IFieldReferenceOperation { Instance: { } instance } =>
                IsViewWriteTargetDerived(instance, function, aliases, referenceAliases),
            _ => false
        };
    }

    private bool TryCollectPurityDependencies(
        CudaFunctionPlan function,
        out HashSet<IMethodSymbol>? dependencies)
    {
        dependencies = null;
        if (function.Syntax.Body is null ||
            IsStorageHandleType(function.Symbol.ReturnType) ||
            function.Symbol.Parameters.Any(parameter =>
                parameter.RefKind != RefKind.None || IsStorageHandleType(parameter.Type)))
        {
            return false;
        }

        // Operators, conversions and record comparisons call methods without an invocation in the syntax.
        foreach (var operation in function.Syntax.GetBodyOperations(function.Model))
        {
            if (MayWriteThroughHiddenCall(operation))
                return false;
            foreach (var implicitMethod in GetCalledImplicitly(operation))
            {
                if (functionPlans.ContainsKey(implicitMethod))
                    (dependencies ??= new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default)).Add(implicitMethod);
                else if (!IsPureCall(implicitMethod))
                    return false;
            }
        }

        return TryCollectPuritySyntaxDependencies(function, ref dependencies);
    }

    private bool TryCollectPuritySyntaxDependencies(
        CudaFunctionPlan function,
        ref HashSet<IMethodSymbol>? dependencies)
    {
        foreach (var node in function.Syntax.Body!.DescendantNodes())
        {
            if (node is InvocationExpressionSyntax invocation)
            {
                var method = function.Syntax.TryGetSyntaxOperation(invocation, out var invOp) &&
                    invOp is IInvocationOperation invocationOp
                        ? invocationOp.TargetMethod
                        : function.Model.GetSymbolInfo(invocation).Symbol as IMethodSymbol;
                if (method is null)
                    return false;
                if (functionPlans.ContainsKey(method))
                    (dependencies ??= new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default)).Add(method);
                else if (!IsPureCall(method))
                    return false;
            }
            // `r = ref x` points a ref local elsewhere and writes nothing.
            else if (node is AssignmentExpressionSyntax { Right: not RefExpressionSyntax } assignment &&
                !IsLocalMutationTarget(assignment.Left, function))
            {
                return false;
            }
            else if (node is PrefixUnaryExpressionSyntax prefix &&
                (prefix.IsKind(SyntaxKind.PreIncrementExpression) ||
                 prefix.IsKind(SyntaxKind.PreDecrementExpression)))
            {
                if (!IsLocalMutationTarget(prefix.Operand, function))
                    return false;
            }
            else if (node is PostfixUnaryExpressionSyntax postfix &&
                !IsLocalMutationTarget(postfix.Operand, function))
            {
                return false;
            }
        }
        return true;
    }

    // What C# calls without naming it for a deconstruction or a conversion of a tuple: a declared Deconstruct, and
    // the conversion operators of the elements.
    // The operations of a control flow graph have no semantic model of their own, so its reader gives one.
    public IEnumerable<IMethodSymbol> GetImplicitCalls(IOperation operation, SemanticModel? known = null) => operation switch
    {
        IDeconstructionAssignmentOperation
        {
            Syntax: AssignmentExpressionSyntax syntax,
            Value.Type: { } source
        } assignment when (known ?? assignment.SemanticModel) is { } model =>
            GetDeconstructionCalls(assignment.Target, model.GetDeconstructionInfo(syntax), source),
        IConversionOperation { Operand.Type: { } source, Type: { } target } when IsTupleType(source) =>
            GetConversionOperators(source, target),
        _ => []
    };

    private IEnumerable<IMethodSymbol> GetDeconstructionCalls(
        IOperation target,
        DeconstructionInfo deconstruction,
        ITypeSymbol source)
    {
        if (target is IDeclarationExpressionOperation declaration)
            target = declaration.Expression;
        if (target is not ITupleOperation tuple)
        {
            if (target.Type is { } type)
            {
                foreach (var method in GetConversionOperators(source, type))
                    yield return method;
            }
            yield break;
        }

        ImmutableArray<ITypeSymbol> parts;
        if (deconstruction.Method is { } deconstruct)
        {
            if (!IsGeneratedRecordMember(deconstruct))
                yield return deconstruct.GetConstructedReducedFrom() ?? deconstruct;
            else if (source is INamedTypeSymbol record)
            {
                foreach (var getter in GetComponentGetters(record))
                    yield return getter;
            }
            parts = deconstruct.Parameters
                .Where(static parameter => parameter.RefKind == RefKind.Out)
                .Select(static parameter => parameter.Type)
                .ToImmutableArray();
        }
        else if (source is INamedTypeSymbol { IsTupleType: true } named)
        {
            parts = named.TupleElements.Select(static element => element.Type).ToImmutableArray();
        }
        else
        {
            yield break;
        }
        for (var index = 0; index < parts.Length; index++)
        {
            foreach (var method in GetDeconstructionCalls(tuple.Elements[index], deconstruction.Nested[index], parts[index]))
                yield return method;
        }
    }

    // The getters with a body that a generated Deconstruct calls.
    private static IEnumerable<IMethodSymbol> GetComponentGetters(INamedTypeSymbol record)
    {
        foreach (var component in GetRecordComponents(record))
        {
            if (component is IPropertySymbol { GetMethod: { } getter } && HasSourceBody(getter))
                yield return getter;
        }
    }

    private IEnumerable<IMethodSymbol> GetConversionOperators(ITypeSymbol source, ITypeSymbol target)
    {
        var conversion = compilation.ClassifyConversion(source, target);
        if (conversion.IsIdentity)
            yield break;
        if (source is INamedTypeSymbol { IsTupleType: true } from &&
            target is INamedTypeSymbol { IsTupleType: true } to &&
            from.TupleElements.Length == to.TupleElements.Length)
        {
            for (var index = 0; index < from.TupleElements.Length; index++)
            {
                foreach (var method in GetConversionOperators(from.TupleElements[index].Type, to.TupleElements[index].Type))
                    yield return method;
            }
        }
        else if (conversion.MethodSymbol is { } method &&
            !symbols.IsIndexType(method.ContainingType))
        {
            yield return method;
        }
    }

    public IEnumerable<IMethodSymbol> GetCalledImplicitly(IOperation operation, SemanticModel? known = null) => operation switch
    {
        ITupleBinaryOperation tuple => GetComparedEquals(tuple.LeftOperand.Type),
        IBinaryOperation { OperatorMethod: { } method } binary when IsGeneratedRecordMember(method) =>
            GetComparedEquals(binary.LeftOperand.Type),
        IBinaryOperation { OperatorMethod: { } method } => [method],
        IUnaryOperation { OperatorMethod: { } method } => [method],
        IConversionOperation { OperatorMethod: { } method } => [method],
        ICompoundAssignmentOperation { OperatorMethod: { } method } => [method],
        IIncrementOrDecrementOperation { OperatorMethod: { } method } => [method],
        IDeconstructionAssignmentOperation or IConversionOperation => GetImplicitCalls(operation, known),
        _ => []
    };

    // True when the call writes nothing but its own variables. Only then does a callee see the same value through a
    // copy of its argument as through the argument itself. Stricter than purity: getters, constructors and writes
    // through ref locals count; wider in that in parameters and expression bodies are read.
    public bool OnlyReads(IMethodSymbol method)
    {
        if (onlyReadsCache.TryGetValue(method, out var cached))
            return cached;
        var hitCycle = false;
        return OnlyReads(method, null, ref hitCycle);
    }

    // True when what the call gives back can hold the address of an argument or of its instance.
    public bool CanReturnAnAddress(IMethodSymbol method) =>
        canReturnAddressCache.GetOrAdd(
            method,
            static (target, self) =>
                target.ReturnsByRef ||
                target.ReturnsByRefReadonly ||
                self.CanHoldAnAddress(
                    target.MethodKind == MethodKind.Constructor ? target.ContainingType : target.ReturnType),
            this);

    private bool CanHoldAnAddress(ITypeSymbol type)
    {
        if (type is IPointerTypeSymbol or IFunctionPointerTypeSymbol or IArrayTypeSymbol or ITypeParameterSymbol ||
            type.IsRefLikeType ||
            IsArrayViewType(type))
        {
            return true;
        }
        if (type is not INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } structure)
            return false;
        if (canHoldAddressCache.TryGetValue(structure, out var cached))
            return cached;
        var hitCycle = false;
        return CanHoldAnAddressCore(structure, null, ref hitCycle);
    }

    private bool CanHoldAnAddressCore(
        INamedTypeSymbol structure,
        HashSet<ITypeSymbol>? seen,
        ref bool hitCycle)
    {
        if (canHoldAddressCache.TryGetValue(structure, out var cached))
            return cached;
        seen ??= new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
        if (!seen.Add(structure))
        {
            hitCycle = true;
            return false;
        }
        var localCycle = false;
        var result = false;
        foreach (var member in structure.GetMembers())
        {
            if (member is not IFieldSymbol { IsStatic: false } field)
                continue;
            var fieldType = field.Type;
            if (fieldType is IPointerTypeSymbol or IFunctionPointerTypeSymbol or IArrayTypeSymbol or ITypeParameterSymbol ||
                fieldType.IsRefLikeType ||
                IsArrayViewType(fieldType))
            {
                result = true;
                break;
            }
            if (fieldType is INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } nested &&
                CanHoldAnAddressCore(nested, seen, ref localCycle))
            {
                result = true;
                break;
            }
        }
        if (localCycle)
        {
            hitCycle = true;
        }
        else
        {
            seen.Remove(structure);
            canHoldAddressCache.TryAdd(structure, result);
        }
        return result;
    }

    private bool OnlyReads(IMethodSymbol method, HashSet<IMethodSymbol>? seen, ref bool hitCycle)
    {
        if (onlyReadsCache.TryGetValue(method, out var cached))
            return cached;
        if (!functionPlans.TryGetValue(method, out var function))
        {
            var externalPure = IsPureCall(method);
            onlyReadsCache.TryAdd(method, externalPure);
            return externalPure;
        }
        if (function.IsExternal || function.HasAsmAttribute)
        {
            onlyReadsCache.TryAdd(method, function.IsPureExternal);
            return function.IsPureExternal;
        }
        seen ??= new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        if (!seen.Add(method))
        {
            hitCycle = true;
            return true;
        }
        var localCycle = false;
        var result = ComputeOnlyReads(function, seen, ref localCycle);
        if (localCycle)
        {
            hitCycle = true;
        }
        else
        {
            seen.Remove(method);
            onlyReadsCache.TryAdd(method, result);
        }
        return result;
    }

    private bool ComputeOnlyReads(CudaFunctionPlan function, HashSet<IMethodSymbol> seen, ref bool hitCycle)
    {
        if (!function.Syntax.GetFeatures(function.Model).HasAllRootOperations)
            return false;
        foreach (var item in GetFunctionOperations(function))
        {
            if (!WritesOnlyOwnVariables(item, function.Symbol, seen, ref hitCycle))
                return false;
        }
        return true;
    }

    private bool WritesOnlyOwnVariables(
        IOperation operation,
        IMethodSymbol owner,
        HashSet<IMethodSymbol> seen,
        ref bool hitCycle)
    {
        var target = operation switch
        {
            ISimpleAssignmentOperation { IsRef: true } => null,
            IAssignmentOperation assignment => assignment.Target,
            IIncrementOrDecrementOperation increment => increment.Target,
            _ => null
        };
        var thisIsOwn = owner.MethodKind is MethodKind.Constructor or MethodKind.PropertySet;
        if (target is not null && !IsOwnVariable(target, owner, thisIsOwn))
            return false;
        if (operation is IInvocationOperation invocation)
            return OnlyReads(invocation.TargetMethod.ReducedFrom ?? invocation.TargetMethod, seen, ref hitCycle);
        if (MayWriteThroughHiddenCall(operation, seen, ref hitCycle))
            return false;
        foreach (var method in GetCalledImplicitly(operation))
        {
            if (!OnlyReads(method, seen, ref hitCycle))
                return false;
        }
        return true;
    }

    // A constructor and a property getter are called without an invocation.
    private bool MayWriteThroughHiddenCall(IOperation operation)
    {
        var hitCycle = false;
        return MayWriteThroughHiddenCall(operation, null, ref hitCycle);
    }

    private bool MayWriteThroughHiddenCall(
        IOperation operation,
        HashSet<IMethodSymbol>? seen,
        ref bool hitCycle)
    {
        var called = operation switch
        {
            IObjectCreationOperation creation => creation.Constructor,
            IPropertyReferenceOperation property => property.Property.GetMethod,
            _ => null
        };
        if (called is null || called.IsImplicitlyDeclared && called.MethodKind == MethodKind.Constructor)
            return false;
        return functionPlans.ContainsKey(called)
            ? !OnlyReads(called, seen, ref hitCycle)
            : IsPlannedFunctionDefinition(called);
    }

    // The extra condition of purity: a deconstruction or a discard is not looked into.
    private bool IsLocalMutationTarget(ExpressionSyntax expression, CudaFunctionPlan function)
    {
        while (expression is ParenthesizedExpressionSyntax parenthesized)
            expression = parenthesized.Expression;
        var target = function.Syntax.TryGetSyntaxOperation(expression, out var cached)
            ? cached
            : function.Model.GetOperation(expression);
        return target is not null &&
            target is not (ITupleOperation or IDeclarationExpressionOperation or IDiscardOperation) &&
            IsOwnVariable(target, function.Symbol, thisIsOwn: false);
    }

    // The one rule for what a function may write and nobody else can see: its locals and by-value parameters, what
    // they hold by value, and the elements of its own fixed local arrays. A constructor and a setter are also asked
    // about `this`, which their caller has then judged.
    private bool IsOwnVariable(IOperation target, IMethodSymbol owner, bool thisIsOwn) => target switch
    {
        ILocalReferenceOperation { Local.RefKind: RefKind.None } local =>
            SymbolEqualityComparer.Default.Equals(local.Local.ContainingSymbol, owner),
        IParameterReferenceOperation { Parameter.RefKind: RefKind.None } parameter =>
            SymbolEqualityComparer.Default.Equals(parameter.Parameter.ContainingSymbol, owner),
        IInstanceReferenceOperation { ReferenceKind: InstanceReferenceKind.ContainingTypeInstance } => thisIsOwn,
        IFieldReferenceOperation { Field.IsStatic: false, Instance: { Type.IsValueType: true } instance } =>
            IsOwnVariable(instance, owner, thisIsOwn),
        IPropertyReferenceOperation { Instance: { Type.IsValueType: true } instance } property =>
            IsOwnVariable(instance, owner, thisIsOwn) &&
            (TryGetProperty(property.Property, out _) ||
                property.Property.SetMethod is { } setter && functionPlans.ContainsKey(setter) && OnlyReads(setter)),
        ITupleOperation tuple => tuple.Elements.All(element => IsOwnVariable(element, owner, thisIsOwn)),
        IDeclarationExpressionOperation declaration => IsOwnVariable(declaration.Expression, owner, thisIsOwn),
        IConversionOperation { Conversion.IsIdentity: true } conversion =>
            IsOwnVariable(conversion.Operand, owner, thisIsOwn),
        IParenthesizedOperation parenthesized => IsOwnVariable(parenthesized.Operand, owner, thisIsOwn),
        IDiscardOperation => true,
        _ => IsOwnArrayElement(target, owner)
    };

    private bool IsOwnArrayElement(IOperation element, IMethodSymbol owner) =>
        element is { Syntax: ElementAccessExpressionSyntax access, SemanticModel: { } model } &&
        model.GetSymbolInfo(access.Expression).Symbol is ILocalSymbol local &&
        SymbolEqualityComparer.Default.Equals(local.ContainingSymbol, owner) &&
        local.DeclaringSyntaxReferences.FirstOrDefault()?.GetSyntax() is
            VariableDeclaratorSyntax { Parent.Parent: LocalDeclarationStatementSyntax declaration } &&
        fixedLocalArrays.ContainsKey(declaration) &&
        IsNeverRebound(local, model);

    // True when the local still names what it was declared with: never assigned again, passed by ref or out, or
    // taken the address of.
    public static bool IsNeverRebound(ILocalSymbol local, SemanticModel model)
    {
        var declarator = local.DeclaringSyntaxReferences.FirstOrDefault()?.GetSyntax();
        var member = declarator?.Ancestors().OfType<MemberDeclarationSyntax>().FirstOrDefault();
        return member is not null &&
            !member.DescendantNodes().OfType<IdentifierNameSyntax>().Any(name =>
                string.Equals(name.Identifier.ValueText, local.Name, StringComparison.Ordinal) &&
                IsReboundAt(name) &&
                SymbolEqualityComparer.Default.Equals(model.GetSymbolInfo(name).Symbol, local));
    }

    private static bool IsReboundAt(ExpressionSyntax expression)
    {
        while (expression.Parent is ParenthesizedExpressionSyntax parenthesized)
            expression = parenthesized;
        return expression.Parent switch
        {
            AssignmentExpressionSyntax assignment => assignment.Left == expression,
            PrefixUnaryExpressionSyntax unary => unary.Kind() is SyntaxKind.PreIncrementExpression or
                SyntaxKind.PreDecrementExpression or SyntaxKind.AddressOfExpression,
            PostfixUnaryExpressionSyntax unary => unary.Kind() is SyntaxKind.PostIncrementExpression or
                SyntaxKind.PostDecrementExpression,
            RefExpressionSyntax => true,
            ArgumentSyntax { Parent: TupleExpressionSyntax tuple } => IsReboundAt(tuple),
            ArgumentSyntax argument => argument.RefKindKeyword.Kind() is SyntaxKind.RefKeyword or SyntaxKind.OutKeyword,
            _ => false
        };
    }

    private List<CudaStructPlan> OrderStructs(IReadOnlyCollection<CudaStructPlan> structures)
    {
        var ordered = new List<CudaStructPlan>();
        var visited = new HashSet<INamedTypeSymbol>(SymbolEqualityComparer.Default);
        var visiting = new HashSet<INamedTypeSymbol>(SymbolEqualityComparer.Default);

        foreach (var structure in structures.OrderBy(
                     static item => item.EmittedName,
                     StringComparer.Ordinal))
            Visit(structure);
        return ordered;

        void Visit(CudaStructPlan structure)
        {
            if (!visited.Add(structure.Symbol))
                return;
            visiting.Add(structure.Symbol);
            foreach (var field in structure.StorageMembers.OrderBy(
                         static item => item.Symbol.Name,
                         StringComparer.Ordinal))
            {
                var fieldType = field.ElementType;
                if (field.Symbol.IsStatic ||
                    fieldType is IPointerTypeSymbol ||
                    fieldType is not INamedTypeSymbol named ||
                    !structPlans.TryGetValue(named, out var dependency) ||
                    dependency.IsExternal)
                {
                    continue;
                }

                if (visiting.Contains(dependency.Symbol))
                {
                    ReportUnsupportedSyntax(structure.Syntax);
                    continue;
                }
                Visit(dependency);
            }
            visiting.Remove(structure.Symbol);
            ordered.Add(structure);
        }
    }

    private bool TryCreateFixedLocalArrayPlan(
        LocalDeclarationStatementSyntax declaration,
        ILocalSymbol local,
        SemanticModel model,
        out CudaFixedLocalArrayPlan plan)
    {
        plan = null!;
        if (declaration.Declaration.Variables.Count != 1 ||
            declaration.Declaration.Type is IdentifierNameSyntax { Identifier.ValueText: "var" })
        {
            return false;
        }

        var variable = declaration.Declaration.Variables[0];
        if (variable.Initializer?.Value is not { } initializer ||
            !TryGetFixedArrayElementType(local.Type, out var elementType, out var readOnly))
        {
            return false;
        }

        if (!TryParseFixedLocalArrayInitializer(
                initializer,
                model,
                elementType,
                readOnly,
                out var size,
                out var expressions,
                out var zeroInitialize,
                out var allowsEmpty))
        {
            return false;
        }

        if (initializer is StackAllocArrayCreationExpressionSyntax { Initializer: null } &&
            !IsSkipLocalsInit(local))
        {
            zeroInitialize = true;
        }

        var initializerExpressions = expressions ?? [];
        int length;
        if (size is not null)
        {
            if (!TryGetCompileTimeInt(size, model, out var value))
                return false;
            length = value;
        }
        else
        {
            length = initializerExpressions.Length;
        }
        if (length < 0 ||
            length == 0 && (!allowsEmpty || local.Type is IPointerTypeSymbol) ||
            (!initializerExpressions.IsEmpty && initializerExpressions.Length != length))
        {
            return false;
        }

        plan = new CudaFixedLocalArrayPlan(
            local,
            elementType,
            length,
            readOnly,
            local.Type is IPointerTypeSymbol,
            zeroInitialize,
            initializerExpressions);
        if (length > MaximumFixedLocalElementCount && !plan.IsPointer)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.FixedLocalStorageLimit,
                initializer.GetLocation(),
                local.Name,
                length,
                MaximumFixedLocalElementCount));
        }
        return true;
    }

    internal bool TryGetTypeLayout(ITypeSymbol type, out int size, out int alignment) =>
        EnsureLayoutEngine().TryGetTypeLayout(type, out size, out alignment, out _);

    [System.Diagnostics.CodeAnalysis.SuppressMessage("Performance", "CA1822:Mark members as static", Justification = "Retained as an instance helper for CudaMemoryWarningAnalysis callers.")]
    internal bool IsCudaDynamicSharedViewMethod(IMethodSymbol method)
    {
        _ = method;
        return false;
    }

    [System.Diagnostics.CodeAnalysis.SuppressMessage("Performance", "CA1822:Mark members as static", Justification = "Retained as an instance helper for CudaMemoryWarningAnalysis callers.")]
    internal bool IsCudaVolatileStoreMethod(IMethodSymbol method) =>
        TryGetBuiltInLanguageCallPlan(method, out var languageCall) &&
        languageCall.Kind == CudaCallKind.FunctionsVolatileStore;

    [System.Diagnostics.CodeAnalysis.SuppressMessage("Performance", "CA1822:Mark members as static", Justification = "Retained as an instance helper for CudaMemoryWarningAnalysis callers.")]
    internal bool IsAtomicMethod(IMethodSymbol method)
    {
        if (CudaFunctionsMetadata.IsAtomicRefType(method.ContainingType))
            return true;
        return CudaFunctionsMetadata.TryGetMethodCallPlan(method, out var functionCall) &&
            (functionCall.Kind == CudaCallKind.FunctionsAtomicRefMethod ||
             CudaFunctionsMetadata.IsAtomicTargetCall(functionCall.Name));
    }

    [System.Diagnostics.CodeAnalysis.SuppressMessage("Performance", "CA1822:Mark members as static", Justification = "Retained as an instance helper for CudaMemoryWarningAnalysis callers.")]
    internal bool IsSyncThreadsMethod(IMethodSymbol method) =>
        CudaFunctionsMetadata.TryGetMethodCallPlan(method, out var functionCall) &&
        string.Equals(functionCall.Name, "__syncthreads", StringComparison.Ordinal);

    internal static bool IsThreadCoordinateProperty(IPropertySymbol property) =>
        CudaFunctionsMetadata.TryGetBuiltInPropertyName(property, out var cudaName) &&
        cudaName is "threadIdx" or "blockIdx" or "laneid";

    internal static bool IsIntraBlockThreadProperty(IPropertySymbol property) =>
        CudaFunctionsMetadata.TryGetBuiltInPropertyName(property, out var cudaName) &&
        cudaName is "threadIdx" or "laneid";

    internal static bool IsIntraBlockThreadMember(IPropertySymbol property, IOperation? instance)
    {
        if (IsIntraBlockThreadProperty(property))
            return true;
        if (instance is IPropertyReferenceOperation parent && IsIntraBlockThreadProperty(parent.Property))
            return true;
        if (instance is IFieldReferenceOperation field &&
            CudaFunctionsMetadata.TryGetVectorFieldName(field.Field, out _) &&
            field.Instance is IPropertyReferenceOperation vecParent &&
            IsIntraBlockThreadProperty(vecParent.Property))
        {
            return true;
        }
        return false;
    }

    internal static bool IsThreadCoordinateMember(IPropertySymbol property, IOperation? instance)
    {
        if (IsThreadCoordinateProperty(property))
            return true;
        if (instance is IPropertyReferenceOperation parent && IsThreadCoordinateProperty(parent.Property))
            return true;
        if (instance is IFieldReferenceOperation field &&
            CudaFunctionsMetadata.TryGetVectorFieldName(field.Field, out _) &&
            field.Instance is IPropertyReferenceOperation vecParent &&
            IsThreadCoordinateProperty(vecParent.Property))
        {
            return true;
        }
        return false;
    }

    internal static bool IsSkipLocalsInit(ILocalSymbol local)
    {
        for (ISymbol? symbol = local.ContainingSymbol; symbol is not null; symbol = symbol.ContainingSymbol)
        {
            if (HasSkipLocalsInit(symbol))
                return true;
            if (symbol is IMethodSymbol { AssociatedSymbol: { } associated } && HasSkipLocalsInit(associated))
                return true;
        }
        return HasSkipLocalsInit(local.ContainingModule);
    }

    private static bool HasSkipLocalsInit(ISymbol symbol) =>
        symbol.GetAttributes().Any(static attribute =>
            string.Equals(attribute.AttributeClass?.Name, "SkipLocalsInitAttribute", StringComparison.Ordinal) &&
            string.Equals(
                attribute.AttributeClass?.ContainingNamespace?.ToDisplayString(),
                "System.Runtime.CompilerServices",
                StringComparison.Ordinal));

    private static bool TryParseFixedLocalArrayInitializer(
        ExpressionSyntax initializer,
        SemanticModel model,
        ITypeSymbol elementType,
        bool readOnly,
        out ExpressionSyntax? size,
        out ImmutableArray<ExpressionSyntax>? expressions,
        out bool zeroInitialize,
        out bool allowsEmpty)
    {
        size = null;
        expressions = null;
        zeroInitialize = false;
        allowsEmpty = false;
        switch (initializer)
        {
            case StackAllocArrayCreationExpressionSyntax
            {
                Type: ArrayTypeSyntax
                {
                    ElementType: var stackElement,
                    RankSpecifiers: [{ Sizes: [var stackSize] }]
                },
                Initializer: var stackInitializer
            }:
                if (!SymbolEqualityComparer.Default.Equals(
                        model.GetTypeInfo(stackElement).Type,
                        elementType))
                {
                    return false;
                }
                size = stackSize is OmittedArraySizeExpressionSyntax ? null : stackSize;
                expressions = stackInitializer?.Expressions.ToImmutableArray();
                if (readOnly && stackInitializer is null)
                    return false;
                break;
            case ArrayCreationExpressionSyntax
            {
                Type:
                {
                    ElementType: var arrayElement,
                    RankSpecifiers: [{ Sizes: [var arraySize] }]
                },
                Initializer: var arrayInitializer
            }:
                if (!SymbolEqualityComparer.Default.Equals(
                        model.GetTypeInfo(arrayElement).Type,
                        elementType))
                {
                    return false;
                }
                size = arraySize is OmittedArraySizeExpressionSyntax ? null : arraySize;
                expressions = arrayInitializer?.Expressions.ToImmutableArray();
                zeroInitialize = arrayInitializer is null;
                allowsEmpty = arrayInitializer is not null;
                break;
            case ImplicitArrayCreationExpressionSyntax { Initializer: var implicitInitializer }:
                expressions = implicitInitializer.Expressions.ToImmutableArray();
                allowsEmpty = true;
                break;
            case CollectionExpressionSyntax collection:
                if (collection.Elements.Any(static item => item is not ExpressionElementSyntax))
                    return false;
                expressions = collection.Elements
                    .Cast<ExpressionElementSyntax>()
                    .Select(static item => item.Expression)
                    .ToImmutableArray();
                allowsEmpty = true;
                break;
            default:
                return false;
        }
        return true;
    }

    internal bool TryGetFixedArrayElementType(
        ITypeSymbol localType,
        out ITypeSymbol elementType,
        out bool readOnly)
    {
        if (localType is IPointerTypeSymbol pointer)
        {
            elementType = pointer.PointedAtType;
            readOnly = false;
            return true;
        }

        if (localType is IArrayTypeSymbol { Rank: 1 } array)
        {
            elementType = array.ElementType;
            readOnly = false;
            return true;
        }

        if (localType is INamedTypeSymbol named &&
            named.TypeArguments is [var argument] &&
            symbols.IsSpanType(named, out readOnly))
        {
            elementType = argument;
            return true;
        }

        elementType = null!;
        readOnly = false;
        return false;
    }

    private static bool TryGetConstantValues(
        ExpressionSyntax? initializer,
        SemanticModel model,
        ITypeSymbol elementType,
        out ImmutableArray<object> values)
    {
        IEnumerable<ExpressionSyntax>? expressions;
        if (initializer is CollectionExpressionSyntax collection)
        {
            if (collection.Elements.Any(static element => element is not ExpressionElementSyntax))
            {
                values = [];
                return false;
            }
            expressions = collection.Elements
                .Cast<ExpressionElementSyntax>()
                .Select(static element => element.Expression);
        }
        else
        {
            expressions = initializer switch
            {
                ArrayCreationExpressionSyntax { Initializer: { } array } => array.Expressions,
                ImplicitArrayCreationExpressionSyntax { Initializer: { } array } =>
                    array.Expressions,
                _ => null
            };
        }
        if (expressions is null)
        {
            values = [];
            return false;
        }

        var clrType = GetParameterClrType(elementType.SpecialType)!;
        var builder = ImmutableArray.CreateBuilder<object>();
        foreach (var expression in expressions)
        {
            var constant = model.GetConstantValue(expression);
            if (constant is not { HasValue: true, Value: { } raw } ||
                !TryConvertConstant(raw, clrType, out var value))
            {
                values = [];
                return false;
            }
            builder.Add(value);
        }
        values = builder.ToImmutable();
        return true;
    }

    // The constant of an element expression has the type of the expression; the element has the array's type.
    private static bool TryConvertConstant(object raw, Type clrType, out object value)
    {
        value = raw;
        if (raw.GetType() == clrType)
            return true;
        if (clrType == typeof(char) || clrType == typeof(bool) || raw is bool)
            return false;
        try
        {
            value = Convert.ChangeType(raw, clrType, System.Globalization.CultureInfo.InvariantCulture);
            return true;
        }
        catch (Exception exception) when (exception is InvalidCastException or OverflowException or FormatException)
        {
            return false;
        }
    }

    internal static string FormatConstantList(IEnumerable<object> values, ITypeSymbol elementType) =>
        "{ " + string.Join(", ", values.Select(value => CudaOperationLowerer.FormatConstant(value, elementType))) + " }";

    // A device function whose C# name is one of CUDA's gets a name of its own. A name the source asks for and the name
    // of a kernel, which the host looks up, are not changed: RegisterIdentifier refuses them.
    private string DeclaredFunctionName(IMethodSymbol symbol, AttributeData? namingAttribute, bool external)
    {
        if (namingAttribute is not null &&
            GetNamedString(namingAttribute, nameof(CudaDeviceAttribute.Name)) is { } chosen)
        {
            return chosen;
        }

        return !external && CudaIdentifier.IsCudaMathName(symbol.Name) && GetAttribute(symbol, GlobalAttributeName) is null
            ? $"{NormalizeIdentifierPart(symbol.ContainingType.Name)}_{symbol.Name}"
            : symbol.Name;
    }
    private string RegisterIdentifier(ISymbol symbol, string name, Location location)
    {
        if (!IsExternalDeclaration(symbol) &&
            !(symbol is IMethodSymbol method && GetAttribute(method, GlobalAttributeName) is not null) &&
            CudaIdentifier.ContainsNonAscii(name) &&
            SyntaxFacts.IsValidIdentifier(name))
        {
            name = CudaIdentifier.MangleUnicode(name);
        }
        if (!CudaIdentifier.IsValid(name) ||
            ((CudaIdentifier.IsForExternalDeclarationsOnly(name) ||
              (symbol is IMethodSymbol && CudaIdentifier.IsCudaMathName(name))) &&
             !IsExternalDeclaration(symbol)))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidIdentifier,
                location,
                name));
            name = "csharp2cuda_invalid_identifier";
        }
        identifierNames[symbol] = name;
        usedIdentifierNames.Add(name);
        return name;
    }

    private bool IsExternalDeclaration(ISymbol symbol) =>
        GetAttribute(symbol, ExternalAttributeName) is not null ||
        GetAttribute(symbol, ExternalDeviceAttributeName) is not null;

    private string ReportUnsupportedType(ITypeSymbol type, Location location, ref bool errorOccurred)
    {
        errorOccurred = true;
        var display = type.ToDisplayString();
        var key = $"{location.SourceTree?.FilePath}|{location.SourceSpan}|{display}";
        if (threadDiagnostics is { } sink)
        {
            threadReportedTypes ??= new HashSet<string>(StringComparer.Ordinal);
            if (threadReportedTypes.Add(key))
            {
                threadUnsupportedTypeKeys ??= [];
                threadUnsupportedTypeKeys[sink.Count] = key;
                sink.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedType,
                    location,
                    display));
            }
        }
        else if (reportedTypes.Add(key))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedType,
                location,
                display));
        }
        return "csharp2cuda_unsupported_type";
    }

    [Flags]
    private enum CallPlanFlags
    {
        None = 0,
        UsesArrayViews = 1,
        UsesAtomics = 2,
        UsesReadOnly = 4,
        UsesPointerComparison = 8,
        UsesGlobalTimer = 16
    }

    private sealed record CachedCallPlan(
        CudaCallPlan? Plan,
        CallPlanFlags Flags,
        CudaFloatFtzPlan? FtzPlan,
        string? DotNetHelperMethod);

    private sealed class ViewCandidate(
        CudaFunctionPlan function,
        IOperation root,
        ImmutableArray<IOperation> operations,
        ISymbol symbol,
        IParameterSymbol? parameter,
        HashSet<ISymbol> aliases,
        HashSet<ISymbol> referenceAliases)
    {
        public CudaFunctionPlan Function { get; } = function;
        public IOperation Root { get; } = root;
        public ImmutableArray<IOperation> Operations { get; } = operations;
        public ISymbol Symbol { get; } = symbol;
        public IParameterSymbol? Parameter { get; } = parameter;
        public HashSet<ISymbol> Aliases { get; } = aliases;
        public HashSet<ISymbol> ReferenceAliases { get; } = referenceAliases;
        public bool IsWritable { get; set; }
    }

    private sealed class SymbolStringKeyComparer : IEqualityComparer<(ISymbol Symbol, string MetadataName)>
    {
        public static readonly SymbolStringKeyComparer Instance = new();

        public bool Equals(
            (ISymbol Symbol, string MetadataName) x,
            (ISymbol Symbol, string MetadataName) y) =>
            SymbolEqualityComparer.Default.Equals(x.Symbol, y.Symbol) &&
            string.Equals(x.MetadataName, y.MetadataName, StringComparison.Ordinal);

        public int GetHashCode((ISymbol Symbol, string MetadataName) obj) =>
            HashCode.Combine(
                SymbolEqualityComparer.Default.GetHashCode(obj.Symbol),
                StringComparer.Ordinal.GetHashCode(obj.MetadataName));
    }

    private sealed class FormattedTypeKeyComparer : IEqualityComparer<(ITypeSymbol Type, bool DeepReadOnly)>
    {
        public static readonly FormattedTypeKeyComparer Instance = new();

        public bool Equals(
            (ITypeSymbol Type, bool DeepReadOnly) x,
            (ITypeSymbol Type, bool DeepReadOnly) y) =>
            x.DeepReadOnly == y.DeepReadOnly &&
            SymbolEqualityComparer.Default.Equals(x.Type, y.Type);

        public int GetHashCode((ITypeSymbol Type, bool DeepReadOnly) obj) =>
            HashCode.Combine(
                SymbolEqualityComparer.Default.GetHashCode(obj.Type),
                obj.DeepReadOnly);
    }

    private readonly struct FunctionIndexComparer(List<CudaFunctionPlan> functions) : IComparer<int>
    {
        public int Compare(int x, int y)
        {
            var left = functions[x];
            var right = functions[y];
            var cmp = string.CompareOrdinal(left.EmittedName, right.EmittedName);
            if (cmp != 0)
                return cmp;
            cmp = string.CompareOrdinal(
                left.Symbol.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat),
                right.Symbol.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat));
            return cmp != 0 ? cmp : x.CompareTo(y);
        }
    }

    private void ReportUnsupportedSyntax(SyntaxNode syntax) =>
        AddDiagnostic(Diagnostic.Create(
            CudaDiagnostics.UnsupportedSyntax,
            syntax.GetLocation(),
            syntax.Kind().ToString()));

    private void ReportInvalidStorage(SyntaxNode syntax, string name) =>
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.InvalidStorage,
            syntax.GetLocation(),
            name));

    private void ReportCollision(string name, Location location, Location? first = null) =>
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.DeclarationCollision,
            location,
            first is null ? null : [first],
            name));

    private bool HasOnlyAttributes(
        SyntaxList<AttributeListSyntax> attributeLists,
        params ReadOnlySpan<string> allowed) =>
        HasOnlyAttributes(attributeLists, symbol: null, allowed);

    private bool HasOnlyAttributes(
        SyntaxList<AttributeListSyntax> attributeLists,
        ISymbol? symbol,
        params ReadOnlySpan<string> allowed)
    {
        if (attributeLists.Count == 0)
            return true;
        ImmutableArray<AttributeData> symbolAttributes = symbol is not null ? symbol.GetAttributes() : [];
        foreach (var list in attributeLists)
        {
            foreach (var attribute in list.Attributes)
            {
                ITypeSymbol? attributeType = null;
                if (list.Target is null && !symbolAttributes.IsEmpty)
                {
                    foreach (var data in symbolAttributes)
                    {
                        if (data.ApplicationSyntaxReference is { } reference &&
                            reference.Span == attribute.Span &&
                            ReferenceEquals(reference.SyntaxTree, attribute.SyntaxTree))
                        {
                            if (data.AttributeConstructor is null)
                                return false;
                            attributeType = data.AttributeClass;
                            break;
                        }
                    }
                }
                if (attributeType is null)
                {
                    var model = GetSemanticModel(attribute);
                    if (model.GetSymbolInfo(attribute).Symbol is not IMethodSymbol attributeConstructor)
                        return false;
                    attributeType = attributeConstructor.ContainingType;
                }
                var matched = false;
                foreach (ref readonly var name in allowed)
                {
                    if (symbols.IsAttributeType(attributeType, name))
                    {
                        matched = true;
                        break;
                    }
                }
                if (!matched)
                    return false;
            }
        }
        return true;
    }

    private static string? GetNamedString(AttributeData attribute, string name)
    {
        foreach (var argument in attribute.NamedArguments)
        {
            if (string.Equals(argument.Key, name, StringComparison.Ordinal))
                return argument.Value.Value as string;
        }
        return null;
    }

    private static bool GetNamedBoolean(AttributeData attribute, string name, bool defaultValue)
    {
        foreach (var argument in attribute.NamedArguments)
        {
            if (string.Equals(argument.Key, name, StringComparison.Ordinal) && argument.Value.Value is bool value)
                return value;
        }
        return defaultValue;
    }

    private static Location GetNameLocation(IMethodSymbol method, AttributeData attribute)
    {
        if (attribute.ApplicationSyntaxReference?.GetSyntax() is AttributeSyntax syntax)
        {
            var argument = syntax.ArgumentList?.Arguments.FirstOrDefault(item => string.Equals(item.NameEquals?.Name.Identifier.ValueText, nameof(CudaDeviceAttribute.Name), StringComparison.Ordinal));
            if (argument is not null)
                return argument.Expression.GetLocation();
        }
        return method.Locations.FirstOrDefault() ?? Location.None;
    }

    private bool HasCudaFunctionContract(
        SemanticModel model,
        MethodDeclarationSyntax syntax) =>
        (syntax.AttributeLists.Count > 0 || syntax.Modifiers.Any(SyntaxKind.PartialKeyword)) &&
        model.GetDeclaredSymbol(syntax) is IMethodSymbol symbol &&
        HasCudaFunctionContract(symbol);

    private bool HasCudaFunctionContract(IMethodSymbol symbol) =>
        !symbol.GetAttributes().IsEmpty &&
        (GetAttribute(symbol, DeviceAttributeName) is not null ||
         GetAttribute(symbol, GlobalAttributeName) is not null ||
         GetAttribute(symbol, ExternalAttributeName) is not null ||
         GetAttribute(symbol, ExternalDeviceAttributeName) is not null ||
         GetAttribute(symbol, LaunchBoundsAttributeName) is not null ||
         GetAttribute(symbol, MaxRegistersAttributeName) is not null ||
         GetAttribute(symbol, NvPureAttributeName) is not null ||
         GetAttribute(symbol, NvAbiAttributeName) is not null ||
         GetAttribute(symbol, MmaThroughputAttributeName) is not null ||
         GetAttribute(symbol, AsmAttributeName) is not null ||
         CudaFunctionQualifiers.TryGetAttributeByFullName(symbol, CudaFunctionQualifiers.ClusterDimsAttributeName) is not null ||
         CudaFunctionQualifiers.TryGetAttributeByFullName(symbol, CudaFunctionQualifiers.CutileHintAttributeName) is not null);

    private bool HasCudaConstantContract(
        SemanticModel model,
        FieldDeclarationSyntax syntax) =>
        syntax.AttributeLists.Count > 0 &&
        syntax.Declaration.Variables
            .Select(variable => model.GetDeclaredSymbol(variable))
            .OfType<IFieldSymbol>()
            .Any(symbol => GetAttribute(symbol, ConstantAttributeName) is not null);

    private readonly record struct ReachabilityWalk(
        List<CudaFunctionPlan> Functions,
        Queue<CudaFunctionPlan> Queue,
        Dictionary<IMethodSymbol, CudaCallParent?> Parents,
        Dictionary<IMethodSymbol, List<CudaCallEdge>> Edges,
        HashSet<IMethodSymbol> SkippedTargets,
        HashSet<IMethodSymbol> NonConstevalPlanned);

    private ref struct CallSiteCollector
    {
        private ImmutableArray<CudaCallSite>.Builder? sites;
        private int previousSpanStart;
        private bool unsorted;

        public void Add(CudaCallSite site)
        {
            var spanStart = site.Syntax.SpanStart;
            if (sites is null)
                sites = ImmutableArray.CreateBuilder<CudaCallSite>();
            else if (spanStart < previousSpanStart)
                unsorted = true;
            previousSpanStart = spanStart;
            sites.Add(site);
        }

        public readonly ImmutableArray<CudaCallSite> Build()
        {
            if (sites is null)
                return [];
            return unsorted
                ? sites.OrderBy(static invocation => invocation.Syntax.SpanStart).ToImmutableArray()
                : sites.ToImmutable();
        }
    }

    private void DiscoverReachableFunctions(List<CudaFunctionPlan> functions)
    {
        var roots = new List<CudaFunctionPlan>(functions.Count);
        var queue = new Queue<CudaFunctionPlan>();
        var visited = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        var parents = new Dictionary<IMethodSymbol, CudaCallParent?>(
            functions.Count,
            SymbolEqualityComparer.Default);
        var edges = new Dictionary<IMethodSymbol, List<CudaCallEdge>>(
            SymbolEqualityComparer.Default);
        var walk = new ReachabilityWalk(
            functions,
            queue,
            parents,
            edges,
            new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default),
            new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default));

        foreach (ref readonly var candidate in CollectionsMarshal.AsSpan(functions))
        {
            if (!candidate.IsExternal &&
                (candidate.HasDeviceAttribute || candidate.HasGlobalAttribute))
            {
                roots.Add(candidate);
                queue.Enqueue(candidate);
                parents.TryAdd(candidate.Symbol, null);
            }
        }

        while (queue.Count > 0)
        {
            var function = queue.Dequeue();
            if (!visited.Add(function.Symbol) || function.IsExternal || function.HasAsmAttribute)
                continue;

            List<CudaCallEdge>? functionEdges = null;
            foreach (var invocation in EnumerateCallSites(function))
                ProcessReachableCallSite(function, invocation, in walk, ref functionEdges);
        }

        if (edges.Count > 0)
            ValidateNoRecursion(roots, edges);
    }

    private void ProcessReachableCallSite(
        CudaFunctionPlan function,
        CudaCallSite invocation,
        in ReachabilityWalk walk,
        ref List<CudaCallEdge>? functionEdges)
    {
        var target = ResolveMethod(invocation.Target, function);
        if (invocation.ConstrainedTo is null && walk.SkippedTargets.Contains(target))
            return;

        if (TryGetRefusedCall(target, invocation.ConstrainedTo, function, out var implementation, out var refused))
        {
            var callPath = BuildCallPath(function.Symbol, implementation, walk.Parents);
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                invocation.Syntax.GetLocation(),
                CreateReachabilityProperties(function.Symbol, implementation, walk.Parents, callPath, refused.Advice),
                refused.Name,
                refused.Reason,
                refused.Advice));
            return;
        }
        if (target.MethodKind == MethodKind.Constructor &&
            (symbols.IsSpanType(target.ContainingType, out _) ||
             target.ContainingType.IsReferenceType))
        {
            if (invocation.ConstrainedTo is null)
                walk.SkippedTargets.Add(target);
            return;
        }

        if (!TryResolveReachableTarget(target, invocation, function, in walk, out var targetFunction))
            return;

        if (targetFunction.IsExternal)
        {
            if (invocation.ConstrainedTo is null)
                walk.SkippedTargets.Add(target);
            return;
        }

        if (functionEdges is null)
        {
            functionEdges = [];
            walk.Edges.Add(function.Symbol, functionEdges);
        }
        var location = invocation.Syntax.GetLocation();
        functionEdges.Add(new CudaCallEdge(targetFunction.Symbol, location));
        ref var parentSlot = ref CollectionsMarshal.GetValueRefOrAddDefault(
            walk.Parents,
            targetFunction.Symbol,
            out var hasParent);
        if (!hasParent)
        {
            parentSlot = new CudaCallParent(function.Symbol, location);
            walk.Queue.Enqueue(targetFunction);
        }
    }

    private bool TryResolveReachableTarget(
        IMethodSymbol target,
        CudaCallSite invocation,
        CudaFunctionPlan caller,
        in ReachabilityWalk walk,
        out CudaFunctionPlan targetFunction)
    {
        if (functionPlans.TryGetValue(target, out targetFunction!))
        {
            if (walk.NonConstevalPlanned.Contains(target))
                return true;
            if (CudaFunctionsMetadata.IsConstevalMethod(target))
            {
                if (invocation.ConstrainedTo is null)
                    walk.SkippedTargets.Add(target);
                return false;
            }
            walk.NonConstevalPlanned.Add(target);
            return true;
        }

        if (CudaFunctionsMetadata.IsConstevalMethod(target))
        {
            if (invocation.ConstrainedTo is null)
                walk.SkippedTargets.Add(target);
            return false;
        }

        var cachedExternal = externalCallPlanCache.GetOrAdd(
            target,
            static (symbol, self) => self.ComputeExternalCallPlan(symbol),
            this);
        ApplyCallPlanSideEffects(cachedExternal);
        if (cachedExternal.Plan is { Kind: not CudaCallKind.PlannedFunction })
        {
            if (invocation.ConstrainedTo is null)
                walk.SkippedTargets.Add(target);
            return false;
        }

        if (!TryGetOrRegisterReachableFunction(
                target,
                invocation,
                caller,
                walk.Functions,
                walk.Parents,
                out targetFunction))
        {
            return false;
        }

        walk.NonConstevalPlanned.Add(target);
        return true;
    }

    private bool TryGetOrRegisterReachableFunction(
        IMethodSymbol target,
        CudaCallSite invocation,
        CudaFunctionPlan caller,
        List<CudaFunctionPlan> functions,
        Dictionary<IMethodSymbol, CudaCallParent?> parents,
        out CudaFunctionPlan targetFunction)
    {
        if (functionPlans.TryGetValue(target, out targetFunction!))
            return true;

        if (CudaFunctionsMetadata.IsRefusedFunctionsCall(target))
        {
            ReportUnsupportedSyntax(invocation.Syntax);
            return false;
        }

        if (target.MethodKind is MethodKind.Ordinary or MethodKind.PropertyGet or MethodKind.PropertySet &&
            CudaFunctionsMetadata.IsInFunctionsNamespace(target.ContainingType))
        {
            var callPath = BuildCallPath(caller.Symbol, target, parents);
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.MissingReachableBody,
                invocation.Syntax.GetLocation(),
                CreateReachabilityProperties(
                    caller.Symbol,
                    target,
                    parents,
                    callPath,
                    "Move the unsupported call outside the CUDA kernel."),
                target.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat),
                callPath));
            return false;
        }

        if (!TryGetSourceFunction(target, out var syntax, out var model))
        {
            if (target.MethodKind is MethodKind.UserDefinedOperator or MethodKind.Conversion)
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedOperator,
                    invocation.Syntax.GetLocation(),
                    target.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat)));
                return false;
            }
            if (symbols.IsSpanType(target.ContainingType, out _) ||
                symbols.IsMemoryExtensionsType(target.ContainingType))
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedRangeOperation,
                    invocation.Syntax.GetLocation(),
                    invocation.Syntax.ToString()));
                return false;
            }
            var callPath = BuildCallPath(caller.Symbol, target, parents);
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.MissingReachableBody,
                invocation.Syntax.GetLocation(),
                CreateReachabilityProperties(
                    caller.Symbol,
                    target,
                    parents,
                    callPath,
                    "Move the unsupported call outside the CUDA kernel."),
                target.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat),
                callPath));
            return false;
        }

        var containingType = syntax.Node.AncestorsAndSelf().OfType<TypeDeclarationSyntax>()
            .FirstOrDefault();
        if (containingType is not (ClassDeclarationSyntax or
            StructDeclarationSyntax or RecordDeclarationSyntax))
        {
            var callPath = BuildCallPath(caller.Symbol, target, parents);
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedReachableMethod,
                syntax.Identifier.GetLocation(),
                CreateReachabilityProperties(
                    caller.Symbol,
                    target,
                    parents,
                    callPath,
                    "Move the method into a source class or structure."),
                target.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat),
                callPath,
                "The method is not declared in a source class or structure."));
            return false;
        }

        var hasContract = syntax.Node is MethodDeclarationSyntax methodSyntax &&
            HasCudaFunctionContract(model, methodSyntax);
        RegisterFunction(
            model,
            syntax,
            functions,
            isInferred: !hasContract,
            constructedSymbol: target,
            registerBodyNow: true);
        return functionPlans.TryGetValue(target, out targetFunction!);
    }

    private ImmutableArray<CudaCallSite> EnumerateCallSites(
        CudaFunctionPlan function)
    {
        if (callSitesCache.TryGetValue(function.Symbol, out var cached))
            return cached;

        var collector = new CallSiteCollector();
        foreach (var item in GetFunctionOperations(function))
            CollectOperationCallSites(item, function, ref collector);

        var result = collector.Build();
        callSitesCache[function.Symbol] = result;
        return result;
    }

    // T.Exp is the method that the type argument declares for it, so the type argument decides whether it is refused.
    private bool TryGetRefusedCall(
        IMethodSymbol target,
        ITypeSymbol? constrainedTo,
        CudaFunctionPlan caller,
        out IMethodSymbol implementation,
        out CudaRefusedMethod refused)
    {
        implementation = target;
        if (constrainedTo is not null && SubstituteType(constrainedTo, caller) is INamedTypeSymbol receiver)
        {
            IMethodSymbol? member = null;
            foreach (var iface in receiver.AllInterfaces)
            {
                foreach (var candidate in iface.GetMembers(target.Name))
                {
                    if (candidate is IMethodSymbol method &&
                        SymbolEqualityComparer.Default.Equals(method.OriginalDefinition, target.OriginalDefinition))
                    {
                        member = method;
                        break;
                    }
                }
                if (member is not null)
                    break;
            }
            if (member is not null && receiver.FindImplementationForInterfaceMember(member) is IMethodSymbol found)
                implementation = found;
        }
        return symbols.TryGetRefusedMethod(implementation, out refused);
    }

    private bool IsRefusedReference(IMethodReferenceOperation reference, CudaFunctionPlan caller) =>
        TryGetRefusedCall(ResolveMethod(reference.Method, caller), reference.ConstrainedToType, caller, out _, out _);

    private void CollectOperationCallSites(
        IOperation operation,
        CudaFunctionPlan function,
        ref CallSiteCollector collector)
    {
        switch (operation.Kind)
        {
            case OperationKind.Invocation:
                CollectInvocationCallSites((IInvocationOperation)operation, function, ref collector);
                break;
            case OperationKind.PropertyReference:
                CollectPropertyCallSites((IPropertyReferenceOperation)operation, function, ref collector);
                break;
            case OperationKind.Conversion:
                CollectConversionCallSites((IConversionOperation)operation, ref collector);
                break;
            case OperationKind.Binary:
                CollectBinaryOperatorCallSites((IBinaryOperation)operation, function, ref collector);
                break;
            case OperationKind.Unary:
                CollectUnaryOperatorCallSites((IUnaryOperation)operation, function, ref collector);
                break;
            case OperationKind.CompoundAssignment:
                CollectCompoundAssignmentCallSites((ICompoundAssignmentOperation)operation, function, ref collector);
                break;
            case OperationKind.Increment:
            case OperationKind.Decrement:
                CollectIncrementCallSites((IIncrementOrDecrementOperation)operation, function, ref collector);
                break;
            case OperationKind.ObjectCreation:
                CollectObjectCreationCallSites((IObjectCreationOperation)operation, ref collector);
                break;
            case OperationKind.MethodReference:
                if (operation is IMethodReferenceOperation reference && IsRefusedReference(reference, function))
                    collector.Add(new CudaCallSite(reference.Method, reference.Syntax, reference.ConstrainedToType));
                break;
            case OperationKind.DelegateCreation:
                CollectDelegateCreationCallSites((IDelegateCreationOperation)operation, function, ref collector);
                break;
            case OperationKind.DeconstructionAssignment:
                foreach (var method in GetImplicitCalls(operation))
                    collector.Add(new CudaCallSite(method, operation.Syntax));
                break;
            case OperationKind.TupleBinary:
                foreach (var equals in GetComparedEquals(((ITupleBinaryOperation)operation).LeftOperand.Type))
                    collector.Add(new CudaCallSite(equals, operation.Syntax));
                break;
        }
    }

    private void CollectInvocationCallSites(
        IInvocationOperation invocation,
        CudaFunctionPlan function,
        ref CallSiteCollector collector)
    {
        if (invocation.Instance is not null &&
            TryGetDirectAnonymousFunction(invocation.Instance, out var anonymous))
        {
            collector.Add(new CudaCallSite(anonymous.Symbol, invocation.Syntax));
            return;
        }
        var target = invocation.TargetMethod;
        if (target.ContainingType.TypeKind == TypeKind.Delegate)
            return;
        // this(...) is an invocation of a constructor, and not every constructor has a function of its own.
        if (target.MethodKind == MethodKind.Constructor)
        {
            if (HasConstructorFunction(target) && !CudaFunctionsMetadata.IsConstevalMethod(target))
                collector.Add(new CudaCallSite(target, invocation.Syntax));
            return;
        }
        if (IsGeneratedRecordMember(target) &&
            !CudaFunctionsMetadata.IsFunctionsNamedType(target.ContainingType))
        {
            CollectGeneratedRecordCallSites(invocation, ref collector);
            return;
        }
        collector.Add(new CudaCallSite(
            InvokedMethod(invocation, function),
            invocation.Syntax,
            invocation.ConstrainedToType));
    }

    private static void CollectGeneratedRecordCallSites(
        IInvocationOperation invocation,
        ref CallSiteCollector collector)
    {
        if (invocation.Instance is not { Type: INamedTypeSymbol record })
            return;
        var called = invocation.TargetMethod.Name switch
        {
            nameof(object.Equals) => GetComparedEquals(record),
            "Deconstruct" => GetComponentGetters(record),
            _ => []
        };
        foreach (var method in called)
            collector.Add(new CudaCallSite(method, invocation.Syntax));
    }

    private void CollectPropertyCallSites(
        IPropertyReferenceOperation property,
        CudaFunctionPlan function,
        ref CallSiteCollector collector)
    {
        var symbol = property.Property;
        if (symbol.ContainingType.TypeKind != TypeKind.Interface &&
            (symbol.GetMethod is null || symbol.GetMethod.DeclaringSyntaxReferences.IsEmpty) &&
            (symbol.SetMethod is null || symbol.SetMethod.DeclaringSyntaxReferences.IsEmpty))
        {
            return;
        }
        if (CudaFunctionsMetadata.TryGetBuiltInPropertyName(symbol, out _) ||
            CudaFunctionsMetadata.IsCLongValueProperty(symbol))
        {
            return;
        }
        if (symbol.GetMethod is { } getter)
        {
            var resolvedGetter = InvokedAccessor(property, getter, function);
            if (HasSourceBody(resolvedGetter))
                collector.Add(new CudaCallSite(resolvedGetter, property.Syntax));
        }
        if (symbol.SetMethod is { } setter)
        {
            var resolvedSetter = InvokedAccessor(property, setter, function);
            if (HasSourceBody(resolvedSetter))
                collector.Add(new CudaCallSite(resolvedSetter, property.Syntax));
        }
    }

    private void CollectConversionCallSites(
        IConversionOperation conversion,
        ref CallSiteCollector collector)
    {
        if (conversion.OperatorMethod is { } method)
        {
            if (!symbols.IsIndexType(method.ContainingType) &&
                !CudaFunctionsMetadata.IsBuiltInConversion(method))
            {
                collector.Add(new CudaCallSite(method, conversion.Syntax));
            }
            return;
        }
        if (conversion.Operand.Type is { } source &&
            conversion.Type is { } target &&
            IsTupleType(source))
        {
            foreach (var implicitMethod in GetConversionOperators(source, target))
                collector.Add(new CudaCallSite(implicitMethod, conversion.Syntax));
        }
    }

    private void CollectBinaryOperatorCallSites(
        IBinaryOperation binary,
        CudaFunctionPlan function,
        ref CallSiteCollector collector)
    {
        if (binary.OperatorMethod is not { } method ||
            IsBuiltInNumericInterfaceOperator(method, function) ||
            CudaFunctionsMetadata.IsFunctionsBuiltInOperator(method))
        {
            return;
        }
        if (IsGeneratedRecordMember(method))
        {
            if (binary.OperatorKind is BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals)
            {
                foreach (var equals in GetComparedEquals(binary.LeftOperand.Type))
                    collector.Add(new CudaCallSite(equals, binary.Syntax));
            }
            return;
        }
        collector.Add(new CudaCallSite(method, binary.Syntax));
        if (GetShortCircuitTest(binary) is { } test)
            collector.Add(new CudaCallSite(test, binary.Syntax));
    }

    private void CollectUnaryOperatorCallSites(
        IUnaryOperation unary,
        CudaFunctionPlan function,
        ref CallSiteCollector collector)
    {
        if (unary.OperatorMethod is { } method &&
            !IsBuiltInNumericInterfaceOperator(method, function) &&
            !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(method))
        {
            collector.Add(new CudaCallSite(method, unary.Syntax));
        }
    }

    private void CollectCompoundAssignmentCallSites(
        ICompoundAssignmentOperation compound,
        CudaFunctionPlan function,
        ref CallSiteCollector collector)
    {
        if (compound.OperatorMethod is { } compoundOperator &&
            !IsBuiltInNumericInterfaceOperator(compoundOperator, function) &&
            !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(compoundOperator))
        {
            collector.Add(new CudaCallSite(compoundOperator, compound.Syntax));
        }
        if (compound.InConversion.MethodSymbol is { } inConversion &&
            !CudaFunctionsMetadata.IsBuiltInConversion(inConversion))
        {
            collector.Add(new CudaCallSite(inConversion, compound.Syntax));
        }
        if (compound.OutConversion.MethodSymbol is { } outConversion &&
            !CudaFunctionsMetadata.IsBuiltInConversion(outConversion))
        {
            collector.Add(new CudaCallSite(outConversion, compound.Syntax));
        }
    }

    private void CollectIncrementCallSites(
        IIncrementOrDecrementOperation increment,
        CudaFunctionPlan function,
        ref CallSiteCollector collector)
    {
        if (increment.OperatorMethod is { } method &&
            !IsBuiltInNumericInterfaceOperator(method, function) &&
            !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(method))
        {
            collector.Add(new CudaCallSite(method, increment.Syntax));
        }
    }

    private static void CollectObjectCreationCallSites(
        IObjectCreationOperation creation,
        ref CallSiteCollector collector)
    {
        if (creation.Constructor is { } constructor &&
            HasConstructorFunction(constructor) &&
            !CudaFunctionsMetadata.IsFunctionsNamedType(constructor.ContainingType) &&
            !CudaFunctionsMetadata.IsConstevalMethod(constructor))
        {
            collector.Add(new CudaCallSite(constructor, creation.Syntax));
        }
    }

    private void CollectDelegateCreationCallSites(
        IDelegateCreationOperation creation,
        CudaFunctionPlan function,
        ref CallSiteCollector collector)
    {
        if (TryGetFunctionsDelegateCallSite(creation, out var delegateSite))
        {
            if (delegateSite is not null)
                collector.Add(delegateSite);
            return;
        }
        if (!IsDirectlyInvokedDelegate(creation) &&
            !(creation.Target is IMethodReferenceOperation target && IsRefusedReference(target, function)))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ClosureEscape,
                creation.Syntax.GetLocation(),
                creation.Syntax.ToString()));
        }
    }

    // x && y of a type with its own & calls its operator false, and x || y its operator true. Both are reported as
    // calls: a declared operator true or false is refused, and & or | alone would mean something else.
    internal static IMethodSymbol? GetShortCircuitTest(IBinaryOperation binary)
    {
        if (binary.OperatorKind is not (BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.ConditionalOr) ||
            binary.OperatorMethod is not { } combine)
        {
            return null;
        }
        var name = binary.OperatorKind == BinaryOperatorKind.ConditionalAnd ? "op_False" : "op_True";
        return combine.ContainingType.GetMembers(name).OfType<IMethodSymbol>().FirstOrDefault();
    }

    // The Equals(T) that a record declares itself. Its ==, != and every member-wise comparison call it.
    internal static IMethodSymbol? GetDeclaredRecordEquals(INamedTypeSymbol record) =>
        record.GetMembers(nameof(Equals)).OfType<IMethodSymbol>().FirstOrDefault(method =>
            !method.IsStatic &&
            !method.IsImplicitlyDeclared &&
            method.ReturnType.SpecialType == SpecialType.System_Boolean &&
            method.Parameters is [{ RefKind: RefKind.None } parameter] &&
            SymbolEqualityComparer.Default.Equals(parameter.Type, record));

    // The declared Equals methods that comparing two values of the type calls, through tuples and records.
    internal static IEnumerable<IMethodSymbol> GetComparedEquals(ITypeSymbol? type)
    {
        if (type is not INamedTypeSymbol named)
            yield break;
        IEnumerable<ITypeSymbol> parts;
        if (named.IsTupleType)
        {
            parts = named.TupleElements.Select(static element => element.Type);
        }
        else if (named is { IsRecord: true, IsValueType: true } && !named.DeclaringSyntaxReferences.IsEmpty)
        {
            if (GetDeclaredRecordEquals(named) is { } declared)
            {
                yield return declared;
                yield break;
            }
            parts = named.GetMembers().OfType<IFieldSymbol>()
                .Where(static field => !field.IsStatic)
                .Select(static field => field.Type);
        }
        else
        {
            yield break;
        }
        foreach (var method in parts.SelectMany(GetComparedEquals))
            yield return method;
    }

    // What C# generates for a record struct: its constructor, ==, !=, Equals and Deconstruct.
    internal static bool IsGeneratedRecordMember(IMethodSymbol method)
    {
        if (method.ContainingType is not { IsRecord: true, IsValueType: true })
            return false;
        foreach (var reference in method.DeclaringSyntaxReferences)
        {
            if (reference.GetSyntax() is RecordDeclarationSyntax
                {
                    ClassOrStructKeyword.RawKind: (int)SyntaxKind.StructKeyword
                })
            {
                return true;
            }
        }
        return false;
    }

    // The parameterless constructor that C# supplies leaves the value zero, and a record without initializers is
    // constructed where it is constructed.
    private static bool HasConstructorFunction(IMethodSymbol constructor) =>
        !(IsGeneratedRecordMember(constructor) && !HasRecordInitializers(constructor) ||
            constructor.IsImplicitlyDeclared && constructor.ContainingType.IsValueType);

    // A record with initializers is constructed by a function of its own; without them, where it is constructed.
    internal static bool HasRecordInitializers(IMethodSymbol constructor)
    {
        if (constructor.ContainingType is not { IsRecord: true })
            return false;
        foreach (var reference in constructor.DeclaringSyntaxReferences)
        {
            if (reference.GetSyntax() is RecordDeclarationSyntax record &&
                CudaFunctionSource.GetInstanceInitializers(record).Any())
            {
                return true;
            }
        }
        return false;
    }

    // The member that stands for each parameter of the record's parameter list: the property C# generates, or the
    // property or field that the record declares in its place.
    internal static ImmutableArray<ISymbol> GetRecordComponents(INamedTypeSymbol record)
    {
        var declaration = record.DeclaringSyntaxReferences
            .Select(static reference => reference.GetSyntax())
            .OfType<RecordDeclarationSyntax>()
            .FirstOrDefault(static candidate => candidate.ParameterList is not null);
        if (declaration is null)
            return [];
        return
        [
            .. declaration.ParameterList!.Parameters.Select(parameter => record
                .GetMembers(parameter.Identifier.ValueText)
                .First(static member => member is IFieldSymbol or IPropertySymbol && !member.IsStatic))
        ];
    }

    private static bool TryGetDirectAnonymousFunction(
        IOperation? operation,
        out IAnonymousFunctionOperation anonymous)
    {
        while (operation is IConversionOperation conversion)
            operation = conversion.Operand;
        if (operation is IDelegateCreationOperation { Target: IAnonymousFunctionOperation value })
        {
            anonymous = value;
            return true;
        }
        anonymous = null!;
        return false;
    }

    private bool HasTileFlag(AttributeData? global, AttributeData? device)
    {
        var isTile = (global is not null && GetNamedBoolean(global, nameof(CudaGlobalAttribute.Tile), false)) ||
            (device is not null && GetNamedBoolean(device, nameof(CudaDeviceAttribute.Tile), false));
        if (isTile)
            UsesTileHeader = true;
        return isTile;
    }

    private static bool TryGetFunctionsDelegateCallSite(IDelegateCreationOperation creation, out CudaCallSite? callSite)
    {
        if (CudaFunctionsMetadata.IsFunctionsLaunchKernelArgument(creation))
        {
            callSite = TryGetLaunchTargetMethod(creation, out var launchTarget)
                ? new CudaCallSite(launchTarget, creation.Syntax)
                : null;
            return true;
        }
        if (CudaFunctionsMetadata.IsFunctionsDelegateArgument(creation))
        {
            callSite = creation.Target switch
            {
                IMethodReferenceOperation delegateTarget => new CudaCallSite(delegateTarget.Method, delegateTarget.Syntax),
                IAnonymousFunctionOperation anonymousDelegate => new CudaCallSite(anonymousDelegate.Symbol, creation.Syntax),
                _ => null
            };
            return true;
        }
        callSite = null;
        return false;
    }

    private static bool IsDirectlyInvokedDelegate(IDelegateCreationOperation creation)
    {
        IOperation current = creation;
        while (current.Parent is IConversionOperation conversion &&
            ReferenceEquals(conversion.Operand, current))
        {
            current = conversion;
        }
        return current.Parent is IInvocationOperation invocation &&
            ReferenceEquals(invocation.Instance, current);
    }

    // The getter of X => e is declared by the arrow clause; the property or indexer around it is what is translated.
    private static SyntaxNode GetDeclaration(SyntaxReference reference)
    {
        var node = reference.GetSyntax();
        return node is ArrowExpressionClauseSyntax { Parent: BasePropertyDeclarationSyntax property } ? property : node;
    }

    private static bool HasSourceBody(IMethodSymbol method)
    {
        foreach (var reference in method.DeclaringSyntaxReferences)
        {
            var hasBody = GetDeclaration(reference) switch
            {
                AccessorDeclarationSyntax accessor =>
                    accessor.Body is not null || accessor.ExpressionBody is not null,
                PropertyDeclarationSyntax property => property.ExpressionBody is not null,
                IndexerDeclarationSyntax indexer => indexer.ExpressionBody is not null,
                _ => false
            };
            if (hasBody)
                return true;
        }
        return false;
    }

    private static ImmutableArray<IOperation> GetFunctionOperations(CudaFunctionPlan function) =>
        function.HasAsmAttribute
            ? []
            : function.Syntax.GetFlatOperations(function.Model);

    private bool TryGetSourceFunction(
        IMethodSymbol method,
        out CudaFunctionSource syntax,
        out SemanticModel model)
    {
        method = NormalizeMethod(method);
        var references = method.OriginalDefinition.DeclaringSyntaxReferences;
        if (references.IsEmpty)
        {
            syntax = null!;
            model = null!;
            return false;
        }

        if (references.Length == 1)
            return TryCreateSourceFunction(method, references[0], out syntax, out model);

        foreach (var syntaxReference in references
                     .OrderBy(static reference => reference.SyntaxTree.FilePath, StringComparer.Ordinal)
                     .ThenBy(static reference => reference.Span.Start))
        {
            if (TryCreateSourceFunction(method, syntaxReference, out syntax, out model))
                return true;
        }

        syntax = null!;
        model = null!;
        return false;
    }

    private bool TryCreateSourceFunction(
        IMethodSymbol method,
        SyntaxReference syntaxReference,
        out CudaFunctionSource syntax,
        out SemanticModel model)
    {
        var node = GetDeclaration(syntaxReference);
        var candidate = node switch
        {
            MethodDeclarationSyntax declaration => CudaFunctionSource.Create(declaration),
            LocalFunctionStatementSyntax declaration => CudaFunctionSource.Create(declaration),
            ConstructorDeclarationSyntax declaration => CudaFunctionSource.Create(declaration),
            OperatorDeclarationSyntax declaration => CudaFunctionSource.Create(declaration),
            ConversionOperatorDeclarationSyntax declaration =>
                CudaFunctionSource.Create(declaration),
            AnonymousFunctionExpressionSyntax declaration => CudaFunctionSource.Create(
                declaration,
                method.OriginalDefinition),
            AccessorDeclarationSyntax declaration => CudaFunctionSource.Create(
                declaration,
                method.OriginalDefinition),
            PropertyDeclarationSyntax declaration when declaration.ExpressionBody is not null =>
                CudaFunctionSource.Create(declaration, method.OriginalDefinition),
            IndexerDeclarationSyntax declaration when declaration.ExpressionBody is not null =>
                CudaFunctionSource.Create(declaration, method.OriginalDefinition),
            RecordDeclarationSyntax { ParameterList: not null } declaration
                when method.MethodKind == MethodKind.Constructor => CudaFunctionSource.Create(declaration),
            _ => null
        };
        if (candidate is null || candidate.OperationRoots.Count == 0)
        {
            syntax = null!;
            model = null!;
            return false;
        }

        syntax = candidate;
        model = GetSemanticModel(candidate.Node);
        return true;
    }

    private void ValidateNoRecursion(
        IReadOnlyList<CudaFunctionPlan> roots,
        Dictionary<IMethodSymbol, List<CudaCallEdge>> edges)
    {
        var states = new Dictionary<IMethodSymbol, int>(SymbolEqualityComparer.Default);
        var stack = new List<IMethodSymbol>();
        foreach (var root in roots)
        {
            if (Visit(root.Symbol))
                return;
        }

        bool Visit(IMethodSymbol method)
        {
            states[method] = 1;
            stack.Add(method);
            if (edges.TryGetValue(method, out var calls))
            {
                foreach (ref readonly var call in CollectionsMarshal.AsSpan(calls))
                {
                    if (!states.TryGetValue(call.Target, out var state))
                    {
                        if (Visit(call.Target))
                            return true;
                        continue;
                    }
                    if (state != 1)
                        continue;

                    var cycleTarget = call.Target;
                    var cycleStart = stack.FindIndex(item =>
                        SymbolEqualityComparer.Default.Equals(item, cycleTarget));
                    var cycle = stack.Skip(Math.Max(0, cycleStart))
                        .Append(call.Target)
                        .Select(FormatCallPathName)
                        .ToArray();
                    var callPath = string.Join(" -> ", cycle);
                    diagnostics.Add(Diagnostic.Create(
                        CudaDiagnostics.RecursiveCall,
                        call.Location,
                        ImmutableDictionary<string, string?>.Empty
                            .Add("RootSymbol", FormatCallPathName(stack[0]))
                            .Add("FailingSymbol", FormatCallPathName(call.Target))
                            .Add("CallPath", callPath)
                            .Add(
                                "SuggestedReplacement",
                                "Replace recursion with a bounded iterative algorithm."),
                        callPath));
                    return true;
                }
            }

            stack.RemoveAt(stack.Count - 1);
            states[method] = 2;
            return false;
        }
    }

    private string BuildCallPath(
        IMethodSymbol caller,
        IMethodSymbol target,
        Dictionary<IMethodSymbol, CudaCallParent?> parents)
    {
        var path = new List<IMethodSymbol> { caller };
        var current = caller;
        while (parents.TryGetValue(current, out var parent) && parent is not null)
        {
            current = parent.Caller;
            path.Add(current);
        }
        path.Reverse();
        path.Add(target);
        return string.Join(" -> ", path.Select(FormatCallPathName));
    }

    private ImmutableDictionary<string, string?> CreateReachabilityProperties(
        IMethodSymbol caller,
        IMethodSymbol target,
        Dictionary<IMethodSymbol, CudaCallParent?> parents,
        string callPath,
        string suggestedReplacement)
    {
        var root = caller;
        while (parents.TryGetValue(root, out var parent) && parent is not null)
            root = parent.Caller;
        return ImmutableDictionary<string, string?>.Empty
            .Add("RootSymbol", FormatCallPathName(root))
            .Add("FailingSymbol", FormatCallPathName(target))
            .Add("CallPath", callPath)
            .Add("SuggestedReplacement", suggestedReplacement);
    }

    private string FormatCallPathName(IMethodSymbol method)
    {
        method = NormalizeMethod(method);
        if (functionPlans.TryGetValue(method, out var function) &&
            !function.IsInferred)
        {
            return function.EmittedName;
        }
        return method.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat);
    }

    private static IMethodSymbol NormalizeMethod(IMethodSymbol method)
    {
        method = method.ReducedFrom ?? method;
        return method.PartialImplementationPart ?? method;
    }

    private static string CreateInferredFunctionName(IMethodSymbol method)
    {
        var identity = method.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat);
        var readable = NormalizeIdentifierPart(
            $"{method.ContainingNamespace.ToDisplayString()}_{method.ContainingType.Name}_{method.Name}");
        var hash = 14695981039346656037UL;
        foreach (var value in Encoding.UTF8.GetBytes(identity))
        {
            hash ^= value;
            hash *= 1099511628211UL;
        }
        return $"cs2cuda_{readable}_{hash:x16}";
    }

    private static string CreateInferredTypeName(INamedTypeSymbol type)
    {
        var identity = type.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat);
        var readable = NormalizeIdentifierPart(
            $"{type.ContainingNamespace.ToDisplayString()}_{type.Name}");
        var hash = 14695981039346656037UL;
        foreach (var value in Encoding.UTF8.GetBytes(identity))
        {
            hash ^= value;
            hash *= 1099511628211UL;
        }
        return $"cs2cuda_{readable}_{hash:x16}";
    }

    private static string NormalizeIdentifierPart(string value)
    {
        var builder = new StringBuilder(value.Length);
        var previousUnderscore = false;
        foreach (var character in value)
        {
            var accepted = character is >= 'a' and <= 'z' or
                >= 'A' and <= 'Z' or
                >= '0' and <= '9';
            if (accepted)
            {
                builder.Append(character);
                previousUnderscore = false;
            }
            else if (!previousUnderscore)
            {
                builder.Append('_');
                previousUnderscore = true;
            }
        }
        return builder.ToString().Trim('_');
    }
}
