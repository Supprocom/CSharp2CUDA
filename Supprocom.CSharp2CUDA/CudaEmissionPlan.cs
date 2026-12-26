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
    internal const string InlineArrayAttributeName =
        "Supprocom.CSharp2CUDA.CudaInlineArrayAttribute";
    internal const string InlineArrayStructAttributeName =
        "System.Runtime.CompilerServices.InlineArrayAttribute";
    internal const string ConstantAttributeName = "Supprocom.CSharp2CUDA.CudaConstantAttribute";
    internal const string ParameterAttributeName = "Supprocom.CSharp2CUDA.CudaParameterAttribute";
    internal const string InlineAttributeName = "Supprocom.CSharp2CUDA.CudaInlineAttribute";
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

    private static readonly HashSet<SpecialType> StorageElementTypes =
    [
        SpecialType.System_Int32,
        SpecialType.System_UInt32,
        SpecialType.System_Int64,
        SpecialType.System_UInt64,
        SpecialType.System_Double
    ];

    private readonly CSharpCompilation compilation;
    private readonly IReadOnlyList<TypeDeclarationSyntax> topLevelStructs;
    private readonly CudaTranspilationOptions options;
    private readonly ImmutableArray<Diagnostic>.Builder diagnostics;
    private readonly CudaSymbolCatalog symbols;
    private readonly HashSet<string> dotNetHelpers = new(StringComparer.Ordinal);
    private readonly Dictionary<ISymbol, string> identifierNames =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IMethodSymbol, CudaFunctionPlan> functionPlans =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<INamedTypeSymbol, CudaStructPlan> structPlans =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IFieldSymbol, CudaFieldPlan> fieldPlans =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IPropertySymbol, CudaPropertyPlan> propertyPlans =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<SyntaxNode, ImmutableArray<CudaArrayHolder>> loopRows = [];
    private readonly HashSet<ISymbol> arrayHolders = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<LocalDeclarationStatementSyntax, CudaFixedLocalArrayPlan>
        fixedLocalArrays = [];
    private readonly HashSet<LocalDeclarationStatementSyntax> recognizedStorageDeclarations = [];
    private readonly Dictionary<LocalDeclarationStatementSyntax, CudaStoragePlan>
        storageDeclarations = [];
    private readonly Dictionary<ILocalSymbol, CudaStoragePlan> dynamicSharedStorage =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IFieldSymbol, CudaConstantArrayPlan> constantArrayPlans =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IFieldSymbol, CudaParameterPlan> parameterPlans =
        new(SymbolEqualityComparer.Default);
    private readonly HashSet<string> matchedEntryPointNames = new(StringComparer.Ordinal);
    private readonly HashSet<IMethodSymbol> pureFunctions =
        new(SymbolEqualityComparer.Default);
    private readonly HashSet<IParameterSymbol> writableViewParameters =
        new(SymbolEqualityComparer.Default);
    private readonly HashSet<string> reportedTypes = new(StringComparer.Ordinal);
    private readonly Dictionary<SyntaxTree, SemanticModel> semanticModels = [];
    private readonly Dictionary<(ITypeSymbol Type, bool DeepReadOnly), string> formattedTypes =
        new(FormattedTypeKeyComparer.Instance);
    private readonly Dictionary<INamedTypeSymbol, CudaStructPlan> structPlansByDefinition =
        new(SymbolEqualityComparer.Default);
    private bool structPlansByDefinitionDirty;
    private int formatTypeErrorStamp;

    private CudaEmissionPlan(
        CSharpCompilation compilation,
        IReadOnlyList<ClassDeclarationSyntax> units,
        IReadOnlyList<TypeDeclarationSyntax> topLevelStructs,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        this.compilation = compilation;
        this.topLevelStructs = topLevelStructs;
        this.options = options;
        this.diagnostics = diagnostics;
        symbols = new CudaSymbolCatalog(compilation);
        var unitPlans = ImmutableArray.CreateBuilder<CudaUnitPlan>(units.Count);
        for (var index = 0; index < units.Count; index++)
        {
            var unit = units[index];
            unitPlans.Add(new CudaUnitPlan(unit, GetSemanticModel(unit)));
        }
        Units = unitPlans.MoveToImmutable();
    }

    public ImmutableArray<CudaUnitPlan> Units { get; }

    public ImmutableArray<CudaStructPlan> Structs { get; private set; } = [];

    public ImmutableArray<CudaFunctionPlan> Functions { get; private set; } = [];

    public ImmutableArray<CudaConstantArrayPlan> ConstantArrays { get; private set; } = [];

    public ImmutableArray<CudaParameterPlan> Parameters { get; private set; } = [];

    public bool TryGetParameter(IFieldSymbol field, out CudaParameterPlan parameter) =>
        parameterPlans.TryGetValue(field, out parameter!);

    public bool UsesVolatileMappedMemory { get; private set; }

    public bool UsesGlobalTimer { get; private set; }

    public bool UsesHalfHeader { get; private set; }

    public bool UsesBFloat16Header { get; private set; }

    public bool UsesCudaAtomicHeader { get; private set; }

    public bool UsesTileHeader { get; private set; }

    private readonly SortedSet<string> systemHeaders = new(StringComparer.Ordinal);

    public IEnumerable<string> SystemHeaders => systemHeaders;

    private bool usesAtomics;
    private bool usesReadOnly;
    private bool usesPointerComparison;
    private bool usesInlineArrays;

    public void RequireAtomics() => usesAtomics = true;

    public void RequireHalfHeader() => UsesHalfHeader = true;

    public void RequireBFloat16Header() => UsesBFloat16Header = true;

    public void RequireCudaAtomicHeader() => UsesCudaAtomicHeader = true;

    public void RequireTileHeader() => UsesTileHeader = true;

    public void RequireSystemHeader(string header) => systemHeaders.Add(header);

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

    private string? TryFormatFunctionsType(ITypeSymbol type, Location location)
    {
        if (CudaFunctionsMetadata.IsAtomicRefType(type))
        {
            UsesCudaAtomicHeader = true;
            var element = FormatType(((INamedTypeSymbol)type).TypeArguments[0], false, location);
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
            var element = FormatType(((INamedTypeSymbol)type).TypeArguments[0], false, location);
            return $"{element}*";
        }
        if (CudaFunctionsMetadata.TryGetBuiltInTypeName(type, out var functionsTypeName))
        {
            if (functionsTypeName is "cuda::binary_semaphore" or "cuda::counting_semaphore" or "cuda::aligned_size_t")
            {
                formatTypeErrorStamp++;
                diagnostics.Add(Diagnostic.Create(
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
                for (var index = 0; index < typeArguments.Length; index++)
                    args[index] = FormatType(typeArguments[index], false, location);
                return $"{functionsTypeName}<{string.Join(", ", args)}>";
            }
            return functionsTypeName;
        }
        return null;
    }

    public bool UsesDotNetHelper(string name) => dotNetHelpers.Contains(name);

    public static CudaEmissionPlan Create(
        CSharpCompilation compilation,
        IReadOnlyList<ClassDeclarationSyntax> units,
        IReadOnlyList<TypeDeclarationSyntax> topLevelStructs,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var plan = new CudaEmissionPlan(compilation, units, topLevelStructs, options, diagnostics);
        plan.Build();
        return plan;
    }

    // One model for each file: a model keeps what it has bound, a new one binds the whole member again.
    public SemanticModel GetSemanticModel(SyntaxNode node) =>
        GetSemanticModel(node.SyntaxTree);

    public SemanticModel GetSemanticModel(SyntaxTree tree)
    {
        if (!semanticModels.TryGetValue(tree, out var model))
        {
            model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
            semanticModels.Add(tree, model);
        }

        return model;
    }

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

    public IMethodSymbol ResolveMethod(IMethodSymbol method, CudaFunctionPlan caller)
    {
        method = NormalizeMethod(method);
        if (!method.IsGenericMethod)
            return method;

        var typeArguments = method.TypeArguments;
        var arguments = new ITypeSymbol[typeArguments.Length];
        var hasTypeParameter = false;
        for (var index = 0; index < typeArguments.Length; index++)
        {
            var substituted = SubstituteType(typeArguments[index], caller);
            arguments[index] = substituted;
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
            for (var index = 0; index < typeArguments.Length; index++)
            {
                var original = typeArguments[index];
                var substituted = SubstituteType(original, function);
                arguments[index] = substituted;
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
        var fields = structure.Fields;
        for (var index = 0; index < fields.Length; index++)
        {
            var candidate = fields[index];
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

    public bool IsRecognizedStorageDeclaration(LocalDeclarationStatementSyntax declaration) =>
        recognizedStorageDeclarations.Contains(declaration);

    public bool TryGetStorageDeclaration(
        LocalDeclarationStatementSyntax declaration,
        out CudaStoragePlan storage) => storageDeclarations.TryGetValue(declaration, out storage!);

    public bool IsStorageInvocation(InvocationExpressionSyntax invocation) =>
        invocation.Ancestors().OfType<LocalDeclarationStatementSyntax>().FirstOrDefault() is
        { } declaration &&
        recognizedStorageDeclarations.Contains(declaration) &&
        declaration.Declaration.Variables.Count == 1 &&
        declaration.Declaration.Variables[0].Initializer?.Value is { } initializer &&
        initializer.SyntaxTree == invocation.SyntaxTree &&
        initializer.Span == invocation.Span;

    public bool TryGetDynamicSharedStorage(ISymbol? symbol, out CudaStoragePlan storage)
    {
        if (symbol is ILocalSymbol local && dynamicSharedStorage.TryGetValue(local, out storage!))
            return true;
        storage = null!;
        return false;
    }

    public bool TryGetConstantArray(IFieldSymbol field, out CudaConstantArrayPlan constant) =>
        constantArrayPlans.TryGetValue(field, out constant!);

    public static bool IsStorageElementType(ITypeSymbol type) =>
        StorageElementTypes.Contains(type.SpecialType);

    public static int GetNaturalAlignment(ITypeSymbol type) => type.SpecialType switch
    {
        SpecialType.System_Int32 or SpecialType.System_UInt32 => 4,
        SpecialType.System_Int64 or SpecialType.System_UInt64 or
            SpecialType.System_Double => 8,
        _ => 0
    };

    private ImmutableArray<string?> GetOverloadCasts(CudaFunctionPlan function)
    {
        if (Functions.Count(other => string.Equals(other.EmittedName, function.EmittedName, StringComparison.Ordinal)) < 2)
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

    public CudaCallPlan? GetCallPlan(IMethodSymbol method)
    {
        method = NormalizeMethod(method);
        if (functionPlans.TryGetValue(method, out var function))
            return new CudaCallPlan(CudaCallKind.PlannedFunction, function.EmittedName)
            {
                Casts = GetOverloadCasts(function)
            };

        if (symbols.CudaLogMethod is not null && SymbolEqualityComparer.Default.Equals(
                method.OriginalDefinition,
                symbols.CudaLogMethod))
        {
            return new CudaCallPlan(CudaCallKind.Direct, "log");
        }

        if (symbols.IsCudaType(method.ContainingType))
            return GetIntrinsicCallPlan(method);

        if (symbols.IsSpanType(method.ContainingType, out _) &&
string.Equals(method.Name, "Slice", StringComparison.Ordinal) &&
            method.Parameters.Length is 1 or 2 &&
            method.Parameters.All(static parameter =>
                parameter.Type.SpecialType == SpecialType.System_Int32))
        {
            UsesArrayViews = true;
            return new CudaCallPlan(CudaCallKind.SliceView, "slice");
        }
        if (symbols.IsSpanType(method.ContainingType, out var readOnlySpan))
        {
            UsesArrayViews = true;
            if (!readOnlySpan && string.Equals(method.Name, "Clear", StringComparison.Ordinal) && method.Parameters.IsEmpty)
                return new CudaCallPlan(CudaCallKind.ClearView, "clear");
            if (!readOnlySpan && string.Equals(method.Name, "Fill", StringComparison.Ordinal) && method.Parameters.Length == 1)
                return new CudaCallPlan(CudaCallKind.FillView, "fill");
            if (string.Equals(method.Name, "CopyTo", StringComparison.Ordinal) && method.Parameters.Length == 1)
                return new CudaCallPlan(CudaCallKind.CopyView, "copy_to");
            if (string.Equals(method.Name, "TryCopyTo", StringComparison.Ordinal) && method.Parameters.Length == 1)
                return new CudaCallPlan(CudaCallKind.TryCopyView, "try_copy_to");
        }
        if (symbols.IsMemoryExtensionsType(method.ContainingType) &&
string.Equals(method.Name, "AsSpan", StringComparison.Ordinal) &&
            method.IsGenericMethod &&
            method.Parameters.Length is >= 1 and <= 3 &&
            method.Parameters[0].Type is IArrayTypeSymbol { Rank: 1 } &&
            method.Parameters.Skip(1).All(static parameter =>
                parameter.Type.SpecialType == SpecialType.System_Int32))
        {
            UsesArrayViews = true;
            return new CudaCallPlan(CudaCallKind.AsSpanView, "as_span");
        }

        if (CudaFunctionsMetadata.TryGetMethodCallPlan(method, out var functionsCall))
        {
            if (functionsCall.Kind == CudaCallKind.FunctionsAtomicRefMethod ||
                CudaFunctionsMetadata.IsAtomicTargetCall(functionsCall.Name))
            {
                usesAtomics = true;
            }
            if (functionsCall.Kind is CudaCallKind.FunctionsVolatileLoad or CudaCallKind.FunctionsVolatileStore ||
                (functionsCall.Kind == CudaCallKind.FunctionsCall &&
                 (CudaFunctionsMetadata.IsReadOnlyLoad(functionsCall.Name) ||
                  method.Parameters.Any(parameter => CudaFunctionsMetadata.IsWrittenRefParameter(functionsCall.Name, parameter)))))
            {
                usesReadOnly = true;
            }
            return functionsCall;
        }

        if (TryGetBuiltInLanguageCallPlan(method, out var languageCall))
        {
            if (languageCall.Kind is CudaCallKind.FunctionsVolatileLoad or CudaCallKind.FunctionsVolatileStore)
                usesReadOnly = true;
            if (languageCall.Kind is CudaCallKind.UnsafeAdd or CudaCallKind.UnsafeAreSame or
                CudaCallKind.UnsafeIsAddressLessThan or CudaCallKind.UnsafeByteOffset)
            {
                usesPointerComparison = true;
            }
            return languageCall;
        }

        return symbols.TryGetRuntimeMethod(method, out var mappedName)
            ? GetRuntimeCallPlan(mappedName)
            : null;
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

    private CudaCallPlan GetRuntimeCallPlan(string name)
    {
        // The name of a helper translated from .NET is csharp2cuda_net_, the type, then the method.
        if (name.StartsWith("csharp2cuda_net_", StringComparison.Ordinal))
        {
            var method = name["csharp2cuda_net_f64_".Length..];
            dotNetHelpers.Add(method);
            if (string.Equals(method, "ieee_remainder", StringComparison.Ordinal))
                dotNetHelpers.Add("is_negative");
            if (string.Equals(method, "ilogb", StringComparison.Ordinal))
                dotNetHelpers.Add("is_normal");
        }
        return new CudaCallPlan(CudaCallKind.Direct, name);
    }
    private CudaCallPlan? GetIntrinsicCallPlan(IMethodSymbol method) =>
        method.Name switch
        {
            nameof(Cuda.SyncThreads) => new(CudaCallKind.Direct, "__syncthreads"),
            nameof(Cuda.ThreadFence) => new(CudaCallKind.Direct, "__threadfence"),
            nameof(Cuda.ThreadFenceSystem) =>
                new(CudaCallKind.Direct, "__threadfence_system"),
            nameof(Cuda.VolatileLoad) => GetVolatilePointerCallPlan(method, false),
            nameof(Cuda.VolatileLoadInt32) =>
                GetVolatileMappedCallPlan("csharp2cuda_volatile_load_i32_bytes"),
            nameof(Cuda.VolatileLoadUInt64) =>
                GetVolatileMappedCallPlan("csharp2cuda_volatile_load_u64_bytes"),
            nameof(Cuda.VolatileStore) => GetVolatilePointerCallPlan(method, true),
            nameof(Cuda.VolatileStoreInt32) =>
                GetVolatileMappedCallPlan("csharp2cuda_volatile_store_i32_bytes"),
            nameof(Cuda.VolatileStoreUInt64) =>
                GetVolatileMappedCallPlan("csharp2cuda_volatile_store_u64_bytes"),
            nameof(Cuda.GlobalTimer) => GetGlobalTimerCallPlan(),
            nameof(Cuda.SyncWarp) => new(CudaCallKind.Direct, "__syncwarp"),
            nameof(Cuda.ShuffleDownSync) =>
                new(CudaCallKind.Direct, "__shfl_down_sync"),
            nameof(Cuda.NanoSleep) => new(CudaCallKind.Direct, "__nanosleep"),
            nameof(Cuda.Shared) or nameof(Cuda.SharedArray) or
                nameof(Cuda.DynamicSharedBytes) =>
                new(CudaCallKind.Storage, string.Empty),
            nameof(Cuda.DynamicSharedView) =>
                new(CudaCallKind.DynamicSharedView, string.Empty),
            nameof(Cuda.AtomicAdd) or nameof(Cuda.AtomicExchange) or
                nameof(Cuda.AtomicCompareExchange) or nameof(Cuda.AtomicXor) or
                nameof(Cuda.AtomicMin) => GetRecordedAtomicCallPlan(method),
            nameof(Cuda.Int) => new(CudaCallKind.BooleanToInteger, string.Empty),
            nameof(Cuda.Bool) => new(CudaCallKind.IntegerToBoolean, string.Empty),
            nameof(Cuda.Unsigned) => new(CudaCallKind.SignedToUnsigned, string.Empty),
            nameof(Cuda.ReadOnly) => GetRecordedReadOnlyCallPlan(new(CudaCallKind.Unwrap, string.Empty)),
            nameof(Cuda.Array) => GetArrayViewCallPlan(readOnly: false),
            nameof(Cuda.ReadOnlyArray) => GetRecordedReadOnlyCallPlan(GetArrayViewCallPlan(readOnly: true)),
            nameof(Cuda.FloatingRemainder) => new(CudaCallKind.Direct, "fmod"),
            nameof(Cuda.NearbyInteger) => new(CudaCallKind.Direct, "nearbyint"),
            nameof(Cuda.SignBit) => new(CudaCallKind.Direct, "signbit"),
            nameof(Cuda.DoubleAddRoundNearest) => new(CudaCallKind.Direct, "__dadd_rn"),
            nameof(Cuda.DoubleSubtractRoundNearest) =>
                new(CudaCallKind.Direct, "__dsub_rn"),
            nameof(Cuda.DoubleMultiplyRoundNearest) =>
                new(CudaCallKind.Direct, "__dmul_rn"),
            nameof(Cuda.DoubleDivideRoundNearest) =>
                new(CudaCallKind.Direct, "__ddiv_rn"),
            nameof(Cuda.Log1p) => new(CudaCallKind.Direct, "log1p"),
            nameof(Cuda.Sqrt) => new(CudaCallKind.Direct, "sqrt"),
            nameof(Cuda.Exp) => new(CudaCallKind.Direct, "exp"),
            nameof(Cuda.Pow) => new(CudaCallKind.Direct, "pow"),
            nameof(Cuda.NaN) => new(CudaCallKind.NaN, "nan"),
            nameof(Cuda.Unroll) => new(CudaCallKind.Unroll, string.Empty),
            _ => null
        };


    public bool IsPureCall(IMethodSymbol method)
    {
        if (functionPlans.ContainsKey(method))
            return pureFunctions.Contains(method);
        var call = GetCallPlan(method);
        return call is not null &&
            (call.Kind is CudaCallKind.BooleanToInteger or
                CudaCallKind.IntegerToBoolean or
                CudaCallKind.SignedToUnsigned or
                CudaCallKind.Unwrap or
                CudaCallKind.DynamicSharedView or
                CudaCallKind.ArrayView or
                CudaCallKind.ReadOnlyArrayView or
                CudaCallKind.SliceView or
                CudaCallKind.AsSpanView or
                CudaCallKind.NaN or
                CudaCallKind.CompareTo or
                CudaCallKind.SizeOf or
                CudaCallKind.UnsafeAdd or
                CudaCallKind.UnsafeAreSame or
                CudaCallKind.UnsafeIsAddressLessThan or
                CudaCallKind.UnsafeByteOffset ||
                call.Kind == CudaCallKind.Direct && !IsImpureIntrinsic(call.Name));
    }

    private CudaCallPlan GetRecordedReadOnlyCallPlan(CudaCallPlan call)
    {
        usesReadOnly = true;
        return call;
    }

    private CudaCallPlan GetRecordedAtomicCallPlan(IMethodSymbol method)
    {
        usesAtomics = true;
        return GetAtomicCallPlan(method);
    }

    private static CudaCallPlan GetAtomicCallPlan(IMethodSymbol method)
    {
        if (method.IsGenericMethod)
            return new(CudaCallKind.InvalidAtomic, method.Name);

        var name = method.Name switch
        {
            nameof(Cuda.AtomicAdd) => "atomicAdd",
            nameof(Cuda.AtomicExchange) => "atomicExch",
            nameof(Cuda.AtomicCompareExchange) => "atomicCAS",
            nameof(Cuda.AtomicXor) => "atomicXor",
            nameof(Cuda.AtomicMin) => "atomicMin",
            _ => string.Empty
        };
        var type = method.Parameters[0].Type;
        return type.SpecialType == SpecialType.System_Int64 &&
!string.Equals(method.Name, nameof(Cuda.AtomicMin)
, StringComparison.Ordinal) ? new(CudaCallKind.SignedInt64Atomic, name)
            : new(CudaCallKind.Atomic, name);
    }

    private CudaCallPlan GetVolatilePointerCallPlan(IMethodSymbol method, bool store)
    {
        UsesVolatileMappedMemory = true;
        var pointer = (IPointerTypeSymbol)method.Parameters[0].Type;
        var suffix = pointer.PointedAtType.SpecialType == SpecialType.System_Int32
            ? "i32"
            : "u64";
        return new CudaCallPlan(
            CudaCallKind.Direct,
            $"csharp2cuda_volatile_{(store ? "store" : "load")}_{suffix}");
    }

    private CudaCallPlan GetVolatileMappedCallPlan(string name)
    {
        UsesVolatileMappedMemory = true;
        return new CudaCallPlan(CudaCallKind.Direct, name);
    }

    private CudaCallPlan GetGlobalTimerCallPlan()
    {
        UsesGlobalTimer = true;
        return new CudaCallPlan(CudaCallKind.Direct, "csharp2cuda_global_timer");
    }

    private CudaCallPlan GetArrayViewCallPlan(bool readOnly)
    {
        UsesArrayViews = true;
        return new CudaCallPlan(
            readOnly ? CudaCallKind.ReadOnlyArrayView : CudaCallKind.ArrayView,
            string.Empty);
    }

    private static bool IsImpureIntrinsic(string name) => name is
        "__syncthreads" or "__threadfence" or "__threadfence_system" or
        "__syncwarp" or "__shfl_down_sync" or "__nanosleep" or
        "csharp2cuda_volatile_load_i32" or "csharp2cuda_volatile_load_u64" or
        "csharp2cuda_volatile_load_i32_bytes" or
        "csharp2cuda_volatile_load_u64_bytes" or
        "csharp2cuda_volatile_store_i32" or "csharp2cuda_volatile_store_u64" or
        "csharp2cuda_volatile_store_i32_bytes" or
        "csharp2cuda_volatile_store_u64_bytes" or "csharp2cuda_global_timer";

    public bool TryGetDimensionReplacement(
        MemberAccessExpressionSyntax expression,
        out string replacement)
    {
        replacement = string.Empty;
        if (expression.Expression is not MemberAccessExpressionSyntax dimension)
            return false;

        var model = GetSemanticModel(expression);
        if (model.GetSymbolInfo(expression).Symbol is not IPropertySymbol component ||
            !symbols.IsCudaDimensionType(component.ContainingType) ||
            component.Name is not nameof(CudaDimension.X) and
                not nameof(CudaDimension.Y) and
                not nameof(CudaDimension.Z) ||
            model.GetSymbolInfo(dimension).Symbol is not IPropertySymbol source ||
            !symbols.IsCudaType(source.ContainingType))
        {
            return false;
        }

        var target = source.Name switch
        {
            nameof(Cuda.ThreadIdx) => "threadIdx",
            nameof(Cuda.BlockIdx) => "blockIdx",
            nameof(Cuda.BlockDim) => "blockDim",
            nameof(Cuda.GridDim) => "gridDim",
            _ => null
        };
        if (target is null)
            return false;

        var axis = component.Name switch
        {
            nameof(CudaDimension.X) => "x",
            nameof(CudaDimension.Y) => "y",
            nameof(CudaDimension.Z) => "z",
            _ => throw new InvalidOperationException("Unknown CUDA dimension component.")
        };
        replacement = $"{target}.{axis}";
        return true;
    }

    public bool IsDimensionProperty(IPropertySymbol property) =>
        symbols.IsCudaType(property.ContainingType) &&
        property.Name is nameof(Cuda.ThreadIdx) or nameof(Cuda.BlockIdx) or
            nameof(Cuda.BlockDim) or nameof(Cuda.GridDim) ||
        symbols.IsCudaDimensionType(property.ContainingType) &&
        property.Name is nameof(CudaDimension.X) or nameof(CudaDimension.Y) or
            nameof(CudaDimension.Z);

    public string FormatType(ITypeSymbol type, bool deepReadOnly, Location location)
    {
        var key = (type, deepReadOnly);
        if (formattedTypes.TryGetValue(key, out var cached))
            return cached;
        var diagnosticsBefore = diagnostics.Count;
        var errorStampBefore = formatTypeErrorStamp;
        var formatted = FormatTypeCore(type, deepReadOnly, location);
        if (diagnostics.Count == diagnosticsBefore && formatTypeErrorStamp == errorStampBefore)
            formattedTypes[key] = formatted;
        return formatted;
    }

    private string FormatTypeCore(ITypeSymbol type, bool deepReadOnly, Location location)
    {
        if (symbols.IsCudaInt32Type(type))
            return "int";

        if (TryFormatFunctionsType(type, location) is { } functionsType)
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

            var baseType = FormatType(current, false, location);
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
            return $"{viewName}<{FormatType(array.ElementType, false, location)}>";
        }

        if (type is INamedTypeSymbol view &&
            view.TypeArguments.Length == 1 &&
            symbols.IsSpanType(view, out var readOnlyView))
        {
            UsesArrayViews = true;
            var element = FormatType(view.TypeArguments[0], false, location);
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
            for (var index = 0; index < tupleElements.Length; index++)
                elements[index] = FormatType(tupleElements[index].Type, false, location);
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
                _ => ReportUnsupportedType(type, location)
            };
        }

        if (type is INamedTypeSymbol named && structPlans.TryGetValue(named, out var structure))
            return structure.EmittedName;

        if (type is INamedTypeSymbol { TypeKind: TypeKind.Enum } enumeration &&
            enumeration.EnumUnderlyingType is not null)
        {
            return FormatType(enumeration.EnumUnderlyingType, false, location);
        }

        return ReportUnsupportedType(type, location);
    }

    public string FormatParameterType(CudaFunctionPlan function, int index)
    {
        var parameter = function.Symbol.Parameters[index];
        var syntax = function.Syntax.ParameterList.Parameters[index];
        var readOnly = HasAttribute(parameter, ReadOnlyAttributeName);
        usesReadOnly |= readOnly;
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

    public bool IsCudaInt32Type(ITypeSymbol? type) => symbols.IsCudaInt32Type(type);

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
        usesReadOnly |= span && readOnly;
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

    public AttributeData? GetAttribute(ISymbol symbol, string metadataName) =>
        symbols.GetAttribute(symbol, metadataName);

    public bool UsesArrayViews { get; private set; }

    public void RequireArrayViews() => UsesArrayViews = true;
    public bool UsesArrayRows { get; private set; }
    public void RequireArrayRows() => UsesArrayRows = true;

    public bool UsesTupleTypes { get; private set; }

    public bool UsesInlineArrayIndex { get; set; }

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

        DiscoverReachableFunctions(functions);
        DiscoverReachableStructs(functions, structures);
        ValidateTileCrossKindCalls(functions);
        AnalyzeCaptures(functions);
        ValidateTableUnchanged();
        AnalyzeViewParameters(functions);
        QualifyCollidingFunctions(functions, structures, constants);

        foreach (ref readonly var structure in CollectionsMarshal.AsSpan(structures))
            ValidateStruct(structure);
        ValidateManagedVariableAddresses();
        FinalizeDeviceVariables();
        ValidateStructLayouts(structures);
        MergeIdenticalStructs(structures);

        Structs = OrderStructs(structures).ToImmutableArray();
        Functions = functions
            .OrderBy(static function => function.EmittedName, StringComparer.Ordinal)
            .ThenBy(
                static function => function.Symbol.ToDisplayString(
                    SymbolDisplayFormat.FullyQualifiedFormat),
                StringComparer.Ordinal)
            .ToImmutableArray();
        ConstantArrays = constants
            .OrderBy(static constant => constant.EmittedName, StringComparer.Ordinal)
            .ToImmutableArray();

        foreach (var function in Functions)
            ValidateFunction(function);

        ValidateGlobalCollisions();
        ComputePureFunctions();
        if (boundStubs is not null)
        {
            // A bound stub declares nothing of its own; it is neither emitted nor listed.
            Functions = Functions.Where(function => !boundStubs.Contains(function)).ToImmutableArray();
        }

        LowerBodies();
    }

    private void LowerBodies()
    {
        if (HasErrors())
            return;
        // What reaches each array is found before the bodies are lowered, which gives some of them more than one row.
        var addresses = ImmutableArray.CreateBuilder<Diagnostic>();
        var analysis = new CudaAddressAnalysis(this, addresses);
        // The analysis asks for plans of calls too; only what the module and its lowering ask for counts below.
        var asked = (usesAtomics, usesReadOnly);
        analysis.Analyze();
        (usesAtomics, usesReadOnly) = asked;
        PlanLoopArrays(analysis.LocalArrays);

        if (!HasErrors())
        {
            foreach (var function in Functions.Where(static function => !function.IsExternal))
            {
                function.Body = new CudaOperationLowerer(this, function, diagnostics).Lower();
            }
        }

        // An atomic, a write, or a comparison of inline arrays is judged only in a module that the lowering accepts and that asks for it.
        // Missing CFGs affect the address analysis itself, including loop-array planning.
        if (!HasErrors())
        {
            diagnostics.AddRange(analysis.UnfollowedDiagnostics);
            if (usesAtomics || usesReadOnly || usesInlineArrays || usesPointerComparison)
                diagnostics.AddRange(addresses);
        }
        if (!HasErrors())
        {
            new CudaMemoryWarningAnalysis(this, diagnostics).Analyze();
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
                    if ((method.TypeParameterList is null ||
                         (unit.Model.GetDeclaredSymbol(method) is { } methodSymbol &&
                          HasAttribute(methodSymbol, GlobalAttributeName))) &&
                        HasCudaFunctionContract(unit.Model, method))
                    {
                        RegisterFunction(
                            unit.Model,
                            CudaFunctionSource.Create(method),
                            functions,
                            isInferred: false);
                    }
                    break;
                case FieldDeclarationSyntax field:
                    if (HasDeviceVariableAttribute(unit.Model, field))
                        RegisterDeviceVariable(unit.Model, field);
                    else if (HasCudaConstantContract(unit.Model, field))
                        RegisterConstantArray(unit, field, constants);
                    else
                        TryRegisterPlainStaticReadOnlyScalar(unit.Model, field);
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
        var declared = fixedLocalArrays.ToDictionary(
            static SyntaxNode (item) => WithoutParentheses(item.Key.Declaration.Variables[0].Initializer!.Value),
            static item => item.Value);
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

        var constant = new CudaConstantArrayPlan(
            syntax,
            variable,
            symbol,
            name,
            constantElementType,
            FormatType(constantElementType, false, syntax.Declaration.Type.GetLocation()),
            values,
            GetNamedMemory(GetAttribute(symbol, ConstantAttributeName)));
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

    private string GetEntryPointName(IMethodSymbol symbol, CudaFunctionKind kind, bool isInferred, string name)
    {
        var managedName = symbol.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat);
        if (isInferred || kind != CudaFunctionKind.Global ||
            !options.EntryPointNames.TryGetValue(managedName, out var entryPointName))
        {
            return name;
        }
        matchedEntryPointNames.Add(managedName);
        return entryPointName;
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

        var attribute = GetAttribute(symbol, ParameterAttributeName);
        var sourceName = (attribute is null
            ? null
            : GetNamedString(attribute, nameof(CudaParameterAttribute.Name))) ?? symbol.Name;
        var name = RegisterIdentifier(
            symbol,
            sourceName,
            variable.Identifier.GetLocation());
        var managedName = GetParameterManagedName(symbol);
        var runtime = options.RuntimeParameters.Contains(managedName, StringComparer.Ordinal);
        var memory = GetParameterMemory(syntax, attribute, managedName, runtime || arrayType is null);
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
                runtime,
                memory,
                parameters);
            return;
        }

        var cudaType = FormatType(symbol.Type, false, syntax.Declaration.Type.GetLocation());

        object? value = null;
        string? literal = null;
        if (!runtime)
        {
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
            literal = CudaOperationLowerer.FormatConstant(value, symbol.Type);
        }

        var plan = new CudaParameterPlan(
            syntax,
            variable,
            symbol,
            name,
            managedName,
            runtime ? CudaParameterMode.Runtime : CudaParameterMode.Baked,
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
        bool runtime,
        CudaMemory memory,
        List<CudaParameterPlan> parameters)
    {
        var elementType = arrayType.ElementType;
        var elementCType = FormatType(elementType, false, syntax.Declaration.Type.GetLocation());
        var values = ImmutableArray<object>.Empty;
        string? literal = null;
        if (!runtime)
        {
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
            literal = FormatConstantList(values, elementType);
        }

        var plan = new CudaParameterPlan(
            syntax,
            variable,
            symbol,
            name,
            managedName,
            runtime ? CudaParameterMode.Runtime : CudaParameterMode.Baked,
            elementCType + "[]",
            runtime ? null : values,
            literal,
            elementType,
            elementCType,
            values.Length,
            memory);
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
            else if (options.RuntimeParameters.Contains(name, StringComparer.Ordinal))
                ReportSpecialization(name, "the parameter is also listed in RuntimeParameters");
        }
        foreach (var name in options.RuntimeParameters.Distinct(StringComparer.Ordinal))
        {
            if (!parameterNames.Contains(name))
                ReportSpecialization(name, "no parameter has this name");
        }
        foreach (var name in options.EntryPointNames.Keys.OrderBy(static key => key, StringComparer.Ordinal))
        {
            if (!matchedEntryPointNames.Contains(name))
                ReportSpecialization(name, "no kernel has this name");
        }
    }

    public bool TryGetCompileTimeInt(ExpressionSyntax expression, SemanticModel model, out int value)
    {
        if (TryEvaluateInt(expression, model, out value))
            return true;

        value = 0;
        foreach (var node in expression.DescendantNodesAndSelf().OfType<ExpressionSyntax>())
        {
            if (node is not (IdentifierNameSyntax or MemberAccessExpressionSyntax) ||
                model.GetSymbolInfo(node).Symbol is not IFieldSymbol field ||
                !parameterPlans.TryGetValue(field, out var parameter) ||
                parameter.Mode != CudaParameterMode.Runtime)
            {
                continue;
            }

            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.RuntimeParameterInShape,
                node.GetLocation(),
                parameter.ManagedName));
            break;
        }
        return false;
    }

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
            arrayParameter is { IsArray: true, Mode: CudaParameterMode.Baked })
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
            !parameterPlans.TryGetValue(field, out var parameter) ||
            parameter.Mode != CudaParameterMode.Baked)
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
        {
            foreach (var method in type.DescendantNodes().OfType<MethodDeclarationSyntax>())
            {
                if (model.GetDeclaredSymbol(method) is { } symbol && HasAttribute(symbol, GlobalAttributeName))
                    RegisterFunction(model, CudaFunctionSource.Create(method), functions, isInferred: false);
            }
        }

        // A local function is no kernel of its own: CUDA has no kernel inside a function.
        foreach (var local in member.DescendantNodes().OfType<LocalFunctionStatementSyntax>())
        {
            if (model.GetDeclaredSymbol(local) is IMethodSymbol symbol && HasAttribute(symbol, GlobalAttributeName))
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedMember,
                    local.Identifier.GetLocation(),
                    symbol.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat)));
            }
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
        IEnumerable<CudaFunctionPlan> functions,
        ICollection<CudaStructPlan> structures)
    {
        var queue = new Queue<ITypeSymbol>();
        foreach (ref readonly var variable in CollectionsMarshal.AsSpan(pendingDeviceVariables))
            queue.Enqueue(variable.ElementType ?? variable.Symbol.Type);
        foreach (var function in functions)
        {
            queue.Enqueue(function.Symbol.ReturnType);
            foreach (var parameter in function.Symbol.Parameters)
                queue.Enqueue(parameter.Type);

            foreach (var operation in EnumerateFunctionOperations(function))
            {
                if (operation.Type is not null)
                    queue.Enqueue(SubstituteType(operation.Type, function));
                if (operation is IInvocationOperation invocation &&
                    invocation.TargetMethod.IsGenericMethod &&
                    CudaFunctionsMetadata.IsInFunctionsNamespace(invocation.TargetMethod.ContainingType) &&
                    CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionsCall) &&
                    functionsCall.Name is "sizeof" or "std::is_standard_layout_v" or "std::is_layout_compatible_v")
                {
                    foreach (var argument in invocation.TargetMethod.TypeArguments)
                        queue.Enqueue(SubstituteType(argument, function));
                }
            }
        }

        var visited = new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
        while (queue.Count > 0)
        {
            var type = queue.Dequeue();
            if (!visited.Add(type))
                continue;
            switch (type)
            {
                case IPointerTypeSymbol pointer:
                    queue.Enqueue(pointer.PointedAtType);
                    continue;
                case IArrayTypeSymbol array:
                    queue.Enqueue(array.ElementType);
                    continue;
                case INamedTypeSymbol named when named.IsGenericType:
                    foreach (var argument in named.TypeArguments)
                        queue.Enqueue(argument);
                    break;
            }

            if (type is not INamedTypeSymbol { TypeKind: TypeKind.Struct } structure ||
                structure.SpecialType != SpecialType.None ||
                symbols.IsCudaInt32Type(structure) ||
                symbols.IsCudaDimensionType(structure) ||
                CudaFunctionsMetadata.IsFunctionsNamedType(structure) ||
                structPlans.ContainsKey(structure))
            {
                continue;
            }

            var declaration = structure.DeclaringSyntaxReferences
                .OrderBy(static reference => reference.SyntaxTree.FilePath, StringComparer.Ordinal)
                .ThenBy(static reference => reference.Span.Start)
                .Select(static reference => reference.GetSyntax())
                .OfType<TypeDeclarationSyntax>()
                .FirstOrDefault(static candidate =>
                    candidate is StructDeclarationSyntax ||
                    candidate is RecordDeclarationSyntax
                    {
                        ClassOrStructKeyword.RawKind: (int)SyntaxKind.StructKeyword
                    });
            if (declaration is null)
                continue;

            RegisterStruct(
                GetSemanticModel(declaration),
                declaration,
                structures,
                constructedSymbol: structure);
            foreach (var field in structure.GetMembers().OfType<IFieldSymbol>().Where(
                         static field => !field.IsStatic))
            {
                queue.Enqueue(field.Type);
            }
            foreach (var property in structure.GetMembers().OfType<IPropertySymbol>().Where(
                         static property => !property.IsStatic))
            {
                queue.Enqueue(property.Type);
            }
        }
    }

    private void RegisterFunction(
        SemanticModel model,
        CudaFunctionSource syntax,
        List<CudaFunctionPlan> functions,
        bool isInferred,
        IMethodSymbol? constructedSymbol = null)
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
        var name = GetEntryPointName(
            symbol,
            kind,
            isInferred,
            isInferred || (symbol.IsGenericMethod && !external)
                ? CreateInferredFunctionName(symbol)
                : DeclaredFunctionName(symbol, namingAttribute, external));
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
            Inlining = GetInlining(symbol),
            HasAsmAttribute = GetAttribute(symbol, AsmAttributeName) is not null,
            IsTile = HasTileFlag(global, device)
        };
        functions.Add(function);
        functionPlans[symbol] = function;

        var valueNames = new Dictionary<string, (ISymbol Symbol, Location Location, bool Mangled)>(StringComparer.Ordinal);
        var labelNames = new Dictionary<string, (ISymbol Symbol, Location Location, bool Mangled)>(StringComparer.Ordinal);
        foreach (var parameter in symbol.Parameters)
        {
            var parameterSyntax = syntax.ParameterList.Parameters[parameter.Ordinal];
            var rawName = parameterSyntax.Identifier.ValueText;
            var parameterLocation = parameterSyntax.Identifier.GetLocation();
            var parameterName = RegisterIdentifier(parameter, rawName, parameterLocation);
            RecordFunctionIdentifier(valueNames, parameter, rawName, parameterName, parameterLocation);
            identifierNames[definitionSymbol.Parameters[parameter.Ordinal]] = parameterName;
        }

        if (!external && !function.HasAsmAttribute && syntax.Body is not null)
        {
            RegisterBodyDeclarations(syntax, model, function, valueNames, labelNames);
        }

        if (!external)
        {
            foreach (var designation in (syntax.IsConstructor ? syntax.OperationRoots : [syntax.Node])
                         .SelectMany(static body => body.DescendantNodes(
                             node => ReferenceEquals(node, body) || IsOfSameFunction(node)))
                         .OfType<SingleVariableDesignationSyntax>())
            {
                if (model.GetDeclaredSymbol(designation) is ILocalSymbol local)
                {
                    var rawName = designation.Identifier.ValueText;
                    var designationLocation = designation.Identifier.GetLocation();
                    var emitted = RegisterIdentifier(local, rawName, designationLocation);
                    RecordFunctionIdentifier(valueNames, local, rawName, emitted, designationLocation);
                }
            }
        }
    }

    // A nested local function is planned on its own; its locals are not registered a second time for the enclosing one.
    private static bool IsOfSameFunction(SyntaxNode node) => node is not LocalFunctionStatementSyntax;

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

    private void RegisterBodyDeclarations(
        CudaFunctionSource syntax,
        SemanticModel model,
        CudaFunctionPlan function,
        Dictionary<string, (ISymbol Symbol, Location Location, bool Mangled)> valueNames,
        Dictionary<string, (ISymbol Symbol, Location Location, bool Mangled)> labelNames)
    {
        foreach (var variable in syntax.Body!.DescendantNodes(IsOfSameFunction).OfType<VariableDeclaratorSyntax>())
        {
            if (model.GetDeclaredSymbol(variable) is ILocalSymbol local)
            {
                var rawName = variable.Identifier.ValueText;
                var variableLocation = variable.Identifier.GetLocation();
                var emitted = RegisterIdentifier(local, rawName, variableLocation);
                RecordFunctionIdentifier(valueNames, local, rawName, emitted, variableLocation);
            }
        }
        foreach (var loop in syntax.Body.DescendantNodes(IsOfSameFunction).OfType<ForEachStatementSyntax>())
        {
            if (model.GetDeclaredSymbol(loop) is ILocalSymbol local)
            {
                var rawName = loop.Identifier.ValueText;
                var loopLocation = loop.Identifier.GetLocation();
                var emitted = RegisterIdentifier(local, rawName, loopLocation);
                RecordFunctionIdentifier(valueNames, local, rawName, emitted, loopLocation);
            }
        }
        foreach (var labeled in syntax.Body.DescendantNodes(IsOfSameFunction).OfType<LabeledStatementSyntax>())
        {
            if (model.GetDeclaredSymbol(labeled) is ILabelSymbol label)
            {
                var rawName = labeled.Identifier.ValueText;
                var labelLocation = labeled.Identifier.GetLocation();
                var emitted = RegisterIdentifier(label, rawName, labelLocation);
                RecordFunctionIdentifier(labelNames, label, rawName, emitted, labelLocation);
            }
        }
        foreach (var declaration in syntax.Body.DescendantNodes(IsOfSameFunction)
                     .OfType<LocalDeclarationStatementSyntax>())
        {
            if (TryCreateFixedLocalArrayPlan(declaration, model, out var fixedArray))
                fixedLocalArrays.Add(declaration, fixedArray);
            else
                RegisterStorageDeclaration(declaration, function);
        }
    }

    private void RegisterStorageDeclaration(
        LocalDeclarationStatementSyntax declaration,
        CudaFunctionPlan function)
    {
        if (declaration.Declaration.Variables.Count != 1 ||
            declaration.Declaration.Variables[0].Initializer?.Value is not
                InvocationExpressionSyntax invocation ||
            function.Model.GetSymbolInfo(invocation).Symbol is not IMethodSymbol method ||
            !symbols.IsCudaType(method.ContainingType) ||
            method.Name is not (nameof(Cuda.Shared) or nameof(Cuda.SharedArray) or
                nameof(Cuda.DynamicSharedBytes)))
        {
            return;
        }

        recognizedStorageDeclarations.Add(declaration);
        var variable = declaration.Declaration.Variables[0];
        if (function.Model.GetDeclaredSymbol(variable) is not ILocalSymbol local)
            return;

        if (function.Kind != CudaFunctionKind.Global ||
            declaration.Modifiers.Count != 0 ||
            declaration.UsingKeyword != default ||
            declaration.AwaitKeyword != default)
        {
            ReportInvalidStorage(declaration, method.Name);
            return;
        }

        if (string.Equals(method.Name, nameof(Cuda.DynamicSharedBytes), StringComparison.Ordinal))
        {
            RegisterDynamicSharedBytes(declaration, invocation, local, function);
            return;
        }

#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var elementType = method.TypeArguments.Single();
#pragma warning restore HLQ005
        if (!IsStorageElementType(elementType))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidStorageType,
                invocation.GetLocation(),
                elementType.ToDisplayString(),
                method.Name));
            return;
        }

        if (string.Equals(method.Name, nameof(Cuda.Shared), StringComparison.Ordinal))
        {
            if (!SymbolEqualityComparer.Default.Equals(local.Type, elementType))
            {
                ReportInvalidStorage(declaration, method.Name);
                return;
            }
            storageDeclarations[declaration] = new CudaStoragePlan(
                declaration,
                local,
                CudaStorageKind.SharedScalar,
                elementType,
                0,
                0);
            return;
        }

        if (local.Type is not IPointerTypeSymbol pointer ||
            !SymbolEqualityComparer.Default.Equals(pointer.PointedAtType, elementType) ||
            invocation.ArgumentList.Arguments.Count != 1 ||
            !TryGetCompileTimeInt(
                invocation.ArgumentList.Arguments[0].Expression,
                function.Model,
                out var length) ||
            length <= 0)
        {
            ReportInvalidStorage(declaration, method.Name);
            return;
        }

        storageDeclarations[declaration] = new CudaStoragePlan(
            declaration,
            local,
            CudaStorageKind.SharedArray,
            elementType,
            length,
            0);
    }

    private void RegisterDynamicSharedBytes(
        LocalDeclarationStatementSyntax declaration,
        InvocationExpressionSyntax invocation,
        ILocalSymbol local,
        CudaFunctionPlan function)
    {
        if (local.Type is not IPointerTypeSymbol
            {
                PointedAtType.SpecialType: SpecialType.System_Byte
            } ||
            invocation.ArgumentList.Arguments.Count != 1)
        {
            ReportInvalidStorage(declaration, nameof(Cuda.DynamicSharedBytes));
            return;
        }

        var constant = function.Model.GetConstantValue(
            invocation.ArgumentList.Arguments[0].Expression);
        if (constant is not { HasValue: true, Value: int alignment } ||
            alignment is not (1 or 2 or 4 or 8 or 16))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidAlignment,
                invocation.ArgumentList.Arguments[0].GetLocation(),
                constant.HasValue ? constant.Value?.ToString() ?? "null" : "nonconstant",
                nameof(Cuda.DynamicSharedBytes)));
            return;
        }

        if (dynamicSharedStorage.Values.Any(storage =>
                storage.Declaration.Ancestors().OfType<MethodDeclarationSyntax>().FirstOrDefault() ==
                function.Syntax.Node))
        {
            ReportInvalidStorage(declaration, nameof(Cuda.DynamicSharedBytes));
            return;
        }

        var storage = new CudaStoragePlan(
            declaration,
            local,
            CudaStorageKind.DynamicSharedBytes,
            ((IPointerTypeSymbol)local.Type).PointedAtType,
            0,
            alignment);
        storageDeclarations[declaration] = storage;
        dynamicSharedStorage[local] = storage;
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
            !HasOnlyAttributes(
                syntax.AttributeLists,
                ExternalAttributeName,
                StructLayoutAttributeName,
                InlineArrayStructAttributeName,
                FunctionsAlignAttributeName))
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
        if (length > options.MaxInlineArrayLength)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InlineArrayLengthLimit,
                location,
                name,
                length,
                options.MaxInlineArrayLength));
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
        var inlineArray = GetAttribute(symbol, InlineArrayAttributeName);
        if (symbol.IsFixedSizeBuffer)
        {
            if (inlineArray is null &&
                !structure.IsExternal &&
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
        if (structure.IsInlineArray && !symbol.IsStatic && inlineArray is null)
        {
            if (structure.InlineArrayLength > 0)
                FormatType(symbol.Type, false, field.Declaration.Type.GetLocation());
            return structure.InlineArrayLength;
        }
        if (inlineArray is not null &&
            !structure.IsExternal &&
            symbol.Type is IPointerTypeSymbol pointer &&
            IsSupportedInlineArrayElement(pointer.PointedAtType) &&
            inlineArray.ConstructorArguments is [{ Kind: TypedConstantKind.Primitive, Value: int length }] &&
            length > 0)
        {
            usesInlineArrays = true;
            FormatType(pointer.PointedAtType, false, field.Declaration.Type.GetLocation());
            return length;
        }
        if (inlineArray is null)
        {
            FormatType(symbol.Type, false, field.Declaration.Type.GetLocation());
            return 0;
        }
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.InvalidInlineArray,
            field.GetLocation(),
            symbol.Name));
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
            !HasOnlyAttributes(
                field.AttributeLists,
                InlineArrayAttributeName,
                FieldOffsetAttributeName,
                FunctionsNoUniqueAddressAttributeName))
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

    private bool IsPlannedFunctionDefinition(IMethodSymbol method)
    {
        method = NormalizeMethod(method);
        return functionPlans.Values.Any(function => SymbolEqualityComparer.Default.Equals(
            function.DefinitionSymbol,
            method));
    }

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

    private bool IsKernelAbiType(INamedTypeSymbol structure) => functionPlans.Values
        .Where(static function => function.Kind == CudaFunctionKind.Global)
        .SelectMany(static function => function.Symbol.Parameters)
        .Any(parameter => ContainsType(
            parameter.Type,
            structure,
            new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default)));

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

    private void ValidateStructLayouts(IEnumerable<CudaStructPlan> structures)
    {
        var layoutEngine = new CudaLayoutEngine(symbols, structPlans);
        foreach (var structure in structures.Where(static item => !item.IsExternal))
        {
            if (structure.IsInlineArray && structure.InlineArrayLength == 0)
                continue;
            // A structure with auto-properties that stays on the device needs its packing too. Where its layout cannot be
            // computed, that matters only if something depends on it: the kernel ABI, or a declared layout, Pack or Size.
            var optional = HasStoredProperties(structure) &&
                !IsKernelAbiType(structure.Symbol) &&
                !DeclaresLayout(structure);
            if (layoutEngine.TryGetLayout(structure, out var layout, out var reason))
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
            diagnostics.Add(Diagnostic.Create(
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
                ExternalAttributeName,
                ExternalDeviceAttributeName,
                DeviceAttributeName,
                GlobalAttributeName,
                InlineAttributeName,
                LaunchBoundsAttributeName,
                MaxRegistersAttributeName,
                CudaFunctionQualifiers.ClusterDimsAttributeName,
                CudaFunctionQualifiers.CutileHintAttributeName,
                NvPureAttributeName,
                NvAbiAttributeName,
                MmaThroughputAttributeName,
                AsmAttributeName,
                "System.ObsoleteAttribute",
                "System.Diagnostics.CodeAnalysis.SuppressMessageAttribute")))
        {
            ReportUnsupportedSyntax(syntax.Node);
        }

        if (function.Inlining is not null &&
            (function.Kind == CudaFunctionKind.Global || function.IsExternal))
        {
            ReportInvalidStorage(syntax.Node, function.Symbol.Name + " (CudaInline)");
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
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidGenericConstruction,
                syntax.Identifier.GetLocation(),
                function.Symbol.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat)));
        }

        ValidateFunctionQualifiersAndAsm(function);

        if (function.HasDeviceAttribute && function.HasGlobalAttribute)
        {
            diagnostics.Add(Diagnostic.Create(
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
            diagnostics.Add(Diagnostic.Create(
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
            (ContainsDeviceInternalAbiType(
                 function.Symbol.ReturnType,
                 new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default)) ||
             function.IsExternal && IsArrayViewType(function.Symbol.ReturnType)))
        {
            diagnostics.Add(Diagnostic.Create(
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
            foreach (var declaration in syntax.Body.DescendantNodes(IsOfSameFunction)
                         .OfType<LocalDeclarationStatementSyntax>())
            {
                ValidateLocalDeclaration(declaration, function.Model);
                if (fixedLocalArrays.TryGetValue(declaration, out var fixedArray))
                    ValidateFixedLocalArrayEscape(function, fixedArray);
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
        var root = GetFunctionOperation(function);
        if (root is null)
            return;
        var ranges = EnumerateOperations(root)
            .Where(IsArrayRangeOperation)
            .ToArray();
        foreach (var range in ranges)
        {
            var aliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            var referenceAliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            DiscoverArrayRangeAliases(root, range, function, aliases, referenceAliases);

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

            foreach (var operation in EnumerateOperations(root))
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
        IOperation root,
        IOperation range,
        CudaFunctionPlan function,
        HashSet<ISymbol> aliases,
        HashSet<ISymbol> referenceAliases)
    {
        bool changed;
        do
        {
            changed = false;
            foreach (var operation in EnumerateOperations(root))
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
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.UnsupportedRangeOperation,
            syntax.GetLocation(),
            syntax.ToString()));

    private void ValidateExpandedParamsEscapes(CudaFunctionPlan function)
    {
        var root = GetFunctionOperation(function);
        if (root is null)
            return;
        var expandedArguments = EnumerateOperations(root)
            .OfType<IArgumentOperation>()
            .Where(static argument =>
                argument.ArgumentKind is ArgumentKind.ParamArray or ArgumentKind.ParamCollection)
            .Where(static argument => argument.Value switch
            {
                IArrayCreationOperation { Initializer.ElementValues.Length: > 0 } => true,
                ICollectionExpressionOperation { Elements.Length: > 0 } => true,
                _ => false
            })
            .ToArray();
        foreach (var expanded in expandedArguments)
        {
            var aliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            bool changed;
            do
            {
                changed = false;
                foreach (var operation in EnumerateOperations(root))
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
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.LocalStorageEscape,
                    root.Syntax.GetLocation(),
                    expanded.Parameter?.Name ?? "params"));
                continue;
            }

            foreach (var operation in EnumerateOperations(root))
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
                diagnostics.Add(Diagnostic.Create(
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
        var root = GetFunctionOperation(function);
        if (root is null)
            return;
        var aliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default)
        {
            fixedArray.Symbol
        };
        var referenceAliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        DiscoverStorageAliases(function, root, aliases, referenceAliases);
        if (ValidateStorageOperations(
                function,
                root,
                fixedArray.Symbol,
                aliases,
                referenceAliases,
                allowUnknownExternalArguments: fixedArray.IsPointer))
        {
            return;
        }

        foreach (var closure in functionPlans.Values.Where(candidate =>
                     candidate.IsClosureFunction &&
                     candidate.Captures.Any(capture => aliases.Contains(capture.Symbol))))
        {
            var closureRoot = GetFunctionOperation(closure);
            if (closureRoot is null)
                continue;
            var closureAliases = new HashSet<ISymbol>(aliases, SymbolEqualityComparer.Default);
            var closureReferenceAliases = new HashSet<ISymbol>(
                referenceAliases,
                SymbolEqualityComparer.Default);
            DiscoverStorageAliases(
                closure,
                closureRoot,
                closureAliases,
                closureReferenceAliases);
            if (ValidateStorageOperations(
                    closure,
                    closureRoot,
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
        IOperation root,
        HashSet<ISymbol> aliases,
        HashSet<ISymbol> referenceAliases)
    {
        bool changed;
        do
        {
            changed = false;
            foreach (var operation in EnumerateOperations(root))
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
        IOperation root,
        ISymbol storage,
        ISet<ISymbol> aliases,
        ISet<ISymbol> referenceAliases,
        bool allowUnknownExternalArguments)
    {
        foreach (var operation in EnumerateOperations(root))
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
                    diagnostics.Add(Diagnostic.Create(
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
        diagnostics.Add(Diagnostic.Create(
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
        var root = GetFunctionOperation(function);
        if (root is null)
            return true;
        var parameterAliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default) { parameter };
        var referenceAliases = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        DiscoverStorageAliases(function, root, parameterAliases, referenceAliases);
        foreach (var operation in EnumerateOperations(root))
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

    private void AnalyzeCaptures(IEnumerable<CudaFunctionPlan> functions)
    {
        var localFunctions = functions.Where(static function =>
            function.IsClosureFunction && !function.IsExternal).ToArray();
        var captures = localFunctions.ToDictionary(
            static function => function,
            static _ => new Dictionary<ISymbol, bool>(SymbolEqualityComparer.Default));

        foreach (var localFunction in localFunctions)
        {
            var root = GetFunctionOperation(localFunction);
            if (root is null)
                continue;
            foreach (var operation in EnumerateOperations(root))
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
        var source = new CudaSourceNames(compilation);
        foreach (var table in constantArrayPlans.Keys)
        {
            var changes = CudaConstantArrayUses.FindChanges(source, table);
            foreach (var location in changes.Select(static node => node.GetLocation()).Distinct())
                diagnostics.Add(Diagnostic.Create(CudaDiagnostics.ConstantWrite, location, table.Name));
        }
    }

    private static IOperation? GetFunctionOperation(CudaFunctionPlan function) =>
        function.Syntax.Body is not null
            ? function.Model.GetOperation(function.Syntax.Body)
            : function.Syntax.OperationBodyExpression is not null
                ? function.Model.GetOperation(function.Syntax.OperationBodyExpression)
                : null;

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
    private static bool IsAliasedInMember(ISymbol symbol, CudaFunctionPlan localFunction)
    {
        var member = localFunction.Syntax.Node.Ancestors().FirstOrDefault(static node =>
            node is BaseMethodDeclarationSyntax or AccessorDeclarationSyntax);
        var root = member is null ? null : localFunction.Model.GetOperation(member);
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
        var readOnly = HasAttribute(parameter, ReadOnlyAttributeName);
        var restrict = HasAttribute(parameter, RestrictAttributeName);
        var gridConstant = HasAttribute(parameter, GridConstantAttributeName);
        var asmOperand = HasAttribute(parameter, AsmOperandAttributeName);
        usesReadOnly |= readOnly;
        if (!HasOnlyAttributes(
                syntax.AttributeLists,
                ReadOnlyAttributeName,
                RestrictAttributeName,
                GridConstantAttributeName,
                AsmOperandAttributeName,
                FunctionsTemplateArgumentAttributeName) ||
            syntax.Type is null && !function.IsAnonymousFunction ||
            parameter.IsThis && !function.IsInferred ||
            syntax.Modifiers.Any(modifier =>
                modifier.Kind() is not SyntaxKind.InKeyword and
                    not SyntaxKind.RefKeyword and
                    not SyntaxKind.OutKeyword and
                    not SyntaxKind.ParamsKeyword and
                    not SyntaxKind.ScopedKeyword and
                    not SyntaxKind.ThisKeyword))
        {
            ReportUnsupportedSyntax(syntax);
        }

        if (gridConstant && (function.Kind != CudaFunctionKind.Global || parameter.RefKind != RefKind.In))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidGridConstant,
                syntax.GetLocation()));
        }

        var isAbiBoundary = function.Kind == CudaFunctionKind.Global || function.IsExternal;
        if (isAbiBoundary && ContainsDeviceInternalAbiType(
                parameter.Type,
                new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default)))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidPortableAbiType,
                syntax.GetLocation(),
                parameter.Type.ToDisplayString()));
        }
        else if (function.Kind == CudaFunctionKind.Global &&
            ((parameter.RefKind != RefKind.None && !gridConstant) || IsArrayViewType(parameter.Type)))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidKernelParameter,
                syntax.GetLocation(),
                parameter.Name,
                parameter.Type.ToDisplayString()));
        }
        else if (function.IsExternal &&
            (parameter.RefKind != RefKind.None || IsArrayViewType(parameter.Type)))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidPortableAbiType,
                syntax.GetLocation(),
                parameter.Type.ToDisplayString()));
        }

        if (readOnly && parameter.Type is not IPointerTypeSymbol)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidReadOnlyParameter,
                syntax.GetLocation(),
                syntax.Identifier.ValueText));
        }
        if (restrict && parameter.Type is not IPointerTypeSymbol)
        {
            diagnostics.Add(Diagnostic.Create(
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

        if (HasAttribute(parameter, FunctionsTemplateArgumentAttributeName))
            ValidateTemplateArgumentParameter(function, parameter, syntax);

        FormatType(parameter.Type, readOnly, syntax.Type?.GetLocation() ?? syntax.GetLocation());
    }

    private bool ContainsDeviceInternalAbiType(
        ITypeSymbol type,
        ISet<ITypeSymbol> visited)
    {
        while (type is IPointerTypeSymbol pointer)
            type = pointer.PointedAtType;
        if (type is IArrayTypeSymbol array)
            return ContainsDeviceInternalAbiType(array.ElementType, visited);
        if (type is INamedTypeSymbol { IsTupleType: true } tuple)
            return true;
        if (type is not INamedTypeSymbol named || !visited.Add(named))
            return false;
        if (CudaFunctionsMetadata.IsAtomicRefType(named))
            return true;
        if (CudaFunctionsMetadata.IsFunctionsNamedType(named))
            return false;
        if (TryGetStruct(named, out var structure) && structure.IsRecord)
            return true;
        if (!TryGetStruct(named, out structure))
            return false;
        return structure.Fields.Any(field => ContainsDeviceInternalAbiType(
                field.InlineArrayLength > 0 && field.Symbol.Type is IPointerTypeSymbol inline
                    ? inline.PointedAtType
                    : field.Symbol.Type,
                visited)) ||
            structure.Properties.Any(property => ContainsDeviceInternalAbiType(
                property.Symbol.Type,
                visited));
    }

    private void ValidateLocalDeclaration(
        LocalDeclarationStatementSyntax declaration,
        SemanticModel model)
    {
        if (declaration.Modifiers.Any(modifier =>
                modifier.Kind() is not SyntaxKind.ConstKeyword and
                    not SyntaxKind.ScopedKeyword) ||
            declaration.UsingKeyword != default ||
            declaration.AwaitKeyword != default)
        {
            ReportUnsupportedSyntax(declaration);
        }

        if (fixedLocalArrays.ContainsKey(declaration) ||
            recognizedStorageDeclarations.Contains(declaration))
            return;

        if (declaration.Declaration.Variables.Count == 1 &&
            declaration.Declaration.Variables[0].Initializer?.Value is
                InvocationExpressionSyntax invocation &&
            model.GetSymbolInfo(invocation).Symbol is IMethodSymbol method &&
            symbols.IsCudaType(method.ContainingType) &&
string.Equals(method.Name, nameof(Cuda.DynamicSharedView), StringComparison.Ordinal) &&
            method.TypeArguments is [var elementType] &&
            !IsStorageElementType(elementType))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidStorageType,
                invocation.GetLocation(),
                elementType.ToDisplayString(),
                nameof(Cuda.DynamicSharedView)));
            return;
        }

        var type = model.GetTypeInfo(declaration.Declaration.Type).Type;
        if (type is null)
            return;
        if (type.IsReferenceType && !IsArrayViewType(type) && !CudaFunctionsMetadata.IsFunctionsClassType(type))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ManagedAllocation,
                declaration.GetLocation(),
                declaration.Kind().ToString()));
            return;
        }
        ValidateLocalType(declaration, type, model);
    }

    private void ValidateLocalType(
        LocalDeclarationStatementSyntax declaration,
        ITypeSymbol type,
        SemanticModel model)
    {
        if (CudaFunctionsMetadata.IsTemplateConstructorType(type))
        {
            if (IsDirectTemplateConstructorLocal(declaration, model))
            {
                RecordFunctionsTypeHeaders(type);
                return;
            }
            CudaFunctionsMetadata.TryGetBuiltInTypeName(type, out var name);
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidTemplateArgument,
                declaration.Declaration.Type.GetLocation(),
                name));
            return;
        }
        FormatType(type, false, declaration.Declaration.Type.GetLocation());
    }

    private static bool IsDirectTemplateConstructorLocal(
        LocalDeclarationStatementSyntax declaration,
        SemanticModel model)
    {
        if (declaration.Declaration.Variables is not [{ Initializer.Value: { } init }])
            return false;
        while (init is ParenthesizedExpressionSyntax parenthesized)
            init = parenthesized.Expression;
        return model.GetOperation(init) is IObjectCreationOperation creation &&
            CudaFunctionsMetadata.HasTemplateArgumentParameters(creation.Constructor);
    }

    private void AddParameterNames(Dictionary<string, Location> names)
    {
        foreach (var parameter in Parameters.Where(static parameter =>
                     parameter.Mode == CudaParameterMode.Runtime || parameter.IsArray))
        {
            AddGlobalName(names, parameter.CudaName, parameter.Variable.Identifier.GetLocation());
            if (parameter.IsArray && parameter.Mode == CudaParameterMode.Runtime)
                AddGlobalName(names, parameter.LengthName, parameter.Variable.Identifier.GetLocation());
        }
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
        IEnumerable<CudaStructPlan> structures,
        IEnumerable<CudaConstantArrayPlan> constants)
    {
        var signatures = functions.Select(Signature).ToArray();
        var declared = structures.Select(static structure => structure.EmittedName)
            .Concat(constants.Select(static constant => constant.EmittedName))
            .ToHashSet(StringComparer.Ordinal);
        var colliding = Enumerable.Range(0, functions.Count)
            .Where(index => (functions[index].IsLocalFunction || functions[index].IsInferred) &&
                !HasExplicitName(functions[index].Symbol) &&
                (declared.Contains(functions[index].EmittedName) ||
                 signatures.Count(signature => string.Equals(signature, signatures[index], StringComparison.Ordinal)) > 1))
            .OrderBy(index => functions[index].Symbol.Locations[0].SourceTree?.FilePath, StringComparer.Ordinal)
            .ThenBy(index => functions[index].Symbol.Locations[0].SourceSpan.Start)
            .ToArray();
        if (colliding.Length == 0)
            return;

        var taken = functions.Select(static function => function.EmittedName).Concat(declared)
            .ToHashSet(StringComparer.Ordinal);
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

        string Signature(CudaFunctionPlan function) =>
            $"{function.EmittedName}({string.Join(",", Enumerable.Range(0, function.Symbol.Parameters.Length).Select(index => FormatParameterType(function, index)))})";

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

        if (options.RequireExternalDefinitions)
            ReportMissingExternalDefinitions();

        if (boundExternals.Count > 0)
            boundStubs = boundExternals;
    }

    private void ValidateExternalDeclarationGroups()
    {
        // The same name with different parameters is never a legitimate stub of a definition.
        foreach (var group in Functions.GroupBy(static function => function.EmittedName, StringComparer.Ordinal))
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

        foreach (var group in Functions.GroupBy(static function => function.EmittedName, StringComparer.Ordinal))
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

    private string GetSignatureKey(CudaFunctionPlan function) =>
        $"{function.EmittedName}({string.Join(",", Enumerable.Range(0, function.Symbol.Parameters.Length).Select(index => FormatParameterType(function, index)))})";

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

    private void ReportMissingExternalDefinitions()
    {
        // A definition, or a [CudaExternalDevice] declaration (a deliberate link boundary), resolves a
        // plain stub of the same name and parameter types.
        var definedNames = Functions
            .Where(static function => !IsPlainExternal(function))
            .Select(GetSignatureKey)
            .ToHashSet(StringComparer.Ordinal);
        var reportedNames = new HashSet<string>(StringComparer.Ordinal);
        foreach (var function in Functions.Where(IsPlainExternal))
        {
            if (definedNames.Contains(GetSignatureKey(function)) || !reportedNames.Add(function.EmittedName))
                continue;
            if (externalCalls.TryGetValue(function.Symbol, out var call))
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.MissingExternalDefinition,
                    call.Location,
                    ImmutableDictionary<string, string?>.Empty.Add("CallPath", call.Path),
                    function.EmittedName));
            }
            else
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.MissingExternalDefinition,
                    function.Syntax.Identifier.GetLocation(),
                    function.EmittedName));
            }
        }
        foreach (var structure in Structs.Where(static item => item.IsExternal))
        {
            if (reportedNames.Add(structure.EmittedName))
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.MissingExternalDefinition,
                    structure.Syntax.Identifier.GetLocation(),
                    structure.EmittedName));
            }
        }
    }

    private readonly Dictionary<IMethodSymbol, (Location Location, string Path)> externalCalls =
        new(SymbolEqualityComparer.Default);

    private void MergeIdenticalStructs(List<CudaStructPlan> structures)
    {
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
            }
        }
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
        foreach (var function in Functions.Where(static function =>
                     function.IsExternal && function.IsPureExternal))
        {
            pureFunctions.Add(function.Symbol);
        }

        bool changed;
        do
        {
            changed = false;
            foreach (var function in Functions.Where(static function => !function.IsExternal && !function.HasAsmAttribute))
            {
                if (!pureFunctions.Contains(function.Symbol) && IsFunctionPure(function))
                    changed |= pureFunctions.Add(function.Symbol);
            }
        }
        while (changed);
    }

    private void AnalyzeViewParameters(IEnumerable<CudaFunctionPlan> functions)
    {
        var candidates = functions.Where(static item => !item.IsExternal).ToArray();
        var writableViewCaptures = new Dictionary<IMethodSymbol, HashSet<ISymbol>>(
            SymbolEqualityComparer.Default);
        foreach (var function in candidates.Where(static item => item.IsClosureFunction))
        {
            writableViewCaptures.Add(
                function.Symbol,
                new HashSet<ISymbol>(SymbolEqualityComparer.Default));
        }
        bool changed;
        do
        {
            changed = false;
            foreach (var function in candidates)
            {
                var root = GetFunctionOperation(function);
                if (root is null)
                    continue;

                foreach (var parameter in function.Symbol.Parameters.Where(parameter =>
                             IsWritableViewType(parameter.Type) &&
                             !writableViewParameters.Contains(parameter)))
                {
                    DiscoverViewAliases(
                        function,
                        root,
                        parameter,
                        out var aliases,
                        out var referenceAliases);
                    if (RequiresWritableView(
                            function,
                            root,
                            aliases,
                            referenceAliases,
                            writableViewCaptures))
                    {
                        changed |= writableViewParameters.Add(parameter);
                    }
                }

                if (!writableViewCaptures.TryGetValue(
                        function.Symbol,
                        out var functionCaptures))
                {
                    continue;
                }
                foreach (var capture in function.Captures.Where(capture =>
                             IsWritableViewType(capture.Type) &&
                             !functionCaptures.Contains(capture.Symbol)))
                {
                    DiscoverViewAliases(
                        function,
                        root,
                        capture.Symbol,
                        out var aliases,
                        out var referenceAliases);
                    if (RequiresWritableView(
                            function,
                            root,
                            aliases,
                            referenceAliases,
                            writableViewCaptures))
                    {
                        changed |= functionCaptures.Add(capture.Symbol);
                    }
                }
            }
        }
        while (changed);

        foreach (var function in candidates.Where(static item => item.IsClosureFunction))
        {
            var functionCaptures = writableViewCaptures[function.Symbol];
            function.Captures = function.Captures
                .Select(capture => capture with
                {
                    IsWritableView = functionCaptures.Contains(capture.Symbol)
                })
                .ToImmutableArray();
        }
    }

    private bool IsWritableViewType(ITypeSymbol? type) =>
        type is IArrayTypeSymbol { Rank: 1 } ||
        symbols.IsSpanType(type, out var readOnly) && !readOnly;

    private void DiscoverViewAliases(
        CudaFunctionPlan function,
        IOperation root,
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
            foreach (var operation in EnumerateOperations(root))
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

        foreach (var operation in EnumerateOperations(root))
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

    private bool IsFunctionPure(CudaFunctionPlan function)
    {
        if (function.Syntax.Body is null ||
            IsStorageHandleType(function.Symbol.ReturnType) ||
            function.Symbol.Parameters.Any(parameter =>
                parameter.RefKind != RefKind.None || IsStorageHandleType(parameter.Type)))
        {
            return false;
        }
        // Operators, conversions and record comparisons call methods without an invocation in the syntax.
        var body = function.Model.GetOperation(function.Syntax.Body);
        if (body is not null && EnumerateOperations(body).Any(operation =>
                CallsImpureMethodImplicitly(operation) ||
                MayWriteThroughHiddenCall(operation, new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default))))
        {
            return false;
        }
        foreach (var node in function.Syntax.Body.DescendantNodes())
        {
            if (node is InvocationExpressionSyntax invocation)
            {
                if (function.Model.GetSymbolInfo(invocation).Symbol is not IMethodSymbol method ||
                    !IsPureCall(method))
                {
                    return false;
                }
            }
            // `r = ref x` points a ref local elsewhere and writes nothing.
            else if (node is AssignmentExpressionSyntax { Right: not RefExpressionSyntax } assignment &&
                !IsLocalMutationTarget(assignment.Left, function.Model, function.Symbol))
            {
                return false;
            }
            else if (node is PrefixUnaryExpressionSyntax prefix &&
                (prefix.IsKind(SyntaxKind.PreIncrementExpression) ||
                 prefix.IsKind(SyntaxKind.PreDecrementExpression)))
            {
                var prefixNode = (PrefixUnaryExpressionSyntax)node;
                if (!IsLocalMutationTarget(prefixNode.Operand, function.Model, function.Symbol))
                    return false;
            }
            else if (node is PostfixUnaryExpressionSyntax postfix &&
                !IsLocalMutationTarget(postfix.Operand, function.Model, function.Symbol))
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
            !symbols.IsIndexType(method.ContainingType) &&
            !symbols.IsCudaInt32Type(method.ContainingType))
        {
            yield return method;
        }
    }

    private bool CallsImpureMethodImplicitly(IOperation operation) =>
        GetCalledImplicitly(operation).Any(method =>
            !symbols.IsCudaInt32Type(method.ContainingType) && !IsPureCall(method));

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
    public bool OnlyReads(IMethodSymbol method) =>
        OnlyReads(method, new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default));

    // True when what the call gives back can hold the address of an argument or of its instance.
    public bool CanReturnAnAddress(IMethodSymbol method) =>
        method.ReturnsByRef || method.ReturnsByRefReadonly ||
        CanHoldAnAddress(
            method.MethodKind == MethodKind.Constructor ? method.ContainingType : method.ReturnType,
            new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default));

    private bool CanHoldAnAddress(ITypeSymbol type, HashSet<ITypeSymbol> seen) =>
        type is IPointerTypeSymbol or IFunctionPointerTypeSymbol or IArrayTypeSymbol or ITypeParameterSymbol ||
        type.IsRefLikeType ||
        IsArrayViewType(type) ||
        type is INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } structure &&
            seen.Add(structure) &&
            structure.GetMembers().OfType<IFieldSymbol>()
                .Any(field => !field.IsStatic && CanHoldAnAddress(field.Type, seen));

    private bool OnlyReads(IMethodSymbol method, HashSet<IMethodSymbol> seen)
    {
        if (!functionPlans.TryGetValue(method, out var function))
            return IsPureCall(method);
        if (function.IsExternal || function.HasAsmAttribute)
            return function.IsPureExternal;
        if (!seen.Add(method))
            return true;
        var roots = function.Syntax.OperationRoots;
        return roots.Count > 0 &&
            roots.All(root => function.Model.GetOperation(root) is not null) &&
            EnumerateFunctionOperations(function).All(item => WritesOnlyOwnVariables(item, function.Symbol, seen));
    }

    private bool WritesOnlyOwnVariables(IOperation operation, IMethodSymbol owner, HashSet<IMethodSymbol> seen)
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
            return OnlyReads(invocation.TargetMethod.ReducedFrom ?? invocation.TargetMethod, seen);
        return !MayWriteThroughHiddenCall(operation, seen) &&
            GetCalledImplicitly(operation).All(method =>
                symbols.IsCudaInt32Type(method.ContainingType) || OnlyReads(method, seen));
    }

    // A constructor and a property getter are called without an invocation.
    private bool MayWriteThroughHiddenCall(IOperation operation, HashSet<IMethodSymbol> seen)
    {
        var called = operation switch
        {
            IObjectCreationOperation creation => creation.Constructor,
            IPropertyReferenceOperation property => property.Property.GetMethod,
            _ => null
        };
        if (called is null || called.IsImplicitlyDeclared && called.MethodKind == MethodKind.Constructor)
            return false;
        return functionPlans.ContainsKey(called) ? !OnlyReads(called, seen) : IsPlannedFunctionDefinition(called);
    }

    // The extra condition of purity: a deconstruction or a discard is not looked into.
    private bool IsLocalMutationTarget(ExpressionSyntax expression, SemanticModel model, IMethodSymbol owner)
    {
        while (expression is ParenthesizedExpressionSyntax parenthesized)
            expression = parenthesized.Expression;
        return model.GetOperation(expression) is { } target &&
            target is not (ITupleOperation or IDeclarationExpressionOperation or IDiscardOperation) &&
            IsOwnVariable(target, owner, thisIsOwn: false);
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
            model.GetDeclaredSymbol(variable) is not ILocalSymbol local ||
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
        new CudaLayoutEngine(symbols, structPlans).TryGetTypeLayout(type, out size, out alignment, out _);

    internal bool IsCudaStorageMethod(IMethodSymbol method, out string name)
    {
        if (symbols.IsCudaType(method.ContainingType) &&
            method.Name is nameof(Cuda.Shared) or nameof(Cuda.SharedArray) or nameof(Cuda.DynamicSharedBytes))
        {
            name = method.Name;
            return true;
        }
        name = string.Empty;
        return false;
    }

    internal bool IsCudaDynamicSharedViewMethod(IMethodSymbol method) =>
        symbols.IsCudaType(method.ContainingType) &&
        string.Equals(method.Name, nameof(Cuda.DynamicSharedView), StringComparison.Ordinal);

    internal bool IsCudaVolatileStoreMethod(IMethodSymbol method) =>
        symbols.IsCudaType(method.ContainingType) &&
        method.Name is nameof(Cuda.VolatileStore) or nameof(Cuda.VolatileStoreInt32) or nameof(Cuda.VolatileStoreUInt64);

    internal bool IsAtomicMethod(IMethodSymbol method)
    {
        if (symbols.IsCudaType(method.ContainingType) &&
            method.Name is nameof(Cuda.AtomicAdd) or nameof(Cuda.AtomicExchange) or
                nameof(Cuda.AtomicCompareExchange) or nameof(Cuda.AtomicXor) or nameof(Cuda.AtomicMin))
        {
            return true;
        }
        if (CudaFunctionsMetadata.IsAtomicRefType(method.ContainingType))
            return true;
        return CudaFunctionsMetadata.TryGetMethodCallPlan(method, out var functionCall) &&
            (functionCall.Kind == CudaCallKind.FunctionsAtomicRefMethod ||
             CudaFunctionsMetadata.IsAtomicTargetCall(functionCall.Name));
    }

    internal bool IsSyncThreadsMethod(IMethodSymbol method)
    {
        if (symbols.IsCudaType(method.ContainingType) &&
            string.Equals(method.Name, nameof(Cuda.SyncThreads), StringComparison.Ordinal))
        {
            return true;
        }
        return CudaFunctionsMetadata.TryGetMethodCallPlan(method, out var functionCall) &&
            string.Equals(functionCall.Name, "__syncthreads", StringComparison.Ordinal);
    }

    internal bool IsThreadCoordinateProperty(IPropertySymbol property)
    {
        if (symbols.IsCudaType(property.ContainingType) &&
            property.Name is nameof(Cuda.ThreadIdx) or nameof(Cuda.BlockIdx))
        {
            return true;
        }
        if (CudaFunctionsMetadata.TryGetBuiltInPropertyName(property, out var cudaName) &&
            cudaName is "threadIdx" or "blockIdx" or "laneid")
        {
            return true;
        }
        return false;
    }

    internal bool IsIntraBlockThreadProperty(IPropertySymbol property)
    {
        if (symbols.IsCudaType(property.ContainingType) &&
            string.Equals(property.Name, nameof(Cuda.ThreadIdx), StringComparison.Ordinal))
        {
            return true;
        }
        if (CudaFunctionsMetadata.TryGetBuiltInPropertyName(property, out var cudaName) &&
            cudaName is "threadIdx" or "laneid")
        {
            return true;
        }
        return false;
    }

    internal bool IsIntraBlockThreadMember(IPropertySymbol property, IOperation? instance)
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

    internal bool IsThreadCoordinateMember(IPropertySymbol property, IOperation? instance)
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
        return name;
    }

    private bool IsExternalDeclaration(ISymbol symbol) =>
        GetAttribute(symbol, ExternalAttributeName) is not null ||
        GetAttribute(symbol, ExternalDeviceAttributeName) is not null;

    private string ReportUnsupportedType(ITypeSymbol type, Location location)
    {
        formatTypeErrorStamp++;
        var key = $"{location.SourceTree?.FilePath}|{location.SourceSpan}|{type.ToDisplayString()}";
        if (reportedTypes.Add(key))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedType,
                location,
                type.ToDisplayString()));
        }
        return "csharp2cuda_unsupported_type";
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

    private void ReportUnsupportedSyntax(SyntaxNode syntax) =>
        diagnostics.Add(Diagnostic.Create(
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
        params string[] allowed)
    {
        var allowedNames = allowed.ToHashSet(StringComparer.Ordinal);
        foreach (var attribute in attributeLists.SelectMany(static list => list.Attributes))
        {
            var model = GetSemanticModel(attribute);
            var symbol = model.GetSymbolInfo(attribute).Symbol as IMethodSymbol;
            if (symbol is null ||
                !allowedNames.Any(name => symbols.IsAttributeType(symbol.ContainingType, name)))
            {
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

    private static CudaMemory GetNamedMemory(AttributeData? attribute)
    {
        if (attribute is null)
            return CudaMemory.Constant;
        foreach (var argument in attribute.NamedArguments)
        {
            if (string.Equals(argument.Key, nameof(CudaConstantAttribute.Memory), StringComparison.Ordinal) &&
                argument.Value.Value is int value)
            {
                return (CudaMemory)value;
            }
        }
        return CudaMemory.Constant;
    }

    private CudaMemory GetParameterMemory(
        FieldDeclarationSyntax syntax,
        AttributeData? attribute,
        string managedName,
        bool globalIsInvalid)
    {
        var memory = GetNamedMemory(attribute);
        if (memory != CudaMemory.Global || !globalIsInvalid)
            return memory;
        ReportInvalidStorage(syntax, "device parameter " + managedName + " (Memory = Global)");
        return CudaMemory.Constant;
    }

    private CudaInlining? GetInlining(IMethodSymbol symbol)
    {
        var attribute = GetAttribute(symbol, InlineAttributeName);
        return attribute is { ConstructorArguments: [{ Value: int value }] }
            ? (CudaInlining)value
            : null;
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
        model.GetDeclaredSymbol(syntax) is IMethodSymbol symbol &&
        (GetAttribute(symbol, ExternalAttributeName) is not null ||
         GetAttribute(symbol, ExternalDeviceAttributeName) is not null ||
         GetAttribute(symbol, DeviceAttributeName) is not null ||
         GetAttribute(symbol, GlobalAttributeName) is not null ||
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
        syntax.Declaration.Variables
            .Select(variable => model.GetDeclaredSymbol(variable))
            .OfType<IFieldSymbol>()
            .Any(symbol => GetAttribute(symbol, ConstantAttributeName) is not null);

    private void DiscoverReachableFunctions(List<CudaFunctionPlan> functions)
    {
        var roots = functions.Where(static function =>
                !function.IsExternal &&
                (function.HasDeviceAttribute || function.HasGlobalAttribute))
            .ToArray();
        var queue = new Queue<CudaFunctionPlan>(roots);
        var visited = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        var parents = new Dictionary<IMethodSymbol, CudaCallParent?>(
            SymbolEqualityComparer.Default);
        var edges = new Dictionary<IMethodSymbol, List<CudaCallEdge>>(
            SymbolEqualityComparer.Default);
        foreach (var root in roots)
            parents.TryAdd(root.Symbol, null);

        while (queue.Count > 0)
        {
            var function = queue.Dequeue();
            if (!visited.Add(function.Symbol) || function.IsExternal || function.HasAsmAttribute)
                continue;

            foreach (var invocation in EnumerateCallSites(function))
            {
                var target = ResolveMethod(invocation.Target, function);
                if (TryGetRefusedCall(target, invocation.ConstrainedTo, function, out var implementation, out var refused))
                {
                    var callPath = BuildCallPath(function.Symbol, implementation, parents);
                    diagnostics.Add(Diagnostic.Create(
                        CudaDiagnostics.NoTranslation,
                        invocation.Syntax.GetLocation(),
                        CreateReachabilityProperties(function.Symbol, implementation, parents, callPath, refused.Advice),
                        refused.Name,
                        refused.Reason,
                        refused.Advice));
                    continue;
                }
                if (target.MethodKind == MethodKind.Constructor &&
                    (symbols.IsSpanType(target.ContainingType, out _) ||
                     target.ContainingType.IsReferenceType))
                {
                    continue;
                }
                if (CudaFunctionsMetadata.IsConstevalMethod(target) ||
                    GetCallPlan(target) is { Kind: not CudaCallKind.PlannedFunction })
                {
                    continue;
                }

                if (!TryGetOrRegisterReachableFunction(
                        target,
                        invocation,
                        function,
                        functions,
                        parents,
                        out var targetFunction))
                    continue;

                if (targetFunction.IsExternal)
                {
                    if (IsPlainExternal(targetFunction))
                    {
                        externalCalls.TryAdd(
                            targetFunction.Symbol,
                            (invocation.Syntax.GetLocation(),
                                BuildCallPath(function.Symbol, targetFunction.Symbol, parents)));
                    }
                    continue;
                }

                if (!edges.TryGetValue(function.Symbol, out var functionEdges))
                {
                    functionEdges = [];
                    edges.Add(function.Symbol, functionEdges);
                }
                functionEdges.Add(new CudaCallEdge(targetFunction.Symbol, invocation.Syntax.GetLocation()));
                if (parents.TryAdd(
                        targetFunction.Symbol,
                        new CudaCallParent(function.Symbol, invocation.Syntax.GetLocation())))
                {
                    queue.Enqueue(targetFunction);
                }
            }
        }

        ValidateNoRecursion(roots, edges);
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
            constructedSymbol: target);
        return functionPlans.TryGetValue(target, out targetFunction!);
    }

    private CudaCallSite[] EnumerateCallSites(
        CudaFunctionPlan function)
    {
        return EnumerateFunctionOperations(function)
            .SelectMany(item => GetOperationCallSites(item, function))
            .OrderBy(static invocation => invocation.Syntax.SpanStart)
            .ToArray();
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
            var member = receiver.AllInterfaces
                .SelectMany(item => item.GetMembers(target.Name))
                .OfType<IMethodSymbol>()
                .FirstOrDefault(item => SymbolEqualityComparer.Default.Equals(item.OriginalDefinition, target.OriginalDefinition));
            if (member is not null && receiver.FindImplementationForInterfaceMember(member) is IMethodSymbol found)
                implementation = found;
        }
        return symbols.TryGetRefusedMethod(implementation, out refused);
    }

    private bool IsRefusedReference(IMethodReferenceOperation reference, CudaFunctionPlan caller) =>
        TryGetRefusedCall(ResolveMethod(reference.Method, caller), reference.ConstrainedToType, caller, out _, out _);

    private IEnumerable<CudaCallSite> GetGeneratedRecordCallSites(IInvocationOperation invocation)
    {
        if (invocation.Instance is not { Type: INamedTypeSymbol record })
            yield break;
        var called = invocation.TargetMethod.Name switch
        {
            nameof(object.Equals) => GetComparedEquals(record),
            "Deconstruct" => GetComponentGetters(record),
            _ => []
        };
        foreach (var method in called)
            yield return new CudaCallSite(method, invocation.Syntax);
    }

    private IEnumerable<CudaCallSite> GetPropertyAccessorCallSites(IPropertyReferenceOperation property, CudaFunctionPlan function)
    {
        if (property.Property.GetMethod is { } getter)
        {
            var resolvedGetter = InvokedAccessor(property, getter, function);
            if (HasSourceBody(resolvedGetter))
                yield return new CudaCallSite(resolvedGetter, property.Syntax);
        }
        if (property.Property.SetMethod is { } setter)
        {
            var resolvedSetter = InvokedAccessor(property, setter, function);
            if (HasSourceBody(resolvedSetter))
                yield return new CudaCallSite(resolvedSetter, property.Syntax);
        }
    }

    private IEnumerable<CudaCallSite> GetOperationCallSites(IOperation operation, CudaFunctionPlan function)
    {
        switch (operation)
        {
            case IDeconstructionAssignmentOperation:
            case IConversionOperation { OperatorMethod: null }:
                foreach (var method in GetImplicitCalls(operation))
                    yield return new CudaCallSite(method, operation.Syntax);
                break;
            // A method group, delegate or function pointer of a refused method gets that error, not the delegate's own.
            case IMethodReferenceOperation reference when IsRefusedReference(reference, function):
                yield return new CudaCallSite(reference.Method, reference.Syntax, reference.ConstrainedToType);
                break;
            case IDelegateCreationOperation creation
                when TryGetFunctionsDelegateCallSite(creation, out var delegateSite):
                if (delegateSite is not null)
                    yield return delegateSite;
                break;
            case IDelegateCreationOperation creation
                when !IsDirectlyInvokedDelegate(creation) &&
                    !(creation.Target is IMethodReferenceOperation target && IsRefusedReference(target, function)):
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.ClosureEscape,
                    creation.Syntax.GetLocation(),
                    creation.Syntax.ToString()));
                break;
            case IInvocationOperation invocation
                when TryGetDirectAnonymousFunction(invocation.Instance, out var anonymous):
                yield return new CudaCallSite(anonymous.Symbol, invocation.Syntax);
                break;
            case IInvocationOperation invocation
                when invocation.TargetMethod.ContainingType.TypeKind == TypeKind.Delegate:
                break;
            // this(...) is an invocation of a constructor, and not every constructor has a function of its own.
            case IInvocationOperation { TargetMethod: { MethodKind: MethodKind.Constructor } chained } invocation:
                if (HasConstructorFunction(chained) && !CudaFunctionsMetadata.IsConstevalMethod(chained))
                    yield return new CudaCallSite(chained, invocation.Syntax);
                break;
            case IInvocationOperation invocation
                when IsGeneratedRecordMember(invocation.TargetMethod) &&
                    !CudaFunctionsMetadata.IsFunctionsNamedType(invocation.TargetMethod.ContainingType):
                foreach (var site in GetGeneratedRecordCallSites(invocation))
                    yield return site;
                break;
            case ITupleBinaryOperation tuple:
                foreach (var equals in GetComparedEquals(tuple.LeftOperand.Type))
                    yield return new CudaCallSite(equals, tuple.Syntax);
                break;
            case IInvocationOperation invocation:
                yield return new CudaCallSite(InvokedMethod(invocation, function), invocation.Syntax, invocation.ConstrainedToType);
                break;
            case IObjectCreationOperation { Constructor: { } constructor }
                when !HasConstructorFunction(constructor) ||
                    CudaFunctionsMetadata.IsFunctionsNamedType(constructor.ContainingType) ||
                    CudaFunctionsMetadata.IsConstevalMethod(constructor):
                break;
            case IObjectCreationOperation { Constructor: { } constructor } creation:
                yield return new CudaCallSite(constructor, creation.Syntax);
                break;
            case IPropertyReferenceOperation property
                when CudaFunctionsMetadata.TryGetBuiltInPropertyName(property.Property, out _) ||
                    CudaFunctionsMetadata.IsCLongValueProperty(property.Property):
                break;
            case IPropertyReferenceOperation property:
                foreach (var site in GetPropertyAccessorCallSites(property, function))
                    yield return site;
                break;
            default:
                foreach (var callSite in GetOperatorCallSites(operation, function))
                    yield return callSite;
                break;
        }
    }

    private IEnumerable<CudaCallSite> GetOperatorCallSites(IOperation operation, CudaFunctionPlan function)
    {
        switch (operation)
        {
            case IBinaryOperation { OperatorMethod: { } method }
                when symbols.IsCudaInt32Type(method.ContainingType) ||
                    IsBuiltInNumericInterfaceOperator(method, function) ||
                    CudaFunctionsMetadata.IsFunctionsBuiltInOperator(method):
                break;
            case IBinaryOperation { OperatorMethod: { } method } comparison
                when IsGeneratedRecordMember(method):
                if (comparison.OperatorKind is BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals)
                {
                    foreach (var equals in GetComparedEquals(comparison.LeftOperand.Type))
                        yield return new CudaCallSite(equals, comparison.Syntax);
                }
                break;
            case IBinaryOperation { OperatorMethod: { } method } binary:
                yield return new CudaCallSite(method, binary.Syntax);
                if (GetShortCircuitTest(binary) is { } test)
                    yield return new CudaCallSite(test, binary.Syntax);
                break;
            case IUnaryOperation { OperatorMethod: { } method }
                when symbols.IsCudaInt32Type(method.ContainingType) ||
                    IsBuiltInNumericInterfaceOperator(method, function) ||
                    CudaFunctionsMetadata.IsFunctionsBuiltInOperator(method):
                break;
            case IUnaryOperation { OperatorMethod: { } method } unary:
                yield return new CudaCallSite(method, unary.Syntax);
                break;
            case IConversionOperation { OperatorMethod: { } method } conversion
                when !symbols.IsIndexType(method.ContainingType) &&
                    !symbols.IsCudaInt32Type(method.ContainingType) &&
                    !CudaFunctionsMetadata.IsBuiltInConversion(method):
                yield return new CudaCallSite(method, conversion.Syntax);
                break;
            case ICompoundAssignmentOperation compound:
                if (compound.OperatorMethod is { } compoundOperator &&
                    !symbols.IsCudaInt32Type(compoundOperator.ContainingType) &&
                    !IsBuiltInNumericInterfaceOperator(compoundOperator, function) &&
                    !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(compoundOperator))
                {
                    yield return new CudaCallSite(compoundOperator, compound.Syntax);
                }
                if (compound.InConversion.MethodSymbol is { } inConversion &&
                    !symbols.IsCudaInt32Type(inConversion.ContainingType) &&
                    !CudaFunctionsMetadata.IsBuiltInConversion(inConversion))
                {
                    yield return new CudaCallSite(inConversion, compound.Syntax);
                }
                if (compound.OutConversion.MethodSymbol is { } outConversion &&
                    !symbols.IsCudaInt32Type(outConversion.ContainingType) &&
                    !CudaFunctionsMetadata.IsBuiltInConversion(outConversion))
                {
                    yield return new CudaCallSite(outConversion, compound.Syntax);
                }
                break;
            case IIncrementOrDecrementOperation { OperatorMethod: { } method }
                when symbols.IsCudaInt32Type(method.ContainingType) ||
                    IsBuiltInNumericInterfaceOperator(method, function) ||
                    CudaFunctionsMetadata.IsFunctionsBuiltInOperator(method):
                break;
            case IIncrementOrDecrementOperation { OperatorMethod: { } method } increment:
                yield return new CudaCallSite(method, increment.Syntax);
                break;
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
    internal static bool IsGeneratedRecordMember(IMethodSymbol method) =>
        method.DeclaringSyntaxReferences.Any(static reference =>
            reference.GetSyntax() is RecordDeclarationSyntax
            {
                ClassOrStructKeyword.RawKind: (int)SyntaxKind.StructKeyword
            });

    // The parameterless constructor that C# supplies leaves the value zero, and a record without initializers is
    // constructed where it is constructed.
    private static bool HasConstructorFunction(IMethodSymbol constructor) =>
        !(IsGeneratedRecordMember(constructor) && !HasRecordInitializers(constructor) ||
            constructor.IsImplicitlyDeclared && constructor.ContainingType.IsValueType);

    // A record with initializers is constructed by a function of its own; without them, where it is constructed.
    internal static bool HasRecordInitializers(IMethodSymbol constructor) =>
        constructor.DeclaringSyntaxReferences.Any(static reference =>
            reference.GetSyntax() is RecordDeclarationSyntax record &&
            CudaFunctionSource.GetInstanceInitializers(record).Any());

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

    private static bool HasSourceBody(IMethodSymbol method) =>
        method.DeclaringSyntaxReferences.Any(reference => GetDeclaration(reference) switch
        {
            AccessorDeclarationSyntax accessor =>
                accessor.Body is not null || accessor.ExpressionBody is not null,
            PropertyDeclarationSyntax property => property.ExpressionBody is not null,
            IndexerDeclarationSyntax indexer => indexer.ExpressionBody is not null,
            _ => false
        });

    private static IEnumerable<IOperation> EnumerateFunctionOperations(CudaFunctionPlan function) =>
        function.HasAsmAttribute
            ? []
            : function.Syntax.OperationRoots.SelectMany(root =>
                function.Model.GetOperation(root) is { } operation ? EnumerateOperations(operation) : []);

    private static IEnumerable<IOperation> EnumerateOperations(IOperation operation)
    {
        yield return operation;
        if (operation is ILocalFunctionOperation or IAnonymousFunctionOperation)
            yield break;
        foreach (var child in operation.ChildOperations)
        {
            foreach (var descendant in EnumerateOperations(child))
                yield return descendant;
        }
    }

    private bool TryGetSourceFunction(
        IMethodSymbol method,
        out CudaFunctionSource syntax,
        out SemanticModel model)
    {
        method = NormalizeMethod(method);
        foreach (var syntaxReference in method.OriginalDefinition.DeclaringSyntaxReferences
                     .OrderBy(static reference => reference.SyntaxTree.FilePath, StringComparer.Ordinal)
                     .ThenBy(static reference => reference.Span.Start))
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
                continue;
            syntax = candidate;
            model = GetSemanticModel(candidate.Node);
            return true;
        }

        syntax = null!;
        model = null!;
        return false;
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
