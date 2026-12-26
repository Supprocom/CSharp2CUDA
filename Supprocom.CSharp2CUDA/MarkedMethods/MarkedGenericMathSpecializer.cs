using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.CompilerServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.LoopAnalysis;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedObjectLayout;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class MarkedGenericMathSpecializer
{
    private static readonly ConditionalWeakTable<MarkedContext, GenericMathCatalog> Catalogs = new();

    private static readonly HashSet<string> SupportedNumericsInterfaces = new(StringComparer.Ordinal)
    {
        "INumber",
        "INumberBase",
        "IFloatingPoint",
        "IFloatingPointIeee754",
        "IFloatingPointConstants",
        "IBinaryNumber",
        "IBinaryInteger",
        "IBinaryFloatingPointIeee754",
        "ISignedNumber",
        "IUnsignedNumber",
        "IAdditionOperators",
        "ISubtractionOperators",
        "IMultiplyOperators",
        "IDivisionOperators",
        "IModulusOperators",
        "IUnaryPlusOperators",
        "IUnaryNegationOperators",
        "IIncrementOperators",
        "IDecrementOperators",
        "IBitwiseOperators",
        "IShiftOperators",
        "IComparisonOperators",
        "IEqualityOperators",
        "IAdditiveIdentity",
        "IMultiplicativeIdentity",
        "IMinMaxValue",
        "IRootFunctions",
        "ITrigonometricFunctions",
        "IExponentialFunctions",
        "ILogarithmicFunctions",
        "IPowerFunctions",
        "IHyperbolicFunctions"
    };

    private static readonly HashSet<string> NonExactGenericMathMethods = new(StringComparer.Ordinal)
    {
        "Acos", "Acosh", "AcosPi", "Asin", "Asinh", "AsinPi",
        "Atan", "Atan2", "Atan2Pi", "Atanh", "AtanPi", "Cbrt",
        "Cos", "Cosh", "CosPi", "Exp", "Exp10", "Exp10M1",
        "Exp2", "Exp2M1", "ExpM1", "Hypot", "Log", "Log10",
        "Log10P1", "Log2", "Log2P1", "LogP1", "Pow", "RootN",
        "Sin", "SinCos", "SinCosPi", "Sinh", "SinPi", "Tan",
        "Tanh", "TanPi"
    };

    internal sealed class GenericSpecializationPlan(
        IMethodSymbol originalDefinition,
        IMethodSymbol constructedMethod,
        MethodDeclarationSyntax syntax,
        SemanticModel model,
        string emittedName,
        string specializationKey,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> typeMap,
        ImmutableArray<MarkedParam> parameters,
        ITypeSymbol returnType,
        MarkedReturnKind returnKind,
        ITypeSymbol? returnElementType,
        ImmutableArray<MarkedTupleField> tupleFields)
    {
        public IMethodSymbol OriginalDefinition { get; } = originalDefinition;
        public IMethodSymbol ConstructedMethod { get; } = constructedMethod;
        public MethodDeclarationSyntax Syntax { get; } = syntax;
        public SemanticModel Model { get; } = model;
        public string EmittedName { get; } = emittedName;
        public string SpecializationKey { get; } = specializationKey;
        public ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> TypeMap { get; } = typeMap;
        public ImmutableArray<MarkedParam> Parameters { get; } = parameters;
        public ITypeSymbol ReturnType { get; } = returnType;
        public MarkedReturnKind ReturnKind { get; } = returnKind;
        public ITypeSymbol? ReturnElementType { get; } = returnElementType;
        public ImmutableArray<MarkedTupleField> TupleFields { get; } = tupleFields;
        public bool UsesError { get; set; }
        public bool UsesMemoryArena { get; set; }
        public bool UsesNullable { get; set; }
        public string RenderedBody { get; set; } = string.Empty;

        public MarkedMethodPlan ToMarkedMethodPlan() =>
            new(
                ConstructedMethod,
                Syntax,
                Model,
                EmittedName,
                isEntryPoint: false,
                Parameters,
                ReturnKind,
                ReturnElementType,
                TupleFields,
                ImmutableDictionary<string, CudaLoopOrder>.Empty)
            {
                SpecializationKey = SpecializationKey,
                UsesError = UsesError,
                UsesMemoryArena = UsesMemoryArena,
                UsesNullable = UsesNullable,
                RenderedBody = RenderedBody
            };
    }

    internal sealed record InterfaceImplementerPlan(
        INamedTypeSymbol ConcreteType,
        string CudaName,
        int DispatchTag,
        bool IsValueType,
        bool NeedsHeapBox,
        string BoxStructName);

    internal sealed class InterfaceDispatchPlan(
        INamedTypeSymbol interfaceSymbol,
        string cudaHandleName,
        ImmutableArray<InterfaceImplementerPlan> implementers,
        Dictionary<INamedTypeSymbol, InterfaceImplementerPlan> implementersByType)
    {
        public INamedTypeSymbol InterfaceSymbol { get; } = interfaceSymbol;
        public string CudaHandleName { get; } = cudaHandleName;
        public ImmutableArray<InterfaceImplementerPlan> Implementers { get; } = implementers;
        public Dictionary<INamedTypeSymbol, InterfaceImplementerPlan> ImplementersByType { get; } = implementersByType;
    }

    internal sealed record StaticAbstractLowering(
        string Expression,
        ImmutableArray<string> Preamble,
        bool UsesError = false,
        bool UsesIntHelpers = false,
        bool UsesFloatCompareHelpers = false,
        bool UsesFloatMinMaxHelpers = false,
        bool UsesFloatToIntHelpers = false);

    internal sealed class GenericMathCatalog
    {
        public Dictionary<(IMethodSymbol Original, string Key), GenericSpecializationPlan> Specializations { get; } = [];
        public List<GenericSpecializationPlan> OrderedSpecializations { get; } = [];
        public HashSet<string> UsedSpecializationNames { get; } = new(StringComparer.Ordinal);
        public Dictionary<INamedTypeSymbol, InterfaceDispatchPlan> Interfaces { get; } = new(SymbolEqualityComparer.Default);
        public List<InterfaceDispatchPlan> OrderedInterfaces { get; } = [];
        public Dictionary<(IMethodSymbol Caller, string? CallerSpecKey, InvocationExpressionSyntax Invocation), GenericSpecializationPlan> GenericCallTargets { get; } = [];
    }

    public static GenericMathCatalog GetCatalog(MarkedContext context) =>
        Catalogs.GetOrCreateValue(context);

    public static bool IsSupportedNumericType(ITypeSymbol? type) =>
        type?.SpecialType is SpecialType.System_SByte or SpecialType.System_Byte or
            SpecialType.System_Int16 or SpecialType.System_UInt16 or
            SpecialType.System_Int32 or SpecialType.System_UInt32 or
            SpecialType.System_Int64 or SpecialType.System_UInt64 or
            SpecialType.System_Single or SpecialType.System_Double;

    public static bool IsSignedNumericType(ITypeSymbol? type) =>
        type?.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or
            SpecialType.System_Int32 or SpecialType.System_Int64 or
            SpecialType.System_Single or SpecialType.System_Double;

    public static bool IsFloatingType(ITypeSymbol? type) =>
        type?.SpecialType is SpecialType.System_Single or SpecialType.System_Double;

    public static bool IsSupportedGenericMathInterface(ITypeSymbol? type)
    {
        if (type is not INamedTypeSymbol { TypeKind: TypeKind.Interface } named)
            return false;
        var ns = named.ContainingNamespace?.ToDisplayString();
        if (string.Equals(ns, "System.Numerics", StringComparison.Ordinal))
            return SupportedNumericsInterfaces.Contains(named.Name);
        if (string.Equals(ns, "System", StringComparison.Ordinal))
            return named.Name is "IComparable" or "IEquatable";
        return false;
    }

    public static bool IsUserInterface(ITypeSymbol? type)
    {
        if (type is not INamedTypeSymbol { TypeKind: TypeKind.Interface } named)
            return false;
        return !IsSystemNamespace(named.ContainingNamespace) && !IsCollectionInterface(named, out _);
    }

    public static bool IsSupportedConstraintType(ITypeSymbol? type) =>
        IsSupportedGenericMathInterface(type) || IsUserInterface(type) || IsUserClassOrRecord(type);

    public static bool IsNonExactGenericMathMethod(IMethodSymbol method) =>
        IsSupportedGenericMathInterface(method.ContainingType) &&
        NonExactGenericMathMethods.Contains(method.Name);

    public static bool AreAllConstraintsSupported(IMethodSymbol method)
    {
        foreach (var tp in method.OriginalDefinition.TypeParameters)
        {
            foreach (var constraint in tp.ConstraintTypes)
            {
                if (!IsSupportedConstraintType(constraint))
                    return false;
            }
        }
        return true;
    }

    public static ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> BuildTypeMap(IMethodSymbol constructedMethod)
    {
        var map = ImmutableDictionary.CreateBuilder<ITypeParameterSymbol, ITypeSymbol>(SymbolEqualityComparer.Default);
        var typeChain = new List<INamedTypeSymbol>();
        for (var owner = constructedMethod.ContainingType; owner is not null; owner = owner.ContainingType)
            typeChain.Add(owner);
        for (var i = typeChain.Count - 1; i >= 0; i--)
            AddTypePairs(typeChain[i].OriginalDefinition.TypeParameters, typeChain[i].TypeArguments, map);
        AddTypePairs(constructedMethod.OriginalDefinition.TypeParameters, constructedMethod.TypeArguments, map);
        return map.ToImmutable();
    }

    private static void AddTypePairs(
        ImmutableArray<ITypeParameterSymbol> parameters,
        ImmutableArray<ITypeSymbol> arguments,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol>.Builder map)
    {
        var i = 0;
        foreach (var parameter in parameters)
        {
            if (i >= arguments.Length)
                break;
            map[parameter] = arguments[i++];
        }
    }

    public static ITypeSymbol SubstituteType(
        ITypeSymbol type,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> typeMap,
        Microsoft.CodeAnalysis.Compilation compilation)
    {
        if (typeMap.Count == 0)
            return type;
        if (type is ITypeParameterSymbol tp && typeMap.TryGetValue(tp, out var concrete))
            return concrete;
        if (type is IArrayTypeSymbol arr)
        {
            var elem = SubstituteType(arr.ElementType, typeMap, compilation);
            return SymbolEqualityComparer.Default.Equals(elem, arr.ElementType)
                ? arr
                : compilation.CreateArrayTypeSymbol(elem, arr.Rank);
        }
        if (type is INamedTypeSymbol { IsGenericType: true } named)
            return SubstituteNamedGenericType(named, typeMap, compilation);
        return type;
    }

    private static ITypeSymbol SubstituteNamedGenericType(
        INamedTypeSymbol named,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> typeMap,
        Microsoft.CodeAnalysis.Compilation compilation)
    {
        var changed = false;
        var args = new ITypeSymbol[named.TypeArguments.Length];
        var i = 0;
        foreach (var typeArg in named.TypeArguments)
        {
            var sub = SubstituteType(typeArg, typeMap, compilation);
            args[i++] = sub;
            if (!SymbolEqualityComparer.Default.Equals(sub, typeArg))
                changed = true;
        }
        return changed ? named.OriginalDefinition.Construct(args) : named;
    }

    public static string BuildTypeArgumentTag(ITypeSymbol type)
    {
        if (type is IArrayTypeSymbol arr)
            return $"{BuildTypeArgumentTag(arr.ElementType)}_arr{(arr.Rank > 1 ? arr.Rank.ToString(CultureInfo.InvariantCulture) : string.Empty)}";
        if (CudaMarkedMethodTranspiler.IsNullableType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } nul)
            return $"nullable_{BuildTypeArgumentTag(nul.TypeArguments[0])}";
        var specialTag = type.SpecialType switch
        {
            SpecialType.System_Boolean => "bool",
            SpecialType.System_Char => "char",
            SpecialType.System_SByte => "sbyte",
            SpecialType.System_Byte => "byte",
            SpecialType.System_Int16 => "short",
            SpecialType.System_UInt16 => "ushort",
            SpecialType.System_Int32 => "int",
            SpecialType.System_UInt32 => "uint",
            SpecialType.System_Int64 => "long",
            SpecialType.System_UInt64 => "ulong",
            SpecialType.System_Single => "float",
            SpecialType.System_Double => "double",
            _ => null
        };
        if (specialTag is not null)
            return specialTag;
        if (type is INamedTypeSymbol { IsGenericType: true } gen)
        {
            var argTags = new List<string>(gen.TypeArguments.Length);
            foreach (var arg in gen.TypeArguments)
                argTags.Add(BuildTypeArgumentTag(arg));
            return $"{SanitizeIdentifier(gen.Name)}_{string.Join("_", argTags)}";
        }
        return SanitizeIdentifier(type.Name);
    }

    public static string BuildSpecializationKey(IMethodSymbol constructedMethod)
    {
        var tags = new List<string>(constructedMethod.TypeArguments.Length);
        foreach (var arg in constructedMethod.TypeArguments)
            tags.Add(BuildTypeArgumentTag(arg));
        return string.Join("_", tags);
    }

    public static string BuildMonomorphizedName(IMethodSymbol constructedMethod, HashSet<string>? usedNames = null)
    {
        var key = BuildSpecializationKey(constructedMethod);
        var baseName = string.IsNullOrEmpty(key)
            ? SanitizeIdentifier(constructedMethod.Name)
            : $"{SanitizeIdentifier(constructedMethod.Name)}_{key}";
        if (usedNames is null)
            return baseName;
        var candidate = baseName;
        var suffix = 2;
        while (!usedNames.Add(candidate))
            candidate = $"{baseName}_{suffix++}";
        return candidate;
    }

    public static string FormatInterfaceHandleName(INamedTypeSymbol iface) =>
        $"c2c_iface_{SanitizeIdentifier(iface.Name)}";

    public static string FormatBoxStructName(string cudaName) =>
        $"c2c_box_{SanitizeIdentifier(cudaName)}";

    public static string FormatConcreteCudaType(ITypeSymbol type, MarkedContext context)
    {
        if (IsUserInterface(type) && type is INamedTypeSymbol iface)
            return $"{FormatInterfaceHandleName(iface)}*";
        if (type is INamedTypeSymbol cls && context.ClassPlans.TryGetValue(cls, out var plan))
            return plan.NeedsHeap ? $"{plan.CudaName}*" : plan.CudaName;
        if (type is INamedTypeSymbol st && context.StructNames.TryGetValue(st, out var structName))
            return structName;
        if (type is IArrayTypeSymbol arr)
            return $"{FormatConcreteCudaType(arr.ElementType, context)}*";
        return FormatSpecialCudaType(type);
    }

    public static string FormatSpecialCudaType(ITypeSymbol type) =>
        type.SpecialType switch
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
            _ => SanitizeIdentifier(type.Name)
        };

    public static GenericSpecializationPlan? RegisterClosedGenericMethod(
        IMethodSymbol constructedMethod,
        MarkedContext context)
    {
        if (!constructedMethod.IsGenericMethod || constructedMethod.TypeArguments.Length == 0)
            return null;
        foreach (var arg in constructedMethod.TypeArguments)
        {
            if (HasUnresolvedTypeParameters(arg))
                return null;
        }
        var original = constructedMethod.OriginalDefinition;
        if (original.DeclaringSyntaxReferences.Length == 0 ||
            original.DeclaringSyntaxReferences[0].GetSyntax() is not MethodDeclarationSyntax syntax ||
            !context.Compilation.ContainsSyntaxTree(syntax.SyntaxTree))
        {
            return null;
        }
        var catalog = GetCatalog(context);
        var key = BuildSpecializationKey(constructedMethod);
        var mapKey = (original, key);
        if (catalog.Specializations.TryGetValue(mapKey, out var existing))
            return existing;

        return CreateAndRegisterSpecialization(original, constructedMethod, syntax, key, catalog, context);
    }

    private static GenericSpecializationPlan CreateAndRegisterSpecialization(
        IMethodSymbol original,
        IMethodSymbol constructedMethod,
        MethodDeclarationSyntax syntax,
        string key,
        GenericMathCatalog catalog,
        MarkedContext context)
    {
        var model = context.Compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
        var typeMap = BuildTypeMap(constructedMethod);
        var parameters = BuildSubstitutedParameters(original, typeMap, context.Compilation);
        var returnType = SubstituteType(original.ReturnType, typeMap, context.Compilation);
        var (retKind, retElem, tupleFields) = CudaMarkedMethodTranspiler.ClassifyReturnType(returnType);
        var emittedName = BuildMonomorphizedName(constructedMethod, catalog.UsedSpecializationNames);
        var plan = new GenericSpecializationPlan(
            original, constructedMethod, syntax, model, emittedName, key,
            typeMap, parameters, returnType, retKind, retElem, tupleFields);
        catalog.Specializations[(original, key)] = plan;
        catalog.OrderedSpecializations.Add(plan);
        RegisterTypesInSpecialization(plan, context);
        var body = (SyntaxNode?)syntax.Body ?? syntax.ExpressionBody?.Expression;
        if (body is not null)
            ScanBodyForGenericAndInterfaceUsage(original, key, body, model, typeMap, context);
        return plan;
    }

    private static void RegisterTypesInSpecialization(GenericSpecializationPlan plan, MarkedContext context)
    {
        RegisterTypeOrInterface(plan.ReturnType, context);
        foreach (var param in plan.Parameters)
            RegisterTypeOrInterface(param.ElementType, context);
        foreach (var kv in plan.TypeMap)
            RegisterTypeOrInterface(kv.Value, context);
    }

    private static void RegisterTypeOrInterface(ITypeSymbol? type, MarkedContext context)
    {
        if (type is null)
            return;
        if (IsUserInterface(type) && type is INamedTypeSymbol iface)
        {
            RegisterUserInterface(iface, context);
            return;
        }
        if (IsUserObjectType(type))
            RegisterUserType(type, context);
    }

    public static void DiscoverGenericCallsInMethod(MarkedMethodPlan caller, MarkedContext context)
    {
        var body = (SyntaxNode?)caller.Syntax.Body ?? caller.Syntax.ExpressionBody?.Expression;
        if (body is null)
            return;
        foreach (var param in caller.Parameters)
            RegisterTypeOrInterface(param.ElementType, context);
        RegisterTypeOrInterface(caller.Symbol.ReturnType, context);
        ScanBodyForGenericAndInterfaceUsage(
            caller.Symbol,
            caller.SpecializationKey,
            body,
            caller.Model,
            ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol>.Empty,
            context);
    }

    private static void ScanBodyForGenericAndInterfaceUsage(
        IMethodSymbol callerSymbol,
        string? callerSpecKey,
        SyntaxNode body,
        SemanticModel model,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> activeTypeMap,
        MarkedContext context)
    {
        var catalog = GetCatalog(context);
        foreach (var node in body.DescendantNodesAndSelf())
        {
            if (node is VariableDeclaratorSyntax v && model.GetDeclaredSymbol(v) is ILocalSymbol local)
                RegisterTypeOrInterface(SubstituteType(local.Type, activeTypeMap, context.Compilation), context);
            else if (node is InvocationExpressionSyntax inv)
                ScanInvocationNode(callerSymbol, callerSpecKey, inv, model, activeTypeMap, catalog, context);
        }
    }

    private static void ScanInvocationNode(
        IMethodSymbol callerSymbol,
        string? callerSpecKey,
        InvocationExpressionSyntax inv,
        SemanticModel model,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> activeTypeMap,
        GenericMathCatalog catalog,
        MarkedContext context)
    {
        if (model.GetSymbolInfo(inv).Symbol is not IMethodSymbol called)
            return;
        if (called.IsGenericMethod && called.TypeArguments.Length > 0)
        {
            var closed = ConstructClosedMethod(called, activeTypeMap, context.Compilation);
            if (closed is not null && RegisterClosedGenericMethod(closed, context) is { } spec)
                catalog.GenericCallTargets[(callerSymbol, callerSpecKey, inv)] = spec;
        }
        if (!called.IsStatic && IsUserInterface(called.ContainingType) && called.ContainingType is INamedTypeSymbol iface)
        {
            RegisterUserInterface(iface, context);
            EnsureInterfaceMethodImplementationsRegistered(iface, called, context);
        }
    }

    private static IMethodSymbol? ConstructClosedMethod(
        IMethodSymbol called,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> activeTypeMap,
        Microsoft.CodeAnalysis.Compilation compilation)
    {
        var subArgs = new ITypeSymbol[called.TypeArguments.Length];
        var i = 0;
        foreach (var typeArg in called.TypeArguments)
        {
            var sub = SubstituteType(typeArg, activeTypeMap, compilation);
            if (HasUnresolvedTypeParameters(sub))
                return null;
            subArgs[i++] = sub;
        }
        return called.OriginalDefinition.Construct(subArgs);
    }

    private static bool HasUnresolvedTypeParameters(ITypeSymbol type)
    {
        if (type is ITypeParameterSymbol)
            return true;
        if (type is IArrayTypeSymbol arr)
            return HasUnresolvedTypeParameters(arr.ElementType);
        if (type is INamedTypeSymbol { IsGenericType: true } named)
        {
            foreach (var arg in named.TypeArguments)
            {
                if (HasUnresolvedTypeParameters(arg))
                    return true;
            }
        }
        return false;
    }

    private static ImmutableArray<MarkedParam> BuildSubstitutedParameters(
        IMethodSymbol original,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> typeMap,
        Microsoft.CodeAnalysis.Compilation compilation)
    {
        var builder = ImmutableArray.CreateBuilder<MarkedParam>(original.Parameters.Length);
        foreach (var param in original.Parameters)
            builder.Add(CreateSubstitutedParam(param, typeMap, compilation));
        return builder.MoveToImmutable();
    }

    private static MarkedParam CreateSubstitutedParam(
        IParameterSymbol param,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> typeMap,
        Microsoft.CodeAnalysis.Compilation compilation)
    {
        var concrete = SubstituteType(param.Type, typeMap, compilation);
        if (param.RefKind is RefKind.Ref or RefKind.Out && !CudaMarkedMethodTranspiler.IsSequenceType(concrete, out _))
            return new MarkedParam(param, param.Name, MarkedParamKind.RefOrOutScalar, concrete, false);
        if (concrete is IArrayTypeSymbol { Rank: 2 } arr2D)
            return new MarkedParam(param, param.Name, MarkedParamKind.Array2D, arr2D.ElementType, true);
        if (CudaMarkedMethodTranspiler.IsSequenceType(concrete, out var elemType))
        {
            var isWritableSpan = concrete is INamedTypeSymbol { Name: "Span" } span &&
                string.Equals(span.ContainingNamespace?.ToDisplayString(), "System", StringComparison.Ordinal);
            var kind = isWritableSpan ? MarkedParamKind.WritableSequence : MarkedParamKind.ReadOnlySequence;
            return new MarkedParam(param, param.Name, kind, elemType, !isWritableSpan, IsCollectionInterface(concrete, out _));
        }
        return new MarkedParam(param, param.Name, MarkedParamKind.Scalar, concrete, true);
    }

    public static InterfaceDispatchPlan RegisterUserInterface(INamedTypeSymbol iface, MarkedContext context)
    {
        var catalog = GetCatalog(context);
        if (catalog.Interfaces.TryGetValue(iface, out var existing))
            return existing;

        var found = new List<INamedTypeSymbol>();
        CollectConcreteImplementers(context.Compilation.Assembly.GlobalNamespace, iface, found);
        found.Sort(static (a, b) => string.Compare(a.ToDisplayString(), b.ToDisplayString(), StringComparison.Ordinal));

        var implementers = ImmutableArray.CreateBuilder<InterfaceImplementerPlan>(found.Count);
        var byType = new Dictionary<INamedTypeSymbol, InterfaceImplementerPlan>(SymbolEqualityComparer.Default);
        for (var i = 0; i < found.Count; i++)
        {
            var item = CreateImplementerPlan(found[i], i + 1, context);
            implementers.Add(item);
            byType[found[i]] = item;
        }
        var plan = new InterfaceDispatchPlan(iface, FormatInterfaceHandleName(iface), implementers.MoveToImmutable(), byType);
        catalog.Interfaces[iface] = plan;
        catalog.OrderedInterfaces.Add(plan);
        return plan;
    }

    private static InterfaceImplementerPlan CreateImplementerPlan(INamedTypeSymbol concrete, int defaultTag, MarkedContext context)
    {
        var classPlan = RegisterUserType(concrete, context);
        var cudaName = classPlan?.CudaName ?? SanitizeIdentifier(concrete.Name);
        var isValueType = concrete.TypeKind == TypeKind.Struct;
        var tag = defaultTag;
        if (classPlan is not null && !isValueType)
        {
            classPlan.IsPolymorphic = true;
            classPlan.NeedsHeap = true;
            if (classPlan.TypeTag == 0)
                classPlan.TypeTag = tag;
            else
                tag = classPlan.TypeTag;
        }
        return new InterfaceImplementerPlan(
            concrete,
            cudaName,
            tag,
            isValueType,
            NeedsHeapBox: isValueType,
            BoxStructName: isValueType ? FormatBoxStructName(cudaName) : cudaName);
    }

    private static void CollectConcreteImplementers(
        INamespaceSymbol ns,
        INamedTypeSymbol iface,
        List<INamedTypeSymbol> found)
    {
        foreach (var member in ns.GetTypeMembers())
            CollectConcreteImplementersInType(member, iface, found);
        foreach (var childNs in ns.GetNamespaceMembers())
            CollectConcreteImplementers(childNs, iface, found);
    }

    private static void CollectConcreteImplementersInType(
        INamedTypeSymbol type,
        INamedTypeSymbol iface,
        List<INamedTypeSymbol> found)
    {
        if (!type.IsAbstract && type.TypeKind is TypeKind.Class or TypeKind.Struct && !type.IsGenericType)
        {
            foreach (var implemented in type.AllInterfaces)
            {
                if (SymbolEqualityComparer.Default.Equals(implemented, iface))
                {
                    found.Add(type);
                    break;
                }
            }
        }
        foreach (var nested in type.GetTypeMembers())
            CollectConcreteImplementersInType(nested, iface, found);
    }

    public static IMethodSymbol? FindInterfaceMethodImplementation(INamedTypeSymbol concreteType, IMethodSymbol ifaceMethod)
    {
        if (concreteType.FindImplementationForInterfaceMember(ifaceMethod) is IMethodSymbol impl && !impl.IsAbstract)
            return impl;
        return null;
    }

    public static IPropertySymbol? FindInterfacePropertyImplementation(INamedTypeSymbol concreteType, IPropertySymbol ifaceProp)
    {
        if (concreteType.FindImplementationForInterfaceMember(ifaceProp) is IPropertySymbol impl && !impl.IsAbstract)
            return impl;
        return null;
    }

    public static void EnsureInterfaceMethodImplementationsRegistered(
        INamedTypeSymbol iface,
        IMethodSymbol ifaceMethod,
        MarkedContext context)
    {
        var dispatchPlan = RegisterUserInterface(iface, context);
        foreach (var implInfo in dispatchPlan.Implementers)
        {
            var impl = FindInterfaceMethodImplementation(implInfo.ConcreteType, ifaceMethod);
            if (impl is null || context.Methods.ContainsKey(impl))
                continue;
            if (impl.DeclaringSyntaxReferences.Length == 0 ||
                impl.DeclaringSyntaxReferences[0].GetSyntax() is not MethodDeclarationSyntax syntax ||
                !context.Compilation.ContainsSyntaxTree(syntax.SyntaxTree))
            {
                continue;
            }
            var owner = RegisterUserType(implInfo.ConcreteType, context);
            if (owner is null)
                continue;
            var model = context.Compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
            var methodPlan = CudaMarkedMethodTranspiler.CreateInstanceMethodPlan(impl, syntax, model, owner, context);
            methodPlan.EmittedName = $"{owner.CudaName}_{SanitizeIdentifier(impl.Name)}";
            context.Methods[impl] = methodPlan;
        }
    }

    public static bool IsStaticAbstractTypeParameterMember(
        MemberAccessExpressionSyntax member,
        SemanticModel model,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> typeMap,
        out ITypeParameterSymbol typeParam,
        out ITypeSymbol concreteType)
    {
        if (model.GetSymbolInfo(member.Expression).Symbol is ITypeParameterSymbol tp &&
            typeMap.TryGetValue(tp, out var concrete))
        {
            typeParam = tp;
            concreteType = concrete;
            return true;
        }
        typeParam = null!;
        concreteType = null!;
        return false;
    }

    public static bool IsStaticAbstractTypeParameterCall(
        InvocationExpressionSyntax invocation,
        SemanticModel model,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> typeMap,
        out ITypeParameterSymbol typeParam,
        out ITypeSymbol concreteType,
        out IMethodSymbol targetMethod)
    {
        if (invocation.Expression is MemberAccessExpressionSyntax ma &&
            IsStaticAbstractTypeParameterMember(ma, model, typeMap, out typeParam, out concreteType) &&
            model.GetSymbolInfo(invocation).Symbol is IMethodSymbol method)
        {
            targetMethod = method;
            return true;
        }
        typeParam = null!;
        concreteType = null!;
        targetMethod = null!;
        return false;
    }

    public static bool TryResolveStaticAbstractProperty(
        string memberName,
        ITypeSymbol concreteType,
        out string cudaExpr)
    {
        var st = concreteType.SpecialType;
        if (TryResolveIdentityOrSignConstant(memberName, st, out cudaExpr))
            return true;
        if (TryResolveMinMaxConstant(memberName, concreteType, out cudaExpr))
            return true;
        return TryResolveFloatingConstant(memberName, concreteType, out cudaExpr);
    }

    private static bool TryResolveIdentityOrSignConstant(string memberName, SpecialType st, out string cudaExpr)
    {
        cudaExpr = string.Empty;
        if (memberName is "Zero" or "AdditiveIdentity")
        {
            cudaExpr = FormatSmallOrScalarConstant(st, 0);
            return !string.IsNullOrEmpty(cudaExpr);
        }
        if (memberName is "One" or "MultiplicativeIdentity")
        {
            cudaExpr = FormatSmallOrScalarConstant(st, 1);
            return !string.IsNullOrEmpty(cudaExpr);
        }
        if (string.Equals(memberName, "NegativeOne", StringComparison.Ordinal))
        {
            cudaExpr = st switch
            {
                SpecialType.System_SByte => "(signed char)(-1)",
                SpecialType.System_Int16 => "(short)(-1)",
                SpecialType.System_Int32 => "-1",
                SpecialType.System_Int64 => "-1LL",
                SpecialType.System_Single => "-1.0f",
                SpecialType.System_Double => "-1.0",
                _ => string.Empty
            };
            return !string.IsNullOrEmpty(cudaExpr);
        }
        return false;
    }

    private static string FormatSmallOrScalarConstant(SpecialType st, int value) =>
        st switch
        {
            SpecialType.System_SByte => $"(signed char){value.ToString(CultureInfo.InvariantCulture)}",
            SpecialType.System_Byte => $"(unsigned char){value.ToString(CultureInfo.InvariantCulture)}u",
            SpecialType.System_Int16 => $"(short){value.ToString(CultureInfo.InvariantCulture)}",
            SpecialType.System_UInt16 => $"(unsigned short){value.ToString(CultureInfo.InvariantCulture)}u",
            SpecialType.System_Int32 => value.ToString(CultureInfo.InvariantCulture),
            SpecialType.System_UInt32 => $"{value.ToString(CultureInfo.InvariantCulture)}u",
            SpecialType.System_Int64 => $"{value.ToString(CultureInfo.InvariantCulture)}LL",
            SpecialType.System_UInt64 => $"{value.ToString(CultureInfo.InvariantCulture)}ull",
            SpecialType.System_Single => $"{value.ToString(CultureInfo.InvariantCulture)}.0f",
            SpecialType.System_Double => $"{value.ToString(CultureInfo.InvariantCulture)}.0",
            _ => string.Empty
        };

    private static bool TryResolveMinMaxConstant(string memberName, ITypeSymbol concreteType, out string cudaExpr)
    {
        cudaExpr = string.Empty;
        var st = concreteType.SpecialType;
        if (string.Equals(memberName, "MinValue", StringComparison.Ordinal))
        {
            cudaExpr = st switch
            {
                SpecialType.System_SByte => "(signed char)(-128)",
                SpecialType.System_Byte => "(unsigned char)0u",
                SpecialType.System_Int16 => "(short)(-32768)",
                SpecialType.System_UInt16 => "(unsigned short)0u",
                SpecialType.System_Int32 => "(-2147483647 - 1)",
                SpecialType.System_UInt32 => "0u",
                SpecialType.System_Int64 => "(-9223372036854775807LL - 1LL)",
                SpecialType.System_UInt64 => "0ull",
                SpecialType.System_Single => MarkedLiteralFormatter.Format(float.MinValue, concreteType),
                SpecialType.System_Double => MarkedLiteralFormatter.Format(double.MinValue, concreteType),
                _ => string.Empty
            };
            return !string.IsNullOrEmpty(cudaExpr);
        }
        if (string.Equals(memberName, "MaxValue", StringComparison.Ordinal))
        {
            cudaExpr = st switch
            {
                SpecialType.System_SByte => "(signed char)127",
                SpecialType.System_Byte => "(unsigned char)255u",
                SpecialType.System_Int16 => "(short)32767",
                SpecialType.System_UInt16 => "(unsigned short)65535u",
                SpecialType.System_Int32 => "2147483647",
                SpecialType.System_UInt32 => "4294967295u",
                SpecialType.System_Int64 => "9223372036854775807LL",
                SpecialType.System_UInt64 => "18446744073709551615ull",
                SpecialType.System_Single => MarkedLiteralFormatter.Format(float.MaxValue, concreteType),
                SpecialType.System_Double => MarkedLiteralFormatter.Format(double.MaxValue, concreteType),
                _ => string.Empty
            };
            return !string.IsNullOrEmpty(cudaExpr);
        }
        return false;
    }

    private static bool TryResolveFloatingConstant(string memberName, ITypeSymbol concreteType, out string cudaExpr)
    {
        cudaExpr = string.Empty;
        if (concreteType.SpecialType == SpecialType.System_Single)
        {
            cudaExpr = memberName switch
            {
                "NaN" => MarkedLiteralFormatter.Format(float.NaN, concreteType),
                "PositiveInfinity" => MarkedLiteralFormatter.Format(float.PositiveInfinity, concreteType),
                "NegativeInfinity" => MarkedLiteralFormatter.Format(float.NegativeInfinity, concreteType),
                "Epsilon" => MarkedLiteralFormatter.Format(float.Epsilon, concreteType),
                "Pi" => MarkedLiteralFormatter.Format(float.Pi, concreteType),
                "E" => MarkedLiteralFormatter.Format(float.E, concreteType),
                "Tau" => MarkedLiteralFormatter.Format(float.Tau, concreteType),
                "NegativeZero" => MarkedLiteralFormatter.Format(-0.0f, concreteType),
                _ => string.Empty
            };
            return !string.IsNullOrEmpty(cudaExpr);
        }
        if (concreteType.SpecialType == SpecialType.System_Double)
        {
            cudaExpr = memberName switch
            {
                "NaN" => MarkedLiteralFormatter.Format(double.NaN, concreteType),
                "PositiveInfinity" => MarkedLiteralFormatter.Format(double.PositiveInfinity, concreteType),
                "NegativeInfinity" => MarkedLiteralFormatter.Format(double.NegativeInfinity, concreteType),
                "Epsilon" => MarkedLiteralFormatter.Format(double.Epsilon, concreteType),
                "Pi" => MarkedLiteralFormatter.Format(double.Pi, concreteType),
                "E" => MarkedLiteralFormatter.Format(double.E, concreteType),
                "Tau" => MarkedLiteralFormatter.Format(double.Tau, concreteType),
                "NegativeZero" => MarkedLiteralFormatter.Format(-0.0, concreteType),
                _ => string.Empty
            };
            return !string.IsNullOrEmpty(cudaExpr);
        }
        return false;
    }

    public static bool TryResolveStaticAbstractCall(
        IMethodSymbol method,
        ITypeSymbol concreteType,
        IReadOnlyList<string> args,
        IReadOnlyList<ITypeSymbol> argTypes,
        Location location,
        IMethodSymbol caller,
        MarkedContext context,
        Func<string, string> nextTemp,
        Func<int, string> errorAction,
        out StaticAbstractLowering lowering)
    {
        if (IsNonExactGenericMathMethod(method))
        {
            context.RefuseMethod(
                method,
                caller,
                location,
                $"generic math '{concreteType.Name}.{method.Name}' has no bit-exact CUDA equivalent (CUDA differs from .NET in the last digits)",
                $"Write Cuda.{method.Name} where CUDA rounding is intended");
            lowering = new StaticAbstractLowering("0", []);
            return true;
        }
        if (!IsSupportedNumericType(concreteType))
        {
            lowering = null!;
            return false;
        }
        return DispatchSupportedStaticAbstractCall(
            method, concreteType, args, argTypes, location, context, nextTemp, errorAction, out lowering);
    }

    private static bool DispatchSupportedStaticAbstractCall(
        IMethodSymbol method,
        ITypeSymbol concreteType,
        IReadOnlyList<string> args,
        IReadOnlyList<ITypeSymbol> argTypes,
        Location location,
        MarkedContext context,
        Func<string, string> nextTemp,
        Func<int, string> errorAction,
        out StaticAbstractLowering lowering)
    {
        switch (method.Name)
        {
            case "Abs" when args.Count == 1:
                lowering = LowerStaticAbs(concreteType, args[0], location, context, nextTemp, errorAction);
                return true;
            case "Sign" when args.Count == 1:
                lowering = LowerStaticSign(concreteType, args[0], location, context, nextTemp, errorAction);
                return true;
            case "Min" or "Max" when args.Count == 2:
                lowering = LowerStaticMinMax(concreteType, string.Equals(method.Name, "Min", StringComparison.Ordinal), args[0], args[1], nextTemp);
                return true;
            case "Clamp" when args.Count == 3:
                lowering = LowerStaticClamp(concreteType, args[0], args[1], args[2], location, context, nextTemp, errorAction);
                return true;
            case "CreateChecked" when args.Count == 1 && argTypes.Count == 1:
                lowering = LowerStaticCreateChecked(concreteType, argTypes[0], args[0], location, context, nextTemp, errorAction);
                return true;
            case "CreateTruncating" when args.Count == 1 && argTypes.Count == 1:
                lowering = LowerStaticCreateTruncating(concreteType, argTypes[0], args[0], nextTemp);
                return true;
            case "CreateSaturating" when args.Count == 1 && argTypes.Count == 1:
                lowering = LowerStaticCreateSaturating(concreteType, argTypes[0], args[0], nextTemp);
                return true;
            default:
                return DispatchSecondaryStaticAbstractCall(method, concreteType, args, nextTemp, out lowering);
        }
    }

    private static bool DispatchSecondaryStaticAbstractCall(
        IMethodSymbol method,
        ITypeSymbol concreteType,
        IReadOnlyList<string> args,
        Func<string, string> nextTemp,
        out StaticAbstractLowering lowering)
    {
        if (TryLowerStaticClassification(method.Name, concreteType, args, out lowering))
            return true;
        if (TryLowerStaticExactFloating(method.Name, concreteType, args, out lowering))
            return true;
        return TryLowerStaticBitOperation(method.Name, concreteType, args, nextTemp, out lowering);
    }

    private static StaticAbstractLowering LowerStaticAbs(
        ITypeSymbol concreteType,
        string arg,
        Location location,
        MarkedContext context,
        Func<string, string> nextTemp,
        Func<int, string> errorAction)
    {
        if (concreteType.SpecialType == SpecialType.System_Double)
            return new StaticAbstractLowering($"fabs({arg})", []);
        if (concreteType.SpecialType == SpecialType.System_Single)
            return new StaticAbstractLowering($"fabsf({arg})", []);
        if (!IsSignedNumericType(concreteType))
            return new StaticAbstractLowering($"({arg})", []);

        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var ovCode = context.RegisterError("OverflowException", line, "Negating the minimum value of a twos complement number is invalid.");
        var cType = FormatSpecialCudaType(concreteType);
        var tmp = nextTemp("c2c_abs");
        TryResolveMinMaxConstant("MinValue", concreteType, out var minLit);
        var negExpr = concreteType.SpecialType switch
        {
            SpecialType.System_Int32 => $"csharp2cuda_i32_neg({tmp})",
            SpecialType.System_Int64 => $"csharp2cuda_i64_neg({tmp})",
            _ => $"({cType})(-(int)({tmp}))"
        };
        ImmutableArray<string> preamble =
        [
            $"{cType} {tmp} = {arg};",
            $"if ({tmp} == {minLit}) {errorAction(ovCode)}"
        ];
        var usesInt = concreteType.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64;
        return new StaticAbstractLowering($"(({tmp} < 0) ? {negExpr} : {tmp})", preamble, UsesError: true, UsesIntHelpers: usesInt);
    }

    private static StaticAbstractLowering LowerStaticSign(
        ITypeSymbol concreteType,
        string arg,
        Location location,
        MarkedContext context,
        Func<string, string> nextTemp,
        Func<int, string> errorAction)
    {
        var cType = FormatSpecialCudaType(concreteType);
        var tmp = nextTemp("c2c_sign");
        if (IsFloatingType(concreteType))
        {
            var zero = concreteType.SpecialType == SpecialType.System_Double ? "0.0" : "0.0f";
            var line = location.GetLineSpan().StartLinePosition.Line + 1;
            var nanCode = context.RegisterError("ArithmeticException", line, "Function does not accept floating point Not-a-Number values.");
            ImmutableArray<string> preamble =
            [
                $"{cType} {tmp} = {arg};",
                $"if (isnan({tmp})) {errorAction(nanCode)}"
            ];
            return new StaticAbstractLowering($"(({tmp} < {zero}) ? -1 : (({tmp} > {zero}) ? 1 : 0))", preamble, UsesError: true);
        }
        ImmutableArray<string> pre = [$"{cType} {tmp} = {arg};"];
        if (!IsSignedNumericType(concreteType))
            return new StaticAbstractLowering($"(({tmp} > 0) ? 1 : 0)", pre);
        return new StaticAbstractLowering($"(({tmp} < 0) ? -1 : (({tmp} > 0) ? 1 : 0))", pre);
    }

    private static StaticAbstractLowering LowerStaticMinMax(
        ITypeSymbol concreteType,
        bool isMin,
        string left,
        string right,
        Func<string, string> nextTemp)
    {
        if (concreteType.SpecialType is SpecialType.System_Double or SpecialType.System_Single or
            SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            var pfx = concreteType.SpecialType switch
            {
                SpecialType.System_Double => "f64",
                SpecialType.System_Single => "f32",
                SpecialType.System_Int64 => "i64",
                _ => "i32"
            };
            var fn = isMin ? "min" : "max";
            return new StaticAbstractLowering($"csharp2cuda_{pfx}_{fn}({left}, {right})", [], UsesFloatMinMaxHelpers: true);
        }
        var cType = FormatSpecialCudaType(concreteType);
        var a = nextTemp("c2c_a");
        var b = nextTemp("c2c_b");
        var op = isMin ? "<" : ">";
        ImmutableArray<string> pre = [$"{cType} {a} = {left};", $"{cType} {b} = {right};"];
        return new StaticAbstractLowering($"(({a} {op} {b}) ? {a} : {b})", pre);
    }

    private static StaticAbstractLowering LowerStaticClamp(
        ITypeSymbol concreteType,
        string valueExpr,
        string minExpr,
        string maxExpr,
        Location location,
        MarkedContext context,
        Func<string, string> nextTemp,
        Func<int, string> errorAction)
    {
        var cType = FormatSpecialCudaType(concreteType);
        var v = nextTemp("c2c_v");
        var lo = nextTemp("c2c_lo");
        var hi = nextTemp("c2c_hi");
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var argCode = context.RegisterError("ArgumentException", line, "min cannot be greater than max.");
        ImmutableArray<string> pre =
        [
            $"{cType} {v} = {valueExpr};",
            $"{cType} {lo} = {minExpr};",
            $"{cType} {hi} = {maxExpr};",
            $"if ({lo} > {hi}) {errorAction(argCode)}"
        ];
        return new StaticAbstractLowering($"(({v} < {lo}) ? {lo} : (({v} > {hi}) ? {hi} : {v}))", pre, UsesError: true);
    }

    private static StaticAbstractLowering LowerStaticCreateTruncating(
        ITypeSymbol targetType,
        ITypeSymbol sourceType,
        string arg,
        Func<string, string> nextTemp)
    {
        if (sourceType.SpecialType == targetType.SpecialType)
            return new StaticAbstractLowering($"({arg})", []);
        if (IsFloatingType(sourceType) && CudaMarkedMethodTranspiler.IsIntegralType(targetType))
            return LowerFloatToIntSaturating(sourceType.SpecialType == SpecialType.System_Double, targetType, arg, nextTemp);
        if (CudaMarkedMethodTranspiler.IsIntegralType(sourceType) &&
            targetType.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            var expr = targetType.SpecialType switch
            {
                SpecialType.System_SByte => $"csharp2cuda_i8_from_bits((unsigned int)({arg}))",
                SpecialType.System_Int16 => $"csharp2cuda_i16_from_bits((unsigned int)({arg}))",
                SpecialType.System_Int32 => $"csharp2cuda_i32_from_bits((unsigned int)({arg}))",
                _ => $"csharp2cuda_i64_from_bits((unsigned long long)({arg}))"
            };
            return new StaticAbstractLowering(expr, [], UsesIntHelpers: true);
        }
        return new StaticAbstractLowering($"(({FormatSpecialCudaType(targetType)})({arg}))", []);
    }

    private static StaticAbstractLowering LowerStaticCreateChecked(
        ITypeSymbol targetType,
        ITypeSymbol sourceType,
        string arg,
        Location location,
        MarkedContext context,
        Func<string, string> nextTemp,
        Func<int, string> errorAction)
    {
        if (sourceType.SpecialType == targetType.SpecialType)
            return new StaticAbstractLowering($"({arg})", []);
        var dstCuda = FormatSpecialCudaType(targetType);
        if (IsFloatingType(targetType))
            return new StaticAbstractLowering($"(({dstCuda})({arg}))", []);

        var cond = IsFloatingType(sourceType)
            ? BuildFloatToIntOverflowCondition(sourceType.SpecialType == SpecialType.System_Double, targetType.SpecialType, "{0}")
            : BuildIntToIntOverflowCondition(sourceType.SpecialType, targetType.SpecialType, "{0}");
        if (string.IsNullOrEmpty(cond))
            return new StaticAbstractLowering($"(({dstCuda})({arg}))", []);

        var srcCuda = FormatSpecialCudaType(sourceType);
        var tmp = nextTemp("c2c_chk");
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var ovCode = context.RegisterError("OverflowException", line, "Arithmetic operation resulted in an overflow.");
        ImmutableArray<string> pre =
        [
            $"{srcCuda} {tmp} = {arg};",
            $"if ({string.Format(CultureInfo.InvariantCulture, cond, tmp)}) {errorAction(ovCode)}"
        ];
        return new StaticAbstractLowering($"(({dstCuda})({tmp}))", pre, UsesError: true);
    }

    private static StaticAbstractLowering LowerStaticCreateSaturating(
        ITypeSymbol targetType,
        ITypeSymbol sourceType,
        string arg,
        Func<string, string> nextTemp)
    {
        if (sourceType.SpecialType == targetType.SpecialType)
            return new StaticAbstractLowering($"({arg})", []);
        var dstCuda = FormatSpecialCudaType(targetType);
        if (IsFloatingType(targetType))
            return new StaticAbstractLowering($"(({dstCuda})({arg}))", []);

        if (IsFloatingType(sourceType))
            return LowerFloatToIntSaturating(sourceType.SpecialType == SpecialType.System_Double, targetType, arg, nextTemp);
        return LowerIntToIntSaturating(sourceType, targetType, arg, nextTemp);
    }

    private static StaticAbstractLowering LowerFloatToIntSaturating(
        bool isDouble,
        ITypeSymbol targetType,
        string arg,
        Func<string, string> nextTemp)
    {
        if (targetType.SpecialType is SpecialType.System_Int32 or SpecialType.System_UInt32 or
            SpecialType.System_Int64 or SpecialType.System_UInt64)
        {
            var pfx = isDouble ? "f64" : "f32";
            return new StaticAbstractLowering($"csharp2cuda_{pfx}_to_{GetIntHelperSuffix(targetType.SpecialType)}({arg})", [], UsesFloatToIntHelpers: true);
        }
        var srcCuda = isDouble ? "double" : "float";
        var dstCuda = FormatSpecialCudaType(targetType);
        var tmp = nextTemp("c2c_sat");
        var suf = isDouble ? ".0" : ".0f";
        TryResolveMinMaxConstant("MinValue", targetType, out var minLit);
        TryResolveMinMaxConstant("MaxValue", targetType, out var maxLit);
        var (loBound, hiBound) = targetType.SpecialType switch
        {
            SpecialType.System_SByte => ($"-128{suf}", $"127{suf}"),
            SpecialType.System_Byte => ($"0{suf}", $"255{suf}"),
            SpecialType.System_Int16 => ($"-32768{suf}", $"32767{suf}"),
            _ => ($"0{suf}", $"65535{suf}")
        };
        ImmutableArray<string> pre = [$"{srcCuda} {tmp} = {arg};"];
        return new StaticAbstractLowering(
            $"(isnan({tmp}) ? ({dstCuda})0 : (({tmp} >= {hiBound}) ? {maxLit} : (({tmp} <= {loBound}) ? {minLit} : ({dstCuda}){tmp})))",
            pre);
    }

    private static StaticAbstractLowering LowerIntToIntSaturating(
        ITypeSymbol sourceType,
        ITypeSymbol targetType,
        string arg,
        Func<string, string> nextTemp)
    {
        var dstCuda = FormatSpecialCudaType(targetType);
        var (srcSigned, srcBits) = GetIntegerShape(sourceType.SpecialType);
        var (dstSigned, dstBits) = GetIntegerShape(targetType.SpecialType);
        if ((srcSigned == dstSigned && dstBits >= srcBits) || (!srcSigned && dstSigned && dstBits > srcBits))
            return new StaticAbstractLowering($"(({dstCuda})({arg}))", []);

        var srcCuda = FormatSpecialCudaType(sourceType);
        var tmp = nextTemp("c2c_sat");
        ImmutableArray<string> pre = [$"{srcCuda} {tmp} = {arg};"];
        TryResolveMinMaxConstant("MinValue", targetType, out var minLit);
        TryResolveMinMaxConstant("MaxValue", targetType, out var maxLit);
        if (srcSigned && !dstSigned)
        {
            if (srcBits <= dstBits)
                return new StaticAbstractLowering($"(({tmp} < 0) ? {minLit} : ({dstCuda}){tmp})", pre);
            var hiCmp = FormatMaxCompareLiteral(targetType.SpecialType, srcSigned: true, srcBits);
            return new StaticAbstractLowering($"(({tmp} < 0) ? {minLit} : (({tmp} > {hiCmp}) ? {maxLit} : ({dstCuda}){tmp}))", pre);
        }
        if (!srcSigned)
        {
            var hiCmp = FormatMaxCompareLiteral(targetType.SpecialType, srcSigned: false, srcBits);
            return new StaticAbstractLowering($"(({tmp} > {hiCmp}) ? {maxLit} : ({dstCuda}){tmp})", pre);
        }
        var loCmp = FormatMinCompareLiteral(targetType.SpecialType, srcBits);
        var hiSigned = FormatMaxCompareLiteral(targetType.SpecialType, srcSigned: true, srcBits);
        return new StaticAbstractLowering($"(({tmp} < {loCmp}) ? {minLit} : (({tmp} > {hiSigned}) ? {maxLit} : ({dstCuda}){tmp}))", pre);
    }

    private static string BuildFloatToIntOverflowCondition(bool isDouble, SpecialType target, string slot)
    {
        var s = isDouble ? ".0" : ".0f";
        return target switch
        {
            SpecialType.System_SByte => $"isnan({slot}) || {slot} <= -129{s} || {slot} >= 128{s}",
            SpecialType.System_Byte => $"isnan({slot}) || {slot} <= -1{s} || {slot} >= 256{s}",
            SpecialType.System_Int16 => $"isnan({slot}) || {slot} <= -32769{s} || {slot} >= 32768{s}",
            SpecialType.System_UInt16 => $"isnan({slot}) || {slot} <= -1{s} || {slot} >= 65536{s}",
            SpecialType.System_Int32 => isDouble
                ? $"isnan({slot}) || {slot} <= -2147483649.0 || {slot} >= 2147483648.0"
                : $"isnan({slot}) || {slot} < -2147483648.0f || {slot} >= 2147483648.0f",
            SpecialType.System_UInt32 => $"isnan({slot}) || {slot} <= -1{s} || {slot} >= 4294967296{s}",
            SpecialType.System_Int64 => $"isnan({slot}) || {slot} < -9223372036854775808{s} || {slot} >= 9223372036854775808{s}",
            SpecialType.System_UInt64 => $"isnan({slot}) || {slot} <= -1{s} || {slot} >= 18446744073709551616{s}",
            _ => string.Empty
        };
    }

    private static string BuildIntToIntOverflowCondition(SpecialType source, SpecialType target, string slot)
    {
        var (srcSigned, srcBits) = GetIntegerShape(source);
        var (dstSigned, dstBits) = GetIntegerShape(target);
        if ((srcSigned == dstSigned && dstBits >= srcBits) || (!srcSigned && dstSigned && dstBits > srcBits))
            return string.Empty;
        if (srcSigned && !dstSigned)
        {
            if (srcBits <= dstBits)
                return $"{slot} < 0";
            return $"{slot} < 0 || {slot} > {FormatMaxCompareLiteral(target, srcSigned: true, srcBits)}";
        }
        if (!srcSigned)
            return $"{slot} > {FormatMaxCompareLiteral(target, srcSigned: false, srcBits)}";
        return $"{slot} < {FormatMinCompareLiteral(target, srcBits)} || {slot} > {FormatMaxCompareLiteral(target, srcSigned: true, srcBits)}";
    }

    private static (bool IsSigned, int Bits) GetIntegerShape(SpecialType st) =>
        st switch
        {
            SpecialType.System_SByte => (true, 8),
            SpecialType.System_Byte => (false, 8),
            SpecialType.System_Int16 => (true, 16),
            SpecialType.System_UInt16 => (false, 16),
            SpecialType.System_Int32 => (true, 32),
            SpecialType.System_UInt32 => (false, 32),
            SpecialType.System_Int64 => (true, 64),
            SpecialType.System_UInt64 => (false, 64),
            _ => (true, 32)
        };

    private static string FormatMaxCompareLiteral(SpecialType target, bool srcSigned, int srcBits)
    {
        var suffix = srcBits == 64 ? (srcSigned ? "LL" : "ull") : (srcSigned ? string.Empty : "u");
        var max = target switch
        {
            SpecialType.System_SByte => "127",
            SpecialType.System_Byte => "255",
            SpecialType.System_Int16 => "32767",
            SpecialType.System_UInt16 => "65535",
            SpecialType.System_Int32 => "2147483647",
            SpecialType.System_UInt32 => "4294967295",
            SpecialType.System_Int64 => "9223372036854775807",
            _ => "18446744073709551615"
        };
        return max + suffix;
    }

    private static string FormatMinCompareLiteral(SpecialType target, int srcBits)
    {
        var suffix = srcBits == 64 ? "LL" : string.Empty;
        return target switch
        {
            SpecialType.System_SByte => "-128" + suffix,
            SpecialType.System_Int16 => "-32768" + suffix,
            SpecialType.System_Int32 => srcBits == 64 ? "-2147483648LL" : "(-2147483647 - 1)",
            _ => "(-9223372036854775807LL - 1LL)"
        };
    }

    private static string GetIntHelperSuffix(SpecialType target) =>
        target switch
        {
            SpecialType.System_SByte => "i8",
            SpecialType.System_Byte => "u8",
            SpecialType.System_Int16 => "i16",
            SpecialType.System_UInt16 or SpecialType.System_Char => "u16",
            SpecialType.System_Int32 => "i32",
            SpecialType.System_UInt32 => "u32",
            SpecialType.System_Int64 => "i64",
            SpecialType.System_UInt64 => "u64",
            _ => "i32"
        };

    private static bool TryLowerStaticClassification(
        string name,
        ITypeSymbol concreteType,
        IReadOnlyList<string> args,
        out StaticAbstractLowering lowering)
    {
        lowering = null!;
        if (args.Count != 1)
            return false;
        var x = args[0];
        var isDouble = concreteType.SpecialType == SpecialType.System_Double;
        var isFloat = concreteType.SpecialType == SpecialType.System_Single;
        var isFp = isDouble || isFloat;
        var expr = name switch
        {
            "IsNaN" => isFp ? $"isnan({x})" : "false",
            "IsInfinity" => isFp ? $"isinf({x})" : "false",
            "IsPositiveInfinity" => isDouble
                ? $"(((unsigned long long)__double_as_longlong({x})) == 0x7FF0000000000000ull)"
                : isFloat ? $"(((unsigned int)__float_as_int({x})) == 0x7F800000u)" : "false",
            "IsNegativeInfinity" => isDouble
                ? $"(((unsigned long long)__double_as_longlong({x})) == 0xFFF0000000000000ull)"
                : isFloat ? $"(((unsigned int)__float_as_int({x})) == 0xFF800000u)" : "false",
            "IsFinite" => isFp ? $"isfinite({x})" : "true",
            "IsNegative" => isDouble
                ? $"((__double_as_longlong({x})) < 0ll)"
                : isFloat ? $"((__float_as_int({x})) < 0)" : IsSignedNumericType(concreteType) ? $"(({x}) < 0)" : "false",
            "IsPositive" => isDouble
                ? $"((__double_as_longlong({x})) >= 0ll)"
                : isFloat ? $"((__float_as_int({x})) >= 0)" : IsSignedNumericType(concreteType) ? $"(({x}) >= 0)" : "true",
            "IsZero" => isDouble ? $"(({x}) == 0.0)" : isFloat ? $"(({x}) == 0.0f)" : $"(({x}) == 0)",
            "IsEvenInteger" when !isFp => $"((({x}) & 1) == 0)",
            "IsOddInteger" when !isFp => $"((({x}) & 1) != 0)",
            _ => null
        };
        if (expr is null)
            return false;
        lowering = new StaticAbstractLowering(expr, []);
        return true;
    }

    private static bool TryLowerStaticExactFloating(
        string name,
        ITypeSymbol concreteType,
        IReadOnlyList<string> args,
        out StaticAbstractLowering lowering)
    {
        lowering = null!;
        if (!IsFloatingType(concreteType))
            return false;
        var isDouble = concreteType.SpecialType == SpecialType.System_Double;
        var expr = (name, args.Count) switch
        {
            ("Sqrt", 1) => $"{(isDouble ? "__dsqrt_rn" : "__fsqrt_rn")}({args[0]})",
            ("FusedMultiplyAdd", 3) => $"{(isDouble ? "fma" : "fmaf")}({args[0]}, {args[1]}, {args[2]})",
            ("Floor", 1) => $"{(isDouble ? "floor" : "floorf")}({args[0]})",
            ("Ceiling", 1) => $"{(isDouble ? "ceil" : "ceilf")}({args[0]})",
            ("Truncate", 1) => $"{(isDouble ? "trunc" : "truncf")}({args[0]})",
            ("CopySign", 2) => $"{(isDouble ? "copysign" : "copysignf")}({args[0]}, {args[1]})",
            _ => null
        };
        if (expr is null)
            return false;
        lowering = new StaticAbstractLowering(expr, []);
        return true;
    }

    private static bool TryLowerStaticBitOperation(
        string name,
        ITypeSymbol concreteType,
        IReadOnlyList<string> args,
        Func<string, string> nextTemp,
        out StaticAbstractLowering lowering)
    {
        lowering = null!;
        if (args.Count != 1 || !CudaMarkedMethodTranspiler.IsIntegralType(concreteType))
            return false;
        var x = args[0];
        var cType = FormatSpecialCudaType(concreteType);
        var (_, bits) = GetIntegerShape(concreteType.SpecialType);
        switch (name)
        {
            case "PopCount":
                lowering = new StaticAbstractLowering(BuildPopCountExpr(cType, bits, x), []);
                return true;
            case "LeadingZeroCount":
                lowering = new StaticAbstractLowering(BuildLeadingZeroCountExpr(cType, bits, x), []);
                return true;
            case "TrailingZeroCount":
                lowering = BuildTrailingZeroCountLowering(cType, bits, x, nextTemp);
                return true;
            case "IsPow2":
                lowering = BuildIsPow2Lowering(concreteType, cType, x, nextTemp);
                return true;
            default:
                return false;
        }
    }

    private static string BuildPopCountExpr(string cType, int bits, string x) =>
        bits switch
        {
            8 => $"(({cType})__popc((unsigned int)(unsigned char)({x})))",
            16 => $"(({cType})__popc((unsigned int)(unsigned short)({x})))",
            32 => $"(({cType})__popc((unsigned int)({x})))",
            _ => $"(({cType})__popcll((unsigned long long)({x})))"
        };

    private static string BuildLeadingZeroCountExpr(string cType, int bits, string x) =>
        bits switch
        {
            8 => $"(({cType})(__clz((int)(unsigned int)(unsigned char)({x})) - 24))",
            16 => $"(({cType})(__clz((int)(unsigned int)(unsigned short)({x})) - 16))",
            32 => $"(({cType})__clz((int)(unsigned int)({x})))",
            _ => $"(({cType})__clzll((long long)(unsigned long long)({x})))"
        };

    private static StaticAbstractLowering BuildTrailingZeroCountLowering(
        string cType,
        int bits,
        string x,
        Func<string, string> nextTemp)
    {
        var tmp = nextTemp("c2c_tzc");
        if (bits == 64)
        {
            ImmutableArray<string> pre64 = [$"unsigned long long {tmp} = (unsigned long long)({x});"];
            return new StaticAbstractLowering($"(({cType})(({tmp} == 0ull) ? 64 : (__ffsll((long long){tmp}) - 1)))", pre64);
        }
        var masked = bits switch
        {
            8 => $"(unsigned int)(unsigned char)({x})",
            16 => $"(unsigned int)(unsigned short)({x})",
            _ => $"(unsigned int)({x})"
        };
        ImmutableArray<string> pre32 = [$"unsigned int {tmp} = {masked};"];
        return new StaticAbstractLowering($"(({cType})(({tmp} == 0u) ? {bits.ToString(CultureInfo.InvariantCulture)} : (__ffs((int){tmp}) - 1)))", pre32);
    }

    private static StaticAbstractLowering BuildIsPow2Lowering(
        ITypeSymbol concreteType,
        string cType,
        string x,
        Func<string, string> nextTemp)
    {
        var tmp = nextTemp("c2c_pow2");
        ImmutableArray<string> pre = [$"{cType} {tmp} = {x};"];
        var posGuard = IsSignedNumericType(concreteType) ? $"{tmp} > 0" : $"{tmp} != 0";
        return new StaticAbstractLowering($"(({posGuard}) && (({tmp} & ({tmp} - 1)) == 0))", pre);
    }
}
