using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.LoopAnalysis;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedObjectLayout;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal sealed class MarkedContext(
    CSharpCompilation compilation,
    CudaTranspilationOptions options,
    ImmutableArray<Diagnostic>.Builder diagnostics)
{
    internal enum MarkedStaticKind
    {
        LiteralDeviceConst,
        ComputedParameter,
        WrittenParameter
    }

    internal sealed record MarkedStaticEntry(
        ISymbol Symbol,
        string CudaName,
        MarkedStaticKind Kind,
        ITypeSymbol ElementType,
        bool IsArray,
        int Length,
        ImmutableArray<string> LiteralValues,
        string SourceDisplay);

    internal enum MarkedParamKind
    {
        Scalar,
        ReadOnlySequence,
        WritableSequence,
        WritableList,
        Array2D,
        RefOrOutScalar,
        LocalListRef,
        HeapObject,
        ValueObjectRef
    }

    internal sealed record MarkedParam(
        IParameterSymbol Symbol,
        string Name,
        MarkedParamKind Kind,
        ITypeSymbol ElementType,
        bool IsReadOnly,
        bool IsInterfaceSequence = false);

    internal enum MarkedReturnKind
    {
        Void,
        Scalar,
        Sequence,
        Tuple
    }

    internal sealed record MarkedTupleField(string Name, ITypeSymbol Type);

    internal sealed record MarkedErrorEntry(
        int Code,
        string ExceptionName,
        int Line,
        string Message,
        string? MessageTemplate = null);

    internal sealed record PendingCatch(
        string Placeholder,
        string ErrorVar,
        string CaughtFullName);

    internal sealed class MarkedMethodPlan(
        IMethodSymbol symbol,
        MethodDeclarationSyntax syntax,
        SemanticModel model,
        string emittedName,
        bool isEntryPoint,
        ImmutableArray<MarkedParam> parameters,
        MarkedReturnKind returnKind,
        ITypeSymbol? returnElementType,
        ImmutableArray<MarkedTupleField> tupleFields)
    {
        public IMethodSymbol Symbol { get; } = symbol;
        public MethodDeclarationSyntax Syntax { get; } = syntax;
        public SemanticModel Model { get; } = model;
        public string EmittedName { get; set; } = emittedName;
        public bool IsEntryPoint { get; } = isEntryPoint;
        public ImmutableArray<MarkedParam> Parameters { get; set; } = parameters;
        public MarkedReturnKind ReturnKind { get; } = returnKind;
        public ITypeSymbol? ReturnElementType { get; } = returnElementType;
        public ImmutableArray<MarkedTupleField> TupleFields { get; } = tupleFields;
        public HashSet<SyntaxNode> AnyOrderLoops { get; } = [];
        public Dictionary<SyntaxNode, int?> UnrollPragmas { get; } = [];
        public HashSet<StatementSyntax> DirectiveStatements { get; } = [];
        public HashSet<IMethodSymbol> Callees { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<ISymbol> UsedStaticSymbols { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<int> WrittenParamIndices { get; } = [];
        public CudaLoopAnalysisResult? LoopAnalysis { get; set; }
        public Dictionary<SyntaxNode, CudaLoopInfo> LoopsBySyntax { get; } = [];
        public bool HasParallelLoops { get; set; }
        public bool ForceSingleThread { get; set; }
        public bool NeedsCooperativeKernel { get; set; }
        public bool UsesWait { get; set; }
        public bool UsesMinError { get; set; }
        public bool UsesMemoryArena { get; set; }
        public bool UsesListHelper { get; set; }
        public bool UsesError { get; set; }
        public bool UsesNullable { get; set; }
        public bool WritesAnyStatic { get; set; }
        public bool IsInstanceMember { get; set; }
        public MarkedClassPlan? OwnerClass { get; set; }
        public bool IsUnspecializedTemplate { get; set; }
        public string? SpecializationKey { get; set; }
        public ILocalSymbol? ReturnedArrayLocal { get; set; }
        public ExpressionSyntax? ReturnedArrayLengthExpr { get; set; }
        public string RenderedHeader { get; set; } = string.Empty;
        public string RenderedBody { get; set; } = string.Empty;
    }

    private readonly List<MarkedErrorEntry> errors = [];
    private readonly Dictionary<(string Exception, int Line, string Message), int> errorMap = [];

    public CSharpCompilation Compilation { get; } = compilation;
    public CudaTranspilationOptions Options { get; } = options;
    public ImmutableArray<Diagnostic>.Builder Diagnostics { get; } = diagnostics;
    public Dictionary<IMethodSymbol, MarkedMethodPlan> Methods { get; } = new(SymbolEqualityComparer.Default);
    public List<MarkedMethodPlan> EntryPoints { get; } = [];
    public List<INamedTypeSymbol> Structs { get; } = [];
    public HashSet<INamedTypeSymbol> StructSet { get; } = new(SymbolEqualityComparer.Default);
    public Dictionary<INamedTypeSymbol, string> StructNames { get; } = new(SymbolEqualityComparer.Default);
    public Dictionary<ISymbol, MarkedStaticEntry> Statics { get; } = new(SymbolEqualityComparer.Default);
    public HashSet<ISymbol> WrittenStatics { get; } = new(SymbolEqualityComparer.Default);
    public HashSet<ISymbol> LockOnlyObjects { get; } = new(SymbolEqualityComparer.Default);
    public bool UsesError => errors.Count > 0 || Methods.Values.Any(static m => m.UsesError);
    public bool UsesNullable { get; set; }
    public bool UsesMemoryArena { get; set; }
    public bool UsesListHelper { get; set; }
    public bool UsesWait { get; set; }
    public bool UsesMinError { get; set; }
    public bool NeedsCooperativeKernel { get; set; }
    public bool UsesIntHelpers { get; set; }
    public bool UsesFloatToIntHelpers { get; set; }
    public bool UsesFloatCompareHelpers { get; set; }
    public bool UsesNullableEqualsHelper { get; set; }
    public bool UsesScratchAllocHelper { get; set; }
    public bool UsesExactDoubleSum { get; set; }
    public bool UsesExactFloatSum { get; set; }
    public bool UsesCheckedInt32Sum { get; set; }
    public bool UsesCheckedInt64Sum { get; set; }
    public bool UsesInt128Helper { get; set; }
    public bool UsesFloatMinMaxHelpers { get; set; }
    public bool UsesListSearchHelpers { get; set; }
    public Dictionary<INamedTypeSymbol, MarkedClassPlan> ClassPlans { get; } = new(SymbolEqualityComparer.Default);
    public List<MarkedClassPlan> ClassList { get; } = [];
    public Dictionary<IMethodSymbol, MarkedConstructorPlan> ConstructorPlans { get; } = new(SymbolEqualityComparer.Default);
    public Dictionary<IPropertySymbol, MarkedPropertyPlan> PropertyPlans { get; } = new(SymbolEqualityComparer.Default);
    public Dictionary<(IMethodSymbol Method, string Key), MarkedMethodPlan> SpecializedMethods { get; } = [];
    public List<MarkedMethodPlan> EmittedSpecializations { get; } = [];
    public Dictionary<(IMethodSymbol Caller, string? SpecKey, InvocationExpressionSyntax Invocation), MarkedMethodPlan> CallTargets { get; } = [];
    public HashSet<INamedTypeSymbol> RecordEqualityTypes { get; } = new(SymbolEqualityComparer.Default);
    public IReadOnlyList<MarkedErrorEntry> Errors => errors;
    public List<PendingCatch> PendingCatches { get; } = [];

    public string GetStructName(INamedTypeSymbol symbol) =>
        StructNames.TryGetValue(symbol, out var name) ? name : symbol.Name;

    public IEnumerable<MarkedStaticEntry> GetUsedStatics(MarkedMethodPlan method) =>
        method.UsedStaticSymbols
            .OrderBy(static s => s.Name, StringComparer.Ordinal)
            .ThenBy(static s => s.ContainingType?.ToDisplayString() ?? string.Empty, StringComparer.Ordinal)
            .Select(s => Statics[s]);

    public int RegisterError(string exceptionName, int line, string message, string? messageTemplate = null)
    {
        var key = (exceptionName, line, message);
        if (errorMap.TryGetValue(key, out var existing))
            return existing;
        var code = errors.Count + 1;
        errorMap[key] = code;
        errors.Add(new MarkedErrorEntry(code, exceptionName, line, message, messageTemplate));
        return code;
    }

    public bool HasErrors() =>
        Diagnostics.Any(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error);

    public static bool IsNonExactMathMethod(IMethodSymbol method)
    {
        var typeName = method.ContainingType?.ToDisplayString();
        if (typeName is not ("System.Math" or "System.MathF"))
            return false;
        return method.Name is "Acos" or "Acosh" or "Asin" or "Asinh" or "Atan" or "Atan2" or
            "Atanh" or "Cbrt" or "Cos" or "Cosh" or "Exp" or "Log" or "Log10" or "Log2" or
            "Pow" or "Sin" or "Sinh" or "Tan" or "Tanh";
    }

    public static bool IsExactMathMethod(IMethodSymbol method)
    {
        var typeName = method.ContainingType?.ToDisplayString();
        if (typeName is not ("System.Math" or "System.MathF"))
            return false;
        return method.Name is "Sqrt" or "Floor" or "Ceiling" or "FusedMultiplyAdd";
    }

    public static bool IsExactMinMaxMethod(IMethodSymbol method)
    {
        var typeName = method.ContainingType?.ToDisplayString();
        if (typeName is not ("System.Math" or "System.MathF"))
            return false;
        if (method.Name is not ("Min" or "Max") || method.Parameters.Length != 2)
            return false;
        var p0 = method.Parameters[0].Type.SpecialType;
        var p1 = method.Parameters[1].Type.SpecialType;
        if (p0 != p1)
            return false;
        return string.Equals(typeName, "System.MathF", StringComparison.Ordinal)
            ? p0 == SpecialType.System_Single
            : p0 is SpecialType.System_Double or SpecialType.System_Single or SpecialType.System_Int32 or SpecialType.System_Int64;
    }

    public void RefuseMethod(IMethodSymbol method, IMethodSymbol caller, Location location, string reason, string suggestion)
    {
        var callerName = caller.Name;
        var displayName = $"{method.ContainingType?.Name}.{method.Name}";
        if (string.IsNullOrEmpty(method.ContainingType?.Name))
            displayName = method.Name;
        Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            location,
            displayName,
            $"{reason} (called from '{callerName}')",
            suggestion));
    }

    public static string SanitizeIdentifier(string raw)
    {
        var chars = raw.Select(static c => char.IsLetterOrDigit(c) || c == '_' ? c : '_').ToArray();
        var text = new string(chars);
        while (text.Contains("__", StringComparison.Ordinal))
            text = text.Replace("__", "_", StringComparison.Ordinal);
        return text.Trim('_');
    }
}
