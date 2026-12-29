using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.LoopAnalysis;
using Supprocom.CSharp2CUDA.Semantics;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedObjectLayout;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal sealed class MarkedContext(
    CSharpCompilation compilation,
    CudaTranspilationOptions options,
    ImmutableArray<Diagnostic>.Builder diagnostics,
    CudaCompilationAnalysis? compilationAnalysis = null)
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

    internal sealed class HeapFlagSummary(
        bool directMemoryArena,
        bool directError,
        List<MarkedMethodPlan>? calledMethods,
        List<MarkedConstructorPlan>? calledConstructors,
        List<MarkedPropertyPlan>? accessedProperties)
    {
        public bool DirectMemoryArena { get; } = directMemoryArena;
        public bool DirectError { get; } = directError;
        public List<MarkedMethodPlan>? CalledMethods { get; } = calledMethods;
        public List<MarkedConstructorPlan>? CalledConstructors { get; } = calledConstructors;
        public List<MarkedPropertyPlan>? AccessedProperties { get; } = accessedProperties;
    }

    internal readonly record struct MarkedCallArgEdge(
        MarkedMethodPlan Callee,
        int CalleeParamIndex,
        int CallerParamIndex,
        IFieldSymbol? StaticField);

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
    private readonly Dictionary<SyntaxTree, SemanticModel> semanticModels = [];
    private readonly Dictionary<SyntaxTree, TextLineCollection> textLines = [];

    public CSharpCompilation Compilation { get; } = compilation;
    public CudaTranspilationOptions Options { get; } = options;
    public ImmutableArray<Diagnostic>.Builder Diagnostics { get; } = diagnostics;
    public CudaCompilationAnalysis? CompilationAnalysis { get; } = compilationAnalysis;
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
    public HashSet<string> FunctionsHeaders { get; } = new(StringComparer.Ordinal);
    public HashSet<string> FloatFtzHelpers { get; } = new(StringComparer.Ordinal);
    public MarkedLambdaAnalyzer.MarkedLambdaAnalysisResult? LambdaAnalysis { get; set; }
    public MarkedGenericMathSpecializer.GenericMathCatalog? GenericMathCatalog { get; set; }
    public bool UsesStringHelper { get; set; }
    public bool UsesDictionaryHelper { get; set; }
    public bool UsesHalfHelper { get; set; }
    public bool UsesInt128ExtendedHelper { get; set; }
    public bool UsesDecimalHelper { get; set; }
    public bool UsesRandomHelper { get; set; }
    public Dictionary<IMethodSymbol, string> RecursionHelpers { get; } = new(SymbolEqualityComparer.Default);
    public List<string> EmittedExtraHelpers { get; } = [];
    public IReadOnlyList<MarkedErrorEntry> Errors => errors;
    public List<PendingCatch> PendingCatches { get; } = [];
    public Dictionary<SyntaxNode, HeapFlagSummary> HeapFlagSummaries { get; } = [];
    public Dictionary<MarkedMethodPlan, List<MarkedCallArgEdge>> CallArgEdges { get; } = [];
    public HashSet<MarkedMethodPlan> CollectedWrittenParams { get; } = [];
    public MarkedRecursionLowerer.RecursionAnalysisResult? RecursionAnalysis { get; set; }

    public SemanticModel GetSemanticModel(SyntaxTree tree)
    {
        if (CompilationAnalysis is not null)
            return CompilationAnalysis.GetSemanticModel(tree);
        if (!semanticModels.TryGetValue(tree, out var model))
        {
            model = Compilation.GetSemanticModel(tree, ignoreAccessibility: true);
            semanticModels[tree] = model;
        }
        return model;
    }

    public IOperation? GetRootOperation(SyntaxNode body, SemanticModel model)
    {
        if (CompilationAnalysis is not null &&
            CompilationAnalysis.TryGetRootOperation(body, out var prebound))
        {
            return prebound;
        }
        return model.GetOperation(body);
    }

    public int GetLineNumber(SyntaxNode node) =>
        GetLineNumber(node.SyntaxTree, node.SpanStart);

    public int GetLineNumber(Location location) =>
        location.SourceTree is { } tree
            ? GetLineNumber(tree, location.SourceSpan.Start)
            : location.GetLineSpan().StartLinePosition.Line + 1;

    private int GetLineNumber(SyntaxTree tree, int position)
    {
        if (!textLines.TryGetValue(tree, out var lines))
        {
            lines = tree.GetText().Lines;
            textLines[tree] = lines;
        }
        return lines.IndexOf(position) + 1;
    }

    public static bool IsNamespaceSystem(INamespaceSymbol? ns) =>
        ns is { Name: "System", ContainingNamespace.IsGlobalNamespace: true };

    public static bool IsNamespaceSystemCollectionsGeneric(INamespaceSymbol? ns) =>
        ns is
        {
            Name: "Generic",
            ContainingNamespace:
            {
                Name: "Collections",
                ContainingNamespace: { Name: "System", ContainingNamespace.IsGlobalNamespace: true }
            }
        };

    public static bool IsNamespaceSystemNumerics(INamespaceSymbol? ns) =>
        ns is { Name: "Numerics", ContainingNamespace: { Name: "System", ContainingNamespace.IsGlobalNamespace: true } };

    public static bool IsNamespaceSystemThreading(INamespaceSymbol? ns) =>
        ns is { Name: "Threading", ContainingNamespace: { Name: "System", ContainingNamespace.IsGlobalNamespace: true } };

    public static bool IsNamespaceSystemRuntimeIntrinsics(INamespaceSymbol? ns) =>
        ns is
        {
            Name: "Intrinsics",
            ContainingNamespace:
            {
                Name: "Runtime",
                ContainingNamespace: { Name: "System", ContainingNamespace.IsGlobalNamespace: true }
            }
        };

    public static bool IsNamespaceSystemRuntimeInteropServices(INamespaceSymbol? ns) =>
        ns is
        {
            Name: "InteropServices",
            ContainingNamespace:
            {
                Name: "Runtime",
                ContainingNamespace: { Name: "System", ContainingNamespace.IsGlobalNamespace: true }
            }
        };

    public static bool IsExactSystemType(ITypeSymbol? type, string name) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, ContainingType: null, Arity: 0 } named &&
        string.Equals(named.Name, name, StringComparison.Ordinal) &&
        IsNamespaceSystem(named.ContainingNamespace);

    public static bool IsMathOrMathFType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, ContainingType: null, Arity: 0, Name: "Math" or "MathF" } named &&
        IsNamespaceSystem(named.ContainingNamespace);

    public void RecordFunctionsTypeHeaders(ITypeSymbol? type)
    {
        if (type is null)
            return;
        if (type is IPointerTypeSymbol ptr)
        {
            RecordFunctionsTypeHeaders(ptr.PointedAtType);
            return;
        }
        if (type is IArrayTypeSymbol arr)
        {
            RecordFunctionsTypeHeaders(arr.ElementType);
            return;
        }
        if (CudaFunctionsMetadata.TryGetBuiltInTypeName(type, out var cudaName))
            RecordFunctionsHeadersForTypeName(cudaName);
        if (type is INamedTypeSymbol { IsGenericType: true } named)
        {
            foreach (var arg in named.TypeArguments)
                RecordFunctionsTypeHeaders(arg);
        }
    }

    public void RecordFunctionsCallHeaders(IMethodSymbol method, string cudaName)
    {
        RecordPrecisionAndLibraryHeaders(cudaName);
        RecordNamespaceHeaders(cudaName);
        RecordFunctionsTypeHeaders(method.ReturnType);
        foreach (var parameter in method.Parameters)
            RecordFunctionsTypeHeaders(parameter.Type);
    }

    public void RecordFunctionsHeadersForTypeName(string cudaName)
    {
        if (CudaFunctionsMetadata.IsHalfHeaderTypeName(cudaName))
            FunctionsHeaders.Add("<cuda_fp16.h>");
        else if (CudaFunctionsMetadata.IsBFloat16HeaderTypeName(cudaName))
            FunctionsHeaders.Add("<cuda_bf16.h>");
        else if (CudaFunctionsMetadata.IsComplexTypeName(cudaName))
            RecordComplexTypeHeaders(cudaName);
        else if (string.Equals(cudaName, "__float128", StringComparison.Ordinal))
            FunctionsHeaders.Add("<crt/device_fp128_functions.h>");
        else if (string.Equals(cudaName, "__nv_saturation_t", StringComparison.Ordinal) ||
                 cudaName.StartsWith("__nv_fp8", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_fp8.h>");
        else if (cudaName.StartsWith("__nv_fp6", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_fp6.h>");
        else if (cudaName.StartsWith("__nv_fp4", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_fp4.h>");
        else if (cudaName is "__mbarrier_t" or "__mbarrier_token_t")
            FunctionsHeaders.Add("<cuda_awbarrier_primitives.h>");
        else if (IsDriverHeaderName(cudaName))
            FunctionsHeaders.Add("<cuda.h>");
        else
            RecordNamespaceHeaders(cudaName);
    }

    private void RecordComplexTypeHeaders(string cudaName)
    {
        FunctionsHeaders.Add("<cuda/std/complex>");
        if (string.Equals(cudaName, "cuda::std::complex<__half>", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_fp16.h>");
        else if (string.Equals(cudaName, "cuda::std::complex<__nv_bfloat16>", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_bf16.h>");
    }

    private static bool IsDriverHeaderName(string cudaName) =>
        cudaName is
            "CUtensorMap" or "CUtensorMapDataType" or "CUtensorMapFloatOOBfill" or
            "CUtensorMapInterleave" or "CUtensorMapL2promotion" or "CUtensorMapSwizzle" or
            "CUarrayMapInfo" or "CUarraySparseSubresourceType" or
            "CUmemHandleType" or "CUmemOperationType" or "CUresourcetype" or
            "cuTensorMapEncodeTiled" or "cuMemMapArrayAsync" ||
        cudaName.StartsWith("CU_TENSOR_MAP_", StringComparison.Ordinal) ||
        cudaName.StartsWith("CU_ARRAY_", StringComparison.Ordinal) ||
        cudaName.StartsWith("CU_MEM_", StringComparison.Ordinal) ||
        cudaName.StartsWith("CU_RESOURCE_", StringComparison.Ordinal);

    private void RecordPrecisionAndLibraryHeaders(string cudaName)
    {
        if (string.Equals(cudaName, "printf", StringComparison.Ordinal))
            FunctionsHeaders.Add("<stdio.h>");
        else if (string.Equals(cudaName, "assert", StringComparison.Ordinal))
            FunctionsHeaders.Add("<assert.h>");
        if (cudaName.Contains("fp8", StringComparison.Ordinal) ||
            cudaName.Contains("e8m0", StringComparison.Ordinal) ||
            cudaName.Contains("ue5m3", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_fp8.h>");
        if (cudaName.Contains("fp6", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_fp6.h>");
        if (cudaName.Contains("fp4", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_fp4.h>");
        if (cudaName.Contains("bf16", StringComparison.Ordinal) ||
            cudaName.Contains("bfloat16", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_bf16.h>");
        if (cudaName.Contains("half", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_fp16.h>");
        if (cudaName.StartsWith("__pipeline_", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_pipeline.h>");
        if (cudaName.StartsWith("__mbarrier_", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda_awbarrier_primitives.h>");
        if (CudaFunctionsMetadata.IsComplexHeaderFunction(cudaName))
            FunctionsHeaders.Add("<cuComplex.h>");
        if (IsDriverHeaderName(cudaName))
            FunctionsHeaders.Add("<cuda.h>");
        if (cudaName.StartsWith("__nv_fp128_", StringComparison.Ordinal))
            FunctionsHeaders.Add("<crt/device_fp128_functions.h>");
    }

    private void RecordNamespaceHeaders(string cudaName)
    {
        if (cudaName.StartsWith("cooperative_groups::", StringComparison.Ordinal))
            RecordCooperativeGroupsHeaders(cudaName);
        if (cudaName.StartsWith("cuda::barrier", StringComparison.Ordinal) ||
            string.Equals(cudaName, "cuda::aligned_size_t", StringComparison.Ordinal) ||
            string.Equals(cudaName, "cuda::memcpy_async", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::device::barrier_", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::device::experimental::cp_async_bulk_tensor_", StringComparison.Ordinal) ||
            string.Equals(cudaName, "cuda::device::experimental::fence_proxy_async_shared_cta", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda/barrier>");
        if (cudaName.StartsWith("cuda::pipeline", StringComparison.Ordinal) ||
            string.Equals(cudaName, "cuda::make_pipeline", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda/pipeline>");
        if (cudaName is "cuda::binary_semaphore" or "cuda::counting_semaphore")
            FunctionsHeaders.Add("<cuda/semaphore>");
        if (cudaName.StartsWith("cuda::ptx::", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda/ptx>");
        if (cudaName.StartsWith("cuda::device::warp_", StringComparison.Ordinal) ||
            string.Equals(cudaName, "cuda::device::lane_mask", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda/warp>");
        if (string.Equals(cudaName, "cuda::atomic_thread_fence", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::thread_scope", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::std::memory_order", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda/atomic>");
        RecordStdAndMemoryHeaders(cudaName);
    }

    private void RecordStdAndMemoryHeaders(string cudaName)
    {
        if (cudaName.StartsWith("cuda::std::bit", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda/std/bit>");
        else if (string.Equals(cudaName, "cuda::std::assume_aligned", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda/std/memory>");
        else if (string.Equals(cudaName, "cuda::std::terminate", StringComparison.Ordinal))
            FunctionsHeaders.Add("<cuda/std/exception>");
        else if (CudaFunctionsMetadata.IsStdComplexFunction(cudaName))
            FunctionsHeaders.Add("<cuda/std/complex>");
        if (cudaName.StartsWith("cuda::memory", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::device::address_space", StringComparison.Ordinal) ||
            cudaName is "cuda::device::is_address_from" or "cuda::device::is_object_from")
            FunctionsHeaders.Add("<cuda/memory>");
        if (cudaName is "cuda::arch_traits" or "cuda::device::current_arch_traits")
            FunctionsHeaders.Add("<cuda/devices>");
        if (cudaName.StartsWith("cuda::tiles::", StringComparison.Ordinal))
            FunctionsHeaders.Add("\"cuda_tile.h\"");
        if (cudaName.StartsWith("nvcuda::wmma::", StringComparison.Ordinal))
            FunctionsHeaders.Add("<mma.h>");
    }

    private void RecordCooperativeGroupsHeaders(string cudaName)
    {
        FunctionsHeaders.Add("<cooperative_groups.h>");
        if (cudaName is
            "cooperative_groups::reduce" or
            "cooperative_groups::reduce_store_async" or
            "cooperative_groups::reduce_update_async" or
            "cooperative_groups::plus" or
            "cooperative_groups::less" or
            "cooperative_groups::greater" or
            "cooperative_groups::bit_and" or
            "cooperative_groups::bit_or" or
            "cooperative_groups::bit_xor")
        {
            FunctionsHeaders.Add("<cooperative_groups/reduce.h>");
        }
        else if (cudaName is
            "cooperative_groups::inclusive_scan" or
            "cooperative_groups::exclusive_scan" or
            "cooperative_groups::inclusive_scan_update" or
            "cooperative_groups::exclusive_scan_update")
        {
            FunctionsHeaders.Add("<cooperative_groups/scan.h>");
        }
        else if (cudaName is
            "cooperative_groups::memcpy_async" or
            "cooperative_groups::wait" or
            "cooperative_groups::wait_prior")
        {
            FunctionsHeaders.Add("<cooperative_groups/memcpy_async.h>");
        }
    }

    public string GetStructName(INamedTypeSymbol symbol) =>
        StructNames.TryGetValue(symbol, out var name) ? name : symbol.Name;

    public IEnumerable<MarkedStaticEntry> GetUsedStatics(MarkedMethodPlan method) =>
        method.UsedStaticSymbols.Count == 0
            ? []
            : method.UsedStaticSymbols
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
        if (!IsMathOrMathFType(method.ContainingType))
            return false;
        return method.Name is "Acos" or "Acosh" or "Asin" or "Asinh" or "Atan" or "Atan2" or
            "Atanh" or "Cbrt" or "Cos" or "Cosh" or "Exp" or "Log" or "Log10" or "Log2" or
            "Pow" or "Sin" or "Sinh" or "Tan" or "Tanh";
    }

    public static bool IsExactMathMethod(IMethodSymbol method)
    {
        if (!IsMathOrMathFType(method.ContainingType))
            return false;
        return method.Name is "Sqrt" or "Floor" or "Ceiling" or "FusedMultiplyAdd";
    }

    public static bool IsExactMinMaxMethod(IMethodSymbol method)
    {
        if (method.ContainingType is not { } owner || !IsMathOrMathFType(owner))
            return false;
        if (method.Name is not ("Min" or "Max") || method.Parameters.Length != 2)
            return false;
        var p0 = method.Parameters[0].Type.SpecialType;
        var p1 = method.Parameters[1].Type.SpecialType;
        if (p0 != p1)
            return false;
        return string.Equals(owner.Name, "MathF", StringComparison.Ordinal)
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
