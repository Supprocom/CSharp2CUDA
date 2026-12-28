using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Semantics;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedObjectLayout;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal sealed partial class CudaMarkedMethodEmitter(MarkedContext context)
{
    private const string FloatingPointConfigurationGuard = """
        #if defined(__CUDACC_RTC__) || defined(__CUDACC__)
        #if __USE_FAST_MATH__ || !__CUDA_PREC_DIV || !__CUDA_PREC_SQRT || __CUDA_FTZ
        #error "CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false"
        #endif
        #endif
        """;

    private readonly StringBuilder builder = new();
    private readonly string nl = "\n";
    private readonly MarkedStringHelpers.StringLiteralPool stringLiteralPool = new();
    private MarkedStringHelpers.StringHelperKind usedStringHelpers;
    private bool usesComplexHelper;
    private bool usesBigIntegerHelper;
    private bool usesVectorHelper;
    private bool usesLinqCheckedArithHelpers;
    private bool usesRecursionStackHelper;
    private bool usesRecursionDivHelpers;
    private MarkedRecursionLowerer.RecursionAnalysisResult? recursionAnalysis;
    private readonly List<string> recursionFrameDefs = [];
    private readonly List<string> recursionDispatcherDefs = [];

    public string Emit()
    {
        if (context.LambdaAnalysis is { } preLambda)
            SetLambdaAnalysis(preLambda);
        PrepareRecursionLowering();
        RenderAllMethods();
        ResolveCatchPlaceholders();

        var recordEqHelpers = BuildRecordEqualityHelpers();
        var objectDefs = BuildObjectMemberDefinitions();
        var (lambdaProtos, lambdaDefs) = BuildLambdaSections();
        var monomorphizedDefs = RenderMonomorphizedGenericMethods();

        EmitHelpers();
        EmitAllUserTypes();
        EmitInterfaceDeclarationsIfNeeded();
        EmitRecursionFrameStructs();
        if (recordEqHelpers.Length > 0)
            builder.Append(recordEqHelpers);
        EmitLiteralStatics();
        EmitObjectMemberPrototypes();
        EmitPrototypes();
        if (lambdaProtos.Length > 0)
            builder.Append(lambdaProtos);
        EmitMonomorphizedPrototypesIfNeeded();
        EmitRecursionDispatchers();
        if (objectDefs.Length > 0)
            builder.Append(objectDefs);
        if (lambdaDefs.Length > 0)
            builder.Append(lambdaDefs);
        EmitMonomorphizedDefinitions(monomorphizedDefs);
        EmitDefinitions();
        return builder.ToString().TrimEnd('\r', '\n');
    }

    private void EmitHelpers()
    {
        if (context.UsesWait)
            builder.Append("#include <cooperative_groups.h>").Append(nl).Append(nl);
        EmitFunctionsHeaders();
        if (context.Options.RequireExactMathOptions)
            builder.Append(NormalizeNewLines(FloatingPointConfigurationGuard)).Append(nl).Append(nl);
        EmitFloatFtzHelpers();
        builder.Append("static __device__ __forceinline__ long long csharp2cuda_thread() { return (long long)blockIdx.x * blockDim.x + threadIdx.x; }").Append(nl);
        builder.Append("static __device__ __forceinline__ long long csharp2cuda_threads() { return (long long)gridDim.x * blockDim.x; }").Append(nl).Append(nl);
        EmitCoreRuntimeHelpers();
        EmitExactSumAndFloatHelpers();
        EmitExtendedFeatureHelpers();
    }

    private void EmitFloatFtzHelpers()
    {
        if (context.FloatFtzHelpers.Count == 0)
            return;
        var ftzHelpers = CudaFloatFtzMetadata.EmitHelpers(context.FloatFtzHelpers);
        if (ftzHelpers.Length > 0)
            builder.Append(NormalizeNewLines(ftzHelpers)).Append(nl).Append(nl);
    }

    private void EmitCoreRuntimeHelpers()
    {
        if (context.UsesWait)
            builder.Append(NormalizeNewLines(MarkedHelpers.WaitHelper)).Append(nl).Append(nl);
        if (context.UsesError || NeedsErrorStructForExtendedHelpers())
        {
            builder.Append(context.UsesMinError
                ? "struct csharp2cuda_error { int code; long long step; long long value0; long long value1; unsigned long long min_step_key; int has_min_step; };"
                : "struct csharp2cuda_error { int code; long long step; long long value0; long long value1; };")
                .Append(nl);
            builder.Append("static __device__ __forceinline__ void csharp2cuda_throw(csharp2cuda_error* error, int code, long long step = 0, long long value0 = 0, long long value1 = 0) { if (error != nullptr && error->code == 0) { error->code = code; error->step = step; error->value0 = value0; error->value1 = value1; } }").Append(nl).Append(nl);
        }
        if (context.UsesMinError)
            builder.Append(NormalizeNewLines(MarkedHelpers.MinErrorHelper)).Append(nl).Append(nl);
        if (NeedsMemoryArenaHelper())
            builder.Append(NormalizeNewLines(MarkedHelpers.MemoryArenaHelpers)).Append(nl).Append(nl);
        if (context.UsesListHelper)
            builder.Append(NormalizeNewLines(MarkedHelpers.ListHelpers)).Append(nl).Append(nl);
        if (context.UsesListSearchHelpers)
            builder.Append(NormalizeNewLines(MarkedHelpers.ListSearchHelpers)).Append(nl).Append(nl);
        if (context.UsesNullable)
            builder.Append("template <typename T> struct csharp2cuda_nullable { bool has_value; T value; };").Append(nl).Append(nl);
        if (context.UsesNullableEqualsHelper)
            builder.Append(NormalizeNewLines(MarkedHelpers.NullableEqualsHelper)).Append(nl).Append(nl);
        if (NeedsIntHelpers())
            builder.Append(NormalizeNewLines(MarkedHelpers.IntHelpers)).Append(nl).Append(nl);
    }

    private bool NeedsErrorStructForExtendedHelpers() =>
        context.UsesMemoryArena ||
        context.UsesStringHelper ||
        context.UsesDictionaryHelper ||
        context.UsesDecimalHelper ||
        context.UsesInt128ExtendedHelper ||
        context.UsesRandomHelper ||
        context.RecursionHelpers.Count > 0 ||
        usesRecursionStackHelper ||
        usesRecursionDivHelpers ||
        usesLinqCheckedArithHelpers ||
        usesBigIntegerHelper ||
        usesVectorHelper;

    private bool NeedsMemoryArenaHelper() =>
        context.UsesMemoryArena ||
        context.UsesDictionaryHelper ||
        context.RecursionHelpers.Count > 0 ||
        usesRecursionStackHelper ||
        usesBigIntegerHelper ||
        (context.UsesStringHelper &&
         (usedStringHelpers == MarkedStringHelpers.StringHelperKind.None ||
          (usedStringHelpers & (MarkedStringHelpers.StringHelperKind.Substring | MarkedStringHelpers.StringHelperKind.Concat)) != MarkedStringHelpers.StringHelperKind.None));

    private bool NeedsIntHelpers() =>
        context.UsesIntHelpers ||
        context.UsesFloatToIntHelpers ||
        context.UsesInt128Helper ||
        context.UsesInt128ExtendedHelper ||
        context.UsesRandomHelper ||
        context.UsesDecimalHelper;

    private void EmitExactSumAndFloatHelpers()
    {
        if (context.UsesInt128Helper || context.UsesInt128ExtendedHelper)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.Int128Helper)).Append(nl).Append(nl);
        if (context.UsesInt128ExtendedHelper)
            builder.Append(NormalizeNewLines(MarkedNumericTypes.Int128ExtendedHelper)).Append(nl).Append(nl);
        if (context.UsesScratchAllocHelper)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.ScratchAllocHelper)).Append(nl).Append(nl);
        if (context.UsesExactDoubleSum)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.ExactDoubleSumHelper)).Append(nl).Append(nl);
        if (context.UsesExactFloatSum)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.ExactFloatSumHelper)).Append(nl).Append(nl);
        if (context.UsesCheckedInt32Sum)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.CheckedInt32SumHelper)).Append(nl).Append(nl);
        if (context.UsesCheckedInt64Sum)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.CheckedInt64SumHelper)).Append(nl).Append(nl);
        if (context.UsesFloatMinMaxHelpers)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.FloatMinMaxHelpers)).Append(nl).Append(nl);
        if (context.UsesFloatToIntHelpers)
            builder.Append(NormalizeNewLines(MarkedHelpers.FloatToIntHelpers)).Append(nl).Append(nl);
        if (context.UsesFloatCompareHelpers)
            builder.Append(NormalizeNewLines(MarkedHelpers.FloatCompareHelpers)).Append(nl).Append(nl);
    }

    private void EmitExtendedFeatureHelpers()
    {
        EmitStringAndDictionaryHelpers();
        EmitExtendedNumericAndRandomHelpers();
        EmitLinqAndRecursionHelpers();
        EmitExtraHelpersList();
    }

    private void EmitStringAndDictionaryHelpers()
    {
        var emitString = context.UsesStringHelper || stringLiteralPool.Entries.Count > 0;
        if (emitString)
        {
            var flags = usedStringHelpers == MarkedStringHelpers.StringHelperKind.None
                ? MarkedStringHelpers.StringHelperKind.All
                : usedStringHelpers;
            var strCode = MarkedStringHelpers.EmitRequestedHelpers(flags, nl);
            if (strCode.Length > 0)
                builder.Append(strCode).Append(nl);
            if (stringLiteralPool.Entries.Count > 0)
                builder.Append(stringLiteralPool.EmitDeclarations(nl)).Append(nl);
        }
        if (context.UsesDictionaryHelper)
        {
            var dictCode = MarkedDictionaryHelpers.EmitRequestedHelpers(includeDictionary: true, includeHashSet: true, nl);
            if (dictCode.Length > 0)
                builder.Append(dictCode).Append(nl).Append(nl);
            if (emitString)
                EmitDictionaryStringKeyTrait();
        }
    }

    private void EmitDictionaryStringKeyTrait()
    {
        builder.Append("template <>").Append(nl)
            .Append("struct csharp2cuda_key_traits<csharp2cuda_string>").Append(nl)
            .Append('{').Append(nl)
            .Append("    static __device__ __forceinline__ unsigned int hash(csharp2cuda_string key) { return csharp2cuda_hash_utf16_fixed_seed(key.data, key.length); }").Append(nl)
            .Append("    static __device__ __forceinline__ bool equals(csharp2cuda_string a, csharp2cuda_string b)").Append(nl)
            .Append("    {").Append(nl)
            .Append("        if (a.length != b.length) return false;").Append(nl)
            .Append("        if (a.data == b.data) return true;").Append(nl)
            .Append("        if (a.data == nullptr || b.data == nullptr) return a.length == 0;").Append(nl)
            .Append("        for (int i = 0; i < a.length; i++) { if (a.data[i] != b.data[i]) return false; }").Append(nl)
            .Append("        return true;").Append(nl)
            .Append("    }").Append(nl)
            .Append("};").Append(nl).Append(nl);
    }

    private void EmitExtendedNumericAndRandomHelpers()
    {
        if (context.UsesHalfHelper)
            builder.Append(NormalizeNewLines(MarkedNumericTypes.HalfHelper)).Append(nl).Append(nl);
        if (context.UsesDecimalHelper)
            builder.Append(NormalizeNewLines(MarkedNumericTypes.DecimalHelper)).Append(nl).Append(nl);
        if (usesComplexHelper)
            builder.Append(NormalizeNewLines(MarkedNumericTypes.ComplexHelper)).Append(nl).Append(nl);
        if (usesBigIntegerHelper)
            builder.Append(NormalizeNewLines(MarkedNumericTypes.BigIntegerHelper)).Append(nl).Append(nl);
        if (usesVectorHelper)
            builder.Append(NormalizeNewLines(MarkedNumericTypes.VectorHelper)).Append(nl).Append(nl);
        if (context.UsesRandomHelper)
            builder.Append(NormalizeNewLines(MarkedRandomHelper.RandomHelper)).Append(nl).Append(nl);
    }

    private void EmitLinqAndRecursionHelpers()
    {
        if (usesLinqCheckedArithHelpers)
            builder.Append(NormalizeNewLines(MarkedLinqLowerer.CheckedArithHelpers)).Append(nl).Append(nl);
        if (usesRecursionStackHelper || context.RecursionHelpers.Count > 0)
            builder.Append(NormalizeNewLines(MarkedRecursionLowerer.StackHelper)).Append(nl).Append(nl);
        if (usesRecursionDivHelpers)
            builder.Append(NormalizeNewLines(MarkedRecursionLowerer.DivHelpers)).Append(nl).Append(nl);
    }

    private void EmitExtraHelpersList()
    {
        if (context.EmittedExtraHelpers.Count == 0)
            return;
        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (var i = 0; i < context.EmittedExtraHelpers.Count; i++)
        {
            var helper = context.EmittedExtraHelpers[i];
            if (!string.IsNullOrWhiteSpace(helper) && seen.Add(helper))
                builder.Append(NormalizeNewLines(helper)).Append(nl).Append(nl);
        }
    }

    private string NormalizeNewLines(string text) => text.Replace("\r\n", "\n", StringComparison.Ordinal).Replace("\n", nl, StringComparison.Ordinal);

    private void EmitLiteralStatics()
    {
        foreach (var entry in context.Statics.Values.Where(static s => s.Kind == MarkedStaticKind.LiteralDeviceConst))
        {
            builder.Append("__device__ const ")
                .Append(FormatType(entry.ElementType))
                .Append(' ')
                .Append(entry.CudaName)
                .Append('[')
                .Append(entry.Length)
                .Append("] = { ")
                .Append(string.Join(", ", entry.LiteralValues))
                .Append(" };")
                .Append(nl)
                .Append(nl);
        }
    }

    private bool ShouldSkipStandaloneMethod(MarkedMethodPlan method)
    {
        if (method.IsUnspecializedTemplate)
            return true;
        if (!method.IsEntryPoint && MarkedYieldInliner.IsYieldIteratorMethod(method.Syntax))
            return true;
        var activeLambdas = lambdaAnalysis ?? context.LambdaAnalysis;
        return activeLambdas is not null && activeLambdas.UnspecializedDelegateTemplates.Contains(method.Symbol);
    }

    private void EmitPrototypes()
    {
        var emitted = false;
        foreach (var method in context.Methods.Values)
        {
            if (method.IsEntryPoint || ShouldSkipStandaloneMethod(method))
                continue;
            builder.Append("__device__ ").Append(FormatReturnType(method)).Append(' ').Append(method.EmittedName).Append('(').Append(FormatParams(method)).Append(");").Append(nl);
            emitted = true;
        }
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
        {
            var spec = context.EmittedSpecializations[i];
            builder.Append("__device__ ").Append(FormatReturnType(spec)).Append(' ').Append(spec.EmittedName).Append('(').Append(FormatParams(spec)).Append(");").Append(nl);
            emitted = true;
        }
        if (emitted)
            builder.Append(nl);
    }

    private void EmitDefinitions()
    {
        foreach (var method in context.Methods.Values)
        {
            if (method.IsEntryPoint || ShouldSkipStandaloneMethod(method))
                continue;
            builder.Append("__device__ ").Append(FormatReturnType(method)).Append(' ').Append(method.EmittedName).Append('(').Append(FormatParams(method)).Append(')').Append(nl);
            builder.Append('{').Append(nl).Append(method.RenderedBody).Append('}').Append(nl).Append(nl);
        }
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
        {
            var spec = context.EmittedSpecializations[i];
            builder.Append("__device__ ").Append(FormatReturnType(spec)).Append(' ').Append(spec.EmittedName).Append('(').Append(FormatParams(spec)).Append(')').Append(nl);
            builder.Append('{').Append(nl).Append(spec.RenderedBody).Append('}').Append(nl).Append(nl);
        }
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(context.EntryPoints))
        {
            builder.Append(BuildKernelHeader(entry));
            builder.Append("extern \"C\" __global__ void ").Append(entry.EmittedName).Append('(').Append(FormatParams(entry)).Append(')').Append(nl);
            builder.Append('{').Append(nl);
            if (!entry.HasParallelLoops && !entry.NeedsCooperativeKernel)
                builder.Append("    if (csharp2cuda_thread() != 0) return;").Append(nl);
            if (entry.UsesMemoryArena)
            {
                builder.Append("    unsigned long long* c2c_mem_used = (memory != nullptr && memory_length >= 16) ? (unsigned long long*)memory : nullptr;").Append(nl);
                builder.Append("    if (csharp2cuda_thread() == 0 && c2c_mem_used != nullptr) *c2c_mem_used = 16ull;").Append(nl);
                if (entry.NeedsCooperativeKernel)
                    builder.Append("    csharp2cuda_wait();").Append(nl);
            }
            builder.Append(entry.RenderedBody);
            builder.Append('}').Append(nl).Append(nl);
        }
    }

    private string BuildKernelHeader(MarkedMethodPlan method)
    {
        var sb = new StringBuilder();
        var span = method.Syntax.GetLocation().GetLineSpan();
        var file = Path.GetFileName(span.Path);
        if (string.IsNullOrEmpty(file))
            file = "input.cs";
        var line = span.StartLinePosition.Line + 1;
        sb.Append("// ").Append(method.Symbol.Name).Append(", ").Append(file).Append(" line ").Append(line).Append(nl);
        var execMode = method.NeedsCooperativeKernel
            ? "runs on all threads; needs a cooperative launch"
            : method.HasParallelLoops
                ? "runs on all threads"
                : "runs on one thread";
        sb.Append("//   execution: ").Append(execMode).Append(nl);
        if (method.UsesMemoryArena)
            sb.Append("//   memory: device memory for arrays, lists and sums; the first 16 bytes are used by the kernel").Append(nl);
        foreach (var s in context.GetUsedStatics(method).Where(static x => x.Kind != MarkedStaticKind.LiteralDeviceConst))
            sb.Append("//   ").Append(s.CudaName).Append(": contents of ").Append(s.SourceDisplay).Append(nl);
        var errorClause = method.UsesError ? ", valid if error stays zero" : string.Empty;
        if (method.ReturnKind == MarkedReturnKind.Sequence)
        {
            sb.Append("//   result: room for returned elements").Append(errorClause).Append(nl);
            sb.Append("//   result_count: the length of C#'s array or list").Append(nl);
        }
        else if (method.ReturnKind == MarkedReturnKind.Scalar)
        {
            sb.Append("//   result: returned value").Append(errorClause).Append(nl);
        }
        else if (method.ReturnKind == MarkedReturnKind.Tuple)
        {
            sb.Append("//   result: tuple fields ").Append(string.Join(", ", method.TupleFields.Select(static f => "result_" + f.Name))).Append(errorClause).Append(nl);
        }
        if (method.UsesError)
        {
            sb.Append(method.UsesMinError
                ? "//   error: starts at zero (including min_step_key and has_min_step)"
                : "//   error: starts at zero");
            foreach (var err in context.Errors)
            {
                sb.Append(". ").Append(err.Code).Append(" = ").Append(err.ExceptionName).Append(", line ").Append(err.Line);
                if (err.MessageTemplate is not null)
                    sb.Append(", \"").Append(err.MessageTemplate).Append('"');
            }
            sb.Append(nl);
        }
        return sb.ToString();
    }

    private string FormatReturnType(MarkedMethodPlan method) =>
        method.IsEntryPoint ? "void" : FormatType(method.Symbol.ReturnType);

    private string FormatParams(MarkedMethodPlan method) =>
        string.Join(", ", BuildParameterList(method).Select(static p => $"{p.Type} {p.Name}"));

    private List<(string Type, string Name)> BuildParameterList(MarkedMethodPlan method)
    {
        var list = new List<(string, string)>();
        if (method.IsInstanceMember && method.OwnerClass is { } owner)
            list.Add(($"{owner.CudaName}*", "c2c_this"));
        foreach (var param in method.Parameters)
            AddParamSignatureForMethod(param, method.IsEntryPoint, list);
        foreach (var s in context.GetUsedStatics(method))
        {
            if (s.Kind == MarkedStaticKind.ComputedParameter)
            {
                list.Add((s.IsArray ? $"const {FormatType(s.ElementType)}*" : $"const {FormatType(s.ElementType)}", s.CudaName));
                if (s.IsArray)
                    list.Add(("int", s.CudaName + "_length"));
            }
            else if (s.Kind == MarkedStaticKind.WrittenParameter)
            {
                list.Add(($"{FormatType(s.ElementType)}*", s.CudaName));
                if (s.IsArray)
                    list.Add(("int", s.CudaName + "_length"));
            }
        }
        if (method.IsEntryPoint)
            AddReturnParameters(method, list);
        if (method.UsesMemoryArena)
        {
            list.Add(("char*", "memory"));
            list.Add(("long long", "memory_length"));
            if (!method.IsEntryPoint)
                list.Add(("unsigned long long*", "memory_used"));
        }
        if (method.UsesError)
            list.Add(("csharp2cuda_error*", "error"));
        return list;
    }

    private void AddReturnParameters(MarkedMethodPlan method, List<(string, string)> list)
    {
        switch (method.ReturnKind)
        {
            case MarkedReturnKind.Scalar:
                list.Add(($"{FormatType(method.ReturnElementType!)}*", "result"));
                break;
            case MarkedReturnKind.Sequence:
                list.Add(($"{FormatType(method.ReturnElementType!)}*", "result"));
                list.Add(("int", "result_length"));
                list.Add(("int*", "result_count"));
                break;
            case MarkedReturnKind.Tuple:
                foreach (var field in method.TupleFields)
                    list.Add(($"{FormatType(field.Type)}*", "result_" + field.Name));
                break;
        }
    }

    private void AddParamSignatureForMethod(MarkedParam param, bool isEntryPoint, List<(string, string)> list)
    {
        if (isEntryPoint && param.Kind == MarkedParamKind.Scalar && MarkedStringHelpers.IsStringType(param.ElementType))
        {
            context.UsesStringHelper = true;
            foreach (var strParam in MarkedStringHelpers.GetKernelStringParameters(param.Name))
                list.Add(strParam);
            return;
        }
        AddParamSignature(param, list);
    }

    private void AddParamSignature(MarkedParam param, List<(string, string)> list)
    {
        var elem = FormatType(param.ElementType);
        switch (param.Kind)
        {
            case MarkedParamKind.ReadOnlySequence:
                list.Add(($"const {elem}*", param.Name));
                list.Add(("int", param.Name + "_length"));
                break;
            case MarkedParamKind.WritableSequence:
                list.Add(($"{elem}*", param.Name));
                list.Add(("int", param.Name + "_length"));
                break;
            case MarkedParamKind.WritableList:
                list.Add(($"{elem}*", param.Name));
                list.Add(("int", param.Name + "_length"));
                list.Add(("int*", param.Name + "_count"));
                break;
            case MarkedParamKind.Array2D:
                var prefix = param.IsReadOnly ? "const " : string.Empty;
                list.Add(($"{prefix}{elem}*", param.Name));
                list.Add(("int", param.Name + "_rows"));
                list.Add(("int", param.Name + "_columns"));
                break;
            case MarkedParamKind.RefOrOutScalar:
                list.Add(($"{elem}*", param.Name));
                break;
            case MarkedParamKind.LocalListRef:
                list.Add(($"csharp2cuda_list<{FormatType(((INamedTypeSymbol)param.Symbol.Type).TypeArguments[0])}>*", param.Name));
                break;
            case MarkedParamKind.HeapObject:
            case MarkedParamKind.ValueObjectRef:
                list.Add(($"{elem}*", param.Name));
                break;
            default:
                list.Add((elem, param.Name));
                break;
        }
    }

    internal string FormatType(ITypeSymbol type)
    {
        if (CudaMarkedMethodTranspiler.IsNullableType(type) &&
            type is INamedTypeSymbol { TypeArguments.Length: 1 } nullable)
        {
            context.UsesNullable = true;
            return $"csharp2cuda_nullable<{FormatType(nullable.TypeArguments[0])}>";
        }
        if (CudaMarkedMethodTranspiler.IsListType(type) &&
            type is INamedTypeSymbol { TypeArguments.Length: 1 } listType)
        {
            context.UsesListHelper = true;
            return $"csharp2cuda_list<{FormatType(listType.TypeArguments[0])}>";
        }
        if (TryFormatExtendedType(type, out var extendedType))
            return extendedType;
        if (type is IArrayTypeSymbol { Rank: 1 } arrType)
            return $"{FormatType(arrType.ElementType)}*";
        if (type is IArrayTypeSymbol { Rank: 2 } arr2DType)
            return $"{FormatType(arr2DType.ElementType)}*";
        if (TryFormatFunctionsType(type, out var funcType))
            return funcType;
        if (type is INamedTypeSymbol clsNamed && context.ClassPlans.TryGetValue(clsNamed, out var clsPlan))
            return clsPlan.NeedsHeap ? $"{clsPlan.CudaName}*" : clsPlan.CudaName;
        if (type is INamedTypeSymbol named && context.StructNames.TryGetValue(named, out var structName))
            return structName;
        return FormatPrimitiveSpecialType(type);
    }

    private bool TryFormatExtendedType(ITypeSymbol type, out string cudaType)
    {
        if (MarkedStringHelpers.IsStringType(type))
        {
            context.UsesStringHelper = true;
            cudaType = "csharp2cuda_string";
            return true;
        }
        if (IsDictionaryType(type, out var keyType, out var valType))
        {
            context.UsesDictionaryHelper = true;
            cudaType = $"csharp2cuda_dict<{FormatType(keyType)}, {FormatType(valType)}>";
            return true;
        }
        if (IsHashSetType(type, out var setElemType))
        {
            context.UsesDictionaryHelper = true;
            cudaType = $"csharp2cuda_hashset<{FormatType(setElemType)}>";
            return true;
        }
        if (IsKeyValuePairType(type, out var kvKeyType, out var kvValType))
        {
            context.UsesDictionaryHelper = true;
            cudaType = $"csharp2cuda_dict_entry<{FormatType(kvKeyType)}, {FormatType(kvValType)}>";
            return true;
        }
        if (MarkedRandomHelper.IsRandomType(type))
        {
            context.UsesRandomHelper = true;
            cudaType = MarkedRandomHelper.CudaRandomTypeName;
            return true;
        }
        var numKind = MarkedNumericTypes.ClassifyType(type);
        if (numKind != MarkedNumericTypes.NumericTypeKind.None &&
            MarkedNumericTypes.TryFormatCudaType(type, FormatType, out cudaType))
        {
            RecordExtendedNumericHelper(numKind);
            return true;
        }
        if (MarkedGenericMathSpecializer.IsUserInterface(type) && type is INamedTypeSymbol iface)
        {
            var plan = MarkedGenericMathSpecializer.RegisterUserInterface(iface, context);
            cudaType = $"{plan.CudaHandleName}*";
            return true;
        }
        cudaType = string.Empty;
        return false;
    }

    private static string FormatPrimitiveSpecialType(ITypeSymbol type) =>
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
            _ => type.Name
        };

    private void RenderMethod(MarkedMethodPlan method)
    {
        if (recursionAnalysis is not null && recursionAnalysis.IsRecursive(method.Symbol))
        {
            RenderRecursiveMethod(method);
            return;
        }
        var body = new StringBuilder();
        var state = new EmitState(method, body, BuildReservedNames(method));
        if (method.IsEntryPoint)
            BindEntryPointStringParameters(method, state);
        if (method.Syntax.Body is { } block)
        {
            EmitStatements(block.Statements, state, "    ");
        }
        else if (method.Syntax.ExpressionBody?.Expression is { } expr)
        {
            EmitMethodExpressionBody(method, expr, state);
        }
        method.RenderedBody = body.ToString();
    }

    private void EmitMethodExpressionBody(MarkedMethodPlan method, ExpressionSyntax expr, EmitState state)
    {
        if (method.IsEntryPoint && method.ReturnKind == MarkedReturnKind.Sequence)
        {
            var retSym = method.Model.GetSymbolInfo(expr).Symbol;
            if (method.ReturnedArrayLocal is { } arrLocal && SymbolEqualityComparer.Default.Equals(retSym, arrLocal))
            {
                EmitReturnJump(state, "    ");
                return;
            }
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                expr.GetLocation(),
                method.Symbol.Name,
                "only the array created for 'result' can be returned",
                "Allocate the returned array with 'var output = new T[n];' and return 'output'"));
            return;
        }
        var pre = new List<string>();
        var rendered = LowerExpression(expr, state, pre);
        EmitPre(pre, state, "    ");
        EmitReturnValue(rendered, method, state, "    ");
    }

    private void BindEntryPointStringParameters(MarkedMethodPlan method, EmitState state)
    {
        foreach (var param in method.Parameters)
        {
            if (param.Kind != MarkedParamKind.Scalar || !MarkedStringHelpers.IsStringType(param.ElementType))
                continue;
            context.UsesStringHelper = true;
            var aliasName = param.Name + "_str";
            state.Aliases[param.Symbol] = aliasName;
            state.Body.Append("    ").Append(MarkedStringHelpers.FormatKernelStringBinding(param.Name, aliasName)).Append(nl);
        }
    }

    private HashSet<string> BuildReservedNames(MarkedMethodPlan method)
    {
        var reserved = new HashSet<string>(StringComparer.Ordinal)
        {
            "result", "result_length", "result_count", "error"
        };
        foreach (var field in method.TupleFields)
            reserved.Add("result_" + field.Name);
        foreach (var p in method.Parameters)
        {
            reserved.Add(p.Name);
            reserved.Add(p.Name + "_length");
            reserved.Add(p.Name + "_count");
            reserved.Add(p.Name + "_rows");
            reserved.Add(p.Name + "_columns");
            if (method.IsEntryPoint && MarkedStringHelpers.IsStringType(p.ElementType))
                reserved.Add(p.Name + "_str");
        }
        foreach (var s in context.GetUsedStatics(method))
        {
            reserved.Add(s.CudaName);
            reserved.Add(s.CudaName + "_length");
        }
        return reserved;
    }

    private void EmitStatements(SyntaxList<StatementSyntax> statements, EmitState state, string indent)
    {
        foreach (var statement in statements)
            EmitStatement(statement, state, indent);
    }

    private void EmitBlock(BlockSyntax block, EmitState state, string indent)
    {
        var oomSlot = new BlockOomSlot();
        state.BlockOomFrames.Push(oomSlot);
        state.Body.Append(indent).Append('{').Append(nl);
        EmitStatements(block.Statements, state, indent + "    ");
        state.BlockOomFrames.Pop();
        for (var k = 0; k < oomSlot.OpenElseBraces; k++)
            state.Body.Append(indent).Append("    ").Append('}').Append(nl);
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitStatement(StatementSyntax statement, EmitState state, string indent)
    {
        if (state.Method.DirectiveStatements.Contains(statement))
            return;
        var pre = new List<string>();
        switch (statement)
        {
            case BlockSyntax block:
                EmitBlock(block, state, indent);
                break;
            case LockStatementSyntax lockStmt:
                state.Body.Append(indent).Append("/* lock elided: single-thread marked method */").Append(nl);
                EmitStatement(lockStmt.Statement, state, indent);
                break;
            case CheckedStatementSyntax checkedStmt when checkedStmt.IsKind(SyntaxKind.UncheckedStatement) || IsAllowedCheckedSumStatement(checkedStmt, state.Method.Model):
                EmitStatement(checkedStmt.Block, state, indent);
                break;
            case LocalDeclarationStatementSyntax localDecl:
                EmitLocalDeclaration(localDecl, state, indent, pre);
                break;
            case ExpressionStatementSyntax exprStmt:
                EmitExpressionStatement(exprStmt.Expression, state, indent, pre);
                break;
            case IfStatementSyntax ifStmt:
                EmitIfStatement(ifStmt, state, indent, pre);
                break;
            case ForStatementSyntax forStmt:
                EmitForDispatch(forStmt, state, indent);
                break;
            case ThrowStatementSyntax throwStmt:
                EmitThrowStatement(throwStmt, state, indent, pre);
                break;
            case TryStatementSyntax tryStmt:
                EmitTryStatement(tryStmt, state, indent);
                break;
            case WhileStatementSyntax whileStmt:
                EmitWhileStatement(whileStmt, state, indent, pre);
                break;
            case DoStatementSyntax doStmt:
                EmitDoStatement(doStmt, state, indent);
                break;
            case ForEachStatementSyntax forEachStmt:
                EmitForEachStatement(forEachStmt, state, indent);
                break;
            case ReturnStatementSyntax returnStmt:
                EmitReturnStatement(returnStmt, state, indent, pre);
                break;
            case BreakStatementSyntax or ContinueStatementSyntax:
                state.Body.Append(indent).Append(statement is BreakStatementSyntax ? "break;" : "continue;").Append(nl);
                break;
            case EmptyStatementSyntax:
                break;
            default:
                EmitSecondaryStatement(statement, state, indent);
                break;
        }
    }

    private void EmitSecondaryStatement(StatementSyntax statement, EmitState state, string indent)
    {
        if (statement is LocalFunctionStatementSyntax localFunc)
        {
            EmitLocalFunctionStatement(localFunc, state, indent);
            return;
        }
        context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.UnsupportedSyntax,
            statement.GetLocation(),
            statement.Kind().ToString()));
    }

    private void EmitPre(List<string> pre, EmitState state, string indent)
    {
        foreach (ref readonly var line in CollectionsMarshal.AsSpan(pre))
            state.Body.Append(indent).Append(line).Append(nl);
        pre.Clear();
    }

    private static string ErrorReturnStatement(EmitState state) =>
        state.Method.IsEntryPoint || state.Method.ReturnKind == MarkedReturnKind.Void
            ? "return;"
            : "return {};";

    private void EmitLocalDeclaration(LocalDeclarationStatementSyntax localDecl, EmitState state, string indent, List<string> pre)
    {
        foreach (var variable in localDecl.Declaration.Variables)
        {
            if (state.Method.Model.GetDeclaredSymbol(variable) is not ILocalSymbol local)
                continue;
            if (context.LockOnlyObjects.Contains(local))
                continue;
            if (TryEmitDelegateLocalDeclaration(local, variable, state, indent, pre))
                continue;
            if (TryEmitDictionaryOrHashSetLocal(localDecl, local, variable, state, indent, pre))
                continue;
            if (state.Method.IsEntryPoint &&
                state.Method.ReturnKind == MarkedReturnKind.Sequence &&
                state.Method.ReturnedArrayLocal is null &&
                variable.Initializer?.Value is ArrayCreationExpressionSyntax { Type.RankSpecifiers.Count: 1 } arrCreate &&
                arrCreate.Type.RankSpecifiers[0].Sizes.Count == 1)
            {
                EmitReturnedArrayLocal(localDecl, local, arrCreate, state, indent, pre);
                continue;
            }
            if (CudaMarkedMethodTranspiler.IsListType(local.Type) &&
                variable.Initializer?.Value is BaseObjectCreationExpressionSyntax listCreate)
            {
                EmitLocalListInit(localDecl, local, listCreate, state, indent, pre);
                continue;
            }
            if (variable.Initializer?.Value is ArrayCreationExpressionSyntax { Type.RankSpecifiers.Count: 1 } dynArr &&
                dynArr.Type.RankSpecifiers[0].Sizes.Count == 1 &&
                local.Type is IArrayTypeSymbol { Rank: 1 } dynArrType)
            {
                EmitDynamicArrayLocal(localDecl, local, dynArr, dynArrType, state, indent, pre);
                continue;
            }
            if (variable.Initializer?.Value is ArrayCreationExpressionSyntax { Type.RankSpecifiers.Count: 1 } dynArr2D &&
                dynArr2D.Type.RankSpecifiers[0].Sizes.Count == 2 &&
                local.Type is IArrayTypeSymbol { Rank: 2 } dynArr2DType)
            {
                EmitDynamicArray2DLocal(localDecl, local, dynArr2D, dynArr2DType, state, indent, pre);
                continue;
            }
            EmitGeneralLocalVariable(local, variable, state, indent, pre);
        }
    }

    private void EmitGeneralLocalVariable(
        ILocalSymbol local,
        VariableDeclaratorSyntax variable,
        EmitState state,
        string indent,
        List<string> pre)
    {
        var cudaName = state.RegisterLocal(local);
        var typeName = FormatType(local.Type);
        if (variable.Initializer is null)
        {
            state.Body.Append(indent).Append(typeName).Append(' ').Append(cudaName).Append(" = {};").Append(nl);
            return;
        }
        var initExpr = variable.Initializer.Value;
        string value;
        if (initExpr is InvocationExpressionSyntax linqInitInv &&
            TryLowerLinqInvocationToPre(linqInitInv, state, pre, out var linqVal, out var linqLen))
        {
            value = linqVal;
            if (linqLen is not null)
                state.LengthNames[local] = linqLen;
            if (CudaMarkedMethodTranspiler.IsListType(local.Type))
                state.LocalLists.Add(local);
            else if (local.Type is IArrayTypeSymbol)
                state.LocalArrays.Add(local);
        }
        else
        {
            value = LowerExpression(initExpr, state, pre);
        }
        value = ConvertValueForTargetType(value, initExpr, local.Type, state, pre);
        EmitPre(pre, state, indent);
        if (initExpr is InvocationExpressionSyntax initInv &&
            initInv.Expression is MemberAccessExpressionSyntax initMa &&
            string.Equals(initMa.Name.Identifier.ValueText, "ToArray", StringComparison.Ordinal) &&
            CudaMarkedMethodTranspiler.IsListType(state.Method.Model.GetTypeInfo(initMa.Expression).Type))
        {
            state.LengthNames[local] = $"{value}_length";
            state.LocalArrays.Add(local);
        }
        state.Body.Append(indent).Append(typeName).Append(' ').Append(cudaName).Append(" = ").Append(value).Append(';').Append(nl);
    }

    private void EmitForDispatch(ForStatementSyntax forStmt, EmitState state, string indent)
    {
        var savedHas = state.HasPendingUnroll;
        var savedCount = state.PendingUnrollCount;
        if (state.Method.UnrollPragmas.TryGetValue(forStmt, out var count))
        {
            state.HasPendingUnroll = true;
            state.PendingUnrollCount = count;
        }
        try
        {
            if (state.Method.LoopsBySyntax.TryGetValue(forStmt, out var loopInfo))
                EmitParallelOrStructuredFor(forStmt, loopInfo, state, indent);
            else
                EmitPlainForStatement(forStmt, state, indent);
        }
        finally
        {
            state.HasPendingUnroll = savedHas;
            state.PendingUnrollCount = savedCount;
        }
    }

    private void EmitUnrollPragma(StatementSyntax loopStmt, EmitState state, string indent)
    {
        if (!state.Method.UnrollPragmas.TryGetValue(loopStmt, out var count))
            return;
        if (count is { } factor)
            state.Body.Append(indent).Append("#pragma unroll ").Append(factor.ToString(CultureInfo.InvariantCulture)).Append(nl);
        else
            state.Body.Append(indent).Append("#pragma unroll").Append(nl);
    }

    private void EmitPendingUnrollPragma(EmitState state, string indent)
    {
        if (!state.HasPendingUnroll)
            return;
        if (state.PendingUnrollCount is { } factor)
            state.Body.Append(indent).Append("#pragma unroll ").Append(factor.ToString(CultureInfo.InvariantCulture)).Append(nl);
        else
            state.Body.Append(indent).Append("#pragma unroll").Append(nl);
        state.HasPendingUnroll = false;
        state.PendingUnrollCount = null;
    }

    private void EmitDynamicArrayLocal(
        LocalDeclarationStatementSyntax localDecl,
        ILocalSymbol local,
        ArrayCreationExpressionSyntax dynArr,
        IArrayTypeSymbol dynArrType,
        EmitState state,
        string indent,
        List<string> pre)
    {
        var arrName = state.RegisterLocal(local);
        var lenVar = state.RegisterLocalLengthName(local);
        var len = LowerExpression(dynArr.Type.RankSpecifiers[0].Sizes[0], state, pre);
        EmitPre(pre, state, indent);
        state.LocalArrays.Add(local);
        state.Method.UsesMemoryArena = true;
        state.Method.UsesError = true;
        context.UsesMemoryArena = true;
        var oomCode = context.RegisterError("OutOfMemoryException", localDecl.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Not enough memory for array allocation.");
        var ovCode = context.RegisterError("OverflowException", localDecl.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Arithmetic operation resulted in an overflow.");
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var elemType = FormatType(dynArrType.ElementType);
        state.Body.Append(indent).Append("int ").Append(lenVar).Append(" = ").Append(len).Append(';').Append(nl);
        state.Body.Append(indent).Append("if (").Append(lenVar).Append(" < 0) ").Append(BuildErrorActionStatement(state, ovCode)).Append(nl);
        state.Body.Append(indent).Append(elemType).Append("* ").Append(arrName).Append(" = csharp2cuda_new<").Append(elemType).Append(">(memory, memory_length, ").Append(memUsed).Append(", ").Append(lenVar).Append(", error, ").Append(oomCode).Append(");").Append(nl);
        if (state.Method.NeedsCooperativeKernel &&
            state.TryFrames.Count == 0 &&
            !state.SkipNonLocalWrites &&
            !state.InOneRoundMinError &&
            !state.InPhaseTwoWrite &&
            state.ThreadZeroExitLabel is null)
        {
            if (state.ControlDepth == 0)
            {
                state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
                state.Body.Append(indent).Append("if (error != nullptr && error->code != 0) return;").Append(nl);
            }
            else if (state.InParallelBody)
            {
                state.Body.Append(indent).Append("if (").Append(arrName).Append(" == nullptr) ").Append(BuildErrorActionStatement(state, oomCode)).Append(nl);
            }
            else
            {
                if (state.BlockOomFrames.Count > 0)
                {
                    state.BlockOomFrames.Peek().OpenElseBraces++;
                    state.Body.Append(indent).Append("if (").Append(arrName).Append(" == nullptr) { csharp2cuda_throw(error, ").Append(oomCode).Append("); }").Append(nl);
                    state.Body.Append(indent).Append("else").Append(nl);
                    state.Body.Append(indent).Append('{').Append(nl);
                }
                else
                {
                    state.Body.Append(indent).Append("if (").Append(arrName).Append(" == nullptr) csharp2cuda_throw(error, ").Append(oomCode).Append(");").Append(nl);
                }
            }
        }
        else
        {
            state.Body.Append(indent).Append("if (").Append(arrName).Append(" == nullptr) ").Append(BuildErrorActionStatement(state, oomCode)).Append(nl);
        }
    }

    private void EmitReturnedArrayLocal(
        LocalDeclarationStatementSyntax localDecl,
        ILocalSymbol local,
        ArrayCreationExpressionSyntax arrCreate,
        EmitState state,
        string indent,
        List<string> pre)
    {
        state.Method.ReturnedArrayLocal = local;
        state.Method.ReturnedArrayLengthExpr = arrCreate.Type.RankSpecifiers[0].Sizes[0];
        var len = LowerExpression(arrCreate.Type.RankSpecifiers[0].Sizes[0], state, pre);
        EmitPre(pre, state, indent);
        state.Method.UsesError = true;
        var lenVar = state.RegisterLocalLengthName(local);
        var idxVar = state.NextTemp("c2c_i");
        var code = context.RegisterError("ArgumentException", localDecl.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Result buffer is too small or length is negative.");
        state.Body.Append(indent).Append("int ").Append(lenVar).Append(" = ").Append(len).Append(';').Append(nl);
        state.Body.Append(indent).Append("if (").Append(lenVar).Append(" < 0 || result_length < ").Append(lenVar).Append(") ").Append(BuildErrorActionStatement(state, code)).Append(nl);
        if (state.Method.HasParallelLoops)
        {
            state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0) *result_count = ").Append(lenVar).Append(';').Append(nl);
            state.Body.Append(indent).Append("for (long long ").Append(idxVar).Append(" = csharp2cuda_thread(); ").Append(idxVar).Append(" < ").Append(lenVar).Append("; ").Append(idxVar).Append(" += csharp2cuda_threads()) result[").Append(idxVar).Append("] = {};").Append(nl);
        }
        else
        {
            state.Body.Append(indent).Append("*result_count = ").Append(lenVar).Append(';').Append(nl);
            state.Body.Append(indent).Append("for (int ").Append(idxVar).Append(" = 0; ").Append(idxVar).Append(" < ").Append(lenVar).Append("; ").Append(idxVar).Append("++) result[").Append(idxVar).Append("] = {};").Append(nl);
        }
        state.Aliases[local] = "result";
    }

    private void EmitExpressionStatement(ExpressionSyntax expr, EmitState state, string indent, List<string> pre)
    {
        if (expr is AssignmentExpressionSyntax assign &&
            TryMatchConditionalWriteRewrite(assign, state.Method.Model, out var condExpr, out var valExpr, out var negate))
        {
            var cond = LowerExpression(condExpr, state, pre);
            var lhs = LowerExpression(assign.Left, state, pre);
            var val = LowerExpression(valExpr, state, pre);
            EmitPre(pre, state, indent);
            if (!state.SkipNonLocalWrites || !IsNonLocalWriteTarget(assign.Left, state))
            {
                var test = negate ? $"!({cond})" : cond;
                state.Body.Append(indent).Append("if (").Append(test).Append(") ").Append(lhs).Append(" = ").Append(val).Append(';').Append(nl);
            }
            return;
        }
        var text = LowerExpression(expr, state, pre);
        EmitPre(pre, state, indent);
        if (!string.IsNullOrEmpty(text))
            state.Body.Append(indent).Append(text).Append(';').Append(nl);
    }

    private void EmitIfStatement(IfStatementSyntax ifStmt, EmitState state, string indent, List<string> pre)
    {
        var cond = LowerExpression(ifStmt.Condition, state, pre);
        EmitPre(pre, state, indent);
        state.Body.Append(indent).Append("if (").Append(cond).Append(')').Append(nl);
        state.ControlDepth++;
        state.BranchDepth++;
        EmitStatement(ifStmt.Statement, state, ifStmt.Statement is BlockSyntax ? indent : indent + "    ");
        if (ifStmt.Else is not null)
        {
            state.Body.Append(indent).Append("else").Append(nl);
            EmitStatement(ifStmt.Else.Statement, state, ifStmt.Else.Statement is BlockSyntax ? indent : indent + "    ");
        }
        state.BranchDepth--;
        state.ControlDepth--;
    }

    private void EmitPlainForStatement(ForStatementSyntax forStmt, EmitState state, string indent)
    {
        var initPre = new List<string>();
        var condPre = new List<string>();
        var incPre = new List<string>();
        var init = BuildForInitializer(forStmt, state, initPre);
        var cond = forStmt.Condition is null ? string.Empty : LowerExpression(forStmt.Condition, state, condPre);
        var inc = string.Join(", ", forStmt.Incrementors.Select(i => LowerExpression(i, state, incPre)));
        EmitPre(initPre, state, indent);
        if (condPre.Count == 0 && incPre.Count == 0)
        {
            EmitPendingUnrollPragma(state, indent);
            state.Body.Append(indent).Append("for (").Append(init).Append("; ").Append(cond).Append("; ").Append(inc).Append(')').Append(nl);
            state.ControlDepth++;
            EmitStatement(forStmt.Statement, state, forStmt.Statement is BlockSyntax ? indent : indent + "    ");
            state.ControlDepth--;
            return;
        }
        state.Body.Append(indent).Append('{').Append(nl);
        var innerIndent = indent + "    ";
        if (!string.IsNullOrEmpty(init))
            state.Body.Append(innerIndent).Append(init).Append(';').Append(nl);
        if (incPre.Count == 0)
        {
            EmitPendingUnrollPragma(state, innerIndent);
            state.Body.Append(innerIndent).Append("for (; ; ").Append(inc).Append(')').Append(nl);
            state.Body.Append(innerIndent).Append('{').Append(nl);
        }
        else
        {
            EmitDeferredIncrementForHeader(state, innerIndent, incPre, inc);
        }
        EmitPre(condPre, state, innerIndent + "    ");
        if (!string.IsNullOrEmpty(cond))
            state.Body.Append(innerIndent).Append("    if (!(").Append(cond).Append(")) break;").Append(nl);
        state.ControlDepth++;
        EmitStatement(forStmt.Statement, state, innerIndent + "    ");
        state.ControlDepth--;
        state.Body.Append(innerIndent).Append('}').Append(nl);
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitDeferredIncrementForHeader(EmitState state, string innerIndent, List<string> incPre, string inc)
    {
        var firstFlag = state.NextTemp("c2c_first");
        state.Body.Append(innerIndent).Append("bool ").Append(firstFlag).Append(" = true;").Append(nl);
        EmitPendingUnrollPragma(state, innerIndent);
        state.Body.Append(innerIndent).Append("for (; ;)").Append(nl);
        state.Body.Append(innerIndent).Append('{').Append(nl);
        state.Body.Append(innerIndent).Append("    if (!").Append(firstFlag).Append(") { ");
        foreach (ref readonly var p in CollectionsMarshal.AsSpan(incPre))
            state.Body.Append(p).Append(' ');
        if (!string.IsNullOrEmpty(inc))
            state.Body.Append(inc).Append("; ");
        state.Body.Append('}').Append(nl);
        state.Body.Append(innerIndent).Append("    ").Append(firstFlag).Append(" = false;").Append(nl);
    }

    private string BuildForInitializer(ForStatementSyntax forStmt, EmitState state, List<string> pre)
    {
        if (forStmt.Declaration is { Variables.Count: > 0 } decl)
        {
            var type = state.Method.Model.GetTypeInfo(decl.Type).Type!;
            var parts = new List<string>();
            foreach (var v in decl.Variables)
            {
                var local = state.Method.Model.GetDeclaredSymbol(v) as ILocalSymbol;
                var name = local is not null ? state.RegisterLocal(local) : v.Identifier.ValueText;
                var val = v.Initializer is null ? "{}" : LowerExpression(v.Initializer.Value, state, pre);
                parts.Add($"{name} = {val}");
            }
            return $"{FormatType(type)} {string.Join(", ", parts)}";
        }
        return forStmt.Initializers.Count > 0
            ? string.Join(", ", forStmt.Initializers.Select(i => LowerExpression(i, state, pre)))
            : string.Empty;
    }

    private void EmitWhileStatement(WhileStatementSyntax whileStmt, EmitState state, string indent, List<string> pre)
    {
        var condPre = new List<string>();
        var cond = LowerExpression(whileStmt.Condition, state, condPre);
        EmitPre(pre, state, indent);
        if (condPre.Count == 0)
        {
            EmitUnrollPragma(whileStmt, state, indent);
            state.Body.Append(indent).Append("while (").Append(cond).Append(')').Append(nl);
            state.ControlDepth++;
            state.BranchDepth++;
            EmitStatement(whileStmt.Statement, state, whileStmt.Statement is BlockSyntax ? indent : indent + "    ");
            state.BranchDepth--;
            state.ControlDepth--;
            return;
        }
        EmitUnrollPragma(whileStmt, state, indent);
        state.Body.Append(indent).Append("while (true)").Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        EmitPre(condPre, state, indent + "    ");
        state.Body.Append(indent).Append("    if (!(").Append(cond).Append(")) break;").Append(nl);
        state.ControlDepth++;
        state.BranchDepth++;
        EmitStatement(whileStmt.Statement, state, indent + "    ");
        state.BranchDepth--;
        state.ControlDepth--;
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitDoStatement(DoStatementSyntax doStmt, EmitState state, string indent)
    {
        var condPre = new List<string>();
        var cond = LowerExpression(doStmt.Condition, state, condPre);
        EmitUnrollPragma(doStmt, state, indent);
        if (condPre.Count == 0)
        {
            state.Body.Append(indent).Append("do").Append(nl);
            state.ControlDepth++;
            state.BranchDepth++;
            EmitStatement(doStmt.Statement, state, doStmt.Statement is BlockSyntax ? indent : indent + "    ");
            state.BranchDepth--;
            state.ControlDepth--;
            state.Body.Append(indent).Append("while (").Append(cond).Append(");").Append(nl);
            return;
        }
        state.Body.Append(indent).Append("while (true)").Append(nl).Append(indent).Append('{').Append(nl);
        state.ControlDepth++;
        state.BranchDepth++;
        EmitStatement(doStmt.Statement, state, indent + "    ");
        state.BranchDepth--;
        state.ControlDepth--;
        EmitPre(condPre, state, indent + "    ");
        state.Body.Append(indent).Append("    if (!(").Append(cond).Append(")) break;").Append(nl);
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitForEachStatement(ForEachStatementSyntax forEachStmt, EmitState state, string indent)
    {
        if (TryEmitExtendedForEach(forEachStmt, state, indent))
            return;
        var pre = new List<string>();
        var srcSym = state.Method.Model.GetSymbolInfo(forEachStmt.Expression).Symbol;
        var src = LowerExpression(forEachStmt.Expression, state, pre);
        if (IsInterfaceSequenceParam(srcSym, state.Method))
            EmitInterfaceNullGuard(src, forEachStmt.Expression.GetLocation(), state, pre);
        EmitPre(pre, state, indent);
        var isLocalList = srcSym is not null && state.LocalLists.Contains(srcSym);
        var isListRef = IsLocalListRefParam(srcSym, state.Method);
        var isWritableList = IsWritableListParam(srcSym, state.Method);
        var bound = isLocalList ? $"{src}.count" : isListRef ? $"{src}->count" : isWritableList ? $"(*{src}_count)" : $"{src}_length";
        var elemAccess = isLocalList ? $"{src}.data" : isListRef ? $"{src}->data" : src;
        var indexName = state.NextTemp("c2c_i");
        var elemType = state.Method.Model.GetTypeInfo(forEachStmt.Type).Type!;
        var itemSym = state.Method.Model.GetDeclaredSymbol(forEachStmt);
        var itemName = itemSym is not null ? state.RegisterLocal(itemSym) : forEachStmt.Identifier.ValueText;
        EmitUnrollPragma(forEachStmt, state, indent);
        state.Body.Append(indent).Append("for (int ").Append(indexName).Append(" = 0; ").Append(indexName).Append(" < ").Append(bound).Append("; ").Append(indexName).Append("++)").Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        state.Body.Append(indent).Append("    ").Append(FormatType(elemType)).Append(' ').Append(itemName).Append(" = ").Append(elemAccess).Append('[').Append(indexName).Append("];").Append(nl);
        state.ControlDepth++;
        EmitStatement(forEachStmt.Statement, state, indent + "    ");
        state.ControlDepth--;
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitReturnStatement(ReturnStatementSyntax returnStmt, EmitState state, string indent, List<string> pre)
    {
        if (returnStmt.Expression is null)
        {
            EmitReturnJump(state, indent);
            return;
        }
        if (state.Method.IsEntryPoint && state.Method.ReturnKind == MarkedReturnKind.Sequence)
        {
            var retSym = state.Method.Model.GetSymbolInfo(returnStmt.Expression).Symbol;
            if (state.Method.ReturnedArrayLocal is { } arrLocal && SymbolEqualityComparer.Default.Equals(retSym, arrLocal))
            {
                EmitReturnJump(state, indent);
                return;
            }
            if (TryEmitEntryListReturn(returnStmt, state, indent, pre))
                return;
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                returnStmt.GetLocation(),
                state.Method.Symbol.Name,
                "only the array created for 'result' can be returned",
                "Allocate the returned array with 'var output = new T[n];' and return 'output'"));
            return;
        }
        if (state.Method.IsEntryPoint && state.Method.ReturnKind == MarkedReturnKind.Tuple &&
            returnStmt.Expression is TupleExpressionSyntax tuple)
        {
            for (var i = 0; i < tuple.Arguments.Count && i < state.Method.TupleFields.Length; i++)
            {
                var field = state.Method.TupleFields[i];
                var val = LowerExpression(tuple.Arguments[i].Expression, state, pre);
                EmitPre(pre, state, indent);
                state.Body.Append(indent).Append("*result_").Append(field.Name).Append(" = ").Append(val).Append(';').Append(nl);
            }
            EmitReturnJump(state, indent);
            return;
        }
        var lowered = LowerExpression(returnStmt.Expression, state, pre);
        EmitPre(pre, state, indent);
        EmitReturnValue(lowered, state.Method, state, indent);
    }

    private void EmitReturnValue(string lowered, MarkedMethodPlan method, EmitState state, string indent)
    {
        if (!method.IsEntryPoint)
        {
            if (state.TryFrames.Count > 0)
            {
                var frame = state.TryFrames.Peek();
                state.Body.Append(indent).Append(frame.ReturnValueVar).Append(" = ").Append(lowered).Append(';').Append(nl);
                state.Body.Append(indent).Append(frame.HasReturnVar).Append(" = true;").Append(nl);
                state.Body.Append(indent).Append("goto ").Append(frame.FinallyLabel).Append(';').Append(nl);
                return;
            }
            state.Body.Append(indent).Append("return ").Append(lowered).Append(';').Append(nl);
            return;
        }
        if (method.ReturnKind == MarkedReturnKind.Scalar)
            state.Body.Append(indent).Append("*result = ").Append(lowered).Append(';').Append(nl);
        EmitReturnJump(state, indent);
    }

    private void EmitReturnJump(EmitState state, string indent)
    {
        if (state.TryFrames.Count > 0)
        {
            var frame = state.TryFrames.Peek();
            state.Body.Append(indent).Append(frame.HasReturnVar).Append(" = true;").Append(nl);
            state.Body.Append(indent).Append("goto ").Append(frame.FinallyLabel).Append(';').Append(nl);
            return;
        }
        state.Body.Append(indent).Append("return;").Append(nl);
    }

    private string LowerExpression(ExpressionSyntax expr, EmitState state, List<string> pre)
    {
        switch (expr)
        {
            case ParenthesizedExpressionSyntax paren:
                return $"({LowerExpression(paren.Expression, state, pre)})";
            case CheckedExpressionSyntax checkedExpr when checkedExpr.IsKind(SyntaxKind.UncheckedExpression):
                return LowerExpression(checkedExpr.Expression, state, pre);
            case LiteralExpressionSyntax lit:
                return LowerLiteral(lit, state);
            case IdentifierNameSyntax id:
                return LowerIdentifier(id, state);
            case DefaultExpressionSyntax:
                return "{}";
            case DeclarationExpressionSyntax { Designation: SingleVariableDesignationSyntax v } decl:
                var localSym = state.Method.Model.GetDeclaredSymbol(v) as ILocalSymbol;
                var declType = localSym?.Type ?? state.Method.Model.GetTypeInfo(decl.Type).Type!;
                var name = localSym is not null ? state.RegisterLocal(localSym) : v.Identifier.ValueText;
                pre.Add($"{FormatType(declType)} {name} = {{}};");
                return name;
            case BinaryExpressionSyntax binary:
                return LowerBinary(binary, state, pre);
            case PrefixUnaryExpressionSyntax prefix:
                return LowerPrefix(prefix, state, pre);
            case PostfixUnaryExpressionSyntax postfix:
                return LowerPostfix(postfix, state, pre);
            case AssignmentExpressionSyntax assign:
                return LowerAssignment(assign, state, pre);
            case ConditionalExpressionSyntax cond:
                return LowerConditional(cond, state, pre);
            case CastExpressionSyntax cast:
                return LowerCast(cast, state, pre);
            case ElementAccessExpressionSyntax element:
                return LowerElementAccess(element, state, pre);
            case MemberAccessExpressionSyntax member:
                return LowerMemberAccess(member, state, pre);
            case InvocationExpressionSyntax invocation:
                return LowerInvocation(invocation, state, pre);
            case IsPatternExpressionSyntax isPattern:
                return LowerIsPattern(isPattern, state, pre);
            case ObjectCreationExpressionSyntax creation:
                return LowerObjectCreationDispatch(creation, state, pre);
            case ImplicitObjectCreationExpressionSyntax impCreation:
                return LowerObjectCreationDispatch(impCreation, state, pre);
            case WithExpressionSyntax withExpr:
                return LowerWithExpression(withExpr, state, pre);
            case ThisExpressionSyntax:
                return state.Method.OwnerClass is { NeedsHeap: false } ? "(*c2c_this)" : "c2c_this";
            case BaseExpressionSyntax:
                return state.Method.OwnerClass?.BasePlan is { } basePlan ? $"(({basePlan.CudaName}*)c2c_this)" : "c2c_this";
            default:
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedSyntax,
                    expr.GetLocation(),
                    expr.Kind().ToString()));
                return "0";
        }
    }

    private string LowerLiteral(LiteralExpressionSyntax lit, EmitState state)
    {
        if (lit.IsKind(SyntaxKind.NullLiteralExpression))
        {
            var converted = state.Method.Model.GetTypeInfo(lit).ConvertedType;
            if (MarkedStringHelpers.IsStringType(converted))
            {
                context.UsesStringHelper = true;
                usedStringHelpers |= MarkedStringHelpers.StringHelperKind.Core;
                return "csharp2cuda_string_null()";
            }
            if (CudaMarkedMethodTranspiler.IsNullableType(converted))
            {
                state.Method.UsesNullable = true;
                context.UsesNullable = true;
                return $"{FormatType(converted!)}{{}}";
            }
            return "nullptr";
        }
        var constant = state.Method.Model.GetConstantValue(lit);
        var type = ResolveExpressionType(lit, state);
        if (constant.HasValue && constant.Value is string strVal)
        {
            context.UsesStringHelper = true;
            usedStringHelpers |= MarkedStringHelpers.StringHelperKind.Core;
            return stringLiteralPool.GetOrAdd(strVal).ValueExpression;
        }
        if (constant.HasValue && MarkedNumericTypes.TryFormatLiteral(constant.Value, type, forStaticInitializer: false, out var numLit))
        {
            RecordExtendedNumericHelper(ResolveExtendedNumericKindFromValue(constant.Value, type));
            return numLit;
        }
        if (constant.HasValue)
            return MarkedLiteralFormatter.Format(constant.Value, type);
        return lit.Token.Text.Replace("_", string.Empty, StringComparison.Ordinal);
    }

    private string LowerIdentifier(IdentifierNameSyntax id, EmitState state)
    {
        var symbol = state.Method.Model.GetSymbolInfo(id).Symbol;
        if (symbol is not null && state.Aliases.TryGetValue(symbol, out var alias))
            return alias;
        if (symbol is not null && state.LocalNames.TryGetValue(symbol, out var localName))
            return localName;
        if (symbol is IParameterSymbol param)
        {
            var mapped = state.Method.Parameters.FirstOrDefault(p => SymbolEqualityComparer.Default.Equals(p.Symbol, param));
            var paramName = mapped?.Name ?? param.Name;
            return mapped?.Kind == MarkedParamKind.RefOrOutScalar ? $"(*{paramName})" : paramName;
        }
        if (TryLowerFunctionsIdentifier(symbol, out var funcId))
            return funcId;
        if (symbol is IFieldSymbol { IsStatic: true } field)
        {
            if (field.HasConstantValue)
                return FormatConstantValue(field.ConstantValue, field.Type);
            if (context.Statics.TryGetValue(field, out var staticEntry))
            {
                return staticEntry.Kind == MarkedStaticKind.WrittenParameter && !staticEntry.IsArray
                    ? $"(*{staticEntry.CudaName})"
                    : staticEntry.CudaName;
            }
        }
        if (symbol is IFieldSymbol { IsStatic: false } instField && state.Method.IsInstanceMember)
            return $"c2c_this->{instField.Name}";
        if (symbol is IPropertySymbol { IsStatic: false } instProp && state.Method.IsInstanceMember)
        {
            if (context.PropertyPlans.TryGetValue(instProp, out var pp) && pp.GetterName is { } gn)
            {
                var pArgs = new List<string> { "c2c_this" };
                AppendObjectExtraArgs(pArgs, pp.UsesMemoryArena, pp.UsesError, state);
                return $"{gn}({string.Join(", ", pArgs)})";
            }
            return $"c2c_this->{instProp.Name}";
        }
        return id.Identifier.ValueText;
    }

    private string LowerCast(CastExpressionSyntax cast, EmitState state, List<string> pre)
    {
        var target = state.Method.Model.GetTypeInfo(cast.Type).Type!;
        if (target is INamedTypeSymbol targetNamed && context.ClassPlans.TryGetValue(targetNamed, out var tp) && tp.IsPolymorphic)
            return LowerHierarchyAsOrCast(cast.Expression, target, throwOnFail: true, cast.GetLocation(), state, pre);
        var source = state.Method.Model.GetTypeInfo(cast.Expression).Type;
        var operand = LowerExpression(cast.Expression, state, pre);
        if (MarkedGenericMathSpecializer.IsUserInterface(target) &&
            target is INamedTypeSymbol iface &&
            source is INamedTypeSymbol srcNamed &&
            !MarkedGenericMathSpecializer.IsUserInterface(srcNamed))
        {
            return EmitInterfaceConversion(iface, srcNamed, operand, cast.GetLocation(), state, pre);
        }
        if (TryLowerExtendedNumericCast(operand, source, target, cast.GetLocation(), state, out var extCast))
            return extCast;
        if (source?.SpecialType is SpecialType.System_Double or SpecialType.System_Single &&
            CudaMarkedMethodTranspiler.IsIntegralType(target))
        {
            context.UsesFloatToIntHelpers = true;
            var prefix = source.SpecialType == SpecialType.System_Double ? "f64" : "f32";
            var suffix = target.SpecialType switch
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
            return $"csharp2cuda_{prefix}_to_{suffix}({operand})";
        }
        if (CudaMarkedMethodTranspiler.IsIntegralType(source) && target.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            context.UsesIntHelpers = true;
            return target.SpecialType switch
            {
                SpecialType.System_SByte => $"csharp2cuda_i8_from_bits((unsigned int)({operand}))",
                SpecialType.System_Int16 => $"csharp2cuda_i16_from_bits((unsigned int)({operand}))",
                SpecialType.System_Int32 => $"csharp2cuda_i32_from_bits((unsigned int)({operand}))",
                SpecialType.System_Int64 => $"csharp2cuda_i64_from_bits((unsigned long long)({operand}))",
                _ => $"(({FormatType(target)})({operand}))"
            };
        }
        return $"(({FormatType(target)})({operand}))";
    }

    private string LowerConditional(ConditionalExpressionSyntax cond, EmitState state, List<string> pre)
    {
        var condition = LowerExpression(cond.Condition, state, pre);
        var truePre = new List<string>();
        var falsePre = new List<string>();
        var whenTrue = LowerExpression(cond.WhenTrue, state, truePre);
        var whenFalse = LowerExpression(cond.WhenFalse, state, falsePre);
        if (truePre.Count == 0 && falsePre.Count == 0)
            return $"(({condition}) ? ({whenTrue}) : ({whenFalse}))";
        var resultType = ResolveExpressionType(cond, state);
        if (resultType is null)
        {
            ReportUnresolvedExpressionType(
                cond,
                "conditional expression has no resolved result type",
                "Add an explicit target type or cast one branch to the common type",
                state);
            return "0";
        }
        var temp = state.NextTemp("c2c_sel");
        pre.Add($"{FormatType(resultType)} {temp} = {{}};");
        pre.Add($"if ({condition}) {{ {string.Join(" ", truePre)} {temp} = {whenTrue}; }} else {{ {string.Join(" ", falsePre)} {temp} = {whenFalse}; }}");
        return temp;
    }

    private static ITypeSymbol? ResolveExpressionType(ExpressionSyntax expr, EmitState state)
    {
        var typeInfo = state.Method.Model.GetTypeInfo(expr);
        return typeInfo.Type ?? typeInfo.ConvertedType;
    }

    private void ReportUnresolvedExpressionType(SyntaxNode node, string reason, string fix, EmitState state) =>
        context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            node.GetLocation(),
            state.Method.Symbol.Name,
            reason,
            fix));

    private string LowerBinary(BinaryExpressionSyntax binary, EmitState state, List<string> pre)
    {
        if (binary.IsKind(SyntaxKind.IsExpression) && state.Method.Model.GetTypeInfo(binary.Right).Type is { } isTarget)
            return LowerHierarchyTypeCheck(binary.Left, isTarget, null, state, pre);
        if (binary.IsKind(SyntaxKind.AsExpression) && state.Method.Model.GetTypeInfo(binary.Right).Type is { } asTarget)
            return LowerHierarchyAsOrCast(binary.Left, asTarget, throwOnFail: false, binary.GetLocation(), state, pre);
        if (binary.IsKind(SyntaxKind.LogicalAndExpression) || binary.IsKind(SyntaxKind.LogicalOrExpression))
        {
            var lhs = LowerExpression(binary.Left, state, pre);
            var rhsPre = new List<string>();
            var rhs = LowerExpression(binary.Right, state, rhsPre);
            if (rhsPre.Count == 0)
                return $"({lhs} {binary.OperatorToken.Text} {rhs})";
            var condTemp = state.NextTemp("c2c_cond");
            pre.Add($"bool {condTemp} = {lhs};");
            var guard = binary.IsKind(SyntaxKind.LogicalAndExpression) ? condTemp : $"!{condTemp}";
            pre.Add($"if ({guard}) {{ {string.Join(" ", rhsPre)} {condTemp} = ({rhs}); }}");
            return condTemp;
        }
        var leftType = state.Method.Model.GetTypeInfo(binary.Left).Type;
        var rightType = state.Method.Model.GetTypeInfo(binary.Right).Type;
        var resultType = state.Method.Model.GetTypeInfo(binary).Type;
        if (TryLowerNullableBinary(binary, leftType, rightType, state, pre, out var nullableResult))
            return nullableResult;
        if ((binary.IsKind(SyntaxKind.EqualsExpression) || binary.IsKind(SyntaxKind.NotEqualsExpression)) &&
            leftType is INamedTypeSymbol recL && recL.IsRecord && context.ClassPlans.TryGetValue(recL, out var recPlan))
        {
            context.RecordEqualityTypes.Add(recL);
            var lRec = LowerExpression(binary.Left, state, pre);
            var rRec = LowerExpression(binary.Right, state, pre);
            var eqCall = $"csharp2cuda_eq_{recPlan.CudaName}({lRec}, {rRec})";
            return binary.IsKind(SyntaxKind.EqualsExpression) ? eqCall : $"(!{eqCall})";
        }

        var left = LowerExpression(binary.Left, state, pre);
        var right = LowerExpression(binary.Right, state, pre);
        if (TryLowerStringBinary(binary, leftType, rightType, left, right, state, out var strBin))
            return strBin;
        if (TryLowerExtendedNumericBinary(binary, resultType, leftType, rightType, left, right, state, out var extBin))
            return extBin;
        var isDouble = resultType?.SpecialType == SpecialType.System_Double || leftType?.SpecialType == SpecialType.System_Double || rightType?.SpecialType == SpecialType.System_Double;
        var isFloat = !isDouble && (resultType?.SpecialType == SpecialType.System_Single || leftType?.SpecialType == SpecialType.System_Single || rightType?.SpecialType == SpecialType.System_Single);
        if (isDouble || isFloat)
            return LowerFloatingBinary(binary.Kind(), left, right, isDouble, binary.OperatorToken.Text);
        if (TryLowerIntegerBinary(binary, resultType ?? leftType, left, right, state, pre, out var intResult))
            return intResult;
        return $"({left} {binary.OperatorToken.Text} {right})";
    }

    private bool TryLowerNullableBinary(
        BinaryExpressionSyntax binary,
        ITypeSymbol? leftType,
        ITypeSymbol? rightType,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        var leftNullable = CudaMarkedMethodTranspiler.IsNullableType(leftType);
        var rightNullable = CudaMarkedMethodTranspiler.IsNullableType(rightType);
        if (binary.IsKind(SyntaxKind.CoalesceExpression))
        {
            var l = LowerExpression(binary.Left, state, pre);
            var r = LowerExpression(binary.Right, state, pre);
            state.Method.UsesNullable = true;
            context.UsesNullable = true;
            rendered = $"(({l}).has_value ? ({l}).value : ({r}))";
            return true;
        }
        if ((binary.IsKind(SyntaxKind.EqualsExpression) || binary.IsKind(SyntaxKind.NotEqualsExpression)) &&
            (leftNullable || rightNullable))
        {
            var isEq = binary.IsKind(SyntaxKind.EqualsExpression);
            state.Method.UsesNullable = true;
            context.UsesNullable = true;
            if (leftNullable && binary.Right.IsKind(SyntaxKind.NullLiteralExpression))
            {
                var l = LowerExpression(binary.Left, state, pre);
                rendered = isEq ? $"(!({l}).has_value)" : $"(({l}).has_value)";
                return true;
            }
            if (rightNullable && binary.Left.IsKind(SyntaxKind.NullLiteralExpression))
            {
                var r = LowerExpression(binary.Right, state, pre);
                rendered = isEq ? $"(!({r}).has_value)" : $"(({r}).has_value)";
                return true;
            }
            if (leftNullable && rightNullable)
            {
                context.UsesNullableEqualsHelper = true;
                var l = LowerExpression(binary.Left, state, pre);
                var r = LowerExpression(binary.Right, state, pre);
                rendered = isEq ? $"csharp2cuda_nullable_equals({l}, {r})" : $"(!csharp2cuda_nullable_equals({l}, {r}))";
                return true;
            }
            var n = LowerExpression(leftNullable ? binary.Left : binary.Right, state, pre);
            var v = LowerExpression(leftNullable ? binary.Right : binary.Left, state, pre);
            var eq = $"(({n}).has_value && (({n}).value == ({v})))";
            rendered = isEq ? eq : $"(!{eq})";
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private static string LowerFloatingBinary(SyntaxKind kind, string left, string right, bool isDouble, string op) =>
        kind switch
        {
            SyntaxKind.AddExpression => $"{(isDouble ? "__dadd_rn" : "__fadd_rn")}({left}, {right})",
            SyntaxKind.SubtractExpression => $"{(isDouble ? "__dsub_rn" : "__fsub_rn")}({left}, {right})",
            SyntaxKind.MultiplyExpression => $"{(isDouble ? "__dmul_rn" : "__fmul_rn")}({left}, {right})",
            SyntaxKind.DivideExpression => $"{(isDouble ? "__ddiv_rn" : "__fdiv_rn")}({left}, {right})",
            SyntaxKind.ModuloExpression => $"{(isDouble ? "fmod" : "fmodf")}({left}, {right})",
            _ => $"({left} {op} {right})"
        };

    private bool TryLowerIntegerBinary(
        BinaryExpressionSyntax binary,
        ITypeSymbol? resultType,
        string left,
        string right,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        if (resultType is null || !CudaMarkedMethodTranspiler.IsIntegralType(resultType))
        {
            rendered = string.Empty;
            return false;
        }
        var is64 = resultType.SpecialType is SpecialType.System_Int64 or SpecialType.System_UInt64;
        var isSigned = resultType.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64;
        if (binary.Kind() is SyntaxKind.DivideExpression or SyntaxKind.ModuloExpression)
        {
            rendered = EmitGuardedDivRem(binary.GetLocation(), binary.IsKind(SyntaxKind.DivideExpression), resultType, is64, isSigned, left, right, state, pre);
            return true;
        }
        var p = isSigned ? (is64 ? "i64" : "i32") : (is64 ? "u64" : "u32");
        switch (binary.Kind())
        {
            case SyntaxKind.AddExpression when isSigned:
            case SyntaxKind.SubtractExpression when isSigned:
            case SyntaxKind.MultiplyExpression when isSigned:
                context.UsesIntHelpers = true;
                var arith = binary.Kind() switch
                {
                    SyntaxKind.AddExpression => "add",
                    SyntaxKind.SubtractExpression => "sub",
                    _ => "mul"
                };
                rendered = $"csharp2cuda_{p}_{arith}({left}, {right})";
                return true;
            case SyntaxKind.LeftShiftExpression:
                context.UsesIntHelpers = true;
                rendered = $"csharp2cuda_{p}_shl({left}, {right})";
                return true;
            case SyntaxKind.RightShiftExpression:
                context.UsesIntHelpers = true;
                rendered = $"csharp2cuda_{p}_shr({left}, {right})";
                return true;
            case SyntaxKind.UnsignedRightShiftExpression:
                context.UsesIntHelpers = true;
                rendered = $"csharp2cuda_{p}_{(isSigned ? "ushr" : "shr")}({left}, {right})";
                return true;
            default:
                rendered = string.Empty;
                return false;
        }
    }

    private string EmitGuardedDivRem(
        Location location,
        bool isDivide,
        ITypeSymbol type,
        bool is64,
        bool isSigned,
        string left,
        string right,
        EmitState state,
        List<string> pre)
    {
        state.Method.UsesError = true;
        var lTemp = state.NextTemp("c2c_l");
        var rTemp = state.NextTemp("c2c_r");
        var cType = FormatType(type);
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var divCode = context.RegisterError("DivideByZeroException", line, "Attempted to divide by zero.");
        pre.Add($"{cType} {lTemp} = {left};");
        pre.Add($"{cType} {rTemp} = {right};");
        pre.Add($"if ({rTemp} == 0) {BuildErrorActionStatement(state, divCode)}");
        if (isSigned)
        {
            var ovCode = context.RegisterError("OverflowException", line, "Arithmetic operation resulted in an overflow.");
            var minLit = is64 ? "(-9223372036854775807LL - 1LL)" : "(-2147483647 - 1)";
            var negOne = is64 ? "-1LL" : "-1";
            pre.Add($"if ({lTemp} == {minLit} && {rTemp} == {negOne}) {BuildErrorActionStatement(state, ovCode)}");
        }
        return $"({lTemp} {(isDivide ? "/" : "%")} {rTemp})";
    }

    private string LowerPrefix(PrefixUnaryExpressionSyntax prefix, EmitState state, List<string> pre)
    {
        var constant = state.Method.Model.GetConstantValue(prefix);
        if (constant.HasValue)
            return FormatConstantValue(constant.Value, state.Method.Model.GetTypeInfo(prefix).Type);
        var operand = LowerExpression(prefix.Operand, state, pre);
        var type = state.Method.Model.GetTypeInfo(prefix.Operand).Type;
        if (TryLowerExtendedNumericUnary(prefix, type, operand, state, out var extUnary))
            return extUnary;
        if (prefix.IsKind(SyntaxKind.UnaryMinusExpression) &&
            type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            context.UsesIntHelpers = true;
            return $"csharp2cuda_{(type.SpecialType == SpecialType.System_Int64 ? "i64" : "i32")}_neg({operand})";
        }
        if (prefix.IsKind(SyntaxKind.PreIncrementExpression) || prefix.IsKind(SyntaxKind.PreDecrementExpression))
        {
            var isInc = prefix.IsKind(SyntaxKind.PreIncrementExpression);
            if (state.SkipNonLocalWrites && IsNonLocalWriteTarget(prefix.Operand, state))
                return EmitDryRunIncDec(operand, type, isInc, isPrefix: true, state, pre);
            if (type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
            {
                context.UsesIntHelpers = true;
                var p = type.SpecialType == SpecialType.System_Int64 ? "i64" : "i32";
                return $"csharp2cuda_{p}_{(isInc ? "pre_inc" : "pre_dec")}({operand})";
            }
        }
        return $"({prefix.OperatorToken.Text}{operand})";
    }

    private string LowerPostfix(PostfixUnaryExpressionSyntax postfix, EmitState state, List<string> pre)
    {
        var operand = LowerExpression(postfix.Operand, state, pre);
        var type = state.Method.Model.GetTypeInfo(postfix.Operand).Type;
        if (postfix.IsKind(SyntaxKind.PostIncrementExpression) || postfix.IsKind(SyntaxKind.PostDecrementExpression))
        {
            var isInc = postfix.IsKind(SyntaxKind.PostIncrementExpression);
            if (state.SkipNonLocalWrites && IsNonLocalWriteTarget(postfix.Operand, state))
                return EmitDryRunIncDec(operand, type, isInc, isPrefix: false, state, pre);
            if (type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
            {
                context.UsesIntHelpers = true;
                var p = type.SpecialType == SpecialType.System_Int64 ? "i64" : "i32";
                return $"csharp2cuda_{p}_{(isInc ? "post_inc" : "post_dec")}({operand})";
            }
        }
        return $"({operand}{postfix.OperatorToken.Text})";
    }

    private string EmitDryRunIncDec(string operand, ITypeSymbol? type, bool isInc, bool isPrefix, EmitState state, List<string> pre)
    {
        var cType = type is not null ? FormatType(type) : "int";
        var oldTemp = state.NextTemp("c2c_old");
        pre.Add($"{cType} {oldTemp} = {operand};");
        if (!isPrefix)
            return oldTemp;
        var newTemp = state.NextTemp("c2c_new");
        if (type?.SpecialType == SpecialType.System_Double)
            pre.Add($"{cType} {newTemp} = {(isInc ? "__dadd_rn" : "__dsub_rn")}({oldTemp}, 1.0);");
        else if (type?.SpecialType == SpecialType.System_Single)
            pre.Add($"{cType} {newTemp} = {(isInc ? "__fadd_rn" : "__fsub_rn")}({oldTemp}, 1.0f);");
        else if (type?.SpecialType == SpecialType.System_Int64)
        {
            context.UsesIntHelpers = true;
            pre.Add($"{cType} {newTemp} = csharp2cuda_i64_{(isInc ? "add" : "sub")}({oldTemp}, 1LL);");
        }
        else if (type?.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32)
        {
            context.UsesIntHelpers = true;
            var helper = type.SpecialType switch
            {
                SpecialType.System_SByte => "i8_from_bits((unsigned int)",
                SpecialType.System_Int16 => "i16_from_bits((unsigned int)",
                _ => "i32_from_bits((unsigned int)"
            };
            pre.Add($"{cType} {newTemp} = csharp2cuda_{helper}csharp2cuda_i32_{(isInc ? "add" : "sub")}((int){oldTemp}, 1));");
        }
        else
        {
            pre.Add($"{cType} {newTemp} = ({cType})({oldTemp} {(isInc ? "+" : "-")} 1);");
        }
        return newTemp;
    }

    private string LowerAssignment(AssignmentExpressionSyntax assign, EmitState state, List<string> pre)
    {
        if (TryLowerDelegateAssignment(assign, state, pre, out var delAssign))
            return delAssign;
        if (assign.IsKind(SyntaxKind.SimpleAssignmentExpression))
            return LowerSimpleAssignment(assign, state, pre);
        if (TryLowerPropertyCompoundAssign(assign, state, pre, out var propCompound))
            return propCompound;
        var leftType = ResolveExpressionType(assign.Left, state);
        var rightType = ResolveExpressionType(assign.Right, state);
        if (leftType is null || rightType is null)
        {
            ReportUnresolvedExpressionType(
                assign,
                "compound assignment operand has no resolved type",
                "Add an explicit type to the compound assignment operand",
                state);
            return "0";
        }
        if (TryLowerExtendedCompoundAssignment(assign, leftType, rightType, state, pre, out var extCompound))
            return extCompound;
        var rawLeft = LowerExpression(assign.Left, state, pre);
        var isDryRunSkip = state.SkipNonLocalWrites && IsNonLocalWriteTarget(assign.Left, state);
        var lhsTarget = rawLeft;
        if (assign.Left is not IdentifierNameSyntax)
        {
            if (isDryRunSkip)
            {
                var valTemp = state.NextTemp("c2c_lhs_val");
                pre.Add($"{FormatType(leftType)} {valTemp} = {rawLeft};");
                lhsTarget = valTemp;
            }
            else
            {
                var ptr = state.NextTemp("c2c_lhs");
                pre.Add($"{FormatType(leftType)}* {ptr} = &({rawLeft});");
                lhsTarget = $"(*{ptr})";
            }
        }
        var rawRight = LowerExpression(assign.Right, state, pre);
        var opType = ResolveCompoundOperationType(assign.Kind(), leftType, rightType, state.Method.Model.Compilation);
        var opLeft = ConvertValueToType(lhsTarget, leftType, opType);
        var opRight = assign.Kind() is SyntaxKind.LeftShiftAssignmentExpression or SyntaxKind.RightShiftAssignmentExpression or SyntaxKind.UnsignedRightShiftAssignmentExpression
            ? rawRight
            : ConvertValueToType(rawRight, rightType, opType);
        var computed = ComputeCompoundValue(assign.GetLocation(), assign.Kind(), opType, opLeft, opRight, state, pre);
        var convertedBack = ConvertValueToType(computed, opType, leftType);
        if (isDryRunSkip)
        {
            var valTemp = state.NextTemp("c2c_val");
            pre.Add($"{FormatType(leftType)} {valTemp} = {convertedBack};");
            return valTemp;
        }
        return $"{lhsTarget} = {convertedBack}";
    }

    private string LowerSimpleAssignment(AssignmentExpressionSyntax assign, EmitState state, List<string> pre)
    {
        if (assign.Left is TupleExpressionSyntax lhsTuple && assign.Right is TupleExpressionSyntax rhsTuple)
            return LowerTupleSwap(lhsTuple, rhsTuple, state, pre);
        if (TryLowerDictionaryIndexerSet(assign, state, pre, out var dictSet))
            return dictSet;
        if (TryLowerPropertySetter(assign, state, pre, out var propSet))
            return propSet;
        var lhs = LowerExpression(assign.Left, state, pre);
        var rhs = LowerExpression(assign.Right, state, pre);
        var leftType = ResolveExpressionType(assign.Left, state);
        if (leftType is not null)
            rhs = ConvertValueForTargetType(rhs, assign.Right, leftType, state, pre);
        if (state.SkipNonLocalWrites && IsNonLocalWriteTarget(assign.Left, state))
        {
            var valType = ResolveExpressionType(assign, state) ?? ResolveExpressionType(assign.Right, state);
            var valTemp = state.NextTemp("c2c_val");
            pre.Add($"{(valType is not null ? FormatType(valType) : "int")} {valTemp} = {rhs};");
            return valTemp;
        }
        return $"{lhs} = {rhs}";
    }

    private static ITypeSymbol ResolveCompoundOperationType(SyntaxKind kind, ITypeSymbol leftType, ITypeSymbol rightType, Microsoft.CodeAnalysis.Compilation compilation)
    {
        if (kind is SyntaxKind.LeftShiftAssignmentExpression or SyntaxKind.RightShiftAssignmentExpression or SyntaxKind.UnsignedRightShiftAssignmentExpression)
        {
            return leftType.SpecialType is SpecialType.System_SByte or SpecialType.System_Byte or SpecialType.System_Int16 or SpecialType.System_UInt16 or SpecialType.System_Char
                ? compilation.GetSpecialType(SpecialType.System_Int32)
                : leftType;
        }
        if (leftType.SpecialType == SpecialType.System_Double || rightType.SpecialType == SpecialType.System_Double)
            return leftType.SpecialType == SpecialType.System_Double ? leftType : rightType;
        if (leftType.SpecialType == SpecialType.System_Single || rightType.SpecialType == SpecialType.System_Single)
            return leftType.SpecialType == SpecialType.System_Single ? leftType : rightType;
        if (leftType.SpecialType == SpecialType.System_UInt64 || rightType.SpecialType == SpecialType.System_UInt64)
            return leftType.SpecialType == SpecialType.System_UInt64 ? leftType : rightType;
        if (leftType.SpecialType == SpecialType.System_Int64 || rightType.SpecialType == SpecialType.System_Int64)
            return leftType.SpecialType == SpecialType.System_Int64 ? leftType : rightType;
        if (leftType.SpecialType == SpecialType.System_UInt32 || rightType.SpecialType == SpecialType.System_UInt32)
            return leftType.SpecialType == SpecialType.System_UInt32 ? leftType : rightType;
        return compilation.GetSpecialType(SpecialType.System_Int32);
    }

    private string ComputeCompoundValue(
        Location location,
        SyntaxKind kind,
        ITypeSymbol opType,
        string left,
        string right,
        EmitState state,
        List<string> pre)
    {
        if (opType.SpecialType is SpecialType.System_Double or SpecialType.System_Single)
        {
            var isDouble = opType.SpecialType == SpecialType.System_Double;
            var binKind = kind switch
            {
                SyntaxKind.AddAssignmentExpression => SyntaxKind.AddExpression,
                SyntaxKind.SubtractAssignmentExpression => SyntaxKind.SubtractExpression,
                SyntaxKind.MultiplyAssignmentExpression => SyntaxKind.MultiplyExpression,
                SyntaxKind.DivideAssignmentExpression => SyntaxKind.DivideExpression,
                SyntaxKind.ModuloAssignmentExpression => SyntaxKind.ModuloExpression,
                _ => SyntaxKind.None
            };
            return LowerFloatingBinary(binKind, left, right, isDouble, "=");
        }
        var is64 = opType.SpecialType is SpecialType.System_Int64 or SpecialType.System_UInt64;
        var isSigned = opType.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64;
        if (kind is SyntaxKind.DivideAssignmentExpression or SyntaxKind.ModuloAssignmentExpression)
            return EmitGuardedDivRem(location, kind == SyntaxKind.DivideAssignmentExpression, opType, is64, isSigned, left, right, state, pre);
        var p = isSigned ? (is64 ? "i64" : "i32") : (is64 ? "u64" : "u32");
        context.UsesIntHelpers = true;
        return kind switch
        {
            SyntaxKind.AddAssignmentExpression when isSigned => $"csharp2cuda_{p}_add({left}, {right})",
            SyntaxKind.AddAssignmentExpression => $"({left} + {right})",
            SyntaxKind.SubtractAssignmentExpression when isSigned => $"csharp2cuda_{p}_sub({left}, {right})",
            SyntaxKind.SubtractAssignmentExpression => $"({left} - {right})",
            SyntaxKind.MultiplyAssignmentExpression when isSigned => $"csharp2cuda_{p}_mul({left}, {right})",
            SyntaxKind.MultiplyAssignmentExpression => $"({left} * {right})",
            SyntaxKind.LeftShiftAssignmentExpression => $"csharp2cuda_{p}_shl({left}, {right})",
            SyntaxKind.RightShiftAssignmentExpression => $"csharp2cuda_{p}_shr({left}, {right})",
            SyntaxKind.UnsignedRightShiftAssignmentExpression => $"csharp2cuda_{p}_{(isSigned ? "ushr" : "shr")}({left}, {right})",
            SyntaxKind.AndAssignmentExpression => $"({left} & {right})",
            SyntaxKind.OrAssignmentExpression => $"({left} | {right})",
            SyntaxKind.ExclusiveOrAssignmentExpression => $"({left} ^ {right})",
            _ => right
        };
    }

    private string ConvertValueToType(string value, ITypeSymbol source, ITypeSymbol target)
    {
        if (source.SpecialType == target.SpecialType)
            return value;
        if (source.SpecialType is SpecialType.System_Double or SpecialType.System_Single &&
            CudaMarkedMethodTranspiler.IsIntegralType(target))
        {
            context.UsesFloatToIntHelpers = true;
            var prefix = source.SpecialType == SpecialType.System_Double ? "f64" : "f32";
            var suffix = target.SpecialType switch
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
            return $"csharp2cuda_{prefix}_to_{suffix}({value})";
        }
        if (CudaMarkedMethodTranspiler.IsIntegralType(source) &&
            target.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            context.UsesIntHelpers = true;
            return target.SpecialType switch
            {
                SpecialType.System_SByte => $"csharp2cuda_i8_from_bits((unsigned int)({value}))",
                SpecialType.System_Int16 => $"csharp2cuda_i16_from_bits((unsigned int)({value}))",
                SpecialType.System_Int32 => $"csharp2cuda_i32_from_bits((unsigned int)({value}))",
                SpecialType.System_Int64 => $"csharp2cuda_i64_from_bits((unsigned long long)({value}))",
                _ => $"({FormatType(target)})({value})"
            };
        }
        return $"({FormatType(target)})({value})";
    }

    private static bool IsNonLocalWriteTarget(ExpressionSyntax target, EmitState state)
    {
        while (target is ParenthesizedExpressionSyntax paren)
            target = paren.Expression;
        if (target is ElementAccessExpressionSyntax elem)
        {
            var baseSym = state.Method.Model.GetSymbolInfo(elem.Expression).Symbol;
            return baseSym is null || !state.LocalArrays.Contains(baseSym);
        }
        if (target is MemberAccessExpressionSyntax member)
        {
            var baseSym = state.Method.Model.GetSymbolInfo(member.Expression).Symbol;
            if (baseSym is ILocalSymbol localSym &&
                state.LocalNames.ContainsKey(localSym) &&
                !state.LocalLists.Contains(localSym) &&
                localSym.Type.IsValueType)
            {
                return false;
            }
            return true;
        }
        var sym = state.Method.Model.GetSymbolInfo(target).Symbol;
        return sym is IFieldSymbol { IsStatic: true } || sym is IParameterSymbol;
    }

    private string LowerElementAccess(ElementAccessExpressionSyntax element, EmitState state, List<string> pre)
    {
        var baseExpr = LowerExpression(element.Expression, state, pre);
        var baseType = state.Method.Model.GetTypeInfo(element.Expression).Type;
        var exprSym = state.Method.Model.GetSymbolInfo(element.Expression).Symbol;
        var line = element.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        if (baseType is IArrayTypeSymbol { Rank: 2 } && element.ArgumentList.Arguments.Count == 2)
        {
            var y = LowerExpression(element.ArgumentList.Arguments[0].Expression, state, pre);
            var x = LowerExpression(element.ArgumentList.Arguments[1].Expression, state, pre);
            state.Method.UsesError = true;
            var code = context.RegisterError("IndexOutOfRangeException", line, "Index was outside the bounds of the array.");
            pre.Add($"if ((unsigned long long)({y}) >= (unsigned long long){baseExpr}_rows || (unsigned long long)({x}) >= (unsigned long long){baseExpr}_columns) {BuildErrorActionStatement(state, code)}");
            return $"{baseExpr}[(long long)({y}) * {baseExpr}_columns + ({x})]";
        }
        var idx = LowerExpression(element.ArgumentList.Arguments[0].Expression, state, pre);
        if (TryLowerExtendedElementAccess(baseType, baseExpr, idx, line, state, out var extElem))
            return extElem;
        if (exprSym is not null && state.LocalLists.Contains(exprSym))
        {
            state.Method.UsesError = true;
            var code = context.RegisterError("ArgumentOutOfRangeException", line, "Index was out of range.");
            pre.Add($"if ((unsigned int)({idx}) >= (unsigned int){baseExpr}.count) {BuildErrorActionStatement(state, code)}");
            return $"{baseExpr}.data[{idx}]";
        }
        if (IsLocalListRefParam(exprSym, state.Method))
        {
            state.Method.UsesError = true;
            var code = context.RegisterError("ArgumentOutOfRangeException", line, "Index was out of range.");
            pre.Add($"if ((unsigned int)({idx}) >= (unsigned int){baseExpr}->count) {BuildErrorActionStatement(state, code)}");
            return $"{baseExpr}->data[{idx}]";
        }
        if (IsInterfaceSequenceParam(exprSym, state.Method))
            EmitInterfaceNullGuard(baseExpr, element.GetLocation(), state, pre);
        if (exprSym is IParameterSymbol paramSym &&
            state.Method.Parameters.Any(p => SymbolEqualityComparer.Default.Equals(p.Symbol, paramSym) && p.Kind == MarkedParamKind.WritableList))
        {
            state.Method.UsesError = true;
            var code = context.RegisterError("ArgumentOutOfRangeException", line, "Index was out of range.");
            pre.Add($"if ((unsigned int)({idx}) >= (unsigned int)(*{baseExpr}_count)) {BuildErrorActionStatement(state, code)}");
            return $"{baseExpr}[{idx}]";
        }
        return $"{baseExpr}[{idx}]";
    }

    private string LowerMemberAccess(MemberAccessExpressionSyntax member, EmitState state, List<string> pre)
    {
        var symbol = state.Method.Model.GetSymbolInfo(member).Symbol;
        if (TryLowerFunctionsMemberAccess(member, symbol, state, pre, out var funcMember))
            return funcMember;
        var memberName = member.Name.Identifier.ValueText;
        if (TryLowerExtendedStaticMemberAccess(member, symbol, memberName, state, out var staticExt))
            return staticExt;
        if (TryLowerStaticFieldOrPropAccess(symbol, out var staticVal))
            return staticVal;
        var targetType = state.Method.Model.GetTypeInfo(member.Expression).Type;
        if (IsUserObjectType(targetType))
            return LowerInstanceMember(member, symbol, state, pre);
        var target = LowerExpression(member.Expression, state, pre);
        if (TryLowerExtendedInstanceMemberAccess(member, symbol, targetType, target, memberName, state, pre, out var instExt))
            return instExt;
        if (CudaMarkedMethodTranspiler.IsNullableType(targetType))
            return LowerNullableMember(member, target, memberName, state, pre);
        if (string.Equals(memberName, "Length", StringComparison.Ordinal) && IsLengthOwner(targetType))
        {
            if (targetType is IArrayTypeSymbol { Rank: 2 })
                return $"((int)((long long){target}_rows * {target}_columns))";
            var exprSym = state.Method.Model.GetSymbolInfo(member.Expression).Symbol;
            if (exprSym is not null && state.LengthNames.TryGetValue(exprSym, out var lenName))
                return lenName;
            return $"{target}_length";
        }
        if (string.Equals(memberName, "Count", StringComparison.Ordinal) && IsCountOwner(targetType))
            return LowerSequenceCountMember(member, target, state, pre);
        return $"{target}.{memberName}";
    }

    private bool TryLowerStaticFieldOrPropAccess(ISymbol? symbol, out string rendered)
    {
        if (symbol is IFieldSymbol { IsStatic: true } staticField)
        {
            if (staticField.HasConstantValue)
            {
                rendered = FormatConstantValue(staticField.ConstantValue, staticField.Type);
                return true;
            }
            if (context.Statics.TryGetValue(staticField, out var entry))
            {
                rendered = entry.Kind is MarkedStaticKind.WrittenParameter or MarkedStaticKind.ComputedParameter && !entry.IsArray
                    ? (entry.Kind == MarkedStaticKind.WrittenParameter ? $"(*{entry.CudaName})" : entry.CudaName)
                    : entry.CudaName;
                return true;
            }
        }
        if (symbol is IPropertySymbol { IsStatic: true } staticProp &&
            context.Statics.TryGetValue(staticProp, out var propEntry))
        {
            rendered = propEntry.CudaName;
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private string LowerSequenceCountMember(MemberAccessExpressionSyntax member, string target, EmitState state, List<string> pre)
    {
        var exprSym = state.Method.Model.GetSymbolInfo(member.Expression).Symbol;
        if (exprSym is not null && state.LocalLists.Contains(exprSym))
            return $"{target}.count";
        if (IsLocalListRefParam(exprSym, state.Method))
            return $"{target}->count";
        if (IsInterfaceSequenceParam(exprSym, state.Method))
        {
            EmitInterfaceNullGuard(target, member.GetLocation(), state, pre);
            return $"{target}_length";
        }
        if (exprSym is IParameterSymbol paramSym)
        {
            foreach (var p in state.Method.Parameters)
            {
                if (SymbolEqualityComparer.Default.Equals(p.Symbol, paramSym) && p.Kind == MarkedParamKind.WritableList)
                    return $"(*{target}_count)";
            }
        }
        return $"{target}_length";
    }

    private string LowerNullableMember(MemberAccessExpressionSyntax member, string target, string memberName, EmitState state, List<string> pre)
    {
        state.Method.UsesNullable = true;
        context.UsesNullable = true;
        if (string.Equals(memberName, "HasValue", StringComparison.Ordinal))
            return $"({target}).has_value";
        if (string.Equals(memberName, "Value", StringComparison.Ordinal))
        {
            state.Method.UsesError = true;
            var code = context.RegisterError("InvalidOperationException", member.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Nullable object must have a value.");
            pre.Add($"if (!({target}).has_value) {BuildErrorActionStatement(state, code)}");
            return $"({target}).value";
        }
        return $"{target}.{memberName}";
    }

    private static bool IsLengthOwner(ITypeSymbol? type) =>
        type is IArrayTypeSymbol ||
        type?.SpecialType == SpecialType.System_String ||
        CudaMarkedMethodTranspiler.IsSequenceType(type, out _);

    private static bool IsCountOwner(ITypeSymbol? type) =>
        type is INamedTypeSymbol { TypeArguments.Length: 1 } named &&
        string.Equals(named.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal) &&
        named.Name is "List" or "IReadOnlyList" or "IList";

    private string LowerInvocation(InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        if (state.Method.Model.GetSymbolInfo(invocation).Symbol is not IMethodSymbol method)
        {
            if (ShouldTryDelegateInvocation(invocation, null, state) &&
                TryLowerDelegateInvocation(invocation, state, pre, out var fallbackDelCall))
            {
                return fallbackDelCall;
            }
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedCall,
                invocation.GetLocation(),
                invocation.Expression.ToString()));
            return "0";
        }
        if (TryLowerExtendedInvocation(invocation, method, state, pre, out var extCall))
            return extCall;
        if (TryLowerCommonFrameworkInvocation(invocation, method, state, pre, out var frameworkCall))
            return frameworkCall;
        return LowerStandardMarkedInvocation(invocation, method, state, pre);
    }

    private string LowerStandardMarkedInvocation(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        EmitState state,
        List<string> pre)
    {
        var typeName = method.ContainingType?.ToDisplayString();
        if (typeName is "System.Math" or "System.MathF")
            return LowerExactMath(method, invocation, state, pre);
        if (method.ContainingType?.SpecialType is SpecialType.System_Double or SpecialType.System_Single)
            return LowerFloatPredicate(method, invocation, state, pre, method.ContainingType.SpecialType == SpecialType.System_Double);
        if (string.Equals(typeName, "System.ArgumentNullException", StringComparison.Ordinal))
            return LowerThrowIfNull(invocation, state, pre);
        if (string.Equals(typeName, "System.ArgumentOutOfRangeException", StringComparison.Ordinal))
            return LowerThrowIfRange(method, invocation, state, pre);
        if (method.ContainingType?.SpecialType == SpecialType.System_Array &&
            string.Equals(method.Name, "GetLength", StringComparison.Ordinal) &&
            invocation.Expression is MemberAccessExpressionSyntax ma)
        {
            var arr = LowerExpression(ma.Expression, state, pre);
            var dim = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
            return string.Equals(dim, "0", StringComparison.Ordinal) ? $"{arr}_rows" : $"{arr}_columns";
        }
        if (method.ContainingType?.SpecialType == SpecialType.System_Array)
            return LowerArrayHelper(method, invocation, state, pre);
        if (string.Equals(typeName, "System.Threading.Interlocked", StringComparison.Ordinal))
            return LowerInterlocked(method, invocation, state, pre);
        if (CudaMarkedMethodTranspiler.IsNullableType(method.ContainingType) &&
            string.Equals(method.Name, "GetValueOrDefault", StringComparison.Ordinal) &&
            invocation.Expression is MemberAccessExpressionSyntax nma)
        {
            var target = LowerExpression(nma.Expression, state, pre);
            state.Method.UsesNullable = true;
            context.UsesNullable = true;
            var fallback = invocation.ArgumentList.Arguments.Count == 1
                ? LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre)
                : "{}";
            return $"(({target}).has_value ? ({target}).value : ({fallback}))";
        }
        if (CudaMarkedMethodTranspiler.IsListType(method.ContainingType))
            return LowerListCall(method, invocation, state, pre);
        if (context.CallTargets.TryGetValue((state.Method.Symbol, state.Method.SpecializationKey, invocation), out var specializedPlan))
            return LowerUserCall(specializedPlan, invocation, state, pre);
        if (!method.IsStatic && IsUserObjectType(method.ContainingType))
            return LowerInstanceCall(method, invocation, state, pre);
        if (context.Methods.TryGetValue(method, out var targetPlan))
            return LowerUserCall(targetPlan, invocation, state, pre);
        if (TryLowerFunctionsInvocation(invocation, method, state, pre, out var funcCall))
            return funcCall;

        context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "no emitter lowering exists for this call", "Call it outside the marked method");
        return "0";
    }

    private string LowerExactMath(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var isDouble = string.Equals(method.ContainingType?.ToDisplayString(), "System.Math", StringComparison.Ordinal);
        var rawArgs = invocation.ArgumentList.Arguments;
        var args = new string[rawArgs.Count];
        for (var i = 0; i < rawArgs.Count; i++)
            args[i] = LowerExpression(rawArgs[i].Expression, state, pre);
        if (TryLowerCommonMathMethod(method, invocation, args, isDouble, state, pre, out var commonMath))
            return commonMath;
        switch (method.Name)
        {
            case "Sqrt": return $"{(isDouble ? "__dsqrt_rn" : "__fsqrt_rn")}({args[0]})";
            case "Floor": return $"{(isDouble ? "floor" : "floorf")}({args[0]})";
            case "Ceiling": return $"{(isDouble ? "ceil" : "ceilf")}({args[0]})";
            case "FusedMultiplyAdd": return $"{(isDouble ? "fma" : "fmaf")}({args[0]}, {args[1]}, {args[2]})";
            case "Min":
            case "Max":
                return LowerMathMinMax(method, invocation, args, state, pre);
            default:
                context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "unsupported exact math intrinsic", "Use Supprocom.CSharp2CUDA.Functions if CUDA rounding is intended");
                return "0";
        }
    }

    private string LowerFloatPredicate(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre, bool isDouble)
    {
        var x = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
        switch (isDouble, method.Name)
        {
            case (_, "IsNaN"): return $"isnan({x})";
            case (_, "IsInfinity"): return $"isinf({x})";
            case (_, "IsFinite"): return $"isfinite({x})";
            case (true, "IsPositiveInfinity"): return $"(((unsigned long long)__double_as_longlong({x})) == 0x7FF0000000000000ull)";
            case (false, "IsPositiveInfinity"): return $"(((unsigned int)__float_as_int({x})) == 0x7F800000u)";
            case (true, "IsNegativeInfinity"): return $"(((unsigned long long)__double_as_longlong({x})) == 0xFFF0000000000000ull)";
            case (false, "IsNegativeInfinity"): return $"(((unsigned int)__float_as_int({x})) == 0xFF800000u)";
            case (true, "IsNegative"): return $"((__double_as_longlong({x})) < 0ll)";
            case (false, "IsNegative"): return $"((__float_as_int({x})) < 0)";
            case (true, "IsNormal"): return $"(((((unsigned long long)__double_as_longlong({x}) & 0x7FFFFFFFFFFFFFFFull) - 0x0010000000000000ull) < (0x7FF0000000000000ull - 0x0010000000000000ull)))";
            case (false, "IsNormal"): return $"(((((unsigned int)__float_as_int({x}) & 0x7FFFFFFFu) - 0x00800000u) < (0x7F800000u - 0x00800000u)))";
            case (true, "IsSubnormal"): return $"(((((unsigned long long)__double_as_longlong({x}) & 0x7FFFFFFFFFFFFFFFull) - 1ull) < (0x0010000000000000ull - 1ull)))";
            case (false, "IsSubnormal"): return $"(((((unsigned int)__float_as_int({x}) & 0x7FFFFFFFu) - 1u) < (0x00800000u - 1u)))";
            default:
                context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "unsupported floating-point predicate", "Use a supported IEEE 754 predicate");
                return "false";
        }
    }

    private string LowerThrowIfNull(InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var arg = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        state.Method.UsesError = true;
        var code = context.RegisterError("ArgumentNullException", line, "Value cannot be null.");
        pre.Add($"if ({arg} == nullptr) {BuildErrorActionStatement(state, code)}");
        return string.Empty;
    }

    private string LowerThrowIfRange(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var aExpr = invocation.ArgumentList.Arguments[0].Expression;
        var aType = ResolveExpressionType(aExpr, state);
        if (aType is null)
        {
            ReportUnresolvedExpressionType(aExpr, "guard argument has no resolved type", "Add an explicit type to the guard argument", state);
            return string.Empty;
        }
        var isDouble = aType.SpecialType == SpecialType.System_Double;
        var isFloat = aType.SpecialType == SpecialType.System_Single;
        var aRaw = LowerExpression(aExpr, state, pre);
        var aTemp = state.NextTemp("c2c_a");
        pre.Add($"{FormatType(aType)} {aTemp} = {aRaw};");
        var b = "0";
        if (invocation.ArgumentList.Arguments.Count >= 2)
        {
            var bExpr = invocation.ArgumentList.Arguments[1].Expression;
            var bType = ResolveExpressionType(bExpr, state);
            if (bType is null)
            {
                ReportUnresolvedExpressionType(bExpr, "guard argument has no resolved type", "Add an explicit type to the guard argument", state);
                return string.Empty;
            }
            var bRaw = LowerExpression(bExpr, state, pre);
            var bTemp = state.NextTemp("c2c_b");
            pre.Add($"{FormatType(bType)} {bTemp} = {bRaw};");
            b = bTemp;
        }
        var cond = isDouble || isFloat
            ? BuildFloatingThrowIfCondition(method, invocation.GetLocation(), aTemp, b, isDouble, state)
            : BuildIntegerThrowIfCondition(method, invocation.GetLocation(), aTemp, b, state);
        if (cond is null)
            return string.Empty;
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        state.Method.UsesError = true;
        var code = context.RegisterError("ArgumentOutOfRangeException", line, method.Name);
        pre.Add($"if ({cond}) {BuildErrorActionStatement(state, code)}");
        return string.Empty;
    }

    private string? BuildFloatingThrowIfCondition(IMethodSymbol method, Location location, string a, string b, bool isDouble, EmitState state)
    {
        context.UsesFloatCompareHelpers = true;
        var p = isDouble ? "f64" : "f32";
        var zero = isDouble ? "0.0" : "0.0f";
        switch (method.Name)
        {
            case "ThrowIfNegative": return $"csharp2cuda_{p}_is_negative({a})";
            case "ThrowIfNegativeOrZero": return $"(csharp2cuda_{p}_is_negative({a}) || ({a}) == {zero})";
            case "ThrowIfZero": return $"(({a}) == {zero})";
            case "ThrowIfEqual": return $"csharp2cuda_{p}_equals({a}, {b})";
            case "ThrowIfNotEqual": return $"(!csharp2cuda_{p}_equals({a}, {b}))";
            case "ThrowIfGreaterThan": return $"(csharp2cuda_{p}_compare_to({a}, {b}) > 0)";
            case "ThrowIfGreaterThanOrEqual": return $"(csharp2cuda_{p}_compare_to({a}, {b}) >= 0)";
            case "ThrowIfLessThan": return $"(csharp2cuda_{p}_compare_to({a}, {b}) < 0)";
            case "ThrowIfLessThanOrEqual": return $"(csharp2cuda_{p}_compare_to({a}, {b}) <= 0)";
            default:
                context.RefuseMethod(method, state.Method.Symbol, location, "unsupported ArgumentOutOfRangeException guard", "Use a supported ThrowIf helper");
                return null;
        }
    }

    private string? BuildIntegerThrowIfCondition(IMethodSymbol method, Location location, string a, string b, EmitState state)
    {
        switch (method.Name)
        {
            case "ThrowIfNegative": return $"({a}) < 0";
            case "ThrowIfNegativeOrZero": return $"({a}) <= 0";
            case "ThrowIfZero": return $"({a}) == 0";
            case "ThrowIfEqual": return $"({a}) == ({b})";
            case "ThrowIfNotEqual": return $"({a}) != ({b})";
            case "ThrowIfGreaterThan": return $"({a}) > ({b})";
            case "ThrowIfGreaterThanOrEqual": return $"({a}) >= ({b})";
            case "ThrowIfLessThan": return $"({a}) < ({b})";
            case "ThrowIfLessThanOrEqual": return $"({a}) <= ({b})";
            default:
                context.RefuseMethod(method, state.Method.Symbol, location, "unsupported ArgumentOutOfRangeException guard", "Use a supported ThrowIf helper");
                return null;
        }
    }

    private string LowerArrayHelper(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var arrExpr = UnwrapParens(invocation.ArgumentList.Arguments[0].Expression);
        var arr = LowerExpression(arrExpr, state, pre);
        var arrSym = state.Method.Model.GetSymbolInfo(arrExpr).Symbol;
        var skipWrite = state.SkipNonLocalWrites && (arrSym is null || !state.LocalArrays.Contains(arrSym));
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        state.Method.UsesError = true;
        var nullCode = context.RegisterError("ArgumentNullException", line, "Value cannot be null.");
        pre.Add($"if ({arr} == nullptr) {BuildErrorActionStatement(state, nullCode)}");
        var idx = state.NextTemp("c2c_i");
        if (string.Equals(method.Name, "Clear", StringComparison.Ordinal))
        {
            if (invocation.ArgumentList.Arguments.Count == 1)
            {
                if (!skipWrite)
                    pre.Add($"for (int {idx} = 0; {idx} < {arr}_length; {idx}++) {arr}[{idx}] = {{}};");
                return string.Empty;
            }
            var start = LowerExpression(invocation.ArgumentList.Arguments[1].Expression, state, pre);
            var count = LowerExpression(invocation.ArgumentList.Arguments[2].Expression, state, pre);
            var code = context.RegisterError("ArgumentOutOfRangeException", line, "Array.Clear range is out of bounds.");
            pre.Add($"if (({start}) < 0 || ({count}) < 0 || (long long)({start}) + ({count}) > {arr}_length) {BuildErrorActionStatement(state, code)}");
            if (!skipWrite)
                pre.Add($"for (int {idx} = 0; {idx} < ({count}); {idx}++) {arr}[({start}) + {idx}] = {{}};");
            return string.Empty;
        }
        var value = LowerExpression(invocation.ArgumentList.Arguments[1].Expression, state, pre);
        if (invocation.ArgumentList.Arguments.Count == 2)
        {
            if (!skipWrite)
                pre.Add($"for (int {idx} = 0; {idx} < {arr}_length; {idx}++) {arr}[{idx}] = {value};");
            return string.Empty;
        }
        var fStart = LowerExpression(invocation.ArgumentList.Arguments[2].Expression, state, pre);
        var fCount = LowerExpression(invocation.ArgumentList.Arguments[3].Expression, state, pre);
        var fCode = context.RegisterError("ArgumentOutOfRangeException", line, "Array.Fill range is out of bounds.");
        pre.Add($"if (({fStart}) < 0 || ({fCount}) < 0 || (long long)({fStart}) + ({fCount}) > {arr}_length) {BuildErrorActionStatement(state, fCode)}");
        if (!skipWrite)
            pre.Add($"for (int {idx} = 0; {idx} < ({fCount}); {idx}++) {arr}[({fStart}) + {idx}] = {value};");
        return string.Empty;
    }

    private string LowerInterlocked(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var targetExpr = invocation.ArgumentList.Arguments[0].Expression;
        var targetType = state.Method.Model.GetTypeInfo(targetExpr).Type;
        if (targetType?.SpecialType is not (SpecialType.System_Int32 or SpecialType.System_Int64))
        {
            context.RefuseMethod(
                method,
                state.Method.Symbol,
                invocation.GetLocation(),
                $"Interlocked on '{targetType?.ToDisplayString()}' has no CUDA translation",
                "Use int or long with Interlocked");
            return "0";
        }
        var target = LowerExpression(targetExpr, state, pre);
        var is64 = targetType.SpecialType == SpecialType.System_Int64;
        var p = is64 ? "i64" : "i32";
        context.UsesIntHelpers = true;
        switch (method.Name)
        {
            case "Increment": return $"csharp2cuda_{p}_pre_inc({target})";
            case "Decrement": return $"csharp2cuda_{p}_pre_dec({target})";
            case "Add": return $"csharp2cuda_{p}_add_assign({target}, {LowerExpression(invocation.ArgumentList.Arguments[1].Expression, state, pre)})";
            default:
                context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "unsupported Interlocked operation", "Use Increment, Decrement, or Add");
                return "0";
        }
    }

    private string LowerUserCall(MarkedMethodPlan target, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var args = new List<string>();
        for (var i = 0; i < invocation.ArgumentList.Arguments.Count && i < target.Parameters.Length; i++)
        {
            var argExpr = invocation.ArgumentList.Arguments[i].Expression;
            var lowered = LowerExpression(argExpr, state, pre);
            lowered = ConvertValueForTargetType(lowered, argExpr, target.Parameters[i].ElementType, state, pre);
            AppendUserCallArg(target.Parameters[i].Kind, argExpr, lowered, state, args);
        }
        foreach (var s in context.GetUsedStatics(target).Where(static x => x.Kind != MarkedStaticKind.LiteralDeviceConst))
        {
            args.Add(s.CudaName);
            if (s.IsArray)
                args.Add($"{s.CudaName}_length");
        }
        if (target.UsesMemoryArena)
        {
            args.Add("memory");
            args.Add("memory_length");
            args.Add(state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used");
        }
        if (target.UsesError)
            args.Add("error");
        var call = $"{target.EmittedName}({string.Join(", ", args)})";
        if (target.UsesError && state.TryFrames.Count > 0)
        {
            var frame = state.TryFrames.Peek();
            var isVoid = target.Symbol.ReturnsVoid;
            var callTemp = isVoid ? string.Empty : state.NextTemp("c2c_call");
            pre.Add(isVoid ? $"{call};" : $"{FormatType(target.Symbol.ReturnType)} {callTemp} = {call};");
            pre.Add($"if (error != nullptr && error->code != 0) {{ {frame.ErrorVar} = error->code; goto {frame.CatchLabel}; }}");
            return callTemp;
        }
        return call;
    }

    private string LowerIsPattern(IsPatternExpressionSyntax isPattern, EmitState state, List<string> pre)
    {
        if (isPattern.Pattern is DeclarationPatternSyntax declPat &&
            state.Method.Model.GetTypeInfo(declPat.Type).Type is { } declType &&
            declType is INamedTypeSymbol dnt && context.ClassPlans.TryGetValue(dnt, out var dp) && dp.IsPolymorphic)
        {
            string? bound = null;
            if (declPat.Designation is SingleVariableDesignationSyntax sv &&
                state.Method.Model.GetDeclaredSymbol(sv) is ILocalSymbol local)
            {
                bound = state.RegisterLocal(local);
            }
            return LowerHierarchyTypeCheck(isPattern.Expression, declType, bound, state, pre);
        }
        if (isPattern.Pattern is TypePatternSyntax typePat &&
            state.Method.Model.GetTypeInfo(typePat.Type).Type is { } patType &&
            patType is INamedTypeSymbol pnt && context.ClassPlans.TryGetValue(pnt, out var pp) && pp.IsPolymorphic)
        {
            return LowerHierarchyTypeCheck(isPattern.Expression, patType, null, state, pre);
        }
        var target = LowerExpression(isPattern.Expression, state, pre);
        var targetType = state.Method.Model.GetTypeInfo(isPattern.Expression).Type;
        return LowerPattern(isPattern.Pattern, target, targetType, state, pre);
    }

    private string LowerPattern(PatternSyntax pattern, string target, ITypeSymbol? targetType, EmitState state, List<string> pre)
    {
        switch (pattern)
        {
            case ConstantPatternSyntax constant:
                if (constant.Expression.IsKind(SyntaxKind.NullLiteralExpression) &&
                    CudaMarkedMethodTranspiler.IsNullableType(targetType))
                {
                    return $"(!({target}).has_value)";
                }
                return $"(({target}) == ({LowerExpression(constant.Expression, state, pre)}))";
            case RelationalPatternSyntax rel:
                return $"(({target}) {rel.OperatorToken.Text} ({LowerExpression(rel.Expression, state, pre)}))";
            case UnaryPatternSyntax { Pattern: var inner } unary when unary.OperatorToken.IsKind(SyntaxKind.NotKeyword):
                return $"(!({LowerPattern(inner, target, targetType, state, pre)}))";
            case BinaryPatternSyntax binary:
                var op = binary.OperatorToken.IsKind(SyntaxKind.AndKeyword) ? "&&" : "||";
                return $"(({LowerPattern(binary.Left, target, targetType, state, pre)}) {op} ({LowerPattern(binary.Right, target, targetType, state, pre)}))";
            case RecursivePatternSyntax { PropertyPatternClause: { } clause }:
                if (clause.Subpatterns.Count == 0)
                    return "true";
                var checks = clause.Subpatterns.Select(sub =>
                {
                    var propName = sub.ExpressionColon?.Expression.ToString() ??
                        sub.NameColon?.Name.Identifier.ValueText ??
                        string.Empty;
                    var access = CudaMarkedMethodTranspiler.IsNullableType(targetType) &&
                        string.Equals(propName, "HasValue", StringComparison.Ordinal)
                        ? $"({target}).has_value"
                        : $"({target}).{propName}";
                    var propType = targetType?.GetMembers(propName)
                        .Select(static m => m is IPropertySymbol p ? p.Type : m is IFieldSymbol f ? f.Type : null)
                        .FirstOrDefault(static t => t is not null);
                    return LowerPattern(sub.Pattern, access, propType, state, pre);
                });
                return $"({string.Join(" && ", checks)})";
            default:
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedPattern,
                    pattern.GetLocation(),
                    pattern.Kind().ToString()));
                return "false";
        }
    }

    private void PrepareRecursionLowering()
    {
        recursionAnalysis = MarkedRecursionLowerer.Analyze(context);
        for (var i = 0; i < recursionAnalysis.RecursiveComponents.Length; i++)
        {
            var component = recursionAnalysis.RecursiveComponents[i];
            if (!component.IsMutual)
                continue;
            var mutual = MarkedRecursionLowerer.LowerMutualComponent(component, context, FormatType);
            ApplyRecursionFlags(null, mutual);
            if (!string.IsNullOrWhiteSpace(mutual.FrameStructDefinition))
                recursionFrameDefs.Add(mutual.FrameStructDefinition);
            if (!string.IsNullOrWhiteSpace(mutual.DispatcherDefinition))
                recursionDispatcherDefs.Add(mutual.DispatcherDefinition);
        }
    }

    private void RenderAllMethods()
    {
        foreach (var method in context.Methods.Values)
        {
            if (!ShouldSkipStandaloneMethod(method))
                RenderMethod(method);
        }
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
            RenderMethod(context.EmittedSpecializations[i]);
    }

    private void RenderRecursiveMethod(MarkedMethodPlan method)
    {
        var lowered = MarkedRecursionLowerer.LowerMethod(method, recursionAnalysis!, context, FormatType);
        ApplyRecursionFlags(method, lowered);
        if (!string.IsNullOrWhiteSpace(lowered.FrameStructDefinition))
            recursionFrameDefs.Add(lowered.FrameStructDefinition);
        if (!string.IsNullOrWhiteSpace(lowered.DispatcherDefinition))
            recursionDispatcherDefs.Add(lowered.DispatcherDefinition);
        method.RenderedBody = lowered.LoweredBody;
    }

    private void ApplyRecursionFlags(MarkedMethodPlan? method, MarkedRecursionLowerer.RecursionLowerResult lowered)
    {
        if (lowered.UsesStackHelper)
            usesRecursionStackHelper = true;
        if (lowered.UsesDivHelpers)
            usesRecursionDivHelpers = true;
        if (lowered.UsesIntHelpers)
            context.UsesIntHelpers = true;
        if (lowered.UsesMemoryArena)
        {
            context.UsesMemoryArena = true;
            if (method is not null)
                method.UsesMemoryArena = true;
        }
        if (lowered.UsesError && method is not null)
            method.UsesError = true;
    }

    private (string Protos, string Defs) BuildLambdaSections()
    {
        var active = lambdaAnalysis ?? context.LambdaAnalysis;
        if (active is null || (active.Lambdas.Count == 0 && active.HelperSpecializations.Count == 0))
            return (string.Empty, string.Empty);
        SetLambdaAnalysis(active);
        return (BuildLambdaPrototypes(includeAllLambdas: false), BuildLambdaDefinitions(includeAllLambdas: false));
    }

    private MarkedGenericMathSpecializer.GenericMathCatalog GetActiveGenericMathCatalog() =>
        context.GenericMathCatalog ?? MarkedGenericMathSpecializer.GetCatalog(context);

    private List<string> RenderMonomorphizedGenericMethods()
    {
        var catalog = GetActiveGenericMathCatalog();
        var specs = catalog.OrderedSpecializations;
        if (specs.Count == 0)
            return [];
        var beforeFlags = new Dictionary<MarkedGenericMathSpecializer.GenericSpecializationPlan, (bool, bool, bool)>(specs.Count);
        var rendered = new List<(MarkedGenericMathSpecializer.GenericSpecializationPlan Plan, string Def)>(specs.Count);
        foreach (ref readonly var spec in CollectionsMarshal.AsSpan(specs))
        {
            beforeFlags[spec] = (spec.UsesError, spec.UsesMemoryArena, spec.UsesNullable);
            rendered.Add((spec, EmitMonomorphizedMethod(spec)));
        }
        PropagateGenericSpecializationFlags(catalog);
        if (!context.HasErrors())
            ReRenderDirtyMonomorphizations(catalog, beforeFlags, rendered);
        var defs = new List<string>(rendered.Count);
        for (var i = 0; i < rendered.Count; i++)
            defs.Add(rendered[i].Def);
        return defs;
    }

    private void ReRenderDirtyMonomorphizations(
        MarkedGenericMathSpecializer.GenericMathCatalog catalog,
        Dictionary<MarkedGenericMathSpecializer.GenericSpecializationPlan, (bool, bool, bool)> beforeFlags,
        List<(MarkedGenericMathSpecializer.GenericSpecializationPlan Plan, string Def)> rendered)
    {
        var changed = new HashSet<MarkedGenericMathSpecializer.GenericSpecializationPlan>();
        foreach (ref readonly var spec in CollectionsMarshal.AsSpan(catalog.OrderedSpecializations))
        {
            if (beforeFlags[spec] != (spec.UsesError, spec.UsesMemoryArena, spec.UsesNullable))
                changed.Add(spec);
        }
        if (changed.Count == 0)
            return;
        for (var i = 0; i < rendered.Count; i++)
        {
            var spec = rendered[i].Plan;
            if (changed.Contains(spec))
                rendered[i] = (spec, EmitMonomorphizedMethod(spec));
        }
    }

    private void EmitInterfaceDeclarationsIfNeeded()
    {
        var catalog = GetActiveGenericMathCatalog();
        if (catalog.OrderedInterfaces.Count > 0)
            EmitInterfaceDeclarations(builder);
    }

    private void EmitMonomorphizedPrototypesIfNeeded()
    {
        var catalog = GetActiveGenericMathCatalog();
        if (catalog.OrderedSpecializations.Count > 0)
            EmitMonomorphizedPrototypes(builder);
    }

    private void EmitMonomorphizedDefinitions(List<string> defs)
    {
        for (var i = 0; i < defs.Count; i++)
            builder.Append(defs[i]);
    }

    private void EmitRecursionFrameStructs()
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (var i = 0; i < recursionFrameDefs.Count; i++)
        {
            var def = recursionFrameDefs[i];
            if (seen.Add(def))
                builder.Append(NormalizeNewLines(def)).Append(nl).Append(nl);
        }
        foreach (var entry in context.RecursionHelpers)
        {
            var val = entry.Value;
            if (!string.IsNullOrWhiteSpace(val) &&
                val.Contains('{', StringComparison.Ordinal) &&
                seen.Add(val))
            {
                builder.Append(NormalizeNewLines(val)).Append(nl).Append(nl);
            }
        }
    }

    private void EmitRecursionDispatchers()
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (var i = 0; i < recursionDispatcherDefs.Count; i++)
        {
            var def = recursionDispatcherDefs[i];
            if (seen.Add(def))
                builder.Append(NormalizeNewLines(def)).Append(nl).Append(nl);
        }
    }

    private string FormatConstantValue(object? value, ITypeSymbol? type)
    {
        if (value is string strVal)
        {
            context.UsesStringHelper = true;
            usedStringHelpers |= MarkedStringHelpers.StringHelperKind.Core;
            return stringLiteralPool.GetOrAdd(strVal).ValueExpression;
        }
        if (value is null && MarkedStringHelpers.IsStringType(type))
        {
            context.UsesStringHelper = true;
            usedStringHelpers |= MarkedStringHelpers.StringHelperKind.Core;
            return "csharp2cuda_string_null()";
        }
        if (MarkedNumericTypes.TryFormatLiteral(value, type, forStaticInitializer: false, out var numLit))
        {
            RecordExtendedNumericHelper(ResolveExtendedNumericKindFromValue(value, type));
            return numLit;
        }
        return MarkedLiteralFormatter.Format(value, type);
    }

    private static bool IsDictionaryType(ITypeSymbol? type, out ITypeSymbol keyType, out ITypeSymbol valueType)
    {
        if (type is INamedTypeSymbol { TypeArguments.Length: 2, Name: "Dictionary" } named &&
            string.Equals(named.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal))
        {
            keyType = named.TypeArguments[0];
            valueType = named.TypeArguments[1];
            return true;
        }
        keyType = null!;
        valueType = null!;
        return false;
    }

    private static bool IsHashSetType(ITypeSymbol? type, out ITypeSymbol elemType)
    {
        if (type is INamedTypeSymbol { TypeArguments.Length: 1, Name: "HashSet" } named &&
            string.Equals(named.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal))
        {
            elemType = named.TypeArguments[0];
            return true;
        }
        elemType = null!;
        return false;
    }

    private static bool IsKeyValuePairType(ITypeSymbol? type, out ITypeSymbol keyType, out ITypeSymbol valueType)
    {
        if (type is INamedTypeSymbol { TypeArguments.Length: 2, Name: "KeyValuePair" } named &&
            string.Equals(named.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal))
        {
            keyType = named.TypeArguments[0];
            valueType = named.TypeArguments[1];
            return true;
        }
        keyType = null!;
        valueType = null!;
        return false;
    }

    private void RecordExtendedNumericHelper(MarkedNumericTypes.NumericTypeKind kind)
    {
        switch (kind)
        {
            case MarkedNumericTypes.NumericTypeKind.Decimal:
                context.UsesDecimalHelper = true;
                break;
            case MarkedNumericTypes.NumericTypeKind.Half:
                context.UsesHalfHelper = true;
                break;
            case MarkedNumericTypes.NumericTypeKind.Int128:
            case MarkedNumericTypes.NumericTypeKind.UInt128:
                context.UsesInt128ExtendedHelper = true;
                break;
            case MarkedNumericTypes.NumericTypeKind.Complex:
                usesComplexHelper = true;
                break;
            case MarkedNumericTypes.NumericTypeKind.BigInteger:
                usesBigIntegerHelper = true;
                break;
            case MarkedNumericTypes.NumericTypeKind.Vector64:
            case MarkedNumericTypes.NumericTypeKind.Vector128:
            case MarkedNumericTypes.NumericTypeKind.Vector256:
            case MarkedNumericTypes.NumericTypeKind.Vector:
                usesVectorHelper = true;
                break;
        }
    }

    private static MarkedNumericTypes.NumericTypeKind ResolveExtendedNumericKindFromValue(object? value, ITypeSymbol? type) =>
        value switch
        {
            decimal => MarkedNumericTypes.NumericTypeKind.Decimal,
            Half => MarkedNumericTypes.NumericTypeKind.Half,
            Int128 => MarkedNumericTypes.NumericTypeKind.Int128,
            UInt128 => MarkedNumericTypes.NumericTypeKind.UInt128,
            _ => MarkedNumericTypes.ClassifyType(type)
        };

    private static MarkedNumericTypes.NumericTypeKind ResolveExtendedNumericKind(
        ITypeSymbol? resultType,
        ITypeSymbol? leftType,
        ITypeSymbol? rightType)
    {
        var r = MarkedNumericTypes.ClassifyType(resultType);
        if (r != MarkedNumericTypes.NumericTypeKind.None)
            return r;
        var l = MarkedNumericTypes.ClassifyType(leftType);
        return l != MarkedNumericTypes.NumericTypeKind.None ? l : MarkedNumericTypes.ClassifyType(rightType);
    }

    private void EmitLocalFunctionStatement(LocalFunctionStatementSyntax localFunc, EmitState state, string indent)
    {
        if (state.Method.Model.GetDeclaredSymbol(localFunc) is not IMethodSymbol sym)
            return;
        var name = state.RegisterLocal(sym);
        var paramList = new List<string>(sym.Parameters.Length);
        foreach (var param in sym.Parameters)
        {
            var pType = FormatType(param.Type);
            paramList.Add(param.RefKind is RefKind.Ref or RefKind.Out ? $"{pType}& {param.Name}" : $"{pType} {param.Name}");
        }
        var retType = FormatType(sym.ReturnType);
        var bodySb = new StringBuilder();
        var innerState = CreateLocalFunctionState(sym, state, bodySb);
        if (localFunc.Body is { } block)
        {
            EmitStatements(block.Statements, innerState, indent + "    ");
        }
        else if (localFunc.ExpressionBody?.Expression is { } expr)
        {
            var pre = new List<string>();
            var rendered = LowerExpression(expr, innerState, pre);
            EmitPre(pre, innerState, indent + "    ");
            if (sym.ReturnsVoid)
                bodySb.Append(indent).Append("    ").Append(rendered).Append(';').Append(nl);
            else
                bodySb.Append(indent).Append("    return ").Append(rendered).Append(';').Append(nl);
        }
        PropagateInlineStateEffects(innerState, state);
        state.Body.Append(indent).Append("auto ").Append(name).Append(" = [&](")
            .Append(string.Join(", ", paramList)).Append(") -> ").Append(retType).Append(nl)
            .Append(indent).Append('{').Append(nl).Append(bodySb).Append(indent).Append("};").Append(nl);
    }

    private EmitState CreateLocalFunctionState(IMethodSymbol localFunc, EmitState outerState, StringBuilder bodySb)
    {
        var synthetic = new MarkedMethodPlan(
            localFunc,
            SyntaxFactory.MethodDeclaration(SyntaxFactory.PredefinedType(SyntaxFactory.Token(SyntaxKind.VoidKeyword)), localFunc.Name),
            outerState.Method.Model,
            localFunc.Name,
            isEntryPoint: false,
            [],
            localFunc.ReturnsVoid ? MarkedReturnKind.Void : MarkedReturnKind.Scalar,
            localFunc.ReturnsVoid ? null : localFunc.ReturnType,
            [])
        {
            UsesError = outerState.Method.UsesError,
            UsesMemoryArena = outerState.Method.UsesMemoryArena
        };
        var reserved = BuildReservedNames(outerState.Method);
        foreach (var v in outerState.LocalNames.Values)
            reserved.Add(v);
        var child = new EmitState(synthetic, bodySb, reserved);
        CopyEmitStateMaps(outerState, child);
        foreach (var param in localFunc.Parameters)
            child.Aliases[param] = param.Name;
        return child;
    }

    private bool TryEmitDictionaryOrHashSetLocal(
        LocalDeclarationStatementSyntax localDecl,
        ILocalSymbol local,
        VariableDeclaratorSyntax variable,
        EmitState state,
        string indent,
        List<string> pre)
    {
        if (variable.Initializer?.Value is not BaseObjectCreationExpressionSyntax create)
            return false;
        if (IsDictionaryType(local.Type, out var keyType, out var valueType))
        {
            EmitDictionaryLocal(localDecl, local, keyType, valueType, create, state, indent, pre);
            return true;
        }
        if (IsHashSetType(local.Type, out var elemType))
        {
            EmitHashSetLocal(localDecl, local, elemType, create, state, indent, pre);
            return true;
        }
        return false;
    }

    private void EmitDictionaryLocal(
        LocalDeclarationStatementSyntax localDecl,
        ILocalSymbol local,
        ITypeSymbol keyType,
        ITypeSymbol valueType,
        BaseObjectCreationExpressionSyntax create,
        EmitState state,
        string indent,
        List<string> pre)
    {
        context.UsesDictionaryHelper = true;
        var cudaName = state.RegisterLocal(local);
        var kType = FormatType(keyType);
        var vType = FormatType(valueType);
        if (create.ArgumentList is { Arguments.Count: 1 } argList)
        {
            var cap = LowerExpression(argList.Arguments[0].Expression, state, pre);
            EmitPre(pre, state, indent);
            state.Method.UsesMemoryArena = true;
            state.Method.UsesError = true;
            context.UsesMemoryArena = true;
            var line = localDecl.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            var negCode = context.RegisterError("ArgumentOutOfRangeException", line, "Capacity cannot be negative.");
            var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for dictionary allocation.");
            var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
            state.Body.Append(indent).Append("csharp2cuda_dict<").Append(kType).Append(", ").Append(vType).Append("> ")
                .Append(cudaName).Append(" = csharp2cuda_dict_with_capacity<").Append(kType).Append(", ").Append(vType)
                .Append(">(").Append(cap).Append(", memory, memory_length, ").Append(memUsed).Append(", error, ")
                .Append(negCode.ToString(CultureInfo.InvariantCulture)).Append(", ")
                .Append(oomCode.ToString(CultureInfo.InvariantCulture)).Append(");").Append(nl);
        }
        else
        {
            state.Body.Append(indent).Append("csharp2cuda_dict<").Append(kType).Append(", ").Append(vType).Append("> ")
                .Append(cudaName).Append(" = {};").Append(nl)
                .Append(indent).Append(cudaName).Append(".free_list = -1;").Append(nl);
        }
        if (create.Initializer is { Expressions.Count: > 0 } init)
            EmitDictionaryInitializerItems(cudaName, init, localDecl.GetLocation(), state, indent, pre);
    }

    private void EmitDictionaryInitializerItems(
        string cudaName,
        InitializerExpressionSyntax init,
        Location location,
        EmitState state,
        string indent,
        List<string> pre)
    {
        state.Method.UsesMemoryArena = true;
        state.Method.UsesError = true;
        context.UsesMemoryArena = true;
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var dupCode = context.RegisterError("ArgumentException", line, "An item with the same key has already been added.");
        var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for dictionary allocation.");
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        foreach (var item in init.Expressions)
        {
            if (item is InitializerExpressionSyntax { Expressions.Count: 2 } pair)
            {
                var k = LowerExpression(pair.Expressions[0], state, pre);
                var v = LowerExpression(pair.Expressions[1], state, pre);
                EmitPre(pre, state, indent);
                state.Body.Append(indent).Append("csharp2cuda_dict_add(&").Append(cudaName).Append(", ").Append(k)
                    .Append(", ").Append(v).Append(", memory, memory_length, ").Append(memUsed).Append(", error, ")
                    .Append(dupCode.ToString(CultureInfo.InvariantCulture)).Append(", ")
                    .Append(oomCode.ToString(CultureInfo.InvariantCulture)).Append(");").Append(nl);
            }
            else if (item is AssignmentExpressionSyntax { Left: ImplicitElementAccessSyntax { ArgumentList.Arguments.Count: 1 } idx } assign)
            {
                var k = LowerExpression(idx.ArgumentList.Arguments[0].Expression, state, pre);
                var v = LowerExpression(assign.Right, state, pre);
                EmitPre(pre, state, indent);
                state.Body.Append(indent).Append("csharp2cuda_dict_set(&").Append(cudaName).Append(", ").Append(k)
                    .Append(", ").Append(v).Append(", memory, memory_length, ").Append(memUsed).Append(", error, ")
                    .Append(oomCode.ToString(CultureInfo.InvariantCulture)).Append(");").Append(nl);
            }
        }
    }

    private void EmitHashSetLocal(
        LocalDeclarationStatementSyntax localDecl,
        ILocalSymbol local,
        ITypeSymbol elemType,
        BaseObjectCreationExpressionSyntax create,
        EmitState state,
        string indent,
        List<string> pre)
    {
        context.UsesDictionaryHelper = true;
        var cudaName = state.RegisterLocal(local);
        var eType = FormatType(elemType);
        var line = localDecl.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        if (create.ArgumentList is { Arguments.Count: 1 } argList)
        {
            var cap = LowerExpression(argList.Arguments[0].Expression, state, pre);
            EmitPre(pre, state, indent);
            state.Method.UsesMemoryArena = true;
            state.Method.UsesError = true;
            context.UsesMemoryArena = true;
            var negCode = context.RegisterError("ArgumentOutOfRangeException", line, "Capacity cannot be negative.");
            var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for hashset allocation.");
            state.Body.Append(indent).Append("csharp2cuda_hashset<").Append(eType).Append("> ")
                .Append(cudaName).Append(" = csharp2cuda_hashset_with_capacity<").Append(eType).Append(">(")
                .Append(cap).Append(", memory, memory_length, ").Append(memUsed).Append(", error, ")
                .Append(negCode.ToString(CultureInfo.InvariantCulture)).Append(", ")
                .Append(oomCode.ToString(CultureInfo.InvariantCulture)).Append(");").Append(nl);
        }
        else
        {
            state.Body.Append(indent).Append("csharp2cuda_hashset<").Append(eType).Append("> ")
                .Append(cudaName).Append(" = {};").Append(nl)
                .Append(indent).Append(cudaName).Append(".free_list = -1;").Append(nl);
        }
        if (create.Initializer is { Expressions.Count: > 0 } init)
            EmitHashSetInitializerItems(cudaName, init, line, memUsed, state, indent, pre);
    }

    private void EmitHashSetInitializerItems(
        string cudaName,
        InitializerExpressionSyntax init,
        int line,
        string memUsed,
        EmitState state,
        string indent,
        List<string> pre)
    {
        state.Method.UsesMemoryArena = true;
        state.Method.UsesError = true;
        context.UsesMemoryArena = true;
        var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for hashset allocation.");
        foreach (var item in init.Expressions)
        {
            var v = LowerExpression(item, state, pre);
            EmitPre(pre, state, indent);
            state.Body.Append(indent).Append("csharp2cuda_hashset_add(&").Append(cudaName).Append(", ").Append(v)
                .Append(", memory, memory_length, ").Append(memUsed).Append(", error, ")
                .Append(oomCode.ToString(CultureInfo.InvariantCulture)).Append(");").Append(nl);
        }
    }

    private string ConvertValueForTargetType(
        string value,
        ExpressionSyntax sourceExpr,
        ITypeSymbol targetType,
        EmitState state,
        List<string> pre)
    {
        var srcType = state.Method.Model.GetTypeInfo(sourceExpr).Type;
        if (MarkedGenericMathSpecializer.IsUserInterface(targetType) &&
            targetType is INamedTypeSymbol iface &&
            srcType is INamedTypeSymbol srcNamed &&
            !MarkedGenericMathSpecializer.IsUserInterface(srcNamed))
        {
            return EmitInterfaceConversion(iface, srcNamed, value, sourceExpr.GetLocation(), state, pre);
        }
        if (srcType is not null &&
            !SymbolEqualityComparer.Default.Equals(srcType, targetType) &&
            TryLowerExtendedNumericCast(value, srcType, targetType, sourceExpr.GetLocation(), state, out var converted))
        {
            return converted;
        }
        return value;
    }

    private bool TryEmitExtendedForEach(ForEachStatementSyntax forEachStmt, EmitState state, string indent)
    {
        if (MarkedLinqLowerer.TryLowerLinqForEach(
                forEachStmt, state.Method.Symbol, state.Method.Model, context, state.Body, indent, BuildLinqLowerOptions(state)))
        {
            return true;
        }
        if (MarkedYieldInliner.TryInlineForEach(
                forEachStmt, state.Method.Symbol, state.Method.Model, context, state.Body, indent, BuildYieldInlineOptions(state)))
        {
            return true;
        }
        var srcType = state.Method.Model.GetTypeInfo(forEachStmt.Expression).Type;
        if (IsDictionaryType(srcType, out _, out _) || IsHashSetType(srcType, out _))
        {
            EmitDictionaryOrHashSetForEach(forEachStmt, srcType!, state, indent);
            return true;
        }
        if (MarkedStringHelpers.IsStringType(srcType))
        {
            EmitStringForEach(forEachStmt, state, indent);
            return true;
        }
        return false;
    }

    private void EmitDictionaryOrHashSetForEach(
        ForEachStatementSyntax forEachStmt,
        ITypeSymbol srcType,
        EmitState state,
        string indent)
    {
        context.UsesDictionaryHelper = true;
        var pre = new List<string>();
        var src = LowerExpression(forEachStmt.Expression, state, pre);
        EmitPre(pre, state, indent);
        var idx = state.NextTemp("c2c_i");
        var elemType = state.Method.Model.GetTypeInfo(forEachStmt.Type).Type!;
        var itemSym = state.Method.Model.GetDeclaredSymbol(forEachStmt);
        var itemName = itemSym is not null ? state.RegisterLocal(itemSym) : forEachStmt.Identifier.ValueText;
        var isDict = IsDictionaryType(srcType, out _, out _);
        var helper = isDict ? "csharp2cuda_dict_next_live_index" : "csharp2cuda_hashset_next_live_index";
        var itemExpr = isDict ? $"{src}.entries[{idx}]" : $"{src}.entries[{idx}].value";
        state.Body.Append(indent).Append("for (int ").Append(idx).Append(" = ").Append(helper).Append("(&(").Append(src)
            .Append("), 0); ").Append(idx).Append(" >= 0; ").Append(idx).Append(" = ").Append(helper)
            .Append("(&(").Append(src).Append("), ").Append(idx).Append(" + 1))").Append(nl)
            .Append(indent).Append('{').Append(nl)
            .Append(indent).Append("    ").Append(FormatType(elemType)).Append(' ').Append(itemName)
            .Append(" = ").Append(itemExpr).Append(';').Append(nl);
        state.ControlDepth++;
        EmitStatement(forEachStmt.Statement, state, indent + "    ");
        state.ControlDepth--;
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitStringForEach(ForEachStatementSyntax forEachStmt, EmitState state, string indent)
    {
        context.UsesStringHelper = true;
        usedStringHelpers |= MarkedStringHelpers.StringHelperKind.Core;
        state.Method.UsesError = true;
        var pre = new List<string>();
        var src = LowerExpression(forEachStmt.Expression, state, pre);
        EmitPre(pre, state, indent);
        var line = forEachStmt.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var nullCode = context.RegisterError("NullReferenceException", line, "String reference was null.");
        state.Body.Append(indent).Append("if (!csharp2cuda_str_check_not_null(").Append(src)
            .Append(", error, ").Append(nullCode.ToString(CultureInfo.InvariantCulture)).Append(")) ")
            .Append(ErrorReturnStatement(state)).Append(nl);
        var idx = state.NextTemp("c2c_i");
        var itemSym = state.Method.Model.GetDeclaredSymbol(forEachStmt);
        var itemName = itemSym is not null ? state.RegisterLocal(itemSym) : forEachStmt.Identifier.ValueText;
        state.Body.Append(indent).Append("for (int ").Append(idx).Append(" = 0; ").Append(idx).Append(" < ")
            .Append(src).Append(".length; ").Append(idx).Append("++)").Append(nl)
            .Append(indent).Append('{').Append(nl)
            .Append(indent).Append("    unsigned short ").Append(itemName).Append(" = ")
            .Append(src).Append(".data[").Append(idx).Append("];").Append(nl);
        state.ControlDepth++;
        EmitStatement(forEachStmt.Statement, state, indent + "    ");
        state.ControlDepth--;
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private MarkedLinqLowerer.LowerOptions BuildLinqLowerOptions(EmitState state)
    {
        var localListRefs = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        var writableLists = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        foreach (var param in state.Method.Parameters)
        {
            if (param.Kind == MarkedParamKind.LocalListRef)
                localListRefs.Add(param.Symbol);
            else if (param.Kind == MarkedParamKind.WritableList)
                writableLists.Add(param.Symbol);
        }
        return new MarkedLinqLowerer.LowerOptions
        {
            LowerExpression = (expr, bindings, pre) => LowerExpressionWithBindings(expr, bindings, state, pre),
            FormatType = FormatType,
            NextTemp = state.NextTemp,
            BuildErrorAction = code =>
            {
                state.Method.UsesError = true;
                return BuildErrorActionStatement(state, code);
            },
            IsEntryPoint = state.Method.IsEntryPoint,
            NewLine = nl,
            OuterBindings = BuildOuterBindings(state),
            LengthNames = state.LengthNames,
            LocalLists = state.LocalLists,
            LocalListRefs = localListRefs,
            WritableLists = writableLists
        };
    }

    private MarkedYieldInliner.InlineOptions BuildYieldInlineOptions(EmitState state) =>
        new()
        {
            LowerExpression = (expr, model, bindings, pre) => LowerYieldExpressionWithBindings(expr, model, bindings, state, pre),
            FormatType = FormatType,
            NextTemp = state.NextTemp,
            BuildErrorAction = code =>
            {
                state.Method.UsesError = true;
                return BuildErrorActionStatement(state, code);
            },
            IsEntryPoint = state.Method.IsEntryPoint,
            NewLine = nl,
            OuterBindings = BuildOuterBindings(state)
        };

    private static Dictionary<ISymbol, string> BuildOuterBindings(EmitState state)
    {
        var map = new Dictionary<ISymbol, string>(SymbolEqualityComparer.Default);
        foreach (var kv in state.LocalNames)
            map[kv.Key] = kv.Value;
        foreach (var kv in state.Aliases)
            map[kv.Key] = kv.Value;
        return map;
    }

    private string LowerExpressionWithBindings(
        ExpressionSyntax expr,
        IReadOnlyDictionary<ISymbol, string> bindings,
        EmitState state,
        List<string> pre)
    {
        var saved = new List<(ISymbol Symbol, bool HadPrevious, string? Previous)>(bindings.Count);
        foreach (var kv in bindings)
        {
            var had = state.Aliases.TryGetValue(kv.Key, out var prev);
            saved.Add((kv.Key, had, prev));
            state.Aliases[kv.Key] = kv.Value;
        }
        try
        {
            return LowerExpression(expr, state, pre);
        }
        finally
        {
            RestoreSavedAliases(state, saved);
        }
    }

    private string LowerYieldExpressionWithBindings(
        ExpressionSyntax expr,
        SemanticModel model,
        IReadOnlyDictionary<ISymbol, string> bindings,
        EmitState outerState,
        List<string> pre)
    {
        if (model.SyntaxTree == outerState.Method.Model.SyntaxTree)
            return LowerExpressionWithBindings(expr, bindings, outerState, pre);
        var synthetic = new MarkedMethodPlan(
            outerState.Method.Symbol,
            outerState.Method.Syntax,
            model,
            outerState.Method.EmittedName,
            outerState.Method.IsEntryPoint,
            outerState.Method.Parameters,
            outerState.Method.ReturnKind,
            outerState.Method.ReturnElementType,
            outerState.Method.TupleFields);
        var child = new EmitState(synthetic, outerState.Body, BuildReservedNames(outerState.Method));
        CopyEmitStateMaps(outerState, child);
        var result = LowerExpressionWithBindings(expr, bindings, child, pre);
        PropagateInlineStateEffects(child, outerState);
        return result;
    }

    private bool TryLowerLinqInvocationToPre(
        InvocationExpressionSyntax invocation,
        EmitState state,
        List<string> pre,
        out string resultExpr,
        out string? lengthExpr)
    {
        resultExpr = string.Empty;
        lengthExpr = null;
        var sym = state.Method.Model.GetSymbolInfo(invocation).Symbol as IMethodSymbol;
        if (!MarkedLinqLowerer.IsLinqEnumerableMethod(sym))
            return false;
        var linqSb = new StringBuilder();
        if (!MarkedLinqLowerer.TryLowerLinqInvocation(
                invocation, state.Method.Symbol, state.Method.Model, context, linqSb, string.Empty, out var res, BuildLinqLowerOptions(state)) ||
            res is null)
        {
            return false;
        }
        if (res.UsesCheckedIntHelpers)
            usesLinqCheckedArithHelpers = true;
        if (res.UsesMemoryArena)
        {
            state.Method.UsesMemoryArena = true;
            context.UsesMemoryArena = true;
        }
        if (res.UsesListHelper)
        {
            state.Method.UsesListHelper = true;
            context.UsesListHelper = true;
        }
        if (res.UsesError)
            state.Method.UsesError = true;
        AppendLinesToPre(linqSb.ToString(), pre);
        resultExpr = res.ResultExpression;
        lengthExpr = res.ResultLengthExpression;
        return true;
    }

    private static void AppendLinesToPre(string blockText, List<string> pre)
    {
        if (string.IsNullOrEmpty(blockText))
            return;
        var start = 0;
        while (start < blockText.Length)
        {
            var end = blockText.IndexOf('\n', start);
            var line = end >= 0 ? blockText[start..end] : blockText[start..];
            line = line.TrimEnd('\r');
            if (line.Length > 0)
                pre.Add(line);
            if (end < 0)
                break;
            start = end + 1;
        }
    }

    private string LowerObjectCreationDispatch(
        BaseObjectCreationExpressionSyntax creation,
        EmitState state,
        List<string> pre) =>
        TryLowerExtendedObjectCreation(creation, state, pre, out var extObj)
            ? extObj
            : LowerObjectCreation(creation, state, pre);

    private bool TryLowerExtendedObjectCreation(
        BaseObjectCreationExpressionSyntax creation,
        EmitState state,
        List<string> pre,
        out string lowered)
    {
        var type = state.Method.Model.GetTypeInfo(creation).Type;
        var ctor = state.Method.Model.GetSymbolInfo(creation).Symbol as IMethodSymbol;
        if (MarkedRandomHelper.IsRandomType(type))
        {
            if (ctor is not null &&
                !MarkedRandomHelper.TryValidateRandomConstructor(ctor, state.Method.Symbol, creation.GetLocation(), context))
            {
                lowered = "{}";
                return true;
            }
            context.UsesRandomHelper = true;
            context.UsesIntHelpers = true;
            var seed = LowerExpression(creation.ArgumentList!.Arguments[0].Expression, state, pre);
            lowered = MarkedRandomHelper.TranslateSeedConstructor(seed);
            return true;
        }
        if (IsDictionaryType(type, out var dictK, out var dictV))
            return TryLowerDictionaryCreationExpr(creation, dictK, dictV, state, pre, out lowered);
        if (IsHashSetType(type, out var setElem))
            return TryLowerHashSetCreationExpr(creation, setElem, state, pre, out lowered);
        var numKind = MarkedNumericTypes.ClassifyType(type);
        if (numKind == MarkedNumericTypes.NumericTypeKind.Complex && creation.ArgumentList is { Arguments.Count: 2 } cArgs)
        {
            usesComplexHelper = true;
            var re = LowerExpression(cArgs.Arguments[0].Expression, state, pre);
            var im = LowerExpression(cArgs.Arguments[1].Expression, state, pre);
            lowered = $"csharp2cuda_complex{{ {re}, {im} }}";
            return true;
        }
        if (numKind == MarkedNumericTypes.NumericTypeKind.BigInteger && creation.ArgumentList is { Arguments.Count: 1 } bArgs)
        {
            return TryLowerBigIntegerCreation(bArgs.Arguments[0].Expression, creation.GetLocation(), state, pre, out lowered);
        }
        lowered = string.Empty;
        return false;
    }

    private bool TryLowerDictionaryCreationExpr(
        BaseObjectCreationExpressionSyntax creation,
        ITypeSymbol keyType,
        ITypeSymbol valType,
        EmitState state,
        List<string> pre,
        out string lowered)
    {
        context.UsesDictionaryHelper = true;
        var kType = FormatType(keyType);
        var vType = FormatType(valType);
        var line = creation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        if (creation.ArgumentList is { Arguments.Count: 1 } argList)
        {
            var cap = LowerExpression(argList.Arguments[0].Expression, state, pre);
            state.Method.UsesMemoryArena = true;
            state.Method.UsesError = true;
            context.UsesMemoryArena = true;
            var negCode = context.RegisterError("ArgumentOutOfRangeException", line, "Capacity cannot be negative.");
            var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for dictionary allocation.");
            lowered = string.Create(CultureInfo.InvariantCulture,
                $"csharp2cuda_dict_with_capacity<{kType}, {vType}>({cap}, memory, memory_length, {memUsed}, error, {negCode}, {oomCode})");
            return true;
        }
        var tmp = state.NextTemp("c2c_dict");
        pre.Add($"csharp2cuda_dict<{kType}, {vType}> {tmp} = {{}};");
        pre.Add($"{tmp}.free_list = -1;");
        lowered = tmp;
        return true;
    }

    private bool TryLowerHashSetCreationExpr(
        BaseObjectCreationExpressionSyntax creation,
        ITypeSymbol elemType,
        EmitState state,
        List<string> pre,
        out string lowered)
    {
        context.UsesDictionaryHelper = true;
        var eType = FormatType(elemType);
        var line = creation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        if (creation.ArgumentList is { Arguments.Count: 1 } argList)
        {
            var cap = LowerExpression(argList.Arguments[0].Expression, state, pre);
            state.Method.UsesMemoryArena = true;
            state.Method.UsesError = true;
            context.UsesMemoryArena = true;
            var negCode = context.RegisterError("ArgumentOutOfRangeException", line, "Capacity cannot be negative.");
            var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for hashset allocation.");
            lowered = string.Create(CultureInfo.InvariantCulture,
                $"csharp2cuda_hashset_with_capacity<{eType}>({cap}, memory, memory_length, {memUsed}, error, {negCode}, {oomCode})");
            return true;
        }
        var tmp = state.NextTemp("c2c_set");
        pre.Add($"csharp2cuda_hashset<{eType}> {tmp} = {{}};");
        pre.Add($"{tmp}.free_list = -1;");
        lowered = tmp;
        return true;
    }

    private bool TryLowerBigIntegerCreation(
        ExpressionSyntax argExpr,
        Location location,
        EmitState state,
        List<string> pre,
        out string lowered)
    {
        usesBigIntegerHelper = true;
        state.Method.UsesMemoryArena = true;
        state.Method.UsesError = true;
        context.UsesMemoryArena = true;
        var argType = state.Method.Model.GetTypeInfo(argExpr).Type;
        var argVal = LowerExpression(argExpr, state, pre);
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for BigInteger allocation.");
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var isUnsigned = argType?.SpecialType is SpecialType.System_Byte or SpecialType.System_UInt16 or
            SpecialType.System_UInt32 or SpecialType.System_UInt64;
        lowered = isUnsigned
            ? string.Create(CultureInfo.InvariantCulture,
                $"csharp2cuda_bigint_from_u64((unsigned long long)({argVal}), 1, memory, memory_length, {memUsed}, error, {oomCode})")
            : string.Create(CultureInfo.InvariantCulture,
                $"csharp2cuda_bigint_from_i64((long long)({argVal}), memory, memory_length, {memUsed}, error, {oomCode})");
        return true;
    }

    private bool TryLowerExtendedNumericCast(
        string operand,
        ITypeSymbol? source,
        ITypeSymbol target,
        Location location,
        EmitState state,
        out string rendered)
    {
        var srcKind = MarkedNumericTypes.ClassifyType(source);
        var dstKind = MarkedNumericTypes.ClassifyType(target);
        if (srcKind == MarkedNumericTypes.NumericTypeKind.None && dstKind == MarkedNumericTypes.NumericTypeKind.None)
        {
            rendered = string.Empty;
            return false;
        }
        if (srcKind == dstKind)
        {
            rendered = operand;
            return true;
        }
        if (dstKind != MarkedNumericTypes.NumericTypeKind.None)
            return TryLowerCastToExtendedNumeric(operand, source, srcKind, dstKind, location, state, out rendered);
        return TryLowerCastFromExtendedNumeric(operand, srcKind, target, location, state, out rendered);
    }

    private bool TryLowerCastToExtendedNumeric(
        string operand,
        ITypeSymbol? source,
        MarkedNumericTypes.NumericTypeKind srcKind,
        MarkedNumericTypes.NumericTypeKind dstKind,
        Location location,
        EmitState state,
        out string rendered)
    {
        RecordExtendedNumericHelper(dstKind);
        if (dstKind == MarkedNumericTypes.NumericTypeKind.Half)
        {
            rendered = source?.SpecialType == SpecialType.System_Double
                ? $"csharp2cuda_f64_to_half({operand})"
                : $"csharp2cuda_f32_to_half((float)({operand}))";
            return true;
        }
        if (dstKind == MarkedNumericTypes.NumericTypeKind.Decimal)
            return TryLowerCastToDecimal(operand, source, location, state, out rendered);
        if (dstKind == MarkedNumericTypes.NumericTypeKind.Int128)
        {
            rendered = srcKind == MarkedNumericTypes.NumericTypeKind.UInt128
                ? $"csharp2cuda_u128_to_i128({operand})"
                : $"csharp2cuda_i128_from_i64((long long)({operand}))";
            return true;
        }
        if (dstKind == MarkedNumericTypes.NumericTypeKind.UInt128)
        {
            rendered = srcKind == MarkedNumericTypes.NumericTypeKind.Int128
                ? $"csharp2cuda_i128_to_u128({operand})"
                : $"csharp2cuda_u128_from_u64((unsigned long long)({operand}))";
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerCastToDecimal(
        string operand,
        ITypeSymbol? source,
        Location location,
        EmitState state,
        out string rendered)
    {
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        switch (source?.SpecialType)
        {
            case SpecialType.System_SByte:
            case SpecialType.System_Int16:
            case SpecialType.System_Int32:
                rendered = $"csharp2cuda_decimal_from_i32((int)({operand}))";
                return true;
            case SpecialType.System_Byte:
            case SpecialType.System_UInt16:
            case SpecialType.System_Char:
            case SpecialType.System_UInt32:
                rendered = $"csharp2cuda_decimal_from_u32((unsigned int)({operand}))";
                return true;
            case SpecialType.System_Int64:
                rendered = $"csharp2cuda_decimal_from_i64({operand})";
                return true;
            case SpecialType.System_UInt64:
                rendered = $"csharp2cuda_decimal_from_u64({operand})";
                return true;
            case SpecialType.System_Single:
            case SpecialType.System_Double:
                state.Method.UsesError = true;
                var ovfCode = context.RegisterError("OverflowException", line, "Value was either too large or too small for a Decimal.");
                var fn = source.SpecialType == SpecialType.System_Double ? "csharp2cuda_decimal_from_f64" : "csharp2cuda_decimal_from_f32";
                rendered = string.Create(CultureInfo.InvariantCulture, $"{fn}({operand}, error, {ovfCode})");
                return true;
            default:
                rendered = string.Empty;
                return false;
        }
    }

    private bool TryLowerCastFromExtendedNumeric(
        string operand,
        MarkedNumericTypes.NumericTypeKind srcKind,
        ITypeSymbol target,
        Location location,
        EmitState state,
        out string rendered)
    {
        RecordExtendedNumericHelper(srcKind);
        if (srcKind == MarkedNumericTypes.NumericTypeKind.Half)
        {
            rendered = target.SpecialType == SpecialType.System_Double
                ? $"csharp2cuda_half_to_f64({operand})"
                : target.SpecialType == SpecialType.System_Single
                    ? $"csharp2cuda_half_to_f32({operand})"
                    : $"(({FormatType(target)})csharp2cuda_half_to_f32({operand}))";
            return true;
        }
        if (srcKind == MarkedNumericTypes.NumericTypeKind.Decimal)
            return TryLowerCastFromDecimal(operand, target, location, state, out rendered);
        if (srcKind == MarkedNumericTypes.NumericTypeKind.Int128)
        {
            rendered = target.SpecialType == SpecialType.System_Int64
                ? $"csharp2cuda_i128_to_i64({operand})"
                : $"(({FormatType(target)})csharp2cuda_i128_to_i64({operand}))";
            return true;
        }
        if (srcKind == MarkedNumericTypes.NumericTypeKind.UInt128)
        {
            rendered = $"(({FormatType(target)})({operand}).lo)";
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerCastFromDecimal(
        string operand,
        ITypeSymbol target,
        Location location,
        EmitState state,
        out string rendered)
    {
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        if (target.SpecialType == SpecialType.System_Double)
        {
            rendered = $"csharp2cuda_decimal_to_f64({operand})";
            return true;
        }
        if (target.SpecialType == SpecialType.System_Single)
        {
            rendered = $"csharp2cuda_decimal_to_f32({operand})";
            return true;
        }
        if (target.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            state.Method.UsesError = true;
            var ovfCode = context.RegisterError("OverflowException", line, "Value was either too large or too small for the target integer type.");
            var fn = target.SpecialType == SpecialType.System_Int64 ? "csharp2cuda_decimal_to_i64" : "csharp2cuda_decimal_to_i32";
            rendered = string.Create(CultureInfo.InvariantCulture, $"{fn}({operand}, error, {ovfCode})");
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerStringBinary(
        BinaryExpressionSyntax binary,
        ITypeSymbol? leftType,
        ITypeSymbol? rightType,
        string left,
        string right,
        EmitState state,
        out string rendered)
    {
        if (!MarkedStringHelpers.IsStringType(leftType) && !MarkedStringHelpers.IsStringType(rightType))
        {
            rendered = string.Empty;
            return false;
        }
        context.UsesStringHelper = true;
        if (binary.IsKind(SyntaxKind.EqualsExpression) || binary.IsKind(SyntaxKind.NotEqualsExpression))
        {
            usedStringHelpers |= MarkedStringHelpers.StringHelperKind.Equals;
            var eq = $"csharp2cuda_str_equals({left}, {right})";
            rendered = binary.IsKind(SyntaxKind.EqualsExpression) ? eq : $"(!{eq})";
            return true;
        }
        if (binary.IsKind(SyntaxKind.AddExpression))
        {
            usedStringHelpers |= MarkedStringHelpers.StringHelperKind.Concat;
            state.Method.UsesMemoryArena = true;
            state.Method.UsesError = true;
            context.UsesMemoryArena = true;
            var line = binary.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for string concatenation.");
            var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
            rendered = string.Create(CultureInfo.InvariantCulture,
                $"csharp2cuda_str_concat({left}, {right}, memory, memory_length, {memUsed}, error, {oomCode})");
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerExtendedNumericBinary(
        BinaryExpressionSyntax binary,
        ITypeSymbol? resultType,
        ITypeSymbol? leftType,
        ITypeSymbol? rightType,
        string left,
        string right,
        EmitState state,
        out string rendered)
    {
        var kind = ResolveExtendedNumericKind(resultType, leftType, rightType);
        if (kind == MarkedNumericTypes.NumericTypeKind.None)
        {
            rendered = string.Empty;
            return false;
        }
        RecordExtendedNumericHelper(kind);
        var line = binary.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var op = binary.OperatorToken.Text;
        var (ovfCode, divCode, oomCode, memArgs) = PrepareExtendedNumericOpArgs(kind, op, line, state);
        if (leftType is not null && MarkedNumericTypes.ClassifyType(leftType) != kind &&
            TryLowerCastToExtendedNumeric(left, leftType, MarkedNumericTypes.ClassifyType(leftType), kind, binary.Left.GetLocation(), state, out var convL))
        {
            left = convL;
        }
        if (op is not ("<<" or ">>" or ">>>") &&
            rightType is not null && MarkedNumericTypes.ClassifyType(rightType) != kind &&
            TryLowerCastToExtendedNumeric(right, rightType, MarkedNumericTypes.ClassifyType(rightType), kind, binary.Right.GetLocation(), state, out var convR))
        {
            right = convR;
        }
        return MarkedNumericTypes.TryTranslateBinaryOperator(
            kind, op, left, right, isChecked: false, "error", ovfCode, divCode, memArgs, oomCode, out rendered);
    }

    private (string Ovf, string Div0, string Oom, string MemArgs) PrepareExtendedNumericOpArgs(
        MarkedNumericTypes.NumericTypeKind kind,
        string op,
        int line,
        EmitState state)
    {
        var ovf = "0";
        var div0 = "0";
        var oom = "0";
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var memArgs = $"memory, memory_length, {memUsed}";
        if (kind == MarkedNumericTypes.NumericTypeKind.Decimal && op is "+" or "-" or "*" or "/" or "%")
        {
            state.Method.UsesError = true;
            ovf = context.RegisterError("OverflowException", line, "Decimal arithmetic overflow.").ToString(CultureInfo.InvariantCulture);
            if (op is "/" or "%")
                div0 = context.RegisterError("DivideByZeroException", line, "Attempted to divide by zero.").ToString(CultureInfo.InvariantCulture);
        }
        else if (kind is MarkedNumericTypes.NumericTypeKind.Int128 or MarkedNumericTypes.NumericTypeKind.UInt128 && op is "/" or "%")
        {
            state.Method.UsesError = true;
            div0 = context.RegisterError("DivideByZeroException", line, "Attempted to divide by zero.").ToString(CultureInfo.InvariantCulture);
            ovf = context.RegisterError("OverflowException", line, "Arithmetic operation resulted in an overflow.").ToString(CultureInfo.InvariantCulture);
        }
        else if (kind == MarkedNumericTypes.NumericTypeKind.BigInteger)
        {
            state.Method.UsesMemoryArena = true;
            state.Method.UsesError = true;
            context.UsesMemoryArena = true;
            oom = context.RegisterError("OutOfMemoryException", line, "Not enough memory for BigInteger operation.").ToString(CultureInfo.InvariantCulture);
            if (op is "/" or "%")
                div0 = context.RegisterError("DivideByZeroException", line, "Attempted to divide by zero.").ToString(CultureInfo.InvariantCulture);
        }
        return (ovf, div0, oom, memArgs);
    }

    private bool TryLowerExtendedNumericUnary(
        PrefixUnaryExpressionSyntax prefix,
        ITypeSymbol? type,
        string operand,
        EmitState state,
        out string rendered)
    {
        var kind = MarkedNumericTypes.ClassifyType(type);
        if (kind == MarkedNumericTypes.NumericTypeKind.None)
        {
            rendered = string.Empty;
            return false;
        }
        RecordExtendedNumericHelper(kind);
        var line = prefix.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var memArgs = $"memory, memory_length, {memUsed}";
        var oom = "0";
        if (kind == MarkedNumericTypes.NumericTypeKind.BigInteger && prefix.IsKind(SyntaxKind.BitwiseNotExpression))
        {
            state.Method.UsesMemoryArena = true;
            state.Method.UsesError = true;
            context.UsesMemoryArena = true;
            oom = context.RegisterError("OutOfMemoryException", line, "Not enough memory for BigInteger operation.").ToString(CultureInfo.InvariantCulture);
        }
        return MarkedNumericTypes.TryTranslateUnaryOperator(
            kind, prefix.OperatorToken.Text, operand, isChecked: false, "error", "0", memArgs, oom, out rendered);
    }

    private bool TryLowerExtendedCompoundAssignment(
        AssignmentExpressionSyntax assign,
        ITypeSymbol leftType,
        ITypeSymbol rightType,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        if (assign.IsKind(SyntaxKind.AddAssignmentExpression) && MarkedStringHelpers.IsStringType(leftType))
        {
            context.UsesStringHelper = true;
            usedStringHelpers |= MarkedStringHelpers.StringHelperKind.Concat;
            state.Method.UsesMemoryArena = true;
            state.Method.UsesError = true;
            context.UsesMemoryArena = true;
            var lhs = LowerExpression(assign.Left, state, pre);
            var rhs = LowerExpression(assign.Right, state, pre);
            var line = assign.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for string concatenation.");
            var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
            rendered = string.Create(CultureInfo.InvariantCulture,
                $"{lhs} = csharp2cuda_str_concat({lhs}, {rhs}, memory, memory_length, {memUsed}, error, {oomCode})");
            return true;
        }
        var kind = MarkedNumericTypes.ClassifyType(leftType);
        if (kind != MarkedNumericTypes.NumericTypeKind.None)
        {
            RecordExtendedNumericHelper(kind);
            var (_, opText) = MapCompoundAssignKind(assign.Kind());
            var lhs = LowerExpression(assign.Left, state, pre);
            var rhs = LowerExpression(assign.Right, state, pre);
            if (opText is not ("<<" or ">>" or ">>>") &&
                MarkedNumericTypes.ClassifyType(rightType) != kind &&
                TryLowerCastToExtendedNumeric(rhs, rightType, MarkedNumericTypes.ClassifyType(rightType), kind, assign.Right.GetLocation(), state, out var convR))
            {
                rhs = convR;
            }
            var line = assign.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            var (ovf, div0, oom, memArgs) = PrepareExtendedNumericOpArgs(kind, opText, line, state);
            if (MarkedNumericTypes.TryTranslateBinaryOperator(kind, opText, lhs, rhs, isChecked: false, "error", ovf, div0, memArgs, oom, out var computed))
            {
                rendered = $"{lhs} = {computed}";
                return true;
            }
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerDictionaryIndexerSet(
        AssignmentExpressionSyntax assign,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        if (assign.Left is ElementAccessExpressionSyntax { ArgumentList.Arguments.Count: 1 } elem &&
            IsDictionaryType(state.Method.Model.GetTypeInfo(elem.Expression).Type, out _, out _))
        {
            context.UsesDictionaryHelper = true;
            state.Method.UsesMemoryArena = true;
            state.Method.UsesError = true;
            context.UsesMemoryArena = true;
            var dict = LowerExpression(elem.Expression, state, pre);
            var key = LowerExpression(elem.ArgumentList.Arguments[0].Expression, state, pre);
            var val = LowerExpression(assign.Right, state, pre);
            var line = assign.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for dictionary allocation.");
            var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
            rendered = string.Create(CultureInfo.InvariantCulture,
                $"csharp2cuda_dict_set(&({dict}), {key}, {val}, memory, memory_length, {memUsed}, error, {oomCode})");
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerExtendedElementAccess(
        ITypeSymbol? baseType,
        string baseExpr,
        string idx,
        int line,
        EmitState state,
        out string rendered)
    {
        if (MarkedStringHelpers.IsStringType(baseType))
        {
            context.UsesStringHelper = true;
            usedStringHelpers |= MarkedStringHelpers.StringHelperKind.Core;
            state.Method.UsesError = true;
            var nullCode = context.RegisterError("NullReferenceException", line, "String reference was null.");
            var oobCode = context.RegisterError("IndexOutOfRangeException", line, "Index was outside the bounds of the string.");
            rendered = string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_get_char({baseExpr}, {idx}, error, {nullCode}, {oobCode})");
            return true;
        }
        if (IsDictionaryType(baseType, out _, out _))
        {
            context.UsesDictionaryHelper = true;
            state.Method.UsesError = true;
            var notFoundCode = context.RegisterError("KeyNotFoundException", line, "The given key was not present in the dictionary.");
            rendered = string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_dict_get(&({baseExpr}), {idx}, error, {notFoundCode})");
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerExtendedStaticMemberAccess(
        MemberAccessExpressionSyntax member,
        ISymbol? symbol,
        string memberName,
        EmitState state,
        out string rendered)
    {
        if (symbol is IPropertySymbol propSym && MarkedRandomHelper.IsSharedRandomProperty(propSym))
        {
            MarkedRandomHelper.RefuseSharedRandom(propSym, state.Method.Symbol, member.GetLocation(), context);
            rendered = "{}";
            return true;
        }
        if (symbol is IFieldSymbol { IsStatic: true } emptyField &&
            MarkedStringHelpers.IsStringType(emptyField.ContainingType) &&
            string.Equals(memberName, "Empty", StringComparison.Ordinal))
        {
            context.UsesStringHelper = true;
            usedStringHelpers |= MarkedStringHelpers.StringHelperKind.Core;
            rendered = "csharp2cuda_string_empty()";
            return true;
        }
        if (symbol is IPropertySymbol { IsStatic: true } vecProp &&
            MarkedNumericTypes.TryTranslateVectorStaticProperty(vecProp, out rendered))
        {
            if (MarkedNumericTypes.ClassifyType(vecProp.ContainingType) != MarkedNumericTypes.NumericTypeKind.None)
                usesVectorHelper = true;
            return true;
        }
        var ownerType = symbol?.ContainingType;
        if (ownerType is not null && TryLowerExtendedNumericStaticMember(ownerType, memberName, out rendered))
            return true;
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerExtendedNumericStaticMember(ITypeSymbol ownerType, string memberName, out string rendered)
    {
        var kind = MarkedNumericTypes.ClassifyType(ownerType);
        if (kind == MarkedNumericTypes.NumericTypeKind.None)
        {
            rendered = string.Empty;
            return false;
        }
        RecordExtendedNumericHelper(kind);
        rendered = (kind, memberName) switch
        {
            (MarkedNumericTypes.NumericTypeKind.Decimal, "Zero") => MarkedNumericTypes.FormatDecimalLiteral(0m),
            (MarkedNumericTypes.NumericTypeKind.Decimal, "One") => MarkedNumericTypes.FormatDecimalLiteral(1m),
            (MarkedNumericTypes.NumericTypeKind.Decimal, "MinusOne") => MarkedNumericTypes.FormatDecimalLiteral(-1m),
            (MarkedNumericTypes.NumericTypeKind.Decimal, "MinValue") => MarkedNumericTypes.FormatDecimalLiteral(decimal.MinValue),
            (MarkedNumericTypes.NumericTypeKind.Decimal, "MaxValue") => MarkedNumericTypes.FormatDecimalLiteral(decimal.MaxValue),
            (MarkedNumericTypes.NumericTypeKind.Half, "Zero") => MarkedNumericTypes.FormatHalfLiteral((Half)0.0f),
            (MarkedNumericTypes.NumericTypeKind.Half, "One") => MarkedNumericTypes.FormatHalfLiteral((Half)1.0f),
            (MarkedNumericTypes.NumericTypeKind.Half, "NaN") => MarkedNumericTypes.FormatHalfLiteral(Half.NaN),
            (MarkedNumericTypes.NumericTypeKind.Half, "PositiveInfinity") => MarkedNumericTypes.FormatHalfLiteral(Half.PositiveInfinity),
            (MarkedNumericTypes.NumericTypeKind.Half, "NegativeInfinity") => MarkedNumericTypes.FormatHalfLiteral(Half.NegativeInfinity),
            (MarkedNumericTypes.NumericTypeKind.Int128, "Zero") => MarkedNumericTypes.FormatInt128Literal(Int128.Zero),
            (MarkedNumericTypes.NumericTypeKind.Int128, "One") => MarkedNumericTypes.FormatInt128Literal(Int128.One),
            (MarkedNumericTypes.NumericTypeKind.Int128, "MinValue") => MarkedNumericTypes.FormatInt128Literal(Int128.MinValue),
            (MarkedNumericTypes.NumericTypeKind.Int128, "MaxValue") => MarkedNumericTypes.FormatInt128Literal(Int128.MaxValue),
            (MarkedNumericTypes.NumericTypeKind.UInt128, "Zero") => MarkedNumericTypes.FormatUInt128Literal(UInt128.Zero),
            (MarkedNumericTypes.NumericTypeKind.UInt128, "One") => MarkedNumericTypes.FormatUInt128Literal(UInt128.One),
            (MarkedNumericTypes.NumericTypeKind.UInt128, "MinValue") => MarkedNumericTypes.FormatUInt128Literal(UInt128.MinValue),
            (MarkedNumericTypes.NumericTypeKind.UInt128, "MaxValue") => MarkedNumericTypes.FormatUInt128Literal(UInt128.MaxValue),
            (MarkedNumericTypes.NumericTypeKind.Complex, "Zero") => "csharp2cuda_complex{ 0.0, 0.0 }",
            (MarkedNumericTypes.NumericTypeKind.Complex, "One") => "csharp2cuda_complex{ 1.0, 0.0 }",
            (MarkedNumericTypes.NumericTypeKind.Complex, "ImaginaryOne") => "csharp2cuda_complex{ 0.0, 1.0 }",
            _ => string.Empty
        };
        return rendered.Length > 0;
    }

    private bool TryLowerExtendedInstanceMemberAccess(
        MemberAccessExpressionSyntax member,
        ISymbol? symbol,
        ITypeSymbol? targetType,
        string target,
        string memberName,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        if (MarkedStringHelpers.IsStringType(targetType) && string.Equals(memberName, "Length", StringComparison.Ordinal))
        {
            context.UsesStringHelper = true;
            usedStringHelpers |= MarkedStringHelpers.StringHelperKind.Core;
            state.Method.UsesError = true;
            var line = member.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            var nullCode = context.RegisterError("NullReferenceException", line, "String reference was null.");
            rendered = string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_length({target}, error, {nullCode})");
            return true;
        }
        if (TryLowerCollectionOrComplexMember(targetType, target, memberName, out rendered))
            return true;
        if (MarkedGenericMathSpecializer.IsUserInterface(targetType) &&
            targetType is INamedTypeSymbol iface &&
            symbol is IPropertySymbol ifaceProp)
        {
            rendered = LowerInterfacePropertyGet(
                iface, ifaceProp, target, member.Expression, member.GetLocation(),
                ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol>.Empty, state, pre);
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerCollectionOrComplexMember(ITypeSymbol? targetType, string target, string memberName, out string rendered)
    {
        if (string.Equals(memberName, "Count", StringComparison.Ordinal))
        {
            if (IsDictionaryType(targetType, out _, out _))
            {
                context.UsesDictionaryHelper = true;
                rendered = $"csharp2cuda_dict_count(&({target}))";
                return true;
            }
            if (IsHashSetType(targetType, out _))
            {
                context.UsesDictionaryHelper = true;
                rendered = $"csharp2cuda_hashset_count(&({target}))";
                return true;
            }
        }
        if (IsKeyValuePairType(targetType, out _, out _))
        {
            if (string.Equals(memberName, "Key", StringComparison.Ordinal)) { rendered = $"({target}).key"; return true; }
            if (string.Equals(memberName, "Value", StringComparison.Ordinal)) { rendered = $"({target}).value"; return true; }
        }
        if (MarkedNumericTypes.ClassifyType(targetType) == MarkedNumericTypes.NumericTypeKind.Complex)
        {
            usesComplexHelper = true;
            if (string.Equals(memberName, "Real", StringComparison.Ordinal)) { rendered = $"({target}).real"; return true; }
            if (string.Equals(memberName, "Imaginary", StringComparison.Ordinal)) { rendered = $"({target}).imag"; return true; }
            if (string.Equals(memberName, "Magnitude", StringComparison.Ordinal)) { rendered = $"csharp2cuda_complex_magnitude({target})"; return true; }
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerExtendedInvocation(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        if (ShouldTryDelegateInvocation(invocation, method, state) &&
            TryLowerDelegateInvocation(invocation, state, pre, out rendered))
        {
            return true;
        }
        if (TryLowerLinqInvocationToPre(invocation, state, pre, out rendered, out _))
            return true;
        var catalog = GetActiveGenericMathCatalog();
        if (catalog.GenericCallTargets.TryGetValue((state.Method.Symbol, state.Method.SpecializationKey, invocation), out var genericSpec))
        {
            rendered = LowerMonomorphizedCallFromNonGeneric(genericSpec, invocation, state, pre);
            return true;
        }
        if (TryLowerUserInterfaceInvocation(invocation, method, state, pre, out rendered))
            return true;
        if (method.MethodKind == MethodKind.LocalFunction)
        {
            rendered = LowerLocalFunctionCall(method, invocation, state, pre);
            return true;
        }
        if (TryLowerStringCall(invocation, method, state, pre, out rendered))
            return true;
        if (TryLowerDictionaryOrHashSetCall(invocation, method, state, pre, out rendered))
            return true;
        if (TryLowerRandomCall(invocation, method, state, pre, out rendered))
            return true;
        return TryLowerExtendedNumericCall(invocation, method, state, pre, out rendered);
    }

    private bool ShouldTryDelegateInvocation(InvocationExpressionSyntax invocation, IMethodSymbol? method, EmitState state)
    {
        if (context.LambdaAnalysis is not null || lambdaAnalysis is not null || activeDelegateSpecializations.Count > 0)
            return true;
        if (method?.MethodKind == MethodKind.DelegateInvoke)
            return true;
        foreach (var arg in invocation.ArgumentList.Arguments)
        {
            if (arg.Expression is AnonymousFunctionExpressionSyntax)
                return true;
            var argType = state.Method.Model.GetTypeInfo(arg.Expression).ConvertedType;
            if (argType?.TypeKind == TypeKind.Delegate)
                return true;
        }
        return false;
    }

    private string LowerMonomorphizedCallFromNonGeneric(
        MarkedGenericMathSpecializer.GenericSpecializationPlan target,
        InvocationExpressionSyntax inv,
        EmitState state,
        List<string> pre)
    {
        var args = new List<string>();
        var rawArgs = inv.ArgumentList.Arguments;
        for (var i = 0; i < rawArgs.Count && i < target.Parameters.Length; i++)
        {
            var param = target.Parameters[i];
            var argExpr = rawArgs[i].Expression;
            var lowered = LowerExpression(argExpr, state, pre);
            lowered = ConvertValueForTargetType(lowered, argExpr, param.ElementType, state, pre);
            AppendUserCallArg(param.Kind, argExpr, lowered, state, args);
        }
        if (target.UsesError)
            state.Method.UsesError = true;
        if (target.UsesMemoryArena)
        {
            state.Method.UsesMemoryArena = true;
            context.UsesMemoryArena = true;
        }
        if (target.UsesNullable)
        {
            state.Method.UsesNullable = true;
            context.UsesNullable = true;
        }
        AppendObjectExtraArgs(args, target.UsesMemoryArena, target.UsesError, state);
        return $"{target.EmittedName}({string.Join(", ", args)})";
    }

    private bool TryLowerUserInterfaceInvocation(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        if (!method.IsStatic &&
            invocation.Expression is MemberAccessExpressionSyntax ma &&
            state.Method.Model.GetTypeInfo(ma.Expression).Type is INamedTypeSymbol iface &&
            MarkedGenericMathSpecializer.IsUserInterface(iface))
        {
            var rawRecv = LowerExpression(ma.Expression, state, pre);
            var rawArgs = LowerInvocationArguments(invocation, state, pre);
            rendered = LowerInterfaceMethodCallCore(
                iface, method, rawRecv, ma.Expression, rawArgs, invocation.GetLocation(),
                ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol>.Empty, state, pre);
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private string LowerLocalFunctionCall(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        EmitState state,
        List<string> pre)
    {
        var name = state.LocalNames.TryGetValue(method, out var mapped) ? mapped : method.Name;
        var args = LowerInvocationArguments(invocation, state, pre);
        return $"{name}({string.Join(", ", args)})";
    }

    private bool TryLowerStringCall(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        rendered = string.Empty;
        if (!MarkedStringHelpers.IsStringType(method.ContainingType))
            return false;
        if (state.Method.Model.GetOperation(invocation) is not IInvocationOperation op)
            return false;
        if (!MarkedStringHelpers.TryClassifyStringCall(op, state.Method.Symbol, context, out var strOp))
        {
            if (context.HasErrors())
            {
                rendered = "0";
                return true;
            }
            return false;
        }
        context.UsesStringHelper = true;
        usedStringHelpers |= MarkedStringHelpers.GetRequiredHelpers(strOp);
        if (MarkedStringHelpers.RequiresMemoryArena(strOp))
        {
            state.Method.UsesMemoryArena = true;
            context.UsesMemoryArena = true;
        }
        string? recv = null;
        if (!method.IsStatic && invocation.Expression is MemberAccessExpressionSyntax ma)
            recv = LowerExpression(ma.Expression, state, pre);
        var args = LowerStringCallArguments(invocation, method, state, pre);
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        rendered = BuildStringCallExpression(strOp, method, recv, args, line, state);
        return true;
    }

    private List<string> LowerStringCallArguments(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        EmitState state,
        List<string> pre)
    {
        var args = new List<string>(invocation.ArgumentList.Arguments.Count);
        for (var i = 0; i < invocation.ArgumentList.Arguments.Count; i++)
        {
            if (i < method.Parameters.Length && MarkedStringHelpers.IsStringComparisonType(method.Parameters[i].Type))
                continue;
            args.Add(LowerExpression(invocation.ArgumentList.Arguments[i].Expression, state, pre));
        }
        return args;
    }

    private string BuildStringCallExpression(
        MarkedStringHelpers.StringOperationKind op,
        IMethodSymbol method,
        string? recv,
        List<string> args,
        int line,
        EmitState state)
    {
        switch (op)
        {
            case MarkedStringHelpers.StringOperationKind.Equals:
                return method.IsStatic
                    ? $"csharp2cuda_str_equals({args[0]}, {args[1]})"
                    : $"csharp2cuda_str_equals({recv}, {args[0]})";
            case MarkedStringHelpers.StringOperationKind.CompareOrdinal:
                return $"csharp2cuda_str_compare_ordinal({args[0]}, {args[1]})";
            case MarkedStringHelpers.StringOperationKind.IsNullOrEmpty:
                return $"csharp2cuda_str_is_null_or_empty({args[0]})";
            case MarkedStringHelpers.StringOperationKind.IsNullOrWhiteSpace:
                return $"csharp2cuda_str_is_null_or_whitespace({args[0]})";
            default:
                return BuildGuardedStringCallExpression(op, recv, args, line, state);
        }
    }

    private string BuildGuardedStringCallExpression(
        MarkedStringHelpers.StringOperationKind op,
        string? recv,
        List<string> args,
        int line,
        EmitState state)
    {
        state.Method.UsesError = true;
        var nullCode = context.RegisterError("NullReferenceException", line, "String reference was null.");
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        switch (op)
        {
            case MarkedStringHelpers.StringOperationKind.StartsWith:
            case MarkedStringHelpers.StringOperationKind.EndsWith:
            case MarkedStringHelpers.StringOperationKind.ContainsString:
            {
                var argNull = context.RegisterError("ArgumentNullException", line, "Value cannot be null.");
                var fn = op == MarkedStringHelpers.StringOperationKind.StartsWith
                    ? "starts_with"
                    : op == MarkedStringHelpers.StringOperationKind.EndsWith ? "ends_with" : "contains";
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_{fn}({recv}, {args[0]}, error, {nullCode}, {argNull})");
            }
            case MarkedStringHelpers.StringOperationKind.StartsWithChar:
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_starts_with_char({recv}, {args[0]}, error, {nullCode})");
            case MarkedStringHelpers.StringOperationKind.EndsWithChar:
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_ends_with_char({recv}, {args[0]}, error, {nullCode})");
            case MarkedStringHelpers.StringOperationKind.ContainsChar:
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_contains_char({recv}, {args[0]}, error, {nullCode})");
            case MarkedStringHelpers.StringOperationKind.Trim:
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_trim({recv}, error, {nullCode})");
            case MarkedStringHelpers.StringOperationKind.TrimStart:
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_trim_start({recv}, error, {nullCode})");
            case MarkedStringHelpers.StringOperationKind.TrimEnd:
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_trim_end({recv}, error, {nullCode})");
            default:
                return BuildComplexStringCallExpression(op, recv, args, line, nullCode, memUsed);
        }
    }

    private string BuildComplexStringCallExpression(
        MarkedStringHelpers.StringOperationKind op,
        string? recv,
        List<string> args,
        int line,
        int nullCode,
        string memUsed)
    {
        switch (op)
        {
            case MarkedStringHelpers.StringOperationKind.IndexOfChar:
            {
                var oor = context.RegisterError("ArgumentOutOfRangeException", line, "Start index was out of range.");
                var start = args.Count >= 2 ? args[1] : "0";
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_index_of_char({recv}, {args[0]}, {start}, error, {nullCode}, {oor})");
            }
            case MarkedStringHelpers.StringOperationKind.IndexOfString:
            {
                var argNull = context.RegisterError("ArgumentNullException", line, "Value cannot be null.");
                var oor = context.RegisterError("ArgumentOutOfRangeException", line, "Start index was out of range.");
                var start = args.Count >= 2 ? args[1] : "0";
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_index_of_str({recv}, {args[0]}, {start}, error, {nullCode}, {argNull}, {oor})");
            }
            case MarkedStringHelpers.StringOperationKind.Substring:
            {
                var oor = context.RegisterError("ArgumentOutOfRangeException", line, "Substring range was out of bounds.");
                var oom = context.RegisterError("OutOfMemoryException", line, "Not enough memory for substring.");
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_substring({recv}, {args[0]}, {args[1]}, memory, memory_length, {memUsed}, error, {nullCode}, {oor}, {oom})");
            }
            case MarkedStringHelpers.StringOperationKind.SubstringFrom:
            {
                var oor = context.RegisterError("ArgumentOutOfRangeException", line, "Substring start index was out of bounds.");
                var oom = context.RegisterError("OutOfMemoryException", line, "Not enough memory for substring.");
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_substring_from({recv}, {args[0]}, memory, memory_length, {memUsed}, error, {nullCode}, {oor}, {oom})");
            }
            case MarkedStringHelpers.StringOperationKind.Concat2:
            {
                var oom = context.RegisterError("OutOfMemoryException", line, "Not enough memory for string concatenation.");
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_concat({args[0]}, {args[1]}, memory, memory_length, {memUsed}, error, {oom})");
            }
            case MarkedStringHelpers.StringOperationKind.Concat3:
            {
                var oom = context.RegisterError("OutOfMemoryException", line, "Not enough memory for string concatenation.");
                return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_str_concat3({args[0]}, {args[1]}, {args[2]}, memory, memory_length, {memUsed}, error, {oom})");
            }
            default:
                return "csharp2cuda_string_null()";
        }
    }

    private bool TryLowerDictionaryOrHashSetCall(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        rendered = string.Empty;
        if (method.IsStatic || invocation.Expression is not MemberAccessExpressionSyntax ma)
            return false;
        if (IsDictionaryType(method.ContainingType, out _, out _))
        {
            context.UsesDictionaryHelper = true;
            var recv = LowerExpression(ma.Expression, state, pre);
            return TryLowerDictionaryMethod(method, invocation, recv, state, pre, out rendered);
        }
        if (IsHashSetType(method.ContainingType, out _))
        {
            context.UsesDictionaryHelper = true;
            var recv = LowerExpression(ma.Expression, state, pre);
            return TryLowerHashSetMethod(method, invocation, recv, state, pre, out rendered);
        }
        return false;
    }

    private bool TryLowerDictionaryMethod(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        string recv,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        var rawArgs = invocation.ArgumentList.Arguments;
        if (method.Name is "Add" or "TryAdd" && rawArgs.Count == 2)
        {
            rendered = LowerDictionaryInsertMethod(
                string.Equals(method.Name, "Add", StringComparison.Ordinal),
                recv, rawArgs[0].Expression, rawArgs[1].Expression, invocation.GetLocation(), state, pre);
            return true;
        }
        switch (method.Name)
        {
            case "TryGetValue" when rawArgs.Count == 2:
            {
                var k = LowerExpression(rawArgs[0].Expression, state, pre);
                var outVal = LowerExpression(rawArgs[1].Expression, state, pre);
                rendered = $"csharp2cuda_dict_try_get_value(&({recv}), {k}, &({outVal}))";
                return true;
            }
            case "ContainsKey" when rawArgs.Count == 1:
                rendered = $"csharp2cuda_dict_contains_key(&({recv}), {LowerExpression(rawArgs[0].Expression, state, pre)})";
                return true;
            case "Remove" when rawArgs.Count == 1:
                rendered = $"csharp2cuda_dict_remove(&({recv}), {LowerExpression(rawArgs[0].Expression, state, pre)})";
                return true;
            case "Remove" when rawArgs.Count == 2:
            {
                var k = LowerExpression(rawArgs[0].Expression, state, pre);
                var outVal = LowerExpression(rawArgs[1].Expression, state, pre);
                rendered = $"csharp2cuda_dict_remove(&({recv}), {k}, &({outVal}))";
                return true;
            }
            case "Clear" when rawArgs.Count == 0:
                rendered = $"csharp2cuda_dict_clear(&({recv}))";
                return true;
            default:
                rendered = string.Empty;
                return false;
        }
    }

    private string LowerDictionaryInsertMethod(
        bool throwOnDuplicate,
        string recv,
        ExpressionSyntax keyExpr,
        ExpressionSyntax valExpr,
        Location location,
        EmitState state,
        List<string> pre)
    {
        state.Method.UsesMemoryArena = true;
        state.Method.UsesError = true;
        context.UsesMemoryArena = true;
        var k = LowerExpression(keyExpr, state, pre);
        var v = LowerExpression(valExpr, state, pre);
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var oom = context.RegisterError("OutOfMemoryException", line, "Not enough memory for dictionary allocation.");
        if (throwOnDuplicate)
        {
            var dup = context.RegisterError("ArgumentException", line, "An item with the same key has already been added.");
            return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_dict_add(&({recv}), {k}, {v}, memory, memory_length, {memUsed}, error, {dup}, {oom})");
        }
        return string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_dict_try_add(&({recv}), {k}, {v}, memory, memory_length, {memUsed}, error, {oom})");
    }

    private bool TryLowerHashSetMethod(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        string recv,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        var rawArgs = invocation.ArgumentList.Arguments;
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        switch (method.Name)
        {
            case "Add" when rawArgs.Count == 1:
            {
                state.Method.UsesMemoryArena = true;
                state.Method.UsesError = true;
                context.UsesMemoryArena = true;
                var val = LowerExpression(rawArgs[0].Expression, state, pre);
                var oom = context.RegisterError("OutOfMemoryException", line, "Not enough memory for hashset allocation.");
                rendered = string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_hashset_add(&({recv}), {val}, memory, memory_length, {memUsed}, error, {oom})");
                return true;
            }
            case "Contains" when rawArgs.Count == 1:
                rendered = $"csharp2cuda_hashset_contains(&({recv}), {LowerExpression(rawArgs[0].Expression, state, pre)})";
                return true;
            case "Remove" when rawArgs.Count == 1:
                rendered = $"csharp2cuda_hashset_remove(&({recv}), {LowerExpression(rawArgs[0].Expression, state, pre)})";
                return true;
            case "Clear" when rawArgs.Count == 0:
                rendered = $"csharp2cuda_hashset_clear(&({recv}))";
                return true;
            default:
                rendered = string.Empty;
                return false;
        }
    }

    private bool TryLowerRandomCall(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        rendered = string.Empty;
        if (!MarkedRandomHelper.IsRandomType(method.ContainingType) ||
            method.IsStatic ||
            invocation.Expression is not MemberAccessExpressionSyntax ma)
        {
            return false;
        }
        context.UsesRandomHelper = true;
        context.UsesIntHelpers = true;
        var recv = LowerExpression(ma.Expression, state, pre);
        var recvPtr = $"&({recv})";
        var rawArgs = invocation.ArgumentList.Arguments;
        var args = new List<string>(rawArgs.Count + 1);
        if (string.Equals(method.Name, "NextBytes", StringComparison.Ordinal) && rawArgs.Count == 1)
        {
            var bufExpr = rawArgs[0].Expression;
            var buf = LowerExpression(bufExpr, state, pre);
            var bufSym = state.Method.Model.GetSymbolInfo(bufExpr).Symbol;
            var lenExpr = bufSym is not null && state.LengthNames.TryGetValue(bufSym, out var ln) ? ln : $"{buf}_length";
            args.Add(buf);
            args.Add(lenExpr);
        }
        else
        {
            for (var i = 0; i < rawArgs.Count; i++)
                args.Add(LowerExpression(rawArgs[i].Expression, state, pre));
        }
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var needsError = (method.Name is "Next" or "NextInt64" && rawArgs.Count > 0) ||
            (string.Equals(method.Name, "NextBytes", StringComparison.Ordinal) && method.Parameters.Length == 1 &&
             method.Parameters[0].Type is not INamedTypeSymbol { Name: "Span" });
        var argOor = "0";
        var argNull = "0";
        if (needsError)
        {
            state.Method.UsesError = true;
            argOor = context.RegisterError("ArgumentOutOfRangeException", line, "Random range argument is invalid.").ToString(CultureInfo.InvariantCulture);
            argNull = context.RegisterError("ArgumentNullException", line, "Buffer cannot be null.").ToString(CultureInfo.InvariantCulture);
        }
        return MarkedRandomHelper.TryTranslateRandomMethod(method, recvPtr, args, "error", argOor, argNull, out rendered);
    }

    private bool TryLowerExtendedNumericCall(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        rendered = string.Empty;
        var owner = method.ContainingType;
        if (owner is null)
            return false;
        var ownerName = owner.ConstructedFrom.ToDisplayString();
        if (ownerName is "System.Numerics.Vector" or "System.Runtime.Intrinsics.Vector64" or
            "System.Runtime.Intrinsics.Vector128" or "System.Runtime.Intrinsics.Vector256")
        {
            return TryLowerVectorStaticCall(invocation, method, state, pre, out rendered);
        }
        var kind = MarkedNumericTypes.ClassifyType(owner);
        if (kind == MarkedNumericTypes.NumericTypeKind.None)
            return false;
        RecordExtendedNumericHelper(kind);
        var args = LowerInvocationArguments(invocation, state, pre);
        if (!method.IsStatic && invocation.Expression is MemberAccessExpressionSyntax ma)
            args.Insert(0, LowerExpression(ma.Expression, state, pre));
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var memArgs = $"memory, memory_length, {memUsed}";
        return DispatchExtendedNumericMethod(kind, method.Name, args, line, memArgs, state, out rendered);
    }

    private bool DispatchExtendedNumericMethod(
        MarkedNumericTypes.NumericTypeKind kind,
        string methodName,
        List<string> args,
        int line,
        string memArgs,
        EmitState state,
        out string rendered)
    {
        switch (kind)
        {
            case MarkedNumericTypes.NumericTypeKind.Decimal:
            {
                var argErr = "0";
                if (string.Equals(methodName, "Round", StringComparison.Ordinal))
                {
                    state.Method.UsesError = true;
                    argErr = context.RegisterError("ArgumentOutOfRangeException", line, "Decimal.Round argument out of range.").ToString(CultureInfo.InvariantCulture);
                }
                if (string.Equals(methodName, "CompareTo", StringComparison.Ordinal) && args.Count == 2)
                {
                    rendered = $"csharp2cuda_decimal_compare({args[0]}, {args[1]})";
                    return true;
                }
                return MarkedNumericTypes.TryTranslateDecimalMethod(methodName, args, "error", argErr, out rendered);
            }
            case MarkedNumericTypes.NumericTypeKind.Half:
                return TryLowerHalfMethod(methodName, args, out rendered);
            case MarkedNumericTypes.NumericTypeKind.Int128:
            case MarkedNumericTypes.NumericTypeKind.UInt128:
                return TryLowerInt128Method(kind == MarkedNumericTypes.NumericTypeKind.Int128, methodName, args, out rendered);
            case MarkedNumericTypes.NumericTypeKind.Complex:
                return MarkedNumericTypes.TryTranslateComplexMethod(methodName, args, out rendered);
            case MarkedNumericTypes.NumericTypeKind.BigInteger:
            {
                state.Method.UsesMemoryArena = true;
                state.Method.UsesError = true;
                context.UsesMemoryArena = true;
                var div0 = context.RegisterError("DivideByZeroException", line, "Attempted to divide by zero.").ToString(CultureInfo.InvariantCulture);
                var oom = context.RegisterError("OutOfMemoryException", line, "Not enough memory for BigInteger operation.").ToString(CultureInfo.InvariantCulture);
                return MarkedNumericTypes.TryTranslateBigIntegerMethod(methodName, args, memArgs, "error", div0, oom, out rendered);
            }
            default:
                rendered = string.Empty;
                return false;
        }
    }

    private static bool TryLowerHalfMethod(string methodName, List<string> args, out string rendered)
    {
        rendered = (methodName, args.Count) switch
        {
            ("Abs", 1) => $"csharp2cuda_half_abs({args[0]})",
            ("Sqrt", 1) => $"csharp2cuda_half_sqrt({args[0]})",
            ("IsNaN", 1) => $"csharp2cuda_half_is_nan({args[0]})",
            ("Equals", 2) => $"csharp2cuda_half_eq({args[0]}, {args[1]})",
            _ => string.Empty
        };
        return rendered.Length > 0;
    }

    private static bool TryLowerInt128Method(bool isSigned, string methodName, List<string> args, out string rendered)
    {
        var p = isSigned ? "i128" : "u128";
        rendered = (methodName, args.Count) switch
        {
            ("CompareTo", 2) or ("Compare", 2) => $"csharp2cuda_{p}_compare({args[0]}, {args[1]})",
            ("Equals", 2) => $"csharp2cuda_{p}_eq({args[0]}, {args[1]})",
            _ => string.Empty
        };
        return rendered.Length > 0;
    }

    private bool TryLowerVectorStaticCall(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        usesVectorHelper = true;
        var vecType = method.ReturnType;
        var kind = MarkedNumericTypes.ClassifyType(vecType);
        if (kind == MarkedNumericTypes.NumericTypeKind.None && method.Parameters.Length > 0)
        {
            vecType = method.Parameters[0].Type;
            kind = MarkedNumericTypes.ClassifyType(vecType);
        }
        if (kind == MarkedNumericTypes.NumericTypeKind.None || vecType is not INamedTypeSymbol { TypeArguments.Length: 1 } vecNamed)
        {
            rendered = string.Empty;
            return false;
        }
        var elemCuda = FormatType(vecNamed.TypeArguments[0]);
        var args = LowerInvocationArguments(invocation, state, pre);
        var argErr = "0";
        if (method.Name is "GetElement" or "WithElement")
        {
            state.Method.UsesError = true;
            var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            argErr = context.RegisterError("ArgumentOutOfRangeException", line, "Vector element index out of range.").ToString(CultureInfo.InvariantCulture);
        }
        return MarkedNumericTypes.TryTranslateVectorMethod(kind, elemCuda, method.Name, args, "error", argErr, out rendered);
    }

    private bool TryLowerCommonFrameworkInvocation(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        var typeName = method.ContainingType?.ToDisplayString();
        if (string.Equals(typeName, "System.Numerics.BitOperations", StringComparison.Ordinal))
            return TryLowerBitOperations(method, invocation, state, pre, out rendered);
        if (string.Equals(typeName, "System.BitConverter", StringComparison.Ordinal))
            return TryLowerBitConverter(method, invocation, state, pre, out rendered);
        if (string.Equals(typeName, "System.Threading.Volatile", StringComparison.Ordinal))
            return TryLowerVolatile(method, invocation, state, pre, out rendered);
        if (!method.IsStatic && method.Name is "CompareTo" or "Equals")
            return TryLowerPrimitiveCompareOrEquals(method, invocation, state, pre, out rendered);
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerCommonMathMethod(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        string[] args,
        bool isDouble,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        var paramType = method.Parameters.Length > 0 ? method.Parameters[0].Type : null;
        if (paramType?.SpecialType == SpecialType.System_Decimal)
            return TryLowerDecimalMathMethod(method, invocation, args, state, pre, out rendered);
        switch (method.Name)
        {
            case "Abs" when args.Length == 1 && paramType is not null:
                rendered = LowerMathAbs(paramType, args[0], invocation.GetLocation(), state, pre);
                return true;
            case "Sign" when args.Length == 1 && paramType is not null:
                rendered = LowerMathSign(paramType, args[0], invocation.GetLocation(), state, pre);
                return true;
            case "Clamp" when args.Length == 3 && paramType is not null:
                rendered = LowerMathClamp(paramType, args, invocation.GetLocation(), state, pre);
                return true;
            case "Truncate" when args.Length == 1:
                rendered = $"{(isDouble ? "trunc" : "truncf")}({args[0]})";
                return true;
            case "CopySign" when args.Length == 2:
                rendered = $"{(isDouble ? "copysign" : "copysignf")}({args[0]}, {args[1]})";
                return true;
            case "Round":
                return TryLowerMathRound(method, invocation, args, isDouble, state, out rendered);
            default:
                rendered = string.Empty;
                return false;
        }
    }

    private bool TryLowerDecimalMathMethod(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        string[] args,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        context.UsesDecimalHelper = true;
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        switch (method.Name)
        {
            case "Abs" when args.Length == 1:
                rendered = $"csharp2cuda_decimal_abs({args[0]})";
                return true;
            case "Sign" when args.Length == 1:
                rendered = $"csharp2cuda_decimal_compare({args[0]}, csharp2cuda_decimal{{ 0u, 0u, 0u, 0x00000000u }})";
                return true;
            case "Min" or "Max" when args.Length == 2:
            {
                var a = state.NextTemp("c2c_a");
                var b = state.NextTemp("c2c_b");
                pre.Add($"csharp2cuda_decimal {a} = {args[0]};");
                pre.Add($"csharp2cuda_decimal {b} = {args[1]};");
                var cmpOp = string.Equals(method.Name, "Min", StringComparison.Ordinal) ? "<=" : ">=";
                rendered = $"((csharp2cuda_decimal_compare({a}, {b}) {cmpOp} 0) ? {a} : {b})";
                return true;
            }
            case "Clamp" when args.Length == 3:
            {
                state.Method.UsesError = true;
                var v = state.NextTemp("c2c_v");
                var lo = state.NextTemp("c2c_lo");
                var hi = state.NextTemp("c2c_hi");
                var argCode = context.RegisterError("ArgumentException", line, "min cannot be greater than max.");
                pre.Add($"csharp2cuda_decimal {v} = {args[0]};");
                pre.Add($"csharp2cuda_decimal {lo} = {args[1]};");
                pre.Add($"csharp2cuda_decimal {hi} = {args[2]};");
                pre.Add($"if (csharp2cuda_decimal_compare({lo}, {hi}) > 0) {BuildErrorActionStatement(state, argCode)}");
                rendered = $"((csharp2cuda_decimal_compare({v}, {lo}) < 0) ? {lo} : ((csharp2cuda_decimal_compare({v}, {hi}) > 0) ? {hi} : {v}))";
                return true;
            }
            default:
            {
                var argErr = "0";
                if (string.Equals(method.Name, "Round", StringComparison.Ordinal))
                {
                    state.Method.UsesError = true;
                    argErr = context.RegisterError("ArgumentOutOfRangeException", line, "Math.Round argument out of range.").ToString(CultureInfo.InvariantCulture);
                }
                return MarkedNumericTypes.TryTranslateDecimalMethod(method.Name, args, "error", argErr, out rendered);
            }
        }
    }

    private string LowerMathAbs(ITypeSymbol paramType, string arg, Location location, EmitState state, List<string> pre)
    {
        if (paramType.SpecialType == SpecialType.System_Double)
            return $"fabs({arg})";
        if (paramType.SpecialType == SpecialType.System_Single)
            return $"fabsf({arg})";
        var isSigned = paramType.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or
            SpecialType.System_Int32 or SpecialType.System_Int64;
        if (!isSigned)
            return $"({arg})";
        state.Method.UsesError = true;
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var ovCode = context.RegisterError("OverflowException", line, "Negating the minimum value of a twos complement number is invalid.");
        var cType = FormatType(paramType);
        var tmp = state.NextTemp("c2c_abs");
        var (minLit, negExpr) = paramType.SpecialType switch
        {
            SpecialType.System_SByte => ("((signed char)-128)", $"((signed char)(-(int)({tmp})))"),
            SpecialType.System_Int16 => ("((short)-32768)", $"((short)(-(int)({tmp})))"),
            SpecialType.System_Int64 => ("(-9223372036854775807LL - 1LL)", $"csharp2cuda_i64_neg({tmp})"),
            _ => ("(-2147483647 - 1)", $"csharp2cuda_i32_neg({tmp})")
        };
        if (paramType.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
            context.UsesIntHelpers = true;
        pre.Add($"{cType} {tmp} = {arg};");
        pre.Add($"if ({tmp} == {minLit}) {BuildErrorActionStatement(state, ovCode)}");
        return $"(({tmp} < 0) ? {negExpr} : {tmp})";
    }

    private string LowerMathSign(ITypeSymbol paramType, string arg, Location location, EmitState state, List<string> pre)
    {
        var cType = FormatType(paramType);
        var tmp = state.NextTemp("c2c_sign");
        pre.Add($"{cType} {tmp} = {arg};");
        if (paramType.SpecialType is SpecialType.System_Double or SpecialType.System_Single)
        {
            state.Method.UsesError = true;
            var line = location.GetLineSpan().StartLinePosition.Line + 1;
            var nanCode = context.RegisterError("ArithmeticException", line, "Function does not accept floating point Not-a-Number values.");
            var zero = paramType.SpecialType == SpecialType.System_Double ? "0.0" : "0.0f";
            pre.Add($"if (isnan({tmp})) {BuildErrorActionStatement(state, nanCode)}");
            return $"(({tmp} < {zero}) ? -1 : (({tmp} > {zero}) ? 1 : 0))";
        }
        return $"(({tmp} < 0) ? -1 : (({tmp} > 0) ? 1 : 0))";
    }

    private string LowerMathClamp(ITypeSymbol paramType, string[] args, Location location, EmitState state, List<string> pre)
    {
        var cType = FormatType(paramType);
        var v = state.NextTemp("c2c_v");
        var lo = state.NextTemp("c2c_lo");
        var hi = state.NextTemp("c2c_hi");
        state.Method.UsesError = true;
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var argCode = context.RegisterError("ArgumentException", line, "min cannot be greater than max.");
        pre.Add($"{cType} {v} = {args[0]};");
        pre.Add($"{cType} {lo} = {args[1]};");
        pre.Add($"{cType} {hi} = {args[2]};");
        pre.Add($"if ({lo} > {hi}) {BuildErrorActionStatement(state, argCode)}");
        return $"(({v} < {lo}) ? {lo} : (({v} > {hi}) ? {hi} : {v}))";
    }

    private static bool TryLowerMathRound(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        string[] args,
        bool isDouble,
        EmitState state,
        out string rendered)
    {
        if (args.Length == 1)
        {
            rendered = $"{(isDouble ? "nearbyint" : "nearbyintf")}({args[0]})";
            return true;
        }
        if (args.Length == 2 &&
            method.Parameters.Length == 2 &&
            string.Equals(method.Parameters[1].Type.ToDisplayString(), "System.MidpointRounding", StringComparison.Ordinal))
        {
            var modeConst = state.Method.Model.GetConstantValue(invocation.ArgumentList.Arguments[1].Expression);
            if (modeConst.HasValue && modeConst.Value is int mode)
            {
                var fn = mode switch
                {
                    0 => isDouble ? "nearbyint" : "nearbyintf",
                    1 => isDouble ? "round" : "roundf",
                    2 => isDouble ? "trunc" : "truncf",
                    3 => isDouble ? "floor" : "floorf",
                    4 => isDouble ? "ceil" : "ceilf",
                    _ => null
                };
                if (fn is not null)
                {
                    rendered = $"{fn}({args[0]})";
                    return true;
                }
            }
        }
        rendered = string.Empty;
        return false;
    }

    private string LowerMathMinMax(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        string[] args,
        EmitState state,
        List<string> pre)
    {
        if (MarkedContext.IsExactMinMaxMethod(method))
        {
            context.UsesFloatMinMaxHelpers = true;
            return $"{BuildMinMaxHelperName(method.Parameters[0].Type.SpecialType, string.Equals(method.Name, "Min", StringComparison.Ordinal))}({args[0]}, {args[1]})";
        }
        if (method.Parameters.Length == 2 &&
            CudaMarkedMethodTranspiler.IsIntegralType(method.Parameters[0].Type) &&
            method.Parameters[0].Type.SpecialType == method.Parameters[1].Type.SpecialType)
        {
            var cType = FormatType(method.Parameters[0].Type);
            var a = state.NextTemp("c2c_a");
            var b = state.NextTemp("c2c_b");
            pre.Add($"{cType} {a} = {args[0]};");
            pre.Add($"{cType} {b} = {args[1]};");
            var op = string.Equals(method.Name, "Min", StringComparison.Ordinal) ? "<" : ">";
            return $"(({a} {op} {b}) ? {a} : {b})";
        }
        context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "unsupported exact math intrinsic", "Use Supprocom.CSharp2CUDA.Functions if CUDA rounding is intended");
        return "0";
    }

    private bool TryLowerBitOperations(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        var rawArgs = invocation.ArgumentList.Arguments;
        if (rawArgs.Count == 0 || method.Parameters.Length == 0)
        {
            rendered = string.Empty;
            return false;
        }
        var p0 = method.Parameters[0].Type.SpecialType;
        var is64 = p0 is SpecialType.System_UInt64 or SpecialType.System_Int64;
        var x = LowerExpression(rawArgs[0].Expression, state, pre);
        switch (method.Name)
        {
            case "PopCount" when rawArgs.Count == 1:
                rendered = is64 ? $"__popcll((unsigned long long)({x}))" : $"__popc((unsigned int)({x}))";
                return true;
            case "LeadingZeroCount" when rawArgs.Count == 1:
                rendered = is64 ? $"__clzll((long long)(unsigned long long)({x}))" : $"__clz((int)(unsigned int)({x}))";
                return true;
            case "TrailingZeroCount" when rawArgs.Count == 1:
                rendered = LowerBitOpTrailingZeroCount(x, is64, state, pre);
                return true;
            case "Log2" when rawArgs.Count == 1:
                rendered = LowerBitOpLog2(x, is64, state, pre);
                return true;
            case "IsPow2" when rawArgs.Count == 1:
                rendered = LowerBitOpIsPow2(x, method.Parameters[0].Type, state, pre);
                return true;
            case "RotateLeft" or "RotateRight" when rawArgs.Count == 2:
                rendered = LowerBitOpRotate(x, LowerExpression(rawArgs[1].Expression, state, pre), is64, string.Equals(method.Name, "RotateLeft", StringComparison.Ordinal), state, pre);
                return true;
            default:
                rendered = string.Empty;
                return false;
        }
    }

    private static string LowerBitOpTrailingZeroCount(string x, bool is64, EmitState state, List<string> pre)
    {
        var tmp = state.NextTemp("c2c_tzc");
        if (is64)
        {
            pre.Add($"unsigned long long {tmp} = (unsigned long long)({x});");
            return $"(({tmp} == 0ull) ? 64 : (__ffsll((long long){tmp}) - 1))";
        }
        pre.Add($"unsigned int {tmp} = (unsigned int)({x});");
        return $"(({tmp} == 0u) ? 32 : (__ffs((int){tmp}) - 1))";
    }

    private static string LowerBitOpLog2(string x, bool is64, EmitState state, List<string> pre)
    {
        var tmp = state.NextTemp("c2c_l2");
        if (is64)
        {
            pre.Add($"unsigned long long {tmp} = (unsigned long long)({x});");
            return $"(({tmp} == 0ull) ? 0 : (63 - __clzll((long long){tmp})))";
        }
        pre.Add($"unsigned int {tmp} = (unsigned int)({x});");
        return $"(({tmp} == 0u) ? 0 : (31 - __clz((int){tmp})))";
    }

    private string LowerBitOpIsPow2(string x, ITypeSymbol paramType, EmitState state, List<string> pre)
    {
        var cType = FormatType(paramType);
        var tmp = state.NextTemp("c2c_pow2");
        pre.Add($"{cType} {tmp} = {x};");
        var isSigned = paramType.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64;
        var guard = isSigned ? $"{tmp} > 0" : $"{tmp} != 0";
        return $"(({guard}) && (({tmp} & ({tmp} - 1)) == 0))";
    }

    private static string LowerBitOpRotate(string x, string offset, bool is64, bool isLeft, EmitState state, List<string> pre)
    {
        var v = state.NextTemp("c2c_rot");
        var s = state.NextTemp("c2c_s");
        var uType = is64 ? "unsigned long long" : "unsigned int";
        var mask = is64 ? "63u" : "31u";
        var width = is64 ? "64u" : "32u";
        pre.Add($"{uType} {v} = ({uType})({x});");
        pre.Add($"unsigned int {s} = (unsigned int)({offset}) & {mask};");
        return isLeft
            ? $"(({s} == 0u) ? {v} : (({v} << {s}) | ({v} >> ({width} - {s}))))"
            : $"(({s} == 0u) ? {v} : (({v} >> {s}) | ({v} << ({width} - {s}))))";
    }

    private bool TryLowerBitConverter(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        if (invocation.ArgumentList.Arguments.Count != 1)
        {
            rendered = string.Empty;
            return false;
        }
        var x = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
        switch (method.Name)
        {
            case "SingleToInt32Bits": rendered = $"__float_as_int({x})"; return true;
            case "Int32BitsToSingle": rendered = $"__int_as_float({x})"; return true;
            case "SingleToUInt32Bits": rendered = $"__float_as_uint({x})"; return true;
            case "UInt32BitsToSingle": rendered = $"__uint_as_float({x})"; return true;
            case "DoubleToInt64Bits": rendered = $"__double_as_longlong({x})"; return true;
            case "Int64BitsToDouble": rendered = $"__longlong_as_double({x})"; return true;
            case "DoubleToUInt64Bits": rendered = $"((unsigned long long)__double_as_longlong({x}))"; return true;
            case "UInt64BitsToDouble": rendered = $"__longlong_as_double((long long)({x}))"; return true;
            case "HalfToUInt16Bits":
                context.UsesHalfHelper = true;
                rendered = $"({x}).bits";
                return true;
            case "UInt16BitsToHalf":
                context.UsesHalfHelper = true;
                rendered = $"csharp2cuda_half{{ (unsigned short)({x}) }}";
                return true;
            case "HalfToInt16Bits":
                context.UsesHalfHelper = true;
                context.UsesIntHelpers = true;
                rendered = $"csharp2cuda_i16_from_bits((unsigned int)({x}).bits)";
                return true;
            case "Int16BitsToHalf":
                context.UsesHalfHelper = true;
                rendered = $"csharp2cuda_half{{ (unsigned short)({x}) }}";
                return true;
            default:
                rendered = string.Empty;
                return false;
        }
    }

    private bool TryLowerVolatile(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        var rawArgs = invocation.ArgumentList.Arguments;
        if (string.Equals(method.Name, "Read", StringComparison.Ordinal) && rawArgs.Count == 1)
        {
            var loc = LowerExpression(rawArgs[0].Expression, state, pre);
            var elemType = FormatType(method.ReturnType);
            rendered = $"(*(({elemType} const volatile*)(&({loc}))))";
            return true;
        }
        if (string.Equals(method.Name, "Write", StringComparison.Ordinal) && rawArgs.Count == 2)
        {
            var loc = LowerExpression(rawArgs[0].Expression, state, pre);
            var val = LowerExpression(rawArgs[1].Expression, state, pre);
            var elemType = FormatType(method.Parameters[1].Type);
            rendered = $"(*(({elemType} volatile*)(&({loc}))) = ({elemType})({val}))";
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerPrimitiveCompareOrEquals(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        rendered = string.Empty;
        var owner = method.ContainingType;
        if (owner is null ||
            invocation.ArgumentList.Arguments.Count != 1 ||
            invocation.Expression is not MemberAccessExpressionSyntax ma)
        {
            return false;
        }
        var st = owner.SpecialType;
        var isPrimitive = st is SpecialType.System_Boolean or SpecialType.System_Char or
            SpecialType.System_SByte or SpecialType.System_Byte or
            SpecialType.System_Int16 or SpecialType.System_UInt16 or
            SpecialType.System_Int32 or SpecialType.System_UInt32 or
            SpecialType.System_Int64 or SpecialType.System_UInt64 or
            SpecialType.System_Single or SpecialType.System_Double;
        if (!isPrimitive)
            return false;
        var a = LowerExpression(ma.Expression, state, pre);
        var b = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
        var isFp = st is SpecialType.System_Double or SpecialType.System_Single;
        if (string.Equals(method.Name, "Equals", StringComparison.Ordinal))
        {
            if (isFp)
            {
                context.UsesFloatCompareHelpers = true;
                rendered = $"csharp2cuda_{(st == SpecialType.System_Double ? "f64" : "f32")}_equals({a}, {b})";
                return true;
            }
            rendered = $"(({a}) == ({b}))";
            return true;
        }
        if (isFp)
        {
            context.UsesFloatCompareHelpers = true;
            rendered = $"csharp2cuda_{(st == SpecialType.System_Double ? "f64" : "f32")}_compare_to({a}, {b})";
            return true;
        }
        var cType = FormatType(owner);
        var ta = state.NextTemp("c2c_cmp_a");
        var tb = state.NextTemp("c2c_cmp_b");
        pre.Add($"{cType} {ta} = {a};");
        pre.Add($"{cType} {tb} = {b};");
        rendered = $"(({ta} < {tb}) ? -1 : (({ta} > {tb}) ? 1 : 0))";
        return true;
    }

    private sealed class EmitState(MarkedMethodPlan method, StringBuilder body, HashSet<string> reservedNames)
    {
        private readonly HashSet<string> usedNames = new(reservedNames, StringComparer.Ordinal);
        private int tempCounter;

        public MarkedMethodPlan Method { get; } = method;
        public StringBuilder Body { get; } = body;
        public Dictionary<ISymbol, string> Aliases { get; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ISymbol, string> LocalNames { get; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ISymbol, string> LengthNames { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<ISymbol> LocalLists { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<ISymbol> LocalArrays { get; } = new(SymbolEqualityComparer.Default);
        public Stack<TryFrame> TryFrames { get; } = new();
        public Stack<BlockOomSlot> BlockOomFrames { get; } = new();
        public bool InDryRun { get; set; }
        public bool InCaptureWinningError { get; set; }
        public bool SkipNonLocalWrites => InDryRun || InCaptureWinningError;
        public bool InOneRoundMinError { get; set; }
        public bool InPhaseTwoWrite { get; set; }
        public bool HasPendingUnroll { get; set; }
        public int? PendingUnrollCount { get; set; }
        public bool InParallelBody { get; set; }
        public bool InsideThreadZeroFallback { get; set; }
        public int ControlDepth { get; set; }
        public int BranchDepth { get; set; }
        public string? ThreadZeroExitLabel { get; set; }
        public string? CaptureExitLabel { get; set; }
        public string StepExpr { get; set; } = "0";

        public string RegisterLocal(ISymbol local)
        {
            if (LocalNames.TryGetValue(local, out var existing))
                return existing;
            var candidate = usedNames.Contains(local.Name) || local.Name.StartsWith("c2c_", StringComparison.Ordinal) || local.Name.StartsWith("csharp2cuda_", StringComparison.Ordinal)
                ? $"local_{local.Name}"
                : local.Name;
            var name = candidate;
            var suffix = 2;
            while (!usedNames.Add(name))
                name = $"{candidate}_{suffix++}";
            LocalNames[local] = name;
            return name;
        }

        public string RegisterLocalLengthName(ISymbol local)
        {
            var name = NextTemp($"{local.Name}_length");
            LengthNames[local] = name;
            return name;
        }

        public string NextTemp(string prefix)
        {
            string name;
            do
            {
                name = $"{prefix}_{tempCounter++}";
            }
            while (!usedNames.Add(name));
            return name;
        }
    }
}
