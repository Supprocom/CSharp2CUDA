using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.LoopAnalysis;
using Supprocom.CSharp2CUDA.MarkedMethods;
using Xunit;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedRecursionLowerer;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedStringHelpers;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodPatch6StringsRecursionTests
{
    [Fact]
    public void StringLiteralEncodingProducesExactUtf16UnitsAndDeduplicatesPool()
    {
        var pool = new StringLiteralPool();
        var hello = pool.GetOrAdd("Hello");
        var empty = pool.GetOrAdd(string.Empty);
        var emoji = pool.GetOrAdd("\U0001F600");
        var duplicate = pool.GetOrAdd("Hello");

        Assert.Equal(0, hello.Id);
        Assert.Equal(hello.Id, duplicate.Id);
        Assert.Equal(3, pool.Entries.Count);
        Assert.Equal("static __device__ const unsigned short c2c_str_0[] = { 72, 101, 108, 108, 111 };", hello.Declaration);
        Assert.Equal("csharp2cuda_string{ c2c_str_0, 5 }", hello.ValueExpression);
        Assert.Equal("static __device__ const unsigned short c2c_str_1[] = { 0 };", empty.Declaration);
        Assert.Equal(0, empty.Length);
        Assert.Equal("csharp2cuda_string{ c2c_str_1, 0 }", empty.ValueExpression);
        Assert.Equal("static __device__ const unsigned short c2c_str_2[] = { 55357, 56832 };", emoji.Declaration);
        Assert.Equal(2, emoji.Length);

        var decls = pool.EmitDeclarations();
        Assert.Contains("c2c_str_0[]", decls, StringComparison.Ordinal);
        Assert.Contains("c2c_str_1[]", decls, StringComparison.Ordinal);
        Assert.Contains("c2c_str_2[]", decls, StringComparison.Ordinal);
    }

    [Fact]
    public void KernelStringParameterLoweringAndNullCheckGuard()
    {
        var parameters = GetKernelStringParameters("text");
        Assert.Equal(2, parameters.Length);
        Assert.Equal(("const unsigned short*", "text"), parameters[0]);
        Assert.Equal(("int", "text_length"), parameters[1]);

        var binding = FormatKernelStringBinding("text");
        Assert.Equal("csharp2cuda_string text_str = csharp2cuda_string_from_param(text, text_length);", binding);

        var voidGuard = FormatNullCheckGuard("text_str", 1);
        Assert.Equal("if (!csharp2cuda_str_check_not_null(text_str, error, 1)) return;", voidGuard);

        var valueGuard = FormatNullCheckGuard("text_str", 2, "0");
        Assert.Equal("if (!csharp2cuda_str_check_not_null(text_str, error, 2)) return 0;", valueGuard);
    }

    [Fact]
    public void CoreAndOrdinalStringHelpersPreserveNullVsEmptySemantics()
    {
        var emitted = EmitRequestedHelpers(StringHelperKind.All);
        Assert.Contains("struct csharp2cuda_string", emitted, StringComparison.Ordinal);
        Assert.Contains("const unsigned short* data;", emitted, StringComparison.Ordinal);
        Assert.Contains("int length;", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_empty_str_data[1] = { 0 };", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_string_null()", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_string_empty()", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_equals(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_compare_ordinal(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_starts_with(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_ends_with(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_index_of_char(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_index_of_str(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_contains(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_substring(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_concat(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_concat3(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_trim(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_trim_start(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_trim_end(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_is_null_or_empty(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_is_null_or_whitespace(", emitted, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<unsigned short>(memory, memory_length, memory_used", emitted, StringComparison.Ordinal);
    }

    [Fact]
    public void OnDemandStringHelperEmissionIncludesOnlyRequiredDependencies()
    {
        Assert.Equal(string.Empty, EmitRequestedHelpers(StringHelperKind.None));

        var equalsOnly = EmitRequestedHelpers(StringHelperKind.Equals);
        Assert.Contains("struct csharp2cuda_string", equalsOnly, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_equals(", equalsOnly, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_str_concat(", equalsOnly, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_str_trim(", equalsOnly, StringComparison.Ordinal);

        var trimOnly = EmitRequestedHelpers(StringHelperKind.Trim);
        Assert.Contains("csharp2cuda_char_is_whitespace(", trimOnly, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_trim(", trimOnly, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_str_substring(", trimOnly, StringComparison.Ordinal);

        var containsOnly = EmitRequestedHelpers(StringHelperKind.Contains);
        Assert.Contains("csharp2cuda_str_index_of_char(", containsOnly, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_index_of_str(", containsOnly, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_contains(", containsOnly, StringComparison.Ordinal);
    }

    [Fact]
    public void WhiteSpaceHelperMatchesDotNetCharIsWhiteSpaceForAllUtf16CodeUnits()
    {
        for (var code = 0; code <= ushort.MaxValue; code++)
        {
            var expected = char.IsWhiteSpace((char)code);
            var actual = EvalCudaWhiteSpacePredicate((ushort)code);
            Assert.Equal(expected, actual);
        }
    }

    [Fact]
    public void StringCallClassificationAcceptsOrdinalOperations()
    {
        const string source = """
            using System;
            public static class StringOps
            {
                public static int Check(string a, string b, string c)
                {
                    var eq = string.Equals(a, b, StringComparison.Ordinal);
                    var cmp = string.CompareOrdinal(a, b);
                    var sw = a.StartsWith(b, StringComparison.Ordinal);
                    var ew = a.EndsWith(b, StringComparison.Ordinal);
                    var ic = a.IndexOf('x');
                    var is2 = a.IndexOf(b, 1, StringComparison.Ordinal);
                    var ct = a.Contains(b);
                    var sub = a.Substring(0, 1);
                    var cat2 = string.Concat(a, b);
                    var cat3 = string.Concat(a, b, c);
                    var tr = a.Trim();
                    var ts = a.TrimStart();
                    var te = a.TrimEnd();
                    var ne = string.IsNullOrEmpty(a);
                    var nw = string.IsNullOrWhiteSpace(a);
                    return (eq && sw && ew && ct && ne && nw ? 1 : 0) + cmp + ic + is2 + sub.Length + cat2.Length + cat3.Length + tr.Length + ts.Length + te.Length;
                }
            }
            """;

        var (context, method) = BuildSingleMethodContext(source, "Check");
        var ops = ClassifyAllStringInvocations(method, context);
        Assert.Empty(context.Diagnostics);
        AssertAllExpectedStringOperations(ops);
    }

    [Fact]
    public void StringOperationMemoryArenaRequirementsMatchAllocatingOperations()
    {
        Assert.True(RequiresMemoryArena(StringOperationKind.Substring));
        Assert.True(RequiresMemoryArena(StringOperationKind.SubstringFrom));
        Assert.True(RequiresMemoryArena(StringOperationKind.Concat2));
        Assert.True(RequiresMemoryArena(StringOperationKind.Concat3));
        Assert.False(RequiresMemoryArena(StringOperationKind.Equals));
        Assert.False(RequiresMemoryArena(StringOperationKind.CompareOrdinal));
        Assert.False(RequiresMemoryArena(StringOperationKind.Trim));
        Assert.False(RequiresMemoryArena(StringOperationKind.IndexOfChar));
    }

    [Fact]
    public void StringGetHashCodeAndCultureSensitiveComparisonsAreRefusedWithCs2Cuda061()
    {
        const string source = """
            using System;
            public static class RefusedStringOps
            {
                public static int Bad(string a, string b)
                {
                    var h1 = a.GetHashCode();
                    var h2 = a.GetHashCode(StringComparison.Ordinal);
                    var c1 = a.Equals(b, StringComparison.CurrentCulture);
                    var c2 = a.StartsWith(b, StringComparison.InvariantCulture);
                    var c3 = a.EndsWith(b, StringComparison.CurrentCultureIgnoreCase);
                    var c4 = a.IndexOf(b, StringComparison.OrdinalIgnoreCase);
                    var c5 = string.Compare(a, b);
                    return h1 + h2 + c4 + c5 + (c1 || c2 || c3 ? 1 : 0);
                }
            }
            """;

        var (context, method) = BuildSingleMethodContext(source, "Bad");
        var ops = ClassifyAllStringInvocations(method, context);
        Assert.Empty(ops);
        Assert.Equal(7, context.Diagnostics.Count);
        for (var i = 0; i < context.Diagnostics.Count; i++)
            Assert.Equal("CS2CUDA061", context.Diagnostics[i].Id);
    }

    [Fact]
    public void CallGraphSccAnalysisClassifiesNonRecursiveTailGeneralAndMutualRecursion()
    {
        const string source = """
            public static class RecursionSamples
            {
                public static int Leaf(int x) => x + 1;
                public static int Gcd(int a, int b) => b == 0 ? a : Gcd(b, a % b);
                public static int Fib(int n) => n < 2 ? n : Fib(n - 1) + Fib(n - 2);
                public static bool IsEven(int n) => n == 0 ? true : IsOdd(n - 1);
                public static bool IsOdd(int n) => n == 0 ? false : IsEven(n - 1);
            }
            """;

        var context = BuildContextFromSource(source);
        var analysis = Analyze(context);

        Assert.Equal(RecursionKind.None, analysis.GetKind(FindMethod(context, "Leaf").Symbol));
        Assert.Equal(RecursionKind.DirectTailRecursive, analysis.GetKind(FindMethod(context, "Gcd").Symbol));
        Assert.Equal(RecursionKind.DirectGeneralRecursive, analysis.GetKind(FindMethod(context, "Fib").Symbol));
        Assert.Equal(RecursionKind.MutualRecursive, analysis.GetKind(FindMethod(context, "IsEven").Symbol));
        Assert.Equal(RecursionKind.MutualRecursive, analysis.GetKind(FindMethod(context, "IsOdd").Symbol));
        Assert.Equal(3, analysis.RecursiveComponents.Length);

        var mutualCount = 0;
        foreach (var comp in analysis.RecursiveComponents)
        {
            if (comp.IsMutual)
            {
                mutualCount++;
                Assert.Equal(2, comp.Members.Length);
            }
        }
        Assert.Equal(1, mutualCount);
    }

    [Fact]
    public void DirectTailRecursionLowersExpressionBodyToPlainWhileTrueLoop()
    {
        const string source = """
            public static class TailSamples
            {
                public static int Gcd(int a, int b) => b == 0 ? a : Gcd(b, a % b);
            }
            """;

        var context = BuildContextFromSource(source);
        var analysis = Analyze(context);
        var gcdLowered = LowerMethod(FindMethod(context, "Gcd"), analysis, context);

        Assert.Equal(RecursionKind.DirectTailRecursive, gcdLowered.Kind);
        Assert.False(gcdLowered.UsesMemoryArena);
        Assert.False(gcdLowered.UsesStackHelper);
        Assert.Equal(string.Empty, gcdLowered.FrameStructDefinition);
        Assert.Contains("while (true)", gcdLowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("c2c_tail_0", gcdLowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("a = c2c_tail_0;", gcdLowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("b = c2c_tail_1;", gcdLowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("continue;", gcdLowered.LoweredBody, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_push", gcdLowered.LoweredBody, StringComparison.Ordinal);
    }

    [Fact]
    public void DirectTailRecursionLowersBlockBodyToPlainWhileTrueLoop()
    {
        const string source = """
            public static class TailBlockSample
            {
                public static int FactTail(int n, int acc)
                {
                    if (n <= 1)
                        return acc;
                    return FactTail(n - 1, acc * n);
                }
            }
            """;

        var context = BuildContextFromSource(source);
        var analysis = Analyze(context);
        var factLowered = LowerMethod(FindMethod(context, "FactTail"), analysis, context);

        Assert.Equal(RecursionKind.DirectTailRecursive, factLowered.Kind);
        Assert.False(factLowered.UsesMemoryArena);
        Assert.False(factLowered.UsesStackHelper);
        Assert.Contains("while (true)", factLowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_sub(n, 1)", factLowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_mul(acc, n)", factLowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("continue;", factLowered.LoweredBody, StringComparison.Ordinal);
    }

    [Fact]
    public void GeneralRecursionLowersFibonacciToExplicitCallFrameStateMachine()
    {
        const string source = """
            public static class FibSample
            {
                public static int Fib(int n) => n < 2 ? n : Fib(n - 1) + Fib(n - 2);
            }
            """;

        var context = BuildContextFromSource(source);
        var analysis = Analyze(context);
        var lowered = LowerMethod(FindMethod(context, "Fib"), analysis, context);

        Assert.Equal(RecursionKind.DirectGeneralRecursive, lowered.Kind);
        Assert.True(lowered.UsesStackHelper);
        Assert.True(lowered.UsesMemoryArena);
        Assert.True(lowered.UsesError);
        Assert.True(lowered.UsesIntHelpers);
        AssertFibonacciFrameAndStateMachine(lowered);
        Assert.Contains(context.Errors, static e => string.Equals(e.ExceptionName, "OutOfMemoryException", StringComparison.Ordinal));
    }

    [Fact]
    public void RecursionStackHelperUsesMemoryArenaAndReportsOutOfMemory()
    {
        Assert.Contains("struct csharp2cuda_stack", StackHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_push(", StackHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_top(", StackHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_pop(", StackHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<T>(memory, memory_length, memory_used", StackHelper, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_throw(error, oom_code);", StackHelper, StringComparison.Ordinal);
    }

    [Fact]
    public void GeneralRecursionLiftsBlockLocalsIntoCallFrameStruct()
    {
        const string source = """
            public static class FactSample
            {
                public static int Fact(int n)
                {
                    if (n <= 1)
                        return 1;
                    int sub = Fact(n - 1);
                    return n * sub;
                }
            }
            """;

        var context = BuildContextFromSource(source);
        var analysis = Analyze(context);
        var lowered = LowerMethod(FindMethod(context, "Fact"), analysis, context);

        Assert.Equal(RecursionKind.DirectGeneralRecursive, lowered.Kind);
        Assert.Contains("struct Fact_call", lowered.FrameStructDefinition, StringComparison.Ordinal);
        Assert.Contains("int sub;", lowered.FrameStructDefinition, StringComparison.Ordinal);
        Assert.Contains("case 0:", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("case 1:", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("call->sub = value;", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_mul(call->n, call->sub)", lowered.LoweredBody, StringComparison.Ordinal);
    }

    [Fact]
    public void MutualRecursionLowersToSharedCallFrameAndDispatcher()
    {
        const string source = """
            public static class MutualSample
            {
                public static bool IsEven(int n) => n == 0 ? true : IsOdd(n - 1);
                public static bool IsOdd(int n) => n == 0 ? false : IsEven(n - 1);
            }
            """;

        var context = BuildContextFromSource(source);
        var analysis = Analyze(context);
        var mutualComponent = Assert.Single(analysis.RecursiveComponents);
        Assert.True(mutualComponent.IsMutual);

        var dispatched = LowerMutualComponent(mutualComponent, context);
        Assert.Equal(RecursionKind.MutualRecursive, dispatched.Kind);
        Assert.True(dispatched.UsesStackHelper);
        Assert.True(dispatched.UsesMemoryArena);
        Assert.Contains("struct IsEven_IsOdd_call", dispatched.FrameStructDefinition, StringComparison.Ordinal);
        Assert.Contains("int m0_n;", dispatched.FrameStructDefinition, StringComparison.Ordinal);
        Assert.Contains("int m1_n;", dispatched.FrameStructDefinition, StringComparison.Ordinal);
        Assert.Contains("__device__ bool IsEven_IsOdd_dispatch(", dispatched.DispatcherDefinition, StringComparison.Ordinal);
        Assert.Contains("case 0:", dispatched.DispatcherDefinition, StringComparison.Ordinal);
        Assert.Contains("case 1:", dispatched.DispatcherDefinition, StringComparison.Ordinal);

        var evenWrapper = LowerMethod(FindMethod(context, "IsEven"), analysis, context);
        var oddWrapper = LowerMethod(FindMethod(context, "IsOdd"), analysis, context);
        Assert.Contains("init_call.place = 0;", evenWrapper.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("return IsEven_IsOdd_dispatch(init_call, memory, memory_length, memory_used, error);", evenWrapper.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("init_call.place = 1;", oddWrapper.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("return IsEven_IsOdd_dispatch(init_call, memory, memory_length, memory_used, error);", oddWrapper.LoweredBody, StringComparison.Ordinal);
    }

    [Fact]
    public void NonTailSelfCallsInsideNestedArgOrTryAreClassifiedAsGeneralRecursion()
    {
        const string source = """
            public static class NonTailSamples
            {
                public static int Nested(int n) => n <= 0 ? 0 : Nested(Nested(n - 1));
                public static int PlusOne(int n) => n <= 0 ? 0 : 1 + PlusOne(n - 1);
                public static int InTry(int n)
                {
                    try
                    {
                        return n <= 0 ? 0 : InTry(n - 1);
                    }
                    finally
                    {
                        n = 0;
                    }
                }
            }
            """;

        var context = BuildContextFromSource(source);
        var analysis = Analyze(context);

        Assert.Equal(RecursionKind.DirectGeneralRecursive, analysis.GetKind(FindMethod(context, "Nested").Symbol));
        Assert.Equal(RecursionKind.DirectGeneralRecursive, analysis.GetKind(FindMethod(context, "PlusOne").Symbol));
        Assert.Equal(RecursionKind.DirectGeneralRecursive, analysis.GetKind(FindMethod(context, "InTry").Symbol));
    }

    private static void AssertAllExpectedStringOperations(List<StringOperationKind> ops)
    {
        Assert.Contains(StringOperationKind.Equals, ops);
        Assert.Contains(StringOperationKind.CompareOrdinal, ops);
        Assert.Contains(StringOperationKind.StartsWith, ops);
        Assert.Contains(StringOperationKind.EndsWith, ops);
        Assert.Contains(StringOperationKind.IndexOfChar, ops);
        Assert.Contains(StringOperationKind.IndexOfString, ops);
        Assert.Contains(StringOperationKind.ContainsString, ops);
        Assert.Contains(StringOperationKind.Substring, ops);
        Assert.Contains(StringOperationKind.Concat2, ops);
        Assert.Contains(StringOperationKind.Concat3, ops);
        Assert.Contains(StringOperationKind.Trim, ops);
        Assert.Contains(StringOperationKind.TrimStart, ops);
        Assert.Contains(StringOperationKind.TrimEnd, ops);
        Assert.Contains(StringOperationKind.IsNullOrEmpty, ops);
        Assert.Contains(StringOperationKind.IsNullOrWhiteSpace, ops);
    }

    private static void AssertFibonacciFrameAndStateMachine(RecursionLowerResult lowered)
    {
        Assert.Contains("struct Fib_call", lowered.FrameStructDefinition, StringComparison.Ordinal);
        Assert.Contains("int place;", lowered.FrameStructDefinition, StringComparison.Ordinal);
        Assert.Contains("int n;", lowered.FrameStructDefinition, StringComparison.Ordinal);
        Assert.Contains("int c2c_r0;", lowered.FrameStructDefinition, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_stack<Fib_call>", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("while (calls->count > 0)", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("Fib_call* call = csharp2cuda_top(calls);", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("switch (call->place)", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("case 0:", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("case 1:", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("case 2:", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("call->c2c_r0 = value;", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add(call->c2c_r0, value)", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_pop(calls);", lowered.LoweredBody, StringComparison.Ordinal);
    }

    private static bool EvalCudaWhiteSpacePredicate(ushort c)
    {
        if (c <= 0x0020u)
            return c == 0x0020u || (c >= 0x0009u && c <= 0x000Du);
        if (c < 0x1680u)
            return c == 0x0085u || c == 0x00A0u;
        if (c >= 0x2000u && c <= 0x200Au)
            return true;
        return c == 0x1680u || c == 0x2028u || c == 0x2029u || c == 0x202Fu || c == 0x205Fu || c == 0x3000u;
    }

    private static (MarkedContext Context, MarkedMethodPlan Method) BuildSingleMethodContext(string source, string methodName)
    {
        var context = BuildContextFromSource(source);
        return (context, FindMethod(context, methodName));
    }

    private static List<StringOperationKind> ClassifyAllStringInvocations(MarkedMethodPlan method, MarkedContext context)
    {
        var result = new List<StringOperationKind>();
        var body = (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression;
        if (body is null || method.Model.GetOperation(body) is not { } root)
            return result;

        foreach (var inv in root.DescendantsAndSelf().OfType<IInvocationOperation>())
        {
            if (TryClassifyStringCall(inv, method.Symbol, context, out var op))
                result.Add(op);
        }
        return result;
    }

    private static MarkedContext BuildContextFromSource(string source)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);
        var diagnostics = ImmutableArray.CreateBuilder<Diagnostic>();
        var context = new MarkedContext(compilation, new CudaTranspilationOptions(), diagnostics);

        foreach (var tree in compilation.SyntaxTrees)
        {
            var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
            foreach (var decl in tree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>())
            {
                if (model.GetDeclaredSymbol(decl) is not IMethodSymbol sym)
                    continue;
                var parameters = sym.Parameters.Select(CudaMarkedMethodTranspiler.CreateParam).ToImmutableArray();
                var (retKind, retElem, tupleFields) = CudaMarkedMethodTranspiler.ClassifyReturnType(sym.ReturnType);
                var plan = new MarkedMethodPlan(
                    sym,
                    decl,
                    model,
                    sym.Name,
                    isEntryPoint: false,
                    parameters,
                    retKind,
                    retElem,
                    tupleFields,
                    ImmutableDictionary<string, CudaLoopOrder>.Empty);
                context.Methods[sym] = plan;
            }
        }

        PopulateCallGraph(context);
        return context;
    }

    private static void PopulateCallGraph(MarkedContext context)
    {
        foreach (var plan in context.Methods.Values)
        {
            var body = (SyntaxNode?)plan.Syntax.Body ?? plan.Syntax.ExpressionBody?.Expression;
            if (body is null)
                continue;
            foreach (var inv in body.DescendantNodesAndSelf().OfType<InvocationExpressionSyntax>())
            {
                if (plan.Model.GetSymbolInfo(inv).Symbol is IMethodSymbol callee &&
                    context.Methods.ContainsKey(callee))
                {
                    plan.Callees.Add(callee);
                }
            }
        }
    }

    private static MarkedMethodPlan FindMethod(MarkedContext context, string name)
    {
        foreach (var plan in context.Methods.Values)
        {
            if (string.Equals(plan.Symbol.Name, name, StringComparison.Ordinal))
                return plan;
        }
        throw new InvalidOperationException($"Method '{name}' not found.");
    }
}
