using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.MarkedMethods;
using Xunit;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedRecursionLowerer;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedStringHelpers;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodStringsRecursionTests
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
        AssertContains(decls, "c2c_str_0[]", "c2c_str_1[]", "c2c_str_2[]");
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
        AssertContains(emitted,
            "struct csharp2cuda_string",
            "const unsigned short* data;",
            "int length;",
            "csharp2cuda_empty_str_data[1] = { 0 };",
            "csharp2cuda_string_null()",
            "csharp2cuda_string_empty()",
            "csharp2cuda_str_equals(",
            "csharp2cuda_str_compare_ordinal(",
            "csharp2cuda_str_starts_with(",
            "csharp2cuda_str_ends_with(",
            "csharp2cuda_str_index_of_char(",
            "csharp2cuda_str_index_of_str(",
            "csharp2cuda_str_contains(",
            "csharp2cuda_str_substring(",
            "csharp2cuda_str_concat(",
            "csharp2cuda_str_concat3(",
            "csharp2cuda_str_trim(",
            "csharp2cuda_str_trim_start(",
            "csharp2cuda_str_trim_end(",
            "csharp2cuda_str_is_null_or_empty(",
            "csharp2cuda_str_is_null_or_whitespace(",
            "csharp2cuda_new<unsigned short>(memory, memory_length, memory_used");
    }

    [Fact]
    public void OnDemandStringHelperEmissionIncludesOnlyRequiredDependencies()
    {
        Assert.Equal(string.Empty, EmitRequestedHelpers(StringHelperKind.None));

        var equalsOnly = EmitRequestedHelpers(StringHelperKind.Equals);
        AssertContains(equalsOnly, "struct csharp2cuda_string", "csharp2cuda_str_equals(");
        Assert.DoesNotContain("csharp2cuda_str_concat(", equalsOnly, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_str_trim(", equalsOnly, StringComparison.Ordinal);

        var trimOnly = EmitRequestedHelpers(StringHelperKind.Trim);
        AssertContains(trimOnly, "csharp2cuda_char_is_whitespace(", "csharp2cuda_str_trim(");
        Assert.DoesNotContain("csharp2cuda_str_substring(", trimOnly, StringComparison.Ordinal);

        var containsOnly = EmitRequestedHelpers(StringHelperKind.Contains);
        AssertContains(containsOnly,
            "csharp2cuda_str_index_of_char(",
            "csharp2cuda_str_index_of_str(",
            "csharp2cuda_str_contains(");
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
        var (context, method) = BuildSingleMethodContext(Methods("""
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
            """), "Check");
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
        var (context, method) = BuildSingleMethodContext(Methods("""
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
            """), "Bad");
        var ops = ClassifyAllStringInvocations(method, context);
        Assert.Empty(ops);
        Assert.Equal(7, context.Diagnostics.Count);
        for (var i = 0; i < context.Diagnostics.Count; i++)
            Assert.Equal("CS2CUDA061", context.Diagnostics[i].Id);
    }

    [Fact]
    public void CallGraphSccAnalysisClassifiesNonRecursiveTailGeneralAndMutualRecursion()
    {
        var context = BuildContextFromSource(Methods("""
            public static int Leaf(int x) => x + 1;
            public static int Gcd(int a, int b) => b == 0 ? a : Gcd(b, a % b);
            public static int Fib(int n) => n < 2 ? n : Fib(n - 1) + Fib(n - 2);
            public static bool IsEven(int n) => n == 0 ? true : IsOdd(n - 1);
            public static bool IsOdd(int n) => n == 0 ? false : IsEven(n - 1);
            """));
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
        var context = BuildContextFromSource(Methods("""
            public static int Gcd(int a, int b) => b == 0 ? a : Gcd(b, a % b);
            """));
        var analysis = Analyze(context);
        var gcdLowered = LowerMethod(FindMethod(context, "Gcd"), analysis, context);

        Assert.Equal(RecursionKind.DirectTailRecursive, gcdLowered.Kind);
        Assert.False(gcdLowered.UsesMemoryArena);
        Assert.False(gcdLowered.UsesStackHelper);
        Assert.True(gcdLowered.UsesDivHelpers);
        Assert.True(gcdLowered.UsesError);
        Assert.Equal(string.Empty, gcdLowered.FrameStructDefinition);
        AssertContains(gcdLowered.LoweredBody,
            "while (true)",
            "c2c_tail_start:",
            "csharp2cuda_i32_rem(a, b, error,",
            "a = c2c_tail_0;",
            "b = c2c_tail_1;",
            "goto c2c_tail_start;");
        Assert.DoesNotContain("csharp2cuda_push", gcdLowered.LoweredBody, StringComparison.Ordinal);
    }

    [Fact]
    public void DirectTailRecursionLowersBlockBodyToPlainWhileTrueLoop()
    {
        var context = BuildContextFromSource(Methods("""
            public static int FactTail(int n, int acc)
            {
                if (n <= 1)
                    return acc;
                return FactTail(n - 1, acc * n);
            }
            """));
        var analysis = Analyze(context);
        var factLowered = LowerMethod(FindMethod(context, "FactTail"), analysis, context);

        Assert.Equal(RecursionKind.DirectTailRecursive, factLowered.Kind);
        Assert.False(factLowered.UsesMemoryArena);
        Assert.False(factLowered.UsesStackHelper);
        Assert.False(factLowered.UsesError);
        AssertContains(factLowered.LoweredBody,
            "while (true)",
            "c2c_tail_start:",
            "csharp2cuda_i32_sub(n, 1)",
            "csharp2cuda_i32_mul(acc, n)",
            "goto c2c_tail_start;");
    }

    [Fact]
    public void GeneralRecursionLowersFibonacciToExplicitCallFrameStateMachine()
    {
        var context = BuildContextFromSource(Methods("""
            public static int Fib(int n) => n < 2 ? n : Fib(n - 1) + Fib(n - 2);
            """));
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
        AssertContains(StackHelper,
            "struct csharp2cuda_stack",
            "csharp2cuda_push(",
            "csharp2cuda_top(",
            "csharp2cuda_pop(",
            "csharp2cuda_new<T>(memory, memory_length, memory_used",
            "csharp2cuda_throw(error, oom_code);");
    }

    [Fact]
    public void GeneralRecursionLiftsBlockLocalsIntoCallFrameStruct()
    {
        var context = BuildContextFromSource(Methods("""
            public static int Fact(int n)
            {
                if (n <= 1)
                    return 1;
                int sub = Fact(n - 1);
                return n * sub;
            }
            """));
        var analysis = Analyze(context);
        var lowered = LowerMethod(FindMethod(context, "Fact"), analysis, context);

        Assert.Equal(RecursionKind.DirectGeneralRecursive, lowered.Kind);
        AssertContains(lowered.FrameStructDefinition, "struct Fact_call", "int sub;");
        AssertContains(lowered.LoweredBody,
            "case 0:",
            "case 1:",
            "call->sub = value;",
            "csharp2cuda_i32_mul(call->n, call->sub)");
    }

    [Fact]
    public void MutualRecursionLowersToSharedCallFrameAndDispatcher()
    {
        var context = BuildContextFromSource(Methods("""
            public static bool IsEven(int n) => n == 0 ? true : IsOdd(n - 1);
            public static bool IsOdd(int n) => n == 0 ? false : IsEven(n - 1);
            """));
        var analysis = Analyze(context);
        Assert.True(analysis.RecursiveComponents.Length == 1);
        var mutualComponent = analysis.RecursiveComponents[0];
        Assert.True(mutualComponent.IsMutual);

        var dispatched = LowerMutualComponent(mutualComponent, context);
        Assert.Equal(RecursionKind.MutualRecursive, dispatched.Kind);
        Assert.True(dispatched.UsesStackHelper);
        Assert.True(dispatched.UsesMemoryArena);
        AssertContains(dispatched.FrameStructDefinition, "struct IsEven_IsOdd_call", "int m0_n;", "int m1_n;");
        AssertContains(dispatched.DispatcherDefinition, "__device__ bool IsEven_IsOdd_dispatch(", "case 0:", "case 1:");

        var evenWrapper = LowerMethod(FindMethod(context, "IsEven"), analysis, context);
        var oddWrapper = LowerMethod(FindMethod(context, "IsOdd"), analysis, context);
        AssertContains(evenWrapper.LoweredBody,
            "init_call.place = 0;",
            "return IsEven_IsOdd_dispatch(init_call, memory, memory_length, memory_used, error);");
        AssertContains(oddWrapper.LoweredBody,
            "init_call.place = 1;",
            "return IsEven_IsOdd_dispatch(init_call, memory, memory_length, memory_used, error);");
    }

    [Fact]
    public void NonTailSelfCallsInsideNestedArgOrTryAreClassifiedAsGeneralRecursion()
    {
        var context = BuildContextFromSource(Methods("""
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
            """));
        var analysis = Analyze(context);

        Assert.Equal(RecursionKind.DirectGeneralRecursive, analysis.GetKind(FindMethod(context, "Nested").Symbol));
        Assert.Equal(RecursionKind.DirectGeneralRecursive, analysis.GetKind(FindMethod(context, "PlusOne").Symbol));
        Assert.Equal(RecursionKind.DirectGeneralRecursive, analysis.GetKind(FindMethod(context, "InTry").Symbol));
    }

    [Fact]
    public void TailRecursionInsideNestedLoopUsesGotoTailStartLabel()
    {
        var context = BuildContextFromSource(Methods("""
            public static int Search(int n)
            {
                for (int i = 0; i < n; i++)
                {
                    if (i == 3)
                        return Search(n - 1);
                }
                return n;
            }
            """));
        var analysis = Analyze(context);
        var lowered = LowerMethod(FindMethod(context, "Search"), analysis, context);

        Assert.Equal(RecursionKind.DirectTailRecursive, lowered.Kind);
        AssertContains(lowered.LoweredBody, "c2c_tail_start:", "goto c2c_tail_start;");
        Assert.DoesNotContain("continue;", lowered.LoweredBody, StringComparison.Ordinal);
    }

    [Fact]
    public void VoidTailRecursionEmitsTrailingReturnAndNestedLambdaIsNotTailRecursive()
    {
        var context = BuildContextFromSource(Methods("""
            public static void CountDown(int n)
            {
                if (n > 0)
                    CountDown(n - 1);
            }

            public static int WithLambda(int n)
            {
                Func<int, int> f = x => WithLambda(x - 1);
                return n <= 0 ? 0 : f(n);
            }
            """));
        var analysis = Analyze(context);
        var lowered = LowerMethod(FindMethod(context, "CountDown"), analysis, context);

        Assert.Equal(RecursionKind.DirectTailRecursive, lowered.Kind);
        AssertContains(lowered.LoweredBody, "goto c2c_tail_start;", "        return;\n    }");
        Assert.Equal(RecursionKind.DirectGeneralRecursive, analysis.GetKind(FindMethod(context, "WithLambda").Symbol));
    }

    [Fact]
    public void ForLoopWithRecursiveCallUsesDedicatedIncrementorCaseAndLoopJumps()
    {
        var context = BuildContextFromSource(Methods("""
            public static int SumTree(int n)
            {
                if (n <= 0)
                    return 1;
                int sum = 0;
                for (int i = 0; i < n; i++)
                {
                    if (i == 1)
                        continue;
                    if (i == 4)
                        break;
                    sum += SumTree(i);
                }
                return sum;
            }
            """));
        var analysis = Analyze(context);
        var lowered = LowerMethod(FindMethod(context, "SumTree"), analysis, context);

        Assert.Equal(RecursionKind.DirectGeneralRecursive, lowered.Kind);
        AssertContains(lowered.LoweredBody,
            "csharp2cuda_i32_post_inc(call->i);",
            "call->sum = csharp2cuda_i32_add(call->sum, value);",
            "call->place = 2; break;",
            "call->place = 3; break;");
        Assert.DoesNotContain("continue;", lowered.LoweredBody, StringComparison.Ordinal);
    }

    [Fact]
    public void NestedIfInsideBaseCaseRewritesFrameAccessesAndReturns()
    {
        var context = BuildContextFromSource(Methods("""
            public static int Calc(int n)
            {
                if (n <= 1)
                {
                    if (n == 0)
                        return 0;
                    return 1;
                }
                return Calc(n - 1) + Calc(n - 2);
            }
            """));
        var analysis = Analyze(context);
        var lowered = LowerMethod(FindMethod(context, "Calc"), analysis, context);

        AssertContains(lowered.LoweredBody, "if ((call->n == 0))", "value = 0;", "value = 1;");
        Assert.DoesNotContain("return 0;", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.DoesNotContain("return 1;", lowered.LoweredBody, StringComparison.Ordinal);
    }

    [Fact]
    public void MutualRecursionHandlesVoidPlusIntAndHeterogeneousReturnTypes()
    {
        var ctx1 = BuildContextFromSource(Methods("""
            public static void StepA(int n)
            {
                if (n > 0)
                {
                    int v = StepB(n - 1);
                    n = v;
                }
            }

            public static int StepB(int n)
            {
                if (n <= 0)
                    return 0;
                StepA(n - 1);
                return n;
            }
            """));
        var analysis1 = Analyze(ctx1);
        Assert.True(analysis1.RecursiveComponents.Length == 1);
        var comp1 = analysis1.RecursiveComponents[0];
        var disp1 = LowerMutualComponent(comp1, ctx1);
        var memberB = LowerMethod(FindMethod(ctx1, "StepB"), analysis1, ctx1);

        Assert.Contains("__device__ int StepA_StepB_dispatch(", disp1.DispatcherDefinition, StringComparison.Ordinal);
        Assert.DoesNotContain("void value", disp1.DispatcherDefinition, StringComparison.Ordinal);
        Assert.True(memberB.UsesIntHelpers);
    }

    [Fact]
    public void MutualRecursionWithIntAndDoubleEmitsTypedReturnCarrierStruct()
    {
        var ctx = BuildContextFromSource(Methods("""
            public static int IntStep(int n) => n <= 0 ? 1 : (int)DoubleStep(n - 1);
            public static double DoubleStep(int n) => n <= 0 ? 2.5 : IntStep(n - 1) + 0.5;
            """));
        var analysis = Analyze(ctx);
        Assert.True(analysis.RecursiveComponents.Length == 1);
        var comp = analysis.RecursiveComponents[0];
        var disp = LowerMutualComponent(comp, ctx);
        var intWrap = LowerMethod(FindMethod(ctx, "IntStep"), analysis, ctx);
        var dblWrap = LowerMethod(FindMethod(ctx, "DoubleStep"), analysis, ctx);

        AssertContains(disp.FrameStructDefinition, "struct DoubleStep_IntStep_ret", "double ret_0;", "int ret_1;");
        Assert.Contains(".ret_1;", intWrap.LoweredBody, StringComparison.Ordinal);
        Assert.Contains(".ret_0;", dblWrap.LoweredBody, StringComparison.Ordinal);
    }

    [Fact]
    public void ShortCircuitLogicalAndAndBlockContinuationLowerSoundly()
    {
        var context = BuildContextFromSource(Methods("""
            public static bool AllPos(int n) => n > 0 && AllPos(n - 1);

            public static int BlockFlow(int n)
            {
                int x = 1;
                {
                    if (n > 1)
                        x = BlockFlow(n - 1);
                }
                return x;
            }
            """));
        var analysis = Analyze(context);
        var scLowered = LowerMethod(FindMethod(context, "AllPos"), analysis, context);
        var blkLowered = LowerMethod(FindMethod(context, "BlockFlow"), analysis, context);

        Assert.Contains("if (!((call->n > 0))) { call->c2c_r0 = false;", scLowered.LoweredBody, StringComparison.Ordinal);
        Assert.Contains("value = call->x;", blkLowered.LoweredBody, StringComparison.Ordinal);
        Assert.DoesNotContain("else { csharp2cuda_pop(calls); break; }", blkLowered.LoweredBody, StringComparison.Ordinal);
    }

    [Fact]
    public void CheckedDivisionHelpersAndInt64UnaryNegationAreEmitted()
    {
        var context = BuildContextFromSource(Methods("""
            public static long NegSum(long n) => n <= 0 ? 0L : -NegSum(n - 1L);
            """));
        var analysis = Analyze(context);
        var lowered = LowerMethod(FindMethod(context, "NegSum"), analysis, context);

        Assert.Contains("csharp2cuda_i64_neg(value)", lowered.LoweredBody, StringComparison.Ordinal);
        Assert.True(lowered.UsesIntHelpers);
        AssertContains(DivHelpers,
            "csharp2cuda_i32_div(",
            "csharp2cuda_i32_rem(",
            "csharp2cuda_i64_div(",
            "(-2147483647 - 1) && b == -1");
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
        AssertContains(lowered.FrameStructDefinition, "struct Fib_call", "int place;", "int n;", "int c2c_r0;");
        AssertContains(lowered.LoweredBody,
            "csharp2cuda_stack<Fib_call>",
            "while (calls->count > 0)",
            "Fib_call* call = csharp2cuda_top(calls);",
            "switch (call->place)",
            "case 0:",
            "case 1:",
            "case 2:",
            "call->c2c_r0 = value;",
            "csharp2cuda_i32_add(call->c2c_r0, value)",
            "csharp2cuda_pop(calls);");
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
                    tupleFields);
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
