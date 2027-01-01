using System.Text.RegularExpressions;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// C# evaluates operands left to right: every operand has the value it had at its place in that order.
// Translations/CudaEvaluationOrderTests.txt holds the C# of every case, the body of OrderModule.Case, and the CUDA it
// must produce.
public sealed class CudaEvaluationOrderTests
{
    private const string Pairs = nameof(CudaEvaluationOrderTests);

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesToTheExpectedCuda(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranspileAcceptsTheCase(string name) =>
        CudaTestCompiler.Translate(CudaTranslationPairs.Source(Pairs, name));

    // C++ does not fix the order in which arguments are evaluated: the call that C# runs first must be a declaration before the statement that runs the second operand's effect.
    [Theory]
    [InlineData("local_function_changes_captured", @"Chg")]
    [InlineData("var_plus_bump_ref", @"Bump")]
    [InlineData("struct_call_plus_struct_call_postinc", @"Of_\w+\(i\)")]
    [InlineData("struct_call_plus_struct_call_inc_ref", @"Inc_\w+\(")]
    [InlineData("pair_inc_ref", @"Inc_\w+\(")]
    public void TranspileOrdersTheCallsOfTheCaseBeforeTheCombiningStatement(string name, string forbiddenInReturn)
    {
        var cuda = CudaTestCompiler.Translate(CudaTranslationPairs.Source(Pairs, name));

        var body = Regex.Match(
            cuda,
            @"OrderModule_Case_\w+\(int a, int b\)\r?\n(?:#line[^\n]*\n)?\{(?<body>.*?)\n\}",
            RegexOptions.Singleline,
            TimeSpan.FromSeconds(10));
        Assert.True(body.Success, cuda);
        var returns = Regex.Matches(
            body.Groups["body"].Value,
            @"^\s*return [^\n]*$",
            RegexOptions.Multiline,
            TimeSpan.FromSeconds(10));
        Assert.NotEmpty(returns);
        foreach (Match line in returns)
        {
            Assert.False(
                Regex.IsMatch(
                    line.Value,
                    forbiddenInReturn,
                    RegexOptions.None,
                    TimeSpan.FromSeconds(10)),
                "A call that must run before a later operand is evaluated inside the combining expression: " + line.Value);
        }
    }
}
