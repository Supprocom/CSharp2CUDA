using System.Globalization;
using Supprocom.CSharp2CUDA.ParityHarness;
using Supprocom.CSharp2CUDA.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.ParityHarness.Tests;

/// <summary>
/// For every math case that is not bit-exact, the device result is compared with a hand-written CUDA kernel that calls the CUDA
/// library function directly. Where they agree, the translator added nothing and the difference is the CUDA library against .NET.
/// </summary>
[Trait("Category", "Gpu")]
public sealed class ParityRawCudaTests(ITestOutputHelper output)
{
    private static readonly Dictionary<string, string> CudaNames = new(StringComparer.Ordinal)
    {
        ["Acos"] = "acos",
        ["Acosh"] = "acosh",
        ["Asin"] = "asin",
        ["Asinh"] = "asinh",
        ["Atan"] = "atan",
        ["Atanh"] = "atanh",
        ["Cbrt"] = "cbrt",
        ["Cos"] = "cos",
        ["Cosh"] = "cosh",
        ["Exp"] = "exp",
        ["Log"] = "log",
        ["Log10"] = "log10",
        ["Log2"] = "log2",
        ["Sin"] = "sin",
        ["Sinh"] = "sinh",
        ["Tan"] = "tan",
        ["Tanh"] = "tanh",
        ["Atan2"] = "atan2",
        ["Pow"] = "pow",
    };

    [Fact]
    public void EveryInexactMathCaseGivesTheBitsOfTheRawCudaFunction()
    {
        using var gpu = new ParityGpu();
        var verified = 0;
        var disagreements = new List<string>();
        foreach (var parityCase in ParityCatalog.All.Where(static item => item.Category is "math" or "corpus"))
        {
            var expression = RawExpression(parityCase);
            if (expression is null)
                continue;
            var result = ParityRunner.Run(parityCase, new ParityOptions());
            if (result.Mismatches == 0)
                continue;
            var raw = RunRaw(gpu, parityCase, expression, result.FirstMismatches);
            for (var index = 0; index < raw.Length; index++)
            {
                if (raw[index] != result.FirstMismatches[index].GpuBits)
                    disagreements.Add($"{parityCase.Id}: input {string.Join(", ", result.FirstMismatches[index].InputText)}: harness GPU {result.FirstMismatches[index].GpuBits:X}, raw CUDA {raw[index]:X}");
            }
            output.WriteLine($"{parityCase.Id}: {result.Mismatches} mismatches; the first {raw.Length} reported inputs give the raw CUDA bits {expression}");
            verified++;
        }

        output.WriteLine($"verified {verified} inexact cases");
        Assert.True(disagreements.Count == 0, string.Join(Environment.NewLine, disagreements));
        Assert.True(verified > 0);
    }

    private static string? RawExpression(ParityCase parityCase)
    {
        var inv = CultureInfo.InvariantCulture;
        var single = parityCase.Return == ParityType.F32;
        if (parityCase.Id.StartsWith("math.Math", StringComparison.Ordinal) || parityCase.Id.StartsWith("math.MathF", StringComparison.Ordinal))
        {
            var name = parityCase.Id.Split('.')[2];
            if (!CudaNames.TryGetValue(name, out var cuda))
                return null;
            var arguments = string.Join(", ", parityCase.Parameters.Select((_, index) => string.Create(inv, $"p{index}[i]")));
            return $"{cuda}{(single ? "f" : string.Empty)}({arguments})";
        }
        return parityCase.Id switch
        {
            "corpus.PowerValue.Calculate" => "pow(p0[i], p1[i])",
            "corpus.ExponentialDecay.Calculate" => "p0[i] * exp(-p1[i] * p2[i])",
            "corpus.LogGrowth.Calculate" => "log(p0[i] + 1.0)",
            _ => null,
        };
    }

    private static ulong[] RunRaw(ParityGpu gpu, ParityCase parityCase, string expression, System.Collections.Immutable.ImmutableArray<ParityMismatch> mismatches)
    {
        var declaration = string.Join(", ", parityCase.Parameters.Select((type, index) => string.Create(CultureInfo.InvariantCulture, $"{ParityTypes.Keyword(type)}* p{index}")));
        var source = string.Create(
            CultureInfo.InvariantCulture,
            $"extern \"C\" __global__ void raw({declaration}, {ParityTypes.Keyword(parityCase.Return)}* output, int count)\n{{\n    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i < count) output[i] = {expression};\n}}\n");
        var columns = new ulong[parityCase.Parameters.Length][];
        for (var parameter = 0; parameter < columns.Length; parameter++)
            columns[parameter] = [.. mismatches.Select(item => item.InputBits[parameter])];
        var module = gpu.Compile(source, new ParityOptions());
        try
        {
            return gpu.Run(module, "raw", parityCase, columns, mismatches.Length).Results;
        }
        finally
        {
            module.Dispose();
        }
    }
}
