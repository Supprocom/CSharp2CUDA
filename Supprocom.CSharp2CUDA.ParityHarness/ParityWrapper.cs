using System.Globalization;
using System.Text;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>Generates the wrapper kernel C# text: one kernel per case, each calling the case's method once per index.</summary>
public static class ParityWrapper
{
    public const string ClassName = "ParityWrapper";

    public const string SourcePath = "ParityWrapper.cs";

    public static string KernelName(int caseIndex) =>
        string.Create(CultureInfo.InvariantCulture, $"parity_k{caseIndex}");

    public static string Generate(IReadOnlyList<ParityCase> cases)
    {
        ArgumentNullException.ThrowIfNull(cases);
        var text = new StringBuilder();
        _ = text.Append("using Supprocom.CSharp2CUDA;\n\n");
        _ = text.Append("[TranspileToCUDA]\n");
        _ = text.Append("internal static unsafe class ").Append(ClassName).Append("\n{\n");
        for (var index = 0; index < cases.Count; index++)
            AppendKernel(text, cases[index], index);
        _ = text.Append("}\n");
        return text.ToString();
    }

    private static void AppendKernel(StringBuilder text, ParityCase parityCase, int index)
    {
        var inv = CultureInfo.InvariantCulture;
        _ = text.Append(inv, $"    [CudaGlobal(Name = \"{KernelName(index)}\")]\n");
        _ = text.Append(inv, $"    private static void Kernel{index}(");
        for (var parameter = 0; parameter < parityCase.Parameters.Length; parameter++)
        {
            var storage = ParityTypes.StorageKeyword(parityCase.Parameters[parameter]);
            _ = text.Append(inv, $"{storage}* p{parameter}, ");
        }
        _ = text.Append(inv, $"{ParityTypes.StorageKeyword(parityCase.Return)}* output, int count)\n");
        _ = text.Append("    {\n");
        _ = text.Append("        int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;\n");
        _ = text.Append("        if (i < count)\n");
        _ = text.Append("        {\n");
        var arguments = string.Join(
            ", ",
            parityCase.Parameters.Select((type, parameter) => LoadExpression(type, parameter)));
        var call = $"{parityCase.ClassName}.{parityCase.MethodName}({arguments})";
        _ = text.Append(inv, $"            output[i] = {StoreExpression(parityCase.Return, call)};\n");
        _ = text.Append("        }\n");
        _ = text.Append("    }\n\n");
    }

    private static string LoadExpression(ParityType type, int parameter) => type switch
    {
        ParityType.Bool => string.Create(CultureInfo.InvariantCulture, $"p{parameter}[i] != 0"),
        ParityType.Char16 => string.Create(CultureInfo.InvariantCulture, $"(char)p{parameter}[i]"),
        _ => string.Create(CultureInfo.InvariantCulture, $"p{parameter}[i]"),
    };

    private static string StoreExpression(ParityType type, string call) => type switch
    {
        ParityType.Bool => $"(byte)({call} ? 1 : 0)",
        ParityType.Char16 => $"(ushort){call}",
        _ => call,
    };
}
