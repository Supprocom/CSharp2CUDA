using System.Globalization;
using System.Text;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>Generates the chunk 2 wrapper kernels and the CPU shims.</summary>
public static class ShapeWrapper
{
    public const string ClassName = "ShapeWrapper";

    public const string SourcePath = "ShapeWrapper.cs";

    public const string ShimNamespace = "ParityShims";

    public static string KernelName(int caseIndex) => string.Create(CultureInfo.InvariantCulture, $"shape_k{caseIndex}");

    public static string ShimClass(int caseIndex) => string.Create(CultureInfo.InvariantCulture, $"Shim_{caseIndex}");

    /// <summary>The kernels. Array parameters arrive as a packed data buffer and an (offset, length) pair per thread.</summary>
    public static string Generate(IReadOnlyList<ShapeCase> cases)
    {
        ArgumentNullException.ThrowIfNull(cases);
        var text = new StringBuilder();
        _ = text.Append("using Supprocom.CSharp2CUDA;\n\n[TranspileToCUDA]\ninternal static unsafe class ").Append(ClassName).Append("\n{\n");
        for (var index = 0; index < cases.Count; index++)
            AppendKernel(text, cases[index], index);
        _ = text.Append("}\n");
        return text.ToString();
    }

    /// <summary>One CPU shim per case: a plain method over arrays that calls the method under test with the right conversions.</summary>
    public static string GenerateShims(IReadOnlyList<ShapeCase> cases)
    {
        ArgumentNullException.ThrowIfNull(cases);
        var text = new StringBuilder();
        _ = text.Append("namespace ").Append(ShimNamespace).Append(";\n\n");
        for (var index = 0; index < cases.Count; index++)
        {
            var shapeCase = cases[index];
            var declaration = string.Join(", ", shapeCase.Parameters.Select((parameter, position) => ShimType(parameter) + " p" + position.ToString(CultureInfo.InvariantCulture)));
            var arguments = string.Join(", ", shapeCase.Parameters.Select((parameter, position) =>
                (parameter.EnumName is null ? string.Empty : "(" + parameter.EnumName + ")") + "p" + position.ToString(CultureInfo.InvariantCulture)));
            var call = shapeCase.Call + "(" + arguments + ")";
            var returnType = shapeCase.Return is null ? "void" : ShimType(shapeCase.Return);
            var body = shapeCase.Return is null ? "{ " + call + "; }" : "=> " + call + ";";
            _ = text.Append(CultureInfo.InvariantCulture, $"public static class {ShimClass(index)}\n{{\n    public static {returnType} Run({declaration}) {body}\n}}\n\n");
        }
        return text.ToString();
    }

    private static string ShimType(ShapeParam parameter) => parameter.Kind switch
    {
        ShapeKind.Scalar => ParityTypes.Keyword(parameter.Type),
        ShapeKind.Array => ParityTypes.Keyword(parameter.Type) + "[]",
        _ => parameter.Struct!.Name,
    };

    private static string Storage(ShapeParam parameter) =>
        parameter.Kind == ShapeKind.Struct ? parameter.Struct!.Name : ParityTypes.StorageKeyword(parameter.Type);

    private static void AppendKernel(StringBuilder text, ShapeCase shapeCase, int index)
    {
        var inv = CultureInfo.InvariantCulture;
        _ = text.Append(inv, $"    [CudaGlobal(Name = \"{KernelName(index)}\")]\n    private static void Kernel{index}(");
        for (var position = 0; position < shapeCase.Parameters.Length; position++)
        {
            var parameter = shapeCase.Parameters[position];
            if (parameter.Kind == ShapeKind.Array)
            {
                var readOnly = parameter.Form == ArrayForm.ReadOnlySpan ? "[CudaReadOnly] " : string.Empty;
                _ = text.Append(inv, $"{readOnly}{Storage(parameter)}* d{position}, int* m{position}, ");
            }
            else
            {
                _ = text.Append(inv, $"{Storage(parameter)}* p{position}, ");
            }
        }
        if (shapeCase.Return is not null)
            _ = text.Append(inv, $"{Storage(shapeCase.Return)}* output, ");
        _ = text.Append("int count)\n    {\n        int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;\n        if (i < count)\n        {\n");
        var arguments = string.Join(", ", shapeCase.Parameters.Select(Argument));
        var call = shapeCase.Call + "(" + arguments + ")";
        _ = text.Append(shapeCase.Return is null ? "            " + call + ";\n" : "            output[i] = " + Store(shapeCase.Return, call) + ";\n");
        _ = text.Append("        }\n    }\n\n");
    }

    private static string Argument(ShapeParam parameter, int position)
    {
        var inv = CultureInfo.InvariantCulture;
        if (parameter.Kind == ShapeKind.Array)
        {
            var factory = parameter.Form == ArrayForm.ReadOnlySpan ? "ReadOnlyArray" : "Array";
            var element = ParityTypes.StorageKeyword(parameter.Type);
            return string.Create(inv, $"Cuda.{factory}<{element}>(d{position} + m{position}[2 * i], m{position}[2 * i + 1])");
        }
        var load = string.Create(inv, $"p{position}[i]");
        if (parameter.Kind == ShapeKind.Struct)
            return load;
        if (parameter.EnumName is not null)
            return "(" + parameter.EnumName + ")" + load;
        return parameter.Type switch
        {
            ParityType.Bool => load + " != 0",
            ParityType.Char16 => "(char)" + load,
            _ => load,
        };
    }

    private static string Store(ShapeParam parameter, string call)
    {
        if (parameter.Kind == ShapeKind.Struct)
            return call;
        return parameter.Type switch
        {
            ParityType.Bool => $"(byte)({call} ? 1 : 0)",
            ParityType.Char16 => $"(ushort){call}",
            _ => call,
        };
    }
}
