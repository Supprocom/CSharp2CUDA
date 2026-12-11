using System.Collections.Immutable;
using System.Text.RegularExpressions;

namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

internal static partial class BenchRunner
{
    internal static List<BenchPart> ReadParts(string directory)
    {
        var parts = new List<BenchPart>();
        var files = Directory.GetFiles(directory, "*.cu");
        Array.Sort(files, StringComparer.Ordinal);
        foreach (var path in files)
            parts.Add(new BenchPart(Path.GetFileNameWithoutExtension(path), File.ReadAllText(path)));
        return parts;
    }

    internal static ImmutableArray<CudaHeader> ReadHeaders(string? directory)
    {
        if (directory is null)
            return [];
        var headers = ImmutableArray.CreateBuilder<CudaHeader>();
        var files = Directory.GetFiles(directory, "*", SearchOption.AllDirectories);
        Array.Sort(files, StringComparer.Ordinal);
        foreach (var path in files)
            headers.Add(new CudaHeader(Path.GetRelativePath(directory, path).Replace('\\', '/'), File.ReadAllText(path)));
        return headers.ToImmutable();
    }

    internal static string? FindKernel(IReadOnlyList<BenchPart> parts)
    {
        foreach (var part in parts)
        {
            var match = KernelPattern().Match(part.Source);
            if (match.Success)
                return match.Groups["name"].Value;
        }
        return null;
    }

    [GeneratedRegex(
        "extern\\s+\"C\"\\s+__global__\\s+\\w+\\s+(?<name>\\w+)\\s*\\(",
        RegexOptions.CultureInvariant | RegexOptions.ExplicitCapture,
        matchTimeoutMilliseconds: 10000)]
    private static partial Regex KernelPattern();
}
