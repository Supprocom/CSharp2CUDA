namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

internal sealed record BenchArguments(
    string Side,
    string Variant,
    string Mode,
    string CacheDirectory,
    string SourcesDirectory,
    string? HeadersDirectory,
    string? Kernel)
{
    internal static BenchArguments Parse(string[] args)
    {
        var values = new Dictionary<string, string>(StringComparer.Ordinal);
        for (var index = 0; index + 1 < args.Length; index += 2)
            values[args[index]] = args[index + 1];
        return new BenchArguments(
            values["--side"],
            values["--variant"],
            values["--mode"],
            values["--cache-dir"],
            values["--sources"],
            values.GetValueOrDefault("--headers"),
            values.GetValueOrDefault("--kernel"));
    }
}
