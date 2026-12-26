using Microsoft.CodeAnalysis.Diagnostics;

namespace Supprocom.CSharp2CUDA.Compiler;

/// <summary>
/// Reads the compiler-visible <c>SupprocomCSharp2CUDA*</c> MSBuild properties into transpilation options.
/// A malformed value is a configuration error: it is reported with the property name and the offending entry,
/// and nothing is transpiled.
/// </summary>
internal static class CudaBuildProperties
{
    internal const string RequireExactMathOptionsName = "SupprocomCSharp2CUDARequireExactMathOptions";
    internal const string CacheDirectoryName = "SupprocomCSharp2CUDACacheDirectory";

    private const string Prefix = "build_property.";

    /// <summary>
    /// Creates the transpilation options from the compiler-visible properties.
    /// </summary>
    /// <returns><see langword="true"/> when every property is empty, absent or well formed; otherwise <see langword="false"/> and <paramref name="error"/> names the property and the bad entry.</returns>
    public static bool TryCreateOptions(
        AnalyzerConfigOptions properties,
        string? sourceRoot,
        bool transpileAttributedClassesOnly,
        out CudaTranspilationOptions? options,
        out string? error,
        bool readOnlyDiskCache = false)
    {
        options = null;
        if (!TryParseBoolean(RequireExactMathOptionsName, Read(properties, RequireExactMathOptionsName), out var requireExactMath, out error) ||
            !TryParseCacheDirectory(Read(properties, CacheDirectoryName), sourceRoot, out var cache, out error, readOnlyDiskCache))
        {
            return false;
        }

        var defaults = new CudaTranspilationOptions();
        options = new CudaTranspilationOptions
        {
            SourceRoot = sourceRoot,
            RequireExactMathOptions = requireExactMath ?? defaults.RequireExactMathOptions,
            TranspileAttributedClassesOnly = transpileAttributedClassesOnly,
            Cache = cache
        };
        error = null;
        return true;
    }

    public static bool TryParseBoolean(string name, string? value, out bool? result, out string? error)
    {
        result = null;
        error = null;
        if (string.IsNullOrWhiteSpace(value))
            return true;
        if (bool.TryParse(value, out var parsed))
        {
            result = parsed;
            return true;
        }

        error = Describe(name, value, "expected 'true' or 'false'");
        return false;
    }

    [System.Diagnostics.CodeAnalysis.SuppressMessage("MicrosoftCodeAnalysisCorrectness", "RS1035:Do not use APIs banned for analyzers", Justification = "Resolves the opt-in MSBuild-configured disk cache path for transpilation caching.")]
    public static bool TryParseCacheDirectory(
        string? value,
        string? sourceRoot,
        out CudaTranspilationCache? cache,
        out string? error,
        bool readOnlyDiskCache = false)
    {
        cache = null;
        error = null;
        if (string.IsNullOrWhiteSpace(value))
            return true;
        var trimmed = value.Trim();
        try
        {
            var combined = !Path.IsPathFullyQualified(trimmed) && !string.IsNullOrWhiteSpace(sourceRoot)
                ? Path.Combine(sourceRoot, trimmed)
                : trimmed;
            cache = new CudaTranspilationCache(
                256,
                Path.GetFullPath(combined),
                readOnlyDiskCache: readOnlyDiskCache);
            return true;
        }
        catch (Exception exception) when (
            exception is ArgumentException or NotSupportedException or PathTooLongException)
        {
            error = Describe(CacheDirectoryName, trimmed, exception.Message);
            return false;
        }
    }

    internal static string? GetDiskCacheDirectory(CudaTranspilationCache? cache) =>
        cache?.DiskCacheDirectory;

    private static string? Read(AnalyzerConfigOptions properties, string name) =>
        properties.TryGetValue(Prefix + name, out var value) ? value : null;

    private static string Describe(string name, string entry, string reason) =>
        $"MSBuild property '{name}' has an invalid entry '{entry}': {reason}.";
}
