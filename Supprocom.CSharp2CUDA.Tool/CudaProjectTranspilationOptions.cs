using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.Tool;

internal static class CudaProjectTranspilationOptions
{
    private const string SourceRootName = "SupprocomCSharp2CUDASourceRoot";
    private const string RequireExactMathOptionsName = "SupprocomCSharp2CUDARequireExactMathOptions";
    internal const string CacheDirectoryName = "SupprocomCSharp2CUDACacheDirectory";

    public static bool TryCreate(
        CudaProjectModel model,
        CudaTranspilationCache? cache,
        out CudaTranspilationOptions? options,
        out string? error)
    {
        options = null;
        var props = model.TranspilerProperties;
        if (!TryParseBoolean(RequireExactMathOptionsName, Read(props, RequireExactMathOptionsName), out var requireExactMath, out error))
            return false;

        var entireProject = bool.TryParse(model.TranspileToCuda, out var flag) && flag;
        var defaults = new CudaTranspilationOptions();
        options = new CudaTranspilationOptions
        {
            SourceRoot = Read(props, SourceRootName) ?? model.ProjectDirectory,
            RequireExactMathOptions = requireExactMath ?? defaults.RequireExactMathOptions,
            TranspileAttributedClassesOnly = !entireProject,
            Cache = cache
        };
        error = null;
        return true;
    }

    public static string? ReadCacheDirectory(CudaProjectModel model) =>
        Read(model.TranspilerProperties, CacheDirectoryName);

    private static string? Read(ImmutableDictionary<string, string> props, string name) =>
        props.TryGetValue(name, out var value) ? value : null;

    private static bool TryParseBoolean(string name, string? value, out bool? result, out string? error)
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

    private static string Describe(string name, string entry, string reason) =>
        $"MSBuild property '{name}' has an invalid entry '{entry}': {reason}.";
}
