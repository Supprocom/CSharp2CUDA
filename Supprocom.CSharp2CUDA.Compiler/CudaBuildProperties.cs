using System.Globalization;
using Microsoft.CodeAnalysis.Diagnostics;

namespace Supprocom.CSharp2CUDA.Compiler;

/// <summary>
/// Reads the compiler-visible <c>SupprocomCSharp2CUDA*</c> MSBuild properties into transpilation options.
/// A malformed value is a configuration error: it is reported with the property name and the offending entry,
/// and nothing is transpiled.
/// </summary>
internal static class CudaBuildProperties
{
    internal const string NewLineName = "SupprocomCSharp2CUDANewLine";
    internal const string EmitLineDirectivesName = "SupprocomCSharp2CUDAEmitLineDirectives";
    internal const string MaxInlineArrayLengthName = "SupprocomCSharp2CUDAMaxInlineArrayLength";
    internal const string RequireExternalDefinitionsName = "SupprocomCSharp2CUDARequireExternalDefinitions";
    internal const string RequireExactMathOptionsName = "SupprocomCSharp2CUDARequireExactMathOptions";
    internal const string RuntimeParametersName = "SupprocomCSharp2CUDARuntimeParameters";
    internal const string SpecializationsName = "SupprocomCSharp2CUDASpecializations";
    internal const string EntryPointNamesName = "SupprocomCSharp2CUDAEntryPointNames";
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
        out string? error)
    {
        options = null;
        if (!TryParseNewLine(Read(properties, NewLineName), out var newLine, out error) ||
            !TryParseBoolean(EmitLineDirectivesName, Read(properties, EmitLineDirectivesName), out var emitLineDirectives, out error) ||
            !TryParseInt32(MaxInlineArrayLengthName, Read(properties, MaxInlineArrayLengthName), out var maxInlineArrayLength, out error) ||
            !TryParseBoolean(RequireExternalDefinitionsName, Read(properties, RequireExternalDefinitionsName), out var requireExternal, out error) ||
            !TryParseBoolean(RequireExactMathOptionsName, Read(properties, RequireExactMathOptionsName), out var requireExactMath, out error) ||
            !TryParseRuntimeParameters(Read(properties, RuntimeParametersName), out var runtimeParameters, out error) ||
            !TryParseSpecializations(Read(properties, SpecializationsName), out var specializations, out error) ||
            !TryParseEntryPointNames(Read(properties, EntryPointNamesName), out var entryPointNames, out error) ||
            !TryParseCacheDirectory(Read(properties, CacheDirectoryName), sourceRoot, out var cacheOptions, out error))
        {
            return false;
        }

        var defaults = new CudaTranspilationOptions();
        options = new CudaTranspilationOptions
        {
            SourceRoot = sourceRoot,
            NewLine = newLine ?? defaults.NewLine,
            EmitLineDirectives = emitLineDirectives ?? defaults.EmitLineDirectives,
            MaxInlineArrayLength = maxInlineArrayLength ?? defaults.MaxInlineArrayLength,
            RequireExternalDefinitions = requireExternal ?? defaults.RequireExternalDefinitions,
            RequireExactMathOptions = requireExactMath ?? defaults.RequireExactMathOptions,
            RuntimeParameters = runtimeParameters,
            Specializations = specializations,
            EntryPointNames = entryPointNames,
            TranspileAttributedClassesOnly = transpileAttributedClassesOnly,
            Cache = cacheOptions
        };
        error = null;
        return true;
    }

    public static bool TryParseNewLine(string? value, out string? newLine, out string? error)
    {
        newLine = null;
        error = null;
        if (string.IsNullOrWhiteSpace(value))
            return true;
        var text = value.Trim();
        if (string.Equals(text, "lf", StringComparison.OrdinalIgnoreCase))
        {
            newLine = "\n";
            return true;
        }

        if (string.Equals(text, "crlf", StringComparison.OrdinalIgnoreCase))
        {
            newLine = "\r\n";
            return true;
        }

        error = Describe(NewLineName, value, "expected 'lf' or 'crlf'");
        return false;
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

    public static bool TryParseInt32(string name, string? value, out int? result, out string? error)
    {
        result = null;
        error = null;
        if (string.IsNullOrWhiteSpace(value))
            return true;
        if (int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsed))
        {
            result = parsed;
            return true;
        }

        error = Describe(name, value, "expected an integer");
        return false;
    }

    public static bool TryParseRuntimeParameters(string? value, out string[] names, out string? error)
    {
        names = [];
        error = null;
        if (string.IsNullOrWhiteSpace(value))
            return true;
        var result = new List<string>();
        foreach (var entry in value.Split(';'))
        {
            var name = entry.Trim();
            if (name.Length == 0)
                continue;
            result.Add(name);
        }

        names = [.. result];
        return true;
    }

    public static bool TryParseSpecializations(
        string? value,
        out Dictionary<string, object> specializations,
        out string? error)
    {
        specializations = new Dictionary<string, object>(StringComparer.Ordinal);
        error = null;
        if (string.IsNullOrWhiteSpace(value))
            return true;
        foreach (var rawEntry in value.Split(';'))
        {
            var entry = rawEntry.Trim();
            if (entry.Length == 0)
                continue;
            var equals = entry.IndexOf('=', StringComparison.Ordinal);
            if (equals <= 0)
            {
                error = Describe(SpecializationsName, entry, "expected 'Managed.Name=type:value'");
                return false;
            }

            var name = entry[..equals].Trim();
            var rest = entry[(equals + 1)..];
            var colon = rest.IndexOf(':', StringComparison.Ordinal);
            if (name.Length == 0 || colon <= 0)
            {
                error = Describe(SpecializationsName, entry, "expected 'Managed.Name=type:value'");
                return false;
            }

            var type = rest[..colon].Trim();
            var text = rest[(colon + 1)..];
            if (!TryParseTypedValue(type, text, out var parsed, out var reason))
            {
                error = Describe(SpecializationsName, entry, reason!);
                return false;
            }

            if (!specializations.TryAdd(name, parsed!))
            {
                error = Describe(SpecializationsName, entry, $"'{name}' is specialized more than once");
                return false;
            }
        }

        return true;
    }

    public static bool TryParseEntryPointNames(
        string? value,
        out Dictionary<string, string> names,
        out string? error)
    {
        names = new Dictionary<string, string>(StringComparer.Ordinal);
        error = null;
        if (string.IsNullOrWhiteSpace(value))
            return true;
        foreach (var rawEntry in value.Split(';'))
        {
            var entry = rawEntry.Trim();
            if (entry.Length == 0)
                continue;
            var equals = entry.IndexOf('=', StringComparison.Ordinal);
            var managed = equals < 0 ? string.Empty : entry[..equals].Trim();
            var cuda = equals < 0 ? string.Empty : entry[(equals + 1)..].Trim();
            if (managed.Length == 0 || cuda.Length == 0 || cuda.Contains('=', StringComparison.Ordinal))
            {
                error = Describe(EntryPointNamesName, entry, "expected 'managed display name=cuda_name'");
                return false;
            }

            if (!names.TryAdd(managed, cuda))
            {
                error = Describe(EntryPointNamesName, entry, $"'{managed}' is renamed more than once");
                return false;
            }
        }

        return true;
    }

    [System.Diagnostics.CodeAnalysis.SuppressMessage("MicrosoftCodeAnalysisCorrectness", "RS1035:Do not use APIs banned for analyzers", Justification = "Resolves the opt-in MSBuild-configured disk cache path for transpilation caching.")]
    public static bool TryParseCacheDirectory(
        string? value,
        string? sourceRoot,
        out CudaTranspilationCacheOptions? cacheOptions,
        out string? error)
    {
        cacheOptions = null;
        error = null;
        if (string.IsNullOrWhiteSpace(value))
            return true;
        var trimmed = value.Trim();
        try
        {
            var combined = !Path.IsPathFullyQualified(trimmed) && !string.IsNullOrWhiteSpace(sourceRoot)
                ? Path.Combine(sourceRoot, trimmed)
                : trimmed;
            cacheOptions = new CudaTranspilationCacheOptions
            {
                DiskCacheDirectory = Path.GetFullPath(combined)
            };
            return true;
        }
        catch (Exception exception) when (
            exception is ArgumentException or NotSupportedException or PathTooLongException)
        {
            error = Describe(CacheDirectoryName, trimmed, exception.Message);
            return false;
        }
    }

    private static bool TryParseTypedValue(string type, string text, out object? value, out string? reason)
    {
        var isArray = type.EndsWith("[]", StringComparison.Ordinal);
        var element = isArray ? type[..^2].Trim() : type;
        reason = null;
        switch (element)
        {
            case "bool": return Parse<bool>(text, isArray, static (string s, out bool v) => bool.TryParse(s, out v), "a boolean", out value, out reason);
            case "byte": return Parse<byte>(text, isArray, static (string s, out byte v) => byte.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out v), "a byte", out value, out reason);
            case "sbyte": return Parse<sbyte>(text, isArray, static (string s, out sbyte v) => sbyte.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out v), "an sbyte", out value, out reason);
            case "short": return Parse<short>(text, isArray, static (string s, out short v) => short.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out v), "a short", out value, out reason);
            case "ushort": return Parse<ushort>(text, isArray, static (string s, out ushort v) => ushort.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out v), "a ushort", out value, out reason);
            case "int": return Parse<int>(text, isArray, static (string s, out int v) => int.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out v), "an int", out value, out reason);
            case "uint": return Parse<uint>(text, isArray, static (string s, out uint v) => uint.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out v), "a uint", out value, out reason);
            case "long": return Parse<long>(text, isArray, static (string s, out long v) => long.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out v), "a long", out value, out reason);
            case "ulong": return Parse<ulong>(text, isArray, static (string s, out ulong v) => ulong.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out v), "a ulong", out value, out reason);
            case "float": return Parse<float>(text, isArray, static (string s, out float v) => float.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out v), "a float", out value, out reason);
            case "double": return Parse<double>(text, isArray, static (string s, out double v) => double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out v), "a double", out value, out reason);
            case "char": return Parse<char>(text, isArray, TryParseChar, "a char written as its number", out value, out reason);
            default:
                value = null;
                reason = $"unknown type '{type}'; expected bool, byte, sbyte, short, ushort, int, uint, long, ulong, float, double or char, optionally followed by []";
                return false;
        }
    }

    private static bool TryParseChar(string text, out char value)
    {
        var parsed = ushort.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var number);
        value = (char)number;
        return parsed;
    }

    private static bool Parse<T>(
        string text,
        bool isArray,
        TryParser<T> parser,
        string description,
        out object? value,
        out string? reason)
    {
        value = null;
        reason = null;
        if (!isArray)
        {
            if (parser(text.Trim(), out var single))
            {
                value = single;
                return true;
            }

            reason = $"'{text.Trim()}' is not {description}";
            return false;
        }

        var parts = text.Split(',');
        var items = new T[parts.Length];
        if (text.Trim().Length == 0)
            items = [];
        else
        {
            for (var index = 0; index < parts.Length; index++)
            {
                if (!parser(parts[index].Trim(), out items[index]))
                {
                    reason = $"element '{parts[index].Trim()}' is not {description}";
                    return false;
                }
            }
        }

        value = items;
        return true;
    }

    private static string? Read(AnalyzerConfigOptions properties, string name) =>
        properties.TryGetValue(Prefix + name, out var value) ? value : null;

    private static string Describe(string name, string entry, string reason) =>
        $"MSBuild property '{name}' has an invalid entry '{entry}': {reason}.";

    private delegate bool TryParser<T>(string text, out T value);
}
