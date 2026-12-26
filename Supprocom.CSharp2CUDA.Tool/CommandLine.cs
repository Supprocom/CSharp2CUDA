namespace Supprocom.CSharp2CUDA.Tool;

internal static class CommandLine
{
    private static readonly HashSet<string> FlagOptions = new(StringComparer.Ordinal)
    {
        "no-cache"
    };

    public static ToolCommand Parse(IReadOnlyList<string> arguments)
    {
        if (arguments.Count == 0 ||
            arguments[0] is "--help" or "-h" or "help")
        {
            return new ToolCommand(ToolCommandKind.Help, null, null, null, null);
        }

        var kind = arguments[0] switch
        {
            "check" => ToolCommandKind.Check,
            "scaffold" => ToolCommandKind.Scaffold,
            "refresh" => ToolCommandKind.Refresh,
            "transpile" => ToolCommandKind.Transpile,
            _ => throw new ToolException(
                "CS2CUDA100",
                $"Command '{arguments[0]}' is not valid.")
        };
        var values = ParseOptions(arguments.Skip(1).ToArray());
        ValidateOptionNames(kind, values.Keys);
        var (cacheDirectory, noCache) = ParseCacheOptions(values);
        return kind switch
        {
            ToolCommandKind.Check => new ToolCommand(
                kind,
                GetRequired(values, "project"),
                GetRequired(values, "method"),
                null,
                null,
                cacheDirectory,
                noCache),
            ToolCommandKind.Scaffold => new ToolCommand(
                kind,
                GetRequired(values, "project"),
                GetRequired(values, "method"),
                ParseMapping(GetRequired(values, "mapping")),
                GetRequired(values, "output"),
                cacheDirectory,
                noCache),
            ToolCommandKind.Refresh => new ToolCommand(
                kind,
                null,
                null,
                null,
                GetRequired(values, "output"),
                cacheDirectory,
                noCache),
            ToolCommandKind.Transpile => new ToolCommand(
                kind,
                GetRequired(values, "project"),
                null,
                null,
                GetRequired(values, "output"),
                cacheDirectory,
                noCache),
            _ => throw new InvalidOperationException("The command kind is not valid.")
        };
    }

    public static string HelpText => """
        CSharp2CUDA project tool

        Usage:
          csharp2cuda check --project <project.csproj> --method <type.method(signature)> [--cache-dir <directory>] [--no-cache]
          csharp2cuda scaffold --project <project.csproj> --method <type.method(signature)> --mapping <elementwise|single-thread> --output <directory> [--cache-dir <directory>] [--no-cache]
          csharp2cuda refresh --output <directory> [--cache-dir <directory>] [--no-cache]
          csharp2cuda transpile --project <project.csproj> --output <file.cu> [--cache-dir <directory>] [--no-cache]
        """;

    private static Dictionary<string, string> ParseOptions(string[] arguments)
    {
        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        for (var index = 0; index < arguments.Length;)
        {
            var raw = arguments[index];
            if (!raw.StartsWith("--", StringComparison.Ordinal) || raw.Length == 2)
            {
                throw new ToolException(
                    "CS2CUDA100",
                    $"Argument '{raw}' requires a name and a value.");
            }
            var name = raw[2..];
            if (FlagOptions.Contains(name))
            {
                if (!result.TryAdd(name, string.Empty))
                {
                    throw new ToolException(
                        "CS2CUDA100",
                        $"Argument '--{name}' is specified more than once.");
                }
                index++;
                continue;
            }
            if (index + 1 >= arguments.Length)
            {
                throw new ToolException(
                    "CS2CUDA100",
                    $"Argument '{raw}' requires a name and a value.");
            }
            if (!result.TryAdd(name, arguments[index + 1]))
            {
                throw new ToolException(
                    "CS2CUDA100",
                    $"Argument '--{name}' is specified more than once.");
            }
            index += 2;
        }
        return result;
    }

    private static (string? CacheDirectory, bool NoCache) ParseCacheOptions(
        Dictionary<string, string> values)
    {
        var noCache = values.ContainsKey("no-cache");
        string? cacheDirectory = null;
        if (values.TryGetValue("cache-dir", out var rawCacheDir))
        {
            if (string.IsNullOrWhiteSpace(rawCacheDir))
            {
                throw new ToolException(
                    "CS2CUDA100",
                    "Argument '--cache-dir' is required.");
            }
            cacheDirectory = rawCacheDir;
        }
        if (noCache && cacheDirectory is not null)
        {
            throw new ToolException(
                "CS2CUDA100",
                "Arguments '--cache-dir' and '--no-cache' cannot be used together.");
        }
        return (cacheDirectory, noCache);
    }

    private static string GetRequired(
        Dictionary<string, string> values,
        string name)
    {
        if (!values.TryGetValue(name, out var value) || string.IsNullOrWhiteSpace(value))
        {
            throw new ToolException(
                "CS2CUDA100",
                $"Argument '--{name}' is required.");
        }
        return value;
    }

    private static CudaAdapterMapping ParseMapping(string value) => value switch
    {
        "elementwise" => CudaAdapterMapping.Elementwise,
        "single-thread" => CudaAdapterMapping.SingleThread,
        _ => throw new ToolException(
            "CS2CUDA100",
            $"Mapping '{value}' is not valid.")
    };

    private static void ValidateOptionNames(
        ToolCommandKind kind,
        IEnumerable<string> names)
    {
        var allowed = kind switch
        {
            ToolCommandKind.Check => new[] { "project", "method", "cache-dir", "no-cache" },
            ToolCommandKind.Scaffold => new[] { "project", "method", "mapping", "output", "cache-dir", "no-cache" },
            ToolCommandKind.Refresh => new[] { "output", "cache-dir", "no-cache" },
            ToolCommandKind.Transpile => new[] { "project", "output", "cache-dir", "no-cache" },
            _ => []
        };
        var accepted = allowed.ToHashSet(StringComparer.Ordinal);
        var invalid = names.FirstOrDefault(name => !accepted.Contains(name));
        if (invalid is not null)
        {
            throw new ToolException(
                "CS2CUDA100",
                $"Argument '--{invalid}' is not valid for this command.");
        }
    }
}
