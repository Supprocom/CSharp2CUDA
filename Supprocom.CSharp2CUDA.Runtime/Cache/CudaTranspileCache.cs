using System.Collections;
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Runtime;

/// <summary>
/// Caches <see cref="CudaTranspiler.TranspileSources"/> results in a <see cref="CudaCacheStore"/>. The key covers the
/// translator build, every public option, every source and the identity of every reference. Only results without
/// diagnostics are stored, because Roslyn diagnostics do not round-trip; any other result is returned as it is.
/// A hit returns a result equal to the fresh one, with empty Diagnostics. Raises a Transpile stage event with
/// CacheHit set.
/// </summary>
public sealed class CudaTranspileCache
{
    private const string Schema = "csharp2cuda-transpile-v1";
    private const string ArtifactKind = "transpile";
    private const int PayloadVersion = 1;
    private const string HasDiagnostics = "has diagnostics";

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        Converters = { new JsonStringEnumConverter() },
    };

    private readonly CudaCacheStore store;
    private readonly CudaRuntimeEvents? events;

    /// <summary>Creates a transpile cache over a store.</summary>
    public CudaTranspileCache(CudaCacheStore store, CudaRuntimeEvents? events = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        this.store = store;
        this.events = events;
    }

    /// <summary>Returns the cached result for the sources and options, or transpiles and caches it.</summary>
    public CudaTranspilationResult TranspileSources(
        IEnumerable<CudaSourceText> sources,
        CudaFileCompilationOptions? compilationOptions = null,
        CudaTranspilationOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(sources);
        var list = sources.ToList();
        compilationOptions ??= new CudaFileCompilationOptions();
        options ??= new CudaTranspilationOptions();
        var timer = Stopwatch.StartNew();
        var key = ComputeKey(list, compilationOptions, options, CudaTranspilerIdentity.Current);
        CudaTranspilationResult? fresh = null;
        var hit = true;
        var payload = store.GetOrAddEntry(
            key,
            ArtifactKind,
            () =>
            {
                hit = false;
                fresh = CudaTranspiler.TranspileSources(list, compilationOptions, options);
                return fresh.Diagnostics.IsEmpty
                    ? new CudaProducedEntry(Serialize(fresh), null)
                    : new CudaProducedEntry([], HasDiagnostics);
            });
        CudaTranspilationResult result;
        if (payload.Length > 0)
        {
            result = Deserialize(payload);
        }
        else
        {
            hit = false;
            result = fresh ?? CudaTranspiler.TranspileSources(list, compilationOptions, options);
        }
        events?.Publish(new CudaStageEvent(CudaStage.Transpile, compilationOptions.AssemblyName, timer.Elapsed, hit));
        return result;
    }

    internal static CudaCacheKey ComputeKey(
        IReadOnlyList<CudaSourceText> sources,
        CudaFileCompilationOptions compilationOptions,
        CudaTranspilationOptions options,
        CudaTranspilerIdentity identity)
    {
        ArgumentNullException.ThrowIfNull(sources);
        ArgumentNullException.ThrowIfNull(compilationOptions);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(identity);
        var builder = new CudaCacheKeyBuilder(Schema)
            .Add("translator-mvid", identity.ModuleVersionId.ToString("N", CultureInfo.InvariantCulture))
            .Add("translator-version", identity.InformationalVersion);
        AddProperties(builder, "transpilation-options", options);
        AddProperties(builder, "compilation-options", compilationOptions);
        _ = builder.Add("source-count", sources.Count);
        foreach (var source in sources)
        {
            ArgumentNullException.ThrowIfNull(source, nameof(sources));
            ArgumentNullException.ThrowIfNull(source.Path, nameof(sources));
            ArgumentNullException.ThrowIfNull(source.Text, nameof(sources));
            _ = builder.Add("source-path", source.Path);
            _ = builder.Add("source-sha256", SHA256.HashData(Encoding.UTF8.GetBytes(source.Text)));
        }
        var references = CudaTranspiler.GetReferences(compilationOptions);
        _ = builder.Add("reference-count", references.Length);
        foreach (var reference in references)
        {
            var identityText = ReadReferenceIdentity(reference);
            _ = builder.Add("reference", identityText);
        }
        return builder.Build();
    }

    private static bool IsStringKeyedDictionary(Type type) =>
        type.IsGenericType &&
        type.GetGenericTypeDefinition() == typeof(IReadOnlyDictionary<,>) &&
        type.GetGenericArguments()[0] == typeof(string);

    // Entries are sorted by key, so two equal dictionaries built in a different order give the same key. Each value
    // is its runtime type name plus its invariant text, so 1 (int) and 1L (long) differ.
    private static void AddDictionary(CudaCacheKeyBuilder builder, string name, IEnumerable entries)
    {
        var items = new List<(string Key, object? Value)>();
        foreach (var entry in entries)
        {
            var entryType = entry.GetType();
            items.Add((
                (string)entryType.GetProperty("Key")!.GetValue(entry)!,
                entryType.GetProperty("Value")!.GetValue(entry)));
        }
        foreach (var (key, value) in items.OrderBy(static item => item.Key, StringComparer.Ordinal))
        {
            _ = builder.Add(name + ".key", key);
            _ = builder.Add(name + ".value", FormatDictionaryValue(value));
        }
        _ = builder.Add(name + ".count", items.Count);
    }

    // An array is its type name, its count and each element in invariant text, so double[] { 1 } and int[] { 1 }
    // differ and so does a change of one element.
    private static string FormatDictionaryValue(object? value) =>
        value switch
        {
            null => "null",
            Array array => array.GetType().FullName + "#" +
                array.Length.ToString(CultureInfo.InvariantCulture) + ":" +
                string.Join(",", array.Cast<object>().Select(FormatElement)),
            _ => FormatScalar(value),
        };

    private static string FormatElement(object element) =>
        element switch
        {
            double number => FormatBits(number),
            float number => FormatBits(number),
            char character => ((int)character).ToString(CultureInfo.InvariantCulture),
            _ => Convert.ToString(element, CultureInfo.InvariantCulture)!,
        };

    private static string FormatScalar(object value) =>
        value switch
        {
            double number => nameof(Double) + ":" + FormatBits(number),
            float number => nameof(Single) + ":" + FormatBits(number),
            _ => value.GetType().FullName + ":" + Convert.ToString(value, CultureInfo.InvariantCulture),
        };

    // The emitted literal carries the bits, and text such as "NaN" does not tell them apart.
    private static string FormatBits(double number) =>
        BitConverter.DoubleToUInt64Bits(number).ToString("x16", CultureInfo.InvariantCulture);

    private static string FormatBits(float number) =>
        BitConverter.SingleToUInt32Bits(number).ToString("x8", CultureInfo.InvariantCulture);

    private static void AddProperties(CudaCacheKeyBuilder builder, string prefix, object instance)
    {
        var properties = instance
            .GetType()
            .GetProperties(BindingFlags.Public | BindingFlags.Instance)
            .OrderBy(static property => property.Name, StringComparer.Ordinal);
        foreach (var property in properties)
        {
            var name = prefix + "." + property.Name;
            var value = property.GetValue(instance);
            switch (value)
            {
                case null:
                    _ = builder.Add(name + ".null", string.Empty);
                    break;
                case string text:
                    _ = builder.Add(name, text);
                    break;
                case IEnumerable entries when IsStringKeyedDictionary(property.PropertyType):
                    AddDictionary(builder, name, entries);
                    break;
                case IEnumerable items:
                    var count = 0;
                    foreach (var item in items)
                    {
                        _ = builder.Add(name + ".item", Convert.ToString(item, CultureInfo.InvariantCulture) ?? string.Empty);
                        count++;
                    }
                    _ = builder.Add(name + ".count", count);
                    break;
                default:
                    _ = builder.Add(name, Convert.ToString(value, CultureInfo.InvariantCulture) ?? string.Empty);
                    break;
            }
        }
    }

    private static string ReadReferenceIdentity(MetadataReference reference)
    {
        var path = ((PortableExecutableReference)reference).FilePath!;
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var reader = new PEReader(stream);
        var metadata = reader.GetMetadataReader();
        var assembly = metadata.GetAssemblyDefinition();
        var mvid = metadata.GetGuid(metadata.GetModuleDefinition().Mvid);
        return string.Create(
            CultureInfo.InvariantCulture,
            $"{metadata.GetString(assembly.Name)}, {assembly.Version}, {mvid:N}");
    }

    private static byte[] Serialize(CudaTranspilationResult result) =>
        JsonSerializer.SerializeToUtf8Bytes(
            new Payload(PayloadVersion, result.Source, result.EntryPoints, result.SourceMap, result.Manifest),
            JsonOptions);

    private static CudaTranspilationResult Deserialize(byte[] payload)
    {
        var stored = JsonSerializer.Deserialize<Payload>(payload, JsonOptions)!;
        return new CudaTranspilationResult(
            stored.Source,
            [],
            null,
            stored.EntryPoints,
            stored.SourceMap,
            stored.Manifest);
    }

    private sealed record Payload(
        int Version,
        string Source,
        System.Collections.Immutable.ImmutableArray<CudaEntryPoint> EntryPoints,
        System.Collections.Immutable.ImmutableArray<CudaSourceMapEntry> SourceMap,
        CudaModuleManifest Manifest);
}
