using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Globalization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Text;

namespace Supprocom.CSharp2CUDA;

/// <summary>
/// Thread-safe bounded in-memory cache with optional integrity-checked disk storage for successful
/// C#-to-CUDA transpilations.
/// </summary>
public sealed class CudaTranspilationCache
{
    private static readonly Dictionary<string, DiagnosticDescriptor> DescriptorsById = BuildDescriptorMap();
    private static readonly ConcurrentDictionary<(string Id, DiagnosticSeverity Severity), DiagnosticDescriptor> ReconstructedDescriptors = new();

    private readonly Lock gate = new();
    private readonly Dictionary<string, LinkedListNode<CacheSlot>> entries = new(StringComparer.Ordinal);
    private readonly LinkedList<CacheSlot> lruOrder = new();

    private long memoryHits;
    private long diskHits;
    private long misses;
    private long diskReadErrors;
    private long diskWriteErrors;
    private long corruptEntriesRejected;

    public CudaTranspilationCache(CudaTranspilationCacheOptions? options = null)
    {
        var resolved = options ?? new CudaTranspilationCacheOptions();
        if (resolved.EnableMemoryCache && resolved.MaxMemoryEntries <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(options),
                resolved.MaxMemoryEntries,
                "MaxMemoryEntries must be greater than zero when EnableMemoryCache is true.");
        }
        if (resolved.DiskCacheDirectory is not null &&
            string.IsNullOrWhiteSpace(resolved.DiskCacheDirectory))
        {
            throw new ArgumentException(
                "DiskCacheDirectory must not be empty or whitespace when specified.",
                nameof(options));
        }
        Options = resolved;
    }

    internal static CudaTranspilationCache Default { get; } = new();

    public CudaTranspilationCacheOptions Options { get; }

    public CudaTranspilationCacheStatistics GetStatistics() => new(
        Interlocked.Read(ref memoryHits),
        Interlocked.Read(ref diskHits),
        Interlocked.Read(ref misses),
        Interlocked.Read(ref diskReadErrors),
        Interlocked.Read(ref diskWriteErrors),
        Interlocked.Read(ref corruptEntriesRejected));

    public void Clear()
    {
        lock (gate)
        {
            entries.Clear();
            lruOrder.Clear();
        }
    }

    internal bool TryGet(
        string key,
        ImmutableArray<SyntaxTree> trees,
        out CudaTranspilationResult result) =>
        TryGet(
            key,
            trees,
            Options.EnableMemoryCache,
            Options.DiskCacheDirectory,
            out result);

    internal bool TryGet(
        string key,
        ImmutableArray<SyntaxTree> trees,
        bool enableMemory,
        string? diskDirectory,
        out CudaTranspilationResult result)
    {
        if (enableMemory && TryReadMemory(key, trees, out result))
        {
            _ = Interlocked.Increment(ref memoryHits);
            return true;
        }

        if (diskDirectory is not null &&
            TryReadDisk(key, diskDirectory, trees, enableMemory, out result))
        {
            _ = Interlocked.Increment(ref diskHits);
            return true;
        }

        _ = Interlocked.Increment(ref misses);
        result = null!;
        return false;
    }

    internal void Store(
        string key,
        CudaTranspilationResult result,
        ImmutableArray<SyntaxTree> trees) =>
        Store(
            key,
            result,
            trees,
            Options.EnableMemoryCache,
            Options.DiskCacheDirectory,
            Options.ReadOnlyDiskCache);

    internal void Store(
        string key,
        CudaTranspilationResult result,
        ImmutableArray<SyntaxTree> trees,
        bool enableMemory,
        string? diskDirectory,
        bool readOnlyDisk)
    {
        if (!result.Succeeded || (!enableMemory && (diskDirectory is null || readOnlyDisk)))
            return;

        if (!TryCaptureEntry(result, trees, out var entry))
            return;

        if (enableMemory)
            StoreMemory(key, entry);

        if (diskDirectory is not null && !readOnlyDisk &&
            !CudaDiskCacheStore.TryWrite(diskDirectory, key, entry))
        {
            _ = Interlocked.Increment(ref diskWriteErrors);
        }
    }

    private bool TryReadMemory(
        string key,
        ImmutableArray<SyntaxTree> trees,
        out CudaTranspilationResult result)
    {
        CudaDiskCacheStore.CachedTranspilation? entry = null;
        lock (gate)
        {
            if (entries.TryGetValue(key, out var node))
            {
                lruOrder.Remove(node);
                lruOrder.AddFirst(node);
                entry = node.Value.Entry;
            }
        }
        if (entry is not null && TryMaterialize(entry, trees, out result))
            return true;

        result = null!;
        return false;
    }

    private bool TryReadDisk(
        string key,
        string diskDirectory,
        ImmutableArray<SyntaxTree> trees,
        bool populateMemory,
        out CudaTranspilationResult result)
    {
        var status = CudaDiskCacheStore.TryRead(diskDirectory, key, out var entry);
        switch (status)
        {
            case CudaDiskCacheStore.ReadStatus.Hit:
                if (TryMaterialize(entry, trees, out result))
                {
                    if (populateMemory)
                        StoreMemory(key, entry);
                    return true;
                }
                _ = Interlocked.Increment(ref corruptEntriesRejected);
                break;
            case CudaDiskCacheStore.ReadStatus.Corrupt:
                _ = Interlocked.Increment(ref corruptEntriesRejected);
                break;
            case CudaDiskCacheStore.ReadStatus.Error:
                _ = Interlocked.Increment(ref diskReadErrors);
                break;
        }
        result = null!;
        return false;
    }

    private void StoreMemory(string key, CudaDiskCacheStore.CachedTranspilation entry)
    {
        lock (gate)
        {
            if (!Options.EnableMemoryCache)
                return;

            if (entries.TryGetValue(key, out var existing))
            {
                existing.Value = new CacheSlot(key, entry);
                lruOrder.Remove(existing);
                lruOrder.AddFirst(existing);
                return;
            }

            while (entries.Count >= Options.MaxMemoryEntries && lruOrder.Last is { } oldest)
            {
                lruOrder.RemoveLast();
                _ = entries.Remove(oldest.Value.Key);
            }

            var node = new LinkedListNode<CacheSlot>(new CacheSlot(key, entry));
            lruOrder.AddFirst(node);
            entries[key] = node;
        }
    }

    private static bool TryCaptureEntry(
        CudaTranspilationResult result,
        ImmutableArray<SyntaxTree> trees,
        out CudaDiskCacheStore.CachedTranspilation entry)
    {
        var capturedDiagnostics = ImmutableArray.CreateBuilder<CudaDiskCacheStore.CachedDiagnostic>(result.Diagnostics.Length);
        foreach (var diagnostic in result.Diagnostics)
        {
            if (!diagnostic.Id.StartsWith("CS2CUDA", StringComparison.Ordinal) ||
                !DescriptorsById.ContainsKey(diagnostic.Id))
            {
                entry = null!;
                return false;
            }

            var treeIndex = -1;
            var spanStart = 0;
            var spanLength = 0;
            if (diagnostic.Location.IsInSource)
            {
                treeIndex = FindTreeIndex(trees, diagnostic.Location.SourceTree);
                if (treeIndex < 0)
                {
                    entry = null!;
                    return false;
                }
                spanStart = diagnostic.Location.SourceSpan.Start;
                spanLength = diagnostic.Location.SourceSpan.Length;
            }

            capturedDiagnostics.Add(new CudaDiskCacheStore.CachedDiagnostic(
                diagnostic.Id,
                diagnostic.Severity,
                diagnostic.GetMessage(CultureInfo.InvariantCulture),
                treeIndex,
                spanStart,
                spanLength));
        }

        entry = new CudaDiskCacheStore.CachedTranspilation(
            result.Source,
            result.RequestedOutputPath,
            result.EntryPoints,
            result.SourceMap,
            result.Manifest,
            capturedDiagnostics.MoveToImmutable());
        return true;
    }

    private static bool TryMaterialize(
        CudaDiskCacheStore.CachedTranspilation entry,
        ImmutableArray<SyntaxTree> trees,
        out CudaTranspilationResult result)
    {
        var diagnostics = ImmutableArray.CreateBuilder<Diagnostic>(entry.Diagnostics.Length);
        foreach (var cached in entry.Diagnostics)
        {
            if (!TryReconstructDiagnostic(cached, trees, out var diagnostic))
            {
                result = null!;
                return false;
            }
            diagnostics.Add(diagnostic);
        }

        result = new CudaTranspilationResult(
            entry.Source,
            diagnostics.MoveToImmutable(),
            entry.RequestedOutputPath,
            entry.EntryPoints,
            entry.SourceMap,
            entry.Manifest);
        return true;
    }

    private static bool TryReconstructDiagnostic(
        CudaDiskCacheStore.CachedDiagnostic cached,
        ImmutableArray<SyntaxTree> trees,
        out Diagnostic diagnostic)
    {
        diagnostic = null!;
        if (!DescriptorsById.TryGetValue(cached.Id, out var baseDescriptor))
            return false;

        Location location;
        if (cached.TreeIndex < 0)
        {
            location = Location.None;
        }
        else if (cached.TreeIndex < trees.Length)
        {
            var tree = trees[cached.TreeIndex];
            var textLength = tree.GetText().Length;
            if (cached.SpanStart < 0 ||
                cached.SpanLength < 0 ||
                (long)cached.SpanStart + cached.SpanLength > textLength)
            {
                return false;
            }
            location = Location.Create(tree, new TextSpan(cached.SpanStart, cached.SpanLength));
        }
        else
        {
            return false;
        }

        var descriptor = ReconstructedDescriptors.GetOrAdd(
            (baseDescriptor.Id, cached.Severity),
            static key => CreateReconstructedDescriptor(DescriptorsById[key.Id], key.Severity));
        diagnostic = Diagnostic.Create(descriptor, location, cached.Message);
        return true;
    }

    private static DiagnosticDescriptor CreateReconstructedDescriptor(
        DiagnosticDescriptor baseDescriptor,
        DiagnosticSeverity severity)
    {
        var customTags = baseDescriptor.CustomTags as string[] ?? [.. baseDescriptor.CustomTags];
        return new DiagnosticDescriptor(
            baseDescriptor.Id,
            baseDescriptor.Title,
            "{0}",
            baseDescriptor.Category,
            severity,
            baseDescriptor.IsEnabledByDefault,
            baseDescriptor.Description,
            baseDescriptor.HelpLinkUri,
            customTags);
    }

    private static int FindTreeIndex(ImmutableArray<SyntaxTree> trees, SyntaxTree? sourceTree)
    {
        if (sourceTree is null)
            return -1;

        var index = 0;
        foreach (var tree in trees)
        {
            if (ReferenceEquals(tree, sourceTree))
                return index;
            index++;
        }
        return -1;
    }

    private static Dictionary<string, DiagnosticDescriptor> BuildDescriptorMap()
    {
        var map = new Dictionary<string, DiagnosticDescriptor>(StringComparer.Ordinal);
        foreach (var descriptor in CudaDiagnostics.All)
            map[descriptor.Id] = descriptor;

        return map;
    }

    private readonly record struct CacheSlot(string Key, CudaDiskCacheStore.CachedTranspilation Entry);
}
