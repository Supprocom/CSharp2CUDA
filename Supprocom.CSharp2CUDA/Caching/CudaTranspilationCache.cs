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
/// <remarks>
/// <para>
/// Nothing in the configured disk cache directory is ever deleted by CSharp2CUDA,
/// so the caller is responsible for emptying that directory when desired.
/// </para>
/// <para>
/// The cache entry checksum detects accidental damage, not tampering: whoever can write into
/// the configured disk cache directory decides which CUDA output is returned.
/// </para>
/// </remarks>
public sealed class CudaTranspilationCache
{
    private static readonly Dictionary<string, DiagnosticDescriptor> DescriptorsById = BuildDescriptorMap();
    private static readonly ConcurrentDictionary<(string Id, DiagnosticSeverity Severity), DiagnosticDescriptor> ReconstructedDescriptors = new();

    private readonly Lock gate = new();
    private readonly Dictionary<string, LinkedListNode<CacheSlot>> entries = new(StringComparer.Ordinal);
    private readonly LinkedList<CacheSlot> lruOrder = new();
    private readonly ConcurrentDictionary<string, Lazy<InFlightOutcome>> inFlight = new(StringComparer.Ordinal);

    private long memoryHits;
    private long diskHits;
    private long misses;
    private long diskReadErrors;
    private long diskWriteErrors;
    private long corruptEntriesRejected;
    private string? lastDiskError;

    public CudaTranspilationCache(int maxMemoryEntries = 256, string? diskCacheDirectory = null)
        : this(maxMemoryEntries, diskCacheDirectory, readOnlyDiskCache: false)
    {
    }

    internal CudaTranspilationCache(int maxMemoryEntries, string? diskCacheDirectory, bool readOnlyDiskCache)
    {
        if (maxMemoryEntries < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(maxMemoryEntries),
                maxMemoryEntries,
                "MaxMemoryEntries must be non-negative.");
        }
        if (diskCacheDirectory is not null && string.IsNullOrWhiteSpace(diskCacheDirectory))
        {
            throw new ArgumentException(
                "DiskCacheDirectory must not be empty or whitespace when specified.",
                nameof(diskCacheDirectory));
        }
        if (readOnlyDiskCache && string.IsNullOrWhiteSpace(diskCacheDirectory))
        {
            throw new ArgumentException(
                "ReadOnlyDiskCache requires DiskCacheDirectory to be specified.",
                nameof(diskCacheDirectory));
        }
        MaxMemoryEntries = maxMemoryEntries;
        DiskCacheDirectory = diskCacheDirectory;
        ReadOnlyDiskCache = readOnlyDiskCache;
    }

    public static CudaTranspilationCache Default { get; } = new();

    internal int MaxMemoryEntries { get; }

    internal string? DiskCacheDirectory { get; }

    internal bool ReadOnlyDiskCache { get; }

    internal string? LastDiskError => Volatile.Read(ref lastDiskError);

    public CudaTranspilationCacheStatistics GetStatistics() => new(
        Interlocked.Read(ref memoryHits),
        Interlocked.Read(ref diskHits),
        Interlocked.Read(ref misses),
        Interlocked.Read(ref diskReadErrors),
        Interlocked.Read(ref diskWriteErrors),
        Interlocked.Read(ref corruptEntriesRejected));

    public void ClearMemory()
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
        out CudaTranspilationResult result,
        out string? diskError) =>
        TryGet(key, () => trees, out result, out diskError);

    internal bool TryGet(
        string key,
        Func<ImmutableArray<SyntaxTree>> treesProvider,
        out CudaTranspilationResult result,
        out string? diskError)
    {
        if (TryGetCached(key, treesProvider, out result, out diskError))
            return true;

        _ = Interlocked.Increment(ref misses);
        result = null!;
        return false;
    }

    internal CudaTranspilationResult GetOrCompute(
        string key,
        Func<ImmutableArray<SyntaxTree>> treesProvider,
        Func<(CudaTranspilationResult Result, ImmutableArray<SyntaxTree> Trees)> compute,
        out string? diskError)
    {
        if (TryGetCached(key, treesProvider, out var cachedResult, out var diskReadError))
        {
            diskError = null;
            return cachedResult;
        }

        var candidate = new Lazy<InFlightOutcome>(
            () => RunLeader(key, compute),
            LazyThreadSafetyMode.ExecutionAndPublication);
        var active = inFlight.GetOrAdd(key, candidate);
        var isOwner = ReferenceEquals(active, candidate);
        InFlightOutcome outcome;
        try
        {
            outcome = active.Value;
        }
        finally
        {
            if (isOwner)
                _ = inFlight.TryRemove(new KeyValuePair<string, Lazy<InFlightOutcome>>(key, candidate));
        }

        if (isOwner)
        {
            diskError = outcome.DiskWriteError ?? diskReadError;
            return outcome.LeaderResult;
        }

        return ResolveWaiter(outcome, treesProvider, compute, diskReadError, out diskError);
    }

    internal string? Store(
        string key,
        CudaTranspilationResult result,
        ImmutableArray<SyntaxTree> trees)
    {
        var enableMemory = MaxMemoryEntries > 0;
        var diskDirectory = DiskCacheDirectory;
        var readOnlyDisk = ReadOnlyDiskCache;
        if (!result.Succeeded || (!enableMemory && (diskDirectory is null || readOnlyDisk)))
            return null;

        if (!TryCaptureEntry(result, trees, out var entry))
            return null;

        return StoreEntry(key, entry);
    }

    private bool TryGetCached(
        string key,
        Func<ImmutableArray<SyntaxTree>> treesProvider,
        out CudaTranspilationResult result,
        out string? diskError)
    {
        diskError = null;
        var enableMemory = MaxMemoryEntries > 0;
        if (enableMemory && TryReadMemory(key, treesProvider, out result))
        {
            _ = Interlocked.Increment(ref memoryHits);
            return true;
        }

        if (DiskCacheDirectory is { } diskDirectory &&
            TryReadDisk(key, diskDirectory, treesProvider, enableMemory, out result, out diskError))
        {
            _ = Interlocked.Increment(ref diskHits);
            return true;
        }

        result = null!;
        return false;
    }

    private InFlightOutcome RunLeader(
        string key,
        Func<(CudaTranspilationResult Result, ImmutableArray<SyntaxTree> Trees)> compute)
    {
        _ = Interlocked.Increment(ref misses);
        var (result, trees) = compute();
        if (!result.Succeeded || !TryCaptureEntry(result, trees, out var entry))
            return new InFlightOutcome(result, null, null);

        var diskWriteError = StoreEntry(key, entry);
        return new InFlightOutcome(result, entry, diskWriteError);
    }

    private CudaTranspilationResult ResolveWaiter(
        InFlightOutcome outcome,
        Func<ImmutableArray<SyntaxTree>> treesProvider,
        Func<(CudaTranspilationResult Result, ImmutableArray<SyntaxTree> Trees)> compute,
        string? diskReadError,
        out string? diskError)
    {
        if (outcome.CapturedEntry is { } entry && TryMaterialize(entry, treesProvider, out var waiterResult))
        {
            if (MaxMemoryEntries > 0)
                _ = Interlocked.Increment(ref memoryHits);
            else if (DiskCacheDirectory is not null)
                _ = Interlocked.Increment(ref diskHits);
            diskError = outcome.DiskWriteError ?? diskReadError;
            return waiterResult;
        }

        _ = Interlocked.Increment(ref misses);
        var (fallbackResult, _) = compute();
        diskError = diskReadError;
        return fallbackResult;
    }

    private string? StoreEntry(string key, CudaDiskCacheStore.CachedTranspilation entry)
    {
        if (MaxMemoryEntries > 0)
            StoreMemory(key, entry);

        if (DiskCacheDirectory is { } diskDirectory &&
            !ReadOnlyDiskCache &&
            !CudaDiskCacheStore.TryWrite(diskDirectory, key, entry, out var errorReason))
        {
            Volatile.Write(ref lastDiskError, errorReason);
            _ = Interlocked.Increment(ref diskWriteErrors);
            return errorReason;
        }
        return null;
    }

    private bool TryReadMemory(
        string key,
        Func<ImmutableArray<SyntaxTree>> treesProvider,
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
        if (entry is not null && TryMaterialize(entry, treesProvider, out result))
            return true;

        result = null!;
        return false;
    }

    private bool TryReadDisk(
        string key,
        string diskDirectory,
        Func<ImmutableArray<SyntaxTree>> treesProvider,
        bool populateMemory,
        out CudaTranspilationResult result,
        out string? diskError)
    {
        diskError = null;
        var status = CudaDiskCacheStore.TryRead(diskDirectory, key, out var entry, out var errorReason);
        switch (status)
        {
            case CudaDiskCacheStore.ReadStatus.Hit:
                if (TryMaterialize(entry, treesProvider, out result))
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
                Volatile.Write(ref lastDiskError, errorReason);
                _ = Interlocked.Increment(ref diskReadErrors);
                diskError = errorReason;
                break;
        }
        result = null!;
        return false;
    }

    private void StoreMemory(string key, CudaDiskCacheStore.CachedTranspilation entry)
    {
        lock (gate)
        {
            if (MaxMemoryEntries <= 0)
                return;

            if (entries.TryGetValue(key, out var existing))
            {
                existing.Value = new CacheSlot(key, entry);
                lruOrder.Remove(existing);
                lruOrder.AddFirst(existing);
                return;
            }

            while (entries.Count >= MaxMemoryEntries && lruOrder.Last is { } oldest)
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
            capturedDiagnostics.MoveToImmutable());
        return true;
    }

    private static bool TryMaterialize(
        CudaDiskCacheStore.CachedTranspilation entry,
        Func<ImmutableArray<SyntaxTree>> treesProvider,
        out CudaTranspilationResult result)
    {
        var trees = NeedsSyntaxTrees(entry) ? treesProvider() : ImmutableArray<SyntaxTree>.Empty;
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
            entry.SourceMap);
        return true;
    }

    private static bool NeedsSyntaxTrees(CudaDiskCacheStore.CachedTranspilation entry)
    {
        foreach (var cached in entry.Diagnostics)
        {
            if (cached.TreeIndex >= 0)
                return true;
        }
        return false;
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

    private sealed record InFlightOutcome(
        CudaTranspilationResult LeaderResult,
        CudaDiskCacheStore.CachedTranspilation? CapturedEntry,
        string? DiskWriteError);
}
