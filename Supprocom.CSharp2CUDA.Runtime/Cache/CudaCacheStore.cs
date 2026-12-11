using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Supprocom.CSharp2CUDA.Runtime;

/// <summary>
/// A content-addressed store for build artifacts: an in-process LRU layer in front of a directory of verified
/// entry files, safe across threads and across processes sharing the directory.
/// </summary>
public sealed class CudaCacheStore
{
    private const int MagicBytes = 8;
    private const int KeyBytes = 32;
    private const int HashBytes = 32;
    private const int HeaderBytes = MagicBytes + KeyBytes + HashBytes + sizeof(long);
    private const string EntryExtension = ".c2c";
    private const int LockRetryMilliseconds = 25;

    private static readonly byte[] Magic = "C2CCACH1"u8.ToArray();

    private readonly CudaCacheOptions options;
    private readonly MemoryLayer memory;
    private readonly ConcurrentDictionary<string, Lazy<byte[]>> inFlight = new(StringComparer.Ordinal);

    /// <summary>Creates a store; the directory is created if it does not exist.</summary>
    public CudaCacheStore(CudaCacheOptions? options = null)
    {
        this.options = options ?? new CudaCacheOptions();
        DirectoryPath = CudaCacheOptions.ResolveDirectory(
            this.options.Directory,
            Environment.GetEnvironmentVariable,
            OperatingSystem.IsWindows(),
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData));
        System.IO.Directory.CreateDirectory(DirectoryPath);
        memory = new MemoryLayer(this.options.MaxMemoryBytes);
    }

    /// <summary>The resolved cache directory.</summary>
    public string DirectoryPath { get; }

    /// <summary>
    /// Returns the bytes for the key, running <paramref name="produce"/> only when no valid entry exists in
    /// memory or on disk. Concurrent callers of the same key, in one process or several, share one production.
    /// </summary>
    public byte[] GetOrAdd(CudaCacheKey key, string artifactKind, Func<byte[]> produce)
    {
        ArgumentNullException.ThrowIfNull(produce);
        return GetOrAddEntry(key, artifactKind, () => new CudaProducedEntry(produce(), null));
    }

    /// <summary>
    /// Like <see cref="GetOrAdd"/>, but the producer may decline storage: the bytes are returned to the caller
    /// that produced them, a NotStored event carries the reason, and neither disk nor memory keeps them.
    /// </summary>
    internal byte[] GetOrAddEntry(CudaCacheKey key, string artifactKind, Func<CudaProducedEntry> produce)
    {
        ArgumentNullException.ThrowIfNull(key);
        ArgumentNullException.ThrowIfNull(artifactKind);
        ArgumentNullException.ThrowIfNull(produce);
        var hex = key.ToString();
        var timer = Stopwatch.StartNew();
        if (memory.TryGet(hex, out var cached))
        {
            Emit(CudaCacheEventKind.MemoryHit, hex, artifactKind, cached.Length, timer.Elapsed);
            return cached;
        }
        var created = new Lazy<byte[]>(
            () => Resolve(key, hex, artifactKind, produce),
            LazyThreadSafetyMode.ExecutionAndPublication);
        var shared = inFlight.GetOrAdd(hex, created);
        try
        {
            return [.. shared.Value];
        }
        finally
        {
            _ = inFlight.TryRemove(new KeyValuePair<string, Lazy<byte[]>>(hex, shared));
        }
    }

    private static string? Verify(byte[] data, CudaCacheKey key, out byte[] payload)
    {
        payload = [];
        if (data.Length < HeaderBytes)
            return "the entry is shorter than its header";
        if (!data.AsSpan(0, MagicBytes).SequenceEqual(Magic))
            return "the entry magic does not match";
        if (!data.AsSpan(MagicBytes, KeyBytes).SequenceEqual(key.Bytes))
            return "the entry key does not match its file name";
        var length = BitConverter.ToInt64(data, MagicBytes + KeyBytes + HashBytes);
        if (length != data.Length - HeaderBytes)
            return "the payload length does not match the file size";
        var body = data.AsSpan(HeaderBytes);
        if (!SHA256.HashData(body).AsSpan().SequenceEqual(data.AsSpan(MagicBytes + KeyBytes, HashBytes)))
            return "the payload SHA-256 does not match";
        payload = body.ToArray();
        return null;
    }

    private static byte[] BuildEntry(CudaCacheKey key, byte[] payload)
    {
        var entry = new byte[HeaderBytes + payload.Length];
        Magic.CopyTo(entry, 0);
        key.Bytes.CopyTo(entry.AsSpan(MagicBytes));
        SHA256.HashData(payload, entry.AsSpan(MagicBytes + KeyBytes, HashBytes));
        BitConverter.TryWriteBytes(entry.AsSpan(MagicBytes + KeyBytes + HashBytes), (long)payload.Length);
        payload.CopyTo(entry, HeaderBytes);
        return entry;
    }

    private byte[] Resolve(CudaCacheKey key, string hex, string artifactKind, Func<CudaProducedEntry> produce)
    {
        var timer = Stopwatch.StartNew();
        if (TryReadEntry(key, hex, artifactKind, true, out var bytes))
            return Adopt(hex, artifactKind, bytes, timer);
        var stored = false;
        using (AcquireLock(Path.Combine(DirectoryPath, hex + ".lock")))
        {
            if (TryReadEntry(key, hex, artifactKind, false, out bytes))
                return Adopt(hex, artifactKind, bytes, timer);
            var producing = Stopwatch.StartNew();
            var produced = produce();
            bytes = produced.Bytes;
            Emit(CudaCacheEventKind.Miss, hex, artifactKind, bytes.Length, producing.Elapsed);
            if (produced.NotStoredReason is not null)
            {
                Emit(
                    CudaCacheEventKind.NotStored,
                    hex,
                    artifactKind,
                    bytes.Length,
                    TimeSpan.Zero,
                    produced.NotStoredReason);
                return bytes;
            }
            stored = TryStore(key, hex, artifactKind, bytes);
        }
        if (stored)
            EvictIfOver();
        memory.Add(hex, artifactKind, bytes, EmitMemoryEviction);
        return bytes;
    }

    private byte[] Adopt(string hex, string artifactKind, byte[] bytes, Stopwatch timer)
    {
        var path = EntryPath(hex);
        try
        {
            File.SetLastWriteTimeUtc(path, DateTime.UtcNow);
        }
        catch (FileNotFoundException)
        {
            // Another process evicted the entry after it was read; the bytes read are still valid.
        }
        memory.Add(hex, artifactKind, bytes, EmitMemoryEviction);
        Emit(CudaCacheEventKind.DiskHit, hex, artifactKind, bytes.Length, timer.Elapsed);
        return bytes;
    }

    private bool TryStore(CudaCacheKey key, string hex, string artifactKind, byte[] bytes)
    {
        if (bytes.Length > options.MaxBytes)
        {
            Emit(
                CudaCacheEventKind.NotStored,
                hex,
                artifactKind,
                bytes.Length,
                TimeSpan.Zero,
                $"the payload of {bytes.Length} bytes is larger than MaxBytes ({options.MaxBytes})");
            return false;
        }
        var timer = Stopwatch.StartNew();
        var temporary = Path.Combine(DirectoryPath, $"{hex}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp");
        try
        {
            File.WriteAllBytes(temporary, BuildEntry(key, bytes));
            File.Move(temporary, EntryPath(hex), overwrite: true);
        }
        catch
        {
            File.Delete(temporary);
            throw;
        }
        Emit(CudaCacheEventKind.Stored, hex, artifactKind, bytes.Length, timer.Elapsed);
        return true;
    }

    private bool TryReadEntry(
        CudaCacheKey key,
        string hex,
        string artifactKind,
        bool report,
        out byte[] payload)
    {
        payload = [];
        byte[] data;
        try
        {
            data = File.ReadAllBytes(EntryPath(hex));
        }
        catch (FileNotFoundException)
        {
            return false;
        }
        var reason = Verify(data, key, out payload);
        if (reason is null)
            return true;
        if (report)
            Emit(CudaCacheEventKind.Corrupt, hex, artifactKind, data.Length, TimeSpan.Zero, reason);
        return false;
    }

    private void EvictIfOver()
    {
        using var gate = AcquireLock(Path.Combine(DirectoryPath, ".evict.lock"));
        var timer = Stopwatch.StartNew();
        var files = new List<FileInfo>();
        long total = 0;
        foreach (var file in new DirectoryInfo(DirectoryPath).EnumerateFiles("*" + EntryExtension))
        {
            files.Add(file);
            total += file.Length;
        }
        if (total <= options.MaxBytes)
            return;
        files.Sort(static (left, right) =>
        {
            var byTime = left.LastWriteTimeUtc.CompareTo(right.LastWriteTimeUtc);
            return byTime != 0 ? byTime : string.CompareOrdinal(left.Name, right.Name);
        });
        foreach (ref readonly var file in CollectionsMarshal.AsSpan(files))
        {
            if (total <= options.MaxBytes)
                break;
            var length = file.Length;
            file.Delete();
            total -= length;
            Emit(
                CudaCacheEventKind.Evicted,
                Path.GetFileNameWithoutExtension(file.Name),
                string.Empty,
                length,
                timer.Elapsed,
                $"the store exceeded MaxBytes ({options.MaxBytes})");
        }
    }

    private FileStream AcquireLock(string path)
    {
        var waited = Stopwatch.StartNew();
        while (true)
        {
            try
            {
                return new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, 1);
            }
            catch (IOException exception) when (waited.Elapsed >= options.LockTimeout)
            {
                throw new TimeoutException(
                    $"Timed out after {options.LockTimeout} waiting for the cache lock '{path}'.",
                    exception);
            }
            catch (IOException)
            {
                Thread.Sleep(LockRetryMilliseconds);
            }
        }
    }

    private string EntryPath(string hex) => Path.Combine(DirectoryPath, hex + EntryExtension);

    private void EmitMemoryEviction(string hex, string artifactKind, int length) =>
        Emit(
            CudaCacheEventKind.MemoryEvicted,
            hex,
            artifactKind,
            length,
            TimeSpan.Zero,
            $"the memory layer exceeded MaxMemoryBytes ({options.MaxMemoryBytes})");

    private void Emit(
        CudaCacheEventKind kind,
        string hex,
        string artifactKind,
        long bytes,
        TimeSpan elapsed,
        string? reason = null) =>
        options.Events?.Invoke(new CudaCacheEvent(kind, hex, artifactKind, bytes, elapsed, reason));

    private sealed class MemoryLayer(long capacity)
    {
        private readonly Lock gate = new();
        private readonly Dictionary<string, LinkedListNode<Entry>> index = new(StringComparer.Ordinal);
        private readonly LinkedList<Entry> order = new();
        private long total;

        public bool TryGet(string hex, out byte[] bytes)
        {
            lock (gate)
            {
                if (index.TryGetValue(hex, out var node))
                {
                    order.Remove(node);
                    order.AddFirst(node);
                    bytes = [.. node.Value.Bytes];
                    return true;
                }
            }
            bytes = [];
            return false;
        }

        public void Add(string hex, string artifactKind, byte[] bytes, Action<string, string, int> onEvicted)
        {
            var evicted = new List<Entry>();
            lock (gate)
            {
                if (index.ContainsKey(hex) || bytes.Length > capacity)
                    return;
                index[hex] = order.AddFirst(new Entry(hex, artifactKind, [.. bytes]));
                total += bytes.Length;
                while (total > capacity && order.Last is { } oldest)
                {
                    order.RemoveLast();
                    _ = index.Remove(oldest.Value.Hex);
                    total -= oldest.Value.Bytes.Length;
                    evicted.Add(oldest.Value);
                }
            }
            foreach (ref readonly var entry in CollectionsMarshal.AsSpan(evicted))
                onEvicted(entry.Hex, entry.ArtifactKind, entry.Bytes.Length);
        }

        private sealed record Entry(string Hex, string ArtifactKind, byte[] Bytes);
    }
}
