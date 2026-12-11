using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;

namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

// A private port of PatternResearcher's ResearchCudaPtxCache at e285deae (disk cache, 76-byte header, per-key lock file,
// temporary file then move, memory layer, journal). The MathBlocks fingerprints in the key are fixed strings: they do not
// change between runs, so they do not affect timing. Validity checks of the original (argument checks) are omitted.
internal static class PrPtxCache
{
    private const string SchemaId = "pattern-researcher-ptx-cache-v1";
    private const int HeaderSize = 76;
    private const int RecentStrongCapacity = 4;
    private const string JournalFileName = "journal.ndjson";
    private const string PackageAssemblySha256 = "fixed-package-assembly-sha256";
    private const string DeviceAbiFingerprint = "fixed-device-abi-fingerprint";
    private const string ValueCodecImplementationFingerprint = "fixed-value-codec-fingerprint";

    private static readonly byte[] Magic = "PRPTX001"u8.ToArray();
    private static readonly TimeSpan LockTimeout = TimeSpan.FromMinutes(10);
    private static readonly ConcurrentDictionary<string, WeakReference<byte[]>> MemoryCache = new(StringComparer.Ordinal);
    private static readonly ConcurrentDictionary<string, Lazy<byte[]>> InFlight = new(StringComparer.Ordinal);
    private static readonly byte[]?[] RecentStrongPayloads = new byte[]?[RecentStrongCapacity];
    private static readonly SearchValues<char> ArtifactLetters =
        SearchValues.Create("abcdefghijklmnopqrstuvwxyz0123456789-");
    private static int recentStrongCursor = -1;

    internal static byte[] GetOrCompileArtifact(
        string artifactKind,
        string sourceAuthority,
        int computeCapabilityMajor,
        int computeCapabilityMinor,
        Func<byte[]> compile,
        string cacheDirectory,
        out bool hit)
    {
        var source = string.Concat(artifactKind, "\n", sourceAuthority);
        var key = CalculateKey(source, computeCapabilityMajor, computeCapabilityMinor);
        var directory = Path.GetFullPath(cacheDirectory);
        var memoryKey = string.Concat(directory, "|", key);
        if (MemoryCache.TryGetValue(memoryKey, out var cachedWeak) && cachedWeak.TryGetTarget(out var cachedPayload))
        {
            hit = true;
            return cachedPayload;
        }
        var wasHit = false;
        var inflight = InFlight.GetOrAdd(
            memoryKey,
            _ => new Lazy<byte[]>(
                () =>
                {
                    var loaded = ReadOrCompile(directory, key, compile, source, out wasHit);
                    RememberInMemory(memoryKey, loaded);
                    return loaded;
                },
                LazyThreadSafetyMode.ExecutionAndPublication));
        try
        {
            var value = inflight.Value;
            hit = wasHit;
            return value;
        }
        finally
        {
            _ = InFlight.TryRemove(new KeyValuePair<string, Lazy<byte[]>>(memoryKey, inflight));
        }
    }

    private static string CalculateKey(string source, int major, int minor)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Append(hash, SchemaId);
        Append(hash, PackageAssemblySha256);
        Append(hash, DeviceAbiFingerprint);
        Append(hash, ValueCodecImplementationFingerprint);
        Append(hash, major.ToString(CultureInfo.InvariantCulture));
        Append(hash, minor.ToString(CultureInfo.InvariantCulture));
        hash.AppendData(SHA256.HashData(Encoding.UTF8.GetBytes(source)));
        return Convert.ToHexString(hash.GetHashAndReset());
    }

    private static void Append(IncrementalHash hash, string value) =>
        hash.AppendData(Encoding.UTF8.GetBytes(value + "\n"));

    private static void RememberInMemory(string memoryKey, byte[] payload)
    {
        if (MemoryCache.Count > 64)
        {
            foreach (var entry in MemoryCache)
            {
                if (!entry.Value.TryGetTarget(out _))
                    _ = MemoryCache.TryRemove(entry.Key, out _);
            }
        }
        MemoryCache[memoryKey] = new WeakReference<byte[]>(payload);
        var slot = (Interlocked.Increment(ref recentStrongCursor) & int.MaxValue) % RecentStrongCapacity;
        Volatile.Write(ref RecentStrongPayloads[slot], payload);
    }

    private static byte[] ReadOrCompile(string directory, string key, Func<byte[]> compile, string source, out bool hit)
    {
        Directory.CreateDirectory(directory);
        var watch = System.Diagnostics.Stopwatch.StartNew();
        var cachePath = Path.Combine(directory, string.Concat(key, ".bin"));
        var cached = TryRead(cachePath, key);
        if (cached is null)
        {
            var lockPath = Path.Combine(directory, string.Concat(key, ".lock"));
            using var cacheLock = AcquireLock(lockPath, LockTimeout);
            cached = TryRead(cachePath, key);
            if (cached is null)
            {
                var compiled = compile();
                Publish(cachePath, key, compiled);
                _ = TryJournal(directory, "compile", key, source, watch.ElapsedMilliseconds);
                hit = false;
                return compiled;
            }
        }
        _ = TryJournal(directory, "read", key, source, watch.ElapsedMilliseconds);
        hit = true;
        return cached;
    }

    private static string WithoutNumbers(string source)
    {
        var shape = new StringBuilder(source.Length);
        var inNumber = false;
        foreach (var letter in source)
        {
            if (char.IsAsciiDigit(letter))
            {
                if (!inNumber)
                    _ = shape.Append('#');
                inNumber = true;
                continue;
            }
            inNumber = false;
            _ = shape.Append(letter);
        }
        return shape.ToString();
    }

    private static bool TryJournal(string directory, string kind, string key, string source, long milliseconds)
    {
        var end = source.IndexOf('\n', StringComparison.Ordinal);
        var artifact = end is > 0 and <= 32 && source.AsSpan(0, end).IndexOfAnyExcept(ArtifactLetters) < 0
            ? source[..end]
            : "source";
        var shape = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(WithoutNumbers(source))));
        var line = string.Create(
            CultureInfo.InvariantCulture,
            $"{{\"utc\":\"{DateTime.UtcNow:O}\",\"event\":\"{kind}\",\"artifact\":\"{artifact}\",\"key\":\"{key}\",\"shape\":\"{shape}\",\"length\":{source.Length},\"milliseconds\":{milliseconds}}}\n");
        try
        {
            using var stream = new FileStream(
                Path.Combine(directory, JournalFileName),
                FileMode.Append,
                FileAccess.Write,
                FileShare.ReadWrite);
            stream.Write(Encoding.UTF8.GetBytes(line));
            return true;
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }

    private static FileStream AcquireLock(string path, TimeSpan timeout)
    {
        var end = DateTime.UtcNow + timeout;
        while (true)
        {
            try
            {
                return new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, 1, FileOptions.WriteThrough);
            }
            catch (IOException) when (DateTime.UtcNow < end)
            {
                Thread.Sleep(25);
            }
        }
    }

    private static byte[]? TryRead(string path, string key)
    {
        if (!File.Exists(path))
            return null;
        try
        {
            var bytes = File.ReadAllBytes(path);
            if (bytes.Length < HeaderSize || !bytes.AsSpan(0, Magic.Length).SequenceEqual(Magic))
                return null;
            var expectedKey = Convert.FromHexString(key);
            if (!bytes.AsSpan(8, 32).SequenceEqual(expectedKey))
                return null;
            var payloadLength = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(72, 4));
            if (payloadLength <= 0 || bytes.Length != HeaderSize + payloadLength)
                return null;
            var payload = bytes.AsSpan(HeaderSize, payloadLength).ToArray();
            return SHA256.HashData(payload).AsSpan().SequenceEqual(bytes.AsSpan(40, 32)) ? payload : null;
        }
        catch (IOException)
        {
            return null;
        }
    }

    private static void Publish(string path, string key, byte[] payload)
    {
        var bytes = new byte[checked(HeaderSize + payload.Length)];
        Magic.CopyTo(bytes, 0);
        Convert.FromHexString(key).CopyTo(bytes, 8);
        SHA256.HashData(payload).CopyTo(bytes, 40);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(72, 4), payload.Length);
        payload.CopyTo(bytes, HeaderSize);
        var temporaryPath = string.Concat(
            path,
            ".",
            Environment.ProcessId.ToString(CultureInfo.InvariantCulture),
            ".",
            Guid.NewGuid().ToString("N", CultureInfo.InvariantCulture),
            ".tmp");
        try
        {
            using (var stream = new FileStream(
                temporaryPath,
                FileMode.CreateNew,
                FileAccess.Write,
                FileShare.None,
                64 * 1024,
                FileOptions.WriteThrough))
            {
                stream.Write(bytes);
                stream.Flush(true);
            }
            File.Move(temporaryPath, path, true);
        }
        finally
        {
            if (File.Exists(temporaryPath))
                File.Delete(temporaryPath);
        }
    }
}
