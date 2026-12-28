using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;

namespace Supprocom.CSharp2CUDA;

internal static class CudaTranspilationCacheKey
{
    private const string SchemaId = "supprocom-csharp2cuda-cache-v4";
    private const int MaxFileHashEntries = 1024;
    private const int MaxStackStringBytes = 512;

    private static readonly StringComparer PathComparer = OperatingSystem.IsWindows()
        ? StringComparer.OrdinalIgnoreCase
        : StringComparer.Ordinal;
    private static readonly string? RuntimeDirectory =
        GetNormalizedDirectory(typeof(object).Assembly.Location);
    private static readonly string? ProductAssemblyPath =
        GetNormalizedFullPath(typeof(CudaTranspiler).Assembly.Location);
    private static readonly HashSet<string> TrustedPlatformAssemblyPaths =
        BuildTrustedPlatformAssemblyPaths();
    private static readonly string RuntimeCoreLibMvid =
        typeof(object).Assembly.ManifestModule.ModuleVersionId.ToString("N", CultureInfo.InvariantCulture);

    private static readonly Lazy<string> TranspilerIdentity =
        new(ComputeTranspilerIdentity, LazyThreadSafetyMode.ExecutionAndPublication);

    private static readonly ConcurrentDictionary<string, CachedReferenceIdentity> ImmutableReferenceIdentityCache =
        new(PathComparer);
    private static readonly ConcurrentDictionary<FileIdentityKey, string> FileHashCache = new();

    internal readonly record struct SourceInput(string Path, SourceText Text);

    public static bool TryCompute(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        out string key)
    {
        key = string.Empty;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendString(hash, SchemaId);
        AppendString(hash, TranspilerIdentity.Value);
        AppendString(hash, typeof(object).Assembly.ImageRuntimeVersion);

        if (!TryAppendTranspilationOptions(hash, options))
            return false;

        AppendCompilationOptions(hash, compilation.AssemblyName, compilation.Options);

        if (!TryAppendReferences(hash, compilation.References))
            return false;

        if (!TryAppendSyntaxTrees(hash, compilation.SyntaxTrees, compilation.Options.SyntaxTreeOptionsProvider))
            return false;

        key = Convert.ToHexStringLower(hash.GetHashAndReset());
        return true;
    }

    public static bool TryComputeForSources(
        IReadOnlyList<SourceInput> sources,
        CSharpParseOptions parseOptions,
        string assemblyName,
        CSharpCompilationOptions compilationOptions,
        IReadOnlyList<string> referencePaths,
        CudaTranspilationOptions options,
        out string key) =>
        TryComputeForSources(
            sources,
            parseOptions,
            assemblyName,
            compilationOptions,
            referencePaths,
            options,
            out key,
            precomputedReferenceBytes: null);

    public static bool TryComputeForSources(
        IReadOnlyList<SourceInput> sources,
        CSharpParseOptions parseOptions,
        string assemblyName,
        CSharpCompilationOptions compilationOptions,
        IReadOnlyList<string> referencePaths,
        CudaTranspilationOptions options,
        out string key,
        byte[]? precomputedReferenceBytes)
    {
        key = string.Empty;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendString(hash, SchemaId);
        AppendString(hash, TranspilerIdentity.Value);
        AppendString(hash, typeof(object).Assembly.ImageRuntimeVersion);

        if (!TryAppendTranspilationOptions(hash, options))
            return false;

        AppendCompilationOptions(hash, assemblyName, compilationOptions);

        if (precomputedReferenceBytes is not null)
        {
            hash.AppendData(precomputedReferenceBytes);
        }
        else if (!TryAppendReferencePaths(hash, referencePaths))
        {
            return false;
        }

        AppendSourceInputs(hash, sources, parseOptions);
        key = Convert.ToHexStringLower(hash.GetHashAndReset());
        return true;
    }

    public static bool IsImmutableReferencePath(string fullPath) =>
        IsInRuntimeDirectory(fullPath) || IsImmutableNonRuntimeReferencePath(fullPath);

    public static bool TrySerializeReferencePaths(
        IReadOnlyList<string> referencePaths,
        out byte[] serialized)
    {
        if (!TryCollectReferencePathEntries(referencePaths, out var entries))
        {
            serialized = [];
            return false;
        }

        entries.Sort(CompareReferenceEntries);
        var buffer = new ArrayBufferWriter<byte>(Math.Max(entries.Count * 96, 64));
        WriteInt32(buffer, entries.Count);
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(entries))
        {
            if (entry.SerializedHash is not null)
                WriteBytes(buffer, entry.SerializedHash);
            else
                WriteString(buffer, entry.Hash);
            WriteInt32(buffer, entry.Kind);
            WriteBoolean(buffer, entry.EmbedInteropTypes);
            WriteString(buffer, entry.Aliases);
        }

        serialized = buffer.WrittenSpan.ToArray();
        return true;
    }

    public static string ComputeParseOptionsKey(CSharpParseOptions parseOptions)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendParseOptions(hash, parseOptions);
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    public static string ComputeCompilationOptionsKey(
        string? assemblyName,
        CSharpCompilationOptions options)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendCompilationOptions(hash, assemblyName, options);
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    public static bool TryComputeReferencesKey(
        ImmutableArray<MetadataReference> references,
        out string key)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        if (!TryAppendReferences(hash, references))
        {
            key = string.Empty;
            return false;
        }
        key = Convert.ToHexStringLower(hash.GetHashAndReset());
        return true;
    }

    public static string ComputeSourceTextSha256(SourceText text)
    {
        if (text.ChecksumAlgorithm == SourceHashAlgorithm.Sha256)
        {
            var contentHash = text.GetContentHash();
            if (!contentHash.IsDefault && contentHash.Length == SHA256.HashSizeInBytes)
                return BytesToLowerHex(contentHash);
        }
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text.ToString())));
    }

    private static bool TryAppendTranspilationOptions(
        IncrementalHash hash,
        CudaTranspilationOptions options)
    {
        AppendBoolean(hash, options.EmitLineDirectives);
        AppendNullableString(hash, options.SourceRoot);
        AppendBoolean(hash, options.RequireExactMathOptions);
        AppendBoolean(hash, options.TranspileAttributedClassesOnly);

        return TryAppendSpecializations(hash, options.Specializations);
    }

    private static bool TryAppendSpecializations(
        IncrementalHash hash,
        IReadOnlyDictionary<string, object> specializations)
    {
        var entries = new List<KeyValuePair<string, object>>(specializations.Count);
        foreach (var pair in specializations)
            entries.Add(pair);

        entries.Sort(static (left, right) =>
            StringComparer.Ordinal.Compare(left.Key, right.Key));

        AppendInt32(hash, entries.Count);
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(entries))
        {
            if (entry.Value is null)
                return false;
            AppendString(hash, entry.Key);
            if (!TryAppendSpecializationValue(hash, entry.Value))
                return false;
        }
        return true;
    }

    private static bool TryAppendSpecializationValue(IncrementalHash hash, object value)
    {
        var type = value.GetType();
        AppendString(hash, type.AssemblyQualifiedName ?? type.FullName ?? type.Name);
        if (value is Array array)
            return TryAppendSpecializationArray(hash, array);
        if (!TryFormatSpecializationValue(value, out var formatted))
            return false;
        AppendString(hash, formatted);
        return true;
    }

    private static bool TryAppendSpecializationArray(IncrementalHash hash, Array array)
    {
        AppendInt32(hash, array.Rank);
        for (var dimension = 0; dimension < array.Rank; dimension++)
        {
            AppendInt32(hash, array.GetLength(dimension));
            AppendInt32(hash, array.GetLowerBound(dimension));
        }
        foreach (var element in array)
        {
            AppendBoolean(hash, element is not null);
            if (element is not null && !TryAppendSpecializationValue(hash, element))
                return false;
        }
        return true;
    }

    private static bool TryFormatSpecializationValue(object value, out string formatted)
    {
        switch (value)
        {
            case bool boolean:
                formatted = boolean ? "1" : "0";
                return true;
            case char character:
                formatted = ((int)character).ToString(CultureInfo.InvariantCulture);
                return true;
            case float single:
                formatted = BitConverter.SingleToUInt32Bits(single).ToString("x8", CultureInfo.InvariantCulture);
                return true;
            case double dbl:
                formatted = BitConverter.DoubleToUInt64Bits(dbl).ToString("x16", CultureInfo.InvariantCulture);
                return true;
            case Half half:
                formatted = BitConverter.HalfToUInt16Bits(half).ToString("x4", CultureInfo.InvariantCulture);
                return true;
            case decimal dec:
                formatted = FormatDecimal(dec);
                return true;
            case string text:
                formatted = text;
                return true;
            case byte or sbyte or short or ushort or int or uint or long or ulong or nint or nuint:
                formatted = ((IFormattable)value).ToString(null, CultureInfo.InvariantCulture);
                return true;
            case Enum enumValue:
                formatted = FormatEnumValue(enumValue);
                return true;
            default:
                formatted = string.Empty;
                return false;
        }
    }

    private static string FormatDecimal(decimal value)
    {
        Span<int> bits = stackalloc int[4];
        _ = decimal.GetBits(value, bits);
        return string.Create(
            CultureInfo.InvariantCulture,
            $"{bits[0]:x8}:{bits[1]:x8}:{bits[2]:x8}:{bits[3]:x8}");
    }

    private static string FormatEnumValue(Enum value)
    {
        var underlyingType = Enum.GetUnderlyingType(value.GetType());
        var raw = Convert.ChangeType(value, underlyingType, CultureInfo.InvariantCulture);
        return ((IFormattable)raw).ToString(null, CultureInfo.InvariantCulture);
    }

    private static void AppendCompilationOptions(
        IncrementalHash hash,
        string? assemblyName,
        CSharpCompilationOptions options)
    {
        AppendNullableString(hash, assemblyName);
        AppendInt32(hash, (int)options.OutputKind);
        AppendInt32(hash, (int)options.OptimizationLevel);
        AppendBoolean(hash, options.CheckOverflow);
        AppendBoolean(hash, options.AllowUnsafe);
        AppendInt32(hash, (int)options.NullableContextOptions);
        AppendNullableString(hash, options.MainTypeName);
        AppendInt32(hash, (int)options.Platform);
        AppendBoolean(hash, options.Deterministic);
        AppendInt32(hash, options.WarningLevel);
        AppendInt32(hash, (int)options.GeneralDiagnosticOption);
        AppendInt32(hash, (int)options.MetadataImportOptions);
        AppendBoolean(hash, options.ReportSuppressedDiagnostics);
        AppendNullableString(hash, options.ModuleName);
        AppendBoolean(hash, options.SyntaxTreeOptionsProvider is not null);
        AppendSortedImmutableStrings(hash, options.Usings);
        AppendSpecificDiagnosticOptions(hash, options.SpecificDiagnosticOptions);
    }

    private static void AppendSortedImmutableStrings(
        IncrementalHash hash,
        ImmutableArray<string> values)
    {
        if (values.IsDefaultOrEmpty)
        {
            AppendInt32(hash, 0);
            return;
        }
        var sorted = new List<string>(values.Length);
        foreach (var value in values)
            sorted.Add(value);
        sorted.Sort(StringComparer.Ordinal);
        AppendInt32(hash, sorted.Count);
        foreach (ref readonly var value in CollectionsMarshal.AsSpan(sorted))
            AppendString(hash, value);
    }

    private static void AppendSpecificDiagnosticOptions(
        IncrementalHash hash,
        ImmutableDictionary<string, ReportDiagnostic> options)
    {
        var diagnostics = new List<KeyValuePair<string, ReportDiagnostic>>(options.Count);
        foreach (var pair in options)
            diagnostics.Add(pair);

        diagnostics.Sort(static (left, right) =>
            StringComparer.Ordinal.Compare(left.Key, right.Key));

        AppendInt32(hash, diagnostics.Count);
        foreach (ref readonly var pair in CollectionsMarshal.AsSpan(diagnostics))
        {
            AppendString(hash, pair.Key);
            AppendInt32(hash, (int)pair.Value);
        }
    }

    private static bool TryAppendReferences(
        IncrementalHash hash,
        IEnumerable<MetadataReference> references)
    {
        var entries = new List<ReferenceKeyEntry>();
        foreach (var reference in references)
        {
            if (reference is not PortableExecutableReference peReference ||
                string.IsNullOrWhiteSpace(peReference.FilePath) ||
                !TryGetReferenceIdentity(peReference.FilePath, out var identity, out var serializedIdentity))
            {
                return false;
            }
            var aliases = FormatSortedAliases(peReference.Properties.Aliases);
            entries.Add(new ReferenceKeyEntry(
                identity,
                serializedIdentity,
                (int)peReference.Properties.Kind,
                peReference.Properties.EmbedInteropTypes,
                aliases));
        }

        AppendSortedReferenceEntries(hash, entries);
        return true;
    }

    private static bool TryAppendReferencePaths(
        IncrementalHash hash,
        IReadOnlyList<string> referencePaths)
    {
        if (!TryCollectReferencePathEntries(referencePaths, out var entries))
            return false;

        AppendSortedReferenceEntries(hash, entries);
        return true;
    }

    private static bool TryCollectReferencePathEntries(
        IReadOnlyList<string> referencePaths,
        out List<ReferenceKeyEntry> entries)
    {
        entries = new List<ReferenceKeyEntry>(referencePaths.Count);
        foreach (var referencePath in referencePaths)
        {
            if (string.IsNullOrWhiteSpace(referencePath) ||
                !TryGetReferenceIdentity(referencePath, out var identity, out var serializedIdentity))
            {
                return false;
            }
            entries.Add(new ReferenceKeyEntry(
                identity,
                serializedIdentity,
                (int)MetadataImageKind.Assembly,
                false,
                string.Empty));
        }
        return true;
    }

    private static void AppendSortedReferenceEntries(
        IncrementalHash hash,
        List<ReferenceKeyEntry> entries)
    {
        entries.Sort(CompareReferenceEntries);
        AppendInt32(hash, entries.Count);
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(entries))
        {
            if (entry.SerializedHash is not null)
                hash.AppendData(entry.SerializedHash);
            else
                AppendString(hash, entry.Hash);
            AppendInt32(hash, entry.Kind);
            AppendBoolean(hash, entry.EmbedInteropTypes);
            AppendString(hash, entry.Aliases);
        }
    }

    private static int CompareReferenceEntries(ReferenceKeyEntry left, ReferenceKeyEntry right)
    {
        var result = StringComparer.Ordinal.Compare(left.Hash, right.Hash);
        if (result != 0)
            return result;
        result = left.Kind.CompareTo(right.Kind);
        if (result != 0)
            return result;
        result = left.EmbedInteropTypes.CompareTo(right.EmbedInteropTypes);
        if (result != 0)
            return result;
        return StringComparer.Ordinal.Compare(left.Aliases, right.Aliases);
    }

    private static string FormatSortedAliases(ImmutableArray<string> aliases)
    {
        if (aliases.IsDefaultOrEmpty)
            return string.Empty;

        var sorted = new List<string>(aliases.Length);
        foreach (var alias in aliases)
            sorted.Add(alias);

        sorted.Sort(StringComparer.Ordinal);
        return string.Join(',', sorted);
    }

    private static bool TryAppendSyntaxTrees(
        IncrementalHash hash,
        ImmutableArray<SyntaxTree> trees,
        SyntaxTreeOptionsProvider? optionsProvider)
    {
        AppendInt32(hash, trees.Length);
        foreach (var tree in trees)
        {
            if (tree is not CSharpSyntaxTree csTree)
                return false;

            var text = csTree.GetText();
            AppendString(hash, csTree.FilePath);
            AppendNullableString(hash, text.Encoding?.WebName);
            AppendInt32(hash, (int)text.ChecksumAlgorithm);
            AppendString(hash, ComputeSourceTextSha256(text));
            AppendParseOptions(hash, csTree.Options);
            var generatedKind = optionsProvider?.IsGenerated(csTree, CancellationToken.None)
                ?? GeneratedKind.Unknown;
            AppendInt32(hash, (int)generatedKind);
        }
        return true;
    }

    private static void AppendSourceInputs(
        IncrementalHash hash,
        IReadOnlyList<SourceInput> sources,
        CSharpParseOptions parseOptions)
    {
        AppendInt32(hash, sources.Count);
        foreach (var source in sources)
        {
            AppendString(hash, source.Path);
            AppendNullableString(hash, source.Text.Encoding?.WebName);
            AppendInt32(hash, (int)source.Text.ChecksumAlgorithm);
            AppendString(hash, ComputeSourceTextSha256(source.Text));
            AppendParseOptions(hash, parseOptions);
            AppendInt32(hash, (int)GeneratedKind.Unknown);
        }
    }

    private static void AppendParseOptions(IncrementalHash hash, CSharpParseOptions parseOptions)
    {
        AppendInt32(hash, (int)parseOptions.LanguageVersion);
        AppendInt32(hash, (int)parseOptions.Kind);
        AppendInt32(hash, (int)parseOptions.DocumentationMode);
        AppendSortedStrings(hash, parseOptions.PreprocessorSymbolNames);
        AppendSortedStringDictionary(hash, parseOptions.Features);
    }

    private static void AppendSortedStrings(IncrementalHash hash, IEnumerable<string> values)
    {
        var sorted = new List<string>();
        foreach (var value in values)
            sorted.Add(value);

        sorted.Sort(StringComparer.Ordinal);
        AppendInt32(hash, sorted.Count);
        foreach (ref readonly var value in CollectionsMarshal.AsSpan(sorted))
            AppendString(hash, value);
    }

    private static void AppendSortedStringDictionary(
        IncrementalHash hash,
        IReadOnlyDictionary<string, string> values)
    {
        var sorted = new List<KeyValuePair<string, string>>(values.Count);
        foreach (var pair in values)
            sorted.Add(pair);

        sorted.Sort(static (left, right) =>
            StringComparer.Ordinal.Compare(left.Key, right.Key));

        AppendInt32(hash, sorted.Count);
        foreach (ref readonly var pair in CollectionsMarshal.AsSpan(sorted))
        {
            AppendString(hash, pair.Key);
            AppendString(hash, pair.Value);
        }
    }

    private static void AppendNullableString(IncrementalHash hash, string? value)
    {
        AppendBoolean(hash, value is not null);
        if (value is not null)
            AppendString(hash, value);
    }

    private static void AppendString(IncrementalHash hash, string value)
    {
        if (Encoding.UTF8.GetMaxByteCount(value.Length) <= MaxStackStringBytes)
        {
            Span<byte> buffer = stackalloc byte[sizeof(long) + MaxStackStringBytes];
            var byteCount = Encoding.UTF8.GetBytes(value, buffer[sizeof(long)..]);
            BinaryPrimitives.WriteInt64LittleEndian(buffer, byteCount);
            hash.AppendData(buffer[..(sizeof(long) + byteCount)]);
            return;
        }

        var bytes = Encoding.UTF8.GetBytes(value);
        Span<byte> length = stackalloc byte[sizeof(long)];
        BinaryPrimitives.WriteInt64LittleEndian(length, bytes.LongLength);
        hash.AppendData(length);
        hash.AppendData(bytes);
    }

    private static void WriteBytes(ArrayBufferWriter<byte> buffer, ReadOnlySpan<byte> bytes)
    {
        var span = buffer.GetSpan(bytes.Length);
        bytes.CopyTo(span);
        buffer.Advance(bytes.Length);
    }

    private static void WriteString(ArrayBufferWriter<byte> buffer, string value)
    {
        var maxByteCount = Encoding.UTF8.GetMaxByteCount(value.Length);
        var span = buffer.GetSpan(sizeof(long) + maxByteCount);
        var byteCount = Encoding.UTF8.GetBytes(value, span[sizeof(long)..]);
        BinaryPrimitives.WriteInt64LittleEndian(span, byteCount);
        buffer.Advance(sizeof(long) + byteCount);
    }

    private static void WriteInt32(ArrayBufferWriter<byte> buffer, int value)
    {
        var span = buffer.GetSpan(sizeof(int));
        BinaryPrimitives.WriteInt32LittleEndian(span, value);
        buffer.Advance(sizeof(int));
    }

    private static void WriteBoolean(ArrayBufferWriter<byte> buffer, bool value)
    {
        var span = buffer.GetSpan(1);
        span[0] = value ? (byte)1 : (byte)0;
        buffer.Advance(1);
    }

    private static byte[] CreateLengthPrefixedUtf8Bytes(string value)
    {
        var byteCount = Encoding.UTF8.GetByteCount(value);
        var result = new byte[sizeof(long) + byteCount];
        BinaryPrimitives.WriteInt64LittleEndian(result, byteCount);
        _ = Encoding.UTF8.GetBytes(value, result.AsSpan(sizeof(long)));
        return result;
    }

    private static void AppendInt32(IncrementalHash hash, int value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(int)];
        BinaryPrimitives.WriteInt32LittleEndian(bytes, value);
        hash.AppendData(bytes);
    }

    private static void AppendBoolean(IncrementalHash hash, bool value)
    {
        Span<byte> bytes = [value ? (byte)1 : (byte)0];
        hash.AppendData(bytes);
    }

    private static string BytesToLowerHex(ImmutableArray<byte> bytes)
    {
        Span<byte> buffer = stackalloc byte[SHA256.HashSizeInBytes];
        var index = 0;
        foreach (var value in bytes)
            buffer[index++] = value;

        return Convert.ToHexStringLower(buffer);
    }

    private static bool TryGetReferenceIdentity(
        string filePath,
        out string identity,
        out byte[]? serializedIdentity)
    {
        if (ImmutableReferenceIdentityCache.TryGetValue(filePath, out var cached))
        {
            identity = cached.Identity;
            serializedIdentity = cached.LengthPrefixedUtf8Bytes;
            return true;
        }

        identity = string.Empty;
        serializedIdentity = null;
        try
        {
            var fullPath = Path.GetFullPath(filePath);
            if (ImmutableReferenceIdentityCache.TryGetValue(fullPath, out cached))
            {
                identity = cached.Identity;
                serializedIdentity = cached.LengthPrefixedUtf8Bytes;
                return true;
            }

            if (IsInRuntimeDirectory(fullPath))
                return TryGetRuntimeReferenceIdentity(fullPath, out identity, out serializedIdentity);

            if (!TryHashFile(fullPath, out identity))
                return false;

            if (IsImmutableNonRuntimeReferencePath(fullPath))
            {
                serializedIdentity = CreateLengthPrefixedUtf8Bytes(identity);
                _ = ImmutableReferenceIdentityCache.TryAdd(
                    fullPath,
                    new CachedReferenceIdentity(identity, serializedIdentity));
            }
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

    private static bool TryGetRuntimeReferenceIdentity(
        string fullPath,
        out string identity,
        out byte[]? serializedIdentity)
    {
        var info = new FileInfo(fullPath);
        if (!info.Exists)
        {
            identity = string.Empty;
            serializedIdentity = null;
            return false;
        }

        identity = string.Create(
            CultureInfo.InvariantCulture,
            $"rt:{RuntimeCoreLibMvid}:{Path.GetFileName(fullPath)}:{info.Length}:{info.LastWriteTimeUtc.Ticks}");
        serializedIdentity = CreateLengthPrefixedUtf8Bytes(identity);
        _ = ImmutableReferenceIdentityCache.TryAdd(
            fullPath,
            new CachedReferenceIdentity(identity, serializedIdentity));
        return true;
    }

    private static string? GetNormalizedFullPath(string? filePath) =>
        string.IsNullOrWhiteSpace(filePath) ? null : Path.GetFullPath(filePath);

    private static HashSet<string> BuildTrustedPlatformAssemblyPaths()
    {
        var paths = new HashSet<string>(PathComparer);
        if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
            {
                if (!string.IsNullOrWhiteSpace(path))
                    _ = paths.Add(Path.GetFullPath(path));
            }
        }
        return paths;
    }

    private static bool IsImmutableNonRuntimeReferencePath(string fullPath) =>
        (ProductAssemblyPath is not null && PathComparer.Equals(fullPath, ProductAssemblyPath)) ||
        TrustedPlatformAssemblyPaths.Contains(fullPath);

    private static string? GetNormalizedDirectory(string? filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            return null;
        var directory = Path.GetDirectoryName(Path.GetFullPath(filePath));
        return string.IsNullOrEmpty(directory)
            ? null
            : Path.TrimEndingDirectorySeparator(directory);
    }

    private static bool IsInRuntimeDirectory(string fullPath)
    {
        if (RuntimeDirectory is null)
            return false;
        var directory = Path.GetDirectoryName(fullPath);
        return !string.IsNullOrEmpty(directory) &&
            PathComparer.Equals(Path.TrimEndingDirectorySeparator(directory), RuntimeDirectory);
    }

    private static bool TryHashFile(string filePath, out string hexHash)
    {
        hexHash = string.Empty;
        try
        {
            var fullPath = Path.GetFullPath(filePath);
            var info = new FileInfo(fullPath);
            if (!info.Exists)
                return false;

            var cacheKey = new FileIdentityKey(fullPath, info.Length, info.LastWriteTimeUtc.Ticks);
            if (FileHashCache.TryGetValue(cacheKey, out var cached))
            {
                hexHash = cached;
                return true;
            }

            long actualLength;
            using (var stream = File.OpenRead(fullPath))
            {
                actualLength = stream.Length;
                hexHash = Convert.ToHexStringLower(SHA256.HashData(stream));
            }

            if (actualLength == info.Length)
            {
                if (FileHashCache.Count >= MaxFileHashEntries)
                    FileHashCache.Clear();
                _ = FileHashCache.TryAdd(cacheKey, hexHash);
            }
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

    private static string ComputeTranspilerIdentity()
    {
        var assembly = typeof(CudaTranspiler).Assembly;
        var location = assembly.Location;
        if (!string.IsNullOrWhiteSpace(location) && TryHashFile(location, out var fileHash))
            return fileHash;

        return string.Concat(
            assembly.ManifestModule.ModuleVersionId.ToString("N", CultureInfo.InvariantCulture),
            ":",
            assembly.FullName ?? string.Empty);
    }

    private readonly record struct CachedReferenceIdentity(
        string Identity,
        byte[] LengthPrefixedUtf8Bytes);

    private readonly record struct FileIdentityKey(
        string Path,
        long Length,
        long LastWriteTimeUtcTicks);

    private readonly record struct ReferenceKeyEntry(
        string Hash,
        byte[]? SerializedHash,
        int Kind,
        bool EmbedInteropTypes,
        string Aliases);
}
