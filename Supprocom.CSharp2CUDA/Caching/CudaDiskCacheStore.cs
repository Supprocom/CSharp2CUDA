using System.Collections.Immutable;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA;

internal static class CudaDiskCacheStore
{
    private const int PayloadSchemaVersion = 2;

    private static ReadOnlySpan<byte> Magic => "C2CCACHE\x01"u8;

    private static readonly int HeaderLength = Magic.Length + SHA256.HashSizeInBytes;

    private static readonly UTF8Encoding StrictUtf8 = new(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true);

    public static ReadStatus TryRead(
        string directory,
        string key,
        out CachedTranspilation entry,
        out string? errorReason)
    {
        entry = null!;
        errorReason = null;
        try
        {
            var path = GetEntryPath(directory, key);
            if (File.Exists(directory))
            {
                errorReason = "The path refers to an existing file.";
                return ReadStatus.Error;
            }
            if (!File.Exists(path))
                return ReadStatus.Miss;

            var bytes = File.ReadAllBytes(path);
            if (bytes.Length <= HeaderLength ||
                !bytes.AsSpan(0, Magic.Length).SequenceEqual(Magic))
            {
                return ReadStatus.Corrupt;
            }

            var expectedHash = bytes.AsSpan(Magic.Length, SHA256.HashSizeInBytes);
            var payloadBytes = bytes.AsSpan(HeaderLength);
            Span<byte> actualHash = stackalloc byte[SHA256.HashSizeInBytes];
            _ = SHA256.HashData(payloadBytes, actualHash);
            if (!actualHash.SequenceEqual(expectedHash))
                return ReadStatus.Corrupt;

            if (!TryReadPayload(bytes, out entry))
                return ReadStatus.Corrupt;

            return ReadStatus.Hit;
        }
        catch (Exception ex) when (ex is EndOfStreamException or InvalidDataException or DecoderFallbackException)
        {
            return ReadStatus.Corrupt;
        }
        catch (Exception ex) when (IsDiskAccessException(ex))
        {
            errorReason = ex.Message;
            return ReadStatus.Error;
        }
    }

    public static bool TryWrite(
        string directory,
        string key,
        CachedTranspilation entry,
        out string? errorReason)
    {
        errorReason = null;
        string? tempPath = null;
        try
        {
            var path = GetEntryPath(directory, key);
            tempPath = string.Concat(
                path,
                ".",
                Guid.NewGuid().ToString("N", CultureInfo.InvariantCulture),
                ".tmp");
            _ = Directory.CreateDirectory(directory);

            using var memory = new MemoryStream();
            memory.SetLength(HeaderLength);
            memory.Position = HeaderLength;
            using (var writer = new BinaryWriter(memory, StrictUtf8, leaveOpen: true))
                WritePayload(writer, entry);

            if (!memory.TryGetBuffer(out var buffer))
            {
                errorReason = "Failed to access cache buffer.";
                return false;
            }
            var fullSpan = buffer.AsSpan();
            Magic.CopyTo(fullSpan);
            _ = SHA256.HashData(fullSpan[HeaderLength..], fullSpan.Slice(Magic.Length, SHA256.HashSizeInBytes));

            using (var file = new FileStream(
                       tempPath,
                       FileMode.CreateNew,
                       FileAccess.Write,
                       FileShare.None))
            {
                file.Write(fullSpan);
                file.Flush(flushToDisk: true);
            }

            File.Move(tempPath, path, overwrite: true);
            return true;
        }
        catch (Exception ex) when (IsDiskAccessException(ex))
        {
            errorReason = ex.Message;
            return false;
        }
        finally
        {
            if (tempPath is not null)
                TryDeleteTempFile(tempPath);
        }
    }

    private static bool IsDiskAccessException(Exception ex) =>
        ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException;

    private static string GetEntryPath(string directory, string key) =>
        Path.Combine(directory, string.Concat(key, ".cu.cache"));

    private static void TryDeleteTempFile(string tempPath)
    {
        try
        {
            if (File.Exists(tempPath))
                File.Delete(tempPath);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    private static void WritePayload(BinaryWriter writer, CachedTranspilation entry)
    {
        writer.Write(PayloadSchemaVersion);
        WriteString(writer, entry.Source);
        WriteNullableString(writer, entry.RequestedOutputPath);
        WriteEntryPoints(writer, entry.EntryPoints);
        WriteSourceMap(writer, entry.SourceMap);
        WriteManifest(writer, entry.Manifest);
        WriteDiagnostics(writer, entry.Diagnostics);
    }

    private static void WriteEntryPoints(BinaryWriter writer, ImmutableArray<CudaEntryPoint> items)
    {
        writer.Write(items.Length);
        foreach (var item in items)
        {
            WriteString(writer, item.ManagedName);
            WriteString(writer, item.CudaName);
        }
    }

    private static void WriteSourceMap(BinaryWriter writer, ImmutableArray<CudaSourceMapEntry> items)
    {
        writer.Write(items.Length);
        foreach (var item in items)
        {
            WriteString(writer, item.SourcePath);
            writer.Write(item.SourceLine);
            writer.Write(item.GeneratedLine);
        }
    }

    private static void WriteManifest(BinaryWriter writer, CudaModuleManifest manifest)
    {
        WriteKernels(writer, manifest.Kernels);
        WriteFunctions(writer, manifest.DeviceFunctions);
        WriteConstantArrays(writer, manifest.ConstantArrays);
        WriteStructs(writer, manifest.Structs);
        WriteSpecializations(writer, manifest.Parameters);
    }

    private static void WriteKernels(BinaryWriter writer, ImmutableArray<CudaManifestKernel> items)
    {
        writer.Write(items.Length);
        foreach (var kernel in items)
        {
            WriteString(writer, kernel.CudaName);
            WriteString(writer, kernel.ManagedName);
            WriteParameters(writer, kernel.Parameters);
        }
    }

    private static void WriteFunctions(BinaryWriter writer, ImmutableArray<CudaManifestFunction> items)
    {
        writer.Write(items.Length);
        foreach (var function in items)
        {
            WriteString(writer, function.CudaName);
            WriteString(writer, function.ManagedName);
            WriteNullableString(writer, function.ReturnType);
            WriteParameters(writer, function.Parameters);
            writer.Write((int)function.Kind);
        }
    }

    private static void WriteConstantArrays(BinaryWriter writer, ImmutableArray<CudaManifestConstantArray> items)
    {
        writer.Write(items.Length);
        foreach (var array in items)
        {
            WriteString(writer, array.CudaName);
            WriteString(writer, array.ElementType);
            writer.Write(array.Length);
            writer.Write((int)array.Memory);
        }
    }

    private static void WriteStructs(BinaryWriter writer, ImmutableArray<CudaManifestStruct> items)
    {
        writer.Write(items.Length);
        foreach (var structure in items)
        {
            WriteString(writer, structure.CudaName);
            WriteString(writer, structure.ManagedName);
            WriteNullableInt32(writer, structure.Size);
            WriteNullableInt32(writer, structure.Alignment);
            WriteFields(writer, structure.Fields);
        }
    }

    private static void WriteFields(BinaryWriter writer, ImmutableArray<CudaManifestField> items)
    {
        writer.Write(items.Length);
        foreach (var field in items)
        {
            WriteString(writer, field.Name);
            WriteString(writer, field.CudaType);
            WriteNullableInt32(writer, field.Offset);
            writer.Write(field.ArrayLength);
        }
    }

    private static void WriteSpecializations(BinaryWriter writer, ImmutableArray<CudaManifestSpecialization> items)
    {
        writer.Write(items.Length);
        foreach (var parameter in items)
        {
            WriteString(writer, parameter.ManagedName);
            WriteString(writer, parameter.CudaName);
            WriteString(writer, parameter.CudaType);
            writer.Write((int)parameter.Mode);
            WriteNullableString(writer, parameter.BakedValue);
            WriteNullableInt32(writer, parameter.Length);
            writer.Write((int)parameter.Memory);
        }
    }

    private static void WriteParameters(BinaryWriter writer, ImmutableArray<CudaManifestParameter> parameters)
    {
        writer.Write(parameters.Length);
        foreach (var parameter in parameters)
        {
            WriteString(writer, parameter.CudaType);
            WriteString(writer, parameter.Name);
        }
    }

    private static void WriteDiagnostics(BinaryWriter writer, ImmutableArray<CachedDiagnostic> items)
    {
        writer.Write(items.Length);
        foreach (var item in items)
        {
            WriteString(writer, item.Id);
            writer.Write((int)item.Severity);
            WriteString(writer, item.Message);
            writer.Write(item.TreeIndex);
            writer.Write(item.SpanStart);
            writer.Write(item.SpanLength);
        }
    }

    private static void WriteString(BinaryWriter writer, string value)
    {
        if (value.Length == 0)
        {
            writer.Write(0);
            return;
        }
        var maxBytes = StrictUtf8.GetMaxByteCount(value.Length);
        if (maxBytes <= 256)
        {
            Span<byte> buffer = stackalloc byte[maxBytes];
            var written = StrictUtf8.GetBytes(value, buffer);
            writer.Write(written);
            writer.Write(buffer[..written]);
            return;
        }
        var bytes = StrictUtf8.GetBytes(value);
        writer.Write(bytes.Length);
        writer.Write(bytes);
    }

    private static void WriteNullableString(BinaryWriter writer, string? value)
    {
        writer.Write(value is not null);
        if (value is not null)
            WriteString(writer, value);
    }

    private static void WriteNullableInt32(BinaryWriter writer, int? value)
    {
        writer.Write(value.HasValue);
        if (value.HasValue)
            writer.Write(value.Value);
    }

    private static bool TryReadPayload(byte[] bytes, out CachedTranspilation entry)
    {
        entry = null!;
        using var memory = new MemoryStream(
            bytes,
            HeaderLength,
            bytes.Length - HeaderLength,
            writable: false,
            publiclyVisible: true);
        using var reader = new BinaryReader(memory, StrictUtf8, leaveOpen: true);

        if (reader.ReadInt32() != PayloadSchemaVersion)
            return false;

        var source = ReadString(reader);
        var requestedOutputPath = ReadNullableString(reader);
        var entryPoints = ReadEntryPoints(reader);
        var sourceMap = ReadSourceMap(reader);
        var manifest = ReadManifest(reader);
        var diagnostics = ReadDiagnostics(reader);
        if (memory.Position != memory.Length)
            return false;

        entry = new CachedTranspilation(
            source,
            requestedOutputPath,
            entryPoints,
            sourceMap,
            manifest,
            diagnostics);
        return true;
    }

    private static ImmutableArray<CudaEntryPoint> ReadEntryPoints(BinaryReader reader)
    {
        var count = ReadRemainingCount(reader, minBytesPerElement: 8);
        if (count == 0)
            return [];
        var builder = ImmutableArray.CreateBuilder<CudaEntryPoint>(count);
        for (var index = 0; index < count; index++)
            builder.Add(new CudaEntryPoint(ReadString(reader), ReadString(reader)));
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaSourceMapEntry> ReadSourceMap(BinaryReader reader)
    {
        var count = ReadRemainingCount(reader, minBytesPerElement: 12);
        if (count == 0)
            return [];
        var builder = ImmutableArray.CreateBuilder<CudaSourceMapEntry>(count);
        for (var index = 0; index < count; index++)
        {
            var sourcePath = ReadString(reader);
            var sourceLine = reader.ReadInt32();
            var generatedLine = reader.ReadInt32();
            if (sourceLine < 0 || generatedLine < 0)
                throw new InvalidDataException("Invalid source map line in binary cache entry.");
            builder.Add(new CudaSourceMapEntry(sourcePath, sourceLine, generatedLine));
        }
        return builder.MoveToImmutable();
    }

    private static CudaModuleManifest ReadManifest(BinaryReader reader)
    {
        var kernels = ReadKernels(reader);
        var functions = ReadFunctions(reader);
        var constantArrays = ReadConstantArrays(reader);
        var structs = ReadStructs(reader);
        var parameters = ReadSpecializations(reader);
        return new CudaModuleManifest(kernels, functions, constantArrays, structs, parameters);
    }

    private static ImmutableArray<CudaManifestKernel> ReadKernels(BinaryReader reader)
    {
        var count = ReadRemainingCount(reader, minBytesPerElement: 12);
        if (count == 0)
            return [];
        var builder = ImmutableArray.CreateBuilder<CudaManifestKernel>(count);
        for (var index = 0; index < count; index++)
        {
            var cudaName = ReadString(reader);
            var managedName = ReadString(reader);
            var parameters = ReadParameters(reader);
            builder.Add(new CudaManifestKernel(cudaName, managedName, parameters));
        }
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaManifestFunction> ReadFunctions(BinaryReader reader)
    {
        var count = ReadRemainingCount(reader, minBytesPerElement: 17);
        if (count == 0)
            return [];
        var builder = ImmutableArray.CreateBuilder<CudaManifestFunction>(count);
        for (var index = 0; index < count; index++)
        {
            var cudaName = ReadString(reader);
            var managedName = ReadString(reader);
            var returnType = ReadNullableString(reader);
            var parameters = ReadParameters(reader);
            var kind = (CudaManifestFunctionKind)reader.ReadInt32();
            if (!Enum.IsDefined(kind))
                throw new InvalidDataException("Invalid manifest function kind in binary cache entry.");
            builder.Add(new CudaManifestFunction(cudaName, managedName, returnType, parameters, kind));
        }
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaManifestConstantArray> ReadConstantArrays(BinaryReader reader)
    {
        var count = ReadRemainingCount(reader, minBytesPerElement: 16);
        if (count == 0)
            return [];
        var builder = ImmutableArray.CreateBuilder<CudaManifestConstantArray>(count);
        for (var index = 0; index < count; index++)
        {
            var cudaName = ReadString(reader);
            var elementType = ReadString(reader);
            var length = reader.ReadInt32();
            var memory = (CudaMemory)reader.ReadInt32();
            if (!Enum.IsDefined(memory))
                throw new InvalidDataException("Invalid manifest memory kind in binary cache entry.");
            builder.Add(new CudaManifestConstantArray(cudaName, elementType, length, memory));
        }
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaManifestStruct> ReadStructs(BinaryReader reader)
    {
        var count = ReadRemainingCount(reader, minBytesPerElement: 14);
        if (count == 0)
            return [];
        var builder = ImmutableArray.CreateBuilder<CudaManifestStruct>(count);
        for (var index = 0; index < count; index++)
        {
            var cudaName = ReadString(reader);
            var managedName = ReadString(reader);
            var size = ReadNullableInt32(reader);
            var alignment = ReadNullableInt32(reader);
            var fields = ReadFields(reader);
            builder.Add(new CudaManifestStruct(cudaName, managedName, size, alignment, fields));
        }
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaManifestField> ReadFields(BinaryReader reader)
    {
        var count = ReadRemainingCount(reader, minBytesPerElement: 13);
        if (count == 0)
            return [];
        var builder = ImmutableArray.CreateBuilder<CudaManifestField>(count);
        for (var index = 0; index < count; index++)
        {
            var name = ReadString(reader);
            var cudaType = ReadString(reader);
            var offset = ReadNullableInt32(reader);
            var arrayLength = reader.ReadInt32();
            builder.Add(new CudaManifestField(name, cudaType, offset, arrayLength));
        }
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaManifestSpecialization> ReadSpecializations(BinaryReader reader)
    {
        var count = ReadRemainingCount(reader, minBytesPerElement: 22);
        if (count == 0)
            return [];
        var builder = ImmutableArray.CreateBuilder<CudaManifestSpecialization>(count);
        for (var index = 0; index < count; index++)
        {
            var managedName = ReadString(reader);
            var cudaName = ReadString(reader);
            var cudaType = ReadString(reader);
            var mode = (CudaParameterMode)reader.ReadInt32();
            var bakedValue = ReadNullableString(reader);
            var length = ReadNullableInt32(reader);
            var memory = (CudaMemory)reader.ReadInt32();
            if (!Enum.IsDefined(mode) || !Enum.IsDefined(memory))
                throw new InvalidDataException("Invalid manifest specialization enum in binary cache entry.");
            builder.Add(new CudaManifestSpecialization(
                managedName,
                cudaName,
                cudaType,
                mode,
                bakedValue,
                length,
                memory));
        }
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaManifestParameter> ReadParameters(BinaryReader reader)
    {
        var count = ReadRemainingCount(reader, minBytesPerElement: 8);
        if (count == 0)
            return [];
        var builder = ImmutableArray.CreateBuilder<CudaManifestParameter>(count);
        for (var index = 0; index < count; index++)
            builder.Add(new CudaManifestParameter(ReadString(reader), ReadString(reader)));
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CachedDiagnostic> ReadDiagnostics(BinaryReader reader)
    {
        var count = ReadRemainingCount(reader, minBytesPerElement: 24);
        if (count == 0)
            return [];
        var builder = ImmutableArray.CreateBuilder<CachedDiagnostic>(count);
        for (var index = 0; index < count; index++)
        {
            var id = ReadString(reader);
            var severity = (DiagnosticSeverity)reader.ReadInt32();
            var message = ReadString(reader);
            var treeIndex = reader.ReadInt32();
            var spanStart = reader.ReadInt32();
            var spanLength = reader.ReadInt32();
            if (!Enum.IsDefined(severity) || treeIndex < -1 || spanStart < 0 || spanLength < 0)
                throw new InvalidDataException("Invalid diagnostic record in binary cache entry.");
            builder.Add(new CachedDiagnostic(id, severity, message, treeIndex, spanStart, spanLength));
        }
        return builder.MoveToImmutable();
    }

    private static int ReadRemainingCount(BinaryReader reader, int minBytesPerElement)
    {
        var count = reader.ReadInt32();
        var remaining = reader.BaseStream.Length - reader.BaseStream.Position;
        if (count < 0 || (minBytesPerElement > 0 && (long)count * minBytesPerElement > remaining))
            throw new InvalidDataException("Invalid binary cache entry length.");
        return count;
    }

    private static string ReadString(BinaryReader reader)
    {
        var byteLength = ReadRemainingCount(reader, minBytesPerElement: 1);
        if (byteLength == 0)
            return string.Empty;
        if (reader.BaseStream is MemoryStream memory && memory.TryGetBuffer(out var segment))
        {
            var offset = checked((int)memory.Position);
            var text = StrictUtf8.GetString(segment.AsSpan(offset, byteLength));
            memory.Position += byteLength;
            return text;
        }
        var bytes = reader.ReadBytes(byteLength);
        if (bytes.Length != byteLength)
            throw new EndOfStreamException("Unexpected end of binary cache entry.");
        return StrictUtf8.GetString(bytes);
    }

    private static bool ReadStrictBool(BinaryReader reader) => reader.ReadByte() switch
    {
        0 => false,
        1 => true,
        _ => throw new InvalidDataException("Invalid boolean flag in binary cache entry.")
    };

    private static string? ReadNullableString(BinaryReader reader) =>
        ReadStrictBool(reader) ? ReadString(reader) : null;

    private static int? ReadNullableInt32(BinaryReader reader) =>
        ReadStrictBool(reader) ? reader.ReadInt32() : null;

    internal enum ReadStatus
    {
        Miss,
        Hit,
        Corrupt,
        Error
    }

    internal sealed record CachedDiagnostic(
        string Id,
        DiagnosticSeverity Severity,
        string Message,
        int TreeIndex,
        int SpanStart,
        int SpanLength);

    internal sealed record CachedTranspilation(
        string Source,
        string? RequestedOutputPath,
        ImmutableArray<CudaEntryPoint> EntryPoints,
        ImmutableArray<CudaSourceMapEntry> SourceMap,
        CudaModuleManifest Manifest,
        ImmutableArray<CachedDiagnostic> Diagnostics);
}
