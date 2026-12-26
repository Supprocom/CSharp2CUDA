using System.Collections.Immutable;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA;

internal static class CudaDiskCacheStore
{
    private const int PayloadSchemaVersion = 1;

    private static ReadOnlySpan<byte> Magic => "C2CCACHE\x01"u8;

    private static readonly int HeaderLength = Magic.Length + SHA256.HashSizeInBytes;

    private static readonly JsonSerializerOptions JsonOptions = new();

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

            var dto = JsonSerializer.Deserialize<DiskPayload>(payloadBytes, JsonOptions);
            if (dto is null || !TryToCachedEntry(dto, out entry))
                return ReadStatus.Corrupt;

            return ReadStatus.Hit;
        }
        catch (JsonException)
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
            var payloadBytes = JsonSerializer.SerializeToUtf8Bytes(ToDto(entry), JsonOptions);
            var buffer = new byte[checked(HeaderLength + payloadBytes.Length)];
            Magic.CopyTo(buffer);
            _ = SHA256.HashData(payloadBytes, buffer.AsSpan(Magic.Length, SHA256.HashSizeInBytes));
            payloadBytes.CopyTo(buffer.AsSpan(HeaderLength));

            using (var stream = new FileStream(
                       tempPath,
                       FileMode.CreateNew,
                       FileAccess.Write,
                       FileShare.None))
            {
                stream.Write(buffer);
                stream.Flush(flushToDisk: true);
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

    private static DiskPayload ToDto(CachedTranspilation entry)
    {
        var entryPoints = new DiskEntryPoint[entry.EntryPoints.Length];
        var index = 0;
        foreach (var item in entry.EntryPoints)
            entryPoints[index++] = new DiskEntryPoint { ManagedName = item.ManagedName, CudaName = item.CudaName };

        var sourceMap = new DiskSourceMapEntry[entry.SourceMap.Length];
        index = 0;
        foreach (var item in entry.SourceMap)
        {
            sourceMap[index++] = new DiskSourceMapEntry
            {
                SourcePath = item.SourcePath,
                SourceLine = item.SourceLine,
                GeneratedLine = item.GeneratedLine
            };
        }

        var diagnostics = new DiskDiagnostic[entry.Diagnostics.Length];
        index = 0;
        foreach (var item in entry.Diagnostics)
        {
            diagnostics[index++] = new DiskDiagnostic
            {
                Id = item.Id,
                Severity = (int)item.Severity,
                Message = item.Message,
                TreeIndex = item.TreeIndex,
                SpanStart = item.SpanStart,
                SpanLength = item.SpanLength
            };
        }

        return new DiskPayload
        {
            SchemaVersion = PayloadSchemaVersion,
            Source = entry.Source,
            RequestedOutputPath = entry.RequestedOutputPath,
            EntryPoints = entryPoints,
            SourceMap = sourceMap,
            Manifest = ToManifestDto(entry.Manifest),
            Diagnostics = diagnostics
        };
    }

    private static DiskManifest ToManifestDto(CudaModuleManifest manifest) => new()
    {
        Kernels = ToKernelsDto(manifest.Kernels),
        DeviceFunctions = ToFunctionsDto(manifest.DeviceFunctions),
        ConstantArrays = ToConstantArraysDto(manifest.ConstantArrays),
        Structs = ToStructsDto(manifest.Structs),
        Parameters = ToSpecializationsDto(manifest.Parameters)
    };

    private static DiskManifestKernel[] ToKernelsDto(ImmutableArray<CudaManifestKernel> items)
    {
        var result = new DiskManifestKernel[items.Length];
        var index = 0;
        foreach (var kernel in items)
        {
            result[index++] = new DiskManifestKernel
            {
                CudaName = kernel.CudaName,
                ManagedName = kernel.ManagedName,
                Parameters = ToParametersDto(kernel.Parameters)
            };
        }
        return result;
    }

    private static DiskManifestFunction[] ToFunctionsDto(ImmutableArray<CudaManifestFunction> items)
    {
        var result = new DiskManifestFunction[items.Length];
        var index = 0;
        foreach (var function in items)
        {
            result[index++] = new DiskManifestFunction
            {
                CudaName = function.CudaName,
                ManagedName = function.ManagedName,
                ReturnType = function.ReturnType,
                Parameters = ToParametersDto(function.Parameters),
                Kind = (int)function.Kind
            };
        }
        return result;
    }

    private static DiskManifestConstantArray[] ToConstantArraysDto(
        ImmutableArray<CudaManifestConstantArray> items)
    {
        var result = new DiskManifestConstantArray[items.Length];
        var index = 0;
        foreach (var array in items)
        {
            result[index++] = new DiskManifestConstantArray
            {
                CudaName = array.CudaName,
                ElementType = array.ElementType,
                Length = array.Length,
                Memory = (int)array.Memory
            };
        }
        return result;
    }

    private static DiskManifestStruct[] ToStructsDto(ImmutableArray<CudaManifestStruct> items)
    {
        var result = new DiskManifestStruct[items.Length];
        var index = 0;
        foreach (var structure in items)
            result[index++] = ToStructDto(structure);

        return result;
    }

    private static DiskManifestSpecialization[] ToSpecializationsDto(
        ImmutableArray<CudaManifestSpecialization> items)
    {
        var result = new DiskManifestSpecialization[items.Length];
        var index = 0;
        foreach (var parameter in items)
        {
            result[index++] = new DiskManifestSpecialization
            {
                ManagedName = parameter.ManagedName,
                CudaName = parameter.CudaName,
                CudaType = parameter.CudaType,
                Mode = (int)parameter.Mode,
                BakedValue = parameter.BakedValue,
                Length = parameter.Length,
                Memory = (int)parameter.Memory
            };
        }
        return result;
    }

    private static DiskManifestStruct ToStructDto(CudaManifestStruct structure)
    {
        var fields = new DiskManifestField[structure.Fields.Length];
        var index = 0;
        foreach (var field in structure.Fields)
        {
            fields[index++] = new DiskManifestField
            {
                Name = field.Name,
                CudaType = field.CudaType,
                Offset = field.Offset,
                ArrayLength = field.ArrayLength
            };
        }
        return new DiskManifestStruct
        {
            CudaName = structure.CudaName,
            ManagedName = structure.ManagedName,
            Size = structure.Size,
            Alignment = structure.Alignment,
            Fields = fields
        };
    }

    private static DiskManifestParameter[] ToParametersDto(ImmutableArray<CudaManifestParameter> parameters)
    {
        var result = new DiskManifestParameter[parameters.Length];
        var index = 0;
        foreach (var parameter in parameters)
            result[index++] = new DiskManifestParameter { CudaType = parameter.CudaType, Name = parameter.Name };

        return result;
    }

    private static bool TryToCachedEntry(DiskPayload dto, out CachedTranspilation entry)
    {
        entry = null!;
        if (dto.SchemaVersion != PayloadSchemaVersion ||
            dto.Source is null ||
            dto.Manifest is null ||
            dto.EntryPoints is null ||
            dto.SourceMap is null ||
            dto.Diagnostics is null)
        {
            return false;
        }

        if (!TryFromManifestDto(dto.Manifest, out var manifest) ||
            !TryFromEntryPoints(dto.EntryPoints, out var entryPoints) ||
            !TryFromSourceMap(dto.SourceMap, out var sourceMap) ||
            !TryFromDiagnostics(dto.Diagnostics, out var diagnostics))
        {
            return false;
        }

        entry = new CachedTranspilation(
            dto.Source,
            dto.RequestedOutputPath,
            entryPoints,
            sourceMap,
            manifest,
            diagnostics);
        return true;
    }

    private static bool TryFromEntryPoints(
        DiskEntryPoint[] items,
        out ImmutableArray<CudaEntryPoint> result)
    {
        var builder = ImmutableArray.CreateBuilder<CudaEntryPoint>(items.Length);
        foreach (var item in items)
        {
            if (item is null || item.ManagedName is null || item.CudaName is null)
            {
                result = [];
                return false;
            }
            builder.Add(new CudaEntryPoint(item.ManagedName, item.CudaName));
        }
        result = builder.MoveToImmutable();
        return true;
    }

    private static bool TryFromSourceMap(
        DiskSourceMapEntry[] items,
        out ImmutableArray<CudaSourceMapEntry> result)
    {
        var builder = ImmutableArray.CreateBuilder<CudaSourceMapEntry>(items.Length);
        foreach (var item in items)
        {
            if (item is null || item.SourcePath is null)
            {
                result = [];
                return false;
            }
            builder.Add(new CudaSourceMapEntry(item.SourcePath, item.SourceLine, item.GeneratedLine));
        }
        result = builder.MoveToImmutable();
        return true;
    }

    private static bool TryFromDiagnostics(
        DiskDiagnostic[] items,
        out ImmutableArray<CachedDiagnostic> result)
    {
        var builder = ImmutableArray.CreateBuilder<CachedDiagnostic>(items.Length);
        foreach (var item in items)
        {
            if (item is null ||
                item.Id is null ||
                item.Message is null ||
                !Enum.IsDefined((DiagnosticSeverity)item.Severity) ||
                item.TreeIndex < -1 ||
                item.SpanStart < 0 ||
                item.SpanLength < 0)
            {
                result = [];
                return false;
            }
            builder.Add(new CachedDiagnostic(
                item.Id,
                (DiagnosticSeverity)item.Severity,
                item.Message,
                item.TreeIndex,
                item.SpanStart,
                item.SpanLength));
        }
        result = builder.MoveToImmutable();
        return true;
    }

    private static bool TryFromManifestDto(DiskManifest dto, out CudaModuleManifest manifest)
    {
        manifest = CudaModuleManifest.Empty;
        if (dto.Kernels is null ||
            dto.DeviceFunctions is null ||
            dto.ConstantArrays is null ||
            dto.Structs is null ||
            dto.Parameters is null)
        {
            return false;
        }

        if (!TryFromKernels(dto.Kernels, out var kernels) ||
            !TryFromFunctions(dto.DeviceFunctions, out var functions) ||
            !TryFromConstantArrays(dto.ConstantArrays, out var constantArrays) ||
            !TryFromStructs(dto.Structs, out var structs) ||
            !TryFromSpecializations(dto.Parameters, out var parameters))
        {
            return false;
        }

        manifest = new CudaModuleManifest(kernels, functions, constantArrays, structs, parameters);
        return true;
    }

    private static bool TryFromKernels(
        DiskManifestKernel[] items,
        out ImmutableArray<CudaManifestKernel> result)
    {
        var builder = ImmutableArray.CreateBuilder<CudaManifestKernel>(items.Length);
        foreach (var item in items)
        {
            if (item is null ||
                item.CudaName is null ||
                item.ManagedName is null ||
                !TryFromParameters(item.Parameters, out var parameters))
            {
                result = [];
                return false;
            }
            builder.Add(new CudaManifestKernel(item.CudaName, item.ManagedName, parameters));
        }
        result = builder.MoveToImmutable();
        return true;
    }

    private static bool TryFromFunctions(
        DiskManifestFunction[] items,
        out ImmutableArray<CudaManifestFunction> result)
    {
        var builder = ImmutableArray.CreateBuilder<CudaManifestFunction>(items.Length);
        foreach (var item in items)
        {
            if (item is null ||
                item.CudaName is null ||
                item.ManagedName is null ||
                !Enum.IsDefined((CudaManifestFunctionKind)item.Kind) ||
                !TryFromParameters(item.Parameters, out var parameters))
            {
                result = [];
                return false;
            }
            builder.Add(new CudaManifestFunction(
                item.CudaName,
                item.ManagedName,
                item.ReturnType,
                parameters,
                (CudaManifestFunctionKind)item.Kind));
        }
        result = builder.MoveToImmutable();
        return true;
    }

    private static bool TryFromConstantArrays(
        DiskManifestConstantArray[] items,
        out ImmutableArray<CudaManifestConstantArray> result)
    {
        var builder = ImmutableArray.CreateBuilder<CudaManifestConstantArray>(items.Length);
        foreach (var item in items)
        {
            if (item is null ||
                item.CudaName is null ||
                item.ElementType is null ||
                !Enum.IsDefined((CudaMemory)item.Memory))
            {
                result = [];
                return false;
            }
            builder.Add(new CudaManifestConstantArray(
                item.CudaName,
                item.ElementType,
                item.Length,
                (CudaMemory)item.Memory));
        }
        result = builder.MoveToImmutable();
        return true;
    }

    private static bool TryFromStructs(
        DiskManifestStruct[] items,
        out ImmutableArray<CudaManifestStruct> result)
    {
        var builder = ImmutableArray.CreateBuilder<CudaManifestStruct>(items.Length);
        foreach (var item in items)
        {
            if (item is null ||
                item.CudaName is null ||
                item.ManagedName is null ||
                item.Fields is null ||
                !TryFromFields(item.Fields, out var fields))
            {
                result = [];
                return false;
            }
            builder.Add(new CudaManifestStruct(
                item.CudaName,
                item.ManagedName,
                item.Size,
                item.Alignment,
                fields));
        }
        result = builder.MoveToImmutable();
        return true;
    }

    private static bool TryFromFields(
        DiskManifestField[] items,
        out ImmutableArray<CudaManifestField> result)
    {
        var builder = ImmutableArray.CreateBuilder<CudaManifestField>(items.Length);
        foreach (var item in items)
        {
            if (item is null || item.Name is null || item.CudaType is null)
            {
                result = [];
                return false;
            }
            builder.Add(new CudaManifestField(item.Name, item.CudaType, item.Offset, item.ArrayLength));
        }
        result = builder.MoveToImmutable();
        return true;
    }

    private static bool TryFromSpecializations(
        DiskManifestSpecialization[] items,
        out ImmutableArray<CudaManifestSpecialization> result)
    {
        var builder = ImmutableArray.CreateBuilder<CudaManifestSpecialization>(items.Length);
        foreach (var item in items)
        {
            if (item is null ||
                item.ManagedName is null ||
                item.CudaName is null ||
                item.CudaType is null ||
                !Enum.IsDefined((CudaParameterMode)item.Mode) ||
                !Enum.IsDefined((CudaMemory)item.Memory))
            {
                result = [];
                return false;
            }
            builder.Add(new CudaManifestSpecialization(
                item.ManagedName,
                item.CudaName,
                item.CudaType,
                (CudaParameterMode)item.Mode,
                item.BakedValue,
                item.Length,
                (CudaMemory)item.Memory));
        }
        result = builder.MoveToImmutable();
        return true;
    }

    private static bool TryFromParameters(
        DiskManifestParameter[]? items,
        out ImmutableArray<CudaManifestParameter> result)
    {
        if (items is null)
        {
            result = [];
            return false;
        }
        var builder = ImmutableArray.CreateBuilder<CudaManifestParameter>(items.Length);
        foreach (var item in items)
        {
            if (item is null || item.CudaType is null || item.Name is null)
            {
                result = [];
                return false;
            }
            builder.Add(new CudaManifestParameter(item.CudaType, item.Name));
        }
        result = builder.MoveToImmutable();
        return true;
    }

    private sealed class DiskPayload
    {
        public int SchemaVersion { get; set; }
        public string? Source { get; set; }
        public string? RequestedOutputPath { get; set; }
        public DiskEntryPoint[]? EntryPoints { get; set; }
        public DiskSourceMapEntry[]? SourceMap { get; set; }
        public DiskManifest? Manifest { get; set; }
        public DiskDiagnostic[]? Diagnostics { get; set; }
    }

    private sealed class DiskEntryPoint
    {
        public string? ManagedName { get; set; }
        public string? CudaName { get; set; }
    }

    private sealed class DiskSourceMapEntry
    {
        public string? SourcePath { get; set; }
        public int SourceLine { get; set; }
        public int GeneratedLine { get; set; }
    }

    private sealed class DiskDiagnostic
    {
        public string? Id { get; set; }
        public int Severity { get; set; }
        public string? Message { get; set; }
        public int TreeIndex { get; set; }
        public int SpanStart { get; set; }
        public int SpanLength { get; set; }
    }

    private sealed class DiskManifest
    {
        public DiskManifestKernel[]? Kernels { get; set; }
        public DiskManifestFunction[]? DeviceFunctions { get; set; }
        public DiskManifestConstantArray[]? ConstantArrays { get; set; }
        public DiskManifestStruct[]? Structs { get; set; }
        public DiskManifestSpecialization[]? Parameters { get; set; }
    }

    private sealed class DiskManifestParameter
    {
        public string? CudaType { get; set; }
        public string? Name { get; set; }
    }

    private sealed class DiskManifestKernel
    {
        public string? CudaName { get; set; }
        public string? ManagedName { get; set; }
        public DiskManifestParameter[]? Parameters { get; set; }
    }

    private sealed class DiskManifestFunction
    {
        public string? CudaName { get; set; }
        public string? ManagedName { get; set; }
        public string? ReturnType { get; set; }
        public DiskManifestParameter[]? Parameters { get; set; }
        public int Kind { get; set; }
    }

    private sealed class DiskManifestConstantArray
    {
        public string? CudaName { get; set; }
        public string? ElementType { get; set; }
        public int Length { get; set; }
        public int Memory { get; set; }
    }

    private sealed class DiskManifestField
    {
        public string? Name { get; set; }
        public string? CudaType { get; set; }
        public int? Offset { get; set; }
        public int ArrayLength { get; set; }
    }

    private sealed class DiskManifestStruct
    {
        public string? CudaName { get; set; }
        public string? ManagedName { get; set; }
        public int? Size { get; set; }
        public int? Alignment { get; set; }
        public DiskManifestField[]? Fields { get; set; }
    }

    private sealed class DiskManifestSpecialization
    {
        public string? ManagedName { get; set; }
        public string? CudaName { get; set; }
        public string? CudaType { get; set; }
        public int Mode { get; set; }
        public string? BakedValue { get; set; }
        public int? Length { get; set; }
        public int Memory { get; set; }
    }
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
