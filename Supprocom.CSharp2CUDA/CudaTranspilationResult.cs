using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA;

public sealed class CudaTranspilationResult
{
    internal CudaTranspilationResult(
        string source,
        ImmutableArray<Diagnostic> diagnostics,
        string? requestedOutputPath = null,
        ImmutableArray<CudaEntryPoint> entryPoints = default,
        ImmutableArray<CudaSourceMapEntry> sourceMap = default,
        CudaModuleManifest? manifest = null)
    {
        Source = source;
        Diagnostics = diagnostics;
        RequestedOutputPath = requestedOutputPath;
        EntryPoints = entryPoints.IsDefault ? [] : entryPoints;
        SourceMap = sourceMap.IsDefault ? [] : sourceMap;
        SourceSha256 = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(source)));
        Manifest = manifest ?? CudaModuleManifest.Empty;
    }

    public string Source { get; }
    public string SourceSha256 { get; }
    public CudaModuleManifest Manifest { get; }
    public ImmutableArray<Diagnostic> Diagnostics { get; }
    public ImmutableArray<CudaEntryPoint> EntryPoints { get; }
    public ImmutableArray<CudaSourceMapEntry> SourceMap { get; }
    internal string? RequestedOutputPath { get; }
    public bool Succeeded => Diagnostics.All(static diagnostic =>
        diagnostic.Severity != DiagnosticSeverity.Error);
}
