using System.Collections.Immutable;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA;

public sealed class CudaTranspilationResult
{
    internal CudaTranspilationResult(
        string source,
        ImmutableArray<Diagnostic> diagnostics,
        string? requestedOutputPath = null,
        ImmutableArray<CudaEntryPoint> entryPoints = default)
    {
        Source = source;
        Diagnostics = diagnostics;
        RequestedOutputPath = requestedOutputPath;
        EntryPoints = entryPoints.IsDefault ? [] : entryPoints;
    }

    internal CudaTranspilationResult(
        string source,
        ImmutableArray<Diagnostic> diagnostics,
        ImmutableArray<CudaEntryPoint> entryPoints,
        string? requestedOutputPath = null)
        : this(source, diagnostics, requestedOutputPath, entryPoints)
    {
    }

    public string Source { get; }
    public ImmutableArray<Diagnostic> Diagnostics { get; }
    public ImmutableArray<CudaEntryPoint> EntryPoints { get; }
    internal string? RequestedOutputPath { get; }
    public bool Succeeded => Diagnostics.All(static diagnostic =>
        diagnostic.Severity != DiagnosticSeverity.Error);
}
