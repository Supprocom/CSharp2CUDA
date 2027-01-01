using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Supprocom.CSharp2CUDA.Compilation;

/// <summary>
/// The C# compiler's one reading of a compilation: its visible diagnostics, and the semantic models that hold every
/// method body the compiler bound for them.
/// </summary>
internal sealed class CudaCompilationAnalysis
{
    private CudaSymbolCatalog? catalog;

    private CudaCompilationAnalysis(CSharpCompilation compilation, ImmutableArray<Diagnostic> visibleCompilerDiagnostics, int boundBodies)
    {
        Compilation = compilation;
        VisibleCompilerDiagnostics = visibleCompilerDiagnostics;
        BoundBodies = boundBodies;
    }

    /// <summary>The compilation as the compiler read it. Its semantic models hold the bound bodies.</summary>
    public CSharpCompilation Compilation { get; }

    public CudaSymbolCatalog Catalog => Volatile.Read(ref catalog) ?? InitializeCatalog();

    public ImmutableArray<Diagnostic> VisibleCompilerDiagnostics { get; }

    public bool HasCompilerErrors =>
        VisibleCompilerDiagnostics.Any(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error);

    /// <summary>How many bound bodies the compiler handed over to the semantic models.</summary>
    public int BoundBodies { get; }

    /// <summary>
    /// Lets the compiler read the whole compilation once, in its own single pass, and keeps every body it bound.
    /// The diagnostics are what <see cref="CSharpCompilation.GetDiagnostics(CancellationToken)"/> reports, without the hidden ones.
    /// </summary>
    public static CudaCompilationAnalysis Read(CSharpCompilation compilation)
    {
        var read = CompilerEventQueue.Attach(compilation, out var keepBoundBodies);
        var visible = read.GetDiagnostics().RemoveAll(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Hidden);
        return new CudaCompilationAnalysis(read, visible, keepBoundBodies());
    }

    /// <summary>The model of the tree that holds its bound bodies: the compilation's model cache gives the same one each time.</summary>
    public SemanticModel GetSemanticModel(SyntaxTree tree) => Compilation.GetSemanticModel(tree, ignoreAccessibility: false);

    private CudaSymbolCatalog InitializeCatalog()
    {
        var created = new CudaSymbolCatalog(Compilation);
        return Interlocked.CompareExchange(ref catalog, created, null) ?? created;
    }
}
