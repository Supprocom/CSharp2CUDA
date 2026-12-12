using Supprocom.CSharp2CUDA;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>The C# sources of a batch: each case's own file plus the generated wrapper.</summary>
public static class ParitySources
{
    public static IReadOnlyList<CudaSourceText> Build(IReadOnlyList<ParityCase> cases)
    {
        ArgumentNullException.ThrowIfNull(cases);
        var sources = new List<CudaSourceText>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var parityCase in cases)
        {
            // Cases may share a class (several methods of one source file); each source is added once.
            if (seen.Add(parityCase.ClassName))
                sources.Add(new CudaSourceText(parityCase.ClassName + ".cs", parityCase.Source));
        }
        sources.Add(new CudaSourceText(ParityWrapper.SourcePath, ParityWrapper.Generate(cases)));
        return sources;
    }
}
