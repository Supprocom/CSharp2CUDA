namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>Runs a whole list of cases: batched in this process, except the cases that can trap, which each get a child process.</summary>
public static class ParityRunAll
{
    public const int MaxBatch = 60;

    public static IReadOnlyList<ParityResult> Run(
        IReadOnlyList<ParityCase> cases,
        ParityOptions? options = null,
        string? childAssemblyPath = null,
        Action<ParityResult>? onResult = null)
    {
        ArgumentNullException.ThrowIfNull(cases);
        options ??= new ParityOptions();
        var byId = new Dictionary<string, ParityResult>(StringComparer.Ordinal);
        void Record(ParityResult result)
        {
            byId[result.CaseId] = result;
            onResult?.Invoke(result);
        }

        foreach (var group in cases.Where(static item => !item.CanTrap).GroupBy(static item => item.Group, StringComparer.Ordinal))
        {
            foreach (var batch in group.Chunk(MaxBatch))
            {
                foreach (var result in ParityRunner.RunBatch(batch, options))
                    Record(result);
            }
        }
        foreach (var parityCase in cases.Where(static item => item.CanTrap))
            Record(ParityChild.Run(parityCase, options, childAssemblyPath));
        return [.. cases.Select(parityCase => byId[parityCase.Id])];
    }
}
