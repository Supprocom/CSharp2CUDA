using System.Collections.Immutable;
using System.Globalization;
using Supprocom.CSharp2CUDA.Runtime;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>
/// Runs parity cases: the device function on the CPU (compiled by Roslyn, called by reflection) and on the GPU (wrapper kernel,
/// translated, compiled by NVRTC), over the same inputs, comparing the result bits.
/// </summary>
public static class ParityRunner
{
    private const int MaxReportedMismatches = 20;
    private const int MaxReportedNaNDifferences = 5;

    /// <summary>Runs one case.</summary>
    public static ParityResult Run(ParityCase parityCase, ParityInputs inputs, ParityOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(parityCase);
        ArgumentNullException.ThrowIfNull(inputs);
        return RunBatch([parityCase], [inputs], options)[0];
    }

    /// <summary>Runs one case with inputs generated from the options (count and seed).</summary>
    public static ParityResult Run(ParityCase parityCase, ParityOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(parityCase);
        return Run(parityCase, ParityInputs.Create(parityCase, options), options);
    }

    /// <summary>Runs the cases in one translation and one device module, one kernel per case.</summary>
    public static IReadOnlyList<ParityResult> RunBatch(IReadOnlyList<ParityCase> cases, ParityOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(cases);
        options ??= new ParityOptions();
        return RunBatch(cases, [.. cases.Select(parityCase => ParityInputs.Create(parityCase, options))], options);
    }

    public static IReadOnlyList<ParityResult> RunBatch(
        IReadOnlyList<ParityCase> cases,
        IReadOnlyList<ParityInputs> inputs,
        ParityOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(cases);
        ArgumentNullException.ThrowIfNull(inputs);
        options ??= new ParityOptions();
        if (cases.Count != inputs.Count)
            throw new ArgumentException("There must be one input list per case.", nameof(inputs));
        for (var index = 0; index < cases.Count; index++)
            RequireMatchingInputs(cases[index], inputs[index]);

        var sources = ParitySources.Build(cases);
        var transpiled = CudaTranspiler.TranspileSources(sources, options: CreateTranspilationOptions(options));
        if (!transpiled.Succeeded)
            return Failures(cases, inputs, "translation failed: " + FormatDiagnostics(transpiled), null, options);

        using var cpu = ParityCpuModule.Compile(sources, out var cpuError);
        if (cpu is null)
            return Failures(cases, inputs, "the CPU build failed: " + cpuError, null, options);

        try
        {
            using var gpu = new ParityGpu();
            return RunOnDevice(cases, inputs, options, transpiled.Source, cpu, gpu);
        }
        catch (CudaCompileException exception)
        {
            return Failures(cases, inputs, "NVRTC failed: " + exception.Message, null, options);
        }
        catch (Exception exception) when (exception is CudaDriverException or CudaLibraryNotFoundException)
        {
            return Failures(cases, inputs, "the CUDA device is not available: " + exception.Message, null, options);
        }
    }

    /// <summary>
    /// Runs only the CPU side and reports the input digests. The device side is left out, so it works without a GPU; it proves the
    /// CPU side was called with exactly the generated input list.
    /// </summary>
    public static ParityResult RunCpuOnly(ParityCase parityCase, ParityInputs inputs)
    {
        ArgumentNullException.ThrowIfNull(parityCase);
        ArgumentNullException.ThrowIfNull(inputs);
        RequireMatchingInputs(parityCase, inputs);
        using var cpu = ParityCpuModule.Compile(ParitySources.Build([parityCase]), out var error);
        if (cpu is null)
            throw new InvalidOperationException("The CPU build failed: " + error);
        var run = cpu.Evaluate(parityCase, inputs);
        return NewResult(parityCase, inputs, "cpu-only", null) with
        {
            Compared = inputs.Count - run.ThrewCount,
            Mismatches = 0,
            BothNaNPayloadDiffers = 0,
            CpuThrew = run.ThrewCount,
            CpuThrewType = run.ThrewType,
            CpuInputSha256 = ParityCpuModule.DigestOfCalls(parityCase, run),
        };
    }

    internal static CudaTranspilationOptions CreateTranspilationOptions(ParityOptions options) =>
        new() { RequireExactMathOptions = options.RequireExactMathOptions };

    private static List<ParityResult> RunOnDevice(
        IReadOnlyList<ParityCase> cases,
        IReadOnlyList<ParityInputs> inputs,
        ParityOptions options,
        string cudaSource,
        ParityCpuModule cpu,
        ParityGpu gpu)
    {
        var results = new List<ParityResult>();
        CudaModule module;
        try
        {
            module = gpu.Compile(options.CudaSourceTransform?.Invoke(cudaSource) ?? cudaSource, options);
        }
        catch (CudaCompileException exception)
        {
            return Failures(cases, inputs, "NVRTC failed: " + exception.Message, gpu.DeviceName, options);
        }
        try
        {
            for (var index = 0; index < cases.Count; index++)
                results.Add(RunCase(cases[index], inputs[index], ParityWrapper.KernelName(index), options, cpu, gpu, module));
        }
        finally
        {
            try
            {
                module.Dispose();
            }
            catch (CudaDriverException)
            {
                // A device trap leaves a sticky error that surfaces when the module is unloaded; the results are recorded.
            }
        }
        return results;
    }

    private static ParityResult RunCase(
        ParityCase parityCase,
        ParityInputs inputs,
        string kernel,
        ParityOptions options,
        ParityCpuModule cpu,
        ParityGpu gpu,
        CudaModule module)
    {
        var baseline = NewResult(parityCase, inputs, gpu.DeviceName, options);
        ParityCpuRun cpuRun;
        try
        {
            cpuRun = cpu.Evaluate(parityCase, inputs);
        }
        catch (Exception exception) when (exception is not OutOfMemoryException)
        {
            return baseline with { Error = "the CPU side failed: " + exception.Message };
        }

        var safe = cpuRun.SafeIndices();
        var columns = inputs.SelectColumns(safe);
        ParityResult result;
        try
        {
            var (gpuResults, gpuSha) = gpu.Run(module, kernel, parityCase, columns, safe.Count);
            result = Compare(parityCase, baseline, inputs, safe, cpuRun, gpuResults) with
            {
                CpuInputSha256 = ParityCpuModule.DigestOfCalls(parityCase, cpuRun),
                GpuInputSha256 = gpuSha,
            };
        }
        catch (CudaDriverException exception)
        {
            return baseline with
            {
                Error = "the device failed on the inputs the CPU accepts: " + exception.Message,
                Trapped = true,
                TrapDetail = exception.Message,
                CpuThrew = cpuRun.ThrewCount,
                CpuThrewType = cpuRun.ThrewType,
            };
        }

        result = result with { CpuThrew = cpuRun.ThrewCount, CpuThrewType = cpuRun.ThrewType };
        if (options.ProbeTraps && cpuRun.ThrewCount > 0)
            result = ProbeTrap(parityCase, inputs, kernel, gpu, module, result);
        return result;
    }

    private static ParityResult ProbeTrap(
        ParityCase parityCase,
        ParityInputs inputs,
        string kernel,
        ParityGpu gpu,
        CudaModule module,
        ParityResult result)
    {
        try
        {
            var all = Enumerable.Range(0, inputs.Count).ToList();
            _ = gpu.Run(module, kernel, parityCase, inputs.SelectColumns(all), inputs.Count);
            return result with { Trapped = false };
        }
        catch (CudaDriverException exception)
        {
            return result with { Trapped = true, TrapDetail = exception.Message };
        }
    }

    internal static ParityResult Compare(
        ParityCase parityCase,
        ParityResult baseline,
        ParityInputs inputs,
        List<int> safe,
        ParityCpuRun cpuRun,
        ulong[] gpuResults)
    {
        var mismatches = 0;
        var nanDifferences = 0;
        ulong? maxUlp = null;
        var first = ImmutableArray.CreateBuilder<ParityMismatch>();
        var firstNaN = ImmutableArray.CreateBuilder<ParityMismatch>();
        for (var position = 0; position < safe.Count; position++)
        {
            var index = safe[position];
            var cpuBits = cpuRun.Results[index];
            var gpuBits = gpuResults[position];
            if (cpuBits == gpuBits)
                continue;
            var bothNaN = ParityTypes.IsNaN(parityCase.Return, cpuBits) && ParityTypes.IsNaN(parityCase.Return, gpuBits);
            var ulp = ParityTypes.UlpDistance(parityCase.Return, cpuBits, gpuBits);
            if (bothNaN)
            {
                nanDifferences++;
                if (firstNaN.Count < MaxReportedNaNDifferences)
                    firstNaN.Add(Describe(parityCase, inputs, index, cpuBits, gpuBits, ulp));
                continue;
            }
            mismatches++;
            if (ulp is not null && (maxUlp is null || ulp > maxUlp))
                maxUlp = ulp;
            if (first.Count < MaxReportedMismatches)
                first.Add(Describe(parityCase, inputs, index, cpuBits, gpuBits, ulp));
        }
        return baseline with
        {
            Compared = safe.Count,
            Mismatches = mismatches,
            BothNaNPayloadDiffers = nanDifferences,
            MaxUlp = maxUlp,
            FirstMismatches = first.ToImmutable(),
            FirstNaNPayloadDifferences = firstNaN.ToImmutable(),
        };
    }

    private static ParityMismatch Describe(ParityCase parityCase, ParityInputs inputs, int index, ulong cpuBits, ulong gpuBits, ulong? ulp)
    {
        var bits = ImmutableArray.CreateBuilder<ulong>();
        var text = ImmutableArray.CreateBuilder<string>();
        for (var parameter = 0; parameter < parityCase.Parameters.Length; parameter++)
        {
            var value = inputs.Bits(parameter, index);
            bits.Add(value);
            text.Add(ParityTypes.Describe(parityCase.Parameters[parameter], value));
        }
        return new ParityMismatch(
            bits.ToImmutable(),
            text.ToImmutable(),
            cpuBits,
            gpuBits,
            ParityTypes.Describe(parityCase.Return, cpuBits),
            ParityTypes.Describe(parityCase.Return, gpuBits),
            ulp);
    }

    private static ParityResult NewResult(ParityCase parityCase, ParityInputs inputs, string? device, ParityOptions? options) => new()
    {
        CaseId = parityCase.Id,
        Category = parityCase.Category,
        Signature = parityCase.Signature,
        Inputs = inputs.Count,
        Compared = 0,
        Mismatches = 0,
        BothNaNPayloadDiffers = 0,
        InputSha256 = inputs.Sha256,
        Device = device,
        MathMode = options is null ? null : DescribeMath(options),
    };

    private static string DescribeMath(ParityOptions options) =>
        options.ExtraCompilerOptions.IsDefaultOrEmpty
            ? options.MathMode.ToString()
            : options.MathMode + " " + string.Join(' ', options.ExtraCompilerOptions);

    private static List<ParityResult> Failures(
        IReadOnlyList<ParityCase> cases,
        IReadOnlyList<ParityInputs> inputs,
        string error,
        string? device,
        ParityOptions options)
    {
        var results = new List<ParityResult>();
        for (var index = 0; index < cases.Count; index++)
            results.Add(NewResult(cases[index], inputs[index], device, options) with { Error = error });
        return results;
    }

    private static string FormatDiagnostics(CudaTranspilationResult result) =>
        string.Join(
            Environment.NewLine,
            result.Diagnostics
                .Where(static diagnostic => diagnostic.Severity >= Microsoft.CodeAnalysis.DiagnosticSeverity.Warning)
                .Select(static diagnostic => diagnostic.ToString()));

    private static void RequireMatchingInputs(ParityCase parityCase, ParityInputs inputs)
    {
        if (!parityCase.Parameters.SequenceEqual(inputs.Types))
        {
            throw new ArgumentException(
                string.Create(CultureInfo.InvariantCulture, $"The inputs do not match the parameters of case {parityCase.Id}."),
                nameof(inputs));
        }
    }
}
