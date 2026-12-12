using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using Supprocom.CSharp2CUDA.Runtime;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>
/// Runs chunk 2 cases: arrays, spans, structs and enums. Compares the return value and the final contents of every mutable array,
/// field by field (padding bytes are never compared), bit for bit.
/// </summary>
public static class ShapeRunner
{
    private const int MaxReported = 20;

    public static ParityResult Run(ShapeCase shapeCase, ParityOptions? options = null) => RunBatch([shapeCase], options)[0];

    public static IReadOnlyList<ParityResult> RunBatch(IReadOnlyList<ShapeCase> cases, ParityOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(cases);
        options ??= new ParityOptions();
        var inputs = cases.Select(item => ShapeInputs.Create(item, options)).ToArray();
        var gpuSources = GpuSources(cases);
        var transpiled = CudaTranspiler.TranspileSources(gpuSources, options: ParityRunner.CreateTranspilationOptions(options));
        if (!transpiled.Succeeded)
            return Failures(cases, inputs, "translation failed: " + FormatDiagnostics(transpiled), null, options);
        using var cpu = ParityCpuModule.Compile(CpuSources(cases), out var cpuError);
        if (cpu is null)
            return Failures(cases, inputs, "the CPU build failed: " + cpuError, null, options);
        var layouts = CheckLayouts(cases, transpiled.Manifest, cpu, out var layoutProblems);
        if (layoutProblems.Count > 0)
            return Failures(cases, inputs, "struct layout mismatch: " + string.Join(" ", layoutProblems), null, options);
        try
        {
            using var gpu = new ParityGpu();
            return RunOnDevice(cases, inputs, options, transpiled.Source, cpu, gpu, layouts);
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

    /// <summary>Runs the CPU side only and reports the digests; needs no GPU.</summary>
    public static ParityResult RunCpuOnly(ShapeCase shapeCase)
    {
        ArgumentNullException.ThrowIfNull(shapeCase);
        var inputs = ShapeInputs.Create(shapeCase, new ParityOptions { Count = 200 });
        using var cpu = ParityCpuModule.Compile(CpuSources([shapeCase]), out var error);
        if (cpu is null)
            throw new InvalidOperationException("The CPU build failed: " + error);
        var run = ShapeCpu.Run(cpu, shapeCase, 0, inputs);
        var safe = Enumerable.Range(0, inputs.Count).Where(row => run.Outputs[row] is not null).ToArray();
        return NewResult(shapeCase, inputs, "cpu-only", null) with
        {
            Compared = safe.Length,
            CpuThrew = run.ThrewCount,
            CpuThrewType = run.ThrewType,
            CpuInputSha256 = ShapeInputs.Digest(shapeCase, [.. safe.Select(row => run.Called[row])]),
        };
    }

    /// <summary>Translates the cases and returns what the translator says about their structs (no device needed).</summary>
    public static CudaTranspilationResult Transpile(IReadOnlyList<ShapeCase> cases, ParityOptions? options = null) =>
        CudaTranspiler.TranspileSources(GpuSources(cases), options: ParityRunner.CreateTranspilationOptions(options ?? new ParityOptions()));

    /// <summary>Checks every struct the cases use against the CPU layout. Returns the disagreements (empty when all agree).</summary>
    public static IReadOnlyList<string> CheckStructLayouts(IReadOnlyList<ShapeCase> cases)
    {
        var transpiled = Transpile(cases);
        using var cpu = ParityCpuModule.Compile(CpuSources(cases), out var error);
        if (cpu is null)
            throw new InvalidOperationException("The CPU build failed: " + error);
        _ = CheckLayouts(cases, transpiled.Manifest, cpu, out var problems);
        return problems;
    }

    internal static IReadOnlyList<CudaSourceText> GpuSources(IReadOnlyList<ShapeCase> cases)
    {
        var sources = new List<CudaSourceText>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var source in cases.SelectMany(static item => item.Sources))
        {
            if (seen.Add(source.Path))
                sources.Add(source);
        }
        sources.Add(new CudaSourceText(ShapeWrapper.SourcePath, ShapeWrapper.Generate(cases)));
        return sources;
    }

    internal static IReadOnlyList<CudaSourceText> CpuSources(IReadOnlyList<ShapeCase> cases)
    {
        var sources = GpuSources(cases).Where(static source => !string.Equals(source.Path, ShapeWrapper.SourcePath, StringComparison.Ordinal)).ToList();
        sources.Add(new CudaSourceText("Shims.cs", ShapeWrapper.GenerateShims(cases)));
        return sources;
    }

    private static Dictionary<string, ShapeLayout> CheckLayouts(
        IReadOnlyList<ShapeCase> cases,
        CudaModuleManifest manifest,
        ParityCpuModule cpu,
        out List<string> problems)
    {
        problems = [];
        var layouts = new Dictionary<string, ShapeLayout>(StringComparer.Ordinal);
        var shapes = cases.SelectMany(static item => item.Parameters.Append(item.Return!).Where(static parameter => parameter is not null))
            .Where(static parameter => parameter.Kind == ShapeKind.Struct)
            .Select(static parameter => parameter.Struct!)
            .DistinctBy(static shape => shape.Name, StringComparer.Ordinal);
        foreach (var shape in shapes)
        {
            var (layout, found) = ShapeLayout.Check(shape, manifest, cpu.GetType(shape.Name));
            problems.AddRange(found);
            if (layout is not null)
                layouts[shape.Name] = layout;
        }
        return layouts;
    }

    private static List<ParityResult> RunOnDevice(
        IReadOnlyList<ShapeCase> cases,
        ShapeInputs[] inputs,
        ParityOptions options,
        string cudaSource,
        ParityCpuModule cpu,
        ParityGpu gpu,
        Dictionary<string, ShapeLayout> layouts)
    {
        CudaModule module;
        try
        {
            module = gpu.Compile(options.CudaSourceTransform?.Invoke(cudaSource) ?? cudaSource, options);
        }
        catch (CudaCompileException exception)
        {
            return Failures(cases, inputs, "NVRTC failed: " + exception.Message, gpu.DeviceName, options);
        }
        var results = new List<ParityResult>();
        try
        {
            for (var index = 0; index < cases.Count; index++)
                results.Add(RunCase(cases[index], index, inputs[index], options, cpu, gpu, module, layouts));
        }
        finally
        {
            try
            {
                module.Dispose();
            }
            catch (CudaDriverException)
            {
                // A device fault leaves a sticky error that surfaces when the module is unloaded; the results are recorded.
            }
        }
        return results;
    }

    private static ParityResult RunCase(
        ShapeCase shapeCase,
        int index,
        ShapeInputs inputs,
        ParityOptions options,
        ParityCpuModule cpu,
        ParityGpu gpu,
        CudaModule module,
        Dictionary<string, ShapeLayout> layouts)
    {
        var baseline = NewResult(shapeCase, inputs, gpu.DeviceName, options);
        ShapeCpuRun cpuRun;
        try
        {
            cpuRun = ShapeCpu.Run(cpu, shapeCase, index, inputs);
        }
        catch (Exception exception) when (exception is not OutOfMemoryException)
        {
            return baseline with { Error = "the CPU side failed: " + exception.Message };
        }
        var safe = Enumerable.Range(0, inputs.Count).Where(row => cpuRun.Outputs[row] is not null).ToArray();
        var safeRows = safe.Select(row => inputs.Rows[row]).ToArray();
        try
        {
            var (gpuOutputs, gpuSha) = ShapeGpu.Run(gpu, module, ShapeWrapper.KernelName(index), shapeCase, safeRows, layouts);
            var result = Compare(shapeCase, baseline, inputs, safe, cpuRun, gpuOutputs);
            return result with
            {
                CpuThrew = cpuRun.ThrewCount,
                CpuThrewType = cpuRun.ThrewType,
                CpuInputSha256 = ShapeInputs.Digest(shapeCase, [.. safe.Select(row => cpuRun.Called[row])]),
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
    }

    internal static ParityResult Compare(
        ShapeCase shapeCase,
        ParityResult baseline,
        ShapeInputs inputs,
        int[] safe,
        ShapeCpuRun cpuRun,
        ulong[][] gpuOutputs)
    {
        var mismatches = 0;
        var nanDifferences = 0;
        ulong? maxUlp = null;
        var first = ImmutableArray.CreateBuilder<ParityMismatch>();
        var firstNaN = ImmutableArray.CreateBuilder<ParityMismatch>();
        for (var position = 0; position < safe.Length; position++)
        {
            var row = safe[position];
            var cpuBits = cpuRun.Outputs[row]!;
            var gpuBits = gpuOutputs[position];
            var types = OutputTypes(shapeCase, inputs.Rows[row]);
            var firstDifference = -1;
            var valueDifference = false;
            for (var index = 0; index < cpuBits.Length; index++)
            {
                if (cpuBits[index] == gpuBits[index])
                    continue;
                firstDifference = firstDifference < 0 ? index : firstDifference;
                var bothNaN = ParityTypes.IsNaN(types[index], cpuBits[index]) && ParityTypes.IsNaN(types[index], gpuBits[index]);
                if (!bothNaN)
                {
                    valueDifference = true;
                    var ulp = ParityTypes.UlpDistance(types[index], cpuBits[index], gpuBits[index]);
                    if (ulp is not null && (maxUlp is null || ulp > maxUlp))
                        maxUlp = ulp;
                }
            }
            if (firstDifference < 0)
                continue;
            var entry = Describe(shapeCase, inputs.Rows[row], types, cpuBits, gpuBits, firstDifference);
            if (valueDifference)
            {
                mismatches++;
                if (first.Count < MaxReported)
                    first.Add(entry);
            }
            else
            {
                nanDifferences++;
                if (firstNaN.Count < 5)
                    firstNaN.Add(entry);
            }
        }
        return baseline with
        {
            Compared = safe.Length,
            Mismatches = mismatches,
            BothNaNPayloadDiffers = nanDifferences,
            MaxUlp = maxUlp,
            FirstMismatches = first.ToImmutable(),
            FirstNaNPayloadDifferences = firstNaN.ToImmutable(),
        };
    }

    /// <summary>The type of each value in a row's output: the return components, then each mutable array's elements.</summary>
    internal static ParityType[] OutputTypes(ShapeCase shapeCase, ulong[][] row)
    {
        var types = new List<ParityType>();
        if (shapeCase.Return is not null)
            types.AddRange(ShapeInputs.ElementTypes(shapeCase.Return, 1));
        for (var position = 0; position < shapeCase.Parameters.Length; position++)
        {
            if (shapeCase.Parameters[position].IsMutableArray)
                types.AddRange(ShapeInputs.ElementTypes(shapeCase.Parameters[position], row[position].Length));
        }
        return [.. types];
    }

    private static ParityMismatch Describe(ShapeCase shapeCase, ulong[][] row, ParityType[] types, ulong[] cpuBits, ulong[] gpuBits, int index) => new(
        [.. row.SelectMany(static values => values)],
        [.. shapeCase.Parameters.Select((parameter, position) => FormatValues(ShapeInputs.ElementTypes(parameter, row[position].Length), row[position]))],
        cpuBits[index],
        gpuBits[index],
        FormatValues(types, cpuBits) + " (first difference at " + index.ToString(CultureInfo.InvariantCulture) + ")",
        FormatValues(types, gpuBits),
        ParityTypes.UlpDistance(types[index], cpuBits[index], gpuBits[index]));

    private static string FormatValues(ParityType[] types, ulong[] bits)
    {
        var shown = bits.Take(16).Select((value, index) => ParityTypes.Describe(types[index], value));
        return "[" + string.Join(", ", shown) + (bits.Length > 16 ? ", ... " + bits.Length.ToString(CultureInfo.InvariantCulture) + " values" : string.Empty) + "]";
    }

    private static ParityResult NewResult(ShapeCase shapeCase, ShapeInputs inputs, string? device, ParityOptions? options) => new()
    {
        CaseId = shapeCase.Id,
        Category = shapeCase.Category,
        Signature = shapeCase.Signature,
        Inputs = inputs.Count,
        Compared = 0,
        Mismatches = 0,
        BothNaNPayloadDiffers = 0,
        InputSha256 = inputs.Sha256,
        Device = device,
        MathMode = options?.MathMode.ToString(),
    };

    private static List<ParityResult> Failures(
        IReadOnlyList<ShapeCase> cases,
        ShapeInputs[] inputs,
        string error,
        string? device,
        ParityOptions options) =>
        [.. cases.Select((item, index) => NewResult(item, inputs[index], device, options) with { Error = error })];

    private static string FormatDiagnostics(CudaTranspilationResult result) =>
        string.Join(
            Environment.NewLine,
            result.Diagnostics
                .Where(static diagnostic => diagnostic.Severity >= Microsoft.CodeAnalysis.DiagnosticSeverity.Warning)
                .Select(static diagnostic => diagnostic.ToString()));
}
