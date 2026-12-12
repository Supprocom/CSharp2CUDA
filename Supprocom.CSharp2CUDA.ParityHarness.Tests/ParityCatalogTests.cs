using System.Collections.Immutable;
using System.Reflection;
using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.ParityHarness;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.ParityHarness.Tests;

public sealed class ParityCatalogTests(ITestOutputHelper output)
{
    public static TheoryData<string> Groups => [.. ParityCatalog.Groups];

    [Fact]
    public void CaseIdsAndClassNamesAreUnique()
    {
        Assert.Equal(ParityCatalog.All.Length, ParityCatalog.All.Select(static item => item.Id).Distinct(StringComparer.Ordinal).Count());
        Assert.Equal(ParityCatalog.All.Length, ParityCatalog.All.Select(static item => item.ClassName).Distinct(StringComparer.Ordinal).Count());
    }

    [Fact]
    public void TheCatalogReportsItsSizePerCategory()
    {
        foreach (var group in ParityCatalog.All.GroupBy(static item => item.Category, StringComparer.Ordinal))
            output.WriteLine($"{group.Key}: {group.Count()} cases, {group.Count(static item => item.CanTrap)} can trap");
        output.WriteLine($"total: {ParityCatalog.All.Length}");

        Assert.NotEmpty(ParityCatalog.All);
    }

    [Theory]
    [MemberData(nameof(Groups))]
    public void EveryGroupTranspilesWithNoDiagnosticsAndCompilesOnTheCpu(string group)
    {
        var cases = ParityCatalog.InGroup(group).ToArray();
        var sources = ParitySources.Build(cases);

        var transpiled = CudaTranspiler.TranspileSources(sources);

        Assert.True(transpiled.Succeeded, string.Join(Environment.NewLine, transpiled.Diagnostics));
        Assert.Empty(transpiled.Diagnostics);
        foreach (var parityCase in cases)
            Assert.Contains(ParityWrapper.KernelName(Array.IndexOf(cases, parityCase)), transpiled.Source, StringComparison.Ordinal);
        using var cpu = ParityCpuModule.Compile(sources, out var error);
        Assert.True(cpu is not null, error);
    }

    [Fact]
    public void ACaseCanTrapExactlyWhenTheCpuThrowsOnSomeInput()
    {
        var wrong = new List<string>();
        foreach (var group in ParityCatalog.Groups)
        {
            var cases = ParityCatalog.InGroup(group).ToArray();
            using var cpu = ParityCpuModule.Compile(ParitySources.Build(cases), out var error);
            Assert.True(cpu is not null, error);
            foreach (var parityCase in cases)
            {
                var run = cpu.Evaluate(parityCase, ParityInputs.Create(parityCase, new ParityOptions { Count = 300 }));
                if ((run.ThrewCount > 0) != parityCase.CanTrap)
                    wrong.Add($"{parityCase.Id}: CanTrap={parityCase.CanTrap}, the CPU threw {run.ThrewCount} times ({run.ThrewType})");
            }
        }

        Assert.True(wrong.Count == 0, string.Join(Environment.NewLine, wrong));
    }

    [Fact]
    public void EveryMathMemberIsEitherCoveredAndAcceptedOrRejectedByTheTranslator()
    {
        var covered = ParityCatalog.All
            .Where(static item => string.Equals(item.Category, "math", StringComparison.Ordinal))
            .Select(static item => item.Id)
            .ToHashSet(StringComparer.Ordinal);
        var rejected = new List<string>();
        var uncovered = new List<string>();
        var missing = covered.ToHashSet(StringComparer.Ordinal);
        foreach (var method in ParityCatalog.MathCandidates())
        {
            var candidate = ParityCatalog.ForMethod(method, "math.candidate", "math");
            var accepted = CudaTranspiler.TranspileSources(ParitySources.Build([candidate])).Succeeded;
            var label = Describe(method);
            _ = missing.Remove(candidate.Id);
            if (covered.Contains(candidate.Id))
            {
                if (!accepted)
                    rejected.Add("(listed but rejected) " + label);
            }
            else if (accepted)
            {
                uncovered.Add(label);
            }
            else
            {
                rejected.Add(label);
            }
        }

        output.WriteLine("Math and MathF members the translator rejects (not tested):");
        foreach (var label in rejected.ToArray())
            output.WriteLine("  " + label);

        Assert.True(uncovered.Count == 0, "Accepted by the translator but not covered:" + Environment.NewLine + string.Join(Environment.NewLine, uncovered));
        Assert.Empty(missing);
        Assert.DoesNotContain(rejected, static label => label.StartsWith("(listed", StringComparison.Ordinal));
    }

    [Fact]
    public void ACpuOnlyRunHashesTheSameInputsItWasGiven()
    {
        var parityCase = ParityCatalog.ById("op.int.add");
        var inputs = ParityInputs.Create(parityCase, new ParityOptions { Count = 1000 });

        var result = ParityRunner.RunCpuOnly(parityCase, inputs);

        Assert.Equal(0, result.CpuThrew);
        Assert.Equal(inputs.Count, result.Compared);
        Assert.Equal(inputs.Sha256, result.InputSha256);
        Assert.Equal(inputs.Sha256, result.CpuInputSha256);
        Assert.True(result.InputShaAgrees);
    }

    [Fact]
    public void ACpuOnlyRunOfATrappingCaseHashesTheInputsItKept()
    {
        var parityCase = ParityCatalog.ById("op.int.div");
        var inputs = ParityInputs.Create(parityCase, new ParityOptions { Count = 1000 });

        var result = ParityRunner.RunCpuOnly(parityCase, inputs);

        Assert.True(result.CpuThrew > 0);
        Assert.Equal(inputs.Count - result.CpuThrew, result.Compared);
        Assert.NotEqual(inputs.Sha256, result.CpuInputSha256, StringComparer.Ordinal);
    }

    [Fact]
    public void AResultSerializesToOneJsonLine()
    {
        var parityCase = ParityCatalog.ById("op.int.add");
        var result = ParityRunner.RunCpuOnly(parityCase, ParityInputs.Create(parityCase, new ParityOptions { Count = 20 }));

        var line = ParityJson.ToLine(result);

        Assert.DoesNotContain('\n', line);
        Assert.Equal(result.CaseId, ParityJson.ReadResult(line).CaseId, StringComparer.Ordinal);
        Assert.Equal(result.InputSha256, ParityJson.ReadResult(line).InputSha256, StringComparer.Ordinal);
        var request = ParityJson.ReadRequest(ParityJson.ToJson(new ParityChildRequest(parityCase, new ParityOptions { Count = 7 })));
        Assert.Equal(parityCase.Source, request.Case.Source, StringComparer.Ordinal);
        Assert.True(parityCase.Parameters.SequenceEqual(request.Case.Parameters));
        Assert.Equal(7, request.Options.Count);
    }

    [Fact]
    public void TheWrapperUsesInvariantTextAndOneKernelPerCase()
    {
        var cases = new[] { ParityCatalog.ById("op.int.add"), ParityCatalog.ById("conv.double.int"), ParityCatalog.ById("op.char.lt") };

        var text = ParityWrapper.Generate(cases);

        Assert.Contains("[CudaGlobal(Name = \"parity_k0\")]", text, StringComparison.Ordinal);
        Assert.Contains("[CudaGlobal(Name = \"parity_k2\")]", text, StringComparison.Ordinal);
        Assert.Contains("(char)p0[i]", text, StringComparison.Ordinal);
        Assert.Contains("(byte)(", text, StringComparison.Ordinal);
    }

    [Fact]
    public void TheMutationProofHasAnAddToMutateAndTheFastMathProofHasASineToReplace()
    {
        var muladd = ParityCaseFactory.OneLine(
            "proof.double.muladd.text",
            "proof",
            "proof",
            [ParityType.F64, ParityType.F64, ParityType.F64],
            ParityType.F64,
            "a * b + c");

        var mulAddText = CudaTranspiler.TranspileSources(ParitySources.Build([muladd])).Source;
        var sineText = CudaTranspiler.TranspileSources(ParitySources.Build([ParityCatalog.ById("math.MathF.Sin.float")])).Source;

        Assert.Contains("__dadd_rn(", mulAddText, StringComparison.Ordinal);
        Assert.Contains("sinf(", sineText, StringComparison.Ordinal);
    }

    private static string Describe(MethodInfo method) =>
        $"{method.DeclaringType!.Name}.{method.Name}({string.Join(", ", method.GetParameters().Select(static parameter => parameter.ParameterType.Name))}) -> {method.ReturnType.Name}";
}
