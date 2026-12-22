using Supprocom.CSharp2CUDA.ParityHarness;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.ParityHarness.Tests;

public sealed class ShapeCatalogTests(ITestOutputHelper output)
{
    public static TheoryData<string> Groups => [.. ShapeCatalog.Groups];

    [Fact]
    public void CaseIdsAreUniqueAndTheCatalogReportsItsSize()
    {
        Assert.Equal(ShapeCatalog.All.Length, ShapeCatalog.All.Select(static item => item.Id).Distinct(StringComparer.Ordinal).Count());
        foreach (var group in ShapeCatalog.All.GroupBy(static item => item.Group, StringComparer.Ordinal))
            output.WriteLine($"{group.Key}: {group.Count()} cases");
        output.WriteLine($"total: {ShapeCatalog.All.Length}");
    }

    [Theory]
    [MemberData(nameof(Groups))]
    public void EveryGroupTranspilesWithNoDiagnosticsAndCompilesOnTheCpu(string group)
    {
        var cases = ShapeCatalog.InGroup(group).ToArray();

        var transpiled = ShapeRunner.Transpile(cases);

        Assert.True(transpiled.Succeeded, string.Join(Environment.NewLine, transpiled.Diagnostics));
        Assert.Empty(transpiled.Diagnostics);
        for (var index = 0; index < cases.Length; index++)
            Assert.Contains(ShapeWrapper.KernelName(index), transpiled.Source, StringComparison.Ordinal);
        using var cpu = ParityCpuModule.Compile(ShapeRunner.CpuSources(cases), out var error);
        Assert.True(cpu is not null, error);
    }

    [Fact]
    public void AnEnumDeclarationInTheSourcesIsRejectedByThePublicEntryPoint()
    {
        var rejected = ShapeCatalog.Rejected[0];

        var transpiled = ShapeRunner.Transpile([rejected]);

        output.WriteLine(string.Join(Environment.NewLine, transpiled.Diagnostics));
        Assert.False(transpiled.Succeeded);
        Assert.Contains(transpiled.Diagnostics, static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA005", StringComparison.Ordinal));
    }

    [Fact]
    public void TheTranslatorsStructLayoutsMatchTheCpusSizeAndOffsets()
    {
        var problems = ShapeRunner.CheckStructLayouts(ShapeCatalog.All);

        Assert.True(problems.Count == 0, string.Join(Environment.NewLine, problems));
    }

    [Fact]
    public void EveryCaseRunsOnTheCpuAndHashesWhatItWasGiven()
    {
        foreach (var shapeCase in ShapeCatalog.All)
        {
            var result = ShapeRunner.RunCpuOnly(shapeCase);

            output.WriteLine($"{shapeCase.Id}: {result.Inputs} inputs, the CPU threw on {result.CpuThrew} {result.CpuThrewType}");
            Assert.Equal(result.Inputs, result.Compared + result.CpuThrew);
            Assert.True(result.Compared > 0, shapeCase.Id);
            if (result.CpuThrew == 0)
                Assert.Equal(result.InputSha256, result.CpuInputSha256, StringComparer.Ordinal);
        }
    }

    [Fact]
    public void TheSameSeedGivesTheSameInputs()
    {
        var shapeCase = ShapeCatalog.ById("arr.sum.double.Array");
        var first = ShapeInputs.Create(shapeCase, new ParityOptions { Count = 100 });
        var second = ShapeInputs.Create(shapeCase, new ParityOptions { Count = 100 });
        var other = ShapeInputs.Create(shapeCase, new ParityOptions { Count = 100, Seed = 5 });

        Assert.Equal(first.Sha256, second.Sha256, StringComparer.Ordinal);
        Assert.NotEqual(first.Sha256, other.Sha256, StringComparer.Ordinal);
    }

    [Fact]
    public void ArrayInputsCoverTheEdgeShapes()
    {
        var shapeCase = ShapeCatalog.ById("arr.sum.double.Array");
        var inputs = ShapeInputs.Create(shapeCase, new ParityOptions { Count = 500 });
        var arrays = inputs.Rows.Select(static row => row[0]).ToArray();

        Assert.Contains(arrays, static values => values.Length == 0);
        Assert.Contains(arrays, static values => values.Length == 1);
        Assert.Contains(arrays, static values => values.Length == 64);
        Assert.Contains(arrays, static values => values.Any(static bits => double.IsNaN(BitConverter.UInt64BitsToDouble(bits))));
        Assert.Contains(arrays, static values => values.Any(static bits => double.IsInfinity(BitConverter.UInt64BitsToDouble(bits))));
        Assert.All(arrays, static values => Assert.InRange(values.Length, 0, 64));
    }

    [Fact]
    public void ARunThatMustNotReturnAnEmptyArrayHasNoneInItsEdges()
    {
        var shapeCase = ShapeCatalog.ById("arr.sum.double.Array") with
        {
            Parameters = [ShapeParam.Array(ParityType.F64, ArrayForm.Array, allowEmpty: false)],
        };

        var inputs = ShapeInputs.Create(shapeCase, new ParityOptions { Count = 50 });

        Assert.DoesNotContain(inputs.Rows, static row => row[0].Length == 0);
    }

    [Fact]
    public void ALayoutThatDisagreesWithTheCpuIsReported()
    {
        var shapeCase = ShapeCatalog.ById("struct.mixed.checksum");
        var transpiled = ShapeRunner.Transpile([shapeCase]);
        using var cpu = ParityCpuModule.Compile(ShapeRunner.CpuSources([shapeCase]), out var error);
        Assert.True(cpu is not null, error);
        var shape = ShapeCatalog.MixedRecord;
        var type = cpu.GetType(shape.Name);

        var (honest, honestProblems) = ShapeLayout.Check(shape, transpiled.Manifest, type);
        var declared = transpiled.Manifest.Structs.First(item => item.ManagedName.EndsWith(".MixedRecord", StringComparison.Ordinal));
        var wrongOffset = transpiled.Manifest with
        {
            Structs = [declared with { Fields = [.. declared.Fields.Select(static field => string.Equals(field.Name, "Weight", StringComparison.Ordinal) ? field with { Offset = field.Offset + 4 } : field)] }],
        };
        var wrongSize = transpiled.Manifest with { Structs = [declared with { Size = declared.Size + 8 }] };
        var (_, offsetProblems) = ShapeLayout.Check(shape, wrongOffset, type);
        var (_, sizeProblems) = ShapeLayout.Check(shape, wrongSize, type);

        output.WriteLine($"declared size {declared.Size}, offsets {string.Join(", ", declared.Fields.Select(static field => field.Name + "@" + field.Offset))}");
        Assert.Empty(honestProblems);
        Assert.NotNull(honest);
        Assert.Contains(offsetProblems, static problem => problem.Contains("Weight", StringComparison.Ordinal));
        Assert.Contains(sizeProblems, static problem => problem.Contains("size", StringComparison.Ordinal));
    }

    [Fact]
    public void ACompareOfTwoOutputsReportsTheFieldThatDiffers()
    {
        var shapeCase = ShapeCatalog.ById("struct.mixed.make");
        var inputs = ShapeInputs.Create(shapeCase, new ParityOptions { Count = 3 });
        var cpuOutput = new[] { 1UL, 2UL, 3UL, 4UL, 5UL };
        var run = new ShapeCpuRun
        {
            Outputs = [cpuOutput],
            Called = [inputs.Rows[0]],
        };
        var baseline = ShapeRunner.RunCpuOnly(shapeCase) with { Compared = 0 };

        var same = ShapeRunner.Compare(shapeCase, baseline, inputs, [0], run, [[1UL, 2UL, 3UL, 4UL, 5UL]]);
        var different = ShapeRunner.Compare(shapeCase, baseline, inputs, [0], run, [[1UL, 2UL, 99UL, 4UL, 5UL]]);

        Assert.Equal(0, same.Mismatches);
        Assert.Equal(1, different.Mismatches);
        Assert.Contains("first difference at 2", different.FirstMismatches[0].CpuText, StringComparison.Ordinal);
    }
}
