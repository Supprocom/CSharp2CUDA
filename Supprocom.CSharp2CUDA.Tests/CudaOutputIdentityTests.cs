using System.Collections.Immutable;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaOutputIdentityTests
{
    private const string BrokenSource =
        "public static class Broken { public static int Value() => missing; }";

    private const string ManifestSource = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ManifestModule
        {
            public struct Slot
            {
                public double value;
                public int valid;
            }

            [CudaConstant]
            private static readonly int[] Offsets = [1, 2, 3];

            [CudaExternalDevice(Name = "external_dispatch")]
            private static void Dispatch(int opcode, [CudaReadOnly] Slot** inputs, Slot* output) => throw new NotSupportedException();

            [CudaDevice]
            private static int Add(int left, int right)
            {
                return left + right + Offsets[0];
            }

            [CudaGlobal(Name = "manifest_kernel")]
            private static void Run(Slot** inputs, Slot* output, int count)
            {
                Dispatch(Add(count, 1), inputs, output);
            }
        }
        """;

    [Fact]
    public void SourceSha256IsTheLowercaseHexSha256OfTheUtf8Source()
    {
        var result = TranspileInMemory(ManifestSource, "/memory/Manifest.cs");

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.NotEmpty(result.Source);
        Assert.Equal(Hash(result.Source), result.SourceSha256);
        Assert.Equal(64, result.SourceSha256.Length);
        Assert.DoesNotContain(result.SourceSha256, char.IsAsciiLetterUpper);
    }

    [Fact]
    public void SourceSha256IsEqualForTwoIdenticalTranspiles()
    {
        var first = TranspileInMemory(ManifestSource, "/memory/Manifest.cs");
        var second = TranspileInMemory(ManifestSource, "/memory/Manifest.cs");

        Assert.Equal(first.SourceSha256, second.SourceSha256);
    }

    [Fact]
    public void SourceSha256IsIndependentOfTheSourceRoot()
    {
        var first = CudaTranspiler.TranspileSources(
            [new CudaSourceText("/a/root/X.cs", ManifestSource)],
            options: new CudaTranspilationOptions { SourceRoot = "/a/root" });
        var second = CudaTranspiler.TranspileSources(
            [new CudaSourceText("/b/other/X.cs", ManifestSource)],
            options: new CudaTranspilationOptions { SourceRoot = "/b/other" });

        Assert.True(first.Succeeded, FormatDiagnostics(first.Diagnostics));
        Assert.True(second.Succeeded, FormatDiagnostics(second.Diagnostics));
        Assert.Equal(first.Source, second.Source);
        Assert.Equal(first.SourceSha256, second.SourceSha256);
    }

    [Fact]
    public void AFailedTranspileHasAnEmptyManifestAndTheHashOfTheEmptyString()
    {
        var result = TranspileInMemory(BrokenSource, "/memory/Broken.cs");

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Equal(Hash(string.Empty), result.SourceSha256);
        AssertEmptyManifest(result.Manifest);
    }

    [Fact]
    public void ManifestDescribesKernelsFunctionsConstantsAndStructures()
    {
        var result = TranspileInMemory(ManifestSource, "/memory/Manifest.cs");

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        var manifest = result.Manifest;

        var kernel = One(manifest.Kernels);
        Assert.Equal("manifest_kernel", kernel.CudaName);
        Assert.Contains("Run", kernel.ManagedName, StringComparison.Ordinal);
        Assert.Equal(3, kernel.Parameters.Length);
        Assert.Equal("count", kernel.Parameters[2].Name);
        Assert.Equal("int", kernel.Parameters[2].CudaType);

        var external = One(manifest.DeviceFunctions, static function => string.Equals(function.CudaName, "external_dispatch", StringComparison.Ordinal));
        Assert.Equal(CudaManifestFunctionKind.ExternalDeclaration, external.Kind);
        Assert.Equal("void", external.ReturnType);
        Assert.Equal(3, external.Parameters.Length);

        var add = One(manifest.DeviceFunctions, static function => string.Equals(function.CudaName, "Add", StringComparison.Ordinal));
        Assert.Equal(CudaManifestFunctionKind.Defined, add.Kind);
        Assert.Equal("int", add.ReturnType);

        var constant = One(manifest.ConstantArrays);
        Assert.Equal("int", constant.ElementType);
        Assert.Equal(3, constant.Length);
        Assert.Contains(constant.CudaName + "[3]", result.Source, StringComparison.Ordinal);

        var slot = One(manifest.Structs);
        Assert.Equal("Slot", slot.CudaName);
        Assert.Equal(16, slot.Size);
        Assert.Equal(8, slot.Alignment);
        Assert.Equal("value", slot.Fields[0].Name);
        Assert.Equal("valid", slot.Fields[1].Name);
        Assert.Equal(new int?[] { 0, 8 }, slot.Fields.Select(static field => field.Offset));

        AssertManifestMatchesSource(result);
    }

    [Fact]
    public void ManifestMatchesTheEmittedSourceForAnInlineArrayStructure()
    {
        var result = CudaTranspiler.TranspileSources(
        [
            new CudaSourceText("/memory/Algo.cs", InlineArrayProbeSources.AlgoSource),
            new CudaSourceText("/memory/Kernels.cs", InlineArrayProbeSources.KernelsSource)
        ]);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        var dtype = One(result.Manifest.Structs, static structure => string.Equals(structure.CudaName, "DType", StringComparison.Ordinal));
        Assert.Equal(44, dtype.Size);
        Assert.Equal(4, dtype.Alignment);
        Assert.Equal(
            new int?[] { 0, 4, 8, 12, 28 },
            dtype.Fields.Select(static field => field.Offset));
        Assert.Equal(
            [0, 0, 0, 0, 0],
            dtype.Fields.Select(static field => field.ArrayLength));
        var int4 = One(result.Manifest.Structs, static structure => string.Equals(structure.CudaName, "Int4", StringComparison.Ordinal));
        Assert.Equal(16, int4.Size);
        Assert.Equal(4, One(int4.Fields).ArrayLength);
        Assert.Equal(3, result.Manifest.Kernels.Length);

        AssertManifestMatchesSource(result);
    }

    [Theory]
    [InlineData("Geometry")]
    [InlineData("Graph")]
    [InlineData("Matrix")]
    [InlineData("Probability")]
    [InlineData("Scalar")]
    [InlineData("SequencePath")]
    [InlineData("Statistics")]
    [InlineData("Transport")]
    [InlineData("Vector")]
    public void ManifestMatchesTheEmittedSourceForTheGoldenCatalogs(string catalog)
    {
        var path = Path.GetFullPath(Path.Combine(
            AppContext.BaseDirectory,
            "Golden",
            $"{catalog}Module.cs"));

        var result = TranspileInMemory(File.ReadAllText(path), path);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        AssertManifestMatchesSource(result);
    }

    [Fact]
    public void ManifestListsEveryStructureAndHasNoLayoutWhereNoneWasComputed()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class PropertyModule
            {
                public struct Counter
                {
                    public int Value { get; set; }

                    public Counter(int value)
                    {
                        Value = value;
                    }
                }

                [CudaGlobal(Name = "property_kernel")]
                private static void Run(int* output)
                {
                    var counter = new Counter(3);
                    output[0] = counter.Value;
                }
            }
            """;

        var result = TranspileInMemory(source, "/memory/Property.cs");

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        var counter = One(result.Manifest.Structs);
        Assert.Equal("Counter", counter.CudaName);
        Assert.Null(counter.Size);
        Assert.Null(counter.Alignment);
        Assert.All(counter.Fields, static field => Assert.Null(field.Offset));
        Assert.DoesNotContain("static_assert(sizeof(Counter)", result.Source, StringComparison.Ordinal);
        AssertManifestMatchesSource(result);
    }

    [Fact]
    public void ManifestListsAnExternalWithoutADeclarationWithNoSignature()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class ExternalModule
            {
                [CudaExternal]
                private static int external_helper(int value) => throw new NotSupportedException();

                [CudaGlobal(Name = "external_kernel")]
                private static void Run(int* output)
                {
                    output[0] = external_helper(1);
                }
            }
            """;

        var result = TranspileInMemory(source, "/memory/External.cs");

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        var external = One(result.Manifest.DeviceFunctions);
        Assert.Equal("external_helper", external.CudaName);
        Assert.Equal(CudaManifestFunctionKind.External, external.Kind);
        Assert.Null(external.ReturnType);
        Assert.Empty(external.Parameters);
        Assert.DoesNotContain("__device__ int external_helper", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ManifestKernelsMatchTheEntryPoints()
    {
        var result = TranspileInMemory(ManifestSource, "/memory/Manifest.cs");

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Equal(
            result.EntryPoints.Select(static entry => (entry.ManagedName, entry.CudaName)),
            result.Manifest.Kernels.Select(static kernel => (kernel.ManagedName, kernel.CudaName)));
    }

    private static void AssertManifestMatchesSource(CudaTranspilationResult result)
    {
        var source = result.Source;
        var manifest = result.Manifest;

        foreach (var kernel in manifest.Kernels)
        {
            Assert.Contains(kernel.CudaName, source, StringComparison.Ordinal);
            AssertParametersInPrototype(source, kernel.CudaName, "__global__", kernel.Parameters);
        }

        foreach (var function in manifest.DeviceFunctions)
        {
            if (function.Kind == CudaManifestFunctionKind.External)
                continue;
            Assert.Contains(function.CudaName, source, StringComparison.Ordinal);
            var header = AssertParametersInPrototype(
                source,
                function.CudaName,
                "__device__",
                function.Parameters);
            Assert.Contains(
                function.ReturnType + " " + function.CudaName + "(",
                header,
                StringComparison.Ordinal);
        }

        foreach (var constant in manifest.ConstantArrays)
        {
            Assert.Contains(
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"__device__ __constant__ {constant.ElementType} {constant.CudaName}[{constant.Length}] = "),
                source,
                StringComparison.Ordinal);
        }

        foreach (var structure in manifest.Structs)
        {
            var size = ReadNumber(source, $"static_assert(sizeof({structure.CudaName}) == ");
            if (size is null)
            {
                // Without assertions the manifest may still carry a layout, but never one
                // that the assertions contradict; no assertions means nothing to compare.
                continue;
            }
            Assert.NotNull(structure.Size);
            Assert.NotNull(structure.Alignment);
            Assert.Equal(size, structure.Size);
            Assert.Equal(
                ReadNumber(source, $"static_assert(alignof({structure.CudaName}) == "),
                structure.Alignment);
            // An explicit layout is emitted as raw storage, which has no members whose offsets could be asserted.
            if (source.Contains(
                    string.Create(
                        CultureInfo.InvariantCulture,
                        $"struct alignas({structure.Alignment}) {structure.CudaName}\n"),
                    StringComparison.Ordinal))
            {
                continue;
            }
            foreach (var field in structure.Fields)
            {
                Assert.Equal(
                    ReadNumber(source, $"static_assert(CSHARP2CUDA_OFFSETOF({structure.CudaName}, {field.Name}) == "),
                    field.Offset);
            }
        }
    }

    // Returns the text of the declaration line(s) from the line start through the closing
    // parenthesis of the parameter list.
    private static string AssertParametersInPrototype(
        string source,
        string name,
        string qualifier,
        ImmutableArray<CudaManifestParameter> parameters)
    {
        var header = FindHeader(source, name, qualifier);
        foreach (var parameter in parameters)
        {
            Assert.Contains(
                parameter.CudaType + " " + parameter.Name,
                header,
                StringComparison.Ordinal);
        }
        return header;
    }

    private static string FindHeader(string source, string name, string qualifier)
    {
        var needle = " " + name + "(";
        var from = 0;
        while (true)
        {
            var at = source.IndexOf(needle, from, StringComparison.Ordinal);
            Assert.True(at >= 0, $"No {qualifier} declaration of '{name}' was found.");
            var lineStart = source.LastIndexOf('\n', at) + 1;
            if (source.AsSpan(lineStart, at - lineStart).Contains(qualifier, StringComparison.Ordinal))
            {
                var depth = 0;
                for (var index = at + needle.Length - 1; index < source.Length; index++)
                {
                    if (source[index] == '(')
                    {
                        depth++;
                    }
                    else if (source[index] == ')')
                    {
                        depth--;
                        if (depth == 0)
                            return source[lineStart..(index + 1)];
                    }
                }
                Assert.Fail($"The declaration of '{name}' is not closed.");
            }
            from = at + 1;
        }
    }

    private static int? ReadNumber(string source, string prefix)
    {
        var at = source.IndexOf(prefix, StringComparison.Ordinal);
        if (at < 0)
            return null;
        var start = at + prefix.Length;
        var end = start;
        while (end < source.Length && char.IsAsciiDigit(source[end]))
            end++;
        return int.Parse(
            source.AsSpan(start, end - start),
            NumberStyles.None,
            CultureInfo.InvariantCulture);
    }

    private static T One<T>(ImmutableArray<T> items, Predicate<T>? match = null)
    {
        var list = match is null ? new List<T>(items) : new List<T>(items).FindAll(match);
        Assert.True(list.Count == 1, $"Expected one item but found {list.Count}.");
        return list[0];
    }

    private static void AssertEmptyManifest(CudaModuleManifest manifest)
    {
        Assert.Empty(manifest.Kernels);
        Assert.Empty(manifest.DeviceFunctions);
        Assert.Empty(manifest.ConstantArrays);
        Assert.Empty(manifest.Structs);
    }

    private static CudaTranspilationResult TranspileInMemory(string text, string path) =>
        CudaTranspiler.TranspileSources([new CudaSourceText(path, text)]);

    private static string Hash(string text) =>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));
}
