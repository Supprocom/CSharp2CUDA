using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaModuleSetTests
{
    private const string Fields = "        public int Id;\n        public double Weight;";

    private static string StructUnit(string unit, string body, bool external = false, string extra = "") =>
        $$"""
        using System.Runtime.InteropServices;
        using Supprocom.CSharp2CUDA;

        public static unsafe class {{unit}}
        {
            {{(external ? "[CudaExternal]" : "")}}
            public struct Entry
            {
        {{body}}
            }

            [CudaDevice]
            public static int {{unit}}Use(Entry e) { return 0; }
        {{extra}}
        }
        """;

    private static CudaTranspilationResult Set(
        CudaTranspilationOptions? options = null,
        params string[] sources) =>
        CudaTranspiler.TranspileSources(
            sources.Select((text, index) => new CudaSourceText($"/set/u{index}.cs", text)),
            options: options);

    private static Diagnostic Only(CudaTranspilationResult result, string id)
    {
        var matches = result.Diagnostics.Where(d => string.Equals(d.Id, id, StringComparison.Ordinal)).ToArray();
        Assert.True(matches.Length == 1);
        return matches[0];
    }

    private static int Count(string text, string needle) =>
        text.Split(needle).Length - 1;

    private static string Ids(CudaTranspilationResult result) =>
        string.Join(",", result.Diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error).Select(d => d.Id));

    [Fact]
    public void IdenticalStructsAcrossUnitsMergeIntoOneDefinitionWithExternalCopy()
    {
        var result = Set(null, StructUnit("A", Fields), StructUnit("B", Fields, external: true));

        Assert.True(result.Succeeded, Ids(result));
        Assert.Equal(1, Count(result.Source, "struct Entry\n{"));
        Assert.Equal(1, result.Manifest.Structs.Count(s => string.Equals(s.CudaName, "Entry", StringComparison.Ordinal)));
    }

    [Fact]
    public void ThreeIdenticalStructsMergeIntoOneDefinition()
    {
        var result = Set(null, StructUnit("A", Fields), StructUnit("B", Fields), StructUnit("C", Fields));

        Assert.True(result.Succeeded, Ids(result));
        Assert.Equal(1, Count(result.Source, "struct Entry\n{"));
        Assert.True(result.Manifest.Structs.Length == 1);
    }

    [Fact]
    public void AllExternalIdenticalStructsEmitNothing()
    {
        var result = Set(null, StructUnit("A", Fields, true), StructUnit("B", Fields, true));

        Assert.True(result.Succeeded, Ids(result));
        Assert.DoesNotContain("struct Entry\n{", result.Source, StringComparison.Ordinal);
        Assert.Empty(result.Manifest.Structs);
    }

    [Theory]
    [InlineData("        public int Id;\n        public float Weight;", "type")]
    [InlineData("        public int Key;\n        public double Weight;", "name")]
    [InlineData("        public double Weight;\n        public int Id;", "order")]
    public void DifferingStructsStillCollideWithBothLocations(string other, string element)
    {
        var result = Set(null, StructUnit("A", Fields), StructUnit("B", other));

        Assert.False(result.Succeeded, element);
        var collision = Only(result, "CS2CUDA011");
        Assert.True(collision.AdditionalLocations.Count == 1);
    }

    [Fact]
    public void DifferingInlineArrayLengthCollides()
    {
        const string one = "        [CudaInlineArray(4)] public int* Items;";
        const string two = "        [CudaInlineArray(8)] public int* Items;";
        var result = Set(null, StructUnit("A", one), StructUnit("B", two));

        Assert.Contains(result.Diagnostics, d => string.Equals(d.Id, "CS2CUDA011", StringComparison.Ordinal));
    }

    [Fact]
    public void DifferingStructLayoutPackCollides()
    {
        string Pack(string unit, int pack) => $$"""
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            public static unsafe class {{unit}}
            {
                [StructLayout(LayoutKind.Sequential, Pack = {{pack}})]
                public struct Entry { public byte Small; public double Big; }
                [CudaDevice]
                public static double {{unit}}Use(Entry e) { return e.Big; }
            }
            """;
        var result = Set(null, Pack("A", 1), Pack("B", 8));

        var collision = Only(result, "CS2CUDA011");
        Assert.True(collision.AdditionalLocations.Count == 1);
    }

    private static string Definition(string unit, string returnType = "int", string parameter = "int") =>
        $$"""
        using Supprocom.CSharp2CUDA;
        public static unsafe class {{unit}}
        {
            [CudaDevice]
            public static {{returnType}} Shared({{parameter}} value) { return default; }
        }
        """;

    private static string Caller(string unit, string returnType = "int", string parameter = "int", string attribute = "[CudaExternal]") =>
        $$"""
        using System;
        using Supprocom.CSharp2CUDA;
        public static unsafe class {{unit}}
        {
            {{attribute}}
            public static {{returnType}} Shared({{parameter}} value) { throw new NotSupportedException(); }

            [CudaGlobal]
            public static void Kernel{{unit}}(int* output) { output[0] = (int)Shared(1); }
        }
        """;

    [Fact]
    public void ExternalStubBindsToMatchingDefinition()
    {
        var result = Set(null, Definition("Owner"), Caller("User"));

        Assert.True(result.Succeeded, Ids(result));
        Assert.Equal(2, Count(result.Source, "__device__ int Shared(int value)")); // prototype and definition, once each
        Assert.Contains("Shared(1)", result.Source, StringComparison.Ordinal);
        Assert.Equal(1, result.Manifest.DeviceFunctions.Count(f => string.Equals(f.CudaName, "Shared", StringComparison.Ordinal)));
    }

    [Fact]
    public void ExternalStubParameterMismatchIsReported()
    {
        var result = Set(null, Definition("Owner"), Caller("User", parameter: "double"));

        var diagnostic = Only(result, "CS2CUDA046");
        Assert.True(diagnostic.AdditionalLocations.Count == 1);
        Assert.Equal("External declaration 'Shared' does not match its definition", diagnostic.GetMessage(System.Globalization.CultureInfo.InvariantCulture));
        Assert.DoesNotContain(result.Diagnostics, d => string.Equals(d.Id, "CS2CUDA011", StringComparison.Ordinal));
    }

    [Fact]
    public void ExternalStubReturnTypeMismatchIsReported()
    {
        var result = Set(null, Definition("Owner"), Caller("User", returnType: "double"));

        Assert.Contains(result.Diagnostics, d => string.Equals(d.Id, "CS2CUDA046", StringComparison.Ordinal));
        Assert.DoesNotContain(result.Diagnostics, d => string.Equals(d.Id, "CS2CUDA011", StringComparison.Ordinal));
    }

    [Fact]
    public void TwoDefinitionsWithTheSameSignatureStillCollide()
    {
        var result = Set(null, Definition("Owner"), Definition("Other"));

        Assert.Contains(result.Diagnostics, d => string.Equals(d.Id, "CS2CUDA011", StringComparison.Ordinal));
        Assert.DoesNotContain(result.Diagnostics, d => string.Equals(d.Id, "CS2CUDA046", StringComparison.Ordinal));
    }

    [Fact]
    public void RequireExternalDefinitionsIsOffByDefault()
    {
        var result = Set(null, Caller("User"));

        Assert.True(result.Succeeded, Ids(result));
    }

    [Fact]
    public void RequireExternalDefinitionsReportsAnUnresolvedStubWithItsCallPath()
    {
        var result = Set(new CudaTranspilationOptions { RequireExternalDefinitions = true }, Caller("User"));

        var diagnostic = Only(result, "CS2CUDA047");
        Assert.Contains("'Shared'", diagnostic.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
        Assert.Equal("KernelUser -> Shared", diagnostic.Properties["CallPath"]);
    }

    [Fact]
    public void RequireExternalDefinitionsAcceptsABoundStub()
    {
        var result = Set(
            new CudaTranspilationOptions { RequireExternalDefinitions = true },
            Definition("Owner"),
            Caller("User"));

        Assert.True(result.Succeeded, Ids(result));
    }

    [Fact]
    public void RequireExternalDefinitionsReportsAnUnresolvedExternalStruct()
    {
        var result = Set(
            new CudaTranspilationOptions { RequireExternalDefinitions = true },
            StructUnit("A", Fields, true));

        var diagnostic = Only(result, "CS2CUDA047");
        Assert.Contains("'Entry'", diagnostic.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Fact]
    public void RequireExternalDefinitionsIgnoresAnExternalDeviceDeclaration()
    {
        var result = Set(
            new CudaTranspilationOptions { RequireExternalDefinitions = true },
            Caller("User", attribute: "[CudaExternalDevice]"));

        Assert.DoesNotContain(result.Diagnostics, d => string.Equals(d.Id, "CS2CUDA047", StringComparison.Ordinal));
    }

    private const string FullFields = "        public int Id;\n        public double Weight;\n        public float Extra;";

    [Theory]
    [InlineData("        public double Weight;")]
    [InlineData("        public float Extra;\n        public int Id;")]
    public void ExternalPartialViewBindsToTheDefinition(string view)
    {
        var result = Set(null, StructUnit("A", FullFields), StructUnit("B", view, external: true));

        Assert.True(result.Succeeded, Ids(result));
        Assert.Equal(1, Count(result.Source, "struct Entry\n{"));
    }

    [Theory]
    [InlineData("        public int Missing;", "extra field")]
    [InlineData("        public float Weight;", "different type")]
    public void ExternalViewDisagreeingWithTheDefinitionCollides(string view, string reason)
    {
        var result = Set(null, StructUnit("A", FullFields), StructUnit("B", view, external: true));

        Assert.False(result.Succeeded, reason);
        var collision = Only(result, "CS2CUDA011");
        Assert.True(collision.AdditionalLocations.Count == 1, reason);
    }

    [Fact]
    public void ConsistentExternalViewsWithoutADefinitionEmitNothingAndDoNotCollide()
    {
        var result = Set(
            null,
            StructUnit("A", Fields, external: true),
            StructUnit("B", "        public double Weight;", external: true));

        Assert.True(result.Succeeded, Ids(result));
        Assert.Empty(result.Manifest.Structs);
    }

    [Fact]
    public void InconsistentExternalViewsWithoutADefinitionCollide()
    {
        var result = Set(
            null,
            StructUnit("A", "        public int Id;", external: true),
            StructUnit("B", "        public float Id;", external: true));

        var collision = Only(result, "CS2CUDA011");
        Assert.True(collision.AdditionalLocations.Count == 1);
    }

    [Fact]
    public void ExternalStubsOfOneNameWithDifferentSignaturesAndNoDefinitionAreReported()
    {
        var result = Set(null, Caller("User"), Caller("Other", parameter: "double"));

        Assert.Contains(result.Diagnostics, d => string.Equals(d.Id, "CS2CUDA046", StringComparison.Ordinal));
        Assert.DoesNotContain(result.Diagnostics, d => string.Equals(d.Id, "CS2CUDA011", StringComparison.Ordinal));
    }

    [Fact]
    public void IdenticalExternalStubsWithoutADefinitionDoNotCollide()
    {
        var result = Set(null, Caller("User"), Caller("Other"));

        Assert.True(result.Succeeded, Ids(result));
    }

    [Fact]
    public void ExternalPointerViewBindsToAnInlineArrayDefinitionField()
    {
        var result = Set(
            null,
            StructUnit("A", "        [CudaInlineArray(3)] public int* Items;"),
            StructUnit("B", "        public int* Items;", external: true));

        Assert.True(result.Succeeded, Ids(result));
        Assert.Equal(1, Count(result.Source, "struct Entry\n{"));
    }

    [Fact]
    public void ExternalPointerViewWithADifferentPointeeCollides()
    {
        var result = Set(
            null,
            StructUnit("A", "        [CudaInlineArray(3)] public int* Items;"),
            StructUnit("B", "        public float* Items;", external: true));

        var collision = Only(result, "CS2CUDA011");
        Assert.True(collision.AdditionalLocations.Count == 1);
    }

    [Fact]
    public void ExternalDeviceDeclarationResolvesAMatchingPlainStub()
    {
        var result = Set(
            new CudaTranspilationOptions { RequireExternalDefinitions = true },
            Caller("User"),
            Caller("Dev", attribute: "[CudaExternalDevice]"));

        Assert.DoesNotContain(result.Diagnostics, d => string.Equals(d.Id, "CS2CUDA047", StringComparison.Ordinal));
    }

    [Fact]
    public void ExternalDeviceDeclarationWithOtherParametersDoesNotResolveAPlainStub()
    {
        var result = Set(
            new CudaTranspilationOptions { RequireExternalDefinitions = true },
            Caller("User"),
            Caller("Dev", parameter: "double", attribute: "[CudaExternalDevice]"));

        Assert.Contains(result.Diagnostics, d => string.Equals(d.Id, "CS2CUDA047", StringComparison.Ordinal));
    }
}
