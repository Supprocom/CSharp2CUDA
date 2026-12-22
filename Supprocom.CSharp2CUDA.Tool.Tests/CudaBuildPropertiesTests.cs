using Supprocom.CSharp2CUDA.Compiler;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CudaBuildPropertiesTests
{
    private static TestAnalyzerConfigOptions Properties(params (string Name, string Value)[] values) =>
        new(values.ToDictionary(static item => "build_property." + item.Name, static item => item.Value, StringComparer.Ordinal));

    private static CudaTranspilationOptions Create(params (string Name, string Value)[] values)
    {
        Assert.True(
            CudaBuildProperties.TryCreateOptions(Properties(values), null, false, out var options, out var error),
            error);
        Assert.Null(error);
        Assert.NotNull(options);
        return options;
    }

    private static string Fail(string name, string value)
    {
        Assert.False(
            CudaBuildProperties.TryCreateOptions(Properties((name, value)), null, false, out var options, out var error));
        Assert.Null(options);
        Assert.NotNull(error);
        Assert.Contains("'" + name + "'", error, StringComparison.Ordinal);
        return error;
    }

    [Fact]
    public void NoPropertiesGiveTheDefaults()
    {
        var options = Create();
        var defaults = new CudaTranspilationOptions();

        Assert.Equal(defaults.NewLine, options.NewLine);
        Assert.Equal(defaults.EmitLineDirectives, options.EmitLineDirectives);
        Assert.Equal(defaults.MaxInlineArrayLength, options.MaxInlineArrayLength);
        Assert.Equal(defaults.RequireExternalDefinitions, options.RequireExternalDefinitions);
        Assert.Equal(defaults.RequireExactMathOptions, options.RequireExactMathOptions);
        Assert.True(options.RequireExactMathOptions);
        Assert.Empty(options.RuntimeParameters);
        Assert.Empty(options.Specializations);
        Assert.Empty(options.EntryPointNames);
        Assert.Null(options.SourceRoot);
    }

    [Fact]
    public void EmptyAndWhitespacePropertiesGiveTheDefaults()
    {
        var options = Create(
            (CudaBuildProperties.NewLineName, ""),
            (CudaBuildProperties.EmitLineDirectivesName, " "),
            (CudaBuildProperties.MaxInlineArrayLengthName, ""),
            (CudaBuildProperties.RequireExternalDefinitionsName, "\n"),
            (CudaBuildProperties.RequireExactMathOptionsName, " "),
            (CudaBuildProperties.RuntimeParametersName, " "),
            (CudaBuildProperties.SpecializationsName, ""),
            (CudaBuildProperties.EntryPointNamesName, "\r\n  "));

        Assert.Equal("\n", options.NewLine);
        Assert.True(options.EmitLineDirectives);
        Assert.Equal(4096, options.MaxInlineArrayLength);
        Assert.False(options.RequireExternalDefinitions);
        Assert.True(options.RequireExactMathOptions);
        Assert.Empty(options.RuntimeParameters);
        Assert.Empty(options.Specializations);
        Assert.Empty(options.EntryPointNames);
    }

    [Theory]
    [InlineData("lf", "\n")]
    [InlineData("LF", "\n")]
    [InlineData("crlf", "\r\n")]
    [InlineData(" CrLf ", "\r\n")]
    public void NewLineAcceptsLfAndCrlf(string value, string expected) =>
        Assert.Equal(expected, Create((CudaBuildProperties.NewLineName, value)).NewLine);

    [Theory]
    [InlineData("cr")]
    [InlineData("\\n")]
    [InlineData("windows")]
    public void NewLineRejectsOtherValues(string value) =>
        Assert.Contains("'" + value + "'", Fail(CudaBuildProperties.NewLineName, value), StringComparison.Ordinal);

    [Theory]
    [InlineData("true", true)]
    [InlineData("True", true)]
    [InlineData("false", false)]
    [InlineData(" FALSE ", false)]
    public void BooleanPropertiesAcceptTrueAndFalse(string value, bool expected)
    {
        Assert.Equal(expected, Create((CudaBuildProperties.EmitLineDirectivesName, value)).EmitLineDirectives);
        Assert.Equal(expected, Create((CudaBuildProperties.RequireExternalDefinitionsName, value)).RequireExternalDefinitions);
        Assert.Equal(expected, Create((CudaBuildProperties.RequireExactMathOptionsName, value)).RequireExactMathOptions);
    }

    [Theory]
    [InlineData(CudaBuildProperties.EmitLineDirectivesName, "yes")]
    [InlineData(CudaBuildProperties.EmitLineDirectivesName, "1")]
    [InlineData(CudaBuildProperties.RequireExternalDefinitionsName, "maybe")]
    [InlineData(CudaBuildProperties.RequireExternalDefinitionsName, "0")]
    [InlineData(CudaBuildProperties.RequireExactMathOptionsName, "off")]
    [InlineData(CudaBuildProperties.RequireExactMathOptionsName, "0")]
    public void BooleanPropertiesRejectOtherValues(string name, string value) =>
        Assert.Contains("'" + value + "'", Fail(name, value), StringComparison.Ordinal);

    [Theory]
    [InlineData("1", 1)]
    [InlineData("4096", 4096)]
    [InlineData(" 128 ", 128)]
    [InlineData("0", 0)]
    [InlineData("-5", -5)]
    public void MaxInlineArrayLengthParsesAnInteger(string value, int expected) =>
        Assert.Equal(expected, Create((CudaBuildProperties.MaxInlineArrayLengthName, value)).MaxInlineArrayLength);

    [Theory]
    [InlineData("many")]
    [InlineData("1.5")]
    [InlineData("1,000")]
    [InlineData("99999999999")]
    public void MaxInlineArrayLengthRejectsNonIntegers(string value) =>
        Assert.Contains("'" + value + "'", Fail(CudaBuildProperties.MaxInlineArrayLengthName, value), StringComparison.Ordinal);

    private static readonly string[] ExpectedRuntimeParameters = ["Demo.A.Rows", "Demo.A.Cols", "Demo.B.X"];

    private static readonly double[] ExpectedWeights = [0.5, 0.25];

    [Fact]
    public void RuntimeParametersAreSplitOnSemicolons()
    {
        var options = Create((CudaBuildProperties.RuntimeParametersName, " Demo.A.Rows ;Demo.A.Cols;;\n Demo.B.X ;"));

        Assert.Equal(ExpectedRuntimeParameters, options.RuntimeParameters);
    }

    private static T[] Arr<T>(params T[] items) => items;

    public static TheoryData<string, object> ValidSpecializations => new()
    {
        { "bool:true", true },
        { "bool:False", false },
        { "byte:200", (byte)200 },
        { "sbyte:-5", (sbyte)-5 },
        { "short:-300", (short)-300 },
        { "ushort:60000", (ushort)60000 },
        { "int:64", 64 },
        { "int: -2147483648 ", int.MinValue },
        { "uint:4000000000", 4000000000u },
        { "long:-9223372036854775808", long.MinValue },
        { "ulong:18446744073709551615", ulong.MaxValue },
        { "float:1.5", 1.5f },
        { "float:" + 0.1f.ToString("R", System.Globalization.CultureInfo.InvariantCulture), 0.1f },
        { "float:-1E-05", -1e-5f },
        { "double:" + (1.0 / 3.0).ToString("R", System.Globalization.CultureInfo.InvariantCulture), 1.0 / 3.0 },
        { "double:1e300", 1e300 },
        { "double:" + double.Epsilon.ToString("R", System.Globalization.CultureInfo.InvariantCulture), double.Epsilon },
        { "char:65", 'A' },
        { "char:0", '\0' },
        { "char:65535", '￿' },
        { "bool[]:true,false,true", Arr(true, false, true) },
        { "byte[]:1,2,255", Arr<byte>(1, 2, 255) },
        { "sbyte[]:-1, 2", Arr<sbyte>(-1, 2) },
        { "short[]:-1,32767", Arr<short>(-1, 32767) },
        { "ushort[]:0,65535", Arr<ushort>(0, 65535) },
        { "int[]:1,-2,3", Arr(1, -2, 3) },
        { "int[]:7", Arr(7) },
        { "uint[]:1,4000000000", Arr(1u, 4000000000u) },
        { "long[]:1,-2", Arr(1L, -2L) },
        { "ulong[]:1,18446744073709551615", Arr(1UL, ulong.MaxValue) },
        { "float[]:0.5,1.5,-2", Arr(0.5f, 1.5f, -2f) },
        { "double[]:1.5,2.5,3.5", Arr(1.5, 2.5, 3.5) },
        { "char[]:97,98", Arr('a', 'b') },
    };

    [Theory]
    [MemberData(nameof(ValidSpecializations))]
    public void SpecializationsParseEveryTypeInvariantly(string typeAndValue, object expected)
    {
        var previous = System.Globalization.CultureInfo.CurrentCulture;
        System.Globalization.CultureInfo.CurrentCulture = System.Globalization.CultureInfo.GetCultureInfo("de-DE");
        try
        {
            var options = Create((CudaBuildProperties.SpecializationsName, "Demo.Layout.P=" + typeAndValue));

            ArgumentNullException.ThrowIfNull(expected);
            Assert.True(options.Specializations.Count is 1, "Expected exactly one specialization.");
            var value = options.Specializations["Demo.Layout.P"];
            Assert.Equal(expected.GetType(), value.GetType());
            Assert.Equal(expected, value);
        }
        finally
        {
            System.Globalization.CultureInfo.CurrentCulture = previous;
        }
    }

    [Fact]
    public void SpecializationsHoldSeveralEntries()
    {
        var options = Create((CudaBuildProperties.SpecializationsName, " Demo.A.Rows=int:64 ;\n  Demo.A.Weights=double[]:0.5,0.25;Demo.B.Flag=bool:true;"));

        Assert.Equal(3, options.Specializations.Count);
        Assert.Equal(64, options.Specializations["Demo.A.Rows"]);
        Assert.Equal(ExpectedWeights, options.Specializations["Demo.A.Weights"]);
        Assert.Equal(true, options.Specializations["Demo.B.Flag"]);
    }

    [Theory]
    [InlineData("Demo.A.Rows")]
    [InlineData("Demo.A.Rows=")]
    [InlineData("Demo.A.Rows=64")]
    [InlineData("Demo.A.Rows=int")]
    [InlineData("Demo.A.Rows=:64")]
    [InlineData("=int:64")]
    [InlineData("Demo.A.Rows=int:")]
    [InlineData("Demo.A.Rows=int:six")]
    [InlineData("Demo.A.Rows=int:1.5")]
    [InlineData("Demo.A.Rows=int:2147483648")]
    [InlineData("Demo.A.Rows=byte:256")]
    [InlineData("Demo.A.Rows=byte:-1")]
    [InlineData("Demo.A.Rows=uint:-1")]
    [InlineData("Demo.A.Rows=bool:1")]
    [InlineData("Demo.A.Rows=bool:yes")]
    [InlineData("Demo.A.Rows=float:1,5")]
    [InlineData("Demo.A.Rows=double:abc")]
    [InlineData("Demo.A.Rows=char:a")]
    [InlineData("Demo.A.Rows=char:65536")]
    [InlineData("Demo.A.Rows=decimal:1")]
    [InlineData("Demo.A.Rows=string:x")]
    [InlineData("Demo.A.Rows=Int32:1")]
    [InlineData("Demo.A.Rows=int[]:1,,2")]
    [InlineData("Demo.A.Rows=int[]:1,x")]
    [InlineData("Demo.A.Rows=int[]:1,2,")]
    [InlineData("Demo.A.Rows=int[][]:1")]
    [InlineData("Demo.A.Rows=int:1;Demo.A.Rows=int:2")]
    [InlineData("Demo.A.Rows=int:1;Demo.A.Cols")]
    public void MalformedSpecializationsAreRejected(string value)
    {
        var error = Fail(CudaBuildProperties.SpecializationsName, value);

        Assert.Contains("invalid entry", error, StringComparison.Ordinal);
    }

    [Fact]
    public void AMalformedSpecializationNamesTheBadEntryOnly()
    {
        var error = Fail(CudaBuildProperties.SpecializationsName, "Demo.A.Rows=int:64;Demo.A.Cols=int:many");

        Assert.Contains("'Demo.A.Cols=int:many'", error, StringComparison.Ordinal);
        Assert.DoesNotContain("Demo.A.Rows", error, StringComparison.Ordinal);
    }

    [Fact]
    public void EntryPointNamesAcceptSpacesCommasAndParentheses()
    {
        var options = Create((
            CudaBuildProperties.EntryPointNamesName,
            "Demo.Layout.Run(int*, float*, int)=run_kernel; Demo.Other.Go (long) = go ;\n Demo.Third.Do(Demo.Struct, int*)=do_it;"));

        Assert.Equal(3, options.EntryPointNames.Count);
        Assert.Equal("run_kernel", options.EntryPointNames["Demo.Layout.Run(int*, float*, int)"]);
        Assert.Equal("go", options.EntryPointNames["Demo.Other.Go (long)"]);
        Assert.Equal("do_it", options.EntryPointNames["Demo.Third.Do(Demo.Struct, int*)"]);
    }

    [Theory]
    [InlineData("Demo.Layout.Run(int*)")]
    [InlineData("Demo.Layout.Run(int*)=")]
    [InlineData("=run")]
    [InlineData("Demo.Layout.Run(int*)= ")]
    [InlineData("Demo.Layout.Run(int*)=a=b")]
    [InlineData("Demo.Layout.Run(int*)=a;Demo.Layout.Run(int*)=b")]
    [InlineData("Demo.Layout.Run(int*)=a;Other")]
    public void MalformedEntryPointNamesAreRejected(string value)
    {
        var error = Fail(CudaBuildProperties.EntryPointNamesName, value);

        Assert.Contains("invalid entry", error, StringComparison.Ordinal);
    }

    [Fact]
    public void EveryPropertyIsCompilerVisibleInTheTargets()
    {
        var directory = AppContext.BaseDirectory;
        string? targets = null;
        for (var current = new DirectoryInfo(directory); current is not null; current = current.Parent)
        {
            var candidate = Path.Combine(current.FullName, "Supprocom.CSharp2CUDA", "build", "Supprocom.CSharp2CUDA.targets");
            if (File.Exists(candidate))
            {
                targets = candidate;
                break;
            }
        }

        Assert.NotNull(targets);
        var text = File.ReadAllText(targets);
        foreach (var name in new[]
        {
            CudaBuildProperties.NewLineName,
            CudaBuildProperties.EmitLineDirectivesName,
            CudaBuildProperties.MaxInlineArrayLengthName,
            CudaBuildProperties.RequireExternalDefinitionsName,
            CudaBuildProperties.RequireExactMathOptionsName,
            CudaBuildProperties.RuntimeParametersName,
            CudaBuildProperties.SpecializationsName,
            CudaBuildProperties.EntryPointNamesName,
        })
        {
            Assert.Contains("<CompilerVisibleProperty Include=\"" + name + "\" />", text, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void SourceRootAndAttributedFlagArePassedThrough()
    {
        Assert.True(CudaBuildProperties.TryCreateOptions(Properties(), "/root", true, out var options, out _));

        Assert.NotNull(options);
        Assert.Equal("/root", options.SourceRoot);
    }
}
