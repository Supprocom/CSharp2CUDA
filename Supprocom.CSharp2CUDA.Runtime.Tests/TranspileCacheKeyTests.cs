using System.Collections;
using System.Reflection;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

public sealed class TranspileCacheKeyTests
{
    private static readonly CudaTranspilerIdentity Identity = new(Guid.Parse("11111111-2222-3333-4444-555555555555"), "1.0.0");

    public static TheoryData<string> OptionProperties()
    {
        var data = new TheoryData<string>();
        foreach (var property in PublicProperties(typeof(CudaTranspilationOptions)))
            data.Add("t:" + property.Name);
        foreach (var property in PublicProperties(typeof(CudaFileCompilationOptions)))
            data.Add("f:" + property.Name);
        return data;
    }

    [Fact]
    public void UnchangedInputsGiveAnEqualKey()
    {
        Assert.Equal(Key(), Key());
        Assert.Equal(64, Key().ToString().Length);
    }

    [Theory]
    [MemberData(nameof(OptionProperties))]
    public void EveryPublicOptionPropertyChangesTheKey(string selector)
    {
        ArgumentNullException.ThrowIfNull(selector);
        var transpilation = new CudaTranspilationOptions();
        var compilation = new CudaFileCompilationOptions();
        var name = selector[2..];
        if (selector[0] == 't')
            transpilation = Vary(transpilation, name);
        else
            compilation = Vary(compilation, name);
        Assert.NotEqual(Key(), Key(compilation: compilation, options: transpilation));
    }

    [Fact]
    public void NullAndEmptyStringOptionsGiveDifferentKeys()
    {
        var withNull = new CudaTranspilationOptions { SourceRoot = null };
        var withEmpty = new CudaTranspilationOptions { SourceRoot = string.Empty };
        Assert.NotEqual(Key(options: withNull), Key(options: withEmpty));
    }

    private static CudaTranspilationOptions Specialized(object value) =>
        new() { Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["Demo.Layout.Weights"] = value } };

    private static readonly double[] Doubles = [1.5, 2.5, 3.5];
    private static readonly double[] DoublesChanged = [1.5, 2.5, 3.75];
    private static readonly double[] DoublesShorter = [1.5, 2.5];
    private static readonly float[] Floats = [1.5f, 2.5f, 3.5f];
    private static readonly int[] Ints = [1, 2];
    private static readonly long[] Longs = [1, 2];
    private static readonly char[] CharsComma = ['a', ','];
    private static readonly char[] CharsLetter = ['a', 'b'];
    private static readonly int[] One = [1];

    [Fact]
    public void ChangingOneArrayElementChangesTheKey()
    {
        var baseline = Key(options: Specialized(Doubles));
        Assert.Equal(baseline, Key(options: Specialized(Doubles.ToArray())));
        Assert.NotEqual(baseline, Key(options: Specialized(DoublesChanged)));
        Assert.NotEqual(baseline, Key(options: Specialized(DoublesShorter)));
        Assert.NotEqual(baseline, Key(options: Specialized(Floats)));
        Assert.NotEqual(Key(options: Specialized(Ints)), Key(options: Specialized(Longs)));
        Assert.NotEqual(Key(options: Specialized(CharsComma)), Key(options: Specialized(CharsLetter)));
        Assert.NotEqual(Key(options: Specialized(One)), Key(options: Specialized(1)));
    }

    [Fact]
    public void CollectionItemBoundariesAreKept()
    {
        var joined = new CudaFileCompilationOptions { PreprocessorSymbols = ["A;B"] };
        var split = new CudaFileCompilationOptions { PreprocessorSymbols = ["A", "B"] };
        Assert.NotEqual(Key(compilation: joined), Key(compilation: split));
    }

    [Fact]
    public void SourcePathChangesTheKey() =>
        Assert.NotEqual(Key(), Key([new CudaSourceText("Other.cs", "class A {}"), new CudaSourceText("B.cs", "class B {}")]));

    [Fact]
    public void SourceTextChangesTheKey() =>
        Assert.NotEqual(Key(), Key([new CudaSourceText("A.cs", "class A { }"), new CudaSourceText("B.cs", "class B {}")]));

    [Fact]
    public void SourceOrderChangesTheKey() =>
        Assert.NotEqual(Key(), Key([new CudaSourceText("B.cs", "class B {}"), new CudaSourceText("A.cs", "class A {}")]));

    [Fact]
    public void AddingASourceChangesTheKey() =>
        Assert.NotEqual(
            Key(),
            Key([new CudaSourceText("A.cs", "class A {}"), new CudaSourceText("B.cs", "class B {}"), new CudaSourceText("C.cs", "class C {}")]));

    [Fact]
    public void AReferenceChangesTheKey()
    {
        var extra = new CudaFileCompilationOptions { MetadataReferencePaths = [typeof(Assert).Assembly.Location] };
        Assert.NotEqual(Key(), Key(compilation: extra));
    }

    [Fact]
    public void DefaultReferencesAreInTheKey() =>
        Assert.NotEqual(
            Key(compilation: new CudaFileCompilationOptions { UseDefaultReferences = false }),
            Key());

    [Fact]
    public void ATranslatorModuleVersionIdChangesTheKey() =>
        Assert.NotEqual(Key(), Key(identity: Identity with { ModuleVersionId = Guid.NewGuid() }));

    [Fact]
    public void ATranslatorVersionChangesTheKey() =>
        Assert.NotEqual(Key(), Key(identity: Identity with { InformationalVersion = "1.0.1" }));

    [Fact]
    public void TheCurrentIdentityIsTheTranslatorAssembly()
    {
        var assembly = typeof(CudaTranspiler).Assembly;
        Assert.Equal(assembly.ManifestModule.ModuleVersionId, CudaTranspilerIdentity.Current.ModuleVersionId);
        Assert.False(string.IsNullOrEmpty(CudaTranspilerIdentity.Current.InformationalVersion));
    }

    [Fact]
    public void DictionaryOptionsAreCanonicalAcrossInsertionOrder()
    {
        var first = new CudaTranspilationOptions
        {
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["B"] = 2, ["A"] = 1.5, ["C"] = true },
            EntryPointNames = new Dictionary<string, string>(StringComparer.Ordinal) { ["x"] = "1", ["y"] = "2" },
        };
        var second = new CudaTranspilationOptions
        {
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["C"] = true, ["A"] = 1.5, ["B"] = 2 },
            EntryPointNames = new Dictionary<string, string>(StringComparer.Ordinal) { ["y"] = "2", ["x"] = "1" },
        };

        Assert.Equal(Key(options: first), Key(options: second));
    }

    [Fact]
    public void DictionaryValueAndTypeChangeTheKey()
    {
        CudaTranspilationOptions With(object value) => new()
        {
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["A"] = value },
        };

        Assert.NotEqual(Key(options: With(1)), Key(options: With(2)));
        Assert.NotEqual(Key(options: With(1)), Key(options: With(1L)));
        Assert.NotEqual(Key(options: With(0.1)), Key(options: With(0.1000000000000001)));
        Assert.Equal(Key(options: With(0.1)), Key(options: With(0.1)));
    }

    [Fact]
    public void DictionaryKeysAndValuesDoNotRunTogether()
    {
        var left = new CudaTranspilationOptions
        {
            EntryPointNames = new Dictionary<string, string>(StringComparer.Ordinal) { ["a"] = "bc" },
        };
        var right = new CudaTranspilationOptions
        {
            EntryPointNames = new Dictionary<string, string>(StringComparer.Ordinal) { ["ab"] = "c" },
        };

        Assert.NotEqual(Key(options: left), Key(options: right));
    }

    [Fact]
    public void RuntimeParameterOrderIsKept()
    {
        var first = new CudaTranspilationOptions { RuntimeParameters = ["A", "B"] };
        var second = new CudaTranspilationOptions { RuntimeParameters = ["B", "A"] };

        Assert.NotEqual(Key(options: first), Key(options: second));
    }

    [Fact]
    public void NaNsOfDifferentBitsGiveDifferentKeys()
    {
        double[] positive = [BitConverter.UInt64BitsToDouble(0x7ff8000000000000)];
        double[] negative = [BitConverter.UInt64BitsToDouble(0xfff8000000000000)];

        Assert.NotEqual(Key(options: Specialized(positive[0])), Key(options: Specialized(negative[0])));
        Assert.NotEqual(Key(options: Specialized(positive)), Key(options: Specialized(negative)));
        Assert.NotEqual(
            Key(options: Specialized(BitConverter.UInt32BitsToSingle(0x7fc00000))),
            Key(options: Specialized(BitConverter.UInt32BitsToSingle(0xffc00000))));
    }

    private static CudaCacheKey Key(
        IReadOnlyList<CudaSourceText>? sources = null,
        CudaFileCompilationOptions? compilation = null,
        CudaTranspilationOptions? options = null,
        CudaTranspilerIdentity? identity = null) =>
        CudaTranspileCache.ComputeKey(
            sources ?? [new CudaSourceText("A.cs", "class A {}"), new CudaSourceText("B.cs", "class B {}")],
            compilation ?? new CudaFileCompilationOptions(),
            options ?? new CudaTranspilationOptions(),
            identity ?? Identity);

    private static PropertyInfo[] PublicProperties(Type type) =>
        type.GetProperties(BindingFlags.Public | BindingFlags.Instance);

    // Builds a copy of the defaults with one property changed. A property type this cannot vary fails the test.
    private static T Vary<T>(T defaults, string propertyName)
        where T : new()
    {
        var property = typeof(T).GetProperty(propertyName, BindingFlags.Public | BindingFlags.Instance) ??
            throw new InvalidOperationException($"{typeof(T).Name} has no public property '{propertyName}'.");
        var current = property.GetValue(defaults);
        object changed = current switch
        {
            bool flag => !flag,
            int number => number + 1,
            string text => text + "x",
            null when property.PropertyType == typeof(string) => "x",
            Enum value => NextEnum(value),
            IReadOnlyCollection<string> items => (string[])[.. items, typeof(Assert).Assembly.Location],
            IReadOnlyDictionary<string, object> map =>
                new Dictionary<string, object>(map, StringComparer.Ordinal) { ["Demo.Layout.Rows"] = 1, ["Demo.Layout.Weights"] = new[] { 1.5, 2.5 } },
            IReadOnlyDictionary<string, string> map =>
                new Dictionary<string, string>(map, StringComparer.Ordinal) { ["Demo.Layout.Run()"] = "k" },
            _ => throw new NotSupportedException($"The test cannot vary {typeof(T).Name}.{propertyName} ({property.PropertyType})."),
        };
        var copy = new T();
        foreach (var other in PublicProperties(typeof(T)))
            other.SetValue(copy, other.GetValue(defaults));
        property.SetValue(copy, changed);
        return copy;
    }

    private static object NextEnum(Enum value)
    {
        var values = Enum.GetValues(value.GetType()).Cast<object>().ToArray();
        var index = Array.IndexOf(values, value);
        return values[(index + 1) % values.Length];
    }
}
