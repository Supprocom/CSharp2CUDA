using System.Collections.Immutable;
using System.Globalization;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>The chunk 2 cases: arrays and spans, in-place mutation, structs, enums and a generic method.</summary>
public static class ShapeCatalog
{
    public const string Namespace = "ParityCases";
    public const string CorpusNamespace = "Supprocom.CSharp2CUDA.Tests.PortabilityCorpus";

    private static readonly Lazy<ImmutableArray<ShapeCase>> AllCases = new(BuildAll);

    private static readonly ParityType[] ReductionTypes = [ParityType.F64, ParityType.F32, ParityType.I32, ParityType.I64];

    public static ImmutableArray<ShapeCase> All => AllCases.Value;

    public static ImmutableArray<string> Groups => [.. All.Select(static item => item.Group).Distinct(StringComparer.Ordinal)];

    /// <summary>
    /// Cases the public translation entry points reject: an enum declaration in the sources has no CUDA translation
    /// (CS2CUDA005) unless the module is built through the attributed-classes-only mode that the MSBuild integration uses, which
    /// is internal. They are pinned by a test and not run.
    /// </summary>
    public static ImmutableArray<ShapeCase> Rejected => [.. BuildRejected()];

    public static ShapeCase ById(string id) => All.First(item => string.Equals(item.Id, id, StringComparison.Ordinal));

    public static IEnumerable<ShapeCase> InGroup(string group) =>
        All.Where(item => string.Equals(item.Group, group, StringComparison.Ordinal));

    /// <summary>The struct with mixed field sizes and padding: int, byte, double, float, short (size 32 with the usual rules).</summary>
    public static ShapeStruct MixedRecord { get; } = new(
        Namespace + ".MixedRecord",
        [
            new ShapeField("Id", ParityType.I32),
            new ShapeField("Flag", ParityType.U8),
            new ShapeField("Weight", ParityType.F64),
            new ShapeField("Scale", ParityType.F32),
            new ShapeField("Tag", ParityType.I16),
        ]);

    /// <summary>Three bytes then an int: padding between them.</summary>
    public static ShapeStruct PackedBytes { get; } = new(
        Namespace + ".PackedBytes",
        [
            new ShapeField("A", ParityType.U8),
            new ShapeField("B", ParityType.U8),
            new ShapeField("C", ParityType.U8),
            new ShapeField("D", ParityType.I32),
        ]);

    public static ShapeStruct SamplePoint { get; } = new(
        CorpusNamespace + ".SamplePoint",
        [new ShapeField("X", ParityType.F64), new ShapeField("Y", ParityType.F64)]);

    private static CudaSourceText MixedSource { get; } = new(
        "Structs/MixedRecord.cs",
        $"namespace {Namespace};\n\npublic struct MixedRecord\n{{\n    public int Id;\n    public byte Flag;\n    public double Weight;\n    public float Scale;\n    public short Tag;\n}}\n");

    private static CudaSourceText PackedSource { get; } = new(
        "Structs/PackedBytes.cs",
        $"namespace {Namespace};\n\npublic struct PackedBytes\n{{\n    public byte A;\n    public byte B;\n    public byte C;\n    public int D;\n}}\n");

    private static ImmutableArray<ShapeCase> BuildAll()
    {
        var cases = new List<ShapeCase>();
        AddReductions(cases);
        AddInPlace(cases);
        AddStructs(cases);
        AddCorpus(cases);
        return [.. cases];
    }

    private static List<ShapeCase> BuildRejected()
    {
        var rejected = new List<ShapeCase>();
        Corpus(
            rejected,
            "EnumWeight",
            "Calculate",
            "shape.rejected.enum",
            [ShapeParam.Enum(CorpusNamespace + ".ScoreBand", ParityType.U8)],
            ShapeParam.Scalar(ParityType.I32));
        return rejected;
    }

    private static string Kw(ParityType type) => ParityTypes.Keyword(type);

    private static string Short(ParityType type) => Kw(type);

    private static ShapeCase Generated(
        string id,
        string group,
        string category,
        string body,
        ImmutableArray<ShapeParam> parameters,
        ShapeParam? returns,
        params CudaSourceText[] extra)
    {
        var className = "C_" + new string([.. id.Select(static character => char.IsAsciiLetterOrDigit(character) ? character : '_')]);
        var source = new CudaSourceText(
            "Generated/" + className + ".cs",
            string.Create(CultureInfo.InvariantCulture, $"{(body.Contains("Span<", StringComparison.Ordinal) ? "using System;\n\n" : string.Empty)}namespace {Namespace};\n\npublic static class {className}\n{{\n{body}\n}}\n"));
        return new ShapeCase(id, group, category, [source, .. extra], $"{Namespace}.{className}.M", parameters, returns);
    }

    private static string ArrayType(ParityType type, ArrayForm form) => form switch
    {
        ArrayForm.Span => $"Span<{Kw(type)}>",
        ArrayForm.ReadOnlySpan => $"ReadOnlySpan<{Kw(type)}>",
        _ => Kw(type) + "[]",
    };

    private static void AddReductions(List<ShapeCase> cases)
    {
        foreach (var type in ReductionTypes)
        {
            var t = Kw(type);
            foreach (var form in new[] { ArrayForm.Array, ArrayForm.Span, ArrayForm.ReadOnlySpan })
            {
                cases.Add(Generated(
                    $"arr.sum.{t}.{form}",
                    "shape.reduce",
                    "arrays",
                    $"    public static {t} M({ArrayType(type, form)} a)\n    {{\n        {t} s = 0;\n        for (int i = 0; i < a.Length; i++)\n            s += a[i];\n        return s;\n    }}",
                    [ShapeParam.Array(type, form)],
                    ShapeParam.Scalar(type)));
            }
            foreach (var (name, op) in new[] { ("min", "<"), ("max", ">") })
            {
                cases.Add(Generated(
                    $"arr.{name}.{t}",
                    "shape.reduce",
                    "arrays",
                    $"    public static {t} M(ReadOnlySpan<{t}> a)\n    {{\n        if (a.Length == 0)\n            return 0;\n        {t} m = a[0];\n        for (int i = 1; i < a.Length; i++)\n        {{\n            if (a[i] {op} m)\n                m = a[i];\n        }}\n        return m;\n    }}",
                    [ShapeParam.Array(type, ArrayForm.ReadOnlySpan)],
                    ShapeParam.Scalar(type)));
            }
            cases.Add(Generated(
                $"arr.dot.{t}",
                "shape.reduce",
                "arrays",
                $"    public static {t} M(ReadOnlySpan<{t}> a, ReadOnlySpan<{t}> b)\n    {{\n        int n = a.Length < b.Length ? a.Length : b.Length;\n        {t} s = 0;\n        for (int i = 0; i < n; i++)\n            s += a[i] * b[i];\n        return s;\n    }}",
                [ShapeParam.Array(type, ArrayForm.ReadOnlySpan), ShapeParam.Array(type, ArrayForm.ReadOnlySpan)],
                ShapeParam.Scalar(type)));
        }
    }

    private static void AddInPlace(List<ShapeCase> cases)
    {
        foreach (var type in ReductionTypes)
        {
            var t = Kw(type);
            cases.Add(Generated(
                $"arr.scale.{t}",
                "shape.inplace",
                "arrays",
                $"    public static void M(Span<{t}> a, {t} k)\n    {{\n        for (int i = 0; i < a.Length; i++)\n            a[i] *= k;\n    }}",
                [ShapeParam.Array(type, ArrayForm.Span), ShapeParam.Scalar(type)],
                null));
            cases.Add(Generated(
                $"arr.prefix.{t}",
                "shape.inplace",
                "arrays",
                $"    public static void M({t}[] a)\n    {{\n        for (int i = 1; i < a.Length; i++)\n            a[i] += a[i - 1];\n    }}",
                [ShapeParam.Array(type, ArrayForm.Array)],
                null));
            cases.Add(Generated(
                $"arr.reverse.{t}",
                "shape.inplace",
                "arrays",
                $"    public static void M(Span<{t}> a)\n    {{\n        for (int i = 0, j = a.Length - 1; i < j; i++, j--)\n        {{\n            {t} x = a[i];\n            a[i] = a[j];\n            a[j] = x;\n        }}\n    }}",
                [ShapeParam.Array(type, ArrayForm.Span)],
                null));
            cases.Add(Generated(
                $"arr.zeromax.{t}",
                "shape.inplace",
                "arrays",
                $"    public static int M({t}[] a)\n    {{\n        if (a.Length == 0)\n            return -1;\n        int best = 0;\n        for (int i = 1; i < a.Length; i++)\n        {{\n            if (a[i] > a[best])\n                best = i;\n        }}\n        a[best] = 0;\n        return best;\n    }}",
                [ShapeParam.Array(type, ArrayForm.Array)],
                ShapeParam.Scalar(ParityType.I32)));
        }
    }

    private static void AddStructs(List<ShapeCase> cases)
    {
        var mixed = ShapeParam.OfStruct(MixedRecord);
        var packed = ShapeParam.OfStruct(PackedBytes);
        var d = ShapeParam.Scalar(ParityType.F64);
        cases.Add(Generated(
            "struct.mixed.checksum",
            "shape.struct",
            "structs",
            "    public static double M(MixedRecord r) => r.Weight * r.Scale + r.Id + r.Flag + r.Tag;",
            [mixed],
            d,
            MixedSource));
        cases.Add(Generated(
            "struct.mixed.make",
            "shape.struct",
            "structs",
            "    public static MixedRecord M(int id, byte flag, double weight, float scale, short tag)\n    {\n        MixedRecord r = default;\n        r.Id = id;\n        r.Flag = flag;\n        r.Weight = weight;\n        r.Scale = scale;\n        r.Tag = tag;\n        return r;\n    }",
            [ShapeParam.Scalar(ParityType.I32), ShapeParam.Scalar(ParityType.U8), d, ShapeParam.Scalar(ParityType.F32), ShapeParam.Scalar(ParityType.I16)],
            mixed,
            MixedSource));
        cases.Add(Generated(
            "struct.mixed.step",
            "shape.struct",
            "structs",
            "    public static MixedRecord M(MixedRecord r, double k)\n    {\n        r.Id += 1;\n        r.Flag = (byte)(r.Flag + 1);\n        r.Weight *= k;\n        r.Scale = (float)(r.Scale + k);\n        r.Tag = (short)(r.Tag ^ 0x55);\n        return r;\n    }",
            [mixed, d],
            mixed,
            MixedSource));
        cases.Add(Generated(
            "struct.mixed.merge",
            "shape.struct",
            "structs",
            "    public static MixedRecord M(MixedRecord a, MixedRecord b)\n    {\n        MixedRecord r = a;\n        r.Id = a.Id + b.Id;\n        r.Flag = (byte)(a.Flag | b.Flag);\n        r.Weight = a.Weight + b.Weight;\n        r.Scale = a.Scale * b.Scale;\n        r.Tag = (short)(a.Tag - b.Tag);\n        return r;\n    }",
            [mixed, mixed],
            mixed,
            MixedSource));
        cases.Add(Generated(
            "struct.mixed.weighted",
            "shape.struct",
            "structs",
            "    public static double M(MixedRecord r, ReadOnlySpan<double> w)\n    {\n        double s = 0.0;\n        for (int i = 0; i < w.Length; i++)\n            s += w[i] * r.Weight;\n        return s + r.Id;\n    }",
            [mixed, ShapeParam.Array(ParityType.F64, ArrayForm.ReadOnlySpan)],
            d,
            MixedSource));
        cases.Add(Generated(
            "struct.packed.checksum",
            "shape.struct",
            "structs",
            "    public static int M(PackedBytes p) => p.A + (p.B << 8) + (p.C << 16) + p.D;",
            [packed],
            ShapeParam.Scalar(ParityType.I32),
            PackedSource));
        cases.Add(Generated(
            "struct.packed.swap",
            "shape.struct",
            "structs",
            "    public static PackedBytes M(PackedBytes p)\n    {\n        PackedBytes r = p;\n        r.A = p.C;\n        r.C = p.A;\n        r.D = p.D ^ (p.B << 3);\n        return r;\n    }",
            [packed],
            packed,
            PackedSource));
    }

    private static void AddCorpus(List<ShapeCase> cases)
    {
        var i32 = ShapeParam.Scalar(ParityType.I32);
        var f64 = ShapeParam.Scalar(ParityType.F64);
        var array = (ParityType type) => ShapeParam.Array(type, ArrayForm.Array);
        var readOnly = (ParityType type) => ShapeParam.Array(type, ArrayForm.ReadOnlySpan);
        Corpus(cases, "SumValues", "Calculate", "shape.corpus.arrays", [array(ParityType.I32)], i32);
        Corpus(cases, "MeanValue", "Calculate", "shape.corpus.arrays", [readOnly(ParityType.F64)], f64);
        Corpus(cases, "MinimumValue", "Calculate", "shape.corpus.arrays", [readOnly(ParityType.I32)], i32);
        Corpus(cases, "MaximumValue", "Calculate", "shape.corpus.arrays", [readOnly(ParityType.I32)], i32);
        Corpus(cases, "PositiveCount", "Calculate", "shape.corpus.arrays", [readOnly(ParityType.F64)], i32);
        Corpus(cases, "BinarySearchValue", "Find", "shape.corpus.arrays", [readOnly(ParityType.I32), i32], i32);
        Corpus(cases, "ScaleInPlace", "Apply", "shape.corpus.arrays", [ShapeParam.Array(ParityType.F64, ArrayForm.Span), f64], null);
        Corpus(cases, "PointMagnitude", "LengthSquared", "shape.corpus.struct", [ShapeParam.OfStruct(SamplePoint)], f64);
        Corpus(cases, "GenericSelect", "Choose<int>", "shape.corpus.generic.int", [ShapeParam.Scalar(ParityType.Bool), i32, i32], i32, "GenericSelect.Choose<int>");
        Corpus(cases, "GenericSelect", "Choose<double>", "shape.corpus.generic.double", [ShapeParam.Scalar(ParityType.Bool), f64, f64], f64, "GenericSelect.Choose<double>");
    }

    private static void Corpus(
        List<ShapeCase> cases,
        string className,
        string method,
        string group,
        ImmutableArray<ShapeParam> parameters,
        ShapeParam? returns,
        string? idOverride = null)
    {
        var resource = "Corpus/" + className + ".cs";
        using var stream = typeof(ShapeCatalog).Assembly.GetManifestResourceStream(resource)
            ?? throw new InvalidOperationException($"The corpus resource {resource} is missing.");
        using var reader = new StreamReader(stream);
        var source = new CudaSourceText(resource, reader.ReadToEnd());
        var id = "corpus." + (idOverride ?? className + "." + method);
        cases.Add(new ShapeCase(id, group, "corpus", [source], $"{CorpusNamespace}.{className}.{method}", parameters, returns));
    }
}
