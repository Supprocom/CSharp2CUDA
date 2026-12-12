namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>Edge and random values for chunk 2 parameters. Every value is a list of raw bits: one for a scalar, the elements of an array, the fields of a struct.</summary>
internal static class ShapeValues
{
    private const int MaxLength = 64;
    private const int Core = 12;

    public static List<ulong[]> Edges(ShapeParam parameter)
    {
        return parameter.Kind switch
        {
            ShapeKind.Scalar => [.. ParityEdges.For(parameter.Type).Select(static bits => new[] { bits })],
            ShapeKind.Struct => StructEdges(parameter.Struct!),
            _ => ArrayEdges(parameter),
        };
    }

    public static ulong[] Random(ShapeParam parameter, ParityRandom random)
    {
        switch (parameter.Kind)
        {
            case ShapeKind.Scalar:
                return [ParityInputs.RandomValue(parameter.Type, null, random)];
            case ShapeKind.Struct:
                return [.. parameter.Struct!.Fields.Select(field => ParityInputs.RandomValue(field.Type, null, random, allowRaw: random.NextBelow(5) == 0))];
            default:
                return RandomArray(parameter, random);
        }
    }

    private static List<ulong[]> StructEdges(ShapeStruct shape)
    {
        var lists = shape.Fields.Select(field => ParityEdges.For(field.Type)).ToArray();
        var rows = new List<ulong[]>();
        var longest = lists.Max(static list => list.Length);
        // A covering pass: every edge of every field appears, the fields offset against each other.
        for (var row = 0; row < longest; row++)
            rows.Add([.. lists.Select((list, field) => list[(row + (field * 7)) % list.Length])]);
        // The core values of every field crossed (3 per field, at most 3^fields rows).
        var total = 1;
        foreach (var _ in lists)
            total *= 3;
        for (var index = 0; index < total && index < 729; index++)
        {
            var rest = index;
            var tuple = new ulong[lists.Length];
            for (var field = 0; field < lists.Length; field++)
            {
                tuple[field] = lists[field][rest % 3 % lists[field].Length];
                rest /= 3;
            }
            rows.Add(tuple);
        }
        return rows;
    }

    private static List<ulong[]> ArrayEdges(ShapeParam parameter)
    {
        var type = parameter.Type;
        var edges = ParityEdges.For(type);
        var core = edges.Take(Core).ToArray();
        var rows = new List<ulong[]>();
        if (parameter.AllowEmpty)
            rows.Add([]);
        foreach (var value in core)
            rows.Add([value]);
        foreach (var first in core.Take(6))
        {
            foreach (var second in core.Take(6))
                rows.Add([first, second]);
        }
        rows.Add(core);
        rows.Add([.. core.Reverse()]);
        rows.Add(Sorted(type, edges.Take(40).ToArray(), descending: false));
        rows.Add(Sorted(type, edges.Take(40).ToArray(), descending: true));
        rows.Add(Sorted(type, edges.Take(MaxLength).ToArray(), descending: false));
        rows.Add([.. Enumerable.Repeat(core[1], 5)]);
        rows.Add([.. Enumerable.Repeat(core[0], 7)]);
        rows.Add([.. Enumerable.Range(0, MaxLength).Select(index => core[index % core.Length])]);
        // The extremes: the two largest and the two smallest values the type has.
        var ordered = Sorted(type, edges, descending: false);
        rows.Add([ordered[^1], ordered[^1]]);
        rows.Add([ordered[0], ordered[0]]);
        rows.Add([ordered[^1], ordered[0], core[1]]);
        if (ParityTypes.IsFloating(type))
            AddFloatingEdges(rows, type);
        return rows;
    }

    private static void AddFloatingEdges(List<ulong[]> rows, ParityType type)
    {
        ulong Of(double value) => type == ParityType.F32 ? BitConverter.SingleToUInt32Bits((float)value) : BitConverter.DoubleToUInt64Bits(value);
        var nan = Of(double.NaN);
        var positive = Of(double.PositiveInfinity);
        var negative = Of(double.NegativeInfinity);
        rows.Add([Of(1), nan, Of(2)]);
        rows.Add([nan, nan]);
        rows.Add([nan]);
        rows.Add([positive, negative]);
        rows.Add([positive, Of(1)]);
        rows.Add([Of(0), Of(-0.0)]);
        rows.Add([Of(-0.0), Of(0)]);
        rows.Add([Of(1), Of(2), nan, Of(3), positive]);
        rows.Add([Of(1e300), Of(1e300), Of(-1e300)]);
        rows.Add([Of(0.1), Of(0.2), Of(0.3), Of(0.4), Of(0.5), Of(0.6), Of(0.7)]);
    }

    private static ulong[] RandomArray(ShapeParam parameter, ParityRandom random)
    {
        var length = 1 + (int)random.NextBelow(MaxLength);
        // Most random arrays hold ordinary values, so reductions are not all NaN; one in five may hold raw bit patterns.
        var raw = random.NextBelow(5) == 0;
        var values = Enumerable.Range(0, length).Select(_ => ParityInputs.RandomValue(parameter.Type, null, random, raw)).ToArray();
        // One in three is sorted, so searches take both the found and the missing branches.
        return random.NextBelow(3) == 0 ? Sorted(parameter.Type, values, descending: random.NextBelow(4) == 0) : values;
    }

    private static ulong[] Sorted(ParityType type, ulong[] values, bool descending)
    {
        var comparer = Comparer<ulong>.Create((left, right) => Compare(type, left, right));
        var copy = values.ToArray();
        Array.Sort(copy, comparer);
        if (descending)
            Array.Reverse(copy);
        return copy;
    }

    private static int Compare(ParityType type, ulong left, ulong right)
    {
        if (ParityTypes.IsFloating(type))
        {
            var a = (double)ToDouble(type, left);
            var b = (double)ToDouble(type, right);
            if (double.IsNaN(a))
                return double.IsNaN(b) ? left.CompareTo(right) : 1;
            return double.IsNaN(b) ? -1 : a.CompareTo(b);
        }
        return ParityTypes.IsSigned(type)
            ? ParityTypes.ToSigned(type, left).CompareTo(ParityTypes.ToSigned(type, right))
            : left.CompareTo(right);
    }

    private static double ToDouble(ParityType type, ulong bits) =>
        type == ParityType.F32 ? BitConverter.UInt32BitsToSingle((uint)bits) : BitConverter.UInt64BitsToDouble(bits);
}
