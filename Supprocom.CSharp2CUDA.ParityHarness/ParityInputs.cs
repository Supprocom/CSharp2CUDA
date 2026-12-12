using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>
/// The input list for one case: the edge values of each parameter (crossed, capped at <c>Count</c>), then <c>Count</c> seeded
/// random tuples. The same case, count and seed always give the same list, and <see cref="Sha256"/> identifies it.
/// </summary>
public sealed class ParityInputs
{
    private readonly ulong[][] columns;

    private ParityInputs(ImmutableArray<ParityType> types, ulong[][] values)
    {
        Types = types;
        columns = values;
        Count = values.Length == 0 ? 0 : values[0].Length;
        Sha256 = Digest(types, values);
    }

    public ImmutableArray<ParityType> Types { get; }

    /// <summary>The number of input tuples.</summary>
    public int Count { get; }

    /// <summary>The lower-case hex SHA-256 of the packed input list (every parameter's column, in parameter order).</summary>
    public string Sha256 { get; }

    public ReadOnlySpan<ulong> Column(int parameter) => columns[parameter];

    public ulong Bits(int parameter, int index) => columns[parameter][index];

    public static ParityInputs Create(ParityCase parityCase, ParityOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(parityCase);
        return Create(parityCase.Parameters, parityCase.Domains, options);
    }

    public static ParityInputs Create(
        ImmutableArray<ParityType> types,
        ImmutableArray<ParityDomain?> domains = default,
        ParityOptions? options = null)
    {
        options ??= new ParityOptions();
        ArgumentOutOfRangeException.ThrowIfNegative(options.Count, nameof(options));
        var edges = new ulong[types.Length][];
        for (var parameter = 0; parameter < types.Length; parameter++)
        {
            var domain = domains.IsDefaultOrEmpty ? null : domains[parameter];
            edges[parameter] = FilterToDomain(types[parameter], ParityEdges.For(types[parameter]), domain);
        }

        var rows = new List<ulong[]>();
        var random = new ParityRandom(options.Seed);
        AddEdgeRows(rows, edges, options.Count, random);
        for (var row = 0; row < options.Count; row++)
        {
            var tuple = new ulong[types.Length];
            for (var parameter = 0; parameter < types.Length; parameter++)
            {
                var domain = domains.IsDefaultOrEmpty ? null : domains[parameter];
                tuple[parameter] = RandomValue(types[parameter], domain, random);
            }
            rows.Add(tuple);
        }

        var built = new ulong[types.Length][];
        for (var parameter = 0; parameter < types.Length; parameter++)
        {
            var column = new ulong[rows.Count];
            for (var row = 0; row < rows.Count; row++)
                column[row] = rows[row][parameter];
            built[parameter] = column;
        }
        return new ParityInputs(types, built);
    }

    /// <summary>Selects the given rows into a new list (used to drop the inputs on which the CPU throws).</summary>
    internal ulong[][] SelectColumns(IReadOnlyList<int> indices)
    {
        var selected = new ulong[columns.Length][];
        for (var parameter = 0; parameter < columns.Length; parameter++)
        {
            var column = new ulong[indices.Count];
            for (var position = 0; position < indices.Count; position++)
                column[position] = columns[parameter][indices[position]];
            selected[parameter] = column;
        }
        return selected;
    }

    /// <summary>The SHA-256 of columns packed as the device receives them: each parameter's values, little-endian, in order.</summary>
    public static string Digest(ImmutableArray<ParityType> types, IReadOnlyList<ulong[]> columns)
    {
        ArgumentNullException.ThrowIfNull(columns);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        for (var parameter = 0; parameter < types.Length; parameter++)
        {
            hash.AppendData(Encoding.ASCII.GetBytes(ParityTypes.Keyword(types[parameter]) + ":"));
            hash.AppendData(ParityTypes.Pack(types[parameter], columns[parameter]));
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    private static ulong[] FilterToDomain(ParityType type, ulong[] values, ParityDomain? domain)
    {
        if (domain is null || !ParityTypes.IsIntegral(type))
            return values;
        var kept = values.Where(value =>
        {
            var signed = ParityTypes.ToSigned(type, value);
            return signed >= domain.Min && signed <= domain.Max;
        }).ToArray();
        return kept.Length == 0 ? [unchecked((ulong)domain.Min)] : kept;
    }

    /// <summary>
    /// One parameter: every edge value. Several: the full cross of the most important edges (the first entries of each list, as many
    /// as fit under <paramref name="cap"/>), then one covering pass that gives every edge of every parameter at least one tuple.
    /// </summary>
    private static void AddEdgeRows(List<ulong[]> rows, ulong[][] edges, int cap, ParityRandom random)
    {
        if (edges.Length == 0)
        {
            rows.Add([]);
            return;
        }
        var longest = edges.Max(static list => list.Length);
        if (edges.Length == 1)
        {
            rows.AddRange(edges[0].Select(static value => new[] { value }));
            return;
        }

        var core = 1;
        while (CrossSize(Math.Min(core + 1, longest), edges) <= (ulong)cap && core < longest)
            core++;
        core = Math.Min(core, longest);
        var coreSizes = edges.Select(list => Math.Min(core, list.Length)).ToArray();
        var total = coreSizes.Aggregate(1UL, static (product, size) => product * (ulong)size);
        for (var index = 0UL; index < total; index++)
        {
            var tuple = new ulong[edges.Length];
            var rest = index;
            for (var parameter = edges.Length - 1; parameter >= 0; parameter--)
            {
                tuple[parameter] = edges[parameter][(int)(rest % (ulong)coreSizes[parameter])];
                rest /= (ulong)coreSizes[parameter];
            }
            rows.Add(tuple);
        }

        var offsets = edges.Select(list => (int)random.NextBelow((ulong)list.Length)).ToArray();
        for (var row = 0; row < longest; row++)
        {
            var tuple = new ulong[edges.Length];
            for (var parameter = 0; parameter < edges.Length; parameter++)
                tuple[parameter] = edges[parameter][(row + offsets[parameter]) % edges[parameter].Length];
            rows.Add(tuple);
        }
    }

    private static ulong CrossSize(int core, ulong[][] edges) =>
        edges.Aggregate(1UL, (product, list) => product * (ulong)Math.Min(core, list.Length));

    internal static ulong RandomValue(ParityType type, ParityDomain? domain, ParityRandom random, bool allowRaw = true)
    {
        if (type == ParityType.Bool)
            return random.NextBits() & 1UL;
        if (ParityTypes.IsFloating(type))
            return RandomFloating(type, random, allowRaw);
        if (domain is null)
            return ParityTypes.Mask(type, random.NextBits());
        var span = unchecked((ulong)(domain.Max - domain.Min)) + 1UL;
        var offset = span == 0 ? random.NextBits() : random.NextBelow(span);
        return ParityTypes.Mask(type, unchecked((ulong)domain.Min + offset));
    }

    private static ulong RandomFloating(ParityType type, ParityRandom random, bool allowRaw)
    {
        var single = type == ParityType.F32;
        double value;
        switch (allowRaw ? random.NextBelow(5) : random.NextBelow(4) + 1)
        {
            case 0:
                // Raw bits reach NaN, infinities and denormals.
                return single ? random.NextBits() & 0xFFFF_FFFFUL : random.NextBits();
            case 1:
                value = (random.NextUnit() * 2.0) - 1.0;
                break;
            case 2:
                value = (random.NextUnit() * 200.0) - 100.0;
                break;
            case 3:
                value = (random.NextUnit() * 2.0e6) - 1.0e6;
                break;
            default:
                var exponent = ((int)random.NextBelow(81) - 40) * (single ? 1 : 4);
                value = (1.0 + random.NextUnit()) * Math.ScaleB(1.0, exponent);
                if ((random.NextBits() & 1UL) == 0)
                    value = -value;
                break;
        }
        return single ? BitConverter.SingleToUInt32Bits((float)value) : BitConverter.DoubleToUInt64Bits(value);
    }
}
