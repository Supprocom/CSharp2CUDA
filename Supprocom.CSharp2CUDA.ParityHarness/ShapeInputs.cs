using System.Security.Cryptography;
using System.Text;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>
/// The input list of a chunk 2 case: rows of parameter values (each a list of raw bits). Edge rows first (every edge of every
/// parameter at least once), then <c>Count</c> seeded random rows. The same case, count and seed give the same list.
/// </summary>
public sealed class ShapeInputs
{
    private ShapeInputs(ShapeCase shapeCase, ulong[][][] rows)
    {
        Case = shapeCase;
        Rows = rows;
        Sha256 = Digest(shapeCase, rows);
    }

    public ShapeCase Case { get; }

    /// <summary>For each row, for each parameter, the raw bits of its value.</summary>
    internal ulong[][][] Rows { get; }

    public int Count => Rows.Length;

    public string Sha256 { get; }

    public static ShapeInputs Create(ShapeCase shapeCase, ParityOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(shapeCase);
        options ??= new ParityOptions();
        var random = new ParityRandom(options.Seed);
        var edges = shapeCase.Parameters.Select(ShapeValues.Edges).ToArray();
        var offsets = edges.Select(list => (int)random.NextBelow((ulong)list.Count)).ToArray();
        var longest = edges.Length == 0 ? 0 : edges.Max(static list => list.Count);
        var rows = new List<ulong[][]>();
        for (var row = 0; row < longest; row++)
            rows.Add([.. edges.Select((list, parameter) => list[(row + offsets[parameter]) % list.Count])]);
        for (var row = 0; row < options.Count; row++)
            rows.Add([.. shapeCase.Parameters.Select(parameter => ShapeValues.Random(parameter, random))]);
        return new ShapeInputs(shapeCase, [.. rows]);
    }

    internal static string Digest(ShapeCase shapeCase, IReadOnlyList<ulong[][]> rows)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        for (var parameter = 0; parameter < shapeCase.Parameters.Length; parameter++)
        {
            var shape = shapeCase.Parameters[parameter];
            hash.AppendData(Encoding.ASCII.GetBytes(shape.Describe() + ":"));
            foreach (var row in rows)
            {
                hash.AppendData(BitConverter.GetBytes(row[parameter].Length));
                var types = ElementTypes(shape, row[parameter].Length);
                for (var index = 0; index < row[parameter].Length; index++)
                    hash.AppendData(ParityTypes.Pack(types[index], [row[parameter][index]]));
            }
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    /// <summary>The type of each value in a parameter's list: the scalar, the array element, or each struct field.</summary>
    internal static ParityType[] ElementTypes(ShapeParam shape, int length) => shape.Kind switch
    {
        ShapeKind.Struct => [.. shape.Struct!.Fields.Select(static field => field.Type)],
        _ => [.. Enumerable.Repeat(shape.Type, length)],
    };
}
