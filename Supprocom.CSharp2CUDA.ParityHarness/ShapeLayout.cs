using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>A struct's layout as the translator declares it: total size and the byte offset of each field.</summary>
public sealed record ShapeLayout(int Size, System.Collections.Immutable.ImmutableArray<int> Offsets)
{
    /// <summary>
    /// Reads the layout from the translator's manifest and checks it against the CPU type
    /// (<c>Unsafe.SizeOf</c>, <c>Marshal.SizeOf</c> and <c>Marshal.OffsetOf</c>). Returns the layout and the list of disagreements.
    /// </summary>
    public static (ShapeLayout? Layout, List<string> Problems) Check(ShapeStruct shape, CudaModuleManifest manifest, Type cpuType)
    {
        ArgumentNullException.ThrowIfNull(shape);
        ArgumentNullException.ThrowIfNull(manifest);
        ArgumentNullException.ThrowIfNull(cpuType);
        var problems = new List<string>();
        var declared = manifest.Structs.FirstOrDefault(item =>
            string.Equals(item.ManagedName, shape.Name, StringComparison.Ordinal)
            || item.ManagedName.EndsWith("." + shape.SimpleName, StringComparison.Ordinal)
            || string.Equals(item.CudaName, shape.SimpleName, StringComparison.Ordinal));
        if (declared is null)
        {
            problems.Add($"{shape.Name}: the translator's manifest has no such struct (it lists: {string.Join(", ", manifest.Structs.Select(static item => item.ManagedName))}).");
            return (null, problems);
        }

        var cpuSize = Marshal.SizeOf(cpuType);
        var unsafeSize = (int)typeof(Unsafe).GetMethod(nameof(Unsafe.SizeOf))!.MakeGenericMethod(cpuType).Invoke(null, null)!;
        if (cpuSize != unsafeSize)
            problems.Add($"{shape.Name}: Marshal.SizeOf is {cpuSize} but Unsafe.SizeOf is {unsafeSize} on the CPU.");
        if (declared.Size != cpuSize)
            problems.Add($"{shape.Name}: the translator says size {declared.Size?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "(unknown)"}, the CPU says {cpuSize}.");

        var offsets = new int[shape.Fields.Length];
        for (var index = 0; index < shape.Fields.Length; index++)
        {
            var field = shape.Fields[index];
            var cpuOffset = (int)Marshal.OffsetOf(cpuType, field.Name);
            var manifestField = declared.Fields.FirstOrDefault(item => string.Equals(item.Name, field.Name, StringComparison.Ordinal));
            if (manifestField?.Offset is not { } offset)
            {
                problems.Add($"{shape.Name}.{field.Name}: the translator gives no offset (CPU offset {cpuOffset}).");
                continue;
            }
            offsets[index] = offset;
            if (offset != cpuOffset)
                problems.Add($"{shape.Name}.{field.Name}: the translator says offset {offset}, the CPU says {cpuOffset}.");
        }
        return (problems.Count == 0 ? new ShapeLayout(declared.Size!.Value, [.. offsets]) : null, problems);
    }
}
