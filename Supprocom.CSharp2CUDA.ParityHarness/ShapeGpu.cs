using System.Runtime.InteropServices;
using Supprocom.CSharp2CUDA.Runtime;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>Packs chunk 2 inputs for the device, launches the kernel, and unpacks the outputs in the CPU's layout.</summary>
internal static class ShapeGpu
{
    public static (ulong[][] Outputs, string InputSha256) Run(
        ParityGpu gpu,
        CudaModule module,
        string kernelName,
        ShapeCase shapeCase,
        ulong[][][] rows,
        Dictionary<string, ShapeLayout> layouts)
    {
        var count = rows.Length;
        var outputs = Enumerable.Range(0, count).Select(static _ => new List<ulong>()).ToArray();
        if (count == 0)
            return ([], ShapeInputs.Digest(shapeCase, rows));
        var buffers = new List<CudaDeviceBuffer>();
        try
        {
            var pointers = new List<ulong>();
            var mutable = new List<(int Position, CudaDeviceBuffer Data, int[] Offsets)>();
            for (var position = 0; position < shapeCase.Parameters.Length; position++)
            {
                var parameter = shapeCase.Parameters[position];
                if (parameter.Kind == ShapeKind.Array)
                    UploadArray(gpu, buffers, pointers, mutable, parameter, position, rows);
                else
                    pointers.Add(Upload(gpu, buffers, PackValues(parameter, rows.Select(row => row[position]).ToArray(), layouts)));
            }
            CudaDeviceBuffer? output = null;
            var returnSize = shapeCase.Return is null ? 0 : SizeOf(shapeCase.Return, layouts);
            if (shapeCase.Return is not null)
            {
                output = CudaDeviceBuffer.Allocate(gpu.Context, (ulong)(count * returnSize));
                buffers.Add(output);
                pointers.Add(output.DevicePointer);
            }
            ParityGpu.Launch(module, module.GetFunction(kernelName), [.. pointers], count);
            module.Synchronize();

            if (output is not null)
            {
                var raw = new byte[count * returnSize];
                output.CopyTo(raw);
                for (var row = 0; row < count; row++)
                    outputs[row].AddRange(UnpackValue(shapeCase.Return!, raw.AsSpan(row * returnSize, returnSize), layouts));
            }
            foreach (var (position, data, offsets) in mutable)
                DownloadArray(shapeCase.Parameters[position], data, offsets, rows, position, outputs);
        }
        finally
        {
            foreach (var buffer in buffers.ToArray())
            {
                try
                {
                    buffer.Dispose();
                }
                catch (CudaDriverException)
                {
                    // After a device fault every driver call reports the sticky error; the buffers die with the process.
                }
            }
        }
        return ([.. outputs.Select(static list => list.ToArray())], ShapeInputs.Digest(shapeCase, rows));
    }

    private static int SizeOf(ShapeParam parameter, Dictionary<string, ShapeLayout> layouts) =>
        parameter.Kind == ShapeKind.Struct ? layouts[parameter.Struct!.Name].Size : ParityTypes.Size(parameter.Type);

    private static ulong Upload(ParityGpu gpu, List<CudaDeviceBuffer> buffers, byte[] bytes)
    {
        var buffer = CudaDeviceBuffer.Allocate(gpu.Context, (ulong)Math.Max(bytes.Length, 8));
        buffers.Add(buffer);
        if (bytes.Length > 0)
            buffer.CopyFrom(bytes);
        return buffer.DevicePointer;
    }

    private static byte[] PackValues(ShapeParam parameter, ulong[][] values, Dictionary<string, ShapeLayout> layouts)
    {
        if (parameter.Kind == ShapeKind.Scalar)
            return ParityTypes.Pack(parameter.Type, [.. values.Select(static value => value[0])]);
        var layout = layouts[parameter.Struct!.Name];
        var bytes = new byte[values.Length * layout.Size];
        for (var row = 0; row < values.Length; row++)
        {
            for (var field = 0; field < parameter.Struct.Fields.Length; field++)
            {
                var type = parameter.Struct.Fields[field].Type;
                ParityTypes.WritePacked(type, values[row][field], bytes.AsSpan((row * layout.Size) + layout.Offsets[field], ParityTypes.Size(type)));
            }
        }
        return bytes;
    }

    private static ulong[] UnpackValue(ShapeParam parameter, ReadOnlySpan<byte> bytes, Dictionary<string, ShapeLayout> layouts)
    {
        if (parameter.Kind == ShapeKind.Scalar)
            return [ParityTypes.ReadPacked(parameter.Type, bytes)];
        var layout = layouts[parameter.Struct!.Name];
        var values = new ulong[parameter.Struct.Fields.Length];
        for (var field = 0; field < values.Length; field++)
        {
            var type = parameter.Struct.Fields[field].Type;
            values[field] = ParityTypes.ReadPacked(type, bytes.Slice(layout.Offsets[field], ParityTypes.Size(type)));
        }
        return values;
    }

    private static void UploadArray(
        ParityGpu gpu,
        List<CudaDeviceBuffer> buffers,
        List<ulong> pointers,
        List<(int Position, CudaDeviceBuffer Data, int[] Offsets)> mutable,
        ShapeParam parameter,
        int position,
        ulong[][][] rows)
    {
        var offsets = new int[rows.Length];
        var meta = new int[rows.Length * 2];
        var elements = new List<ulong>();
        for (var row = 0; row < rows.Length; row++)
        {
            offsets[row] = elements.Count;
            meta[2 * row] = elements.Count;
            meta[(2 * row) + 1] = rows[row][position].Length;
            elements.AddRange(rows[row][position]);
        }
        var data = ParityTypes.Pack(parameter.Type, [.. elements]);
        var buffer = CudaDeviceBuffer.Allocate(gpu.Context, (ulong)Math.Max(data.Length, 8));
        buffers.Add(buffer);
        if (data.Length > 0)
            buffer.CopyFrom(data);
        pointers.Add(buffer.DevicePointer);
        pointers.Add(Upload(gpu, buffers, MemoryMarshal.AsBytes(meta.AsSpan()).ToArray()));
        if (parameter.IsMutableArray)
            mutable.Add((position, buffer, offsets));
    }

    private static void DownloadArray(
        ShapeParam parameter,
        CudaDeviceBuffer data,
        int[] offsets,
        ulong[][][] rows,
        int position,
        List<ulong>[] outputs)
    {
        var total = rows.Sum(row => row[position].Length);
        var size = ParityTypes.Size(parameter.Type);
        var raw = new byte[Math.Max(total * size, 8)];
        data.CopyTo(raw);
        for (var row = 0; row < rows.Length; row++)
        {
            var length = rows[row][position].Length;
            outputs[row].AddRange(ParityTypes.Unpack(parameter.Type, raw.AsSpan(offsets[row] * size, length * size)));
        }
    }
}
