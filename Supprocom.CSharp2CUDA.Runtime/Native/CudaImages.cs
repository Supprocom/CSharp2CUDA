namespace Supprocom.CSharp2CUDA.Runtime;

internal static class CudaImages
{
    internal static byte[] EnsureTerminated(ReadOnlySpan<byte> image)
    {
        var isElf = image.Length >= 4 && image[0] == 0x7F && image[1] == (byte)'E'
            && image[2] == (byte)'L' && image[3] == (byte)'F';
        if (isElf || (image.Length > 0 && image[^1] == 0))
            return image.ToArray();
        var copy = new byte[image.Length + 1];
        image.CopyTo(copy);
        return copy;
    }

    internal static byte[] TerminatePtx(ReadOnlySpan<byte> ptx)
    {
        if (ptx.Length > 0 && ptx[^1] == 0)
            return ptx.ToArray();
        var copy = new byte[ptx.Length + 1];
        ptx.CopyTo(copy);
        return copy;
    }
}
