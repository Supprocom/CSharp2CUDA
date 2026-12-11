using Supprocom.CSharp2CUDA;

[TranspileToCUDA]
public static unsafe class SmokeKernels
{
    [CudaGlobal(Name = "smoke_scale")]
    public static void Scale(int* values, int count)
    {
        int index = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
        if (index < count)
            values[index] = (values[index] * 3) + 1;
    }
}
