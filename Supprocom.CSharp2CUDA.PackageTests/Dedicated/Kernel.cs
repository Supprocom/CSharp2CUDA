using Supprocom.CSharp2CUDA;

public static unsafe class DedicatedKernel
{
    [CudaGlobal]
    public static void Apply(int* values, int index)
    {
#pragma warning disable CS2CUDA058 // Dedicated project fixture exercises full-project transpilation without external package stubs.
        values[index] += 1;
#pragma warning restore CS2CUDA058
    }
}
