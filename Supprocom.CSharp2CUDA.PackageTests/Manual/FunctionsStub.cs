namespace Supprocom.CSharp2CUDA.Functions;

[AttributeUsage(AttributeTargets.All)]
internal sealed class CudaNameAttribute(string name) : Attribute
{
    public string Name { get; } = name;
}

[CudaName("uint3")]
public struct uint3(uint x, uint y, uint z)
{
    public uint x = x;
    public uint y = y;
    public uint z = z;
}

public static class CudaCalls
{
    [CudaName("threadIdx")]
    public static uint3 threadIdx => throw new NotSupportedException();

    [CudaName("blockIdx")]
    public static uint3 blockIdx => throw new NotSupportedException();

    [CudaName("__nanosleep")]
    public static void __nanosleep(uint ns) => throw new NotSupportedException();

    [CudaName("__threadfence_system")]
    public static void __threadfence_system() => throw new NotSupportedException();

    [CudaName("__shared__")]
    public static ref T shared<T>(string name) where T : unmanaged =>
        throw new NotSupportedException();

    [CudaName("__shared__")]
    public static Span<T> sharedArray<T>(string name, int length) where T : unmanaged =>
        throw new NotSupportedException();

    [CudaName("extern __shared__")]
    public static Span<T> sharedDynamic<T>() where T : unmanaged =>
        throw new NotSupportedException();
}
