namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaFunction
{
    internal CudaFunction(string name, nint handle)
    {
        Name = name;
        Handle = handle;
    }

    public string Name { get; }
    internal nint Handle { get; }
}
