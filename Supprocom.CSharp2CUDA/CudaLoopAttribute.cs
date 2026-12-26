namespace Supprocom.CSharp2CUDA;

[AttributeUsage(AttributeTargets.Method, AllowMultiple = true, Inherited = false)]
public sealed class CudaLoopAttribute : Attribute
{
    public CudaLoopAttribute(string variable, CudaLoopOrder order)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(variable);
        Variable = variable;
        Order = order;
    }

    public string Variable { get; }

    public CudaLoopOrder Order { get; }
}
