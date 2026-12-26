namespace Supprocom.CSharp2CUDA;

/// <summary>
/// Declares the required iteration ordering of a named loop within a <see cref="TranspileToCUDAAttribute"/> static method.
/// </summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = true, Inherited = false)]
public sealed class CudaLoopAttribute : Attribute
{
    /// <summary>
    /// Initializes a new instance of <see cref="CudaLoopAttribute"/>.
    /// </summary>
    /// <param name="variable">The loop variable name that identifies the loop within the method.</param>
    /// <param name="order">The required iteration ordering for that loop.</param>
    public CudaLoopAttribute(string variable, CudaLoopOrder order)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(variable);
        Variable = variable;
        Order = order;
    }

    /// <summary>
    /// Gets the loop variable name identifying the target loop.
    /// </summary>
    public string Variable { get; }

    /// <summary>
    /// Gets the declared iteration ordering for the target loop.
    /// </summary>
    public CudaLoopOrder Order { get; }
}
