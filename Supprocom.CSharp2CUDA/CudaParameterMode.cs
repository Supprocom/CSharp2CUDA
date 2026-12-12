namespace Supprocom.CSharp2CUDA;

/// <summary>How a <see cref="CudaParameterAttribute"/> field is compiled.</summary>
public enum CudaParameterMode
{
    /// <summary>The value is emitted as a literal.</summary>
    Baked = 0,

    /// <summary>The value lives in a <c>__constant__</c> symbol the host sets.</summary>
    Runtime = 1
}
