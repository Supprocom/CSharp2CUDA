namespace Supprocom.CSharp2CUDA;

/// <summary>Emits <c>const __grid_constant__</c> on a kernel <c>in</c> parameter passed by value.</summary>
[AttributeUsage(AttributeTargets.Parameter, AllowMultiple = false, Inherited = false)]
public sealed class CudaGridConstantAttribute : Attribute;
