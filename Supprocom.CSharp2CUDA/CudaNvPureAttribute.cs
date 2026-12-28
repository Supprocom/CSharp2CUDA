namespace Supprocom.CSharp2CUDA;

/// <summary>Emits <c>__nv_pure__</c> on a device function. Does nothing on the CPU.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CudaNvPureAttribute : Attribute;
