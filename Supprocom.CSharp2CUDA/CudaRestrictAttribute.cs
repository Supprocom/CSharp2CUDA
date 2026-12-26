namespace Supprocom.CSharp2CUDA;

/// <summary>Emits <c>__restrict__</c> on a pointer parameter. Does nothing on the CPU.</summary>
[AttributeUsage(AttributeTargets.Parameter, AllowMultiple = false, Inherited = false)]
public sealed class CudaRestrictAttribute : Attribute;
