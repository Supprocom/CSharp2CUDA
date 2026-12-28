namespace Supprocom.CSharp2CUDA;

/// <summary>Emits <c>#pragma nv_mma_throughput</c> directly above a kernel's prototype and definition. Does nothing on the CPU.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CudaMmaThroughputAttribute : Attribute;
