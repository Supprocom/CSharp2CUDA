namespace Supprocom.CSharp2CUDA;

/// <summary>
/// Marks a static field of a translation class as a specialization parameter. On the CPU it is an ordinary
/// static field. On the device it is a compile-time constant supplied by <see cref="CudaTranspilationOptions.Specializations"/>
/// or its constant initializer.
/// </summary>
[AttributeUsage(AttributeTargets.Field, Inherited = false)]
public sealed class CudaParameterAttribute : Attribute
{
}
