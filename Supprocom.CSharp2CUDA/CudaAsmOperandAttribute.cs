namespace Supprocom.CSharp2CUDA;

/// <summary>Specifies the PTX operand constraint for a parameter of a <see cref="CudaAsmAttribute"/> method.</summary>
/// <param name="constraint">The PTX operand constraint string.</param>
[AttributeUsage(AttributeTargets.Parameter, AllowMultiple = false, Inherited = false)]
public sealed class CudaAsmOperandAttribute(string constraint) : Attribute
{
    /// <summary>Gets the PTX operand constraint string.</summary>
    public string Constraint { get; } = constraint;
}
