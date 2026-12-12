namespace Supprocom.CSharp2CUDA.Runtime;

// The CUDA type strings the translator emits for the primitive parameter types.
internal static class CudaTypeNames
{
    internal static string? For(Type type) =>
        type == typeof(bool) ? "bool"
        : type == typeof(sbyte) ? "signed char"
        : type == typeof(byte) ? "unsigned char"
        : type == typeof(short) ? "short"
        : type == typeof(ushort) || type == typeof(char) ? "unsigned short"
        : type == typeof(int) ? "int"
        : type == typeof(uint) ? "unsigned int"
        : type == typeof(long) ? "long long"
        : type == typeof(ulong) ? "unsigned long long"
        : type == typeof(float) ? "float"
        : type == typeof(double) ? "double"
        : null;
}
