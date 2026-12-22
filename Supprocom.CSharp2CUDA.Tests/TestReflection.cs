using System.Reflection;

namespace Supprocom.CSharp2CUDA.Tests;

// Lookups in assemblies that a test compiled itself. A missing name fails the test and says what is missing.
internal static class TestReflection
{
    public static Type RequireType(this Assembly assembly, string name) =>
        assembly.GetType(name) ??
        throw new InvalidOperationException($"The assembly '{assembly.FullName}' has no type '{name}'.");

    public static MethodInfo RequireMethod(this Type type, string name) =>
        type.GetMethod(name) ??
        throw new InvalidOperationException($"The type '{type}' has no public method '{name}'.");

    public static MethodInfo RequireMethod(this Type type, string name, BindingFlags flags) =>
        type.GetMethod(name, flags) ??
        throw new InvalidOperationException($"The type '{type}' has no method '{name}' ({flags}).");
}
