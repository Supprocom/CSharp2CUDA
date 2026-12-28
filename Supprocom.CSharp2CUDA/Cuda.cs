namespace Supprocom.CSharp2CUDA;

public static class Cuda
{
    public static ulong GlobalTimer() => throw ManagedExecutionException();

    /// <summary>Requests default unrolling for the loop directly following this call. Does nothing on the CPU.</summary>
    public static void Unroll() { }

    /// <summary>Requests unrolling the loop directly following this call by <paramref name="count"/>. Does nothing on the CPU.</summary>
    /// <param name="count">The compile-time unroll factor (1 or more).</param>
    public static void Unroll(int count) => _ = count;

    /// <summary>Allows the loop directly following this call to run its iterations in any order. Does nothing on the CPU.</summary>
    public static void AnyOrder() { }

    private static InvalidOperationException ManagedExecutionException() =>
        new("CUDA intrinsics are available only during C# to CUDA transpilation.");
}
