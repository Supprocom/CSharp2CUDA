namespace Supprocom.CSharp2CUDA;

/// <summary>Emits <c>__launch_bounds__</c> on a kernel. Does nothing on the CPU.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CudaLaunchBoundsAttribute : Attribute
{
    /// <summary>Initializes a new instance with <paramref name="maxThreadsPerBlock"/>.</summary>
    /// <param name="maxThreadsPerBlock">The maximum number of threads per block.</param>
    public CudaLaunchBoundsAttribute(int maxThreadsPerBlock)
    {
        MaxThreadsPerBlock = maxThreadsPerBlock;
    }

    /// <summary>Initializes a new instance with <paramref name="maxThreadsPerBlock"/> and <paramref name="minBlocksPerMultiprocessor"/>.</summary>
    /// <param name="maxThreadsPerBlock">The maximum number of threads per block.</param>
    /// <param name="minBlocksPerMultiprocessor">The minimum number of resident blocks per multiprocessor.</param>
    public CudaLaunchBoundsAttribute(int maxThreadsPerBlock, int minBlocksPerMultiprocessor)
    {
        MaxThreadsPerBlock = maxThreadsPerBlock;
        MinBlocksPerMultiprocessor = minBlocksPerMultiprocessor;
    }

    /// <summary>Initializes a new instance with <paramref name="maxThreadsPerBlock"/>, <paramref name="minBlocksPerMultiprocessor"/>, and <paramref name="maxBlocksPerCluster"/>.</summary>
    /// <param name="maxThreadsPerBlock">The maximum number of threads per block.</param>
    /// <param name="minBlocksPerMultiprocessor">The minimum number of resident blocks per multiprocessor.</param>
    /// <param name="maxBlocksPerCluster">The maximum number of blocks per cluster.</param>
    public CudaLaunchBoundsAttribute(
        int maxThreadsPerBlock,
        int minBlocksPerMultiprocessor,
        int maxBlocksPerCluster)
    {
        MaxThreadsPerBlock = maxThreadsPerBlock;
        MinBlocksPerMultiprocessor = minBlocksPerMultiprocessor;
        MaxBlocksPerCluster = maxBlocksPerCluster;
    }

    /// <summary>Gets the maximum number of threads per block.</summary>
    public int MaxThreadsPerBlock { get; }

    /// <summary>Gets the minimum number of resident blocks per multiprocessor, if specified.</summary>
    public int? MinBlocksPerMultiprocessor { get; }

    /// <summary>Gets the maximum number of blocks per cluster, if specified.</summary>
    public int? MaxBlocksPerCluster { get; }
}
