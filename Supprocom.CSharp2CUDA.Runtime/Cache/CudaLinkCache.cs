using System.Collections.Immutable;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Supprocom.CSharp2CUDA.Runtime;

/// <summary>
/// Caches <see cref="CudaLinker"/> results in a <see cref="CudaCacheStore"/>. The key covers each input image's
/// kind and bytes, the link options that change the output, the device compute capability and the driver identity.
/// Raises a Link stage event with CacheHit set.
/// </summary>
public sealed class CudaLinkCache
{
    private const string Schema = "csharp2cuda-link-v1";

    private readonly CudaCacheStore store;
    private readonly CudaRuntimeEvents? events;

    /// <summary>Creates a link cache over a store.</summary>
    public CudaLinkCache(CudaCacheStore store, CudaRuntimeEvents? events = null)
    {
        this.store = store;
        this.events = events;
    }

    /// <summary>Returns the cached linked cubin for the inputs, or links and caches it.</summary>
    public ImmutableArray<byte> Link(
        CudaContext context,
        IReadOnlyList<CudaCompiledImage> images,
        CudaLinkOptions options)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(images);
        ArgumentNullException.ThrowIfNull(options);
        var driver = CudaLibraries.EnsureLoaded().Driver!;
        var (major, minor) = context.Device.ComputeCapability;
        var identity = new CudaLinkIdentity(major, minor, driver.Version, driver.FileSha256);
        var timer = Stopwatch.StartNew();
        var hit = true;
        var bytes = store.GetOrAdd(
            ComputeKey(images, options, identity),
            "link",
            () =>
            {
                hit = false;
                using var linker = CudaLinker.Create(context, options);
                foreach (var image in images)
                    linker.Add(image);
                return [.. linker.Complete()];
            });
        events?.Publish(new CudaStageEvent(CudaStage.Link, "link", timer.Elapsed, hit));
        return ImmutableCollectionsMarshal.AsImmutableArray(bytes);
    }

    internal static CudaCacheKey ComputeKey(
        IReadOnlyList<CudaCompiledImage> images,
        CudaLinkOptions options,
        CudaLinkIdentity identity)
    {
        var builder = new CudaCacheKeyBuilder(Schema).Add("image-count", images.Count);
        foreach (var image in images)
        {
            _ = builder.Add("image-kind", image.Kind.ToString());
            _ = builder.Add("image-sha256", SHA256.HashData(image.Bytes.AsSpan()));
        }
        return builder
            .Add("max-registers", options.MaxRegisters)
            .Add("optimization-level", options.OptimizationLevel)
            .Add("capability-major", identity.CapabilityMajor)
            .Add("capability-minor", identity.CapabilityMinor)
            .Add("driver-version", identity.DriverVersion)
            .Add("driver-sha256", identity.DriverFileSha256)
            .Build();
    }
}
