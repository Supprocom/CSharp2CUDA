using System.Collections.Immutable;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace Supprocom.CSharp2CUDA.Runtime;

/// <summary>
/// Caches <see cref="CudaCompiler"/> results in a <see cref="CudaCacheStore"/>. The key covers the source, program
/// name, headers, the exact NVRTC option list, the target and the NVRTC identity. A hit returns an image equal to
/// the fresh one. Raises a Compile stage event with CacheHit set; do not also give the same sink to the compiler.
/// </summary>
public sealed class CudaCompileCache
{
    private const string Schema = "csharp2cuda-compile-v1";
    private const byte PayloadVersion = 1;

    private readonly ICudaCompilerBackend backend;
    private readonly CudaCacheStore store;
    private readonly CudaRuntimeEvents? events;

    /// <summary>Creates a cache in front of a compiler.</summary>
    public CudaCompileCache(CudaCompiler compiler, CudaCacheStore store, CudaRuntimeEvents? events = null)
        : this(new NvrtcCompilerBackend(compiler ?? throw new ArgumentNullException(nameof(compiler))), store, events)
    {
    }

    internal CudaCompileCache(ICudaCompilerBackend backend, CudaCacheStore store, CudaRuntimeEvents? events = null)
    {
        this.backend = backend;
        this.store = store;
        this.events = events;
    }

    /// <summary>Returns the cached image for the request, or compiles and caches it.</summary>
    public CudaCompiledImage Compile(CudaCompileRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var timer = Stopwatch.StartNew();
        var hit = true;
        var payload = store.GetOrAdd(
            ComputeKey(request, backend.Identity),
            "compile",
            () =>
            {
                hit = false;
                return Serialize(backend.Compile(request));
            });
        events?.Publish(new CudaStageEvent(CudaStage.Compile, request.ProgramName, timer.Elapsed, hit));
        return Deserialize(payload);
    }

    internal static CudaCacheKey ComputeKey(CudaCompileRequest request, CudaCompilerIdentity identity)
    {
        var builder = new CudaCacheKeyBuilder(Schema)
            .Add("source-sha256", SHA256.HashData(Encoding.UTF8.GetBytes(request.Source)))
            .Add("program-name", request.ProgramName)
            .Add("header-count", request.Headers.Length);
        foreach (var header in request.Headers)
        {
            _ = builder.Add("header-name", header.Name);
            _ = builder.Add("header-content", header.Content);
        }
        var options = CudaCompiler.BuildOptionList(request);
        _ = builder.Add("option-count", options.Count);
        foreach (var option in options)
            _ = builder.Add("option", option);
        return builder
            .Add("target-kind", request.Target.Kind.ToString())
            .Add("target-major", request.Target.Major)
            .Add("target-minor", request.Target.Minor)
            .Add("nvrtc-major", identity.NvrtcMajor)
            .Add("nvrtc-minor", identity.NvrtcMinor)
            .Add("nvrtc-file-sha256", identity.NvrtcFileSha256)
            .Add("nvrtc-builtins-sha256", identity.BuiltinsSha256 ?? "none")
            .Build();
    }

    private static byte[] Serialize(CudaCompiledImage image)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(PayloadVersion);
            writer.Write((byte)image.Kind);
            writer.Write((byte)image.Target.Kind);
            writer.Write(image.Target.Major);
            writer.Write(image.Target.Minor);
            writer.Write(image.Options.Length);
            foreach (var option in image.Options)
                writer.Write(option);
            writer.Write(image.Log);
            writer.Write(image.Bytes.Length);
            writer.Write(image.Bytes.AsSpan());
        }
        return stream.ToArray();
    }

    private static CudaCompiledImage Deserialize(byte[] payload)
    {
        using var reader = new BinaryReader(new MemoryStream(payload), Encoding.UTF8);
        _ = reader.ReadByte();
        var kind = (CudaImageKind)reader.ReadByte();
        var targetKind = (CudaTargetKind)reader.ReadByte();
        var major = reader.ReadInt32();
        var minor = reader.ReadInt32();
        var options = ImmutableArray.CreateBuilder<string>();
        var optionCount = reader.ReadInt32();
        for (var index = 0; index < optionCount; index++)
            options.Add(reader.ReadString());
        var log = reader.ReadString();
        var bytes = reader.ReadBytes(reader.ReadInt32());
        var target = targetKind == CudaTargetKind.Real ? CudaTarget.Real(major, minor) : CudaTarget.Virtual(major, minor);
        return new CudaCompiledImage(
            kind,
            ImmutableCollectionsMarshal.AsImmutableArray(bytes),
            log,
            options.ToImmutable(),
            target);
    }
}
