namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaTarget
{
    private CudaTarget(CudaTargetKind kind, int major, int minor)
    {
        Kind = kind;
        Major = major;
        Minor = minor;
    }

    public CudaTargetKind Kind { get; }
    public int Major { get; }
    public int Minor { get; }

    public static CudaTarget Real(int major, int minor) => new(CudaTargetKind.Real, major, minor);

    public static CudaTarget Virtual(int major, int minor) => new(CudaTargetKind.Virtual, major, minor);

    public static CudaTarget HighestVirtual(CudaCompiler compiler)
    {
        ArgumentNullException.ThrowIfNull(compiler);
        var highest = 0;
        foreach (var architecture in compiler.SupportedArchitectures)
            highest = Math.Max(highest, architecture);
        return Virtual(highest / 10, highest % 10);
    }

    internal int Architecture => (Major * 10) + Minor;
}
