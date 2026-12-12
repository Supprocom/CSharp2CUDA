using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Runtime;

public sealed unsafe class CudaDevice
{
    private const int ComputeCapabilityMajorAttribute = 75;
    private const int ComputeCapabilityMinorAttribute = 76;
    private const int NameBufferBytes = 256;

    private static readonly Lock InitializationGate = new();
    private static bool initialized;

    private CudaDevice(int handle, int ordinal, string name, (int Major, int Minor) computeCapability)
    {
        Handle = handle;
        Ordinal = ordinal;
        Name = name;
        ComputeCapability = computeCapability;
    }

    public static int Count
    {
        get
        {
            EnsureInitialized();
            CudaDriverException.Require(DriverNative.DeviceGetCount(out var count), "cuDeviceGetCount");
            return count;
        }
    }

    public int Ordinal { get; }
    public string Name { get; }
    public (int Major, int Minor) ComputeCapability { get; }
    internal int Handle { get; }

    public static CudaDevice Get(int ordinal)
    {
        EnsureInitialized();
        CudaDriverException.Require(DriverNative.DeviceGet(out var handle, ordinal), "cuDeviceGet");
        var buffer = stackalloc byte[NameBufferBytes];
        CudaDriverException.Require(
            DriverNative.DeviceGetName(buffer, NameBufferBytes, handle),
            "cuDeviceGetName");
        var name = Marshal.PtrToStringUTF8((nint)buffer) ?? string.Empty;
        CudaDriverException.Require(
            DriverNative.DeviceGetAttribute(out var major, ComputeCapabilityMajorAttribute, handle),
            "cuDeviceGetAttribute");
        CudaDriverException.Require(
            DriverNative.DeviceGetAttribute(out var minor, ComputeCapabilityMinorAttribute, handle),
            "cuDeviceGetAttribute");
        return new CudaDevice(handle, ordinal, name, (major, minor));
    }

    internal static void EnsureInitialized()
    {
        lock (InitializationGate)
        {
            if (initialized)
                return;
            _ = CudaLibraries.EnsureLoaded();
            CudaDriverException.Require(DriverNative.Init(0), "cuInit");
            initialized = true;
        }
    }
}
