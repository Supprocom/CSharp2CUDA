using System.Collections.Immutable;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaLibraries
{
    private const string NvrtcEnvironmentVariable = "CSHARP2CUDA_NVRTC_LIBRARY";
    private const string DriverEnvironmentVariable = "CSHARP2CUDA_CUDA_DRIVER_LIBRARY";

    private static readonly Lock Gate = new();
    private static CudaLibraries? instance;
    private static CudaLibraryOptions? instanceOptions;
    private static nint nvrtcHandle;
    private static nint driverHandle;

    static CudaLibraries()
    {
        NativeLibrary.SetDllImportResolver(typeof(CudaLibraries).Assembly, ResolveLogicalName);
    }

    private CudaLibraries(
        CudaNvrtcLibraryInfo nvrtc,
        CudaDriverLibraryInfo? driver,
        ImmutableArray<string> searchedNames)
    {
        Nvrtc = nvrtc;
        Driver = driver;
        SearchedNames = searchedNames;
    }

    public CudaNvrtcLibraryInfo Nvrtc { get; }
    public CudaDriverLibraryInfo? Driver { get; }
    public ImmutableArray<string> SearchedNames { get; }

    public static CudaLibraries Load(CudaLibraryOptions? options = null)
    {
        var requested = options ?? new CudaLibraryOptions();
        lock (Gate)
        {
            if (instance is not null)
            {
                if (instanceOptions is null || !instanceOptions.Matches(requested))
                {
                    throw new InvalidOperationException(
                        $"CudaLibraries is already loaded with ({instanceOptions?.Describe()}); "
                        + $"the requested options ({requested.Describe()}) conflict.");
                }
                return instance;
            }
            instance = Create(requested);
            instanceOptions = requested;
            return instance;
        }
    }

    internal static CudaLibraries EnsureLoaded()
    {
        lock (Gate)
        {
            return instance ?? Load();
        }
    }

    internal static ImmutableArray<string> NvrtcCandidates(string? overridePath)
    {
        var names = ImmutableArray.CreateBuilder<string>();
        AddOverride(names, overridePath, NvrtcEnvironmentVariable);
        if (OperatingSystem.IsWindows())
        {
            names.Add("nvrtc64_130_0.dll");
            names.Add("nvrtc64_120_0.dll");
        }
        else
        {
            names.Add("libnvrtc.so.13");
            names.Add("libnvrtc.so.12");
            names.Add("libnvrtc.so");
        }
        return names.ToImmutable();
    }

    internal static ImmutableArray<string> DriverCandidates(string? overridePath)
    {
        var names = ImmutableArray.CreateBuilder<string>();
        AddOverride(names, overridePath, DriverEnvironmentVariable);
        if (OperatingSystem.IsWindows())
        {
            names.Add("nvcuda.dll");
        }
        else
        {
            names.Add("libcuda.so.1");
            names.Add("libcuda.so");
        }
        return names.ToImmutable();
    }

    internal static (nint Handle, string Name) LoadFirst(
        string library,
        ImmutableArray<string> candidates,
        List<string>? searched = null)
    {
        foreach (var candidate in candidates)
        {
            searched?.Add(candidate);
            if (NativeLibrary.TryLoad(candidate, out var handle))
                return (handle, candidate);
        }
        throw new CudaLibraryNotFoundException(library, candidates);
    }

    private static void AddOverride(
        ImmutableArray<string>.Builder names,
        string? overridePath,
        string environmentVariable)
    {
        var value = overridePath ?? Environment.GetEnvironmentVariable(environmentVariable);
        if (!string.IsNullOrWhiteSpace(value))
            names.Add(value);
    }

    private static nint ResolveLogicalName(
        string libraryName,
        Assembly assembly,
        DllImportSearchPath? searchPath) =>
        libraryName switch
        {
            NvrtcNative.Library => Volatile.Read(ref nvrtcHandle),
            DriverNative.Library => Volatile.Read(ref driverHandle),
            _ => 0,
        };

    private static CudaLibraries Create(CudaLibraryOptions options)
    {
        var searched = new List<string>();
        var (nvrtcLoaded, _) = LoadFirst(
            "NVRTC",
            NvrtcCandidates(options.NvrtcLibrary),
            searched);
        Volatile.Write(ref nvrtcHandle, nvrtcLoaded);
        var nvrtc = DescribeNvrtc(nvrtcLoaded);

        CudaDriverLibraryInfo? driver = null;
        if (options.LoadDriver)
        {
            var (driverLoaded, _) = LoadFirst(
                "CUDA driver",
                DriverCandidates(options.DriverLibrary),
                searched);
            Volatile.Write(ref driverHandle, driverLoaded);
            driver = DescribeDriver(driverLoaded);
        }
        return new CudaLibraries(nvrtc, driver, [.. searched]);
    }

    private static CudaNvrtcLibraryInfo DescribeNvrtc(nint handle)
    {
        var result = NvrtcNative.Version(out var major, out var minor);
        if (result != 0)
        {
            throw new CudaCompileException(
                "nvrtcVersion",
                string.Empty,
                [],
                result,
                "unknown");
        }
        var path = ResolvePath(handle, "nvrtcVersion");
        var builtinsPath = FindBuiltins(path, major, minor);
        return new CudaNvrtcLibraryInfo(
            path,
            major,
            minor,
            HashFile(path),
            builtinsPath,
            builtinsPath is null ? null : HashFile(builtinsPath));
    }

    private static CudaDriverLibraryInfo DescribeDriver(nint handle)
    {
        CudaDriverException.Require(DriverNative.DriverGetVersion(out var version), "cuDriverGetVersion");
        var path = ResolvePath(handle, "cuDriverGetVersion");
        return new CudaDriverLibraryInfo(path, version, HashFile(path));
    }

    private static string? FindBuiltins(string nvrtcPath, int major, int minor)
    {
        var directory = Path.GetDirectoryName(nvrtcPath);
        if (directory is null)
            return null;
        var candidate = Path.Combine(directory, $"libnvrtc-builtins.so.{major}.{minor}");
        return File.Exists(candidate) ? candidate : null;
    }

    private static string HashFile(string path)
    {
        using var stream = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    }

    private static string ResolvePath(nint handle, string exportName)
    {
        if (OperatingSystem.IsWindows())
        {
            Span<char> buffer = stackalloc char[4096];
            var length = LoaderNative.GetModuleFileName(handle, buffer, (uint)buffer.Length);
            return new string(buffer[..(int)length]);
        }
        var address = NativeLibrary.GetExport(handle, exportName);
        if (LoaderNative.DlAddr(address, out var info) == 0 || info.FileName == 0)
            throw new InvalidOperationException($"dladdr could not resolve the file that exports {exportName}.");
        return Marshal.PtrToStringUTF8(info.FileName)!;
    }
}
