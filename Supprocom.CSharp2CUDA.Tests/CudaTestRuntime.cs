using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace Supprocom.CSharp2CUDA.Tests;

internal sealed unsafe class CudaTestRuntime : IDisposable
{
    private const int ComputeCapabilityMajorAttribute = 75;
    private const int ComputeCapabilityMinorAttribute = 76;
    private const uint ContextMapHost = 8;
    private const uint HostAllocatePortable = 1;
    private const uint HostAllocateDeviceMap = 2;
    private static readonly Lock InitializationLock = new();
    private static bool initialized;
    private static bool cudaAbsent;
    private static nint nvrtcHandle;
    private static nint driverHandle;
    private static string nvrtcLibraryName = string.Empty;
    private static string driverLibraryName = "nvcuda.dll";
    private static string unavailableReason = "CUDA initialization did not run.";
    private readonly nint context;
    private readonly nint module;
    private bool disposed;

    private CudaTestRuntime(params byte[][] ptxUnits)
    {
        Require(cuDeviceGet(out var device, 0), "cuDeviceGet");
        Require(cuCtxCreate(out context, ContextMapHost, device), "cuCtxCreate");
        try
        {
            var image = ptxUnits.Length == 1 ? ptxUnits[0] : LinkPtx(ptxUnits);
            Require(cuModuleLoadData(out module, image), "cuModuleLoadData");
        }
        catch
        {
            _ = cuCtxDestroy(context);
            throw;
        }
    }

    public static bool IsAvailable(out string reason)
    {
        EnsureInitialized();
        reason = unavailableReason;
        return nvrtcHandle != 0 && string.IsNullOrEmpty(unavailableReason);
    }

    // True only where there is nothing of CUDA to test with: neither NVRTC nor a driver library was found, and
    // none was configured. Only then are the tests skipped. A part of CUDA that is there and does not work, or a
    // part that is missing beside one that is there, fails them with the reason.
    public static bool IsAbsent(out string reason)
    {
        EnsureInitialized();
        reason = unavailableReason;
        return cudaAbsent;
    }

    public static CudaTestRuntime Create(string cudaSource)
    {
        EnsureInitialized();
        if (!IsAvailable(out var reason))
            throw new InvalidOperationException(reason);
        return new CudaTestRuntime(CompilePtx(cudaSource));
    }

    public static CudaTestRuntime CreateLinked(params string[] cudaSources)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(cudaSources.Length, 2, nameof(cudaSources));
        EnsureInitialized();
        if (!IsAvailable(out var reason))
            throw new InvalidOperationException(reason);
        var units = cudaSources.Select((source, index) =>
            CompilePtx(source, $"csharp2cuda-linked-{index}.cu", true)).ToArray();
        return new CudaTestRuntime(units);
    }

    public ulong Allocate<T>(ReadOnlySpan<T> values) where T : unmanaged
    {
        SetCurrent();
        var bytes = checked(values.Length * Unsafe.SizeOf<T>());
        Require(cuMemAlloc(out var pointer, (nuint)bytes), "cuMemAlloc");
        try
        {
            fixed (T* source = values)
                Require(cuMemcpyHtoD(pointer, (nint)source, (nuint)bytes), "cuMemcpyHtoD");
            return pointer;
        }
        catch
        {
            _ = cuMemFree(pointer);
            throw;
        }
    }

    public T[] Read<T>(ulong pointer, int length) where T : unmanaged
    {
        SetCurrent();
        var result = new T[length];
        var bytes = checked(length * Unsafe.SizeOf<T>());
        fixed (T* destination = result)
            Require(cuMemcpyDtoH((nint)destination, pointer, (nuint)bytes), "cuMemcpyDtoH");
        return result;
    }

    public void Free(ulong pointer)
    {
        SetCurrent();
        Require(cuMemFree(pointer), "cuMemFree");
    }

    public MappedInt32Memory AllocateMappedInt32(int length)
    {
        SetCurrent();
        var bytes = checked(length * sizeof(int));
        Require(
            cuMemHostAlloc(
                out var hostPointer,
                (nuint)bytes,
                HostAllocatePortable | HostAllocateDeviceMap),
            "cuMemHostAlloc");
        try
        {
            new Span<byte>((void*)hostPointer, bytes).Clear();
            Require(
                cuMemHostGetDevicePointer(out var devicePointer, hostPointer, 0),
                "cuMemHostGetDevicePointer");
            return new MappedInt32Memory(hostPointer, devicePointer, length);
        }
        catch
        {
            _ = cuMemFreeHost(hostPointer);
            throw;
        }
    }

    public MappedMemory AllocateMappedMemory(int byteLength)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(byteLength);
        SetCurrent();
        Require(
            cuMemHostAlloc(
                out var hostPointer,
                (nuint)byteLength,
                HostAllocatePortable | HostAllocateDeviceMap),
            "cuMemHostAlloc");
        try
        {
            new Span<byte>((void*)hostPointer, byteLength).Clear();
            Require(
                cuMemHostGetDevicePointer(out var devicePointer, hostPointer, 0),
                "cuMemHostGetDevicePointer");
            return new MappedMemory(hostPointer, devicePointer, byteLength);
        }
        catch
        {
            _ = cuMemFreeHost(hostPointer);
            throw;
        }
    }

    public void Launch(
        string functionName,
        uint gridSize,
        uint blockSize,
        uint dynamicSharedBytes,
        params ulong[] arguments)
    {
        LaunchOnStream(functionName, gridSize, blockSize, dynamicSharedBytes, arguments);
        Synchronize();
    }

    public void LaunchOnStream(
        string functionName,
        uint gridSize,
        uint blockSize,
        uint dynamicSharedBytes,
        params ulong[] arguments)
    {
        SetCurrent();
        Require(cuModuleGetFunction(out var function, module, functionName), "cuModuleGetFunction");
        var values = stackalloc ulong[Math.Max(1, arguments.Length)];
        var pointers = stackalloc nint[Math.Max(1, arguments.Length)];
        for (var index = 0; index < arguments.Length; index++)
        {
            values[index] = arguments[index];
            pointers[index] = (nint)(values + index);
        }
        Require(
            cuLaunchKernel(
                function,
                gridSize,
                1,
                1,
                blockSize,
                1,
                1,
                dynamicSharedBytes,
                0,
                (nint)pointers,
                0),
            "cuLaunchKernel");
    }

    public void Synchronize()
    {
        SetCurrent();
        Require(cuCtxSynchronize(), "cuCtxSynchronize");
    }

    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;
        _ = cuCtxSetCurrent(context);
        _ = cuModuleUnload(module);
        _ = cuCtxDestroy(context);
    }

    [System.Diagnostics.CodeAnalysis.SuppressMessage("Design", "CA1031:Do not catch general exception types", Justification = "Hardware discovery reports optional CUDA runtime unavailability to the test attributes; required hardware runs independently enforce zero skips.")]
    private static void EnsureInitialized()
    {
        lock (InitializationLock)
        {
            if (initialized)
                return;
            initialized = true;
            try
            {
                if (!TryLoadNvrtc(out nvrtcHandle, out unavailableReason))
                {
                    cudaAbsent = !IsCudaConfigured() && !HasDriverLibrary();
                    return;
                }
                if (!OperatingSystem.IsWindows()
                    && !TryLoadDriver(out driverHandle, out unavailableReason))
                {
                    nvrtcHandle = 0;
                    return;
                }
                NativeLibrary.SetDllImportResolver(
                    typeof(CudaTestRuntime).Assembly,
                    ResolveLibrary);
                Require(cuInit(0), "cuInit");
                Require(cuDeviceGet(out var device, 0), "cuDeviceGet");
                Require(
                    cuDeviceGetAttribute(
                        out _,
                        ComputeCapabilityMajorAttribute,
                        device),
                    "cuDeviceGetAttribute");
                unavailableReason = string.Empty;
            }
            catch (Exception exception)
            {
                unavailableReason = $"CUDA tests are unavailable: {exception.Message}";
                nvrtcHandle = 0;
            }
        }
    }

    public static string DescribeLibraries()
    {
        EnsureInitialized();
        if (!IsAvailable(out var reason))
            return reason;
        Require(cuDriverGetVersion(out var driverVersion), "cuDriverGetVersion");
        Require(nvrtcVersion(out var nvrtcMajor, out var nvrtcMinor), "nvrtcVersion");
        return string.Create(
            System.Globalization.CultureInfo.InvariantCulture,
            $"driver library {driverLibraryName}, CUDA driver API {driverVersion}; "
            + $"NVRTC library {nvrtcLibraryName}, version {nvrtcMajor}.{nvrtcMinor}");
    }

    public static bool TryGetVersions(out int driverVersion, out int nvrtcMajor, out int nvrtcMinor)
    {
        driverVersion = 0;
        nvrtcMajor = 0;
        nvrtcMinor = 0;
        EnsureInitialized();
        return IsAvailable(out _)
            && cuDriverGetVersion(out driverVersion) == 0
            && nvrtcVersion(out nvrtcMajor, out nvrtcMinor) == 0;
    }

    private static bool IsCudaConfigured()
    {
        string[] variables =
        [
            "CSHARP2CUDA_NVRTC_LIBRARY",
            "CSHARP2CUDA_CUDA_NATIVE_DIRECTORY",
            "CSHARP2CUDA_CUDA_DRIVER_LIBRARY"
        ];
        return variables.Any(static name => !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(name)));
    }

    private static bool HasDriverLibrary() => OperatingSystem.IsWindows()
        ? NativeLibrary.TryLoad("nvcuda.dll", out _)
        : TryLoadDriver(out _, out _);

    private static bool TryLoadDriver(out nint handle, out string reason)
    {
        var candidates = new List<string>();
        var configuredLibrary = Environment.GetEnvironmentVariable(
            "CSHARP2CUDA_CUDA_DRIVER_LIBRARY");
        if (!string.IsNullOrWhiteSpace(configuredLibrary))
            candidates.Add(configuredLibrary);
        candidates.Add("libcuda.so.1");
        candidates.Add("libcuda.so");

        foreach (ref readonly var candidate in CollectionsMarshal.AsSpan(candidates))
        {
            if (NativeLibrary.TryLoad(candidate, out handle))
            {
                driverLibraryName = candidate;
                reason = string.Empty;
                return true;
            }
        }

        handle = 0;
        reason = "CUDA tests are unavailable: the CUDA driver library (libcuda.so.1) was not found.";
        return false;
    }

    private static bool TryLoadNvrtc(out nint handle, out string reason)
    {
        var candidates = new List<string>();
        var configuredLibrary = Environment.GetEnvironmentVariable(
            "CSHARP2CUDA_NVRTC_LIBRARY");
        if (!string.IsNullOrWhiteSpace(configuredLibrary))
            candidates.Add(configuredLibrary);

        var configuredDirectory = Environment.GetEnvironmentVariable(
            "CSHARP2CUDA_CUDA_NATIVE_DIRECTORY");
        if (!string.IsNullOrWhiteSpace(configuredDirectory))
        {
            candidates.Add(Path.Combine(configuredDirectory, "nvrtc64_120_0.dll"));
            candidates.Add(Path.Combine(configuredDirectory, "libnvrtc.so.12"));
            candidates.Add(Path.Combine(configuredDirectory, "libnvrtc.so"));
        }

        if (OperatingSystem.IsWindows())
        {
            var packageRoot = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                ".nuget",
                "packages");
            AddPackageCandidates(packageRoot, "nvrtc64_120_0.dll", candidates);
            AddNativeDirectoriesToPath(packageRoot);
        }
        else
        {
            candidates.Add("libnvrtc.so.13");
            candidates.Add("libnvrtc.so.12");
            candidates.Add("libnvrtc.so");
        }

        foreach (var candidate in candidates.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (NativeLibrary.TryLoad(candidate, out handle))
            {
                nvrtcLibraryName = candidate;
                reason = string.Empty;
                return true;
            }
        }

        handle = 0;
        reason = "CUDA tests are unavailable because NVRTC was not found.";
        return false;
    }

    private static void AddPackageCandidates(
        string packageRoot,
        string fileName,
        List<string> candidates)
    {
        if (!Directory.Exists(packageRoot))
            return;
        foreach (var file in Directory.EnumerateFiles(
                     packageRoot,
                     fileName,
                     SearchOption.AllDirectories))
        {
            candidates.Add(file);
        }
    }

    private static void AddNativeDirectoriesToPath(string packageRoot)
    {
        if (!Directory.Exists(packageRoot))
            return;
        var directories = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var pattern in new[] { "nvrtc-builtins*.dll", "nvJitLink*.dll" })
        {
            foreach (var file in Directory.EnumerateFiles(
                         packageRoot,
                         pattern,
                         SearchOption.AllDirectories))
            {
                directories.Add(Path.GetDirectoryName(file) ??
                    throw new InvalidOperationException($"'{file}' has no directory."));
            }
        }
        if (directories.Count == 0)
            return;
        var currentPath = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
        Environment.SetEnvironmentVariable(
            "PATH",
            string.Join(Path.PathSeparator, directories) + Path.PathSeparator + currentPath);
    }

    private static nint ResolveLibrary(
        string libraryName,
        System.Reflection.Assembly assembly,
        DllImportSearchPath? searchPath)
    {
        _ = assembly;
        _ = searchPath;
        if (string.Equals(libraryName, "nvrtc64_120_0.dll", StringComparison.Ordinal))
            return nvrtcHandle;
        return string.Equals(libraryName, "nvcuda.dll", StringComparison.Ordinal) ? driverHandle : 0;
    }

    private static byte[] CompilePtx(
        string source,
        string programName = "csharp2cuda-tests.cu",
        bool relocatable = false)
    {
        Require(
            nvrtcCreateProgram(out var program, source, programName, 0, 0, 0),
            "nvrtcCreateProgram");
        try
        {
            Require(cuDeviceGet(out var device, 0), "cuDeviceGet");
            Require(
                cuDeviceGetAttribute(
                    out var major,
                    ComputeCapabilityMajorAttribute,
                    device),
                "cuDeviceGetAttribute");
            Require(
                cuDeviceGetAttribute(
                    out var minor,
                    ComputeCapabilityMinorAttribute,
                    device),
                "cuDeviceGetAttribute");
            var options = new List<string>
            {
                $"--gpu-architecture=compute_{major}{minor}",
                "--std=c++17",
                "--fmad=false",
                "--prec-div=true",
                "--prec-sqrt=true"
            };
            if (relocatable)
                options.Add("--relocatable-device-code=true");
            var result = WithUtf8StringArray(options, (pointers, count) =>
                nvrtcCompileProgram(program, count, pointers));
            if (result != 0)
            {
                throw new InvalidOperationException(
                    $"nvrtcCompileProgram failed with result {result}. {GetProgramLog(program)}");
            }
            Require(nvrtcGetPTXSize(program, out var size), "nvrtcGetPTXSize");
            var ptx = GC.AllocateUninitializedArray<byte>(checked((int)size));
            Require(nvrtcGetPTX(program, ptx), "nvrtcGetPTX");
            return ptx;
        }
        finally
        {
            _ = nvrtcDestroyProgram(ref program);
        }
    }

    private static byte[] LinkPtx(byte[][] units)
    {
        Require(cuLinkCreate(0, 0, 0, out var state), "cuLinkCreate");
        try
        {
            for (var index = 0; index < units.Length; index++)
            {
                fixed (byte* data = units[index])
                {
                    Require(
                        cuLinkAddData(
                            state,
                            1,
                            (nint)data,
                            (nuint)units[index].Length,
                            $"csharp2cuda-linked-{index}.ptx",
                            0,
                            0,
                            0),
                        "cuLinkAddData");
                }
            }
            Require(cuLinkComplete(state, out var image, out var size), "cuLinkComplete");
            return new ReadOnlySpan<byte>((void*)image, checked((int)size)).ToArray();
        }
        finally
        {
            _ = cuLinkDestroy(state);
        }
    }

    private static string GetProgramLog(nint program)
    {
        _ = nvrtcGetProgramLogSize(program, out var size);
        var bytes = new byte[checked((int)size)];
        _ = nvrtcGetProgramLog(program, bytes);
        return Encoding.UTF8.GetString(bytes).TrimEnd('\0');
    }

    internal static TResult WithUtf8StringArray<TResult>(
        IReadOnlyList<string> values,
        Func<nint, int, TResult> invoke)
    {
        var nativeStrings = new nint[values.Count];
        try
        {
            for (var index = 0; index < nativeStrings.Length; index++)
                nativeStrings[index] = Marshal.StringToCoTaskMemUTF8(values[index]);

            fixed (nint* pointers = nativeStrings)
                return invoke((nint)pointers, nativeStrings.Length);
        }
        finally
        {
            foreach (var pointer in nativeStrings)
            {
                if (pointer != 0)
                    Marshal.FreeCoTaskMem(pointer);
            }
        }
    }

    private void SetCurrent() => Require(cuCtxSetCurrent(context), "cuCtxSetCurrent");

    private static void Require(int result, string operation)
    {
        if (result != 0)
            throw new InvalidOperationException($"{operation} failed with result {result}.");
    }

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvrtc64_120_0.dll", CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
#pragma warning disable CA2101 // NVRTC's UTF-8 parameters are explicitly marshaled; CA2101 does not recognize LPUTF8Str.
    private static extern int nvrtcCreateProgram(
        out nint program,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string source,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
        int headerCount,
        nint headers,
        nint includeNames);
#pragma warning restore CA2101

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvrtc64_120_0.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvrtcCompileProgram(
        nint program,
        int optionCount,
        nint options);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvrtc64_120_0.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvrtcGetPTXSize(nint program, out nuint size);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvrtc64_120_0.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvrtcGetPTX(nint program, byte[] ptx);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvrtc64_120_0.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvrtcGetProgramLogSize(nint program, out nuint size);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvrtc64_120_0.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvrtcGetProgramLog(nint program, byte[] log);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvrtc64_120_0.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvrtcDestroyProgram(ref nint program);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvrtc64_120_0.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvrtcVersion(out int major, out int minor);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuDriverGetVersion(out int version);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuInit(uint flags);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuDeviceGet(out int device, int ordinal);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuDeviceGetAttribute(out int value, int attribute, int device);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", EntryPoint = "cuCtxCreate_v2", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuCtxCreate(out nint context, uint flags, int device);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", EntryPoint = "cuCtxDestroy_v2", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuCtxDestroy(nint context);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuCtxSetCurrent(nint context);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuCtxSynchronize();

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuModuleLoadData(out nint module, byte[] image);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
#pragma warning disable CA2101 // CUDA names are UTF-8 and carry explicit LPUTF8Str marshaling.
    private static extern int cuModuleGetFunction(out nint function, nint module, [MarshalAs(UnmanagedType.LPUTF8Str)] string name);
#pragma warning restore CA2101

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuModuleUnload(nint module);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", EntryPoint = "cuLinkCreate_v2", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuLinkCreate(
        uint optionCount,
        nint options,
        nint optionValues,
        out nint state);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", EntryPoint = "cuLinkAddData_v2", CallingConvention = CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
#pragma warning disable CA2101 // CUDA names are UTF-8 and carry explicit LPUTF8Str marshaling.
    private static extern int cuLinkAddData(
        nint state,
        int inputType,
        nint data,
        nuint size,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
        uint optionCount,
        nint options,
        nint optionValues);
#pragma warning restore CA2101

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuLinkComplete(nint state, out nint image, out nuint size);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuLinkDestroy(nint state);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", EntryPoint = "cuMemAlloc_v2", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuMemAlloc(out ulong devicePointer, nuint bytes);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", EntryPoint = "cuMemFree_v2", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuMemFree(ulong devicePointer);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", EntryPoint = "cuMemcpyHtoD_v2", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuMemcpyHtoD(ulong destination, nint source, nuint bytes);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", EntryPoint = "cuMemcpyDtoH_v2", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuMemcpyDtoH(nint destination, ulong source, nuint bytes);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuMemHostAlloc(out nint pointer, nuint bytes, uint flags);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", EntryPoint = "cuMemHostGetDevicePointer_v2", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuMemHostGetDevicePointer(
        out ulong devicePointer,
        nint hostPointer,
        uint flags);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuMemFreeHost(nint pointer);

    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    [DllImport("nvcuda.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int cuLaunchKernel(
        nint function,
        uint gridX,
        uint gridY,
        uint gridZ,
        uint blockX,
        uint blockY,
        uint blockZ,
        uint sharedMemoryBytes,
        nint stream,
        nint kernelParameters,
        nint extra);

    internal sealed class MappedInt32Memory(nint hostPointer, ulong devicePointer, int length) :
        IDisposable
    {
        private bool disposed;

        public ulong DevicePointer { get; } = devicePointer;

        public int Read(int index)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(index);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, length);
            return Volatile.Read(ref Unsafe.AsRef<int>((void*)(hostPointer + index * sizeof(int))));
        }

        public bool WaitForValue(int index, int expected, TimeSpan timeout)
        {
            var stopwatch = Stopwatch.StartNew();
            while (stopwatch.Elapsed < timeout)
            {
                if (Read(index) == expected)
                    return true;
                Thread.SpinWait(64);
            }
            return false;
        }

        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;
            _ = cuMemFreeHost(hostPointer);
        }
    }

    internal sealed class MappedMemory(nint hostPointer, ulong devicePointer, int byteLength) :
        IDisposable
    {
        private bool disposed;

        public ulong DevicePointer { get; } = devicePointer;

        public int ReadInt32(int byteOffset)
        {
            ValidateAccess(byteOffset, sizeof(int));
            return Volatile.Read(ref Unsafe.AsRef<int>((void*)(hostPointer + byteOffset)));
        }

        public ulong ReadUInt64(int byteOffset)
        {
            ValidateAccess(byteOffset, sizeof(ulong));
            return unchecked((ulong)Volatile.Read(
                ref Unsafe.AsRef<long>((void*)(hostPointer + byteOffset))));
        }

        public void WriteInt32(int byteOffset, int value)
        {
            ValidateAccess(byteOffset, sizeof(int));
            Volatile.Write(ref Unsafe.AsRef<int>((void*)(hostPointer + byteOffset)), value);
        }

        public void WriteUInt64(int byteOffset, ulong value)
        {
            ValidateAccess(byteOffset, sizeof(ulong));
            Volatile.Write(
                ref Unsafe.AsRef<long>((void*)(hostPointer + byteOffset)),
                unchecked((long)value));
        }

        public bool WaitForInt32(int byteOffset, int expected, TimeSpan timeout)
        {
            var stopwatch = Stopwatch.StartNew();
            while (stopwatch.Elapsed < timeout)
            {
                if (ReadInt32(byteOffset) == expected)
                    return true;
                Thread.SpinWait(64);
            }
            return false;
        }

        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;
            _ = cuMemFreeHost(hostPointer);
        }

        private void ValidateAccess(int byteOffset, int size)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(byteOffset);
            if (byteOffset > byteLength - size || byteOffset % size != 0)
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
        }
    }
}
