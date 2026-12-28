# Getting started with CSharp2CUDA

This guide shows how to create a compile-checked CUDA project.
It also explains class markers and manual file selection.

## Before you start

Install the .NET 10 SDK. Use Visual Studio 2026 or the `dotnet` command when you build the repository.

You do not need the CUDA toolkit to translate C# source. You need a CUDA toolchain later when you compile and run the generated `.cu` file.

Add the `Supprocom.CSharp2CUDA` package to a .NET 10 project. Add `Supprocom.CSharp2CUDA.Functions` when kernels use CUDA built-ins such as `threadIdx`, `__syncthreads`, or `atomicAdd`.

Add the package directly to each project that uses automatic build transpilation.

## Create a CUDA project

Create a class library project.
Set `TranspileToCUDA` to select the complete project for CUDA emission.

```xml
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net10.0</TargetFramework>
    <LangVersion>14.0</LangVersion>
    <Nullable>enable</Nullable>
    <AllowUnsafeBlocks>true</AllowUnsafeBlocks>
    <TranspileToCUDA>true</TranspileToCUDA>
    <TranspileToCUDAOutputPath>cuda/HelloCuda.cu</TranspileToCUDAOutputPath>
  </PropertyGroup>
</Project>
```

```bash
dotnet add package Supprocom.CSharp2CUDA
```

The project still passes through Roslyn compile checking.
Automatic transpilation uses that accepted compilation and its generated syntax
trees.
The build does not keep a managed assembly in its output directory.
It writes the selected `.cu` file relative to that directory.

## Create a translation unit

Create `HelloCuda.cs` in Visual Studio 2026.
The file is ordinary C# source, and the editor checks it as C#.

```csharp
using Supprocom.CSharp2CUDA;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

internal static unsafe class HelloCuda
{
    [CudaDevice]
    private static int Add(int left, int right)
    {
        return left + right;
    }

    [CudaGlobal(Name = "hello_kernel")]
    private static void Kernel(int* output)
    {
        output[(int)threadIdx.x] = Add((int)threadIdx.x, 1);
    }
}
```

This source defines one device function and one global function.
The global function writes the thread index plus one to the output
element at the thread index.

The `unsafe` modifier is required because the example uses an `int*`
parameter.
Pointer types provide the direct memory model that CUDA code needs.

## Build the CUDA project

Build the project in Visual Studio 2026 or with the .NET CLI.

```text
dotnet build -c Release
```

The build writes `cuda/HelloCuda.cu` below the assembly output directory.
Omit `TranspileToCUDAOutputPath` to use `<AssemblyName>.cu`.

A failed C# compilation stops before CUDA emission.
A CSharp2CUDA error also stops the build and removes the previous generated
output.

The compiler analyzer stages one intermediate payload during `CoreCompile`.
The build publishes that payload only after the compiler succeeds.
The build also checks the exact class marker in the managed compiler output.
A missing payload for a marked class produces `CS2CUDA023`.

The output path must identify a relative `.cu` file below the assembly output
directory.
An absolute path or directory traversal produces `CS2CUDA021`.
With `TranspileToCUDAOutputPath` set and `TranspileToCUDA` not true, the path
is not used (`CS2CUDA063`). A `TranspileToCUDA` value that is not a boolean is
read as false (`CS2CUDA051`).

## Mark a class or method in a managed project

Use `TranspileToCUDAAttribute` when the project must keep its managed assembly.
You can place `[TranspileToCUDA]` on a class containing explicit `[CudaGlobal]`
entry points, or directly on an ordinary static method:

```csharp
using Supprocom.CSharp2CUDA;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

[TranspileToCUDA("cuda/HelloCuda.cu")]
internal static unsafe class HelloCuda
{
    [CudaGlobal(Name = "hello_kernel")]
    private static void Kernel(int* output)
    {
        output[(int)threadIdx.x] = (int)threadIdx.x + 1;
    }
}
```

```csharp
using Supprocom.CSharp2CUDA;

internal static class NumericalWork
{
    [TranspileToCUDA]
    public static double Sum(double[] values)
    {
        double total = 0.0;
        Cuda.AnyOrder();
        for (int i = 0; i < values.Length; i++)
            total += values[i];
        return total;
    }
}
```

CSharp2CUDA makes a kernel of the method. The comment above the kernel says how to launch it and what its extra parameters are:
- `result` receives the method's return value.
- `memory` and `memory_length` are device memory for arrays, lists and sums. If it's too small, `error` says so.
- `error` has to be zero before the launch. Afterwards, `code` is 0, or the number of an exception in the comment's list.

A kernel that needs a cooperative launch is started with `cudaLaunchCooperativeKernel` or `cuLaunchCooperativeKernel`.

Place `Cuda.AnyOrder();` directly before a loop when its steps do not conflict.
Use `#pragma warning disable CS2CUDA052` to silence the sequential-loop notice:
- `CS2CUDA052` (Info): loop is not proven independent and runs in order.
- `CS2CUDA053` (Info): loop step depends on an earlier step and runs in order.
- `CS2CUDA054` (Error): `Cuda.AnyOrder()` placed on a loop with a proven dependency.
- `CS2CUDA062` (Info): floating-point sum loop keeps C#'s exact addition order because `Cuda.AnyOrder()` is not set.

Use `[TranspileToCUDA]` or `[TranspileToCUDA("")]` to select
`<AssemblyName>.cu`.
All marked classes and methods in a project form one module.
Their nonempty custom paths must match.

## Select files manually

Use `CudaTranspiler.TranspileFiles` to translate one or more C# files into a
single CUDA module.

```csharp
var result = CudaTranspiler.TranspileFiles(["HelloCuda.cs"]);
if (!result.Succeeded)
{
    foreach (var diagnostic in result.Diagnostics)
        Console.Error.WriteLine(diagnostic);
}
```

`result.Source` contains CUDA C++ when `result.Succeeded` is `true`.
The source is empty when an error diagnostic exists.

`result.Diagnostics` contains Roslyn diagnostics and CSharp2CUDA diagnostics.
Always inspect the diagnostics when translation fails.

`TranspileFiles` selects all top-level classes in the supplied files.
It ignores class marker selection and output paths.

```csharp
var module = CudaTranspiler.TranspileFiles(
    ["Kernel.cs", "DeviceFunctions.cs"]);
```

Use `CudaFileCompilationOptions` when selected files need extra
`MetadataReferencePaths` or `PreprocessorSymbols`.
Manual APIs return source and never write an output file.

Use `CudaTranspiler.Transpile(CSharpCompilation)` when you need custom Roslyn
compilation settings, or when another Roslyn-based tool already owns the
selected syntax trees, references, and compilation options.
This overload includes source-generator trees that the compilation owner added.
`TranspileFiles` does not run project source generators.

## Caching

Repeated translations of the same C# with the same options are cached in
memory, up to 256 results. A cache hit returns the same CUDA source and
diagnostics.

Pass a `CudaTranspilationCache` via `CudaTranspilationOptions.Cache` to change
the limit, disable memory caching (`maxMemoryEntries: 0`), or opt into an
on-disk cache:

```csharp
var cache = new CudaTranspilationCache(
    maxMemoryEntries: 256,
    diskCacheDirectory: "obj/cuda-cache");

var result = CudaTranspiler.TranspileFiles(
    ["HelloCuda.cs"],
    options: new CudaTranspilationOptions { Cache = cache });

cache.ClearMemory();
```

`ClearMemory()` clears only in-memory entries and never deletes disk files.
`CudaTranspilationCache` throws if `maxMemoryEntries` is negative.

To enable on-disk caching during `dotnet build`, set the MSBuild property:

```xml
<PropertyGroup>
  <SupprocomCSharp2CUDACacheDirectory>obj/cuda-cache</SupprocomCSharp2CUDACacheDirectory>
</PropertyGroup>
```

Relative paths resolve against the project directory. If the cache directory
cannot be used, translation still succeeds and the build reports warning
`CS2CUDA074`. Damaged cache entries are detected and translated again.

CSharp2CUDA never deletes files from a cache directory; clean it explicitly
when needed. Entry checksums detect corruption, not tampering: anyone with
write access to the cache directory controls which CUDA text is returned.

## Static memory and data-race warnings

CSharp2CUDA reports six static warnings without stopping `.cu` emission
(projects using `TreatWarningsAsErrors` will fail on each detected fault):
- `CS2CUDA055`: Out-of-bounds access on known-length storage.
- `CS2CUDA056`: Reading shared memory or `[SkipLocalsInit]` local storage before writing it.
- `CS2CUDA057`: Pointer to a local variable escaping its scope or declaring function.
- `CS2CUDA058`: Every thread writing the same thread-invariant global or shared location without synchronization.
- `CS2CUDA059`: Pointer cast with a known misaligned byte offset.
- `CS2CUDA060`: Per-thread local storage exceeding safe byte (4,096) or element (1,024) limits.

The generated file refuses to compile with `-use_fast_math`, `-ftz=true`, `-prec-div=false` or `-prec-sqrt=false`, because its results would differ from C#. `RequireExactMathOptions = false`, or the MSBuild property `SupprocomCSharp2CUDARequireExactMathOptions`, turns this off.

## Understand the generated source

The emitter writes the integer semantics helper block when the module uses functions that need it. The helper block preserves C# integer behavior in CUDA C++.

The emitter writes struct forward declarations before struct definitions. It writes function prototypes before function definitions. This order supports calls between translated functions and references between translated structs.

The `Add` method becomes a `__device__` function. The `Kernel` method becomes an `extern "C" __global__` function named `hello_kernel`.

The assignment to `output[(int)threadIdx.x]` becomes a CUDA pointer write using `threadIdx.x`.

The integer addition can become a call to a generated helper such as `csharp2cuda_i32_add`. The helper name is reserved and cannot be used by source identifiers.

## Use the CUDA bindings

Use `Supprocom.CSharp2CUDA.Functions` (`using static Supprocom.CSharp2CUDA.Functions.CudaCalls;`)
for CUDA built-in variables, barriers, warp operations, and atomics. Use
`System.Threading.Volatile` for volatile memory accesses. `Cuda` provides
`Cuda.GlobalTimer()`, `Cuda.Unroll()`, and `Cuda.AnyOrder()`.

Read thread and grid coordinates from `threadIdx`, `blockIdx`, `blockDim`, and `gridDim` (`uint` fields).

```csharp
int thread = (int)threadIdx.x;
int block = (int)blockIdx.x;
```

Use `__syncthreads()` for a block barrier.

```csharp
__syncthreads();
```

Use CUDA atomic functions with a `ref` argument for atomic memory operations.

```csharp
atomicExch(ref output->valid, 0);
```

Atomic add, exchange, compare-exchange, XOR, and minimum operations are available through `atomicAdd`, `atomicExch`, `atomicCAS`, `atomicXor`, and `atomicMin`.

Use `__threadfence()` for device publication. Use `__threadfence_system()` before a mapped host checkpoint becomes ready.

Use `Volatile.Read` and `Volatile.Write` when a kernel polls host writes or publishes host-visible fields.

```csharp
while (Volatile.Read(ref *(int*)mapped) == 0)
    __nanosleep(128u);

Volatile.Write(ref *(ulong*)(mapped + 8), sequence);
__threadfence_system();
Volatile.Write(ref *(int*)mapped, 1);
```

These calls emit volatile accesses and do not replace polling loads with atomic reads.

Use `Cuda.GlobalTimer()` when the device needs the CUDA global timer. It returns `ulong` and
emits a direct `mov.u64` read from `%globaltimer`.

Use `__syncwarp()` or `__syncwarp(mask)` for warp synchronization. Use `__shfl_down_sync` for warp shuffle-down operations.

## Use shared and constant storage

Use `Supprocom.CSharp2CUDA.Functions` helpers for shared storage inside a global function.

```csharp
ref int ready = ref shared<int>("ready_slot");
Span<int> lanes = sharedArray<int>("lane_buf", 8);
Span<double> totals = sharedDynamic<double>();
```

`sharedArray` requires a positive compile-time length, and the name passed to `shared` or `sharedArray` must not match a local variable or parameter name (`CS2CUDA010`). `sharedDynamic<T>()` exposes `extern __shared__` storage as a `Span<T>`.

Mark a static read-only `int` array with `CudaConstantAttribute` for device constant storage.

```csharp
[CudaConstant]
private static readonly int[] Thresholds = [2, 4, 8, 16];
```

Each constant array needs a nonempty compile-time initializer. CSharp2CUDA emits `__device__ __constant__` storage with the exact values.

Only read a device constant array. The CUDA holds the values of the initializer, so the transpiler follows each use of the array through the project. It reports `CS2CUDA020` and returns empty CUDA source when a use is not surely a read.

These are reads: an element, `Length`, `foreach` by value, `in` and `ref readonly`, a `ReadOnlySpan<int>` or another read-only type, and the .NET methods that only read, such as `Array.IndexOf`. To give the array to code outside the project that takes an `int[]`, give it a copy.

Use a C# `fixed` buffer field in an `unsafe struct` for exact fixed CUDA storage.

```csharp
public unsafe struct EvolutionNode
{
    public fixed int operands[3];
}
```

The generated CUDA field is `int operands[3]`. C#'s `[InlineArray(n)]` is also
supported and emits bounds-checked indexing. Pointer ordering operators
(`<`, `<=`, `>`, `>=`) are supported for pointers into the same array. Comparing,
subtracting, or ordering inline-array addresses is allowed only when both
operands surely come from the same unchanged struct value; otherwise translation
fails with `CS2CUDA005`.

## Use exact and named math

Standard C# `+`, `-`, `*`, and `/` on `double` emit `__dadd_rn`, `__dsub_rn`,
`__dmul_rn`, and `__ddiv_rn` so CUDA compilation cannot contract an operation
boundary into one multiply-add operation.

```csharp
double product = left * right;
double result = product + bias;
```

Use standard C# for exact operations: `%` for floating-point remainder (`fmod`/`fmodf`), `Math.Sqrt` for square root, `Math.Round` for rounding, and `double.NaN` for NaN.

`Math.Exp`, `Math.Log`, `Math.Pow`, `Math.Sin`, and the other `Math` and `MathF` functions whose CUDA results differ from C# in the last digits are refused with `CS2CUDA061`. The error names the CUDA function to use instead. Use `log`, `log1p`, `exp`, `pow`, and `signbit` from `Supprocom.CSharp2CUDA.Functions` when you want CUDA's math functions explicitly.

## Declare read-only data

Use `CudaReadOnlyAttribute` on a pointer parameter when the function reads the reachable memory without writing it.

```csharp
[CudaDevice]
private static double Sum([CudaReadOnly] double* values, int count)
{
    double total = 0.0;
    for (int index = 0; index < count; index++)
        total += values[index];
    return total;
}
```

Use `new ReadOnlySpan<T>(values, count)` for local bounded read-only views.

The read-only contract is part of semantic validation. The transpiler rejects `CudaReadOnlyAttribute` on a non-pointer parameter.

## Use external CUDA declarations

Use `CudaExternalAttribute` for a type or method that another CUDA source unit provides. CSharp2CUDA uses the declaration for C# binding and does not emit it again.

```csharp
using System;
using Supprocom.CSharp2CUDA;

[TranspileToCUDA]
internal static unsafe class ExternalModule
{
    [CudaExternal(IsPure = true)]
    private static double ExternalSquareRoot(double value) =>
        throw new NotSupportedException();

    [CudaDevice]
    private static double UseExternal(double value)
    {
        return ExternalSquareRoot(value);
    }
}
```

Set `IsPure = true` only when the external method has no observable effects. Its result must depend only on argument values and reachable read-only memory.

Mark every pointer parameter on a pure external method with `CudaReadOnlyAttribute`. Do not use a pure contract for a method that writes memory, changes external state, throws, or traps.

Use `CudaExternalDeviceAttribute` for a device function that a different relocatable CUDA unit
defines. CSharp2CUDA emits a prototype and does not emit a body.

```csharp
[CudaExternalDevice(Name = "external_device_operation")]
private static void Dispatch(
    [CudaReadOnly] DeviceSlot** inputs,
    DeviceSlot* output) => throw new NotSupportedException();
```

The read-only pointer-to-pointer emits as `const DeviceSlot* const*`. The CUDA link must
include the producer unit that defines `external_device_operation`.

## Follow the source rules

Use `[CudaGlobal]` for a kernel entry point and `[CudaDevice]` when a method
must be an explicitly named device entry. Ordinary static methods reached from
those roots do not need CUDA attributes; CSharp2CUDA follows their calls and
emits device helpers.

Helper methods may use optional arguments, expanded `params`, `in`, `ref`, and
`out` when their values and lifetimes stay in the portable profile. The
`[CudaGlobal]` launch boundary is deliberately stricter: arrays, spans,
references, tuples, and record structs cannot be kernel parameters.
Use primitive values, pointers, or an ABI-approved structure there, then adapt
to ordinary C# views inside the kernel.

Portable code can use enums and `char`, supported unmanaged structures, and
the bounded framework and language features listed in the
[portable C# profile](portable-csharp.md). Managed heap allocation, strings,
ordinary reference types, exceptions, dynamic dispatch, and unlisted .NET
members remain unsupported.

Keep every emitted identifier within the CUDA identifier rules. Avoid C++ keywords, CUDA runtime names, double underscores, and names that start with `csharp2cuda_`. A device method named like a CUDA math function, such as `sin` or `max`, is emitted as `Type_sin`. A kernel, or an explicit `Name`, cannot use such a name (`CS2CUDA010`).

Keep expression effects visible when C# and C++ can evaluate operands in different orders. The validator rejects unsafe calls, assignments, mutations, and pointer expressions instead of emitting uncertain source.

## Build and test the repository

Run the full test suite from the repository root.

```text
dotnet test Supprocom.CSharp2CUDA.slnx -c Release
```

The tests compare the generated CUDA text with checked-in golden files and with the C#/CUDA pairs in `Supprocom.CSharp2CUDA.Tests/Translations`. No test needs a GPU or the CUDA toolkit. They also cover diagnostics, arithmetic helpers, CUDA intrinsics, external declarations, and evaluation-order rules.

Build a package only when the repository provenance properties are available.

```powershell
$commit = git rev-parse HEAD
dotnet pack Supprocom.CSharp2CUDA/Supprocom.CSharp2CUDA.csproj -c Release `
    -p:RepositoryCommit=$commit
```

The package is written to `artifacts/packages`. The package ID is `Supprocom.CSharp2CUDA`.

## Continue learning

Read the public API in `Supprocom.CSharp2CUDA/Cuda.cs` and the `Cuda*Attribute.cs` files next to it. Read `Supprocom.CSharp2CUDA.Tests/Golden` for larger translation units.

Read [README.md](../README.md) for the project overview,
[portable-csharp.md](portable-csharp.md) for the language boundary,
[cuda-interop.md](cuda-interop.md) for CUDA-specific facilities, and
[tool.md](tool.md) for the optional global tool.
