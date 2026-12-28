# CUDA interop

Most reusable algorithms should stay ordinary C#. Put CUDA-specific details in
a thin adapter or in small, explicit interop helpers using plain C#,
`Supprocom.CSharp2CUDA` attributes, and `Supprocom.CSharp2CUDA.Functions`.

## Threads, synchronization, and atomics

Use `Supprocom.CSharp2CUDA.Functions` (`using static Supprocom.CSharp2CUDA.Functions.CudaCalls;`)
for CUDA built-in coordinates, barriers, warp operations, and atomics:
- Coordinates: `threadIdx`, `blockIdx`, `blockDim`, and `gridDim` (`uint` fields; cast to `(int)` where needed).
- Barriers and warp operations: `__syncthreads()`, `__syncwarp()`, `__syncwarp(mask)`, `__shfl_down_sync(...)`, `__threadfence()`, `__threadfence_system()`, and `__nanosleep(ns)`.
- Atomics: `atomicAdd`, `atomicExch`, `atomicCAS`, `atomicXor`, and `atomicMin`. For signed 64-bit locations where CUDA provides only an unsigned overload, cast through `ulong` (for example `(long)atomicAdd(ref *(ulong*)&loc, 1ul)`).

An atomic needs global or shared memory. The translator follows each address
through variables, pointer arithmetic, spans, members and calls, and refuses
with `CS2CUDA005` an atomic that can reach a thread's own memory on any path:
`stackalloc`, a local variable or array, or a parameter passed by value.

Mapped-memory polling uses `Volatile.Read` and `Volatile.Write` from
`System.Threading`, with `__nanosleep` for backoff. `Cuda.GlobalTimer()` reads
`%globaltimer` as an `ulong`.

## Shared, dynamic, constant, and inline storage

Shared storage is declared through `Supprocom.CSharp2CUDA.Functions` helpers in a kernel:

```csharp
ref int ready = ref shared<int>("ready_slot");
Span<int> lanes = sharedArray<int>("lane_buf", 8);
Span<double> totals = sharedDynamic<double>();
```

`sharedArray` needs a positive compile-time length, and the name passed to
`shared` or `sharedArray` must not match a local variable or parameter name
(`CS2CUDA010`). `sharedDynamic<T>()` exposes `extern __shared__` storage as a
`Span<T>`.

`[CudaConstant]` on a static read-only `int[]` emits constant storage from a
nonempty compile-time initializer:

```csharp
[CudaConstant]
private static readonly int[] Thresholds = [2, 4, 8, 16];
```

Constant storage is deeply read-only. Writes, mutations, and atomics are
diagnosed before emission.

Use a C# `fixed` buffer field in an `unsafe struct` for exact fixed storage in
a CUDA structure:

```csharp
public unsafe struct EvolutionNode
{
    public fixed int operands[3];
}
```

The field becomes `int operands[3]` in CUDA. C#'s `[InlineArray(n)]` is also
supported and emits bounds-checked indexing.

## Read-only pointers

`[CudaReadOnly]` gives a pointer parameter a deep read-only contract. The
compiler rejects any path that turns the read-only memory writable. Use
`new ReadOnlySpan<T>(pointer, length)` for local bounded read-only views.

```csharp
[CudaDevice]
private static unsafe double Sum([CudaReadOnly] double* values, int count)
{
    double total = 0.0;
    for (int index = 0; index < count; index++)
        total += values[index];
    return total;
}
```

## Pointer aliasing, loop unrolling, and launch/function qualifiers

- **`[CudaRestrict]`** on a pointer parameter of a `[CudaGlobal]` or `[CudaDevice]`
  method emits `__restrict__` after the last `*` (combinable with
  `[CudaReadOnly]`). Non-pointer parameters report `CS2CUDA065`.
- **`Cuda.Unroll()` / `Cuda.Unroll(int count)`** directly before a `for`,
  `foreach`, `while`, or `do` loop emits `#pragma unroll` or `#pragma unroll <count>`
  (`count >= 1` compile-time constant). Misuse reports `CS2CUDA066`. Both
  methods are no-ops on the CPU.
- **`[CudaLaunchBounds]`** (1–3 positive arguments) and
  **`[CudaMaxRegisters]`** emit `__launch_bounds__(...)` and `__maxnreg__(...)`
  on `[CudaGlobal]` kernels (mutually exclusive).
- **`[ClusterDims]`** (0–3 arguments) emits `__cluster_dims__()` or
  `__cluster_dims__(x, y, z)` on non-tile `[CudaGlobal]` kernels.
- An **`in` parameter** on a `[CudaGlobal]` kernel emits
  `const __grid_constant__ T name` (or `T* const __grid_constant__ name` for
  pointers).
- **`[MethodImpl(MethodImplOptions.NoInlining | AggressiveInlining)]`** emits
  `__noinline__` or `__forceinline__`, and **`[CudaInlineHint]`** emits
  `__inline_hint__`, on `[CudaDevice]` methods.
- **`[CudaNvPure]`** emits `__nv_pure__` on `[CudaDevice]` methods;
  **`[CudaNvAbi(PreserveData = ..., PreserveControl = ...)]`** emits
  `#pragma nv_abi ...` above `[CudaDevice]` methods;
  **`[CudaMmaThroughput]`** emits `#pragma nv_mma_throughput` above `[CudaGlobal]`
  kernels.
- **`[CudaGlobal(Tile = true)]`** and **`[CudaDevice(Tile = true)]`** emit
  `__tile_global__` and `__tile__` functions. Calls between tile and non-tile
  functions, device-side `launchTile`, or `[ClusterDims]` on a tile kernel are
  refused with `CS2CUDA067`.
- **`[CutileHint(arch, ...)]`** emits `[[cutile::hint(arch, ...)]]` directly
  above `__tile_global__` and `__tile__` methods (multiple attributes allowed;
  `NumCtaInCga`, `Occupancy`, `NumWorkerWarpsPerCta`, `Latency`, and `AllowTma`
  validated). Non-tile targets or invalid arguments report `CS2CUDA067`.
- Invalid qualifiers or launches report `CS2CUDA067`.

## File-scope device, managed, constant, and tile variables

Declare file-scope static unmanaged scalars or fixed-length arrays (including
initialized arrays) with:
- **`[CudaDeviceMemory]`** → `__device__` (supports initialized arrays)
- **`[CudaManaged]`** → `__device__ __managed__` (scalars cannot be `readonly`)
- **`[CudaConstant]`** → `__constant__` (supports `Length`, initialized arrays, and scalars; writes refused with `CS2CUDA031`)
- **`[CudaTileMemory]`** → `__tile__`

Invalid declarations report `CS2CUDA069`.

## Inline PTX (`[CudaAsm]`)

Mark a `static void` `[CudaDevice]` method with
**`[CudaAsm(template, Volatile = ..., Clobbers = ...)]`** and every parameter
with **`[CudaAsmOperand(constraint)]`** (`=` requires `out`/`ref`, `+`
requires `ref`, inputs require by-value parameters). CSharp2CUDA emits
`asm(...)` / `asm volatile(...)` with outputs before inputs. On the processor,
the C# body runs instead. Invalid declarations report `CS2CUDA070`.

## Exact and named math

Standard C# `+`, `-`, `*`, and `/` on `double` emit `__dadd_rn`, `__dsub_rn`,
`__dmul_rn`, and `__ddiv_rn` so CUDA compilation cannot contract an operation
boundary. Use standard C# `%` for floating-point remainder (`fmod`/`fmodf`),
`Math.Sqrt`, `Math.Round`, and `double.NaN`.

When you want CUDA's math functions explicitly, use `log`, `log1p`, `exp`,
`pow`, and `signbit` from `Supprocom.CSharp2CUDA.Functions` (`signbit` returns
`int`). For pointer-backed views, use `new Span<T>(p, n)` and
`new ReadOnlySpan<T>(p, n)`.

## External CUDA declarations

`[CudaExternal]` describes a type or method supplied by another CUDA source
unit. CSharp2CUDA binds calls but does not emit the implementation. Mark a
method `IsPure = true` only when it has no observable effects and depends only
on its arguments and reachable read-only memory.

```csharp
[CudaExternal(IsPure = true)]
private static double ExternalSquareRoot(double value) =>
    throw new NotSupportedException();
```

`[CudaExternalDevice(Name = "external_device_operation")]` emits a device
prototype for relocatable device linking and omits the body. The final CUDA
link must include its producer unit. Deep read-only pointer-to-pointer
parameters emit the corresponding nested `const` qualifiers.

External names and layouts are ABI commitments. Device-internal tuples,
record structs, array/span views, and reference parameters cannot
cross this boundary.

## Supprocom.CSharp2CUDA.Functions interop

CSharp2CUDA translates calls to `Supprocom.CSharp2CUDA.Functions` into the CUDA
functions of the same name. Headers are added only when they're used.

Supported forms:
- **Qualified names and templates:** `[CudaName]` accepts identifiers joined
  by `::` or `.` (optionally leading `::`), instance methods (`receiver.name(...)`),
  unmentioned generic type arguments (`tex1D<float>(...)`), numeric marker
  types (`m16n16k16`, `shape<_4, _4>`), `[CudaTemplateArgument]` compile-time
  constants (`CS2CUDA072` on non-constants), and template constructors
  (`cuda::aligned_size_t`, `cuda::binary_semaphore`, `cuda::counting_semaphore`).
- **Precision, complex, and vector types:** Built-in vector types (including
  `CLong`/`CULong` `long1`–`long4` and `_16a`/`_32a` aligned vectors), `dim3`,
  `nint`/`nuint`, `Half`/`Half2`/`__half_raw`,
  `BFloat16`/`BFloat16x2`/`__nv_bfloat16_raw`, FP8/FP6/FP4 types and
  conversions, `__nv_tf32`, `__float128` operators/conversions/calls,
  `cuComplex`, and `cuda::std::complex<T>`.
- **Concurrency, groups, barriers, matrices, tiles, and textures:**
  `CudaAtomicRef<T>`, cooperative groups, cluster launches with `[ClusterDims]`,
  `cuda::barrier` (completion-handler `init` reports `CS2CUDA073`),
  `cuda::pipeline`, `__pipeline_*`, `__mbarrier_*`, semaphores, WMMA fragments
  and ops, tile kernels with method-level `[CutileHint]`, and
  texture/surface/sparse/driver calls.
- **Launches, strings, memory, layout helpers, and caller info:** Nested
  `launch` with method groups or single-call lambdas (`() => Child(a, n)`),
  constant string arguments for `printf` and `assert` with variadic promotion
  (`CS2CUDA071` on non-constant or embedded-`\0` strings), `shared<T>`,
  `sharedArray<T>`, `sharedDynamic<T>`, `volatileLoad`/`volatileStore`,
  `new_array`/`delete_array`, `[CudaAlign]`, `[CudaNoUniqueAddress]`,
  `[CudaConsteval]`, `CudaWChar` (`wchar_t`), `@sizeof<T>()`, `static_assert`,
  `__func__`, `is_standard_layout`, `is_layout_compatible`, and omitted
  `[CallerFilePath]`, `[CallerLineNumber]`, `[CallerMemberName]`, and
  `[CallerArgumentExpression]` parameters.

`sharedDynamic<T>` is emitted with view length `2147483647` / `INT_MAX`;
`CopyTo` requires slicing to the runtime count first. Local-memory atomics
(`CS2CUDA005`) and writes through read-only memory (`CS2CUDA031`) are enforced
on these calls.

## Runtime responsibility

CSharp2CUDA ends at deterministic `.cu` source. It does not invoke NVCC or
NVRTC, select a GPU, allocate or copy device memory, load a module, launch a
kernel, manage streams, or link external device objects. Those choices remain
with the host application and its CUDA runtime binding.

See the exact public signatures in
[`Cuda.cs`](../Supprocom.CSharp2CUDA/Cuda.cs) and declaration attributes in
the `Cuda*Attribute.cs` files next to it.
