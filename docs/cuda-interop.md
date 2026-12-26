# CUDA interop

Most reusable algorithms should stay ordinary C#. Put CUDA-specific details in
a thin adapter or in small, explicit interop helpers. The `Cuda` type gives
Roslyn typed markers that CSharp2CUDA replaces during source emission.

## Threads, synchronization, and atomics

Use `Cuda.ThreadIdx`, `Cuda.BlockIdx`, `Cuda.BlockDim`, and `Cuda.GridDim` for
launch coordinates. `Cuda.SyncThreads()` emits a block barrier;
`Cuda.SyncWarp(mask)` emits a warp barrier and requires a nonzero compile-time
mask. `Cuda.ShuffleDownSync` requires a compile-time width from 1 through 32.

Typed atomic add, exchange, compare-exchange, XOR, and minimum operations are
available for supported `int`, `uint`, `long`, and `ulong` locations. Use
`Cuda.ThreadFence()` for device publication and `Cuda.ThreadFenceSystem()`
before publishing a mapped-host checkpoint.

An atomic needs global or shared memory. The translator follows each address
through variables, pointer arithmetic, spans, members and calls, and refuses
with `CS2CUDA005` an atomic that can reach a thread's own memory on any path:
`stackalloc`, a local variable or array, or a parameter passed by value.

Mapped-memory polling uses the typed `Cuda.VolatileLoad` and
`Cuda.VolatileStore` methods. Their offsets count bytes. `Cuda.NanoSleep` can
back off a polling loop, and `Cuda.GlobalTimer()` reads `%globaltimer` as an
`ulong`.

## Shared, dynamic, constant, and inline storage

Shared storage is declared through typed local initializers in a kernel:

```csharp
int ready = Cuda.Shared<int>();
int* lanes = Cuda.SharedArray<int>(8);
byte* bytes = Cuda.DynamicSharedBytes(8);
double* totals = Cuda.DynamicSharedView<double>(bytes, 0UL);
int* counts = Cuda.DynamicSharedView<int>(bytes, 16UL);
```

`Cuda.SharedArray` needs a positive compile-time length. Dynamic alignment must
be 1, 2, 4, 8, or 16; dynamic-view offsets count elements of the requested
type.

`[CudaConstant]` on a static read-only `int[]` emits constant storage from a
nonempty compile-time initializer:

```csharp
[CudaConstant]
private static readonly int[] Thresholds = [2, 4, 8, 16];
```

Constant storage is deeply read-only. Writes, mutations, and atomics are
diagnosed before emission.

`[CudaInlineArray(length)]` on a supported pointer field emits exact fixed
storage in a CUDA structure:

```csharp
public unsafe struct EvolutionNode
{
    [CudaInlineArray(3)]
    public int* operands;
}
```

The field remains a pointer in the compile-checked C# declaration and becomes
`int operands[3]` in CUDA. The element must be a supported primitive or emitted
structure; nested pointers, enums, external structures, and managed types are
not valid inline elements.

## Read-only pointers

`[CudaReadOnly]` gives a pointer parameter a deep read-only contract.
`Cuda.ReadOnly(pointer)` retains that contract in a local expression. The
compiler rejects any path that turns the read-only memory writable.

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

## Exact and named math

`Cuda.DoubleAddRoundNearest`, `DoubleSubtractRoundNearest`,
`DoubleMultiplyRoundNearest`, and `DoubleDivideRoundNearest` emit CUDA
round-to-nearest intrinsics so the compiler cannot contract an operation
boundary. Named methods include `Cuda.Log`, `Log1p`, `Sqrt`, `Exp`, `Pow`, and
`NaN`. `Cuda.FloatingRemainder` supplies floating-point remainder; ordinary `%`
is reserved for integral operands.

`Cuda.Bool`, `Cuda.Int`, and `Cuda.Unsigned` request explicit generated C++
conversions.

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

## Supprocom.CSharp2CUDA.Emulation interop

CSharp2CUDA recognizes `Supprocom.CSharp2CUDA.Emulation` members purely from
their metadata (`[CudaName]` and namespace), with no assembly dependency on the
emulation package and no compiler flags emitted (class-level `[CudaName("-ftz=...")]`
attributes on `CudaFloat` and `CudaFloatFtz` are ignored). Built-in vector types,
`dim3`, `CLong`/`CULong` (`long`/`unsigned long`), `nint`/`nuint`
(`ptrdiff_t`/`size_t`), `Half`/`Half2`, `BFloat16`/`BFloat16x2`,
`CudaAtomicRef<T>`, thread/grid properties (`threadIdx`, `blockIdx`, `blockDim`,
`gridDim`, `warpSize`), and `[CudaName]` `const int` fields (`__NV_ATOMIC_*`,
`__NV_THREAD_SCOPE_*`) map directly to their CUDA spellings without emitting
duplicate struct definitions. `#include <cuda_fp16.h>`, `#include <cuda_bf16.h>`,
and `#include <cuda/atomic>` are emitted only when a module uses the
corresponding type. Generic `[CudaName]` calls cover `CudaCalls`, `CudaFloat`,
`CudaFloatFtz` (including cache-hint loads/stores, `__trap`, `CLong`/`CULong`
overloads, packed SIMD `__v*`, 128-bit generic `atomicExch<T>`/`atomicCAS<T>`,
`Half`/`BFloat16` conversions and atomics, `__nv_atomic_*` built-ins,
address-space predicates/conversions, and compiler hints), plus the special
forms `launch`, `shared<T>`, `sharedArray<T>`, `sharedDynamic<T>` (emitted with
view length `2147483647` / `INT_MAX` because CUDA does not expose the
launch-time byte count to device code; non-negative indexing and slicing work
without trapping on length `0`, `Length` reports `2147483647` rather than the
runtime element count, and `CopyTo` requires slicing to the runtime count
first), `volatileLoad`/`volatileStore`, and `CudaAtomicRef<T>` with
compile-time scope and memory-order constants. Local-memory atomics (`CS2CUDA005`) and writes
through read-only memory (`CS2CUDA031`) are enforced on these calls just as on
`Cuda.*`.

## Runtime responsibility

CSharp2CUDA ends at deterministic `.cu` source. It does not invoke NVCC or
NVRTC, select a GPU, allocate or copy device memory, load a module, launch a
kernel, manage streams, or link external device objects. Those choices remain
with the host application and its CUDA runtime binding.

See the exact public signatures in
[`Cuda.cs`](../Supprocom.CSharp2CUDA/Cuda.cs) and declaration attributes in
the `Cuda*Attribute.cs` files next to it.
