# Portable C# profile

CSharp2CUDA translates a bounded, value-oriented subset of regular C#. Start
with an ordinary static algorithm and call it from a small `[CudaGlobal]`
adapter. Only the adapter needs to know about thread indexes, pointers, and
the CUDA launch boundary.

Translation is fail-closed. Roslyn must first accept the C# program. If any
reachable operation has no semantics-preserving CUDA rule, CSharp2CUDA reports
a diagnostic and emits no partial CUDA source.

## Support matrix

| Area | Portable forms | Boundary |
| --- | --- | --- |
| Values | `bool`, integral and floating-point primitives, `char`, enums, pointers, `BitConverter` bit-reinterpretation helpers, `CompareTo` on primitive types, UTF-8 string literals (`"..."u8` as `ReadOnlySpan<byte>`), plain `static readonly` constant scalars, and supported unmanaged structs (including offset-0 `LayoutKind.Explicit` unions) | No `decimal`, `Int128`/`UInt128`, native-sized integers outside `Supprocom.CSharp2CUDA.Functions` interop (see [cuda-interop.md](cuda-interop.md)), nullable values, managed strings, `object`, or boxing; classes and `List<T>` are supported inside `[TranspileToCUDA]` marked methods via the runtime `memory` arena |
| Methods | Statically reachable static and struct instance methods, closed generic methods, `static abstract` interface members, `System.Numerics` operator interfaces on core primitives, calls through a generic interface constraint on a struct (`where T : struct, IBump`), optional arguments, extension methods, and `in`/`ref`/`out` helper parameters | Inside explicit `[CudaGlobal]`/`[CudaDevice]` modules: no virtual dispatch, runtime interface dispatch, recursion (`CS2CUDA027`), exceptions, async methods, iterators, or reflection. Marked `[TranspileToCUDA]` methods additionally support polymorphic class hierarchies (type-tag switch dispatch), collection interface specialization, and structured exceptions via error status |
| Arrays and views | One-dimensional array views, `Span<T>`, `ReadOnlySpan<T>`, indexing, slicing, ranges, fixed local collections, runtime `stackalloc T[n]` (`alloca` outside loops), `Unsafe.SizeOf`/`Add`/`AreSame`/`IsAddressLessThan`/`ByteOffset`, `Volatile.Read`/`Write`, and bounded span operations; plus runtime-sized 1D/2D arrays and `List<T>` inside `[TranspileToCUDA]` marked methods | Inside explicit `[CudaGlobal]`/`[CudaDevice]` modules: no multidimensional or jagged arrays, `Memory<T>` (except tile kernel parameters), or observable managed array identity |
| Value types | Ordinary portable structs with field and property initializers and `this(...)`, structs that implement interfaces, offset-0 unions, closed portable generic structs, device-internal tuples of arity 2–7, and record structs (plus record classes in marked methods) | Tuples and record structs cannot cross a global or external CUDA ABI |
| Functional forms | Nonescaping local functions with portable captures and directly invoked lambdas | No general delegates, escaping closures, events, LINQ, or observable delegate identity |
| Control flow | Conditional and loop statements, `goto` / `goto case` / `goto default`, constant and relational/logical patterns, `var` patterns, guards, switch statements, and switch expressions | No property, positional, recursive, or list patterns |
| References | `ref` and `ref readonly` locals, ref reassignment, constrained ref returns, `scoped`, and ref iteration over arrays or spans | A ref cannot outlive its storage or gain write access through a read-only root; ref fields are not supported |

## Ordinary methods and the kernel ABI

Only a CUDA root needs an attribute. A reachable ordinary method remains
callable on the CPU and becomes a `__device__` helper in the generated module.

```csharp
using System;
using Supprocom.CSharp2CUDA;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

internal static class Statistics
{
    public static int ClampSample(int value, int maximum = 255) =>
        Math.Clamp(value, 0, maximum);
}

[TranspileToCUDA]
internal static unsafe class StatisticsGpu
{
    [CudaGlobal(Name = "clamp_samples")]
    private static void Kernel(int* input, int* output, int count)
    {
        int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (index < count)
            output[index] = Statistics.ClampSample(input[index]);
    }
}
```

`[CudaGlobal]` parameters use the stable launch ABI. Use supported primitive
values, pointers, or ABI-approved structures. Arrays, spans, `ref` parameters,
tuples, and record structs are device-internal; construct their
views or values after entering the kernel. A kernel may be declared in a nested
class. A local function cannot be a kernel.

## Scalar framework mappings

The compiler recognizes supported framework members by exact Roslyn symbol,
not by text name. Alongside the existing math surface, CSharp2CUDA supports the
applicable portable integral overloads of `Math.Abs`, `Math.Min`, `Math.Max`,
`Math.Clamp`, and `Math.Sign`; `MathF.E`, `MathF.PI`, and `MathF.Tau`; and the
portable overloads of `BitOperations.IsPow2` and
`BitOperations.RoundUpToPowerOf2`.

```csharp
int magnitude = Math.Abs(value);
int bounded = Math.Clamp(magnitude, 1, 64);
bool powerOfTwo = BitOperations.IsPow2(bits);
uint capacity = BitOperations.RoundUpToPowerOf2(bits);
float circle = 2.0f * MathF.PI;
```

Signed minimum-value `Abs` and invalid `Clamp` bounds follow the device-trap
policy instead of invoking undefined C++ behavior. Unlisted overloads and
lookalike user APIs receive their normal reachability treatment.

## Arrays, spans, ranges, and fixed collections

Arrays are emitted as nullable pointer-and-length views. Writable input stays
writable; `ReadOnlySpan<T>` and other read-only paths never acquire a writable
alias.

```csharp
static int Update(int[] values, int replacement)
{
    Span<int> all = values.AsSpan();
    Span<int> middle = all[1..^1];
    middle.Fill(replacement);
    middle.CopyTo(all[..middle.Length]);
    all[^1] = middle.TryCopyTo(all[..middle.Length]) ? all[^2] : -1;
    all[0..1].Clear();
    return all[^1];
}
```

Supported range forms are `start..end`, `start..`, `..end`, and `..`, including
from-end (`^`) endpoints. `MemoryExtensions.AsSpan`, `Clear`, `Fill`, `CopyTo`,
and `TryCopyTo` are supported for applicable one-dimensional views. `CopyTo`
is overlap-safe; `TryCopyTo` leaves an undersized destination unchanged.
As in managed C#, a range on `T[]` creates an independent copy while a range
on a span remains a view. Array-range copies use bounded per-thread storage:
at most 1,024 elements, with a device trap if a runtime-sized range exceeds
that limit. Their backing storage cannot escape the current device function;
`CS2CUDA039` reports a return, external call, or other unprovable escape.

Fixed, nonescaping local storage can use a positive constant length, an array
initializer, or a target-typed collection expression:

```csharp
int[] zeroed = new int[3];
int[] values = [seed, 2, 3];
Span<int> writable = [seed, 4, 5];
ReadOnlySpan<int> readOnly = [seed, 6, 7];
int total = Sum(seed, 8, 9); // Sum(params int[] values)
```

Expanded `params T[]` and `params ReadOnlySpan<T>` calls use the same fixed
storage. An empty expanded call is a non-null empty view; an explicit `null`
passed to `params T[]` remains null. `CS2CUDA033` reports storage whose identity
or lifetime could escape—for example by returning it, storing it in a field,
comparing it by reference, boxing it, or passing it to an unknown call, or when
an array created in a loop has holders that cannot be counted.
Each fixed declaration or expanded argument list is limited to 1,024 elements;
for an array created in a loop whose earlier iterations remain reachable, the
limit counts all allocated rows including one padding element per row.
`CS2CUDA040` reports a larger declaration instead of silently creating
unbounded per-thread local storage. Empty collection expressions are represented
as non-null empty views without a zero-length CUDA array.

## Operators, patterns, tuples, and records

Portable source-defined operators and conversions on supported structs become
explicit device-helper calls. Unary and binary arithmetic, bitwise and shift
operators, equality and ordering, `++`/`--`, conversions, and compound
assignment are supported. Checked user-defined operators, lifted nullable
operators, and `operator true`/`false` are not.

Relational patterns, `and`, `or`, `not`, parentheses, `var` bindings, and
`when` guards work in `is`, switch statements, and switch expressions. Inputs
are evaluated once, arms stay ordered, and guards run only after a match.

Closed tuples with two through seven portable elements can be local values or
helper parameters and results. Named element access, nested deconstruction,
assignment deconstruction, and fieldwise `==`/`!=` are supported.

Record structs can be `readonly` or mutable, generic or nested, with or without
a parameter list. They support construction, property and field initializers,
object initializers, `with`, generated `Deconstruct`, `==`, `!=` and `Equals`,
and explicitly written portable members:

```csharp
internal readonly record struct Vec2(int X, int Y)
{
    public static Vec2 operator +(Vec2 left, Vec2 right) =>
        new(left.X + right.X, left.Y + right.Y);
}

static int Calculate(int value)
{
    Vec2 sum = new Vec2(value, 2) + new Vec2(3, 4);
    (Vec2 Vector, int Extra) pair = (sum, 5);
    var (vector, extra) = pair;
    var (x, y) = vector;
    return x + y + extra + (vector == sum ? 1 : 0);
}
```

As in C#, a property or field that a record declares in place of a parameter's
gets the parameter's value only through an initializer, and the generated
`Equals` compares each field with `EqualityComparer<T>.Default`, so NaN equals
NaN.

Tuple layouts and record lowering are private implementation details.
`CS2CUDA036` rejects either at a global or external CUDA boundary. Record
classes, reachable `ToString`, reachable `GetHashCode`, `Equals(object)`,
property and positional patterns, and record structs with explicit interfaces
are outside the profile.

## Captures, direct lambdas, and references

A local function may capture portable locals and parameters when its entire
call graph remains statically known and nonescaping. Read-only captures become
hidden values; written captures become hidden references. Captures are read at
each invocation, not frozen at declaration time. A lambda is supported only
when directly invoked and no delegate identity is observable.

```csharp
static int Accumulate(Span<int> values, int seed)
{
    int total = seed;
    int Add(int value) => total += value;

    foreach (ref int value in values)
        value = Add(value);

    ref readonly int last = ref values[^1];
    return total + last;
}
```

Portable refs may be rooted in pointer dereferences, array or span elements,
fixed local storage, inline-array elements, ref parameters, or addressable
fields of supported structs. A ref return cannot refer to a local, temporary,
by-value parameter, or expired fixed storage. `CS2CUDA034` reports an escaping
closure; `CS2CUDA035` reports an invalid lifetime or mutability path.

## Marked methods (`[TranspileToCUDA]` on ordinary static methods)

Placing `[TranspileToCUDA]` directly on an ordinary `static` method translates
the whole method into a CUDA kernel without writing a manual `[CudaGlobal]`
adapter:

- **Parallel loops and `Cuda.AnyOrder()`:** Proven-independent loops run
  across threads with cooperative waiting. `Cuda.AnyOrder();` directly before
  a loop says its steps do not conflict. See [Getting started](getting-started.md)
  for the loop diagnostics and suppression pragma.
- **Parallel patterns and exact sums:** Reductions, prefix sums, min/max, and
  safe loop rewrites are recognized automatically. Floating-point sum loops
  preserve C#'s exact addition order by default. Checked integer sums preserve
  overflow semantics deterministically.
- **Runtime `memory` arena:** Marked methods support runtime-sized 1D and 2D
  arrays, `List<T>` (`Add`, `Clear`, `Count`, indexer, `Contains`, `IndexOf`,
  `ToArray`, `foreach`), non-escaping stack-lowered classes, arena-allocated
  classes with null checks, record structs and record classes (`with` and value
  equality), polymorphic class hierarchies (type-tag switch dispatch), and
  per-call-site collection interface specialization.
- **Warnings and exact-math rules:** Static memory and data-race warnings are
  listed in [Getting started](getting-started.md). Non-exact `Math`/`MathF`
  methods (`Exp`, `Log`, `Pow`, `Sin`, etc.) remain refused with `CS2CUDA061`.

## Trap policy

Managed exceptions are not implemented on the device. Where a supported C#
operation would throw, generated CUDA executes a device trap. This includes
null view access, invalid indexes or ranges, invalid `Math.Clamp` bounds,
signed minimum-value `Math.Abs`, integral divide-by-zero and invalid signed
division, checked conversion paths already covered by the profile, and the
fallback of a nonexhaustive switch expression.

## Still intentionally unsupported

CSharp2CUDA does not provide a managed device runtime. It rejects arbitrary
heap allocation, garbage collection, strings and ordinary reference types,
boxing, exceptions and disposal semantics, locks, dynamic dispatch, delegates
that escape, LINQ, reflection, async/await, iterators, general recursion,
multidimensional and jagged arrays, and framework APIs without an explicit
mapping.

CUDA-specific storage, intrinsics, and external linkage are documented in
[CUDA interop](cuda-interop.md).
