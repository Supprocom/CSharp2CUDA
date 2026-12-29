# CSharp2CUDA

Regular C# static methods can become CUDA code. CSharp2CUDA lets you reuse
existing numerical algorithms and translate the sections that benefit from GPU
acceleration without first rewriting those algorithms in CUDA or requiring a
C# developer to learn CUDA syntax.

CSharp2CUDA is intentionally selective. It is useful for moving bounded,
value-oriented parts of a C# program onto a GPU; it is not intended to become
the default way to maintain a large application or to reproduce the managed
.NET runtime on a device.

## Translate an existing algorithm

Keep the reusable algorithm as ordinary C#. A small adapter supplies the CUDA
entry point and its pointer-based launch boundary.

```csharp
using System;
using Supprocom.CSharp2CUDA;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

internal static class ExistingAlgorithm
{
    public static float Apply(float value, float scale)
    {
        float positive = MathF.Max(value, 0.0f);
        return positive * scale;
    }
}

[TranspileToCUDA]
internal static unsafe class ApplyOnGpu
{
    [CudaGlobal(Name = "apply_values")]
    private static void Kernel(float* input, float* output, int count, float scale)
    {
        int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (index < count)
            output[index] = ExistingAlgorithm.Apply(input[index], scale);
    }
}
```

Roslyn checks both methods as C#. CSharp2CUDA follows the call from `Kernel`,
emits `ExistingAlgorithm.Apply` as a CUDA device helper, and emits `Kernel` as
the `apply_values` global function. The CPU version remains directly callable
from ordinary managed code.

## Add the package

```xml
<PropertyGroup>
  <TargetFramework>net10.0</TargetFramework>
  <LangVersion>14.0</LangVersion>
  <AllowUnsafeBlocks>true</AllowUnsafeBlocks>
</PropertyGroup>
```

```bash
dotnet add package Supprocom.CSharp2CUDA
dotnet add package Supprocom.CSharp2CUDA.Functions
```

Build normally with `dotnet build`. You can mark an ordinary static method or
a class with `[TranspileToCUDA]` while keeping the managed assembly and adding
a `.cu` output, or set `<TranspileToCUDA>true</TranspileToCUDA>` for a
dedicated transpilation project.

The package emits CUDA C++ source. Your application still chooses a CUDA
toolchain, owns device memory, and launches kernels.

## Where to go next

- [Getting started](docs/getting-started.md) explains project selection,
  marked methods, generated files, diagnostics, caching, and manual Roslyn APIs.
- [Portable C# profile](docs/portable-csharp.md) lists supported C# features,
  marked-method loop parallelization, static memory warnings, restrictions,
  traps, lifetime rules, and examples.
- [CUDA interop](docs/cuda-interop.md) covers intrinsics, launch and function
  qualifiers, shared/constant/device/managed/tile storage, inline PTX,
  `Supprocom.CSharp2CUDA.Functions` interop, ABI rules, and external linkage.
- [Tool package](docs/tool.md) explains when to use
  `Supprocom.CSharp2CUDA.Tool` instead of the build-integrated package.
- [Contributing](.github/CONTRIBUTING.md) states the contribution terms.

CSharp2CUDA fails closed: when a construct cannot be translated with the
required C# semantics, it reports a diagnostic and returns no partial CUDA
source.

## Commercial license

You can already use and fork everything for free under the AGPL-3.0.
The Supprocom Commercial License: use every Supprocom .NET library in closed-source products, while your subscription is ongoing.
Tiers, prices and checkout: https://supprocom.mkn8rn.com/
