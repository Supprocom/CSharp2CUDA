# CSharp2CUDA tool package

`Supprocom.CSharp2CUDA` is the compiler/build-integration package. Add it to a
project when source in that project should produce CUDA, or call its Roslyn API
from another program.

`Supprocom.CSharp2CUDA.Tool` is an optional .NET global tool. It helps an
existing project adopt the compiler without editing the original algorithm:
it checks whether an ordinary static method fits a supported adapter shape and
can create a separate, compile-checked CUDA adapter project.

## Install

```text
dotnet tool install --global Supprocom.CSharp2CUDA.Tool
csharp2cuda --help
```

## Check a method

```text
csharp2cuda check \
  --project src/Algorithms/Algorithms.csproj \
  --method "Algorithms.Arithmetic.Twice(int)"
```

The command loads the project through MSBuild and tests both supported adapter
mappings. `elementwise` maps one input element to one output element;
`single-thread` invokes the selected algorithm once. Exit code 0 means at least
one mapping is compatible, 1 means neither mapping is compatible, and 2 means
the command or project failed.

## Create a separate adapter project

```text
csharp2cuda scaffold \
  --project src/Algorithms/Algorithms.csproj \
  --method "Algorithms.Arithmetic.Twice(int)" \
  --mapping elementwise \
  --output cuda/Algorithms.Cuda
```

The output directory must be empty. The tool creates a normal C# project, a
generated `CudaAdapter.cs`, and `csharp2cuda.json`. It links the source files
needed to compile the selected method and references the matching core
package. It does not modify the source project.

The generated adapter project can be built normally:

```text
dotnet build cuda/Algorithms.Cuda/Algorithms.Cuda.csproj -c Release
```

## Refresh generated files

```text
csharp2cuda refresh --output cuda/Algorithms.Cuda
```

Refresh reloads the source project and deterministically regenerates files the
tool owns. It verifies their recorded hashes first and refuses to overwrite a
generated file that has been edited. Keep custom launch/runtime code outside
the owned scaffold files.

## Transpile a project directly

```text
csharp2cuda transpile \
  --project cuda/Algorithms.Cuda/Algorithms.Cuda.csproj \
  --output cuda/Algorithms.Cuda/Algorithms.cu \
  --cache-dir .cuda-cache
```

`transpile` loads the project through MSBuild, applies its
`SupprocomCSharp2CUDA*` project properties so the output matches
`dotnet build -c Release`, and writes `<file.cu>`. If `<file.cu>` already
exists with identical content, the file and its timestamp are left untouched.
Exit code 0 means success, 1 means transpilation failed (errors on stderr;
any existing output file is left untouched), and 2 means the command or
project failed to load.

## Disk caching (`--cache-dir`)

`check`, `scaffold`, `refresh`, and `transpile` accept
`--cache-dir <directory>` to reuse cached translation results on disk between
runs. Disk caching is off unless `--cache-dir` is supplied. Damaged entries
are detected and translated again; if the cache directory cannot be used, the
tool prints a warning line on stderr and still completes translation. The tool
never deletes files from the cache directory.

The tool is a source-generation helper, not a CUDA compiler or runtime. It
neither builds `.cu` with NVCC/NVRTC nor launches the generated kernel.
