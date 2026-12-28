using System.Collections.Immutable;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.Emission;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA;

internal sealed record CudaCallPlan(CudaCallKind Kind, string Name)
{
    // The C++ types of the arguments, by position, where the name belongs to more than one function.
    public ImmutableArray<string?> Casts { get; init; }

    // A constant or a result of a small type is an int to C++, which would then call another overload than C#.
    public string Format(IEnumerable<string?> arguments) =>
        $"{Name}({string.Join(", ", Casts.IsDefault ? arguments : arguments.Select((argument, index) =>
            index < Casts.Length && Casts[index] is { } type ? $"(({type})({argument}))" : argument))})";
}
