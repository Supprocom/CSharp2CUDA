using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Semantics;

/// <summary>What can reach an array that a function makes.</summary>
internal sealed class CudaLocalArrayUse(IMethodSymbol owner)
{
    public IMethodSymbol Owner { get; } = owner;

    public ITypeSymbol? ElementType { get; init; }

    /// <summary>
    /// Whether C# itself uses the same memory every time, as for a collection expression that is a span.
    /// </summary>
    public bool ReusesMemory { get; init; }

    /// <summary>The variables of the function that can point into the array.</summary>
    public HashSet<ISymbol> Holders { get; } = new(SymbolEqualityComparer.Default);

    /// <summary>The holders that can point outside the array's memory and come back to it.</summary>
    public HashSet<ISymbol> Moved { get; } = new(SymbolEqualityComparer.Default);

    /// <summary>Whether something other than those variables can point into it.</summary>
    public bool Uncounted { get; set; }

    /// <summary>Whether something can still point into it after its function has ended.</summary>
    public bool PassedOut { get; set; }
}
