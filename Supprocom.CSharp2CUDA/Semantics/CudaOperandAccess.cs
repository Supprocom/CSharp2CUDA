using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Semantics;

/// <summary>
/// What an operand reads and what it can write. Used to decide whether an operand that was lowered to a text that is read
/// later (a variable name, a pure expression over variables) must be copied to a temporary before a later operand runs,
/// because C# reads operands from left to right and C++ reads the text when the combining expression runs.
/// </summary>
internal sealed class CudaOperandAccess
{
    public HashSet<ISymbol> ReadLocals { get; } = new(SymbolEqualityComparer.Default);

    public HashSet<ISymbol> WrittenLocals { get; } = new(SymbolEqualityComparer.Default);

    public bool ReadsMemory { get; set; }

    public bool WritesMemory { get; set; }

    public bool Writes => WritesMemory || WrittenLocals.Count > 0;
}
