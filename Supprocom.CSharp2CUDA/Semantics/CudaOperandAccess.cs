using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Semantics;

/// <summary>
/// What an operand reads and what it can write. Used to decide whether an operand that was lowered to a text that is read
/// later (a variable name, a pure expression over variables) must be copied to a temporary before a later operand runs,
/// because C# reads operands from left to right and C++ reads the text when the combining expression runs.
/// </summary>
internal sealed class CudaOperandAccess
{
    private static readonly CudaOperandAccess ReadsMemoryOnly =
        new(null, null, null, null, readsMemory: true, writesMemory: false);
    private static readonly CudaOperandAccess WritesMemoryOnly =
        new(null, null, null, null, readsMemory: false, writesMemory: true);
    private static readonly CudaOperandAccess ReadsAndWritesMemory =
        new(null, null, null, null, readsMemory: true, writesMemory: true);

    private CudaOperandAccess(
        ISymbol? singleReadLocal,
        HashSet<ISymbol>? readLocals,
        ISymbol? singleWrittenLocal,
        HashSet<ISymbol>? writtenLocals,
        bool readsMemory,
        bool writesMemory)
    {
        SingleReadLocal = singleReadLocal;
        ReadLocalSet = readLocals;
        SingleWrittenLocal = singleWrittenLocal;
        WrittenLocalSet = writtenLocals;
        ReadsMemory = readsMemory;
        WritesMemory = writesMemory;
    }

    public static CudaOperandAccess Empty { get; } =
        new(null, null, null, null, readsMemory: false, writesMemory: false);

    public bool ReadsMemory { get; }

    public bool WritesMemory { get; }

    public bool HasReadLocals => SingleReadLocal is not null || ReadLocalSet is not null;

    public bool HasWrittenLocals => SingleWrittenLocal is not null || WrittenLocalSet is not null;

    public bool Writes => WritesMemory || HasWrittenLocals;

    internal ISymbol? SingleReadLocal { get; }

    internal HashSet<ISymbol>? ReadLocalSet { get; }

    internal ISymbol? SingleWrittenLocal { get; }

    internal HashSet<ISymbol>? WrittenLocalSet { get; }

    public static CudaOperandAccess Create(
        ISymbol? singleReadLocal,
        HashSet<ISymbol>? readLocals,
        ISymbol? singleWrittenLocal,
        HashSet<ISymbol>? writtenLocals,
        bool readsMemory,
        bool writesMemory)
    {
        if (singleReadLocal is null && readLocals is null &&
            singleWrittenLocal is null && writtenLocals is null)
        {
            return FromMemoryFlags(readsMemory, writesMemory);
        }
        return new CudaOperandAccess(
            singleReadLocal,
            readLocals,
            singleWrittenLocal,
            writtenLocals,
            readsMemory,
            writesMemory);
    }

    public bool ReadsOverlapWrites(CudaOperandAccess later)
    {
        if (SingleReadLocal is { } read)
        {
            if (later.SingleWrittenLocal is { } written)
                return SymbolEqualityComparer.Default.Equals(read, written);
            return later.WrittenLocalSet is not null && later.WrittenLocalSet.Contains(read);
        }
        if (ReadLocalSet is null)
            return false;
        if (later.SingleWrittenLocal is { } laterWritten)
            return ReadLocalSet.Contains(laterWritten);
        return later.WrittenLocalSet is not null && ReadLocalSet.Overlaps(later.WrittenLocalSet);
    }

    public bool ReadsOverlap(HashSet<ISymbol> symbols)
    {
        if (symbols.Count == 0)
            return false;
        if (SingleReadLocal is { } read)
            return symbols.Contains(read);
        return ReadLocalSet is not null && ReadLocalSet.Overlaps(symbols);
    }

    private static CudaOperandAccess FromMemoryFlags(bool readsMemory, bool writesMemory) =>
        (readsMemory, writesMemory) switch
        {
            (false, false) => Empty,
            (true, false) => ReadsMemoryOnly,
            (false, true) => WritesMemoryOnly,
            (true, true) => ReadsAndWritesMemory
        };
}
