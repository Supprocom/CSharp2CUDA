using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed class CudaLoopBodySummary
{
    public Dictionary<ISymbol, CudaScalarAccessSummary> Scalars { get; } = new(SymbolEqualityComparer.Default);

    public HashSet<ISymbol> DeclaredInsideLoop { get; } = new(SymbolEqualityComparer.Default);

    public HashSet<ISymbol> MutatedSymbols { get; } = new(SymbolEqualityComparer.Default);

    public List<CudaMemoryAccess> MemoryAccesses { get; } = [];

    public List<CudaCallAccess> Calls { get; } = [];

    public List<CudaRandomAccess> RandomAccesses { get; } = [];

    public List<CudaExceptionSource> ExceptionSources { get; } = [];

    public List<CudaParallelIntent> ParallelIntents { get; } = [];

    public List<ISymbol> EscapedLocalArrays { get; } = [];

    public List<ISymbol> ListAddTargets { get; } = [];

    public List<ISymbol> ListMutatedTargets { get; } = [];

    public List<ILoopOperation> DirectChildLoops { get; } = [];

    public List<CudaUnresolvedAccess> UnresolvedAccesses { get; } = [];

    public Dictionary<ILoopOperation, int> DirectChildLoopSeq { get; } = [];

    public HashSet<ILoopOperation> UnconditionalDirectChildLoops { get; } = [];

    public Dictionary<ILoopOperation, HashSet<ISymbol>> DirectChildLoopWrittenArrays { get; } = [];

    public Dictionary<ISymbol, int> FirstMutationLine { get; } = new(SymbolEqualityComparer.Default);

    public HashSet<ILabelSymbol> LabelsInLoop { get; } = new(SymbolEqualityComparer.Default);

    public bool HasUnresolvedMemoryWrite
    {
        get
        {
            foreach (ref readonly var access in CollectionsMarshal.AsSpan(UnresolvedAccesses))
            {
                if (access.IsWrite)
                    return true;
            }
            return false;
        }
    }

    public bool HasBreak { get; set; }

    public bool HasContinue { get; set; }

    public bool HasReturn { get; set; }

    public bool HasGoto { get; set; }

    public bool HasGotoOutOfLoop { get; set; }

    public bool HasThrow { get; set; }

    public bool HasTryCatchInsideLoop { get; set; }
}
