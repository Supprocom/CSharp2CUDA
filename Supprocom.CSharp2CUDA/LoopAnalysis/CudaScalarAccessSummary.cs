using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed class CudaScalarAccessSummary
{
    public CudaScalarAccessSummary(ISymbol symbol, int firstLine, bool isLocalDeclaredOutside, bool isRefOrOutParameter, bool isFieldOrStatic)
    {
        Symbol = symbol;
        FirstLine = firstLine;
        IsLocalDeclaredOutside = isLocalDeclaredOutside;
        IsRefOrOutParameter = isRefOrOutParameter;
        IsFieldOrStatic = isFieldOrStatic;
    }

    public ISymbol Symbol { get; }

    public int FirstLine { get; }

    public int? FirstReadBeforeWriteLine { get; set; }

    public int? FirstWriteLine { get; set; }

    public bool IsLocalDeclaredOutside { get; }

    public bool IsRefOrOutParameter { get; }

    public bool IsFieldOrStatic { get; }

    public bool HasRead { get; set; }

    public bool HasWrite { get; set; }

    public bool ReadBeforeWrite { get; set; }

    public bool WrittenUnconditionally { get; set; }

    public bool IsLiveOutAfterLoop { get; set; }

    public bool EscapesOrAddressTaken { get; set; }

    public bool IsCompoundAccumulation { get; set; }
}
