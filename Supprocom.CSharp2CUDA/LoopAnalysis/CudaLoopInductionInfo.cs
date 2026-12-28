using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaLoopInductionInfo(
    CudaLoopKind Kind,
    bool IsCanonical,
    ISymbol? VariableSymbol,
    string? VariableName,
    int VariableLine,
    ITypeSymbol? VariableType,
    CudaLoopBoundKind BoundKind,
    CudaLoopStepDirection StepDirection,
    long? StartConstant,
    long? BoundConstant,
    ISymbol? BoundSymbol,
    string? StartText,
    string? BoundText,
    long? StepConstant,
    bool HasUnitStep,
    bool HasInvariantBounds,
    bool HasInvariantStep,
    bool MutatesLimit,
    string? MutatedLimitName,
    int? MutatedLimitLine,
    bool IsInductionVariableMutated,
    CudaLoopCollectionKind CollectionKind,
    ISymbol? CollectionSymbol,
    string? CollectionName,
    IOperation? StartOperation = null,
    IOperation? BoundOperation = null);
