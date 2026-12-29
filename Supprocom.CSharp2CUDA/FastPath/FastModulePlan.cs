using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed class FastModulePlan(
    FastCompilationUnit[] units,
    FastStructSymbol[] orderedStructs,
    Dictionary<string, FastStructSymbol> structsByName,
    FastMethodSymbol[] orderedFunctions,
    FastMethodSymbol[] orderedPrototypes,
    Dictionary<string, FastMethodSymbol> functionsByName,
    HashSet<string> overloadedNames,
    ImmutableArray<CudaEntryPoint> entryPoints,
    bool hasStaticCudaCallsUsing,
    bool hasFunctionsUsing,
    bool hasFunctionsReference = true)
{
    public FastCompilationUnit[] Units { get; } = units;

    public FastStructSymbol[] OrderedStructs { get; } = orderedStructs;

    public Dictionary<string, FastStructSymbol> StructsByName { get; } = structsByName;

    public FastMethodSymbol[] OrderedFunctions { get; } = orderedFunctions;

    public FastMethodSymbol[] OrderedPrototypes { get; } = orderedPrototypes;

    public Dictionary<string, FastMethodSymbol> FunctionsByName { get; } = functionsByName;

    public HashSet<string> OverloadedNames { get; } = overloadedNames;

    public ImmutableArray<CudaEntryPoint> EntryPoints { get; } = entryPoints;

    public bool HasStaticCudaCallsUsing { get; } = hasStaticCudaCallsUsing;

    public bool HasFunctionsUsing { get; } = hasFunctionsUsing;

    public bool HasFunctionsReference { get; } = hasFunctionsReference;
}
