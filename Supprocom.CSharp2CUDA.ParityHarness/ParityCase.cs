using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>
/// One device function to compare: the C# text of the class that holds it, and its primitive signature.
/// </summary>
/// <param name="Id">A unique, stable name such as "op.int.add".</param>
/// <param name="Group">Cases of one group are translated and compiled together.</param>
/// <param name="Category">The report category: operators, conversions, math, intrinsics or corpus.</param>
/// <param name="Source">The complete C# source file that declares <paramref name="ClassName"/>.</param>
/// <param name="ClassName">The fully qualified static class that holds the method.</param>
/// <param name="MethodName">The static method to call.</param>
/// <param name="Parameters">The parameter types, in order.</param>
/// <param name="Return">The return type.</param>
/// <param name="CanTrap">True when the CPU can throw on some inputs (so the device may trap); such a case runs in a child process.</param>
public sealed record ParityCase(
    string Id,
    string Group,
    string Category,
    string Source,
    string ClassName,
    string MethodName,
    ImmutableArray<ParityType> Parameters,
    ParityType Return,
    bool CanTrap = false)
{
    /// <summary>Optional input limits, one per parameter (a null entry leaves that parameter unlimited), or empty for none.</summary>
    public ImmutableArray<ParityDomain?> Domains { get; init; } = [];

    public ParityDomain? DomainOf(int parameter) =>
        Domains.IsDefaultOrEmpty ? null : Domains[parameter];

    public string Signature =>
        $"{ClassName}.{MethodName}({string.Join(", ", Parameters.Select(ParityTypes.Keyword))}) -> {ParityTypes.Keyword(Return)}";
}
