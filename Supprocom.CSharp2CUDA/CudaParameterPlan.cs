using System.Diagnostics.CodeAnalysis;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Supprocom.CSharp2CUDA;

internal sealed record CudaParameterPlan(
    FieldDeclarationSyntax Declaration,
    VariableDeclaratorSyntax Variable,
    IFieldSymbol Symbol,
    string CudaName,
    string ManagedName,
    string CudaType,
    object? BakedValue,
    string? BakedLiteral,
    ITypeSymbol? ElementType = null,
    string? ElementCType = null,
    int ArrayLength = 0,
    CudaMemory Memory = CudaMemory.Constant)
{
    // A baked parameter is one whose value is written into the module.
    public CudaParameterMode Mode => IsBaked ? CudaParameterMode.Baked : CudaParameterMode.Runtime;

    [MemberNotNullWhen(true, nameof(BakedLiteral))]
    public bool IsBaked => BakedLiteral is not null;

    [MemberNotNullWhen(true, nameof(ElementCType))]
    public bool IsArray => ElementCType is not null;

    public string LengthName => CudaName + "_length";
}
