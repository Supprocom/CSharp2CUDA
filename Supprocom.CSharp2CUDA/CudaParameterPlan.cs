using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Supprocom.CSharp2CUDA;

internal sealed record CudaParameterPlan(
    FieldDeclarationSyntax Declaration,
    VariableDeclaratorSyntax Variable,
    IFieldSymbol Symbol,
    string CudaName,
    string ManagedName,
    CudaParameterMode Mode,
    string CudaType,
    object? BakedValue,
    string? BakedLiteral);
