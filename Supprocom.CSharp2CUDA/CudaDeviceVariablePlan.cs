using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Supprocom.CSharp2CUDA;

internal sealed record CudaDeviceVariablePlan(
    FieldDeclarationSyntax Declaration,
    VariableDeclaratorSyntax Variable,
    IFieldSymbol Symbol,
    string EmittedName,
    CudaDeviceVariableKind Kind,
    string CudaType,
    string? InitializerLiteral,
    ITypeSymbol? ElementType = null,
    int ArrayLength = 0)
{
    public bool IsArray => ElementType is not null;
}
