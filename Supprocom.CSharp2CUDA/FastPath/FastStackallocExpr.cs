namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastStackallocExpr(
    FastTypeRef ElementType,
    FastExpr? CountExpression,
    FastExpr[]? Initializers,
    int Line) : FastExpr(Line);
