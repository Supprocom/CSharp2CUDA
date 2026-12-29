namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastLocalDeclStmt(
    FastTypeRef? Type,
    bool IsConst,
    bool IsVar,
    FastVarDeclarator[] Declarators,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);
