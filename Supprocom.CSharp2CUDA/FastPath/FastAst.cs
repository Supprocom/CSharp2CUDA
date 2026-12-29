namespace Supprocom.CSharp2CUDA.FastPath;

internal enum FastParamRefKind
{
    None,
    In,
    Ref,
    Out
}

internal enum FastLiteralKind
{
    Bool,
    Int,
    UInt,
    Long,
    ULong,
    Float,
    Double,
    Char,
    Null
}

internal sealed record FastTypeRef(
    string Name,
    int PointerDepth,
    bool IsReadOnlySpan,
    FastTypeRef? TypeArgument,
    int Line);

internal sealed record FastAttrArg(string? Name, string RawValue, FastLiteralKind LiteralKind);

internal sealed record FastAttr(string Name, FastAttrArg[] Arguments, int Line);

internal sealed record FastUsingDirective(string Target, bool IsStatic, int Line);

internal sealed record FastCompilationUnit(
    FastSourceFile SourceFile,
    FastUsingDirective[] Usings,
    string? Namespace,
    FastStructDecl[] TopLevelStructs,
    FastClassDecl[] Classes);

internal sealed record FastClassDecl(
    string Name,
    bool IsStatic,
    bool IsUnsafe,
    FastAttr[] Attributes,
    FastStructDecl[] NestedStructs,
    FastFieldDecl[] Fields,
    FastMethodDecl[] Methods,
    int Line);

internal sealed record FastStructDecl(
    string Name,
    bool IsReadOnly,
    FastAttr[] Attributes,
    FastFieldDecl[] Fields,
    int Line);

internal sealed record FastFieldDecl(
    string Name,
    FastTypeRef Type,
    bool IsStatic,
    bool IsConst,
    bool IsReadOnly,
    FastExpr? Initializer,
    int Line);

internal sealed record FastParamDecl(
    string Name,
    FastTypeRef Type,
    FastParamRefKind RefKind,
    FastAttr[] Attributes,
    int Line);

internal sealed record FastMethodDecl(
    string Name,
    FastTypeRef ReturnType,
    FastParamDecl[] Parameters,
    FastAttr[] Attributes,
    FastBlockStmt? Body,
    bool IsArrowThrowNotSupported,
    bool IsMultilineParameterList,
    int SignatureLine,
    int OpenBraceLine,
    int CloseBraceLine);

internal abstract record FastStmt(int Line, int EndLine);

internal sealed record FastBlockStmt(FastStmt[] Statements, int Line, int EndLine) : FastStmt(Line, EndLine);

internal sealed record FastEmptyStmt(int Line) : FastStmt(Line, Line);

internal sealed record FastVarDeclarator(string Name, FastExpr? Initializer, int Line);

internal sealed record FastLocalDeclStmt(
    FastTypeRef? Type,
    bool IsConst,
    bool IsVar,
    FastVarDeclarator[] Declarators,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);

internal sealed record FastExprStmt(FastExpr Expression, int Line, int EndLine) : FastStmt(Line, EndLine);

internal sealed record FastIfStmt(
    FastExpr Condition,
    FastStmt ThenBranch,
    FastStmt? ElseBranch,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);

internal sealed record FastForStmt(
    FastLocalDeclStmt? Declaration,
    FastExpr[] Initializers,
    FastExpr? Condition,
    FastExpr[] Incrementors,
    FastStmt Body,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);

internal sealed record FastWhileStmt(
    FastExpr Condition,
    FastStmt Body,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);

internal sealed record FastDoWhileStmt(
    FastStmt Body,
    FastExpr Condition,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);

internal sealed record FastSwitchLabel(FastExpr? Value, bool IsDefault, int Line);

internal sealed record FastSwitchSection(FastSwitchLabel[] Labels, FastStmt[] Statements, int Line);

internal sealed record FastSwitchStmt(
    FastExpr Expression,
    FastSwitchSection[] Sections,
    int Line,
    int EndLine) : FastStmt(Line, EndLine);

internal sealed record FastReturnStmt(FastExpr? Expression, int Line, int EndLine) : FastStmt(Line, EndLine);

internal sealed record FastBreakStmt(int Line) : FastStmt(Line, Line);

internal sealed record FastContinueStmt(int Line) : FastStmt(Line, Line);

internal abstract record FastExpr(int Line);

internal sealed record FastLiteralExpr(
    FastLiteralKind Kind,
    string RawText,
    ulong UnsignedValue,
    long SignedValue,
    double DoubleValue,
    float FloatValue,
    bool BoolValue,
    int Line) : FastExpr(Line);

internal sealed record FastIdentExpr(string Name, int Line) : FastExpr(Line);

internal sealed record FastMemberExpr(FastExpr Target, string MemberName, bool IsArrow, int Line) : FastExpr(Line);

internal sealed record FastIndexExpr(FastExpr Target, FastExpr Index, int Line) : FastExpr(Line);

internal sealed record FastCallArg(FastExpr Expression, FastParamRefKind RefKind, int Line);

internal sealed record FastCallExpr(FastExpr Callee, FastCallArg[] Arguments, int Line) : FastExpr(Line);

internal sealed record FastUnaryExpr(FastTokenKind Operator, FastExpr Operand, bool IsPostfix, int Line) : FastExpr(Line);

internal sealed record FastBinaryExpr(FastTokenKind Operator, FastExpr Left, FastExpr Right, int Line) : FastExpr(Line);

internal sealed record FastAssignExpr(FastTokenKind Operator, FastExpr Target, FastExpr Value, int Line) : FastExpr(Line);

internal sealed record FastTernaryExpr(FastExpr Condition, FastExpr WhenTrue, FastExpr WhenFalse, int Line) : FastExpr(Line);

internal sealed record FastCastExpr(FastTypeRef TargetType, FastExpr Operand, int Line) : FastExpr(Line);

internal sealed record FastParenExpr(FastExpr Inner, int Line) : FastExpr(Line);

internal sealed record FastDefaultExpr(FastTypeRef? Type, int Line) : FastExpr(Line);

internal sealed record FastSizeofExpr(FastTypeRef Type, int Line) : FastExpr(Line);

internal sealed record FastStackallocExpr(
    FastTypeRef ElementType,
    FastExpr? CountExpression,
    FastExpr[]? Initializers,
    int Line) : FastExpr(Line);

internal sealed record FastObjectCreateExpr(
    FastTypeRef Type,
    FastCallArg[] Arguments,
    int Line) : FastExpr(Line);
