namespace Supprocom.CSharp2CUDA.FastPath;

internal enum FastTokenKind
{
    Eof,
    Identifier,
    IntLiteral,
    FloatLiteral,
    CharLiteral,
    StringLiteral,

    // Keywords
    Bool,
    Break,
    Byte,
    Case,
    Char,
    Class,
    Const,
    Continue,
    Default,
    Do,
    Double,
    Else,
    Extern,
    False,
    Float,
    For,
    If,
    In,
    Int,
    Internal,
    Long,
    Namespace,
    New,
    NInt,
    NUInt,
    Null,
    Out,
    Private,
    Public,
    ReadOnly,
    Ref,
    Return,
    SByte,
    Short,
    Sizeof,
    Stackalloc,
    Static,
    Struct,
    Switch,
    Throw,
    True,
    UInt,
    ULong,
    Unsafe,
    UShort,
    Using,
    Var,
    Void,
    While,

    // Punctuation & operators
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semicolon,
    Comma,
    Dot,
    Arrow,
    Question,
    Colon,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Bang,
    Assign,
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,
    PercentAssign,
    AmpAssign,
    PipeAssign,
    CaretAssign,
    ShlAssign,
    ShrAssign,
    UShrAssign,
    PlusPlus,
    MinusMinus,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    AmpAmp,
    PipePipe,
    Shl,
    Shr,
    UShr,
    FatArrow
}

internal readonly record struct FastToken(
    FastTokenKind Kind,
    int Start,
    int Length,
    int Line,
    int EndLine)
{
    public ReadOnlySpan<char> AsSpan(string source) => source.AsSpan(Start, Length);

    public string GetText(string source) => source.Substring(Start, Length);
}

internal sealed class FastSourceFile(string filePath, string source, FastToken[] tokens)
{
    public string FilePath { get; } = filePath;

    public string Source { get; } = source;

    public FastToken[] Tokens { get; } = tokens;
}
