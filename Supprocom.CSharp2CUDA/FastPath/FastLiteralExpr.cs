namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastLiteralExpr(
    FastLiteralKind Kind,
    string RawText,
    ulong UnsignedValue,
    long SignedValue,
    double DoubleValue,
    float FloatValue,
    bool BoolValue,
    int Line) : FastExpr(Line);
