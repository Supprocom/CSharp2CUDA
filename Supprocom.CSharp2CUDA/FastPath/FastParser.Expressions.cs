using System.Globalization;

namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed partial class FastParser
{
    private FastExpr? TryParseExpression()
    {
        var left = TryParseTernary();
        if (left is null || Check(FastTokenKind.FatArrow))
        {
            return null;
        }

        if (!IsAssignmentOperator(Current.Kind))
        {
            return left;
        }

        var op = Advance().Kind;
        var right = TryParseExpression();
        return right is not null ? new FastAssignExpr(op, left, right, left.Line) : null;
    }

    private FastExpr? TryParseTernary()
    {
        var condition = TryParseBinary(1);
        if (condition is null)
        {
            return null;
        }

        if (!Match(FastTokenKind.Question))
        {
            return condition;
        }

        var whenTrue = TryParseExpression();
        if (whenTrue is null || !Match(FastTokenKind.Colon))
        {
            return null;
        }

        var whenFalse = TryParseExpression();
        return whenFalse is not null ? new FastTernaryExpr(condition, whenTrue, whenFalse, condition.Line) : null;
    }

    private FastExpr? TryParseBinary(int minPrecedence)
    {
        var left = TryParseUnary();
        if (left is null)
        {
            return null;
        }

        while (true)
        {
            var precedence = GetBinaryPrecedence(Current.Kind);
            if (precedence < minPrecedence)
            {
                break;
            }

            var op = Advance().Kind;
            var right = TryParseBinary(precedence + 1);
            if (right is null)
            {
                return null;
            }

            left = new FastBinaryExpr(op, left, right, left.Line);
        }

        return left;
    }

    private FastExpr? TryParseUnary()
    {
        if (IsPrefixUnaryOperator(Current.Kind))
        {
            var opToken = Advance();
            var operand = TryParseUnary();
            if (operand is null)
            {
                return null;
            }

            return opToken.Kind == FastTokenKind.Minus
                ? TryCreateNegatedExpr(opToken.Line, operand)
                : new FastUnaryExpr(opToken.Kind, operand, false, opToken.Line);
        }

        if (Check(FastTokenKind.LParen) && TryParseCast(out var castExpr))
        {
            return castExpr;
        }

        return TryParsePostfix();
    }

    private static FastExpr? TryCreateNegatedExpr(int line, FastExpr operand)
    {
        if (TryUnwrapLiteral(operand) is not { } literal)
        {
            return new FastUnaryExpr(FastTokenKind.Minus, operand, false, line);
        }

        if ((literal.Kind == FastLiteralKind.Int && literal.SignedValue == int.MinValue) ||
            (literal.Kind == FastLiteralKind.Long && literal.SignedValue == long.MinValue))
        {
            return null;
        }

        var isDirectLiteral = operand is FastLiteralExpr;
        if (literal.Kind == FastLiteralKind.ULong)
        {
            if (isDirectLiteral &&
                literal.UnsignedValue == 9223372036854775808UL &&
                IsDecimalIntLiteralWithoutUnsignedSuffix(literal.RawText.AsSpan(), out _))
            {
                return new FastLiteralExpr(
                    FastLiteralKind.Long,
                    $"-{literal.RawText}",
                    unchecked((ulong)long.MinValue),
                    long.MinValue,
                    0.0,
                    0.0f,
                    false,
                    line);
            }

            return null;
        }

        if (literal.Kind is FastLiteralKind.UInt or FastLiteralKind.Long &&
            literal.UnsignedValue == 2147483648UL)
        {
            if (isDirectLiteral &&
                IsDecimalIntLiteralWithoutUnsignedSuffix(literal.RawText.AsSpan(), out var hasL) &&
                !hasL)
            {
                return new FastLiteralExpr(
                    FastLiteralKind.Int,
                    $"-{literal.RawText}",
                    unchecked((ulong)int.MinValue),
                    int.MinValue,
                    0.0,
                    0.0f,
                    false,
                    line);
            }

            return null;
        }

        return new FastUnaryExpr(FastTokenKind.Minus, operand, false, line);
    }

    private static FastLiteralExpr? TryUnwrapLiteral(FastExpr expr)
    {
        while (expr is FastParenExpr paren)
        {
            expr = paren.Inner;
        }

        return expr as FastLiteralExpr;
    }

    private static bool IsDecimalIntLiteralWithoutUnsignedSuffix(ReadOnlySpan<char> raw, out bool hasL)
    {
        var body = ExtractIntSuffix(raw, out var hasU, out hasL);
        if (hasU || body.IsEmpty)
        {
            return false;
        }

        return body.Length < 2 || body[0] != '0' || body[1] is not ('x' or 'X' or 'b' or 'B');
    }

    private bool TryParseCast(out FastExpr? result)
    {
        result = null;
        var savedPosition = position;
        var openParen = Advance();
        var firstKind = Current.Kind;
        var typeRef = TryParseTypeRef();
        if (typeRef is null || !Match(FastTokenKind.RParen))
        {
            position = savedPosition;
            return false;
        }

        var isUnambiguousType = IsPrimitiveTypeToken(firstKind) ||
            firstKind is FastTokenKind.Void or FastTokenKind.NInt or FastTokenKind.NUInt ||
            typeRef.PointerDepth > 0 ||
            typeRef.TypeArgument is not null;

        if (!isUnambiguousType && !CanStartCastOperand(Current.Kind))
        {
            position = savedPosition;
            return false;
        }

        var operand = TryParseUnary();
        result = operand is not null ? new FastCastExpr(typeRef, operand, openParen.Line) : null;
        return true;
    }

    private FastExpr? TryParsePostfix()
    {
        var expr = TryParsePrimary();
        if (expr is null)
        {
            return null;
        }

        while (true)
        {
            switch (Current.Kind)
            {
                case FastTokenKind.Dot:
                case FastTokenKind.Arrow:
                    expr = TryParseMemberAccess(expr);
                    break;
                case FastTokenKind.LBracket:
                    expr = TryParseIndexAccess(expr);
                    break;
                case FastTokenKind.LParen:
                    var args = TryParseArgumentList();
                    expr = args is not null ? new FastCallExpr(expr, args, expr.Line) : null;
                    break;
                case FastTokenKind.PlusPlus:
                case FastTokenKind.MinusMinus:
                    expr = new FastUnaryExpr(Advance().Kind, expr, true, expr.Line);
                    break;
                default:
                    return expr;
            }

            if (expr is null)
            {
                return null;
            }
        }
    }

    private FastMemberExpr? TryParseMemberAccess(FastExpr target)
    {
        var isArrow = Advance().Kind == FastTokenKind.Arrow;
        if (!Check(FastTokenKind.Identifier))
        {
            return null;
        }

        var memberToken = Advance();
        return new FastMemberExpr(target, GetText(memberToken), isArrow, target.Line);
    }

    private FastIndexExpr? TryParseIndexAccess(FastExpr target)
    {
        Advance();
        var index = TryParseExpression();
        if (index is null || !Match(FastTokenKind.RBracket))
        {
            return null;
        }

        return new FastIndexExpr(target, index, target.Line);
    }

    private FastExpr? TryParsePrimary() => Current.Kind switch
    {
        FastTokenKind.True => CreateBoolLiteral(true),
        FastTokenKind.False => CreateBoolLiteral(false),
        FastTokenKind.Null => CreateNullLiteral(),
        FastTokenKind.CharLiteral => TryParseCharLiteral(),
        FastTokenKind.IntLiteral => TryParseIntLiteral(),
        FastTokenKind.FloatLiteral => TryParseFloatLiteral(),
        FastTokenKind.Identifier => CreateIdentifierExpression(),
        FastTokenKind.LParen => TryParseParenExpression(),
        FastTokenKind.Default => TryParseDefaultExpression(),
        FastTokenKind.Sizeof => TryParseSizeofExpression(),
        FastTokenKind.Stackalloc => TryParseStackallocExpression(),
        FastTokenKind.New => TryParseObjectCreateExpression(),
        _ when IsPrimitiveTypeToken(Current.Kind) && Peek(1).Kind == FastTokenKind.Dot =>
            CreateIdentifierExpression(),
        _ => null
    };

    private FastLiteralExpr CreateBoolLiteral(bool value)
    {
        var token = Advance();
        return new FastLiteralExpr(
            FastLiteralKind.Bool,
            value ? "true" : "false",
            0UL,
            0L,
            0.0,
            0.0f,
            value,
            token.Line);
    }

    private FastLiteralExpr CreateNullLiteral()
    {
        var token = Advance();
        return new FastLiteralExpr(
            FastLiteralKind.Null,
            "null",
            0UL,
            0L,
            0.0,
            0.0f,
            false,
            token.Line);
    }

    private FastIdentExpr CreateIdentifierExpression()
    {
        var token = Advance();
        return new FastIdentExpr(GetText(token), token.Line);
    }

    private FastParenExpr? TryParseParenExpression()
    {
        var openParen = Advance();
        var inner = TryParseExpression();
        if (inner is null || !Match(FastTokenKind.RParen) || Check(FastTokenKind.FatArrow))
        {
            return null;
        }

        return new FastParenExpr(inner, openParen.Line);
    }

    private FastDefaultExpr? TryParseDefaultExpression()
    {
        var defaultToken = Advance();
        if (!Match(FastTokenKind.LParen))
        {
            return new FastDefaultExpr(null, defaultToken.Line);
        }

        var typeRef = TryParseTypeRef();
        if (typeRef is null || !Match(FastTokenKind.RParen))
        {
            return null;
        }

        return new FastDefaultExpr(typeRef, defaultToken.Line);
    }

    private FastSizeofExpr? TryParseSizeofExpression()
    {
        var sizeofToken = Advance();
        if (!Match(FastTokenKind.LParen))
        {
            return null;
        }

        var typeRef = TryParseTypeRef();
        if (typeRef is null || !Match(FastTokenKind.RParen))
        {
            return null;
        }

        return new FastSizeofExpr(typeRef, sizeofToken.Line);
    }

    private FastStackallocExpr? TryParseStackallocExpression()
    {
        var stackallocToken = Advance();
        var elementType = TryParseTypeRef();
        if (elementType is null || !Match(FastTokenKind.LBracket))
        {
            return null;
        }

        if (Match(FastTokenKind.RBracket))
        {
            var initializers = TryParseBraceInitializerList();
            return initializers is not null
                ? new FastStackallocExpr(elementType, null, initializers, stackallocToken.Line)
                : null;
        }

        var countExpr = TryParseExpression();
        if (countExpr is null || !Match(FastTokenKind.RBracket))
        {
            return null;
        }

        FastExpr[]? optInitializers = null;
        if (Check(FastTokenKind.LBrace))
        {
            optInitializers = TryParseBraceInitializerList();
            if (optInitializers is null)
            {
                return null;
            }
        }

        return new FastStackallocExpr(elementType, countExpr, optInitializers, stackallocToken.Line);
    }

    private FastExpr[]? TryParseBraceInitializerList()
    {
        if (!Match(FastTokenKind.LBrace))
        {
            return null;
        }

        if (Match(FastTokenKind.RBrace))
        {
            return [];
        }

        var items = new List<FastExpr>();
        while (true)
        {
            var expr = TryParseExpression();
            if (expr is null)
            {
                return null;
            }

            items.Add(expr);
            if (!Match(FastTokenKind.Comma) || Check(FastTokenKind.RBrace))
            {
                break;
            }
        }

        if (!Match(FastTokenKind.RBrace))
        {
            return null;
        }

        return [.. items];
    }

    private FastObjectCreateExpr? TryParseObjectCreateExpression()
    {
        var newToken = Advance();
        var typeRef = TryParseTypeRef();
        if (typeRef is null || typeRef.PointerDepth > 0 || !Check(FastTokenKind.LParen))
        {
            return null;
        }

        var args = TryParseArgumentList();
        if (args is null || Check(FastTokenKind.LBrace))
        {
            return null;
        }

        return new FastObjectCreateExpr(typeRef, args, newToken.Line);
    }

    private FastCallArg[]? TryParseArgumentList()
    {
        if (!Match(FastTokenKind.LParen))
        {
            return null;
        }

        if (Match(FastTokenKind.RParen))
        {
            return [];
        }

        var args = new List<FastCallArg>();
        while (true)
        {
            var arg = TryParseCallArgument();
            if (arg is null)
            {
                return null;
            }

            args.Add(arg);
            if (!Match(FastTokenKind.Comma))
            {
                break;
            }
        }

        if (!Match(FastTokenKind.RParen))
        {
            return null;
        }

        return [.. args];
    }

    private FastCallArg? TryParseCallArgument()
    {
        if (Check(FastTokenKind.Identifier) && Peek(1).Kind == FastTokenKind.Colon)
        {
            return null;
        }

        var argLine = Current.Line;
        var refKind = Current.Kind switch
        {
            FastTokenKind.Ref => FastParamRefKind.Ref,
            FastTokenKind.In => FastParamRefKind.In,
            FastTokenKind.Out => FastParamRefKind.Out,
            _ => FastParamRefKind.None
        };
        if (refKind != FastParamRefKind.None)
        {
            Advance();
        }

        var expr = TryParseExpression();
        return expr is not null ? new FastCallArg(expr, refKind, argLine) : null;
    }

    private FastLiteralExpr? TryParseCharLiteral()
    {
        var token = Advance();
        var span = GetSpan(token);
        if (span.Length < 3 || span[0] != '\'' || span[^1] != '\'' ||
            !TryDecodeCharLiteral(span[1..^1], out var ch))
        {
            return null;
        }

        return new FastLiteralExpr(FastLiteralKind.Char, GetText(token), ch, ch, 0.0, 0.0f, false, token.Line);
    }

    private FastLiteralExpr? TryParseIntLiteral()
    {
        var token = Advance();
        var body = ExtractIntSuffix(GetSpan(token), out var hasU, out var hasL);
        if (!TryParseUInt64Value(body, out var value))
        {
            return null;
        }

        var kind = ClassifyIntLiteral(value, hasU, hasL);
        return new FastLiteralExpr(
            kind,
            GetText(token),
            value,
            unchecked((long)value),
            0.0,
            0.0f,
            false,
            token.Line);
    }

    private FastLiteralExpr? TryParseFloatLiteral()
    {
        var token = Advance();
        var span = GetSpan(token);
        if (span.IsEmpty || span[^1] is 'm' or 'M')
        {
            return null;
        }

        var isFloat = span[^1] is 'f' or 'F';
        var body = isFloat || span[^1] is 'd' or 'D' ? span[..^1] : span;
        if (body.IsEmpty || body[^1] == '_')
        {
            return null;
        }

        Span<char> buffer = stackalloc char[256];
        var len = StripUnderscores(body, buffer);
        if (len <= 0 || !TryParseRealValue(buffer[..len], isFloat, out var doubleValue, out var floatValue))
        {
            return null;
        }

        var kind = isFloat ? FastLiteralKind.Float : FastLiteralKind.Double;
        return new FastLiteralExpr(kind, GetText(token), 0UL, 0L, doubleValue, floatValue, false, token.Line);
    }

    private static bool TryDecodeCharLiteral(ReadOnlySpan<char> inner, out char value)
    {
        value = '\0';
        if (inner.Length == 1)
        {
            if (inner[0] is '\\' or '\'' or '\r' or '\n' or '\u0085' or '\u2028' or '\u2029')
            {
                return false;
            }

            value = inner[0];
            return true;
        }

        if (inner.Length == 2 && inner[0] == '\\')
        {
            var decoded = TryDecodeSimpleCharEscape(inner[1]);
            if (decoded is null)
            {
                return false;
            }

            value = decoded.Value;
            return true;
        }

        if (inner.Length == 6 && inner[0] == '\\' && inner[1] == 'u' &&
            IsAsciiHex4(inner[2..]) &&
            ushort.TryParse(inner[2..], NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out var code))
        {
            value = (char)code;
            return true;
        }

        return false;
    }

    private static bool IsAsciiHex4(ReadOnlySpan<char> hex) =>
        hex.Length == 4 &&
        char.IsAsciiHexDigit(hex[0]) &&
        char.IsAsciiHexDigit(hex[1]) &&
        char.IsAsciiHexDigit(hex[2]) &&
        char.IsAsciiHexDigit(hex[3]);

    private static char? TryDecodeSimpleCharEscape(char escaped) => escaped switch
    {
        '0' => '\0',
        'a' => '\a',
        'b' => '\b',
        'f' => '\f',
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        'v' => '\v',
        '\\' => '\\',
        '\'' => '\'',
        '"' => '"',
        _ => null
    };

    private static ReadOnlySpan<char> ExtractIntSuffix(
        ReadOnlySpan<char> span,
        out bool hasU,
        out bool hasL)
    {
        hasU = false;
        hasL = false;
        if (span.Length >= 2)
        {
            var c1 = span[^2];
            var c2 = span[^1];
            if ((c1 is 'u' or 'U' && c2 is 'l' or 'L') ||
                (c1 is 'l' or 'L' && c2 is 'u' or 'U'))
            {
                hasU = true;
                hasL = true;
                return span[..^2];
            }
        }

        if (!span.IsEmpty)
        {
            var last = span[^1];
            if (last is 'u' or 'U')
            {
                hasU = true;
                return span[..^1];
            }

            if (last is 'l' or 'L')
            {
                hasL = true;
                return span[..^1];
            }
        }

        return span;
    }

    private static bool TryParseUInt64Value(ReadOnlySpan<char> body, out ulong value)
    {
        value = 0;
        if (body.IsEmpty || body[^1] == '_')
        {
            return false;
        }

        if (body.Length >= 2 && body[0] == '0' && body[1] is 'x' or 'X')
        {
            Span<char> hexBuffer = stackalloc char[128];
            var hexLen = StripUnderscores(body[2..], hexBuffer);
            return hexLen > 0 && ulong.TryParse(
                hexBuffer[..hexLen],
                NumberStyles.AllowHexSpecifier,
                CultureInfo.InvariantCulture,
                out value);
        }

        if (body.Length >= 2 && body[0] == '0' && body[1] is 'b' or 'B')
        {
            return TryParseBinaryUInt64(body[2..], out value);
        }

        if (body[0] == '_')
        {
            return false;
        }

        Span<char> decBuffer = stackalloc char[128];
        var decLen = StripUnderscores(body, decBuffer);
        return decLen > 0 && ulong.TryParse(
            decBuffer[..decLen],
            NumberStyles.None,
            CultureInfo.InvariantCulture,
            out value);
    }

    private static bool TryParseBinaryUInt64(ReadOnlySpan<char> digits, out ulong value)
    {
        value = 0;
        var hasDigit = false;
        foreach (ref readonly var ch in digits)
        {
            if (ch == '_')
            {
                continue;
            }

            if (ch is not ('0' or '1') || (value & (1UL << 63)) != 0)
            {
                return false;
            }

            value = (value << 1) | (uint)(ch - '0');
            hasDigit = true;
        }

        return hasDigit;
    }

    private static FastLiteralKind ClassifyIntLiteral(ulong value, bool hasU, bool hasL)
    {
        if (hasU && hasL)
        {
            return FastLiteralKind.ULong;
        }

        if (hasU)
        {
            return value <= uint.MaxValue ? FastLiteralKind.UInt : FastLiteralKind.ULong;
        }

        if (hasL)
        {
            return value <= long.MaxValue ? FastLiteralKind.Long : FastLiteralKind.ULong;
        }

        if (value <= int.MaxValue)
        {
            return FastLiteralKind.Int;
        }

        if (value <= uint.MaxValue)
        {
            return FastLiteralKind.UInt;
        }

        return value <= long.MaxValue ? FastLiteralKind.Long : FastLiteralKind.ULong;
    }

    private static bool TryParseRealValue(
        ReadOnlySpan<char> cleaned,
        bool isFloat,
        out double doubleValue,
        out float floatValue)
    {
        const NumberStyles style = NumberStyles.AllowDecimalPoint | NumberStyles.AllowExponent;
        if (isFloat)
        {
            if (float.TryParse(cleaned, style, CultureInfo.InvariantCulture, out floatValue) &&
                float.IsFinite(floatValue))
            {
                doubleValue = floatValue;
                return true;
            }

            doubleValue = 0.0;
            return false;
        }

        floatValue = 0.0f;
        return double.TryParse(cleaned, style, CultureInfo.InvariantCulture, out doubleValue) &&
            double.IsFinite(doubleValue);
    }

    private static int StripUnderscores(ReadOnlySpan<char> input, Span<char> destination)
    {
        var written = 0;
        foreach (ref readonly var ch in input)
        {
            if (ch == '_')
            {
                continue;
            }

            if (written >= destination.Length)
            {
                return -1;
            }

            destination[written++] = ch;
        }

        return written;
    }

    private static bool IsAssignmentOperator(FastTokenKind kind) => kind switch
    {
        FastTokenKind.Assign or
        FastTokenKind.PlusAssign or
        FastTokenKind.MinusAssign or
        FastTokenKind.StarAssign or
        FastTokenKind.SlashAssign or
        FastTokenKind.PercentAssign or
        FastTokenKind.AmpAssign or
        FastTokenKind.PipeAssign or
        FastTokenKind.CaretAssign or
        FastTokenKind.ShlAssign or
        FastTokenKind.ShrAssign or
        FastTokenKind.UShrAssign => true,
        _ => false
    };

    private static int GetBinaryPrecedence(FastTokenKind kind) => kind switch
    {
        FastTokenKind.PipePipe => 1,
        FastTokenKind.AmpAmp => 2,
        FastTokenKind.Pipe => 3,
        FastTokenKind.Caret => 4,
        FastTokenKind.Amp => 5,
        FastTokenKind.EqEq or FastTokenKind.BangEq => 6,
        FastTokenKind.Lt or FastTokenKind.LtEq or FastTokenKind.Gt or FastTokenKind.GtEq => 7,
        FastTokenKind.Shl or FastTokenKind.Shr or FastTokenKind.UShr => 8,
        FastTokenKind.Plus or FastTokenKind.Minus => 9,
        FastTokenKind.Star or FastTokenKind.Slash or FastTokenKind.Percent => 10,
        _ => 0
    };

    private static bool IsPrefixUnaryOperator(FastTokenKind kind) => kind switch
    {
        FastTokenKind.Plus or
        FastTokenKind.Minus or
        FastTokenKind.Bang or
        FastTokenKind.Tilde or
        FastTokenKind.PlusPlus or
        FastTokenKind.MinusMinus or
        FastTokenKind.Star or
        FastTokenKind.Amp => true,
        _ => false
    };

    private static bool CanStartCastOperand(FastTokenKind kind) => kind switch
    {
        FastTokenKind.Identifier or
        FastTokenKind.IntLiteral or
        FastTokenKind.FloatLiteral or
        FastTokenKind.CharLiteral or
        FastTokenKind.StringLiteral or
        FastTokenKind.LParen or
        FastTokenKind.Tilde or
        FastTokenKind.Bang or
        FastTokenKind.True or
        FastTokenKind.False or
        FastTokenKind.Null or
        FastTokenKind.Default or
        FastTokenKind.Sizeof or
        FastTokenKind.New or
        FastTokenKind.Stackalloc or
        FastTokenKind.Ref or
        FastTokenKind.Bool or
        FastTokenKind.Byte or
        FastTokenKind.SByte or
        FastTokenKind.Short or
        FastTokenKind.UShort or
        FastTokenKind.Int or
        FastTokenKind.UInt or
        FastTokenKind.Long or
        FastTokenKind.ULong or
        FastTokenKind.Char or
        FastTokenKind.Float or
        FastTokenKind.Double or
        FastTokenKind.NInt or
        FastTokenKind.NUInt => true,
        _ => false
    };
}
