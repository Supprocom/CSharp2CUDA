namespace Supprocom.CSharp2CUDA.FastPath;

internal static class FastLexer
{
    public static FastSourceFile? TryLex(string filePath, string source)
    {
        ArgumentNullException.ThrowIfNull(filePath);
        ArgumentNullException.ThrowIfNull(source);

        var span = source.AsSpan();
        var length = span.Length;
        var tokens = new List<FastToken>(length / 6 + 1);
        var pos = length > 0 && span[0] == '\uFEFF' ? 1 : 0;
        var line = 1;
        var atLineStart = true;

        while (pos < length)
        {
            if (!TrySkipTrivia(span, ref pos, ref line, ref atLineStart))
                return null;
            if (pos >= length)
                break;

            atLineStart = false;
            if (!TryScanToken(span, ref pos, line, tokens))
                return null;
        }

        tokens.Add(new FastToken(FastTokenKind.Eof, length, 0, line, line));
        return new FastSourceFile(filePath, source, tokens.ToArray());
    }

    private static bool TrySkipTrivia(
        ReadOnlySpan<char> span,
        ref int pos,
        ref int line,
        ref bool atLineStart)
    {
        var length = span.Length;
        while (pos < length)
        {
            var c = span[pos];
            if (IsHorizontalWhitespace(c))
            {
                pos++;
            }
            else if (c is '\r' or '\n')
            {
                pos += c == '\r' && pos + 1 < length && span[pos + 1] == '\n' ? 2 : 1;
                line++;
                atLineStart = true;
            }
            else if (c == '/' && pos + 1 < length && span[pos + 1] == '/')
            {
                pos += 2;
                if (!TrySkipLineCommentBody(span, ref pos))
                    return false;
            }
            else if (c == '/' && pos + 1 < length && span[pos + 1] == '*')
            {
                if (!TrySkipBlockComment(span, ref pos, ref line, ref atLineStart))
                    return false;
            }
            else if (c == '#')
            {
                if (!atLineStart || !TrySkipPragmaWarning(span, ref pos))
                    return false;
            }
            else
            {
                return true;
            }
        }

        return true;
    }

    private static bool TrySkipBlockComment(
        ReadOnlySpan<char> span,
        ref int pos,
        ref int line,
        ref bool atLineStart)
    {
        var length = span.Length;
        pos += 2;
        while (pos < length)
        {
            var ch = span[pos];
            if (ch == '*' && pos + 1 < length && span[pos + 1] == '/')
            {
                pos += 2;
                atLineStart = false;
                return true;
            }

            if (ch is '\r' or '\n')
            {
                pos += ch == '\r' && pos + 1 < length && span[pos + 1] == '\n' ? 2 : 1;
                line++;
            }
            else if (IsUnicodeNewLine(ch))
            {
                return false;
            }
            else
            {
                pos++;
            }
        }

        return false;
    }

    private static bool TrySkipLineCommentBody(ReadOnlySpan<char> span, ref int pos)
    {
        var length = span.Length;
        while (pos < length)
        {
            var ch = span[pos];
            if (ch is '\r' or '\n')
                return true;
            if (IsUnicodeNewLine(ch))
                return false;
            pos++;
        }

        return true;
    }

    private static bool TrySkipPragmaWarning(ReadOnlySpan<char> span, ref int pos)
    {
        var length = span.Length;
        pos++;
        SkipDirectiveSpaces(span, ref pos);
        if (pos + 6 >= length || span.Slice(pos, 6) is not "pragma" || !IsDirectiveSpace(span[pos + 6]))
            return false;
        pos += 6;

        SkipDirectiveSpaces(span, ref pos);
        if (pos + 7 >= length || span.Slice(pos, 7) is not "warning" || !IsDirectiveSpace(span[pos + 7]))
            return false;
        pos += 7;

        SkipDirectiveSpaces(span, ref pos);
        if (pos + 7 > length || span.Slice(pos, 7) is not ("disable" or "restore"))
            return false;
        pos += 7;

        if (TryFinishPragmaLine(span, ref pos, out var lineValid))
            return lineValid;
        if (!IsDirectiveSpace(span[pos]))
            return false;

        SkipDirectiveSpaces(span, ref pos);
        return TryFinishPragmaLine(span, ref pos, out lineValid)
            ? lineValid
            : TrySkipPragmaWarningList(span, ref pos);
    }

    private static bool TryFinishPragmaLine(ReadOnlySpan<char> span, ref int pos, out bool isValid)
    {
        if (pos >= span.Length || span[pos] is '\r' or '\n')
        {
            isValid = true;
            return true;
        }

        var ch = span[pos];
        if (IsUnicodeNewLine(ch))
        {
            isValid = false;
            return true;
        }

        if (ch == '/' && pos + 1 < span.Length && span[pos + 1] == '/')
        {
            pos += 2;
            isValid = TrySkipLineCommentBody(span, ref pos);
            return true;
        }

        isValid = false;
        return false;
    }

    private static bool TrySkipPragmaWarningList(ReadOnlySpan<char> span, ref int pos)
    {
        while (true)
        {
            if (!TryConsumePragmaWarningId(span, ref pos))
                return false;

            SkipDirectiveSpaces(span, ref pos);
            if (TryFinishPragmaLine(span, ref pos, out var lineValid))
                return lineValid;

            if (span[pos] != ',')
                return false;
            pos++;
            SkipDirectiveSpaces(span, ref pos);
        }
    }

    private static bool TryConsumePragmaWarningId(ReadOnlySpan<char> span, ref int pos)
    {
        var length = span.Length;
        if (pos >= length)
            return false;

        var start = pos;
        var first = span[pos];
        if (char.IsAsciiDigit(first))
        {
            var value = 0L;
            while (pos < length && char.IsAsciiDigit(span[pos]))
            {
                value = value * 10 + (span[pos] - '0');
                if (value > int.MaxValue)
                    return false;
                pos++;
            }

            return value > 0 && (pos >= length || !IsIdentPart(span[pos]));
        }

        if (!IsIdentStart(first))
            return false;

        pos++;
        while (pos < length && IsIdentPart(span[pos]))
            pos++;

        if (pos < length && (span[pos] == '\\' || !char.IsAscii(span[pos])))
            return false;

        return ClassifyWord(span.Slice(start, pos - start)) == FastTokenKind.Identifier;
    }

    private static void SkipDirectiveSpaces(ReadOnlySpan<char> span, ref int pos)
    {
        var length = span.Length;
        while (pos < length && IsDirectiveSpace(span[pos]))
            pos++;
    }

    private static bool TryScanToken(
        ReadOnlySpan<char> span,
        ref int pos,
        int line,
        List<FastToken> tokens)
    {
        var c = span[pos];
        if (IsIdentStart(c))
            return TryScanIdentifierOrKeyword(span, ref pos, line, tokens);
        if (char.IsAsciiDigit(c))
            return TryScanNumber(span, ref pos, line, tokens);
        if (c == '.')
            return TryScanDotOrFloat(span, ref pos, line, tokens);
        if (c == '"')
            return TryScanString(span, ref pos, line, tokens);
        if (c == '\'')
            return TryScanChar(span, ref pos, line, tokens);
        return TryScanOperator(span, ref pos, line, tokens);
    }

    private static bool TryScanIdentifierOrKeyword(
        ReadOnlySpan<char> span,
        ref int pos,
        int line,
        List<FastToken> tokens)
    {
        var start = pos;
        var length = span.Length;
        pos++;
        while (pos < length && IsIdentPart(span[pos]))
            pos++;

        if (pos < length && (span[pos] == '\\' || !char.IsAscii(span[pos])))
            return false;

        if (ClassifyWord(span.Slice(start, pos - start)) is not { } kind)
            return false;

        tokens.Add(new FastToken(kind, start, pos - start, line, line));
        return true;
    }

    private static bool TryScanDotOrFloat(
        ReadOnlySpan<char> span,
        ref int pos,
        int line,
        List<FastToken> tokens)
    {
        if (pos + 1 < span.Length)
        {
            var next = span[pos + 1];
            if (next == '.')
                return false;
            if (char.IsAsciiDigit(next))
                return TryScanLeadingDotFloat(span, ref pos, line, tokens);
        }

        tokens.Add(new FastToken(FastTokenKind.Dot, pos, 1, line, line));
        pos++;
        return true;
    }

    private static bool TryScanLeadingDotFloat(
        ReadOnlySpan<char> span,
        ref int pos,
        int line,
        List<FastToken> tokens)
    {
        var start = pos;
        var length = span.Length;
        pos++;
        if (!TryConsumeDecimalDigits(span, ref pos))
            return false;
        if (pos < length && span[pos] is 'e' or 'E' && !TryConsumeExponent(span, ref pos))
            return false;

        if (pos < length)
        {
            var suffix = span[pos];
            if (suffix is 'm' or 'M')
                return false;
            if (suffix is 'f' or 'F' or 'd' or 'D')
                pos++;
        }

        if (HasInvalidNumericFollower(span, pos))
            return false;

        tokens.Add(new FastToken(FastTokenKind.FloatLiteral, start, pos - start, line, line));
        return true;
    }

    private static bool TryScanNumber(
        ReadOnlySpan<char> span,
        ref int pos,
        int line,
        List<FastToken> tokens)
    {
        var start = pos;
        var length = span.Length;
        if (span[pos] == '0' && pos + 1 < length)
        {
            var prefix = span[pos + 1];
            if (prefix is 'x' or 'X')
                return TryScanPrefixedInteger(span, ref pos, line, tokens, isHex: true);
            if (prefix is 'b' or 'B')
                return TryScanPrefixedInteger(span, ref pos, line, tokens, isHex: false);
        }

        if (!TryConsumeDecimalDigits(span, ref pos))
            return false;

        var isFloat = false;
        if (!TryConsumeFractionAndExponent(span, ref pos, ref isFloat))
            return false;
        if (!TryConsumeNumericSuffix(span, ref pos, ref isFloat))
            return false;
        if (HasInvalidNumericFollower(span, pos))
            return false;

        var kind = isFloat ? FastTokenKind.FloatLiteral : FastTokenKind.IntLiteral;
        tokens.Add(new FastToken(kind, start, pos - start, line, line));
        return true;
    }

    private static bool TryConsumeFractionAndExponent(
        ReadOnlySpan<char> span,
        ref int pos,
        ref bool isFloat)
    {
        var length = span.Length;
        if (pos + 1 < length && span[pos] == '.' && char.IsAsciiDigit(span[pos + 1]))
        {
            isFloat = true;
            pos++;
            if (!TryConsumeDecimalDigits(span, ref pos))
                return false;
        }

        if (pos < length && span[pos] is 'e' or 'E')
        {
            isFloat = true;
            if (!TryConsumeExponent(span, ref pos))
                return false;
        }

        return true;
    }

    private static bool TryScanPrefixedInteger(
        ReadOnlySpan<char> span,
        ref int pos,
        int line,
        List<FastToken> tokens,
        bool isHex)
    {
        var start = pos;
        var length = span.Length;
        pos += 2;
        var hasDigit = false;
        var lastWasUnderscore = false;
        while (pos < length)
        {
            var ch = span[pos];
            if (ch == '_')
            {
                lastWasUnderscore = true;
                pos++;
            }
            else if (isHex ? char.IsAsciiHexDigit(ch) : ch is '0' or '1')
            {
                hasDigit = true;
                lastWasUnderscore = false;
                pos++;
            }
            else
            {
                break;
            }
        }

        if (!hasDigit || lastWasUnderscore)
            return false;
        ConsumeIntegerSuffix(span, ref pos);
        if (HasInvalidNumericFollower(span, pos))
            return false;

        tokens.Add(new FastToken(FastTokenKind.IntLiteral, start, pos - start, line, line));
        return true;
    }

    private static bool HasInvalidNumericFollower(ReadOnlySpan<char> span, int pos)
    {
        if (pos >= span.Length)
            return false;

        var ch = span[pos];
        if (IsIdentPart(ch) || ch == '\\' || !char.IsAscii(ch))
            return true;

        return ch == '.' && pos + 1 < span.Length && (char.IsAsciiDigit(span[pos + 1]) || span[pos + 1] == '_');
    }

    private static bool TryConsumeDecimalDigits(ReadOnlySpan<char> span, ref int pos)
    {
        var length = span.Length;
        if (pos >= length || !char.IsAsciiDigit(span[pos]))
            return false;

        var lastWasUnderscore = false;
        pos++;
        while (pos < length)
        {
            var ch = span[pos];
            if (char.IsAsciiDigit(ch))
            {
                lastWasUnderscore = false;
                pos++;
            }
            else if (ch == '_')
            {
                lastWasUnderscore = true;
                pos++;
            }
            else
            {
                break;
            }
        }

        return !lastWasUnderscore;
    }

    private static bool TryConsumeExponent(ReadOnlySpan<char> span, ref int pos)
    {
        pos++;
        if (pos < span.Length && span[pos] is '+' or '-')
            pos++;
        return TryConsumeDecimalDigits(span, ref pos);
    }

    private static bool TryConsumeNumericSuffix(ReadOnlySpan<char> span, ref int pos, ref bool isFloat)
    {
        if (pos >= span.Length)
            return true;

        var c = span[pos];
        if (c is 'm' or 'M')
            return false;
        if (c is 'f' or 'F' or 'd' or 'D')
        {
            isFloat = true;
            pos++;
            return true;
        }

        if (!isFloat)
            ConsumeIntegerSuffix(span, ref pos);
        return true;
    }

    private static void ConsumeIntegerSuffix(ReadOnlySpan<char> span, ref int pos)
    {
        if (pos >= span.Length)
            return;

        var first = span[pos];
        if (first is 'u' or 'U')
        {
            pos++;
            if (pos < span.Length && span[pos] is 'l' or 'L')
                pos++;
        }
        else if (first is 'l' or 'L')
        {
            pos++;
            if (pos < span.Length && span[pos] is 'u' or 'U')
                pos++;
        }
    }

    private static bool TryScanString(
        ReadOnlySpan<char> span,
        ref int pos,
        int line,
        List<FastToken> tokens)
    {
        var start = pos;
        var length = span.Length;
        if (pos + 2 < length && span[pos + 1] == '"' && span[pos + 2] == '"')
            return false;

        pos++;
        while (pos < length)
        {
            var ch = span[pos];
            if (ch == '"')
            {
                pos++;
                if (pos < length && IsIdentPart(span[pos]))
                    return false;
                tokens.Add(new FastToken(FastTokenKind.StringLiteral, start, pos - start, line, line));
                return true;
            }

            if (ch == '\\')
            {
                if (!TryConsumeEscapeSequence(span, ref pos))
                    return false;
            }
            else if (IsAnyNewLine(ch))
            {
                return false;
            }
            else
            {
                pos++;
            }
        }

        return false;
    }

    private static bool TryScanChar(
        ReadOnlySpan<char> span,
        ref int pos,
        int line,
        List<FastToken> tokens)
    {
        var start = pos;
        var length = span.Length;
        pos++;
        if (pos >= length)
            return false;

        var ch = span[pos];
        if (ch == '\'' || IsAnyNewLine(ch))
            return false;

        if (ch == '\\')
        {
            if (!TryConsumeEscapeSequence(span, ref pos))
                return false;
        }
        else
        {
            pos++;
        }

        if (pos >= length || span[pos] != '\'')
            return false;

        pos++;
        tokens.Add(new FastToken(FastTokenKind.CharLiteral, start, pos - start, line, line));
        return true;
    }

    private static bool TryConsumeEscapeSequence(ReadOnlySpan<char> span, ref int pos)
    {
        var length = span.Length;
        pos++;
        if (pos >= length)
            return false;

        var esc = span[pos++];
        if (esc is '\'' or '"' or '\\' or '0' or 'a' or 'b' or 'f' or 'n' or 'r' or 't' or 'v')
            return true;
        if (esc == 'u')
            return TryConsumeExactHexDigits(span, ref pos, 4);
        if (esc == 'x')
        {
            var count = 0;
            while (count < 4 && pos < length && char.IsAsciiHexDigit(span[pos]))
            {
                pos++;
                count++;
            }

            return count > 0;
        }

        return false;
    }

    private static bool TryConsumeExactHexDigits(ReadOnlySpan<char> span, ref int pos, int required)
    {
        if (pos + required > span.Length)
            return false;

        var end = pos + required;
        while (pos < end)
        {
            if (!char.IsAsciiHexDigit(span[pos]))
                return false;
            pos++;
        }

        return true;
    }

    private static bool TryScanOperator(
        ReadOnlySpan<char> span,
        ref int pos,
        int line,
        List<FastToken> tokens)
    {
        FastTokenKind? singleKind = span[pos] switch
        {
            '(' => FastTokenKind.LParen,
            ')' => FastTokenKind.RParen,
            '{' => FastTokenKind.LBrace,
            '}' => FastTokenKind.RBrace,
            '[' => FastTokenKind.LBracket,
            ']' => FastTokenKind.RBracket,
            ';' => FastTokenKind.Semicolon,
            ',' => FastTokenKind.Comma,
            '~' => FastTokenKind.Tilde,
            _ => null
        };
        if (singleKind is { } kind)
        {
            tokens.Add(new FastToken(kind, pos, 1, line, line));
            pos++;
            return true;
        }

        return TryScanCompoundOperator(span, ref pos, line, tokens);
    }

    private static bool TryScanCompoundOperator(
        ReadOnlySpan<char> span,
        ref int pos,
        int line,
        List<FastToken> tokens)
    {
        var c = span[pos];
        var next = pos + 1 < span.Length ? span[pos + 1] : '\0';
        var matched = MatchCompoundOperator(span, pos, c, next);
        if (matched is not { } op)
            return false;

        tokens.Add(new FastToken(op.Kind, pos, op.Length, line, line));
        pos += op.Length;
        return true;
    }

    private static (FastTokenKind Kind, int Length)? MatchCompoundOperator(
        ReadOnlySpan<char> span,
        int pos,
        char c,
        char next)
    {
        if (c == '<')
            return MatchLessThan(span, pos, next);
        if (c == '>')
            return MatchGreaterThan(span, pos, next);
        if (c == '?')
        {
            if (next is '?' or '.' or '[')
                return null;
            return (FastTokenKind.Question, 1);
        }

        if (c == ':')
            return next == ':' ? (FastTokenKind.ColonColon, 2) : (FastTokenKind.Colon, 1);

        return MatchMultiTwoCharOperator(c, next) ?? MatchAssignOnlyOperator(c, next);
    }

    private static (FastTokenKind Kind, int Length) MatchLessThan(ReadOnlySpan<char> span, int pos, char next)
    {
        if (next == '=')
            return (FastTokenKind.LtEq, 2);
        if (next == '<')
        {
            return pos + 2 < span.Length && span[pos + 2] == '='
                ? (FastTokenKind.ShlAssign, 3)
                : (FastTokenKind.Shl, 2);
        }

        return (FastTokenKind.Lt, 1);
    }

    private static (FastTokenKind Kind, int Length) MatchGreaterThan(ReadOnlySpan<char> span, int pos, char next)
    {
        if (next == '=')
            return (FastTokenKind.GtEq, 2);
        if (next != '>')
            return (FastTokenKind.Gt, 1);

        var third = pos + 2 < span.Length ? span[pos + 2] : '\0';
        if (third == '=')
            return (FastTokenKind.ShrAssign, 3);
        if (third == '>')
        {
            return pos + 3 < span.Length && span[pos + 3] == '='
                ? (FastTokenKind.UShrAssign, 4)
                : (FastTokenKind.UShr, 3);
        }

        return (FastTokenKind.Shr, 2);
    }

    private static (FastTokenKind Kind, int Length)? MatchMultiTwoCharOperator(char c, char next) => (c, next) switch
    {
        ('+', '+') => (FastTokenKind.PlusPlus, 2),
        ('+', '=') => (FastTokenKind.PlusAssign, 2),
        ('+', _) => (FastTokenKind.Plus, 1),
        ('-', '>') => (FastTokenKind.Arrow, 2),
        ('-', '-') => (FastTokenKind.MinusMinus, 2),
        ('-', '=') => (FastTokenKind.MinusAssign, 2),
        ('-', _) => (FastTokenKind.Minus, 1),
        ('=', '=') => (FastTokenKind.EqEq, 2),
        ('=', '>') => (FastTokenKind.FatArrow, 2),
        ('=', _) => (FastTokenKind.Assign, 1),
        ('&', '&') => (FastTokenKind.AmpAmp, 2),
        ('&', '=') => (FastTokenKind.AmpAssign, 2),
        ('&', _) => (FastTokenKind.Amp, 1),
        ('|', '|') => (FastTokenKind.PipePipe, 2),
        ('|', '=') => (FastTokenKind.PipeAssign, 2),
        ('|', _) => (FastTokenKind.Pipe, 1),
        _ => null
    };

    private static (FastTokenKind Kind, int Length)? MatchAssignOnlyOperator(char c, char next) => c switch
    {
        '!' => next == '=' ? (FastTokenKind.BangEq, 2) : (FastTokenKind.Bang, 1),
        '*' => next == '=' ? (FastTokenKind.StarAssign, 2) : (FastTokenKind.Star, 1),
        '/' => next == '=' ? (FastTokenKind.SlashAssign, 2) : (FastTokenKind.Slash, 1),
        '%' => next == '=' ? (FastTokenKind.PercentAssign, 2) : (FastTokenKind.Percent, 1),
        '^' => next == '=' ? (FastTokenKind.CaretAssign, 2) : (FastTokenKind.Caret, 1),
        _ => null
    };

    private static FastTokenKind? ClassifyWord(ReadOnlySpan<char> word) => word.Length switch
    {
        2 => ClassifyLength2(word),
        3 => ClassifyLength3(word),
        4 => ClassifyLength4(word),
        5 => ClassifyLength5(word),
        6 => ClassifyLength6(word),
        7 => ClassifyLength7(word),
        8 => ClassifyLength8(word),
        9 => ClassifyLength9(word),
        10 => word is "stackalloc" ? FastTokenKind.Stackalloc : FastTokenKind.Identifier,
        _ => FastTokenKind.Identifier
    };

    private static FastTokenKind? ClassifyLength2(ReadOnlySpan<char> word) => word switch
    {
        "do" => FastTokenKind.Do,
        "if" => FastTokenKind.If,
        "in" => FastTokenKind.In,
        "as" or "is" => null,
        _ => FastTokenKind.Identifier
    };

    private static FastTokenKind? ClassifyLength3(ReadOnlySpan<char> word) => word switch
    {
        "for" => FastTokenKind.For,
        "int" => FastTokenKind.Int,
        "new" => FastTokenKind.New,
        "out" => FastTokenKind.Out,
        "ref" => FastTokenKind.Ref,
        "var" => FastTokenKind.Var,
        "try" => null,
        _ => FastTokenKind.Identifier
    };

    private static FastTokenKind? ClassifyLength4(ReadOnlySpan<char> word) => word switch
    {
        "bool" => FastTokenKind.Bool,
        "byte" => FastTokenKind.Byte,
        "case" => FastTokenKind.Case,
        "char" => FastTokenKind.Char,
        "else" => FastTokenKind.Else,
        "long" => FastTokenKind.Long,
        "nint" => FastTokenKind.NInt,
        "null" => FastTokenKind.Null,
        "true" => FastTokenKind.True,
        "uint" => FastTokenKind.UInt,
        "void" => FastTokenKind.Void,
        "base" or "enum" or "goto" or "lock" or "this" => null,
        _ => FastTokenKind.Identifier
    };

    private static FastTokenKind? ClassifyLength5(ReadOnlySpan<char> word) => word switch
    {
        "break" => FastTokenKind.Break,
        "class" => FastTokenKind.Class,
        "const" => FastTokenKind.Const,
        "false" => FastTokenKind.False,
        "float" => FastTokenKind.Float,
        "nuint" => FastTokenKind.NUInt,
        "sbyte" => FastTokenKind.SByte,
        "short" => FastTokenKind.Short,
        "throw" => FastTokenKind.Throw,
        "ulong" => FastTokenKind.ULong,
        "using" => FastTokenKind.Using,
        "while" => FastTokenKind.While,
        "async" or "await" or "catch" or "event" or "fixed" or "where" or "yield" => null,
        _ => FastTokenKind.Identifier
    };

    private static FastTokenKind? ClassifyLength6(ReadOnlySpan<char> word) => word switch
    {
        "double" => FastTokenKind.Double,
        "extern" => FastTokenKind.Extern,
        "public" => FastTokenKind.Public,
        "return" => FastTokenKind.Return,
        "sizeof" => FastTokenKind.Sizeof,
        "static" => FastTokenKind.Static,
        "struct" => FastTokenKind.Struct,
        "switch" => FastTokenKind.Switch,
        "unsafe" => FastTokenKind.Unsafe,
        "ushort" => FastTokenKind.UShort,
        "nameof" or "object" or "params" or "record" or "sealed" or "string" or "typeof" => null,
        _ => FastTokenKind.Identifier
    };

    private static FastTokenKind? ClassifyLength7(ReadOnlySpan<char> word) => word switch
    {
        "default" => FastTokenKind.Default,
        "private" => FastTokenKind.Private,
        "checked" or "decimal" or "dynamic" or "finally" or "foreach" or "partial" or "virtual" => null,
        _ => FastTokenKind.Identifier
    };

    private static FastTokenKind? ClassifyLength8(ReadOnlySpan<char> word) => word switch
    {
        "continue" => FastTokenKind.Continue,
        "internal" => FastTokenKind.Internal,
        "readonly" => FastTokenKind.ReadOnly,
        "abstract" or "delegate" or "explicit" or "implicit" or "operator" or "override" or "volatile" => null,
        _ => FastTokenKind.Identifier
    };

    private static FastTokenKind? ClassifyLength9(ReadOnlySpan<char> word) => word switch
    {
        "namespace" => FastTokenKind.Namespace,
        "interface" or "protected" or "unchecked" => null,
        _ => FastTokenKind.Identifier
    };

    private static bool IsHorizontalWhitespace(char c) => c is ' ' or '\t' or '\v' or '\f';

    private static bool IsDirectiveSpace(char c) => c is ' ' or '\t';

    private static bool IsUnicodeNewLine(char c) => c is '\u0085' or '\u2028' or '\u2029';

    private static bool IsAnyNewLine(char c) => c is '\r' or '\n' or '\u0085' or '\u2028' or '\u2029';

    private static bool IsIdentStart(char c) => c == '_' || char.IsAsciiLetter(c);

    private static bool IsIdentPart(char c) => c == '_' || char.IsAsciiLetterOrDigit(c);
}
