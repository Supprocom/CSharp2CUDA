namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed partial class FastParser
{
    private FastBlockStmt? TryParseBlock()
    {
        var openTok = Current;
        if (!Match(FastTokenKind.LBrace))
            return null;

        List<FastStmt> statements = [];
        while (!Check(FastTokenKind.RBrace))
        {
            if (IsAtEnd)
                return null;

            var statement = TryParseStatement();
            if (statement is null)
                return null;

            statements.Add(statement);
        }

        var closeTok = Current;
        if (!Match(FastTokenKind.RBrace))
            return null;

        return new FastBlockStmt([.. statements], openTok.Line, closeTok.Line);
    }

    private FastStmt? TryParseStatement()
    {
        if (IsAtEnd || IsUnsupportedStatementKeyword())
            return null;

        return Current.Kind switch
        {
            FastTokenKind.LBrace => TryParseBlock(),
            FastTokenKind.Semicolon => TryParseEmptyStatement(),
            FastTokenKind.If => TryParseIfStatement(),
            FastTokenKind.For => TryParseForStatement(),
            FastTokenKind.While => TryParseWhileStatement(),
            FastTokenKind.Do => TryParseDoWhileStatement(),
            FastTokenKind.Switch => TryParseSwitchStatement(),
            FastTokenKind.Return => TryParseReturnStatement(),
            FastTokenKind.Break => TryParseBreakStatement(),
            FastTokenKind.Continue => TryParseContinueStatement(),
            FastTokenKind.Const or FastTokenKind.Var => TryParseLocalDeclaration(requireSemicolon: true),
            _ => TryParseLocalOrExpressionStatement()
        };
    }

    private FastStmt? TryParseEmbeddedStatement()
    {
        if (IsAtEnd || IsUnsupportedStatementKeyword())
            return null;

        if (Check(FastTokenKind.Const) || Check(FastTokenKind.Var) || LooksLikeTypeThenIdentifier())
            return null;

        return TryParseStatement();
    }

    private FastLocalDeclStmt? TryParseLocalDeclaration(bool requireSemicolon)
    {
        var startLine = Current.Line;
        var isConst = Match(FastTokenKind.Const);
        var isVar = false;
        FastTypeRef? typeRef = null;

        if (Match(FastTokenKind.Var))
        {
            if (isConst)
                return null;

            isVar = true;
        }
        else
        {
            typeRef = TryParseTypeRef();
            if (typeRef is null)
                return null;
        }

        var requireInitializer = isConst || isVar;
        var declarators = TryParseLocalDeclarators(isVar, requireInitializer);
        if (declarators is null)
            return null;

        int endLine;
        if (requireSemicolon)
        {
            var semiTok = Current;
            if (!Match(FastTokenKind.Semicolon))
                return null;

            endLine = semiTok.Line;
        }
        else
        {
            endLine = position > 0 && position <= tokens.Length
                ? tokens[position - 1].EndLine
                : declarators[^1].Line;
        }

        return new FastLocalDeclStmt(typeRef, isConst, isVar, declarators, startLine, endLine);
    }

    private bool IsUnsupportedStatementKeyword()
    {
        var kind = Current.Kind;
        if (kind is FastTokenKind.Ref
            or FastTokenKind.Throw
            or FastTokenKind.Unsafe
            or FastTokenKind.Using
            or FastTokenKind.Static
            or FastTokenKind.Extern)
        {
            return true;
        }

        if (kind != FastTokenKind.Identifier)
            return false;

        var nextKind = Peek(1).Kind;
        if (nextKind == FastTokenKind.Colon)
            return true;

        return GetSpan(Current) switch
        {
            "goto" or "foreach" or "fixed" or "try" or "lock" => true,
            "yield" => nextKind is FastTokenKind.Return or FastTokenKind.Break,
            "checked" or "unchecked" => nextKind == FastTokenKind.LBrace,
            "scoped" or "await" => nextKind is FastTokenKind.Identifier or FastTokenKind.Ref or FastTokenKind.ReadOnly
                || IsPrimitiveTypeToken(nextKind),
            _ => false
        };
    }

    private FastStmt? TryParseLocalOrExpressionStatement()
    {
        if (LooksLikeTypeThenIdentifier())
            return TryParseLocalDeclaration(requireSemicolon: true);

        return TryParseExpressionStatement();
    }

    private FastEmptyStmt? TryParseEmptyStatement()
    {
        var tok = Current;
        return Match(FastTokenKind.Semicolon) ? new FastEmptyStmt(tok.Line) : null;
    }

    private FastIfStmt? TryParseIfStatement()
    {
        var ifTok = Current;
        if (!Match(FastTokenKind.If) || !Match(FastTokenKind.LParen))
            return null;

        var condition = TryParseExpression();
        if (condition is null || !Match(FastTokenKind.RParen))
            return null;

        var thenBranch = TryParseEmbeddedStatement();
        if (thenBranch is null)
            return null;

        FastStmt? elseBranch = null;
        if (Match(FastTokenKind.Else))
        {
            elseBranch = TryParseEmbeddedStatement();
            if (elseBranch is null)
                return null;
        }

        var endLine = elseBranch?.EndLine ?? thenBranch.EndLine;
        return new FastIfStmt(condition, thenBranch, elseBranch, ifTok.Line, endLine);
    }

    private FastForStmt? TryParseForStatement()
    {
        var forTok = Current;
        if (!Match(FastTokenKind.For) || !Match(FastTokenKind.LParen))
            return null;

        if (!TryParseForInitializer(out var declaration, out var initializers))
            return null;

        FastExpr? condition = null;
        if (!Check(FastTokenKind.Semicolon))
        {
            condition = TryParseExpression();
            if (condition is null)
                return null;
        }

        if (!Match(FastTokenKind.Semicolon))
            return null;

        FastExpr[] incrementors = [];
        if (!Check(FastTokenKind.RParen))
        {
            var parsedIncrementors = TryParseForExpressionList();
            if (parsedIncrementors is null)
                return null;

            incrementors = parsedIncrementors;
        }

        if (!Match(FastTokenKind.RParen))
            return null;

        var body = TryParseEmbeddedStatement();
        if (body is null)
            return null;

        return new FastForStmt(declaration, initializers, condition, incrementors, body, forTok.Line, body.EndLine);
    }

    private bool TryParseForInitializer(out FastLocalDeclStmt? declaration, out FastExpr[] initializers)
    {
        declaration = null;
        initializers = [];

        if (Match(FastTokenKind.Semicolon))
            return true;

        if (IsUnsupportedStatementKeyword() || Check(FastTokenKind.Const))
            return false;

        if (Check(FastTokenKind.Var) || LooksLikeTypeThenIdentifier())
        {
            declaration = TryParseLocalDeclaration(requireSemicolon: false);
            return declaration is not null && Match(FastTokenKind.Semicolon);
        }

        var parsedInitializers = TryParseForExpressionList();
        if (parsedInitializers is null || !Match(FastTokenKind.Semicolon))
            return false;

        initializers = parsedInitializers;
        return true;
    }

    private FastExpr[]? TryParseForExpressionList()
    {
        var first = TryParseExpression();
        if (first is null)
            return null;

        if (!Check(FastTokenKind.Comma))
            return [first];

        List<FastExpr> expressions = [first];
        while (Match(FastTokenKind.Comma))
        {
            var next = TryParseExpression();
            if (next is null)
                return null;

            expressions.Add(next);
        }

        return [.. expressions];
    }

    private FastWhileStmt? TryParseWhileStatement()
    {
        var whileTok = Current;
        if (!Match(FastTokenKind.While) || !Match(FastTokenKind.LParen))
            return null;

        var condition = TryParseExpression();
        if (condition is null || !Match(FastTokenKind.RParen))
            return null;

        var body = TryParseEmbeddedStatement();
        if (body is null)
            return null;

        return new FastWhileStmt(condition, body, whileTok.Line, body.EndLine);
    }

    private FastDoWhileStmt? TryParseDoWhileStatement()
    {
        var doTok = Current;
        if (!Match(FastTokenKind.Do))
            return null;

        var body = TryParseEmbeddedStatement();
        if (body is null)
            return null;

        if (!Match(FastTokenKind.While) || !Match(FastTokenKind.LParen))
            return null;

        var condition = TryParseExpression();
        if (condition is null || !Match(FastTokenKind.RParen))
            return null;

        var semiTok = Current;
        if (!Match(FastTokenKind.Semicolon))
            return null;

        return new FastDoWhileStmt(body, condition, doTok.Line, semiTok.Line);
    }

    private FastSwitchStmt? TryParseSwitchStatement()
    {
        var switchTok = Current;
        if (!Match(FastTokenKind.Switch) || !Match(FastTokenKind.LParen))
            return null;

        var expression = TryParseExpression();
        if (expression is null || !Match(FastTokenKind.RParen) || !Match(FastTokenKind.LBrace))
            return null;

        List<FastSwitchSection> sections = [];
        while (!Check(FastTokenKind.RBrace))
        {
            if (IsAtEnd)
                return null;

            var section = TryParseSwitchSection();
            if (section is null)
                return null;

            sections.Add(section);
        }

        var closeTok = Current;
        if (!Match(FastTokenKind.RBrace))
            return null;

        return new FastSwitchStmt(expression, [.. sections], switchTok.Line, closeTok.Line);
    }

    private FastSwitchSection? TryParseSwitchSection()
    {
        if (!Check(FastTokenKind.Case) && !Check(FastTokenKind.Default))
            return null;

        var sectionLine = Current.Line;
        List<FastSwitchLabel> labels = [];
        while (Check(FastTokenKind.Case) || Check(FastTokenKind.Default))
        {
            var label = TryParseSwitchLabel();
            if (label is null)
                return null;

            labels.Add(label);
        }

        List<FastStmt> statements = [];
        while (!Check(FastTokenKind.Case) && !Check(FastTokenKind.Default) && !Check(FastTokenKind.RBrace))
        {
            if (IsAtEnd)
                return null;

            var statement = TryParseStatement();
            if (statement is null)
                return null;

            statements.Add(statement);
        }

        return new FastSwitchSection([.. labels], [.. statements], sectionLine);
    }

    private FastSwitchLabel? TryParseSwitchLabel()
    {
        if (Check(FastTokenKind.Default))
        {
            var defaultTok = Current;
            if (!Match(FastTokenKind.Default) || !Match(FastTokenKind.Colon))
                return null;

            return new FastSwitchLabel(null, IsDefault: true, defaultTok.Line);
        }

        var caseTok = Current;
        if (!Match(FastTokenKind.Case))
            return null;

        if (Check(FastTokenKind.Identifier) && GetSpan(Current) is "_" && Peek(1).Kind == FastTokenKind.Colon)
            return null;

        var value = TryParseExpression();
        if (value is null || !Match(FastTokenKind.Colon))
            return null;

        return new FastSwitchLabel(value, IsDefault: false, caseTok.Line);
    }

    private FastReturnStmt? TryParseReturnStatement()
    {
        var returnTok = Current;
        if (!Match(FastTokenKind.Return))
            return null;

        FastExpr? expression = null;
        if (!Check(FastTokenKind.Semicolon))
        {
            if (Check(FastTokenKind.Ref))
                return null;

            expression = TryParseExpression();
            if (expression is null)
                return null;
        }

        var semiTok = Current;
        if (!Match(FastTokenKind.Semicolon))
            return null;

        return new FastReturnStmt(expression, returnTok.Line, semiTok.Line);
    }

    private FastBreakStmt? TryParseBreakStatement()
    {
        var breakTok = Current;
        if (!Match(FastTokenKind.Break) || !Match(FastTokenKind.Semicolon))
            return null;

        return new FastBreakStmt(breakTok.Line);
    }

    private FastContinueStmt? TryParseContinueStatement()
    {
        var continueTok = Current;
        if (!Match(FastTokenKind.Continue) || !Match(FastTokenKind.Semicolon))
            return null;

        return new FastContinueStmt(continueTok.Line);
    }

    private FastVarDeclarator[]? TryParseLocalDeclarators(bool isVar, bool requireInitializer)
    {
        var first = TryParseLocalDeclarator(requireInitializer);
        if (first is null)
            return null;

        if (!Check(FastTokenKind.Comma))
            return [first];

        if (isVar)
            return null;

        List<FastVarDeclarator> declarators = [first];
        while (Match(FastTokenKind.Comma))
        {
            var next = TryParseLocalDeclarator(requireInitializer);
            if (next is null)
                return null;

            declarators.Add(next);
        }

        return [.. declarators];
    }

    private FastVarDeclarator? TryParseLocalDeclarator(bool requireInitializer)
    {
        var nameTok = Current;
        if (!Match(FastTokenKind.Identifier))
            return null;

        if (Check(FastTokenKind.LParen) || Check(FastTokenKind.Lt))
            return null;

        FastExpr? initializer = null;
        if (Match(FastTokenKind.Assign))
        {
            initializer = TryParseExpression();
            if (initializer is null)
                return null;
        }
        else if (requireInitializer)
        {
            return null;
        }

        return new FastVarDeclarator(GetText(nameTok), initializer, nameTok.Line);
    }

    private FastExprStmt? TryParseExpressionStatement()
    {
        var startLine = Current.Line;
        var expression = TryParseExpression();
        if (expression is null)
            return null;

        var semiTok = Current;
        if (!Match(FastTokenKind.Semicolon))
            return null;

        return new FastExprStmt(expression, startLine, semiTok.Line);
    }
}
