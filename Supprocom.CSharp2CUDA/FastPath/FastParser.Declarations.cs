using System.Text;

namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed partial class FastParser
{
    private const DeclModifiers AccessibilityModifiersMask =
        DeclModifiers.Public | DeclModifiers.Internal | DeclModifiers.Private;

    private const DeclModifiers StructModifiersMask =
        DeclModifiers.Public | DeclModifiers.Internal | DeclModifiers.Private |
        DeclModifiers.ReadOnly | DeclModifiers.Unsafe;

    private const DeclModifiers ClassModifiersMask =
        DeclModifiers.Public | DeclModifiers.Internal | DeclModifiers.Private |
        DeclModifiers.Static | DeclModifiers.Unsafe;

    private const DeclModifiers StructFieldModifiersMask =
        DeclModifiers.Public | DeclModifiers.Internal | DeclModifiers.Private |
        DeclModifiers.ReadOnly | DeclModifiers.Unsafe;

    private const DeclModifiers MethodModifiersMask =
        DeclModifiers.Public | DeclModifiers.Internal | DeclModifiers.Private |
        DeclModifiers.Static | DeclModifiers.Unsafe | DeclModifiers.Extern;

    private const DeclModifiers ClassFieldModifiersMask =
        DeclModifiers.Public | DeclModifiers.Internal | DeclModifiers.Private |
        DeclModifiers.Static | DeclModifiers.Const | DeclModifiers.ReadOnly | DeclModifiers.Unsafe;

    private readonly string source;
    private readonly FastToken[] tokens;
    private int position;

    [Flags]
    private enum DeclModifiers
    {
        None = 0,
        Public = 1 << 0,
        Internal = 1 << 1,
        Private = 1 << 2,
        Static = 1 << 3,
        Unsafe = 1 << 4,
        ReadOnly = 1 << 5,
        Const = 1 << 6,
        Extern = 1 << 7
    }

    private FastParser(string source, FastToken[] tokens)
    {
        this.source = source;
        this.tokens = tokens;
    }

    public static FastCompilationUnit? TryParse(FastSourceFile sourceFile)
    {
        if (sourceFile.Tokens.Length == 0 || sourceFile.Tokens[^1].Kind != FastTokenKind.Eof)
            return null;

        var parser = new FastParser(sourceFile.Source, sourceFile.Tokens);
        return parser.ParseCompilationUnit(sourceFile);
    }

    private FastToken Current => tokens[position];

    private FastToken Peek(int offset) =>
        position + offset < tokens.Length ? tokens[position + offset] : tokens[^1];

    private FastToken Advance() =>
        position < tokens.Length - 1 ? tokens[position++] : tokens[^1];

    private bool Check(FastTokenKind kind) => tokens[position].Kind == kind;

    private bool Match(FastTokenKind kind)
    {
        if (tokens[position].Kind != kind)
            return false;
        if (position < tokens.Length - 1)
            position++;
        return true;
    }

    private bool IsAtEnd => tokens[position].Kind == FastTokenKind.Eof;

    private string GetText(FastToken token) => token.GetText(source);

    private ReadOnlySpan<char> GetSpan(FastToken token) => token.AsSpan(source);

    private static bool IsPrimitiveTypeToken(FastTokenKind kind) => kind is
        FastTokenKind.Bool or
        FastTokenKind.Byte or
        FastTokenKind.SByte or
        FastTokenKind.Short or
        FastTokenKind.UShort or
        FastTokenKind.Char or
        FastTokenKind.Int or
        FastTokenKind.UInt or
        FastTokenKind.Long or
        FastTokenKind.ULong or
        FastTokenKind.Float or
        FastTokenKind.Double or
        FastTokenKind.Void;

    private FastTypeRef? TryParseTypeRef()
    {
        FastToken first;
        if (IsPrimitiveTypeToken(Current.Kind))
        {
            first = Advance();
        }
        else if (Check(FastTokenKind.Identifier))
        {
            first = Advance();
            if (Check(FastTokenKind.Lt))
                return TryParseReadOnlySpanTypeRef(first);
        }
        else
        {
            return null;
        }

        var pointerDepth = 0;
        while (Match(FastTokenKind.Star))
            pointerDepth++;

        if (HasForbiddenTypeSuffix())
            return null;

        return new FastTypeRef(GetText(first), pointerDepth, IsReadOnlySpan: false, TypeArgument: null, first.Line);
    }

    private FastTypeRef? TryParseReadOnlySpanTypeRef(FastToken nameToken)
    {
        if (!GetSpan(nameToken).SequenceEqual("ReadOnlySpan"))
            return null;

        Advance(); // '<'
        var typeArgument = TryParseTypeRef();
        if (typeArgument is null || typeArgument.IsReadOnlySpan)
            return null;

        if (!Match(FastTokenKind.Gt))
            return null;

        if (Check(FastTokenKind.Star) ||
            Check(FastTokenKind.Question) ||
            Check(FastTokenKind.LBracket) ||
            Check(FastTokenKind.Dot) ||
            Check(FastTokenKind.Lt))
        {
            return null;
        }

        return new FastTypeRef("ReadOnlySpan", 0, IsReadOnlySpan: true, typeArgument, nameToken.Line);
    }

    private bool HasForbiddenTypeSuffix()
    {
        if (Check(FastTokenKind.Question) || Check(FastTokenKind.Dot) || Check(FastTokenKind.Lt))
            return true;

        if (Check(FastTokenKind.LBracket))
        {
            var nextKind = Peek(1).Kind;
            return nextKind == FastTokenKind.Comma ||
                (nextKind == FastTokenKind.RBracket && Peek(2).Kind != FastTokenKind.LBrace);
        }

        return false;
    }

    private bool LooksLikeTypeThenIdentifier()
    {
        var index = position;
        var first = tokens[index];
        if (IsPrimitiveTypeToken(first.Kind))
        {
            index++;
        }
        else if (first.Kind == FastTokenKind.Identifier)
        {
            index++;
            if (tokens[index].Kind == FastTokenKind.Lt)
            {
                if (!GetSpan(first).SequenceEqual("ReadOnlySpan"))
                    return false;
                index++;
                if (!SkipSimpleTypeRefTokens(ref index) || tokens[index].Kind != FastTokenKind.Gt)
                    return false;
                index++;
                return tokens[index].Kind == FastTokenKind.Identifier;
            }
        }
        else
        {
            return false;
        }

        while (tokens[index].Kind == FastTokenKind.Star)
            index++;

        return tokens[index].Kind == FastTokenKind.Identifier;
    }

    private bool SkipSimpleTypeRefTokens(ref int index)
    {
        var kind = tokens[index].Kind;
        if (!IsPrimitiveTypeToken(kind) && kind != FastTokenKind.Identifier)
            return false;

        index++;
        while (tokens[index].Kind == FastTokenKind.Star)
            index++;

        return tokens[index].Kind is not (
            FastTokenKind.Question or
            FastTokenKind.LBracket or
            FastTokenKind.Lt or
            FastTokenKind.Dot);
    }

    private FastCompilationUnit? ParseCompilationUnit(FastSourceFile sourceFile)
    {
        var usings = new List<FastUsingDirective>();
        if (!TryParseUsingDirectives(usings, allowGlobal: true))
            return null;

        if (!TryParseAssemblyAttributes(out var assemblyAttributes))
            return null;

        string? namespaceName = null;
        var isBlockNamespace = false;
        if (Match(FastTokenKind.Namespace))
        {
            namespaceName = TryParseQualifiedName();
            if (namespaceName is null)
                return null;

            if (Match(FastTokenKind.LBrace))
            {
                isBlockNamespace = true;
                if (!TryParseUsingDirectives(usings, allowGlobal: false))
                    return null;
            }
            else if (!Match(FastTokenKind.Semicolon))
            {
                return null;
            }
        }

        var topLevelStructs = new List<FastStructDecl>();
        var classes = new List<FastClassDecl>();
        var endToken = isBlockNamespace ? FastTokenKind.RBrace : FastTokenKind.Eof;
        if (!TryParseTypeDeclarations(endToken, topLevelStructs, classes))
            return null;

        if (isBlockNamespace)
        {
            if (!Match(FastTokenKind.RBrace))
                return null;
            Match(FastTokenKind.Semicolon);
            if (!IsAtEnd)
                return null;
        }

        return new FastCompilationUnit(
            sourceFile,
            [.. usings],
            namespaceName,
            [.. topLevelStructs],
            [.. classes],
            assemblyAttributes);
    }

    private bool TryParseUsingDirectives(List<FastUsingDirective> usings, bool allowGlobal)
    {
        var seenNonGlobal = false;
        while (true)
        {
            var isGlobal = false;
            int line;
            if (IsGlobalUsingStart())
            {
                if (!allowGlobal || seenNonGlobal)
                    return false;

                isGlobal = true;
                line = Advance().Line;
                Advance(); // 'using'
            }
            else if (Check(FastTokenKind.Using))
            {
                seenNonGlobal = true;
                line = Advance().Line;
            }
            else
            {
                break;
            }

            var isStatic = Match(FastTokenKind.Static);
            if (IsGlobalAliasQualifier())
            {
                Advance(); // 'global'
                Advance(); // '::'
            }

            var target = TryParseQualifiedName();
            if (target is null || !Match(FastTokenKind.Semicolon))
                return false;

            usings.Add(new FastUsingDirective(target, isStatic, line, isGlobal));
        }

        return true;
    }

    private bool IsGlobalUsingStart() =>
        Check(FastTokenKind.Identifier) &&
        GetSpan(Current).SequenceEqual("global") &&
        Peek(1).Kind == FastTokenKind.Using;

    private bool IsGlobalAliasQualifier() =>
        Check(FastTokenKind.Identifier) &&
        GetSpan(Current).SequenceEqual("global") &&
        Peek(1).Kind == FastTokenKind.ColonColon;

    private bool IsAssemblyAttributeStart() =>
        Check(FastTokenKind.LBracket) &&
        Peek(1).Kind == FastTokenKind.Identifier &&
        GetSpan(Peek(1)).SequenceEqual("assembly") &&
        Peek(2).Kind == FastTokenKind.Colon;

    private bool TryParseAssemblyAttributes(out FastAssemblyAttr[]? assemblyAttributes)
    {
        if (!IsAssemblyAttributeStart())
        {
            assemblyAttributes = null;
            return true;
        }

        var list = new List<FastAssemblyAttr>();
        while (IsAssemblyAttributeStart())
        {
            Advance(); // '['
            Advance(); // 'assembly'
            Advance(); // ':'

            do
            {
                var attr = TryParseSingleAssemblyAttribute();
                if (attr is null)
                {
                    assemblyAttributes = null;
                    return false;
                }

                list.Add(attr);
            }
            while (Match(FastTokenKind.Comma));

            if (!Match(FastTokenKind.RBracket))
            {
                assemblyAttributes = null;
                return false;
            }
        }

        assemblyAttributes = [.. list];
        return true;
    }

    private FastAssemblyAttr? TryParseSingleAssemblyAttribute()
    {
        var line = Current.Line;
        var isGlobalQualified = false;
        if (IsGlobalAliasQualifier())
        {
            isGlobalQualified = true;
            Advance(); // 'global'
            Advance(); // '::'
        }

        var name = TryParseQualifiedName();
        if (name is null || Check(FastTokenKind.Colon))
            return null;

        return TryParseOptionalAttributeArguments(out var args)
            ? new FastAssemblyAttr(name, isGlobalQualified, args, line)
            : null;
    }

    private string? TryParseQualifiedName()
    {
        if (!Check(FastTokenKind.Identifier))
            return null;

        var first = Advance();
        if (!Check(FastTokenKind.Dot))
            return GetText(first);

        var builder = new StringBuilder(64);
        builder.Append(GetSpan(first));
        while (Match(FastTokenKind.Dot))
        {
            if (!Check(FastTokenKind.Identifier))
                return null;

            builder.Append('.');
            builder.Append(GetSpan(Advance()));
        }

        return builder.ToString();
    }

    private bool TryParseTypeDeclarations(
        FastTokenKind endToken,
        List<FastStructDecl> structs,
        List<FastClassDecl> classes)
    {
        while (!Check(endToken))
        {
            if (IsAtEnd)
                return false;

            var startLine = Current.Line;
            if (!TryParseAttributes(out var attrs))
                return false;

            if (!TryParseModifiers(out var modifiers))
                return false;

            if (Check(FastTokenKind.Struct))
            {
                var structDecl = TryParseStructDecl(attrs, modifiers, startLine, isTopLevel: true);
                if (structDecl is null)
                    return false;
                structs.Add(structDecl);
            }
            else if (Check(FastTokenKind.Class))
            {
                var classDecl = TryParseClassDecl(attrs, modifiers, startLine, isTopLevel: true);
                if (classDecl is null)
                    return false;
                classes.Add(classDecl);
            }
            else
            {
                return false;
            }
        }

        return true;
    }

    private bool TryParseAttributes(out FastAttr[] attributes)
    {
        if (!Check(FastTokenKind.LBracket))
        {
            attributes = [];
            return true;
        }

        var list = new List<FastAttr>();
        while (Match(FastTokenKind.LBracket))
        {
            do
            {
                var attr = TryParseSingleAttribute();
                if (attr is null)
                {
                    attributes = [];
                    return false;
                }

                list.Add(attr);
            }
            while (Match(FastTokenKind.Comma));

            if (!Match(FastTokenKind.RBracket))
            {
                attributes = [];
                return false;
            }
        }

        attributes = [.. list];
        return true;
    }

    private FastAttr? TryParseSingleAttribute()
    {
        var line = Current.Line;
        var name = TryParseQualifiedName();
        if (name is null || Check(FastTokenKind.Colon))
            return null;

        return TryParseOptionalAttributeArguments(out var args)
            ? new FastAttr(name, args, line)
            : null;
    }

    private bool TryParseOptionalAttributeArguments(out FastAttrArg[] arguments)
    {
        arguments = [];
        if (!Match(FastTokenKind.LParen))
            return true;

        if (Match(FastTokenKind.RParen))
            return true;

        var args = new List<FastAttrArg>();
        do
        {
            var arg = TryParseAttributeArgument();
            if (arg is null)
                return false;
            args.Add(arg);
        }
        while (Match(FastTokenKind.Comma));

        if (!Match(FastTokenKind.RParen))
            return false;

        arguments = [.. args];
        return true;
    }

    private FastAttrArg? TryParseAttributeArgument()
    {
        string? argName = null;
        if (Check(FastTokenKind.Identifier) && Peek(1).Kind == FastTokenKind.Assign)
        {
            argName = GetText(Advance());
            Advance();
        }

        return Current.Kind switch
        {
            FastTokenKind.True or FastTokenKind.False =>
                new FastAttrArg(argName, GetText(Advance()), FastLiteralKind.Bool),
            FastTokenKind.IntLiteral =>
                new FastAttrArg(argName, GetText(Advance()), FastLiteralKind.Int),
            FastTokenKind.Minus => TryParseSignedIntAttributeArg(argName, isNegative: true),
            FastTokenKind.Plus => TryParseSignedIntAttributeArg(argName, isNegative: false),
            FastTokenKind.StringLiteral or FastTokenKind.CharLiteral =>
                new FastAttrArg(argName, GetText(Advance()), FastLiteralKind.Char),
            FastTokenKind.Null =>
                TryParseNullAttributeArg(argName),
            _ => null
        };
    }

    private FastAttrArg? TryParseSignedIntAttributeArg(string? argName, bool isNegative)
    {
        Advance();
        if (!Check(FastTokenKind.IntLiteral))
            return null;

        var raw = GetText(Advance());
        return new FastAttrArg(argName, isNegative ? $"-{raw}" : raw, FastLiteralKind.Int);
    }

    private FastAttrArg TryParseNullAttributeArg(string? argName)
    {
        Advance();
        return new FastAttrArg(argName, "null", FastLiteralKind.Null);
    }

    private bool TryParseModifiers(out DeclModifiers modifiers)
    {
        modifiers = DeclModifiers.None;
        while (true)
        {
            var flag = Current.Kind switch
            {
                FastTokenKind.Public => DeclModifiers.Public,
                FastTokenKind.Internal => DeclModifiers.Internal,
                FastTokenKind.Private => DeclModifiers.Private,
                FastTokenKind.Static => DeclModifiers.Static,
                FastTokenKind.Unsafe => DeclModifiers.Unsafe,
                FastTokenKind.ReadOnly => DeclModifiers.ReadOnly,
                FastTokenKind.Const => DeclModifiers.Const,
                FastTokenKind.Extern => DeclModifiers.Extern,
                _ => DeclModifiers.None
            };

            if (flag == DeclModifiers.None)
                return true;

            if ((modifiers & flag) != DeclModifiers.None)
                return false;

            if ((flag & AccessibilityModifiersMask) != DeclModifiers.None &&
                (modifiers & AccessibilityModifiersMask) != DeclModifiers.None)
            {
                return false;
            }

            modifiers |= flag;
            Advance();
        }
    }

    private static FastAccessibility GetAccessibility(DeclModifiers modifiers) =>
        (modifiers & AccessibilityModifiersMask) switch
        {
            DeclModifiers.Public => FastAccessibility.Public,
            DeclModifiers.Internal => FastAccessibility.Internal,
            DeclModifiers.Private => FastAccessibility.Private,
            _ => FastAccessibility.Default
        };

    private FastStructDecl? TryParseStructDecl(FastAttr[] attrs, DeclModifiers modifiers, int startLine, bool isTopLevel)
    {
        if ((modifiers & ~StructModifiersMask) != DeclModifiers.None || !Match(FastTokenKind.Struct))
            return null;

        var accessibility = GetAccessibility(modifiers);
        if (isTopLevel && accessibility == FastAccessibility.Private)
            return null;

        if (!Check(FastTokenKind.Identifier))
            return null;

        var name = GetText(Advance());
        if (!Match(FastTokenKind.LBrace))
            return null;

        var fields = new List<FastFieldDecl>();
        while (!Check(FastTokenKind.RBrace))
        {
            if (IsAtEnd || !TryParseStructField(fields))
                return null;
        }

        Advance();
        Match(FastTokenKind.Semicolon);
        return new FastStructDecl(
            name,
            (modifiers & DeclModifiers.ReadOnly) != DeclModifiers.None,
            attrs,
            [.. fields],
            startLine,
            accessibility,
            (modifiers & DeclModifiers.Unsafe) != DeclModifiers.None);
    }

    private bool TryParseStructField(List<FastFieldDecl> fields)
    {
        var fieldLine = Current.Line;
        if (!TryParseModifiers(out var modifiers) || (modifiers & ~StructFieldModifiersMask) != DeclModifiers.None)
            return false;

        var fieldType = TryParseTypeRef();
        if (fieldType is null)
            return false;

        var accessibility = GetAccessibility(modifiers);
        var isReadOnly = (modifiers & DeclModifiers.ReadOnly) != DeclModifiers.None;
        do
        {
            if (!Check(FastTokenKind.Identifier))
                return false;

            var fieldName = GetText(Advance());
            fields.Add(new FastFieldDecl(
                fieldName,
                fieldType,
                IsStatic: false,
                IsConst: false,
                isReadOnly,
                Initializer: null,
                fieldLine,
                accessibility));
        }
        while (Match(FastTokenKind.Comma));

        return Match(FastTokenKind.Semicolon);
    }

    private FastClassDecl? TryParseClassDecl(FastAttr[] attrs, DeclModifiers modifiers, int startLine, bool isTopLevel)
    {
        if ((modifiers & DeclModifiers.Static) == DeclModifiers.None ||
            (modifiers & ~ClassModifiersMask) != DeclModifiers.None ||
            !Match(FastTokenKind.Class))
        {
            return null;
        }

        var accessibility = GetAccessibility(modifiers);
        if (isTopLevel && accessibility == FastAccessibility.Private)
            return null;

        if (!Check(FastTokenKind.Identifier))
            return null;

        var name = GetText(Advance());
        if (!Match(FastTokenKind.LBrace))
            return null;

        var nestedStructs = new List<FastStructDecl>();
        var fields = new List<FastFieldDecl>();
        var methods = new List<FastMethodDecl>();
        while (!Check(FastTokenKind.RBrace))
        {
            if (IsAtEnd || !TryParseClassMember(nestedStructs, fields, methods))
                return null;
        }

        Advance();
        Match(FastTokenKind.Semicolon);
        return new FastClassDecl(
            name,
            IsStatic: true,
            (modifiers & DeclModifiers.Unsafe) != DeclModifiers.None,
            attrs,
            [.. nestedStructs],
            [.. fields],
            [.. methods],
            startLine,
            accessibility);
    }

    private bool TryParseClassMember(
        List<FastStructDecl> nestedStructs,
        List<FastFieldDecl> fields,
        List<FastMethodDecl> methods)
    {
        var startLine = Current.Line;
        if (!TryParseAttributes(out var attrs))
            return false;

        if (!TryParseModifiers(out var modifiers))
            return false;

        if (Check(FastTokenKind.Struct))
        {
            var nestedStruct = TryParseStructDecl(attrs, modifiers, startLine, isTopLevel: false);
            if (nestedStruct is null)
                return false;
            nestedStructs.Add(nestedStruct);
            return true;
        }

        var memberType = TryParseTypeRef();
        if (memberType is null || !Check(FastTokenKind.Identifier))
            return false;

        var memberName = GetText(Advance());
        if (Check(FastTokenKind.LParen))
        {
            var method = TryParseMethodDecl(memberName, memberType, attrs, modifiers, startLine);
            if (method is null)
                return false;
            methods.Add(method);
            return true;
        }

        return TryParseClassFieldDecl(memberName, memberType, attrs, modifiers, startLine, fields);
    }

    private FastMethodDecl? TryParseMethodDecl(
        string name,
        FastTypeRef returnType,
        FastAttr[] attrs,
        DeclModifiers modifiers,
        int startLine)
    {
        if ((modifiers & DeclModifiers.Static) == DeclModifiers.None || (modifiers & ~MethodModifiersMask) != DeclModifiers.None)
            return null;

        if (!TryParseParameterList(out var parameters, out var isMultilineParams))
            return null;

        FastBlockStmt? body = null;
        var isArrowThrow = false;
        var openBraceLine = 0;
        var closeBraceLine = 0;
        if ((modifiers & DeclModifiers.Extern) != DeclModifiers.None)
        {
            if (!Match(FastTokenKind.Semicolon))
                return null;
        }
        else if (Check(FastTokenKind.LBrace))
        {
            openBraceLine = Current.Line;
            body = TryParseBlock();
            if (body is null)
                return null;
            closeBraceLine = tokens[position - 1].Line;
        }
        else if (Match(FastTokenKind.FatArrow) && TryParseArrowThrowNotSupported())
        {
            isArrowThrow = true;
        }
        else
        {
            return null;
        }

        return new FastMethodDecl(
            name,
            returnType,
            parameters,
            attrs,
            body,
            isArrowThrow,
            isMultilineParams,
            startLine,
            openBraceLine,
            closeBraceLine,
            GetAccessibility(modifiers));
    }

    private bool TryParseParameterList(out FastParamDecl[] parameters, out bool isMultiline)
    {
        parameters = [];
        isMultiline = false;
        if (!Check(FastTokenKind.LParen))
            return false;

        var openParen = Advance();
        if (Check(FastTokenKind.RParen))
        {
            isMultiline = openParen.Line != Advance().Line;
            return true;
        }

        var list = new List<FastParamDecl>();
        do
        {
            var parameter = TryParseParameter();
            if (parameter is null)
                return false;
            list.Add(parameter);
        }
        while (Match(FastTokenKind.Comma));

        if (!Check(FastTokenKind.RParen))
            return false;

        isMultiline = openParen.Line != Advance().Line;
        parameters = [.. list];
        return true;
    }

    private FastParamDecl? TryParseParameter()
    {
        var paramLine = Current.Line;
        if (!TryParseAttributes(out var attrs))
            return null;

        var refKind = FastParamRefKind.None;
        if (Match(FastTokenKind.In))
        {
            refKind = FastParamRefKind.In;
        }
        else if (Match(FastTokenKind.Ref))
        {
            if (Check(FastTokenKind.ReadOnly))
                return null;
            refKind = FastParamRefKind.Ref;
        }
        else if (Match(FastTokenKind.Out))
        {
            refKind = FastParamRefKind.Out;
        }
        else if (IsUnsupportedParamModifier())
        {
            return null;
        }

        var paramType = TryParseTypeRef();
        if (paramType is null || !Check(FastTokenKind.Identifier))
            return null;

        var paramName = GetText(Advance());
        return new FastParamDecl(paramName, paramType, refKind, attrs, paramLine);
    }

    private bool IsUnsupportedParamModifier()
    {
        if (!Check(FastTokenKind.Identifier))
            return false;

        var span = GetSpan(Current);
        return span.SequenceEqual("params") ||
            span.SequenceEqual("this") ||
            span.SequenceEqual("scoped");
    }

    private bool TryParseArrowThrowNotSupported()
    {
        if (!Match(FastTokenKind.Throw) || !Match(FastTokenKind.New) || !Check(FastTokenKind.Identifier))
            return false;

        var typeToken = Advance();
        if (GetSpan(typeToken).SequenceEqual("System"))
        {
            if (!Match(FastTokenKind.Dot) || !Check(FastTokenKind.Identifier))
                return false;
            typeToken = Advance();
        }

        if (!GetSpan(typeToken).SequenceEqual("NotSupportedException") || !Match(FastTokenKind.LParen))
            return false;

        if (Check(FastTokenKind.StringLiteral))
            Advance();

        return Match(FastTokenKind.RParen) && Match(FastTokenKind.Semicolon);
    }

    private bool TryParseClassFieldDecl(
        string firstName,
        FastTypeRef fieldType,
        FastAttr[] attrs,
        DeclModifiers modifiers,
        int startLine,
        List<FastFieldDecl> fields)
    {
        if (attrs.Length > 0 || (modifiers & ~ClassFieldModifiersMask) != DeclModifiers.None)
            return false;

        var isConst = (modifiers & DeclModifiers.Const) != DeclModifiers.None;
        var isStatic = (modifiers & DeclModifiers.Static) != DeclModifiers.None;
        var isReadOnly = (modifiers & DeclModifiers.ReadOnly) != DeclModifiers.None;
        if (isConst ? (isStatic || isReadOnly) : !(isStatic && isReadOnly))
            return false;

        var accessibility = GetAccessibility(modifiers);
        var currentName = firstName;
        while (true)
        {
            if (!Match(FastTokenKind.Assign))
                return false;

            var initializer = TryParseExpression();
            if (initializer is null || (!isConst && !IsSimpleFieldInitializer(initializer)))
                return false;

            fields.Add(new FastFieldDecl(
                currentName,
                fieldType,
                IsStatic: true,
                isConst,
                isReadOnly,
                initializer,
                startLine,
                accessibility));

            if (!Match(FastTokenKind.Comma))
                break;

            if (!Check(FastTokenKind.Identifier))
                return false;
            currentName = GetText(Advance());
        }

        return Match(FastTokenKind.Semicolon);
    }

    private static bool IsSimpleFieldInitializer(FastExpr expression) => expression switch
    {
        FastLiteralExpr => true,
        FastParenExpr paren => IsSimpleFieldInitializer(paren.Inner),
        FastUnaryExpr unary => IsSimpleFieldInitializer(unary.Operand),
        FastBinaryExpr binary => IsSimpleFieldInitializer(binary.Left) && IsSimpleFieldInitializer(binary.Right),
        FastCastExpr cast => IsSimpleFieldInitializer(cast.Operand),
        _ => false
    };
}
