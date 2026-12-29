using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;

namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed partial class FastLowerer
{
    private const int CachedIndentLevels = 32;
    private const int MaximumFixedLocalElementCount = 1024;
    private static readonly string IndentSpaces = new(' ', CachedIndentLevels * 4);

    private readonly record struct FastEmittedStmt(string Code, int Line, bool HasLine = true);

    private readonly record struct FastLoweredExpr(
        string Code,
        FastType Type,
        bool IsReadOnlyPointee,
        bool HasSideEffect,
        bool ReadsMemory,
        bool WritesMemory,
        bool IsAddressable,
        int Line);

    private readonly record struct FastPendingUnroll(bool IsActive, bool HasCount, int Count);

    private readonly record struct FastLoweredForIncrementor(
        List<FastEmittedStmt> Prefix,
        string Code);

    private sealed class FastLoopFrame(string? continueLabel)
    {
        public string? ContinueLabel { get; } = continueLabel;

        public bool ContinueUsed { get; set; }
    }

    private sealed class FastStmtRefComparer : IEqualityComparer<FastStmt>
    {
        public static readonly FastStmtRefComparer Instance = new();

        public bool Equals(FastStmt? x, FastStmt? y) => ReferenceEquals(x, y);

        public int GetHashCode(FastStmt obj) => RuntimeHelpers.GetHashCode(obj);
    }

    private readonly FastFunctionLoweringContext context;
    private readonly Dictionary<string, FastType> locals = new(StringComparer.Ordinal);
    private readonly Dictionary<string, FastLiteralExpr> constLocals = new(StringComparer.Ordinal);
    private readonly Dictionary<string, bool> readOnlyLocals = new(StringComparer.Ordinal);
    private readonly Dictionary<string, bool> isInParam = new(StringComparer.Ordinal);
    private readonly Dictionary<string, bool> isRefParam = new(StringComparer.Ordinal);
    private readonly Stack<List<string>> scopes = [];
    private readonly Stack<FastLoopFrame> loops = [];
    private readonly StringBuilder output = new(512);
    private readonly HashSet<string> addressTakenLocals = new(StringComparer.Ordinal);
    private readonly Dictionary<FastStmt, string> continueLabels = new(FastStmtRefComparer.Instance);
    private readonly bool skipLocalsInit;
    private int indentation;
    private int currentLine;
    private int assumedLine;
    private bool hasCurrentLine;
    private bool hasAssumedLine;
    private bool failed;

    private FastLowerer(FastFunctionLoweringContext context)
    {
        this.context = context;
        skipLocalsInit = HasSkipLocalsInitAttribute(context.Method.Declaration.Attributes);
    }

    public static FastLoweredFunction? TryLowerFunction(
        FastModulePlan plan,
        FastMethodSymbol method,
        string escapedFilePath,
        string sourceFilePath,
        bool emitLineDirectives)
    {
        if (method.Declaration.Body is not { } body)
            return null;

        var context = new FastFunctionLoweringContext(
            plan,
            method,
            escapedFilePath,
            sourceFilePath,
            emitLineDirectives);
        var lowerer = new FastLowerer(context);
        var estimatedCapacity = Math.Min(body.Statements.Length, 4096) * (emitLineDirectives ? 96 : 64);
        if (estimatedCapacity > 512)
            lowerer.output.EnsureCapacity(estimatedCapacity);

        lowerer.SeedParameters(method.Parameters);
        lowerer.CollectAddressTakenStmt(body);
        lowerer.AssignContinueLabels(body);
        lowerer.EmitStatement(body, default);
        if (lowerer.failed)
            return null;

        var length = lowerer.output.Length;
        while (length > 0 && lowerer.output[length - 1] is '\r' or '\n')
            length--;

        return new FastLoweredFunction(
            method,
            lowerer.output.ToString(0, length),
            context.UsesArrayViews,
            context.UsesAtomics,
            context.DotNetHelpers,
            context.SystemHeaders);
    }

    private void Fail() => failed = true;

    private static string FormatType(FastType type) => type.FormatCudaType();

    private void SeedParameters(FastParamSymbol[] parameters)
    {
        for (var i = 0; i < parameters.Length; i++)
        {
            var param = parameters[i];
            locals[param.Name] = param.Type;
            readOnlyLocals[param.Name] = param.IsReadOnly ||
                param.Type.IsReadOnlyPointee ||
                param.Type.IsReadOnlySpan;

            if (param.RefKind == FastParamRefKind.In)
                isInParam[param.Name] = true;
            else if (param.RefKind is FastParamRefKind.Ref or FastParamRefKind.Out)
                isRefParam[param.Name] = true;

            if (param.Type.IsReadOnlySpan)
            {
                context.UsesArrayViews = true;
                context.SystemHeaders.Add("<cstddef>");
            }
        }
    }

    private static bool HasSkipLocalsInitAttribute(FastAttr[] attributes)
    {
        for (var i = 0; i < attributes.Length; i++)
        {
            var name = attributes[i].Name;
            if (string.Equals(name, "SkipLocalsInit", StringComparison.Ordinal) ||
                string.Equals(name, "SkipLocalsInitAttribute", StringComparison.Ordinal))
            {
                return true;
            }
        }
        return false;
    }

    private void PushScope() => scopes.Push([]);

    private void PopScope()
    {
        var declared = scopes.Pop();
        for (var i = 0; i < declared.Count; i++)
        {
            var name = declared[i];
            locals.Remove(name);
            constLocals.Remove(name);
            readOnlyLocals.Remove(name);
        }
    }

    private void RegisterLocal(
        string name,
        FastType type,
        bool isReadOnly,
        FastLiteralExpr? constLiteral)
    {
        if (!locals.TryAdd(name, type))
        {
            Fail();
            return;
        }
        readOnlyLocals[name] = isReadOnly;
        if (constLiteral is not null)
            constLocals[name] = constLiteral;
        scopes.Peek().Add(name);
    }

    private bool EmitStatementList(FastStmt[] statements)
    {
        var declaredInScope = false;
        FastPendingUnroll pending = default;
        for (var i = 0; i < statements.Length; i++)
        {
            if (failed)
                return declaredInScope;

            var stmt = statements[i];
            if (TryParseUnroll(stmt, out var parsed))
            {
                if (pending.IsActive)
                {
                    Fail();
                    return declaredInScope;
                }
                pending = parsed;
                continue;
            }

            if (pending.IsActive && stmt is not (FastForStmt or FastWhileStmt or FastDoWhileStmt))
            {
                Fail();
                return declaredInScope;
            }

            if (EmitStatement(stmt, pending))
                declaredInScope = true;
            pending = default;
        }

        if (pending.IsActive)
            Fail();
        return declaredInScope;
    }

    private bool EmitStatement(FastStmt statement, FastPendingUnroll unroll)
    {
        if (failed)
            return false;

        var savedLine = currentLine;
        var savedHasLine = hasCurrentLine;
        if (statement is not FastLocalDeclStmt)
            SetLine(statement.Line);

        var declaredInScope = EmitStatementCore(statement, unroll);

        currentLine = savedLine;
        hasCurrentLine = savedHasLine;
        return declaredInScope;
    }

    private bool EmitStatementCore(FastStmt statement, FastPendingUnroll unroll) => statement switch
    {
        FastBlockStmt block => EmitBlock(block),
        FastLocalDeclStmt declaration => EmitLocalDeclaration(declaration),
        FastExprStmt expression => EmitExpressionStatement(expression),
        FastIfStmt conditional => EmitIf(conditional),
        FastForStmt loop => EmitFor(loop, unroll),
        FastWhileStmt loop => EmitWhile(loop, unroll),
        FastDoWhileStmt loop => EmitDoWhile(loop, unroll),
        FastSwitchStmt selection => EmitSwitch(selection),
        FastReturnStmt returned => EmitReturn(returned),
        FastBreakStmt => EmitBreak(),
        FastContinueStmt => EmitContinue(),
        FastEmptyStmt => EmitEmpty(),
        _ => FailStatement()
    };

    private bool FailStatement()
    {
        Fail();
        return false;
    }

    private bool EmitBlock(FastBlockStmt block)
    {
        WriteIndentedLine('{');
        indentation++;
        PushScope();
        EmitStatementList(block.Statements);
        PopScope();
        indentation--;
        WriteIndentedLine('}');
        return false;
    }

    private bool EmitEmpty()
    {
        WriteIndentedLine(';');
        return false;
    }

    private bool EmitBreak()
    {
        WriteIndentedLine("break;");
        return false;
    }

    private bool EmitContinue()
    {
        if (loops.Count == 0)
        {
            Fail();
            return false;
        }
        var frame = loops.Peek();
        if (frame.ContinueLabel is null)
        {
            WriteIndentedLine("continue;");
            return false;
        }
        frame.ContinueUsed = true;
        WriteIndent();
        output.Append("goto ").Append(frame.ContinueLabel);
        WriteLine(';');
        return false;
    }

    private bool EmitExpressionStatement(FastExprStmt statement)
    {
        var prefix = new List<FastEmittedStmt>();
        var lowered = LowerExpr(statement.Expression, prefix, requireValue: false);
        if (failed)
            return false;

        EmitPrefix(prefix);
        if (lowered.Code.Length > 0)
        {
            WriteIndent();
            output.Append(lowered.Code);
            WriteLine(';');
        }
        return prefix.Count > 0;
    }

    private bool EmitReturn(FastReturnStmt statement)
    {
        if (statement.Expression is null)
        {
            WriteIndentedLine("return;");
            return false;
        }

        var prefix = new List<FastEmittedStmt>();
        var returnType = context.Method.ReturnType;
        var lowered = LowerExprConverted(statement.Expression, returnType, prefix);
        if (failed)
            return false;

        if (returnType.IsPointer &&
            !returnType.IsReadOnlyPointee &&
            (lowered.IsReadOnlyPointee || lowered.Type.IsReadOnlyPointee))
        {
            Fail();
            return false;
        }

        EmitPrefix(prefix);
        WriteIndent();
        output.Append("return ").Append(lowered.Code);
        WriteLine(';');
        return prefix.Count > 0;
    }

    private bool EmitIf(FastIfStmt conditional)
    {
        var prefix = new List<FastEmittedStmt>();
        var condition = LowerExprConverted(conditional.Condition, FastType.BoolType, prefix);
        if (failed)
            return false;

        EmitPrefix(prefix);
        WriteIndent();
        output.Append("if (").Append(condition.Code).Append(')');
        WriteLine();
        EmitEmbeddedStatement(conditional.ThenBranch);
        if (conditional.ElseBranch is not null && !failed)
        {
            WriteIndentedLine("else");
            EmitEmbeddedStatement(conditional.ElseBranch);
        }
        return prefix.Count > 0;
    }

    private void EmitEmbeddedStatement(FastStmt statement)
    {
        if (statement is FastBlockStmt)
        {
            EmitStatement(statement, default);
            return;
        }

        WriteIndentedLine('{');
        indentation++;
        PushScope();
        EmitStatement(statement, default);
        PopScope();
        indentation--;
        WriteIndentedLine('}');
    }

    private bool EmitWhile(FastWhileStmt loop, FastPendingUnroll unroll)
    {
        var condPrefix = new List<FastEmittedStmt>();
        var condition = LowerExprConverted(loop.Condition, FastType.BoolType, condPrefix);
        if (failed)
            return false;

        EmitUnroll(unroll);
        WriteIndentedLine("while (true)");
        WriteIndentedLine('{');
        indentation++;
        EmitLoopBreakCheck(condPrefix, condition.Code);

        loops.Push(new FastLoopFrame(null));
        PushScope();
        EmitStatement(loop.Body, default);
        PopScope();
        loops.Pop();

        indentation--;
        WriteIndentedLine('}');
        return false;
    }

    private bool EmitDoWhile(FastDoWhileStmt loop, FastPendingUnroll unroll)
    {
        EmitUnroll(unroll);
        WriteIndentedLine("while (true)");
        WriteIndentedLine('{');
        indentation++;

        var continueLabel = continueLabels[loop];
        var frame = new FastLoopFrame(continueLabel);
        loops.Push(frame);
        PushScope();
        EmitLoopBodyForContinue(loop.Body);
        PopScope();
        loops.Pop();

        if (!failed)
            EmitDoWhileCondition(frame, continueLabel, loop.Condition);

        indentation--;
        WriteIndentedLine('}');
        return false;
    }

    private void EmitDoWhileCondition(FastLoopFrame frame, string continueLabel, FastExpr conditionExpr)
    {
        if (frame.ContinueUsed)
        {
            WriteIndent();
            output.Append(continueLabel).Append(':');
            WriteLine();
        }
        var condPrefix = new List<FastEmittedStmt>();
        var condition = LowerExprConverted(conditionExpr, FastType.BoolType, condPrefix);
        if (failed)
            return;

        EmitLoopBreakCheck(condPrefix, condition.Code);
    }

    private bool EmitFor(FastForStmt loop, FastPendingUnroll unroll)
    {
        WriteIndentedLine('{');
        indentation++;
        PushScope();
        EmitForInitializers(loop);
        if (failed)
        {
            PopScope();
            indentation--;
            return false;
        }

        var incrementors = LowerForIncrementors(loop.Incrementors);
        if (!failed)
            EmitForLoopBody(loop, unroll, incrementors);

        PopScope();
        indentation--;
        WriteIndentedLine('}');
        return false;
    }

    private void EmitForInitializers(FastForStmt loop)
    {
        if (loop.Declaration is not null)
            EmitLocalDeclaration(loop.Declaration);

        for (var i = 0; i < loop.Initializers.Length; i++)
        {
            if (failed)
                return;

            var init = loop.Initializers[i];
            var savedLine = currentLine;
            var savedHasLine = hasCurrentLine;
            SetLine(init.Line);

            var prefix = new List<FastEmittedStmt>();
            var lowered = LowerExpr(init, prefix, requireValue: false);
            if (!failed)
            {
                EmitPrefix(prefix);
                if (lowered.Code.Length > 0)
                {
                    WriteIndent();
                    output.Append(lowered.Code);
                    WriteLine(';');
                }
            }
            currentLine = savedLine;
            hasCurrentLine = savedHasLine;
        }
    }

    private List<FastLoweredForIncrementor> LowerForIncrementors(FastExpr[] incrementors)
    {
        var loweredList = new List<FastLoweredForIncrementor>(incrementors.Length);
        for (var i = 0; i < incrementors.Length; i++)
        {
            var prefix = new List<FastEmittedStmt>();
            var lowered = LowerExpr(incrementors[i], prefix, requireValue: false);
            if (failed)
                return loweredList;
            loweredList.Add(new FastLoweredForIncrementor(prefix, lowered.Code));
        }
        return loweredList;
    }

    private void EmitForLoopBody(
        FastForStmt loop,
        FastPendingUnroll unroll,
        List<FastLoweredForIncrementor> incrementors)
    {
        List<FastEmittedStmt>? condPrefix = null;
        string? condCode = null;
        if (loop.Condition is not null)
        {
            condPrefix = [];
            var condition = LowerExprConverted(loop.Condition, FastType.BoolType, condPrefix);
            if (failed)
                return;
            condCode = condition.Code;
        }

        EmitUnroll(unroll);
        WriteIndentedLine("while (true)");
        WriteIndentedLine('{');
        indentation++;
        if (condPrefix is not null && condCode is not null)
            EmitLoopBreakCheck(condPrefix, condCode);

        var continueLabel = continueLabels[loop];
        var frame = new FastLoopFrame(continueLabel);
        loops.Push(frame);
        EmitLoopBodyForContinue(loop.Body);
        loops.Pop();

        if (!failed)
            EmitForIncrementors(frame, continueLabel, incrementors);

        indentation--;
        WriteIndentedLine('}');
    }

    private void EmitForIncrementors(
        FastLoopFrame frame,
        string continueLabel,
        List<FastLoweredForIncrementor> incrementors)
    {
        if (frame.ContinueUsed)
        {
            WriteIndent();
            output.Append(continueLabel).Append(':');
            WriteLine();
        }
        for (var i = 0; i < incrementors.Count; i++)
        {
            var inc = incrementors[i];
            EmitPrefix(inc.Prefix);
            if (inc.Code.Length > 0)
            {
                WriteIndent();
                output.Append(inc.Code);
                WriteLine(';');
            }
        }
        if (frame.ContinueUsed && incrementors.Count == 0)
            WriteIndentedLine(';');
    }

    private void EmitLoopBreakCheck(List<FastEmittedStmt> condPrefix, string condCode)
    {
        EmitPrefix(condPrefix);
        WriteIndent();
        output.Append("if (!(").Append(condCode).Append("))");
        WriteLine();
        indentation++;
        WriteIndentedLine("break;");
        indentation--;
    }

    private void EmitLoopBodyForContinue(FastStmt body)
    {
        if (body is FastBlockStmt || !ContainsDirectContinue(body))
        {
            EmitStatement(body, default);
            return;
        }

        var savedLine = currentLine;
        var savedHasLine = hasCurrentLine;
        SetLine(body.Line);
        WriteIndentedLine('{');
        indentation++;
        PushScope();
        EmitStatement(body, default);
        PopScope();
        indentation--;
        WriteIndentedLine('}');
        currentLine = savedLine;
        hasCurrentLine = savedHasLine;
    }

    private static bool ContainsDirectContinue(FastStmt statement) => statement switch
    {
        FastContinueStmt => true,
        FastBlockStmt block => AnyContainsDirectContinue(block.Statements),
        FastIfStmt conditional => ContainsDirectContinue(conditional.ThenBranch) ||
            (conditional.ElseBranch is not null && ContainsDirectContinue(conditional.ElseBranch)),
        FastSwitchStmt selection => SwitchContainsDirectContinue(selection.Sections),
        _ => false
    };

    private static bool AnyContainsDirectContinue(FastStmt[] statements)
    {
        for (var i = 0; i < statements.Length; i++)
        {
            if (ContainsDirectContinue(statements[i]))
                return true;
        }
        return false;
    }

    private static bool SwitchContainsDirectContinue(FastSwitchSection[] sections)
    {
        for (var i = 0; i < sections.Length; i++)
        {
            if (AnyContainsDirectContinue(sections[i].Statements))
                return true;
        }
        return false;
    }

    private bool EmitSwitch(FastSwitchStmt selection)
    {
        var exprPrefix = new List<FastEmittedStmt>();
        var value = LowerExpr(selection.Expression, exprPrefix);
        if (failed)
            return false;

        if (exprPrefix.Count > 0 && selection.Sections.Length > 0)
        {
            Fail();
            return false;
        }

        EmitPrefix(exprPrefix);
        WriteIndent();
        output.Append("switch (").Append(value.Code).Append(')');
        WriteLine();
        WriteIndentedLine('{');
        indentation++;
        PushScope();
        var switchLine = currentLine;
        var switchHasLine = hasCurrentLine;

        for (var i = 0; i < selection.Sections.Length; i++)
        {
            EmitSwitchSection(selection, i, value.Type);
            if (failed)
                break;
        }

        currentLine = switchLine;
        hasCurrentLine = switchHasLine;
        PopScope();
        indentation--;
        WriteIndentedLine('}');
        return exprPrefix.Count > 0;
    }

    private void EmitSwitchSection(FastSwitchStmt selection, int sectionIndex, FastType switchType)
    {
        var section = selection.Sections[sectionIndex];
        SetLine(section.Line);
        EmitSwitchLabels(section.Labels, switchType);
        if (failed)
            return;

        indentation++;
        var canWrap = sectionIndex < selection.Sections.Length - 1 &&
            !IsSwitchSectionLocalUsedElsewhere(selection, sectionIndex);
        var startPos = output.Length;
        if (canWrap)
            PushScope();

        var declaredInScope = EmitStatementList(section.Statements);

        if (canWrap)
            PopScope();

        if (!failed && canWrap && declaredInScope)
        {
            WrapSectionInBlock(startPos, section.Line);
            SetLine(section.Line);
            WriteIndentedLine('}');
        }
        indentation--;
    }

    private void EmitSwitchLabels(FastSwitchLabel[] labels, FastType switchType)
    {
        for (var i = 0; i < labels.Length; i++)
        {
            var label = labels[i];
            if (label.IsDefault)
            {
                WriteIndentedLine("default:");
                continue;
            }
            if (label.Value is null ||
                !TryFoldConstLiteral(label.Value, out var literal) ||
                !TryFormatConstant(literal, switchType, out var labelCode))
            {
                Fail();
                return;
            }
            WriteIndent();
            output.Append("case ").Append(labelCode);
            WriteLine(':');
        }
    }

    private void WrapSectionInBlock(int startPos, int sectionLine)
    {
        var bodyText = output.ToString(startPos, output.Length - startPos);
        output.Length = startPos;

        if (context.EmitLineDirectives && sectionLine > 0)
        {
            output.Append("#line ");
            AppendInt(output, sectionLine);
            output.Append(" \"")
                .Append(context.EscapedFilePath)
                .Append("\"\n");
        }
        WriteIndentSpaces();
        output.Append("{\n");

        var pos = 0;
        while (pos < bodyText.Length)
        {
            var nl = bodyText.IndexOf('\n', pos);
            var lineEnd = nl < 0 ? bodyText.Length : nl + 1;
            var lineLen = lineEnd - pos;
            if (!bodyText.AsSpan(pos, lineLen).StartsWith("#line ", StringComparison.Ordinal))
                output.Append("    ");
            output.Append(bodyText, pos, lineLen);
            pos = lineEnd;
        }
    }

    private static bool IsSwitchSectionLocalUsedElsewhere(FastSwitchStmt selection, int sectionIndex)
    {
        HashSet<string>? declaredNames = null;
        var stmts = selection.Sections[sectionIndex].Statements;
        for (var i = 0; i < stmts.Length; i++)
        {
            if (stmts[i] is not FastLocalDeclStmt decl)
                continue;
            declaredNames ??= new HashSet<string>(StringComparer.Ordinal);
            for (var j = 0; j < decl.Declarators.Length; j++)
                declaredNames.Add(decl.Declarators[j].Name);
        }
        if (declaredNames is null)
            return false;

        for (var i = 0; i < selection.Sections.Length; i++)
        {
            if (i != sectionIndex && StmtsReferenceAnyName(selection.Sections[i].Statements, declaredNames))
                return true;
        }
        return false;
    }

    private bool EmitLocalDeclaration(FastLocalDeclStmt declaration)
    {
        if (TryEmitStackallocDeclaration(declaration))
            return true;

        FastType? explicitType = null;
        if (!declaration.IsVar)
        {
            if (declaration.Type is null || !TryResolveType(declaration.Type, out var resolved))
            {
                Fail();
                return true;
            }
            explicitType = resolved;
        }
        else if (declaration.IsConst || declaration.Declarators.Length != 1)
        {
            Fail();
            return true;
        }

        for (var i = 0; i < declaration.Declarators.Length; i++)
        {
            EmitLocalDeclarator(declaration, declaration.Declarators[i], explicitType);
            if (failed)
                return true;
        }
        return true;
    }

    private void EmitLocalDeclarator(
        FastLocalDeclStmt declaration,
        FastVarDeclarator declarator,
        FastType? explicitType)
    {
        var prefix = new List<FastEmittedStmt>();
        if (!TryLowerDeclaratorInitializer(
                declaration,
                declarator,
                explicitType,
                prefix,
                out var localType,
                out var initCode,
                out var constLiteral))
        {
            return;
        }

        EmitPrefix(prefix);
        var savedLine = currentLine;
        var savedHasLine = hasCurrentLine;
        SetLine(declarator.Line);
        WriteIndent();
        if (declaration.IsConst)
            output.Append("const ");
        output.Append(FormatType(localType))
            .Append(' ')
            .Append(declarator.Name);
        if (initCode is not null)
            output.Append(" = ").Append(initCode);
        WriteLine(';');
        currentLine = savedLine;
        hasCurrentLine = savedHasLine;

        RegisterLocal(
            declarator.Name,
            localType,
            localType.IsReadOnlyPointee || localType.IsReadOnlySpan,
            constLiteral);
        if (localType.IsReadOnlySpan)
        {
            context.UsesArrayViews = true;
            context.SystemHeaders.Add("<cstddef>");
        }
    }

    private bool TryLowerDeclaratorInitializer(
        FastLocalDeclStmt declaration,
        FastVarDeclarator declarator,
        FastType? explicitType,
        List<FastEmittedStmt> prefix,
        out FastType localType,
        out string? initCode,
        out FastLiteralExpr? constLiteral)
    {
        localType = FastType.VoidType;
        initCode = null;
        constLiteral = null;

        if (declarator.Initializer is null)
        {
            if (declaration.IsVar || declaration.IsConst || explicitType is null)
            {
                Fail();
                return false;
            }
            localType = explicitType;
            initCode = addressTakenLocals.Contains(declarator.Name) ? "{}" : null;
            return true;
        }

        if (declaration.IsVar)
        {
            var lowered = LowerExpr(declarator.Initializer, prefix);
            if (failed || lowered.Type.Kind is FastPrimitiveKind.None or FastPrimitiveKind.Void)
            {
                Fail();
                return false;
            }
            localType = ApplyReadOnlyPointee(lowered.Type, lowered.IsReadOnlyPointee);
            initCode = lowered.Code;
            return true;
        }

        if (explicitType is null)
        {
            Fail();
            return false;
        }

        return TryLowerExplicitInitializer(
            declaration.IsConst,
            declarator.Initializer,
            explicitType,
            prefix,
            out localType,
            out initCode,
            out constLiteral);
    }

    private bool TryLowerExplicitInitializer(
        bool isConst,
        FastExpr initializer,
        FastType targetType,
        List<FastEmittedStmt> prefix,
        out FastType localType,
        out string? initCode,
        out FastLiteralExpr? constLiteral)
    {
        localType = targetType;
        initCode = null;
        constLiteral = null;

        if (isConst)
        {
            if (!TryFoldConstLiteral(initializer, out var folded))
            {
                Fail();
                return false;
            }
            constLiteral = folded;
        }

        var lowered = LowerExprConverted(initializer, targetType, prefix);
        if (failed)
            return false;

        localType = ApplyReadOnlyPointee(
            targetType,
            lowered.IsReadOnlyPointee || lowered.Type.IsReadOnlyPointee);
        initCode = lowered.Code;
        return true;
    }

    private static FastType ApplyReadOnlyPointee(FastType type, bool isReadOnlyPointee) =>
        type.IsPointer && isReadOnlyPointee && !type.IsReadOnlyPointee
            ? type with { IsReadOnlyPointee = true }
            : type;

    private bool TryEmitStackallocDeclaration(FastLocalDeclStmt declaration)
    {
        if (declaration.Declarators.Length != 1)
            return false;

        var declarator = declaration.Declarators[0];
        if (UnwrapParens(declarator.Initializer) is not FastStackallocExpr stackallocExpr)
            return false;

        if (declaration.IsVar ||
            declaration.IsConst ||
            declaration.Type is null ||
            loops.Count > 0 ||
            !TryResolveStackallocTarget(declaration.Type, stackallocExpr, out var targetType, out var elemType, out var isPointer, out var isReadOnly))
        {
            Fail();
            return true;
        }

        if (!TryComputeStackallocLength(stackallocExpr, isPointer, out var length))
        {
            Fail();
            return true;
        }

        EmitStackallocBody(declaration.Line, declarator.Name, targetType, elemType, stackallocExpr, length, isPointer, isReadOnly);
        return true;
    }

    private bool TryResolveStackallocTarget(
        FastTypeRef declType,
        FastStackallocExpr stackallocExpr,
        out FastType targetType,
        out FastType elemType,
        out bool isPointer,
        out bool isReadOnly)
    {
        targetType = FastType.VoidType;
        elemType = FastType.VoidType;
        isPointer = false;
        isReadOnly = false;

        if (!TryResolveType(declType, out targetType) ||
            !TryResolveType(stackallocExpr.ElementType, out elemType))
        {
            return false;
        }

        if (targetType.IsReadOnlySpan && targetType.ElementType is not null)
        {
            isReadOnly = true;
            return targetType.ElementType == elemType;
        }

        if (targetType.PointerDepth == 1 && !targetType.IsReadOnlyPointee)
        {
            isPointer = true;
            return targetType.Dereference() == elemType;
        }

        return false;
    }

    private bool TryComputeStackallocLength(
        FastStackallocExpr stackallocExpr,
        bool isPointer,
        out int length)
    {
        length = 0;
        if (stackallocExpr.CountExpression is not null)
        {
            if (!TryEvaluateConstInt(stackallocExpr.CountExpression, out length))
                return false;
        }
        else if (stackallocExpr.Initializers is not null)
        {
            length = stackallocExpr.Initializers.Length;
        }
        else
        {
            return false;
        }

        if (length < 0 || (length == 0 && isPointer))
            return false;
        if (stackallocExpr.Initializers is { Length: > 0 } inits && inits.Length != length)
            return false;
        return isPointer || length <= MaximumFixedLocalElementCount;
    }

    private void EmitStackallocBody(
        int declLine,
        string localName,
        FastType targetType,
        FastType elemType,
        FastStackallocExpr stackallocExpr,
        int length,
        bool isPointer,
        bool isReadOnly)
    {
        var elemTypeName = FormatType(elemType);
        if (length == 0)
        {
            EmitEmptyStackallocView(declLine, localName, targetType, elemTypeName);
            return;
        }

        var prefix = new List<FastEmittedStmt>();
        var loweredInits = LowerStackallocInitializers(stackallocExpr.Initializers, elemType, prefix);
        if (failed)
            return;

        EmitPrefix(prefix);
        var storageName = context.NextTempName() + "_storage";
        var zeroInitialize = stackallocExpr.Initializers is null && !skipLocalsInit;

        var savedLine = currentLine;
        var savedHasLine = hasCurrentLine;
        SetLine(declLine);
        EmitStackallocStorageLine(elemTypeName, storageName, length, isReadOnly, loweredInits, zeroInitialize);
        EmitStackallocBindingLine(elemTypeName, storageName, localName, length, isPointer);
        currentLine = savedLine;
        hasCurrentLine = savedHasLine;

        RegisterLocal(localName, targetType, isReadOnly, null);
    }

    private void EmitEmptyStackallocView(
        int declLine,
        string localName,
        FastType targetType,
        string elemTypeName)
    {
        context.UsesArrayViews = true;
        context.SystemHeaders.Add("<cstddef>");

        var savedLine = currentLine;
        var savedHasLine = hasCurrentLine;
        SetLine(declLine);
        WriteIndent();
        output.Append("csharp2cuda_readonly_array_view<")
            .Append(elemTypeName)
            .Append("> ")
            .Append(localName)
            .Append(" = csharp2cuda_readonly_array_view<")
            .Append(elemTypeName)
            .Append(">(nullptr, 0, false)");
        WriteLine(';');
        currentLine = savedLine;
        hasCurrentLine = savedHasLine;

        RegisterLocal(localName, targetType, isReadOnly: true, null);
    }

    private List<string> LowerStackallocInitializers(
        FastExpr[]? initializers,
        FastType elemType,
        List<FastEmittedStmt> allPrefix)
    {
        var result = new List<string>(initializers?.Length ?? 0);
        if (initializers is null)
            return result;

        var hasPriorNonConst = false;
        for (var i = 0; i < initializers.Length; i++)
        {
            var elemPrefix = new List<FastEmittedStmt>();
            var lowered = LowerExprConverted(initializers[i], elemType, elemPrefix);
            if (failed)
                return result;

            if (elemPrefix.Count > 0 && hasPriorNonConst)
            {
                Fail();
                return result;
            }

            allPrefix.AddRange(elemPrefix);
            result.Add(lowered.Code);
            if (!TryFoldConstLiteral(initializers[i], out _))
                hasPriorNonConst = true;
        }
        return result;
    }

    private void EmitStackallocStorageLine(
        string elemTypeName,
        string storageName,
        int length,
        bool isReadOnly,
        List<string> initializers,
        bool zeroInitialize)
    {
        WriteIndent();
        if (isReadOnly)
            output.Append("const ");
        output.Append(elemTypeName)
            .Append(' ')
            .Append(storageName)
            .Append('[');
        AppendInt(output, length);
        output.Append(']');

        if (initializers.Count > 0)
        {
            output.Append(" = { ");
            for (var i = 0; i < initializers.Count; i++)
            {
                if (i > 0)
                    output.Append(", ");
                output.Append(initializers[i]);
            }
            output.Append(" }");
        }
        else if (zeroInitialize)
        {
            output.Append(" = {}");
        }
        WriteLine(';');
    }

    private void EmitStackallocBindingLine(
        string elemTypeName,
        string storageName,
        string localName,
        int length,
        bool isPointer)
    {
        WriteIndent();
        if (isPointer)
        {
            output.Append(elemTypeName)
                .Append("* ")
                .Append(localName)
                .Append(" = ")
                .Append(storageName);
            WriteLine(';');
            return;
        }

        context.UsesArrayViews = true;
        context.SystemHeaders.Add("<cstddef>");
        output.Append("csharp2cuda_readonly_array_view<")
            .Append(elemTypeName)
            .Append("> ")
            .Append(localName)
            .Append('(')
            .Append(storageName)
            .Append(", ");
        AppendInt(output, length);
        output.Append(", false)");
        WriteLine(';');
    }

    private bool TryParseUnroll(FastStmt statement, out FastPendingUnroll parsed)
    {
        parsed = default;
        if (statement is not FastExprStmt { Expression: FastCallExpr call })
            return false;

        var callee = UnwrapParens(call.Callee);
        var isUnroll = callee switch
        {
            FastIdentExpr id => string.Equals(id.Name, "Unroll", StringComparison.Ordinal),
            FastMemberExpr { IsArrow: false, Target: FastIdentExpr target } member =>
                string.Equals(target.Name, "Cuda", StringComparison.Ordinal) &&
                string.Equals(member.MemberName, "Unroll", StringComparison.Ordinal),
            _ => false
        };
        if (!isUnroll)
            return false;

        if (call.Arguments.Length == 0)
        {
            parsed = new FastPendingUnroll(IsActive: true, HasCount: false, Count: 0);
            return true;
        }
        if (call.Arguments.Length == 1 &&
            call.Arguments[0].RefKind == FastParamRefKind.None &&
            TryEvaluateConstInt(call.Arguments[0].Expression, out var count) &&
            count >= 1)
        {
            parsed = new FastPendingUnroll(IsActive: true, HasCount: true, Count: count);
            return true;
        }

        Fail();
        return true;
    }

    private void EmitUnroll(FastPendingUnroll unroll)
    {
        if (!unroll.IsActive)
            return;

        EmitLineDirectiveIfNeeded(advanceLine: false);
        WriteIndentSpaces();
        output.Append("#pragma unroll");
        if (unroll.HasCount)
        {
            output.Append(' ');
            AppendInt(output, unroll.Count);
        }
        WriteLine();
    }

    private bool TryFoldConstLiteral(FastExpr expr, out FastLiteralExpr literal)
    {
        if (UnwrapParens(expr) is not { } unwrapped)
        {
            literal = null!;
            return false;
        }
        if (unwrapped is FastLiteralExpr lit)
        {
            literal = lit;
            return true;
        }
        if (unwrapped is FastIdentExpr id && constLocals.TryGetValue(id.Name, out var constLit))
        {
            literal = constLit;
            return true;
        }
        if (unwrapped is FastUnaryExpr { IsPostfix: false, Operator: FastTokenKind.Plus } plus)
            return TryFoldConstLiteral(plus.Operand, out literal);
        if (unwrapped is FastUnaryExpr { IsPostfix: false, Operator: FastTokenKind.Minus } minus &&
            TryFoldConstLiteral(minus.Operand, out var inner))
        {
            return TryNegateLiteral(inner, out literal);
        }

        literal = null!;
        return false;
    }

    private static bool TryNegateLiteral(FastLiteralExpr inner, out FastLiteralExpr negated)
    {
        switch (inner.Kind)
        {
            case FastLiteralKind.Int when inner.SignedValue != int.MinValue:
                var negInt = -inner.SignedValue;
                negated = inner with
                {
                    SignedValue = negInt,
                    UnsignedValue = unchecked((ulong)negInt),
                    RawText = "-" + inner.RawText
                };
                return true;
            case FastLiteralKind.Long when inner.SignedValue != long.MinValue:
                var negLong = -inner.SignedValue;
                negated = inner with
                {
                    SignedValue = negLong,
                    UnsignedValue = unchecked((ulong)negLong),
                    RawText = "-" + inner.RawText
                };
                return true;
            case FastLiteralKind.Double:
                negated = inner with { DoubleValue = -inner.DoubleValue, RawText = "-" + inner.RawText };
                return true;
            case FastLiteralKind.Float:
                negated = inner with { FloatValue = -inner.FloatValue, RawText = "-" + inner.RawText };
                return true;
            default:
                negated = null!;
                return false;
        }
    }

    private bool TryEvaluateConstInt(FastExpr expr, out int value)
    {
        value = 0;
        if (!TryFoldConstLiteral(expr, out var lit))
            return false;

        switch (lit.Kind)
        {
            case FastLiteralKind.Int:
                value = (int)lit.SignedValue;
                return true;
            case FastLiteralKind.UInt when lit.UnsignedValue <= int.MaxValue:
                value = (int)lit.UnsignedValue;
                return true;
            case FastLiteralKind.Long when lit.SignedValue is >= int.MinValue and <= int.MaxValue:
                value = (int)lit.SignedValue;
                return true;
            case FastLiteralKind.ULong when lit.UnsignedValue <= int.MaxValue:
                value = (int)lit.UnsignedValue;
                return true;
            default:
                return false;
        }
    }

    private static FastExpr? UnwrapParens(FastExpr? expr)
    {
        while (expr is FastParenExpr paren)
            expr = paren.Inner;
        return expr;
    }

    private void AssignContinueLabels(FastStmt statement)
    {
        switch (statement)
        {
            case FastBlockStmt block:
                AssignContinueLabelsList(block.Statements);
                break;
            case FastIfStmt conditional:
                AssignContinueLabels(conditional.ThenBranch);
                if (conditional.ElseBranch is not null)
                    AssignContinueLabels(conditional.ElseBranch);
                break;
            case FastWhileStmt loop:
                AssignContinueLabels(loop.Body);
                break;
            case FastDoWhileStmt loop:
                AssignContinueLabels(loop.Body);
                continueLabels[loop] = context.NextContinueLabel()
                    .Replace("_for_", "_do_", StringComparison.Ordinal);
                break;
            case FastForStmt loop:
                AssignContinueLabels(loop.Body);
                continueLabels[loop] = context.NextContinueLabel();
                break;
            case FastSwitchStmt selection:
                for (var i = 0; i < selection.Sections.Length; i++)
                    AssignContinueLabelsList(selection.Sections[i].Statements);
                break;
        }
    }

    private void AssignContinueLabelsList(FastStmt[] statements)
    {
        for (var i = 0; i < statements.Length; i++)
            AssignContinueLabels(statements[i]);
    }

    private void CollectAddressTakenStmt(FastStmt statement)
    {
        switch (statement)
        {
            case FastBlockStmt block:
                CollectAddressTakenStmts(block.Statements);
                break;
            case FastLocalDeclStmt decl:
                for (var i = 0; i < decl.Declarators.Length; i++)
                    CollectAddressTakenExpr(decl.Declarators[i].Initializer);
                break;
            case FastExprStmt exprStmt:
                CollectAddressTakenExpr(exprStmt.Expression);
                break;
            case FastIfStmt conditional:
                CollectAddressTakenExpr(conditional.Condition);
                CollectAddressTakenStmt(conditional.ThenBranch);
                if (conditional.ElseBranch is not null)
                    CollectAddressTakenStmt(conditional.ElseBranch);
                break;
            case FastForStmt loop:
                CollectAddressTakenFor(loop);
                break;
            case FastWhileStmt loop:
                CollectAddressTakenExpr(loop.Condition);
                CollectAddressTakenStmt(loop.Body);
                break;
            case FastDoWhileStmt loop:
                CollectAddressTakenStmt(loop.Body);
                CollectAddressTakenExpr(loop.Condition);
                break;
            case FastSwitchStmt selection:
                CollectAddressTakenExpr(selection.Expression);
                for (var i = 0; i < selection.Sections.Length; i++)
                    CollectAddressTakenStmts(selection.Sections[i].Statements);
                break;
            case FastReturnStmt ret:
                CollectAddressTakenExpr(ret.Expression);
                break;
        }
    }

    private void CollectAddressTakenStmts(FastStmt[] statements)
    {
        for (var i = 0; i < statements.Length; i++)
            CollectAddressTakenStmt(statements[i]);
    }

    private void CollectAddressTakenFor(FastForStmt loop)
    {
        if (loop.Declaration is not null)
            CollectAddressTakenStmt(loop.Declaration);
        for (var i = 0; i < loop.Initializers.Length; i++)
            CollectAddressTakenExpr(loop.Initializers[i]);
        CollectAddressTakenExpr(loop.Condition);
        for (var i = 0; i < loop.Incrementors.Length; i++)
            CollectAddressTakenExpr(loop.Incrementors[i]);
        CollectAddressTakenStmt(loop.Body);
    }

    private void CollectAddressTakenExpr(FastExpr? expr)
    {
        switch (expr)
        {
            case FastUnaryExpr unary:
                if (!unary.IsPostfix && unary.Operator == FastTokenKind.Amp)
                    CollectIdentNames(unary.Operand, addressTakenLocals);
                CollectAddressTakenExpr(unary.Operand);
                break;
            case FastMemberExpr member:
                CollectAddressTakenExpr(member.Target);
                break;
            case FastIndexExpr index:
                CollectAddressTakenPair(index.Target, index.Index);
                break;
            case FastCallExpr call:
                CollectAddressTakenExpr(call.Callee);
                CollectAddressTakenArgs(call.Arguments);
                break;
            case FastBinaryExpr binary:
                CollectAddressTakenPair(binary.Left, binary.Right);
                break;
            case FastAssignExpr assign:
                CollectAddressTakenPair(assign.Target, assign.Value);
                break;
            default:
                CollectAddressTakenOtherExpr(expr);
                break;
        }
    }

    private void CollectAddressTakenOtherExpr(FastExpr? expr)
    {
        switch (expr)
        {
            case FastTernaryExpr ternary:
                CollectAddressTakenExpr(ternary.Condition);
                CollectAddressTakenPair(ternary.WhenTrue, ternary.WhenFalse);
                break;
            case FastCastExpr cast:
                CollectAddressTakenExpr(cast.Operand);
                break;
            case FastParenExpr paren:
                CollectAddressTakenExpr(paren.Inner);
                break;
            case FastStackallocExpr stackallocExpr:
                CollectAddressTakenExpr(stackallocExpr.CountExpression);
                CollectAddressTakenExprArray(stackallocExpr.Initializers);
                break;
            case FastObjectCreateExpr objCreate:
                CollectAddressTakenArgs(objCreate.Arguments);
                break;
        }
    }

    private void CollectAddressTakenPair(FastExpr first, FastExpr second)
    {
        CollectAddressTakenExpr(first);
        CollectAddressTakenExpr(second);
    }

    private void CollectAddressTakenArgs(FastCallArg[] args)
    {
        for (var i = 0; i < args.Length; i++)
            CollectAddressTakenExpr(args[i].Expression);
    }

    private void CollectAddressTakenExprArray(FastExpr[]? exprs)
    {
        if (exprs is null)
            return;
        for (var i = 0; i < exprs.Length; i++)
            CollectAddressTakenExpr(exprs[i]);
    }

    private static void CollectIdentNames(FastExpr? expr, HashSet<string> names)
    {
        switch (expr)
        {
            case FastIdentExpr ident:
                names.Add(ident.Name);
                break;
            case FastMemberExpr member:
                CollectIdentNames(member.Target, names);
                break;
            case FastIndexExpr index:
                CollectIdentNames(index.Target, names);
                CollectIdentNames(index.Index, names);
                break;
            case FastUnaryExpr unary:
                CollectIdentNames(unary.Operand, names);
                break;
            case FastBinaryExpr binary:
                CollectIdentNames(binary.Left, names);
                CollectIdentNames(binary.Right, names);
                break;
            case FastAssignExpr assign:
                CollectIdentNames(assign.Target, names);
                CollectIdentNames(assign.Value, names);
                break;
            case FastTernaryExpr ternary:
                CollectIdentNames(ternary.Condition, names);
                CollectIdentNames(ternary.WhenTrue, names);
                CollectIdentNames(ternary.WhenFalse, names);
                break;
            case FastCastExpr cast:
                CollectIdentNames(cast.Operand, names);
                break;
            case FastParenExpr paren:
                CollectIdentNames(paren.Inner, names);
                break;
            case FastCallExpr call:
                CollectIdentNames(call.Callee, names);
                for (var i = 0; i < call.Arguments.Length; i++)
                    CollectIdentNames(call.Arguments[i].Expression, names);
                break;
        }
    }

    private static bool StmtsReferenceAnyName(FastStmt[] statements, HashSet<string> names)
    {
        for (var i = 0; i < statements.Length; i++)
        {
            if (StmtReferencesAnyName(statements[i], names))
                return true;
        }
        return false;
    }

    private static bool StmtReferencesAnyName(FastStmt statement, HashSet<string> names) => statement switch
    {
        FastBlockStmt block => StmtsReferenceAnyName(block.Statements, names),
        FastLocalDeclStmt decl => LocalDeclReferencesAnyName(decl, names),
        FastExprStmt expr => ExprReferencesAnyName(expr.Expression, names),
        FastIfStmt conditional => ExprReferencesAnyName(conditional.Condition, names) ||
            StmtReferencesAnyName(conditional.ThenBranch, names) ||
            (conditional.ElseBranch is not null && StmtReferencesAnyName(conditional.ElseBranch, names)),
        FastForStmt loop => ForReferencesAnyName(loop, names),
        FastWhileStmt loop => ExprReferencesAnyName(loop.Condition, names) || StmtReferencesAnyName(loop.Body, names),
        FastDoWhileStmt loop => StmtReferencesAnyName(loop.Body, names) || ExprReferencesAnyName(loop.Condition, names),
        FastSwitchStmt selection => SwitchReferencesAnyName(selection, names),
        FastReturnStmt ret => ExprReferencesAnyName(ret.Expression, names),
        _ => false
    };

    private static bool LocalDeclReferencesAnyName(FastLocalDeclStmt decl, HashSet<string> names)
    {
        for (var i = 0; i < decl.Declarators.Length; i++)
        {
            if (ExprReferencesAnyName(decl.Declarators[i].Initializer, names))
                return true;
        }
        return false;
    }

    private static bool ForReferencesAnyName(FastForStmt loop, HashSet<string> names)
    {
        if (loop.Declaration is not null && LocalDeclReferencesAnyName(loop.Declaration, names))
            return true;
        if (ExprArrayReferencesAnyName(loop.Initializers, names))
            return true;
        if (ExprReferencesAnyName(loop.Condition, names))
            return true;
        if (ExprArrayReferencesAnyName(loop.Incrementors, names))
            return true;
        return StmtReferencesAnyName(loop.Body, names);
    }

    private static bool SwitchReferencesAnyName(FastSwitchStmt selection, HashSet<string> names)
    {
        if (ExprReferencesAnyName(selection.Expression, names))
            return true;
        for (var i = 0; i < selection.Sections.Length; i++)
        {
            if (StmtsReferenceAnyName(selection.Sections[i].Statements, names))
                return true;
        }
        return false;
    }

    private static bool ExprReferencesAnyName(FastExpr? expr, HashSet<string> names) => expr switch
    {
        FastIdentExpr ident => names.Contains(ident.Name),
        FastMemberExpr member => ExprReferencesAnyName(member.Target, names),
        FastIndexExpr index => ExprReferencesAnyName(index.Target, names) || ExprReferencesAnyName(index.Index, names),
        FastCallExpr call => ExprReferencesAnyName(call.Callee, names) || ArgsReferenceAnyName(call.Arguments, names),
        FastUnaryExpr unary => ExprReferencesAnyName(unary.Operand, names),
        FastBinaryExpr binary => ExprReferencesAnyName(binary.Left, names) || ExprReferencesAnyName(binary.Right, names),
        FastAssignExpr assign => ExprReferencesAnyName(assign.Target, names) || ExprReferencesAnyName(assign.Value, names),
        FastTernaryExpr ternary => ExprReferencesAnyName(ternary.Condition, names) ||
            ExprReferencesAnyName(ternary.WhenTrue, names) ||
            ExprReferencesAnyName(ternary.WhenFalse, names),
        FastCastExpr cast => ExprReferencesAnyName(cast.Operand, names),
        FastParenExpr paren => ExprReferencesAnyName(paren.Inner, names),
        FastStackallocExpr sa => ExprReferencesAnyName(sa.CountExpression, names) ||
            ExprArrayReferencesAnyName(sa.Initializers, names),
        FastObjectCreateExpr obj => ArgsReferenceAnyName(obj.Arguments, names),
        _ => false
    };

    private static bool ArgsReferenceAnyName(FastCallArg[] args, HashSet<string> names)
    {
        for (var i = 0; i < args.Length; i++)
        {
            if (ExprReferencesAnyName(args[i].Expression, names))
                return true;
        }
        return false;
    }

    private static bool ExprArrayReferencesAnyName(FastExpr[]? exprs, HashSet<string> names)
    {
        if (exprs is null)
            return false;
        for (var i = 0; i < exprs.Length; i++)
        {
            if (ExprReferencesAnyName(exprs[i], names))
                return true;
        }
        return false;
    }

    private void EmitPrefix(List<FastEmittedStmt> prefix)
    {
        for (var i = 0; i < prefix.Count; i++)
        {
            var stmt = prefix[i];
            var savedLine = currentLine;
            var savedHasLine = hasCurrentLine;
            if (stmt.HasLine)
                SetLine(stmt.Line);
            EmitPrefixCode(stmt.Code);
            currentLine = savedLine;
            hasCurrentLine = savedHasLine;
        }
    }

    private void EmitPrefixCode(string code)
    {
        if (code.IndexOf('\n') < 0)
        {
            WriteIndentedLine(code);
            return;
        }

        var start = 0;
        while (start < code.Length)
        {
            var end = code.IndexOf('\n', start);
            if (end < 0)
                end = code.Length;
            var length = end - start;
            if (length > 0 && code[start + length - 1] == '\r')
                length--;
            WriteIndent();
            output.Append(code, start, length).Append('\n');
            start = end + 1;
        }
    }

    private void SetLine(int line)
    {
        if (!context.EmitLineDirectives || line <= 0)
            return;
        currentLine = line;
        hasCurrentLine = true;
    }

    private void EmitLineDirectiveIfNeeded(bool advanceLine)
    {
        if (!context.EmitLineDirectives)
            return;

        if (hasCurrentLine)
        {
            if (!hasAssumedLine || assumedLine != currentLine)
            {
                output.Append("#line ");
                AppendInt(output, currentLine);
                output.Append(" \"")
                    .Append(context.EscapedFilePath)
                    .Append("\"\n");
            }
            assumedLine = advanceLine ? currentLine + 1 : currentLine;
            hasAssumedLine = true;
        }
        else if (hasAssumedLine)
        {
            assumedLine++;
        }
    }

    private void WriteIndentedLine(char character)
    {
        WriteIndent();
        WriteLine(character);
    }

    private void WriteIndentedLine(string text)
    {
        WriteIndent();
        WriteLine(text);
    }

    private void WriteIndent()
    {
        EmitLineDirectiveIfNeeded(advanceLine: true);
        WriteIndentSpaces();
    }

    private void WriteIndentSpaces()
    {
        var count = indentation * 4;
        if (count == 0)
            return;
        if (count <= IndentSpaces.Length)
            output.Append(IndentSpaces.AsSpan(0, count));
        else
            output.Append(' ', count);
    }

    private void WriteLine() => output.Append('\n');

    private void WriteLine(char c) => output.Append(c).Append('\n');

    private void WriteLine(string text) => output.Append(text).Append('\n');

    private static void AppendInt(StringBuilder target, int value)
    {
        Span<char> buffer = stackalloc char[11];
        if (value.TryFormat(buffer, out var written, default, CultureInfo.InvariantCulture))
            target.Append(buffer[..written]);
    }
}
