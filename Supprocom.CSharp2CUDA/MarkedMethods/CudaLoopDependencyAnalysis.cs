using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

/// <summary>
/// Fail-closed loop dependency analyzer for marked methods.
/// Emits CS2CUDA052 (not proven independent), CS2CUDA053 (loop-carried dependency),
/// and CS2CUDA054 (CudaLoopOrder.Any placed on a loop with a carried or unproven conflicting dependency).
/// </summary>
internal sealed class CudaLoopDependencyAnalysis(MarkedContext context)
{
    public void Analyze(MarkedMethodPlan method)
    {
        if (method.Syntax.Body is null)
            return;

        var loops = CollectLoops(method.Syntax.Body);
        ValidateDuplicateLoopVariables(method, loops);

        foreach (var (syntax, variableName) in loops)
        {
            var verdict = ClassifyLoop(method, syntax, variableName);
            method.LoopVerdicts.Add(verdict);
            EmitVerdictDiagnostic(verdict, syntax.GetLocation());
        }
    }

    private static List<(StatementSyntax Syntax, string VariableName)> CollectLoops(BlockSyntax body)
    {
        var result = new List<(StatementSyntax, string)>();
        foreach (var statement in body.DescendantNodes().OfType<StatementSyntax>())
        {
            switch (statement)
            {
                case ForStatementSyntax forStmt:
                    result.Add((forStmt, ExtractForLoopVariable(forStmt)));
                    break;
                case ForEachStatementSyntax forEachStmt:
                    result.Add((forEachStmt, forEachStmt.Identifier.ValueText));
                    break;
                case WhileStatementSyntax whileStmt:
                    result.Add((whileStmt, "while"));
                    break;
            }
        }
        return result;
    }

    private void ValidateDuplicateLoopVariables(
        MarkedMethodPlan method,
        List<(StatementSyntax Syntax, string VariableName)> loops)
    {
        if (method.LoopOrders.Count == 0)
            return;
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var (_, variable) in loops)
            counts[variable] = counts.GetValueOrDefault(variable) + 1;
        foreach (var name in method.LoopOrders.Keys)
        {
            if (counts.TryGetValue(name, out var count) && count > 1)
            {
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedSyntax,
                    method.Syntax.Identifier.GetLocation(),
                    $"duplicate loop variable '{name}' referenced by [CudaLoop]"));
            }
        }
    }

    private static string ExtractForLoopVariable(ForStatementSyntax loop)
    {
        if (loop.Declaration is { Variables.Count: > 0 } decl)
            return decl.Variables[0].Identifier.ValueText;
        if (loop.Initializers.Count > 0 &&
            loop.Initializers[0] is AssignmentExpressionSyntax { Left: IdentifierNameSyntax id })
        {
            return id.Identifier.ValueText;
        }
        return "for";
    }

    private MarkedLoopVerdict ClassifyLoop(
        MarkedMethodPlan method,
        StatementSyntax syntax,
        string variableName)
    {
        var line = syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        CudaLoopOrder? attributeOrder = method.LoopOrders.TryGetValue(variableName, out var order)
            ? order
            : null;
        var loopOp = method.Model.GetOperation(syntax);
        if (loopOp is null)
            return UnclearVerdict(syntax, variableName, "the loop body could not be analyzed", line, attributeOrder);
        if (syntax is WhileStatementSyntax)
            return UnclearVerdict(syntax, variableName, "its number of steps is not known before the loop starts", line, attributeOrder);
        var bodyOp = GetLoopBodyOperation(loopOp);
        if (bodyOp is null)
            return UnclearVerdict(syntax, variableName, "the loop body could not be analyzed", line, attributeOrder);

        var declaredInside = CollectDeclaredLocals(bodyOp);
        var (aliases, refTargets) = BuildAliasAndRefMaps(method, syntax, bodyOp);
        var allOps = CollectLoopOperations(loopOp, bodyOp);

        if (TryFindCarriedScalarDependency(allOps, declaredInside, refTargets, variableName, out var carriedVar, out var carriedLine))
            return new MarkedLoopVerdict(syntax, variableName, MarkedLoopVerdictKind.LoopCarriedDependency, carriedVar, carriedLine > 0 ? carriedLine : line, attributeOrder);
        if (TryFindCarriedIndexedOrCallDependency(allOps, aliases, refTargets, variableName, out var carriedArray, out var arrayLine))
            return new MarkedLoopVerdict(syntax, variableName, MarkedLoopVerdictKind.LoopCarriedDependency, carriedArray, arrayLine > 0 ? arrayLine : line, attributeOrder);
        if (TryFindUnclearForHeader(syntax, bodyOp, variableName, out var headerReason))
            return UnclearVerdict(syntax, variableName, headerReason, line, attributeOrder);
        if (TryFindUnclearDependency(allOps, aliases, variableName, out var reason))
            return UnclearVerdict(syntax, variableName, reason, line, attributeOrder);
        return new MarkedLoopVerdict(syntax, variableName, MarkedLoopVerdictKind.ProvenIndependent, string.Empty, line, attributeOrder);
    }

    private static List<IOperation> CollectLoopOperations(IOperation loopOp, IOperation bodyOp)
    {
        var ops = new List<IOperation>();
        if (loopOp is IForLoopOperation forLoop)
        {
            if (forLoop.Condition is not null)
                ops.AddRange(forLoop.Condition.DescendantsAndSelf());
            foreach (var atBottom in forLoop.AtLoopBottom)
                ops.AddRange(atBottom.DescendantsAndSelf());
        }
        ops.AddRange(bodyOp.DescendantsAndSelf());
        return ops;
    }

    private static MarkedLoopVerdict UnclearVerdict(
        StatementSyntax syntax,
        string variableName,
        string reason,
        int line,
        CudaLoopOrder? attributeOrder) =>
        new(syntax, variableName, MarkedLoopVerdictKind.NotProvenIndependent, reason, line, attributeOrder);

    private void EmitVerdictDiagnostic(MarkedLoopVerdict verdict, Location location)
    {
        switch (verdict.Kind)
        {
            case MarkedLoopVerdictKind.LoopCarriedDependency:
                if (verdict.AttributeOrder == CudaLoopOrder.Any)
                {
                    context.Diagnostics.Add(Diagnostic.Create(
                        CudaDiagnostics.LoopOrderAnyConflict,
                        location,
                        verdict.Reason,
                        verdict.Line,
                        verdict.VariableName));
                }
                else
                {
                    context.Diagnostics.Add(Diagnostic.Create(
                        CudaDiagnostics.LoopCarriedDependency,
                        location,
                        verdict.VariableName,
                        verdict.Reason,
                        verdict.Line));
                }
                break;

            case MarkedLoopVerdictKind.NotProvenIndependent:
                if (verdict.AttributeOrder is null)
                {
                    context.Diagnostics.Add(Diagnostic.Create(
                        CudaDiagnostics.LoopNotProvenIndependent,
                        location,
                        verdict.VariableName,
                        verdict.Reason));
                }
                break;
        }
    }

    private static IOperation? GetLoopBodyOperation(IOperation loopOp) => loopOp switch
    {
        IForLoopOperation forLoop => forLoop.Body,
        IForEachLoopOperation forEach => forEach.Body,
        IWhileLoopOperation whileLoop => whileLoop.Body,
        _ => null
    };

    private static HashSet<ISymbol> CollectDeclaredLocals(IOperation body)
    {
        var set = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        foreach (var node in body.DescendantsAndSelf())
        {
            if (node is IVariableDeclaratorOperation declarator)
                set.Add(declarator.Symbol);
        }
        return set;
    }

    private static (Dictionary<string, string> Aliases, Dictionary<string, (string ArrayName, List<string> Indices)> RefTargets)
        BuildAliasAndRefMaps(MarkedMethodPlan method, StatementSyntax loopSyntax, IOperation bodyOp)
    {
        var aliases = new Dictionary<string, string>(StringComparer.Ordinal);
        var refTargets = new Dictionary<string, (string, List<string>)>(StringComparer.Ordinal);
        if (method.Syntax.Body is { } methodBody && method.Model.GetOperation(methodBody) is { } methodRoot)
        {
            foreach (var node in methodRoot.DescendantsAndSelf())
            {
                if (node.Syntax.SpanStart >= loopSyntax.SpanStart)
                    continue;
                RecordAliasOrRef(node, aliases, refTargets);
            }
        }
        foreach (var node in bodyOp.DescendantsAndSelf())
            RecordAliasOrRef(node, aliases, refTargets);
        return (aliases, refTargets);
    }

    private static void RecordAliasOrRef(
        IOperation node,
        Dictionary<string, string> aliases,
        Dictionary<string, (string ArrayName, List<string> Indices)> refTargets)
    {
        if (node is IVariableDeclaratorOperation decl && decl.Initializer?.Value is { } init)
        {
            if (decl.Symbol.RefKind != RefKind.None &&
                TryGetIndexedAccess(init, aliases, out var arrName, out var arrIdx))
            {
                refTargets[decl.Symbol.Name] = (arrName, arrIdx);
            }
            else if (TryExtractBaseName(init, out var target))
            {
                aliases[decl.Symbol.Name] = target;
            }
        }
        else if (node is ISimpleAssignmentOperation assign &&
                 TryExtractBaseName(assign.Target, out var lhs) &&
                 TryExtractBaseName(assign.Value, out var rhs) &&
                 !string.Equals(lhs, rhs, StringComparison.Ordinal))
        {
            aliases[lhs] = rhs;
        }
    }

    private static string ResolveAlias(string name, Dictionary<string, string> aliases)
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var current = name;
        while (seen.Add(current) && aliases.TryGetValue(current, out var next))
            current = next;
        return current;
    }

    private static bool TryExtractBaseName(IOperation op, out string name)
    {
        while (op is IConversionOperation conv)
            op = conv.Operand;
        switch (op)
        {
            case ILocalReferenceOperation l when !l.Local.Type.IsValueType || CudaMarkedMethodTranspiler.IsSequenceType(l.Local.Type, out _):
                name = l.Local.Name;
                return true;
            case IParameterReferenceOperation p when !p.Parameter.Type.IsValueType || CudaMarkedMethodTranspiler.IsSequenceType(p.Parameter.Type, out _):
                name = p.Parameter.Name;
                return true;
            case IFieldReferenceOperation f when f.Field.IsStatic && (!f.Field.Type.IsValueType || CudaMarkedMethodTranspiler.IsSequenceType(f.Field.Type, out _)):
                name = f.Field.Name;
                return true;
            default:
                name = string.Empty;
                return false;
        }
    }

    private static bool TryFindUnclearForHeader(
        StatementSyntax syntax,
        IOperation body,
        string loopVar,
        out string reason)
    {
        if (syntax is not ForStatementSyntax forStmt)
        {
            reason = string.Empty;
            return false;
        }
        if (forStmt.Declaration is { Variables.Count: > 1 })
        {
            reason = "the loop declares more than one loop variable";
            return true;
        }
        if (forStmt.Incrementors.Count != 1 || !IsSimpleStepIncrementor(forStmt.Incrementors[0], loopVar))
        {
            reason = $"the loop step for '{loopVar}' is not a simple unit step";
            return true;
        }
        foreach (var node in body.DescendantsAndSelf())
        {
            if (node is ISimpleAssignmentOperation a && IsNamedVar(a.Target, loopVar) ||
                node is ICompoundAssignmentOperation c && IsNamedVar(c.Target, loopVar) ||
                node is IIncrementOrDecrementOperation inc && IsNamedVar(inc.Target, loopVar))
            {
                reason = $"the loop variable '{loopVar}' is modified inside the loop body";
                return true;
            }
        }
        reason = string.Empty;
        return false;
    }

    private static bool IsSimpleStepIncrementor(ExpressionSyntax expr, string loopVar) => expr switch
    {
        PostfixUnaryExpressionSyntax p when p.IsKind(SyntaxKind.PostIncrementExpression) || p.IsKind(SyntaxKind.PostDecrementExpression) =>
            p.Operand is IdentifierNameSyntax id && string.Equals(id.Identifier.ValueText, loopVar, StringComparison.Ordinal),
        PrefixUnaryExpressionSyntax p when p.IsKind(SyntaxKind.PreIncrementExpression) || p.IsKind(SyntaxKind.PreDecrementExpression) =>
            p.Operand is IdentifierNameSyntax id && string.Equals(id.Identifier.ValueText, loopVar, StringComparison.Ordinal),
        AssignmentExpressionSyntax a when (a.IsKind(SyntaxKind.AddAssignmentExpression) || a.IsKind(SyntaxKind.SubtractAssignmentExpression)) &&
            a.Left is IdentifierNameSyntax id && string.Equals(id.Identifier.ValueText, loopVar, StringComparison.Ordinal) => true,
        _ => false
    };

    private static bool IsNamedVar(IOperation op, string name) =>
        op is ILocalReferenceOperation l && string.Equals(l.Local.Name, name, StringComparison.Ordinal) ||
        op is IParameterReferenceOperation p && string.Equals(p.Parameter.Name, name, StringComparison.Ordinal);

    private static bool TryFindCarriedScalarDependency(
        List<IOperation> ops,
        HashSet<ISymbol> declaredInside,
        Dictionary<string, (string ArrayName, List<string> Indices)> refTargets,
        string loopVar,
        out string variableName,
        out int line)
    {
        var written = new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default);
        var read = new HashSet<ISymbol>(SymbolEqualityComparer.Default);

        foreach (ref readonly var node in CollectionsMarshal.AsSpan(ops))
        {
            switch (node)
            {
                case ISimpleAssignmentOperation assignment:
                    RecordScalarWrite(assignment.Target, declaredInside, loopVar, written);
                    break;
                case ICompoundAssignmentOperation compound:
                    RecordScalarWrite(compound.Target, declaredInside, loopVar, written);
                    RecordScalarRead(compound.Target, declaredInside, loopVar, read);
                    break;
                case IIncrementOrDecrementOperation increment:
                    RecordScalarWrite(increment.Target, declaredInside, loopVar, written);
                    RecordScalarRead(increment.Target, declaredInside, loopVar, read);
                    break;
                case IInvocationOperation inv when IsInterlockedOrRefScalarCall(inv, out var target, out var callLine):
                    if (target is not null && GetScalarSymbol(target) is { } sym && !declaredInside.Contains(sym))
                    {
                        variableName = sym.Name;
                        line = callLine;
                        return true;
                    }
                    break;
                case ILocalReferenceOperation localRef when !IsDirectAssignmentTarget(localRef) && !refTargets.ContainsKey(localRef.Local.Name):
                    RecordScalarRead(localRef, declaredInside, loopVar, read);
                    break;
                case IParameterReferenceOperation paramRef when !IsDirectAssignmentTarget(paramRef):
                    RecordScalarRead(paramRef, declaredInside, loopVar, read);
                    break;
                case IFieldReferenceOperation fieldRef when fieldRef.Field.IsStatic && !IsDirectAssignmentTarget(fieldRef):
                    RecordScalarRead(fieldRef, declaredInside, loopVar, read);
                    break;
                case IInvocationOperation inv when inv.Instance is not null && inv.Instance.Type?.IsValueType == true && !inv.TargetMethod.IsReadOnly:
                    RecordScalarWrite(inv.Instance, declaredInside, loopVar, written);
                    RecordScalarRead(inv.Instance, declaredInside, loopVar, read);
                    break;
            }
        }

        foreach (var (symbol, writeLine) in written)
        {
            if (read.Contains(symbol))
            {
                variableName = symbol.Name;
                line = writeLine;
                return true;
            }
        }
        variableName = string.Empty;
        line = 0;
        return false;
    }

    private static bool IsInterlockedOrRefScalarCall(IInvocationOperation inv, out IOperation? target, out int line)
    {
        line = inv.Syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        if (string.Equals(inv.TargetMethod.ContainingType?.ToDisplayString(), "System.Threading.Interlocked", StringComparison.Ordinal) &&
            inv.Arguments.Length >= 1)
        {
            target = inv.Arguments[0].Value;
            return true;
        }
        var refArg = inv.Arguments.FirstOrDefault(static a => a.Parameter?.RefKind is RefKind.Ref or RefKind.Out && a.Value.Type?.IsValueType == true);
        if (refArg is not null)
        {
            target = refArg.Value;
            return true;
        }
        target = null;
        return false;
    }

    private static void RecordScalarWrite(
        IOperation target,
        HashSet<ISymbol> declaredInside,
        string loopVar,
        Dictionary<ISymbol, int> written)
    {
        var symbol = GetScalarSymbol(target);
        if (symbol is null || declaredInside.Contains(symbol) || string.Equals(symbol.Name, loopVar, StringComparison.Ordinal))
            return;
        written.TryAdd(symbol, target.Syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1);
    }

    private static void RecordScalarRead(
        IOperation operation,
        HashSet<ISymbol> declaredInside,
        string loopVar,
        HashSet<ISymbol> read)
    {
        var symbol = GetScalarSymbol(operation);
        if (symbol is null || declaredInside.Contains(symbol) || string.Equals(symbol.Name, loopVar, StringComparison.Ordinal))
            return;
        read.Add(symbol);
    }

    private static ISymbol? GetScalarSymbol(IOperation operation) => operation switch
    {
        ILocalReferenceOperation local when local.Local.Type.IsValueType => local.Local,
        IParameterReferenceOperation param when param.Parameter.Type.IsValueType => param.Parameter,
        IFieldReferenceOperation field when field.Field.IsStatic && field.Field.Type.IsValueType => field.Field,
        _ => null
    };

    private static bool IsDirectAssignmentTarget(IOperation operation) =>
        operation.Parent is ISimpleAssignmentOperation assignment && ReferenceEquals(assignment.Target, operation);

    private bool TryFindCarriedIndexedOrCallDependency(
        List<IOperation> ops,
        Dictionary<string, string> aliases,
        Dictionary<string, (string ArrayName, List<string> Indices)> refTargets,
        string loopVar,
        out string arrayName,
        out int line)
    {
        var writes = new Dictionary<string, List<(int Line, List<string> Indices)>>(StringComparer.Ordinal);
        var reads = new Dictionary<string, List<(int Line, List<string> Indices)>>(StringComparer.Ordinal);
        CollectIndexedAccesses(ops, aliases, refTargets, writes, reads);

        foreach (var node in ops.OfType<IInvocationOperation>())
        {
            if (TryCheckMutatingCallConflict(node, aliases, out arrayName, out line))
                return true;
        }

        foreach (var (rootArray, writeList) in writes)
        {
            if (writeList.Any(w => IsLoopInvariantIndexList(w.Indices, loopVar)))
            {
                arrayName = rootArray;
                line = writeList.First(w => IsLoopInvariantIndexList(w.Indices, loopVar)).Line;
                return true;
            }
            if (!reads.TryGetValue(rootArray, out var readList))
                continue;
            if (!writeList.All(w => IsPureLoopVarIndex(w.Indices, loopVar)) ||
                !readList.All(r => IsPureLoopVarIndex(r.Indices, loopVar)))
            {
                arrayName = rootArray;
                line = writeList[0].Line;
                return true;
            }
        }
        arrayName = string.Empty;
        line = 0;
        return false;
    }

    private static bool IsLoopInvariantIndexList(List<string> indices, string loopVar) =>
        indices.Count > 0 && indices.All(idx => !MentionsIdentifier(idx, loopVar));

    private static bool MentionsIdentifier(string expression, string identifier)
    {
        var pos = 0;
        while ((pos = expression.IndexOf(identifier, pos, StringComparison.Ordinal)) >= 0)
        {
            var leftOk = pos == 0 || !char.IsLetterOrDigit(expression[pos - 1]) && expression[pos - 1] != '_';
            var end = pos + identifier.Length;
            var rightOk = end >= expression.Length || !char.IsLetterOrDigit(expression[end]) && expression[end] != '_';
            if (leftOk && rightOk)
                return true;
            pos = end;
        }
        return false;
    }

    private static void CollectIndexedAccesses(
        List<IOperation> ops,
        Dictionary<string, string> aliases,
        Dictionary<string, (string ArrayName, List<string> Indices)> refTargets,
        Dictionary<string, List<(int Line, List<string> Indices)>> writes,
        Dictionary<string, List<(int Line, List<string> Indices)>> reads)
    {
        foreach (ref readonly var node in CollectionsMarshal.AsSpan(ops))
        {
            var nodeLine = node.Syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            if (node is ISimpleAssignmentOperation assignment &&
                TryResolveWriteTarget(assignment.Target, aliases, refTargets, out var targetName, out var targetIndices))
            {
                AddAccess(writes, targetName, nodeLine, targetIndices);
            }
            else if (node is ICompoundAssignmentOperation compound &&
                     TryResolveWriteTarget(compound.Target, aliases, refTargets, out var compName, out var compIndices))
            {
                AddAccess(writes, compName, nodeLine, compIndices);
                AddAccess(reads, compName, nodeLine, compIndices);
            }
            else if (node is IIncrementOrDecrementOperation inc &&
                     TryResolveWriteTarget(inc.Target, aliases, refTargets, out var incName, out var incIndices))
            {
                AddAccess(writes, incName, nodeLine, incIndices);
                AddAccess(reads, incName, nodeLine, incIndices);
            }
            else if (node is IInvocationOperation inv)
            {
                CollectRefOrInterlockedIndexedAccesses(inv, nodeLine, aliases, refTargets, writes, reads);
            }
            else if (!IsDirectAssignmentTarget(node) &&
                     TryGetIndexedAccess(node, aliases, out var readName, out var readIndices))
            {
                AddAccess(reads, readName, nodeLine, readIndices);
            }
        }
    }

    private static void CollectRefOrInterlockedIndexedAccesses(
        IInvocationOperation invocation,
        int line,
        Dictionary<string, string> aliases,
        Dictionary<string, (string ArrayName, List<string> Indices)> refTargets,
        Dictionary<string, List<(int Line, List<string> Indices)>> writes,
        Dictionary<string, List<(int Line, List<string> Indices)>> reads)
    {
        var isInterlocked = string.Equals(invocation.TargetMethod.ContainingType?.ToDisplayString(), "System.Threading.Interlocked", StringComparison.Ordinal);
        foreach (var arg in invocation.Arguments)
        {
            if (arg.Parameter?.RefKind is not (RefKind.Ref or RefKind.Out) && !(isInterlocked && arg.Parameter?.Ordinal == 0))
                continue;
            if (TryResolveWriteTarget(arg.Value, aliases, refTargets, out var arrName, out var arrIndices))
            {
                AddAccess(writes, arrName, line, arrIndices);
                AddAccess(reads, arrName, line, arrIndices);
            }
        }
    }

    private static bool TryResolveWriteTarget(
        IOperation target,
        Dictionary<string, string> aliases,
        Dictionary<string, (string ArrayName, List<string> Indices)> refTargets,
        out string targetName,
        out List<string> indices)
    {
        while (target is IConversionOperation conv)
            target = conv.Operand;
        if (target is ILocalReferenceOperation local && refTargets.TryGetValue(local.Local.Name, out var mapped))
        {
            targetName = ResolveAlias(mapped.ArrayName, aliases);
            indices = mapped.Indices;
            return true;
        }
        return TryGetIndexedAccess(target, aliases, out targetName, out indices);
    }

    private bool TryCheckMutatingCallConflict(
        IInvocationOperation invocation,
        Dictionary<string, string> aliases,
        out string arrayName,
        out int line)
    {
        var callLine = invocation.Syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        if (context.Methods.TryGetValue(invocation.TargetMethod, out var callee))
        {
            if (callee.WritesAnyStatic)
            {
                arrayName = invocation.TargetMethod.Name;
                line = callLine;
                return true;
            }
            for (var i = 0; i < invocation.Arguments.Length; i++)
            {
                var ordinal = invocation.Arguments[i].Parameter?.Ordinal ?? i;
                if (!callee.WrittenParamIndices.Contains(ordinal))
                    continue;
                if (TryExtractBaseName(invocation.Arguments[i].Value, out var raw))
                {
                    arrayName = ResolveAlias(raw, aliases);
                    line = callLine;
                    return true;
                }
            }
        }
        arrayName = string.Empty;
        line = 0;
        return false;
    }

    private static void AddAccess(
        Dictionary<string, List<(int Line, List<string> Indices)>> map,
        string name,
        int line,
        List<string> indices)
    {
        if (!map.TryGetValue(name, out var list))
        {
            list = [];
            map[name] = list;
        }
        list.Add((line, indices));
    }

    private bool TryFindUnclearDependency(List<IOperation> ops, Dictionary<string, string> aliases, string loopVar, out string reason)
    {
        foreach (ref readonly var node in CollectionsMarshal.AsSpan(ops))
        {
            if (TryDescribeUnclearNode(node, aliases, loopVar, out reason))
                return true;
        }
        reason = string.Empty;
        return false;
    }

    private bool TryDescribeUnclearNode(
        IOperation node,
        Dictionary<string, string> aliases,
        string loopVar,
        out string reason)
    {
        if (node is IBranchOperation { BranchKind: BranchKind.Break } && node.Syntax is BreakStatementSyntax)
        {
            reason = "a 'break' statement stops later steps from running";
            return true;
        }
        if (node is IReturnOperation)
        {
            reason = "a 'return' statement can stop later steps from running";
            return true;
        }
        if (node is IAddressOfOperation || node.Type is IPointerTypeSymbol)
        {
            reason = "pointers or ref addresses may alias between steps";
            return true;
        }
        if (node is IVariableDeclaratorOperation { Symbol.RefKind: not RefKind.None })
        {
            reason = "a ref local may alias shared storage between steps";
            return true;
        }
        if ((node is ISimpleAssignmentOperation a && TryGetIndexedAccess(a.Target, aliases, out var targetName, out var indices) ||
             node is ICompoundAssignmentOperation c && TryGetIndexedAccess(c.Target, aliases, out targetName, out indices) ||
             node is IIncrementOrDecrementOperation inc && TryGetIndexedAccess(inc.Target, aliases, out targetName, out indices)) &&
            !IsPureLoopVarIndex(indices, loopVar))
        {
            reason = $"two steps may write the same place in '{targetName}'";
            return true;
        }
        if (node is IInvocationOperation invocation && IsPotentiallySideEffectingCall(invocation))
        {
            reason = $"calling '{invocation.TargetMethod.Name}' may write shared data";
            return true;
        }
        reason = string.Empty;
        return false;
    }

    private bool IsPotentiallySideEffectingCall(IInvocationOperation invocation)
    {
        if (MarkedContext.IsExactMathMethod(invocation.TargetMethod))
            return false;
        if (invocation.TargetMethod.ContainingType?.SpecialType is SpecialType.System_Double or SpecialType.System_Single)
            return false;
        if (context.Methods.TryGetValue(invocation.TargetMethod, out var callee))
            return callee.WritesAnyStatic || callee.WrittenParamIndices.Count > 0;
        return invocation.Arguments.Any(static a => a.Parameter?.RefKind is RefKind.Ref or RefKind.Out) ||
               invocation.TargetMethod.ContainingType?.SpecialType == SpecialType.System_Array &&
               invocation.TargetMethod.Name is "Fill" or "Clear";
    }

    private static bool TryGetIndexedAccess(
        IOperation node,
        Dictionary<string, string> aliases,
        out string targetName,
        out List<string> indices)
    {
        if (node is IArrayElementReferenceOperation arrayElem)
        {
            targetName = ResolveAlias(arrayElem.ArrayReference.Syntax.ToString().Trim(), aliases);
            indices = arrayElem.Indices.Select(static i => i.Syntax.ToString().Trim()).ToList();
            return true;
        }
        if (node is IPropertyReferenceOperation { Property.IsIndexer: true, Instance: { } instance } propIndexer)
        {
            targetName = ResolveAlias(instance.Syntax.ToString().Trim(), aliases);
            indices = propIndexer.Arguments.Select(static a => a.Value.Syntax.ToString().Trim()).ToList();
            return true;
        }
        targetName = string.Empty;
        indices = [];
        return false;
    }

    private static bool IsPureLoopVarIndex(List<string> indices, string loopVar) =>
        indices.Count == 1 && string.Equals(indices[0], loopVar, StringComparison.Ordinal);
}
