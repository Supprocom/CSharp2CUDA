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
        var aliases = BuildAliasMap(bodyOp);
        if (TryFindCarriedScalarDependency(bodyOp, declaredInside, variableName, out var carriedVar, out var carriedLine))
            return new MarkedLoopVerdict(syntax, variableName, MarkedLoopVerdictKind.LoopCarriedDependency, carriedVar, carriedLine > 0 ? carriedLine : line, attributeOrder);
        if (TryFindCarriedIndexedOrAliasedDependency(method, bodyOp, aliases, variableName, out var carriedArray, out var arrayLine))
            return new MarkedLoopVerdict(syntax, variableName, MarkedLoopVerdictKind.LoopCarriedDependency, carriedArray, arrayLine > 0 ? arrayLine : line, attributeOrder);
        if (TryFindUnclearForHeader(syntax, bodyOp, declaredInside, variableName, out var headerReason))
            return UnclearVerdict(syntax, variableName, headerReason, line, attributeOrder);
        if (TryFindUnclearDependency(bodyOp, aliases, variableName, out var reason))
            return UnclearVerdict(syntax, variableName, reason, line, attributeOrder);
        return new MarkedLoopVerdict(syntax, variableName, MarkedLoopVerdictKind.ProvenIndependent, string.Empty, line, attributeOrder);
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

    private static Dictionary<string, string> BuildAliasMap(IOperation body)
    {
        var parent = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var node in body.DescendantsAndSelf())
        {
            if (node is IVariableDeclaratorOperation decl &&
                decl.Initializer?.Value is { } init &&
                TryExtractBaseName(init, out var target))
            {
                parent[decl.Symbol.Name] = target;
            }
            else if (node is ISimpleAssignmentOperation assign &&
                     TryExtractBaseName(assign.Target, out var lhs) &&
                     TryExtractBaseName(assign.Value, out var rhs) &&
                     !string.Equals(lhs, rhs, StringComparison.Ordinal))
            {
                parent[lhs] = rhs;
            }
        }
        return parent;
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
        HashSet<ISymbol> declaredInside,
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
        _ = declaredInside;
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
        IOperation body,
        HashSet<ISymbol> declaredInside,
        string loopVar,
        out string variableName,
        out int line)
    {
        var written = new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default);
        var read = new HashSet<ISymbol>(SymbolEqualityComparer.Default);

        foreach (var node in body.DescendantsAndSelf())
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
                case ILocalReferenceOperation localRef when !IsDirectAssignmentTarget(localRef):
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

    private bool TryFindCarriedIndexedOrAliasedDependency(
        MarkedMethodPlan method,
        IOperation body,
        Dictionary<string, string> aliases,
        string loopVar,
        out string arrayName,
        out int line)
    {
        var writes = new Dictionary<string, List<(int Line, List<string> Indices)>>(StringComparer.Ordinal);
        var reads = new Dictionary<string, List<(int Line, List<string> Indices)>>(StringComparer.Ordinal);
        CollectIndexedAccesses(body, aliases, writes, reads);

        foreach (var node in body.DescendantsAndSelf().OfType<IInvocationOperation>())
        {
            if (TryCheckMutatingCallConflict(node, aliases, writes, reads, out arrayName, out line))
                return true;
        }

        foreach (var (rootArray, writeList) in writes)
        {
            if (!reads.TryGetValue(rootArray, out var readList))
                continue;
            var allWritesSimple = writeList.All(w => IsPureLoopVarIndex(w.Indices, loopVar));
            var allReadsSimple = readList.All(r => IsPureLoopVarIndex(r.Indices, loopVar));
            if (!allWritesSimple || !allReadsSimple)
            {
                arrayName = rootArray;
                line = writeList[0].Line;
                return true;
            }
        }
        _ = method;
        arrayName = string.Empty;
        line = 0;
        return false;
    }

    private static void CollectIndexedAccesses(
        IOperation body,
        Dictionary<string, string> aliases,
        Dictionary<string, List<(int Line, List<string> Indices)>> writes,
        Dictionary<string, List<(int Line, List<string> Indices)>> reads)
    {
        foreach (var node in body.DescendantsAndSelf())
        {
            var nodeLine = node.Syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            if (node is ISimpleAssignmentOperation assignment &&
                TryGetIndexedAccess(assignment.Target, aliases, out var targetName, out var targetIndices))
            {
                AddAccess(writes, targetName, nodeLine, targetIndices);
            }
            else if (node is ICompoundAssignmentOperation compound &&
                     TryGetIndexedAccess(compound.Target, aliases, out var compName, out var compIndices))
            {
                AddAccess(writes, compName, nodeLine, compIndices);
                AddAccess(reads, compName, nodeLine, compIndices);
            }
            else if (node is IIncrementOrDecrementOperation inc &&
                     TryGetIndexedAccess(inc.Target, aliases, out var incName, out var incIndices))
            {
                AddAccess(writes, incName, nodeLine, incIndices);
                AddAccess(reads, incName, nodeLine, incIndices);
            }
            else if (!IsDirectAssignmentTarget(node) &&
                     TryGetIndexedAccess(node, aliases, out var readName, out var readIndices))
            {
                AddAccess(reads, readName, nodeLine, readIndices);
            }
        }
    }

    private bool TryCheckMutatingCallConflict(
        IInvocationOperation invocation,
        Dictionary<string, string> aliases,
        Dictionary<string, List<(int Line, List<string> Indices)>> writes,
        Dictionary<string, List<(int Line, List<string> Indices)>> reads,
        out string arrayName,
        out int line)
    {
        if (context.Methods.TryGetValue(invocation.TargetMethod, out var callee))
        {
            for (var i = 0; i < invocation.Arguments.Length; i++)
            {
                var ordinal = invocation.Arguments[i].Parameter?.Ordinal ?? i;
                if (!callee.WrittenParamIndices.Contains(ordinal))
                    continue;
                if (TryExtractBaseName(invocation.Arguments[i].Value, out var raw))
                {
                    var root = ResolveAlias(raw, aliases);
                    var callLine = invocation.Syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
                    AddAccess(writes, root, callLine, ["*"]);
                    if (reads.ContainsKey(root))
                    {
                        arrayName = root;
                        line = callLine;
                        return true;
                    }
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

    private bool TryFindUnclearDependency(IOperation body, Dictionary<string, string> aliases, string loopVar, out string reason)
    {
        foreach (var node in body.DescendantsAndSelf())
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
