using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

/// <summary>
/// Classifies loops in marked methods and emits CS2CUDA052 (not proven independent),
/// CS2CUDA053 (loop-carried dependency), and CS2CUDA054 (CudaLoopOrder.Any on a carried dependency).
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
        if (TryFindCarriedScalarDependency(bodyOp, declaredInside, variableName, out var carriedVar, out var carriedLine))
            return new MarkedLoopVerdict(syntax, variableName, MarkedLoopVerdictKind.LoopCarriedDependency, carriedVar, carriedLine > 0 ? carriedLine : line, attributeOrder);
        if (TryFindCarriedIndexedDependency(method.Model, bodyOp, variableName, out var carriedArray, out var arrayLine))
            return new MarkedLoopVerdict(syntax, variableName, MarkedLoopVerdictKind.LoopCarriedDependency, carriedArray, arrayLine > 0 ? arrayLine : line, attributeOrder);
        if (TryFindUnclearDependency(bodyOp, variableName, out var reason))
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

    private static bool TryFindCarriedIndexedDependency(
        SemanticModel model,
        IOperation body,
        string loopVar,
        out string arrayName,
        out int line)
    {
        var writtenArrays = new Dictionary<string, (int Line, List<string> Indices)>(StringComparer.Ordinal);
        foreach (var node in body.DescendantsAndSelf())
        {
            if (node is ISimpleAssignmentOperation assignment &&
                TryGetIndexedAccess(assignment.Target, out var targetName, out var targetIndices))
            {
                writtenArrays[targetName] = (assignment.Syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1, targetIndices);
            }
            else if (node is ICompoundAssignmentOperation compound &&
                     TryGetIndexedAccess(compound.Target, out var compName, out var compIndices))
            {
                writtenArrays[compName] = (compound.Syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1, compIndices);
            }
        }

        _ = model;
        foreach (var node in body.DescendantsAndSelf())
        {
            if (IsDirectAssignmentTarget(node))
                continue;
            if (TryGetIndexedAccess(node, out var readName, out var readIndices) &&
                writtenArrays.TryGetValue(readName, out var writtenInfo))
            {
                if (IsShiftedIndex(writtenInfo.Indices, readIndices, loopVar))
                {
                    arrayName = readName;
                    line = writtenInfo.Line;
                    return true;
                }
            }
        }

        arrayName = string.Empty;
        line = 0;
        return false;
    }

    private static bool IsShiftedIndex(List<string> writeIndices, List<string> readIndices, string loopVar)
    {
        if (writeIndices.Count != readIndices.Count)
            return false;
        for (var i = 0; i < writeIndices.Count; i++)
        {
            var writeIdx = writeIndices[i].Replace(" ", string.Empty, StringComparison.Ordinal);
            var readIdx = readIndices[i].Replace(" ", string.Empty, StringComparison.Ordinal);
            if (!string.Equals(writeIdx, readIdx, StringComparison.Ordinal) &&
                (readIdx.Contains(loopVar + "-", StringComparison.Ordinal) ||
                 readIdx.Contains(loopVar + "+", StringComparison.Ordinal) ||
                 writeIdx.Contains(loopVar + "-", StringComparison.Ordinal) ||
                 writeIdx.Contains(loopVar + "+", StringComparison.Ordinal)))
            {
                return true;
            }
        }
        return false;
    }

    private bool TryFindUnclearDependency(IOperation body, string loopVar, out string reason)
    {
        var writtenArrays = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        foreach (var node in body.DescendantsAndSelf())
        {
            if (TryDescribeUnclearNode(node, loopVar, writtenArrays, out reason))
                return true;
        }
        return HasMismatchedArrayReadWrite(body, writtenArrays, out reason);
    }

    private bool TryDescribeUnclearNode(
        IOperation node,
        string loopVar,
        Dictionary<string, List<string>> writtenArrays,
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
        if (node is ISimpleAssignmentOperation assignment &&
            TryGetIndexedAccess(assignment.Target, out var targetName, out var indices))
        {
            if (!IndicesMatchSimpleVariable(indices, loopVar))
            {
                reason = $"two steps may write the same place in '{targetName}'";
                return true;
            }
            writtenArrays[targetName] = indices;
        }
        else if (node is ICompoundAssignmentOperation compound &&
                 TryGetIndexedAccess(compound.Target, out var compName, out var compIndices))
        {
            if (!IndicesMatchSimpleVariable(compIndices, loopVar))
            {
                reason = $"two steps may write the same place in '{compName}'";
                return true;
            }
            writtenArrays[compName] = compIndices;
        }
        else if (node is IInvocationOperation invocation &&
                 invocation.TargetMethod.ContainingType?.ToDisplayString() is not ("System.Math" or "System.MathF" or "System.Double" or "System.Single") &&
                 (context.Statics.Values.Any(static s => s.Kind == MarkedStaticKind.WrittenParameter) ||
                  invocation.Arguments.Any(static a => a.Parameter?.RefKind is RefKind.Ref or RefKind.Out)))
        {
            reason = $"calling '{invocation.TargetMethod.Name}' may write shared data";
            return true;
        }
        reason = string.Empty;
        return false;
    }

    private static bool HasMismatchedArrayReadWrite(
        IOperation body,
        Dictionary<string, List<string>> writtenArrays,
        out string reason)
    {
        foreach (var node in body.DescendantsAndSelf())
        {
            if (IsDirectAssignmentTarget(node))
                continue;
            if (TryGetIndexedAccess(node, out var readName, out var readIndices) &&
                writtenArrays.TryGetValue(readName, out var writeIndices) &&
                !IndicesAreEqual(readIndices, writeIndices))
            {
                reason = $"one step reads '{readName}' at a different index than another step writes";
                return true;
            }
        }
        reason = string.Empty;
        return false;
    }

    private static bool TryGetIndexedAccess(IOperation node, out string targetName, out List<string> indices)
    {
        if (node is IArrayElementReferenceOperation arrayElem)
        {
            targetName = arrayElem.ArrayReference.Syntax.ToString().Trim();
            indices = arrayElem.Indices.Select(static i => i.Syntax.ToString().Trim()).ToList();
            return true;
        }
        if (node is IPropertyReferenceOperation { Property.IsIndexer: true, Instance: { } instance } propIndexer)
        {
            targetName = instance.Syntax.ToString().Trim();
            indices = propIndexer.Arguments.Select(static a => a.Value.Syntax.ToString().Trim()).ToList();
            return true;
        }
        targetName = string.Empty;
        indices = [];
        return false;
    }

    private static bool IndicesMatchSimpleVariable(List<string> indices, string loopVar) =>
        indices.Any(idx => string.Equals(idx, loopVar, StringComparison.Ordinal));

    private static bool IndicesAreEqual(List<string> left, List<string> right)
    {
        if (left.Count != right.Count)
            return false;
        for (var i = 0; i < left.Count; i++)
        {
            if (!string.Equals(left[i], right[i], StringComparison.Ordinal))
                return false;
        }
        return true;
    }
}
