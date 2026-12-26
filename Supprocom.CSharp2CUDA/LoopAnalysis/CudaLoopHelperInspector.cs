using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;
using RoslynCompilation = Microsoft.CodeAnalysis.Compilation;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>
/// Inspects same-compilation helper method bodies (bounded depth, cycle-safe) to distinguish pure read-only helpers
/// (such as <c>OpenSimplexNoise.Evaluate</c>) from unanalyzed or caller-state-mutating calls.
/// </summary>
internal static class CudaLoopHelperInspector
{
    private const int MaxDepth = 4;

    public static CudaCallAccess InspectCall(
        IInvocationOperation invocation,
        RoslynCompilation compilation,
        IMethodSymbol caller)
    {
        var method = invocation.TargetMethod;
        var line = CudaLoopBodyCollector.GetLine(invocation);
        var argSymbols = invocation.Arguments
            .Select(static a => CudaLoopIndexAnalysis.TryGetRootSymbol(a.Value))
            .Where(static s => s is not null)
            .Cast<ISymbol>()
            .ToImmutableArray();

        if (method.IsVirtual || method.IsAbstract || method.MethodKind == MethodKind.DelegateInvoke)
            return Unanalyzed(method, line, argSymbols);

        if (method.DeclaringSyntaxReferences.Length == 0)
            return Unanalyzed(method, line, argSymbols);

        var visited = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default) { caller };
        if (!TryAnalyzeHelper(method, compilation, visited, 0, out var mayThrow, out var writtenParamIndices, out var writesGlobalState))
            return Unanalyzed(method, line, argSymbols);

        var writtenSymbols = ImmutableArray.CreateBuilder<ISymbol>();
        foreach (var index in writtenParamIndices)
        {
            if (index >= 0 && index < invocation.Arguments.Length &&
                CudaLoopIndexAnalysis.TryGetRootSymbol(invocation.Arguments[index].Value) is { } sym)
            {
                writtenSymbols.Add(sym);
            }
        }

        var mayWriteCallerState = writesGlobalState || writtenParamIndices.Count > 0;
        return new CudaCallAccess(
            method,
            FormatMethodName(method),
            line,
            IsAnalyzedPure: !mayWriteCallerState,
            MayThrow: mayThrow,
            MayWriteCallerVisibleState: mayWriteCallerState,
            writtenSymbols.ToImmutable(),
            argSymbols);
    }

    private static CudaCallAccess Unanalyzed(IMethodSymbol method, int line, ImmutableArray<ISymbol> args) =>
        new(
            method,
            FormatMethodName(method),
            line,
            IsAnalyzedPure: false,
            MayThrow: true,
            MayWriteCallerVisibleState: true,
            args,
            args);

    private static bool TryAnalyzeHelper(
        IMethodSymbol method,
        RoslynCompilation compilation,
        HashSet<IMethodSymbol> visited,
        int depth,
        out bool mayThrow,
        out HashSet<int> writtenParamIndices,
        out bool writesGlobalState)
    {
        mayThrow = false;
        writtenParamIndices = [];
        writesGlobalState = false;

        if (depth >= MaxDepth || !visited.Add(method))
            return false;

        var syntax = method.DeclaringSyntaxReferences[0].GetSyntax();
        if (!compilation.SyntaxTrees.Contains(syntax.SyntaxTree))
            return false;

        var model = compilation.GetSemanticModel(syntax.SyntaxTree);
        var op = model.GetOperation(syntax);
        var body = op switch
        {
            IMethodBodyOperation methodBody => (IOperation?)methodBody.BlockBody ?? methodBody.ExpressionBody,
            ILocalFunctionOperation localFn => localFn.Body,
            _ => op
        };
        if (body is null)
            return false;

        foreach (var node in body.DescendantsAndSelf())
        {
            if (node is IThrowOperation or IArrayElementReferenceOperation or IBinaryOperation { OperatorKind: BinaryOperatorKind.Divide or BinaryOperatorKind.Remainder })
                mayThrow = true;

            if (node is ISimpleAssignmentOperation assign)
                CheckHelperWrite(assign.Target, method, writtenParamIndices, ref writesGlobalState);
            else if (node is ICompoundAssignmentOperation compound)
                CheckHelperWrite(compound.Target, method, writtenParamIndices, ref writesGlobalState);
            else if (node is IIncrementOrDecrementOperation incDec)
                CheckHelperWrite(incDec.Target, method, writtenParamIndices, ref writesGlobalState);
            else if (node is IInvocationOperation nested && !CudaLoopBodyCollector.IsKnownPureMethod(nested.TargetMethod))
            {
                if (!TryAnalyzeHelper(nested.TargetMethod, compilation, visited, depth + 1, out var nestedThrows, out var nestedParams, out var nestedGlobal))
                    return false;
                mayThrow |= nestedThrows;
                writesGlobalState |= nestedGlobal;
                if (nestedParams.Count > 0)
                    writesGlobalState = true;
            }
        }

        return true;
    }

    private static void CheckHelperWrite(
        IOperation target,
        IMethodSymbol method,
        HashSet<int> writtenParamIndices,
        ref bool writesGlobalState)
    {
        switch (target)
        {
            case IFieldReferenceOperation:
                writesGlobalState = true;
                break;
            case IArrayElementReferenceOperation arr:
                RecordParamWrite(arr.ArrayReference, method, writtenParamIndices);
                break;
            case IPropertyReferenceOperation prop when prop.Property.IsIndexer:
                RecordParamWrite(prop.Instance, method, writtenParamIndices);
                break;
            case IParameterReferenceOperation param when param.Parameter.RefKind is RefKind.Ref or RefKind.Out:
                RecordParamWrite(param, method, writtenParamIndices);
                break;
        }
    }

    private static void RecordParamWrite(IOperation? rootOp, IMethodSymbol method, HashSet<int> writtenParamIndices)
    {
        if (CudaLoopIndexAnalysis.TryGetRootSymbol(rootOp) is not IParameterSymbol param)
            return;

        for (var i = 0; i < method.Parameters.Length; i++)
        {
            if (SymbolEqualityComparer.Default.Equals(method.Parameters[i], param))
            {
                writtenParamIndices.Add(i);
                return;
            }
        }
    }

    private static string FormatMethodName(IMethodSymbol method) =>
        method.ContainingType is null
            ? method.Name
            : $"{method.ContainingType.Name}.{method.Name}";
}
