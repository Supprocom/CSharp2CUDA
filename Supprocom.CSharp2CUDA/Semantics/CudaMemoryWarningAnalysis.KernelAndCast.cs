using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaMemoryWarningAnalysis
{
    private void CollectThreadVaryingLocals(IOperation root, FunctionState state)
    {
        bool changed;
        do
        {
            changed = false;
            foreach (var node in root.DescendantsAndSelf())
            {
                switch (node)
                {
                    case IVariableDeclaratorOperation declarator when declarator.Initializer is { Value: { } init }:
                        if (IsThreadVarying(init, state) && state.ThreadVaryingLocals.Add(declarator.Symbol))
                            changed = true;
                        break;
                    case IAssignmentOperation assignment when UnwrapExpression(assignment.Target) is ILocalReferenceOperation target:
                        if (IsThreadVarying(assignment.Value, state) && state.ThreadVaryingLocals.Add(target.Local))
                            changed = true;
                        break;
                    case ICompoundAssignmentOperation compound when UnwrapExpression(compound.Target) is ILocalReferenceOperation target:
                        if (IsThreadVarying(compound.Value, state) && state.ThreadVaryingLocals.Add(target.Local))
                            changed = true;
                        break;
                }
            }
        }
        while (changed);
    }

    private void CheckRaceOnRawPointerWrite(IOperation pointerArg, FunctionState state)
    {
        if (state.Function.Kind != CudaFunctionKind.Global || state.IsThreadGuarded)
            return;
        if (!IsGlobalPointerSource(pointerArg, state) && !IsSharedSource(pointerArg, state))
            return;
        if (IsThreadVarying(pointerArg, state))
            return;
        if (!state.ReportedRaces.Add(pointerArg.Syntax.Span))
            return;
        var targetText = pointerArg.Syntax.ToString().Trim();
        var suggestion = BuildRaceSuggestion(pointerArg, state);
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.KernelDataRace,
            pointerArg.Syntax.GetLocation(),
            targetText,
            suggestion));
    }

    private void CheckRaceOnWrite(IOperation target, FunctionState state)
    {
        if (state.Function.Kind != CudaFunctionKind.Global || state.IsThreadGuarded)
            return;
        if (!IsGlobalOrSharedWriteTarget(target, state))
            return;
        if (IsAddressThreadVarying(target, state))
            return;
        if (!state.ReportedRaces.Add(target.Syntax.Span))
            return;

        var targetText = target.Syntax.ToString().Trim();
        var suggestion = BuildRaceSuggestion(target, state);
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.KernelDataRace,
            target.Syntax.GetLocation(),
            targetText,
            suggestion));
    }

    private static bool IsGlobalOrSharedWriteTarget(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (unwrapped is ILocalReferenceOperation localRef)
            return state.SharedLocals.Contains(localRef.Local) || state.SharedViewLocals.Contains(localRef.Local);
        if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
            unwrapped.Syntax is ElementAccessExpressionSyntax element &&
            state.Function.Model.GetOperation(element.Expression) is { } baseOp)
        {
            return IsGlobalPointerSource(baseOp, state) || IsSharedSource(baseOp, state);
        }
        if (unwrapped is IArrayElementReferenceOperation arrayElement)
            return IsGlobalPointerSource(arrayElement.ArrayReference, state) || IsSharedSource(arrayElement.ArrayReference, state);
        if (unwrapped is IImplicitIndexerReferenceOperation { Instance: { } indexerInstance })
            return IsGlobalPointerSource(indexerInstance, state) || IsSharedSource(indexerInstance, state);
        if (unwrapped is IPropertyReferenceOperation { Property.IsIndexer: true, Instance: { } propBase })
            return IsGlobalPointerSource(propBase, state) || IsSharedSource(propBase, state);
        if (CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
            unwrapped.Syntax is PrefixUnaryExpressionSyntax prefix &&
            state.Function.Model.GetOperation(prefix.Operand) is { } operand)
        {
            return IsGlobalPointerSource(operand, state) || IsSharedSource(operand, state);
        }
        if (unwrapped is IFieldReferenceOperation { Instance: { } instance } field &&
            CudaStorageAnalysis.IsPointerMember(field))
        {
            return IsGlobalPointerSource(instance, state) || IsSharedSource(instance, state);
        }
        if (TryGetEmulationSharedInfo(unwrapped, out _, out _))
            return true;
        return false;
    }

    private static bool IsGlobalPointerSource(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        return unwrapped switch
        {
            IParameterReferenceOperation parameter =>
                parameter.Parameter.Type is IPointerTypeSymbol ||
                IsViewOrSpanType(parameter.Parameter.Type),
            ILocalReferenceOperation localRef => state.GlobalLocals.Contains(localRef.Local),
            IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary =>
                IsGlobalPointerSource(binary.LeftOperand, state) || IsGlobalPointerSource(binary.RightOperand, state),
            IFieldReferenceOperation { Instance: { } instance } field when !CudaStorageAnalysis.IsPointerMember(field) =>
                IsGlobalPointerSource(instance, state),
            IObjectCreationOperation creation when creation.Arguments.Length >= 1 && IsViewOrSpanType(creation.Type) =>
                IsGlobalPointerSource(creation.Arguments[0].Value, state),
            _ => false
        };
    }

    private static bool IsSharedSource(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        return unwrapped switch
        {
            ILocalReferenceOperation localRef =>
                state.SharedLocals.Contains(localRef.Local) || state.SharedViewLocals.Contains(localRef.Local),
            IInvocationOperation invocation => TryGetEmulationSharedInfo(invocation, out _, out _),
            IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary =>
                IsSharedSource(binary.LeftOperand, state) || IsSharedSource(binary.RightOperand, state),
            _ => false
        };
    }

    private bool IsAddressThreadVarying(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
            unwrapped.Syntax is ElementAccessExpressionSyntax element &&
            state.Function.Model.GetOperation(element.Expression) is { } baseOp &&
            element.ArgumentList.Arguments.Count == 1 &&
            state.Function.Model.GetOperation(element.ArgumentList.Arguments[0].Expression) is { } idxOp)
        {
            return IsThreadVarying(baseOp, state) || IsThreadVarying(idxOp, state);
        }
        if (unwrapped is IArrayElementReferenceOperation arrayElement)
            return IsThreadVarying(arrayElement.ArrayReference, state) ||
                arrayElement.Indices.Any(index => IsThreadVarying(index, state));
        if (unwrapped is IImplicitIndexerReferenceOperation indexer)
            return (indexer.Instance is not null && IsThreadVarying(indexer.Instance, state)) ||
                IsThreadVarying(indexer.Argument, state);
        if (unwrapped is IPropertyReferenceOperation { Property.IsIndexer: true } propIndexer)
            return (propIndexer.Instance is not null && IsThreadVarying(propIndexer.Instance, state)) ||
                propIndexer.Arguments.Any(argument => IsThreadVarying(argument.Value, state));
        if (CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
            unwrapped.Syntax is PrefixUnaryExpressionSyntax prefix &&
            state.Function.Model.GetOperation(prefix.Operand) is { } operand)
        {
            return IsThreadVarying(operand, state);
        }
        if (unwrapped is IFieldReferenceOperation { Instance: { } instance })
            return IsThreadVarying(instance, state);
        return false;
    }

    private bool IsThreadVarying(IOperation operation, FunctionState state)
    {
        foreach (var node in operation.DescendantsAndSelf())
        {
            switch (node)
            {
                case IPropertyReferenceOperation property
                    when plan.IsThreadCoordinateMember(property.Property, property.Instance):
                    return true;
                case IFieldReferenceOperation field
                    when field.Instance is IPropertyReferenceOperation parent &&
                         plan.IsThreadCoordinateProperty(parent.Property):
                    return true;
                case ILocalReferenceOperation localRef
                    when state.ThreadVaryingLocals.Contains(localRef.Local):
                    return true;
                case IInvocationOperation invocation
                    when CudaEmulationMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var emulation) &&
                         emulation.Name is "__lane_id" or "__warp_id":
                    return true;
            }
        }
        return false;
    }

    private bool IsSingleThreadGuard(IOperation condition, FunctionState state)
    {
        var unwrapped = UnwrapExpression(condition);
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.ConditionalAnd } andOp)
            return IsSingleThreadGuard(andOp.LeftOperand, state) || IsSingleThreadGuard(andOp.RightOperand, state);
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.Equals } eq)
        {
            return (IsThreadVarying(eq.LeftOperand, state) && TryGetConstantInt(eq.RightOperand, out _)) ||
                (IsThreadVarying(eq.RightOperand, state) && TryGetConstantInt(eq.LeftOperand, out _));
        }
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.LessThan } lt)
            return IsThreadVarying(lt.LeftOperand, state) && TryGetConstantInt(lt.RightOperand, out var bound) && bound == 1;
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.LessThanOrEqual } le)
            return IsThreadVarying(le.LeftOperand, state) && TryGetConstantInt(le.RightOperand, out var bound) && bound == 0;
        return false;
    }

    private bool IsSingleThreadDisqualifyingGuard(IOperation condition, FunctionState state)
    {
        var unwrapped = UnwrapExpression(condition);
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.ConditionalOr } orOp)
            return IsSingleThreadDisqualifyingGuard(orOp.LeftOperand, state) || IsSingleThreadDisqualifyingGuard(orOp.RightOperand, state);
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.NotEquals } ne)
        {
            return (IsThreadVarying(ne.LeftOperand, state) && TryGetConstantInt(ne.RightOperand, out _)) ||
                (IsThreadVarying(ne.RightOperand, state) && TryGetConstantInt(ne.LeftOperand, out _));
        }
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.GreaterThan } gt)
            return IsThreadVarying(gt.LeftOperand, state) && TryGetConstantInt(gt.RightOperand, out var bound) && bound == 0;
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.GreaterThanOrEqual } ge)
            return IsThreadVarying(ge.LeftOperand, state) && TryGetConstantInt(ge.RightOperand, out var bound) && bound == 1;
        if (unwrapped is IUnaryOperation { OperatorKind: UnaryOperatorKind.Not } notOp)
            return IsSingleThreadGuard(notOp.Operand, state);
        return false;
    }

    private static bool HasOnlySingleValueClauses(ISwitchCaseOperation section) =>
        section.Clauses.Length > 0 &&
        section.Clauses.All(static clause => clause is ISingleValueCaseClauseOperation);

    private static string BuildRaceSuggestion(IOperation target, FunctionState state)
    {
        var indexExpression = UsesEmulationSyntax(state.Function.Syntax.Node)
            ? "CudaCalls.threadIdx.x"
            : "Cuda.ThreadIdx.X";
        if (target.Syntax is ElementAccessExpressionSyntax element)
            return $"{element.Expression}[{indexExpression}]";
        if (target.Syntax is PrefixUnaryExpressionSyntax prefix && prefix.IsKind(SyntaxKind.PointerIndirectionExpression))
            return $"{prefix.Operand}[{indexExpression}]";
        return $"a per-thread element using {indexExpression}";
    }

    private static bool UsesEmulationSyntax(SyntaxNode node) =>
        node.DescendantTokens().Any(static token =>
            string.Equals(token.ValueText, "CudaCalls", StringComparison.Ordinal));

    private void CheckMisalignedCast(IOperation operation, FunctionState state)
    {
        if (operation is not IConversionOperation { Type: IPointerTypeSymbol targetPointer } conversion)
            return;
        if (conversion.IsImplicit)
            return;
        if (!plan.TryGetTypeLayout(targetPointer.PointedAtType, out _, out var targetAlign) || targetAlign <= 1)
            return;
        if (ResolvePointerAlignment(conversion.Operand, state) is not { } info)
            return;
        var remainder = ((info.Offset % targetAlign) + targetAlign) % targetAlign;
        if (remainder == 0)
            return;
        if (!state.ReportedMisaligned.Add(conversion.Syntax.Span))
            return;

        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.MisalignedPointerCast,
            conversion.Syntax.GetLocation(),
            conversion.Operand.Syntax.ToString().Trim(),
            targetPointer.ToDisplayString(SymbolDisplayFormat.MinimallyQualifiedFormat),
            targetAlign,
            info.Offset,
            info.BaseAlignment));
    }

    private AlignmentInfo? ResolvePointerAlignment(IOperation operation, FunctionState state)
    {
        switch (operation)
        {
            case IParenthesizedOperation parenthesized:
                return ResolvePointerAlignment(parenthesized.Operand, state);
            case IConversionOperation { Type: IPointerTypeSymbol } cast:
                return ResolvePointerAlignment(cast.Operand, state);
            case IConversionOperation { Operand.Type: IPointerTypeSymbol } toInt:
                return ResolvePointerAlignment(toInt.Operand, state);
            case ILocalReferenceOperation localRef:
                if (state.Alignments.TryGetValue(localRef.Local, out var existing))
                    return existing;
                if (localRef.Local.Type is IPointerTypeSymbol localPtr &&
                    plan.TryGetTypeLayout(localPtr.PointedAtType, out _, out var localAlign))
                {
                    return new AlignmentInfo(localAlign, 0);
                }
                return null;
            case IParameterReferenceOperation paramRef
                when paramRef.Parameter.Type is IPointerTypeSymbol paramPtr &&
                     plan.TryGetTypeLayout(paramPtr.PointedAtType, out _, out var paramAlign):
                return new AlignmentInfo(paramAlign, 0);
            case IAddressOfOperation address:
                return ResolveAddressAlignment(address.Reference, state);
            case IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary:
                return ResolveBinaryAlignment(binary, state);
            default:
                return null;
        }
    }

    private AlignmentInfo? ResolveAddressAlignment(IOperation reference, FunctionState state)
    {
        if (CudaStorageAnalysis.IsPointerElement(reference) &&
            reference.Syntax is ElementAccessExpressionSyntax { ArgumentList.Arguments.Count: 1 } element &&
            state.Function.Model.GetOperation(element.Expression) is { } baseOp &&
            state.Function.Model.GetOperation(element.ArgumentList.Arguments[0].Expression) is { } idxOp &&
            baseOp.Type is IPointerTypeSymbol basePtr &&
            plan.TryGetTypeLayout(basePtr.PointedAtType, out var elemSize, out _) &&
            TryGetConstantInt(idxOp, out var index) &&
            ResolvePointerAlignment(baseOp, state) is { } baseInfo)
        {
            return baseInfo with { Offset = baseInfo.Offset + (index * elemSize) };
        }
        return null;
    }

    private AlignmentInfo? ResolveBinaryAlignment(IBinaryOperation binary, FunctionState state)
    {
        if (ResolvePointerAlignment(binary.LeftOperand, state) is { } leftInfo &&
            TryGetConstantInt(binary.RightOperand, out var rightOffset))
        {
            var scale = GetPointerStride(binary.LeftOperand);
            var delta = (binary.OperatorKind == BinaryOperatorKind.Subtract ? -rightOffset : rightOffset) * scale;
            return leftInfo with { Offset = leftInfo.Offset + delta };
        }
        if (binary.OperatorKind == BinaryOperatorKind.Add &&
            ResolvePointerAlignment(binary.RightOperand, state) is { } rightInfo &&
            TryGetConstantInt(binary.LeftOperand, out var leftOffset))
        {
            var scale = GetPointerStride(binary.RightOperand);
            return rightInfo with { Offset = rightInfo.Offset + (leftOffset * scale) };
        }
        return null;
    }

    private int GetPointerStride(IOperation operand)
    {
        while (operand is IParenthesizedOperation parenthesized)
            operand = parenthesized.Operand;
        if (operand.Type is IPointerTypeSymbol pointer &&
            plan.TryGetTypeLayout(pointer.PointedAtType, out var size, out _))
        {
            return size;
        }
        return 1;
    }

    private static bool IsViewOrSpanType(ITypeSymbol? type) =>
        type is INamedTypeSymbol named && named.Name is "Span" or "ReadOnlySpan";
}
