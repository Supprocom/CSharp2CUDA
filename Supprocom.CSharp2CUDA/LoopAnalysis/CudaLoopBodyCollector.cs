using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Semantics;
using RoslynCompilation = Microsoft.CodeAnalysis.Compilation;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>
/// Flow-sensitive Roslyn <see cref="IOperation"/> collector for a single loop body.
/// Tracks per-iteration scalar reads-before-writes, array/span/list accesses, calls,
/// <see cref="Random"/> usage, control-flow exits, and potential exception sources.
/// </summary>
internal sealed class CudaLoopBodyCollector
{
    private readonly ILoopOperation _loop;
    private readonly IMethodSymbol _containingMethod;
    private readonly RoslynCompilation _compilation;
    private readonly CudaOriginTracker _originTracker;
    private readonly ISymbol? _inductionVar;
    private readonly CudaLoopHelperInspector.HelperCache? _helperCache;
    private readonly HashSet<ISymbol> _indexScopeVars;
    private readonly CudaLoopBodySummary _summary = new();
    private readonly HashSet<ISymbol> _definitelyWritten = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ILocalSymbol, IOperation> _refLocalTargets;
    private readonly HashSet<ILocalSymbol> _unresolvedRefLocals;
    private int _nestedLoopDepth;
    private int _nestedSwitchDepth;
    private int _conditionDepth;
    private int _nestedFunctionDepth;
    private int _sequenceIndex;

    private CudaLoopBodyCollector(
        ILoopOperation loop,
        IMethodSymbol containingMethod,
        RoslynCompilation compilation,
        CudaOriginTracker originTracker,
        ISymbol? inductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        IReadOnlyCollection<ISymbol> innerInductionVars,
        MethodRefLocals? refLocals,
        CudaLoopHelperInspector.HelperCache? helperCache)
    {
        _loop = loop;
        _containingMethod = containingMethod;
        _compilation = compilation;
        _originTracker = originTracker;
        _inductionVar = inductionVar;
        _helperCache = helperCache;
        _indexScopeVars = new HashSet<ISymbol>(outerInductionVars, SymbolEqualityComparer.Default);
        _indexScopeVars.UnionWith(innerInductionVars);
        var resolvedRefLocals = refLocals ?? CollectMethodRefLocals(FindMethodRoot(loop.Body));
        _refLocalTargets = resolvedRefLocals.Targets;
        _unresolvedRefLocals = resolvedRefLocals.Unresolved;
    }

    public static CudaLoopBodySummary Collect(
        ILoopOperation loop,
        IMethodSymbol containingMethod,
        RoslynCompilation compilation,
        CudaOriginTracker originTracker,
        ISymbol? inductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        IReadOnlyCollection<ISymbol> innerInductionVars) =>
        Collect(
            loop, containingMethod, compilation, originTracker, inductionVar,
            outerInductionVars, innerInductionVars, refLocals: null, helperCache: null);

    internal static CudaLoopBodySummary Collect(
        ILoopOperation loop,
        IMethodSymbol containingMethod,
        RoslynCompilation compilation,
        CudaOriginTracker originTracker,
        ISymbol? inductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        IReadOnlyCollection<ISymbol> innerInductionVars,
        MethodRefLocals? refLocals,
        CudaLoopHelperInspector.HelperCache? helperCache)
    {
        var collector = new CudaLoopBodyCollector(
            loop, containingMethod, compilation, originTracker, inductionVar,
            outerInductionVars, innerInductionVars, refLocals, helperCache);
        collector.PreScanBody(loop.Body);
        collector.VisitStatement(loop.Body);
        return collector._summary;
    }

    public static int GetLine(IOperation operation)
    {
        var syntax = operation.Syntax;
        return syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
    }

    private IReadOnlyCollection<ISymbol> IndexScopeVars => _indexScopeVars;

    private void PreScanBody(IOperation body)
    {
        foreach (var node in body.DescendantsAndSelf())
        {
            switch (node)
            {
                case ILabeledOperation label:
                    _summary.LabelsInLoop.Add(label.Label);
                    break;
                case IVariableDeclaratorOperation decl:
                    _summary.DeclaredInsideLoop.Add(decl.Symbol);
                    break;
                case ISimpleAssignmentOperation assign:
                    RecordMutatedSymbol(assign.Target);
                    break;
                case IDeconstructionAssignmentOperation deconstruct:
                    RecordMutatedSymbol(deconstruct.Target);
                    break;
                case ICompoundAssignmentOperation compound:
                    RecordMutatedSymbol(compound.Target);
                    break;
                case IIncrementOrDecrementOperation incDec:
                    RecordMutatedSymbol(incDec.Target);
                    break;
                case IArgumentOperation { Parameter.RefKind: RefKind.Ref or RefKind.Out } arg:
                    RecordMutatedSymbol(arg.Value);
                    break;
                case IInvocationOperation inv when IsListMutatingCall(inv.TargetMethod):
                    if (CudaLoopIndexAnalysis.TryGetRootSymbol(inv.Instance) is { } listSym)
                    {
                        _summary.MutatedSymbols.Add(listSym);
                        _summary.FirstMutationLine.TryAdd(listSym, GetLine(inv));
                        AddUnique(_summary.ListMutatedTargets, listSym);
                        if (string.Equals(inv.TargetMethod.Name, "Add", StringComparison.Ordinal))
                            AddUnique(_summary.ListAddTargets, listSym);
                    }

                    break;
            }
        }
    }

    private static IOperation FindMethodRoot(IOperation body)
    {
        var current = body;
        while (current.Parent is not null && current.Parent is not IMethodBodyOperation and not IConstructorBodyOperation and not ILocalFunctionOperation)
            current = current.Parent;
        return current;
    }

    internal static MethodRefLocals CollectMethodRefLocals(IOperation root)
    {
        var assignedRefLocals = new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
        var refDeclarators = new List<IVariableDeclaratorOperation>();
        foreach (var node in root.DescendantsAndSelf())
        {
            if (node is ISimpleAssignmentOperation { IsRef: true, Target: ILocalReferenceOperation refTarget })
                assignedRefLocals.Add(refTarget.Local);
            else if (node is IVariableDeclaratorOperation { Symbol.IsRef: true } decl)
                refDeclarators.Add(decl);
        }

        var targets = new Dictionary<ILocalSymbol, IOperation>(SymbolEqualityComparer.Default);
        var unresolved = new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
        foreach (ref readonly var decl in CollectionsMarshal.AsSpan(refDeclarators))
        {
            if (assignedRefLocals.Contains(decl.Symbol) || decl.Initializer?.Value is null)
            {
                unresolved.Add(decl.Symbol);
                continue;
            }

            var target = CudaLoopIndexAnalysis.UnwrapConversion(decl.Initializer.Value);
            if (target is IArrayElementReferenceOperation or IPropertyReferenceOperation { Property.IsIndexer: true }
                or ILocalReferenceOperation or IParameterReferenceOperation or IFieldReferenceOperation)
            {
                targets[decl.Symbol] = target;
            }
            else
            {
                unresolved.Add(decl.Symbol);
            }
        }

        return new MethodRefLocals(targets, unresolved);
    }

    internal sealed record MethodRefLocals(
        Dictionary<ILocalSymbol, IOperation> Targets,
        HashSet<ILocalSymbol> Unresolved);

    private void RecordMutatedSymbol(IOperation target)
    {
        if (target is ITupleOperation tuple)
        {
            foreach (var element in tuple.Elements)
                RecordMutatedSymbol(element);
            return;
        }

        var symbol = CudaLoopIndexAnalysis.TryGetRootSymbol(target);
        if (symbol is not null)
        {
            _summary.MutatedSymbols.Add(symbol);
            _summary.FirstMutationLine.TryAdd(symbol, GetLine(target));
        }
    }

    private void VisitStatement(IOperation? operation)
    {
        if (operation is null)
            return;

        switch (operation)
        {
            case IBlockOperation block:
                foreach (var stmt in block.Operations)
                    VisitStatement(stmt);
                return;
            case IConditionalOperation cond:
                VisitConditional(cond);
                return;
            case ISwitchOperation sw:
                VisitSwitch(sw);
                return;
            case ITryOperation tryOp:
                VisitTry(tryOp);
                return;
            case ILoopOperation childLoop:
                VisitChildLoop(childLoop);
                return;
            case IBranchOperation branch:
                VisitBranch(branch);
                return;
            case IReturnOperation ret:
                VisitReturn(ret);
                return;
            case IThrowOperation throwOp:
                VisitThrow(throwOp);
                return;
            case IVariableDeclarationGroupOperation group:
                foreach (var decl in group.Declarations)
                    VisitVariableDeclaration(decl);
                return;
            case IVariableDeclarationOperation decl:
                VisitVariableDeclaration(decl);
                return;
            case IExpressionStatementOperation exprStmt:
                VisitExpression(exprStmt.Operation);
                return;
            default:
                VisitExpression(operation);
                return;
        }
    }

    private void VisitConditional(IConditionalOperation cond)
    {
        VisitExpression(cond.Condition);
        var before = new HashSet<ISymbol>(_definitelyWritten, SymbolEqualityComparer.Default);

        _conditionDepth++;
        VisitStatement(cond.WhenTrue);
        var afterTrue = new HashSet<ISymbol>(_definitelyWritten, SymbolEqualityComparer.Default);

        _definitelyWritten.Clear();
        _definitelyWritten.UnionWith(before);
        if (cond.WhenFalse is not null)
            VisitStatement(cond.WhenFalse);
        var afterFalse = new HashSet<ISymbol>(_definitelyWritten, SymbolEqualityComparer.Default);
        _conditionDepth--;

        _definitelyWritten.Clear();
        _definitelyWritten.UnionWith(afterTrue);
        _definitelyWritten.IntersectWith(afterFalse);
    }

    private void VisitSwitch(ISwitchOperation sw)
    {
        VisitExpression(sw.Value);
        var before = new HashSet<ISymbol>(_definitelyWritten, SymbolEqualityComparer.Default);
        HashSet<ISymbol>? intersection = null;

        _nestedSwitchDepth++;
        _conditionDepth++;
        foreach (var section in sw.Cases)
        {
            _definitelyWritten.Clear();
            _definitelyWritten.UnionWith(before);
            foreach (var stmt in section.Body)
                VisitStatement(stmt);
            if (intersection is null)
                intersection = new HashSet<ISymbol>(_definitelyWritten, SymbolEqualityComparer.Default);
            else
                intersection.IntersectWith(_definitelyWritten);
        }

        _conditionDepth--;
        _nestedSwitchDepth--;

        _definitelyWritten.Clear();
        _definitelyWritten.UnionWith(intersection ?? before);
    }

    private void VisitTry(ITryOperation tryOp)
    {
        _summary.HasTryCatchInsideLoop = true;
        _summary.ExceptionSources.Add(new CudaExceptionSource(
            CudaExceptionSourceKind.TryCatchInsideLoop,
            GetLine(tryOp),
            "try/catch inside loop body",
            IsLimitComputable: false));

        var before = new HashSet<ISymbol>(_definitelyWritten, SymbolEqualityComparer.Default);
        VisitStatement(tryOp.Body);
        var afterTry = new HashSet<ISymbol>(_definitelyWritten, SymbolEqualityComparer.Default);

        foreach (var catchClause in tryOp.Catches)
        {
            _definitelyWritten.Clear();
            _definitelyWritten.UnionWith(before);
            VisitExpression(catchClause.Filter);
            VisitStatement(catchClause.Handler);
            afterTry.IntersectWith(_definitelyWritten);
        }

        _definitelyWritten.Clear();
        _definitelyWritten.UnionWith(afterTry);
        VisitStatement(tryOp.Finally);
    }

    private void VisitChildLoop(ILoopOperation childLoop)
    {
        if (_nestedLoopDepth == 0)
        {
            _summary.DirectChildLoops.Add(childLoop);
            _summary.DirectChildLoopSeq[childLoop] = _sequenceIndex++;
            if (_conditionDepth == 0)
                _summary.UnconditionalDirectChildLoops.Add(childLoop);
            _summary.DirectChildLoopWrittenArrays[childLoop] = CollectUnconditionalArrayWrites(childLoop.Body);
        }

        var before = new HashSet<ISymbol>(_definitelyWritten, SymbolEqualityComparer.Default);
        _nestedLoopDepth++;

        if (childLoop is IForLoopOperation forLoop)
        {
            foreach (var b in forLoop.Before)
                VisitStatement(b);
            VisitExpression(forLoop.Condition);
            _conditionDepth++;
            VisitStatement(forLoop.Body);
            foreach (var inc in forLoop.AtLoopBottom)
                VisitStatement(inc);
            _conditionDepth--;
        }
        else if (childLoop is IForEachLoopOperation forEachLoop)
        {
            VisitExpression(forEachLoop.Collection);
            _conditionDepth++;
            VisitStatement(forEachLoop.Body);
            _conditionDepth--;
        }
        else if (childLoop is IWhileLoopOperation whileLoop)
        {
            VisitExpression(whileLoop.Condition);
            _conditionDepth++;
            VisitStatement(whileLoop.Body);
            _conditionDepth--;
        }

        _nestedLoopDepth--;
        _definitelyWritten.Clear();
        _definitelyWritten.UnionWith(before);
    }

    private static HashSet<ISymbol> CollectUnconditionalArrayWrites(IOperation body)
    {
        var result = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        var statements = body is IBlockOperation block ? block.Operations : [body];
        foreach (var stmt in statements)
        {
            if (stmt is IConditionalOperation or ISwitchOperation or ITryOperation or IBranchOperation or IReturnOperation or IThrowOperation)
                return [];
            if (stmt is not IExpressionStatementOperation { Operation: ISimpleAssignmentOperation assign })
                continue;
            var root = assign.Target switch
            {
                IArrayElementReferenceOperation arr => CudaLoopIndexAnalysis.TryGetRootSymbol(arr.ArrayReference),
                IPropertyReferenceOperation prop when prop.Property.IsIndexer => CudaLoopIndexAnalysis.TryGetRootSymbol(prop.Instance),
                _ => null
            };
            if (root is not null)
                result.Add(root);
        }

        return result;
    }

    private void VisitBranch(IBranchOperation branch)
    {
        if (_nestedFunctionDepth > 0)
            return;

        switch (branch.BranchKind)
        {
            case BranchKind.Break when _nestedLoopDepth == 0 && _nestedSwitchDepth == 0:
                _summary.HasBreak = true;
                break;
            case BranchKind.Continue when _nestedLoopDepth == 0:
                _summary.HasContinue = true;
                break;
            case BranchKind.GoTo:
                _summary.HasGoto = true;
                if (branch.Target is not null && !_summary.LabelsInLoop.Contains(branch.Target))
                    _summary.HasGotoOutOfLoop = true;
                break;
        }
    }

    private void VisitReturn(IReturnOperation ret)
    {
        if (_nestedFunctionDepth > 0)
            return;

        _summary.HasReturn = true;
        VisitExpression(ret.ReturnedValue);
        if (ret.ReturnedValue is not null)
            MarkIfLocalArrayEscapes(ret.ReturnedValue);
    }

    private void VisitThrow(IThrowOperation throwOp)
    {
        _summary.HasThrow = true;
        _summary.ExceptionSources.Add(new CudaExceptionSource(
            CudaExceptionSourceKind.ExplicitThrow,
            GetLine(throwOp),
            "explicit throw",
            IsLimitComputable: false));
        if (throwOp.Exception is not null)
        {
            VisitExpression(throwOp.Exception);
            MarkIfLocalArrayEscapes(throwOp.Exception);
        }
    }

    private void VisitVariableDeclaration(IVariableDeclarationOperation decl)
    {
        foreach (var declarator in decl.Declarators)
        {
            _summary.DeclaredInsideLoop.Add(declarator.Symbol);
            if (declarator.Initializer?.Value is { } value)
            {
                VisitExpression(value);
                _definitelyWritten.Add(declarator.Symbol);
            }
        }
    }

    private void VisitExpression(IOperation? operation)
    {
        if (operation is null)
            return;

        switch (operation)
        {
            case IConversionOperation conv:
                CheckCheckedConversion(conv);
                VisitExpression(conv.Operand);
                return;
            case ISimpleAssignmentOperation assign:
                VisitSimpleAssignment(assign);
                return;
            case IDeconstructionAssignmentOperation deconstruct:
                VisitExpression(deconstruct.Value);
                VisitAssignmentTarget(deconstruct.Target, deconstruct.Value, isCompound: false);
                return;
            case ICompoundAssignmentOperation compound:
                VisitCompoundAssignment(compound);
                return;
            case IIncrementOrDecrementOperation incDec:
                VisitIncrementOrDecrement(incDec);
                return;
            case IBinaryOperation binary:
                VisitBinary(binary);
                return;
            case IUnaryOperation unary:
                CheckCheckedUnary(unary);
                VisitExpression(unary.Operand);
                return;
            case IArrayElementReferenceOperation arrayRef:
                VisitArrayAccess(arrayRef, isWrite: false, isReadAndWrite: false);
                return;
            case IPropertyReferenceOperation propRef:
                VisitPropertyReference(propRef, isWrite: false, isReadAndWrite: false);
                return;
            case IFieldReferenceOperation fieldRef:
                VisitFieldReference(fieldRef, isWrite: false, isReadAndWrite: false);
                return;
            case ILocalReferenceOperation localRef:
                VisitLocalReference(localRef, isWrite: false, isReadAndWrite: false);
                return;
            case IParameterReferenceOperation paramRef:
                RecordScalarAccess(paramRef.Parameter, GetLine(paramRef), isRead: true, isWrite: false);
                return;
            default:
                if (CudaStorageAnalysis.IsPointerIndirection(operation) || CudaStorageAnalysis.IsPointerElement(operation))
                {
                    foreach (var child in operation.ChildOperations)
                        VisitExpression(child);
                    _summary.UnresolvedAccesses.Add(new CudaUnresolvedAccess(GetLine(operation), operation.Syntax.ToString(), IsWrite: false, _sequenceIndex++));
                    return;
                }

                VisitExpressionOther(operation);
                return;
        }
    }

    private void VisitExpressionOther(IOperation operation)
    {
        switch (operation)
        {
            case IInvocationOperation invocation:
                VisitInvocation(invocation);
                return;
            case IObjectCreationOperation objCreation:
                VisitObjectCreation(objCreation);
                return;
            case IThrowOperation throwExpr:
                VisitThrow(throwExpr);
                return;
            case IAnonymousFunctionOperation anon:
                _nestedFunctionDepth++;
                VisitStatement(anon.Body);
                _nestedFunctionDepth--;
                return;
            case ILocalFunctionOperation localFn:
                _nestedFunctionDepth++;
                VisitStatement(localFn.Body);
                _nestedFunctionDepth--;
                return;
            case IConditionalOperation ternary:
                VisitConditionalExpression(ternary);
                return;
            default:
                foreach (var child in operation.ChildOperations)
                    VisitExpression(child);
                return;
        }
    }

    private void VisitConditionalExpression(IConditionalOperation ternary)
    {
        VisitExpression(ternary.Condition);
        _conditionDepth++;
        VisitExpression(ternary.WhenTrue);
        VisitExpression(ternary.WhenFalse);
        _conditionDepth--;
    }

    private void VisitSimpleAssignment(ISimpleAssignmentOperation assign)
    {
        VisitExpression(assign.Value);
        VisitAssignmentTarget(assign.Target, assign.Value, isCompound: false);
    }

    private void VisitCompoundAssignment(ICompoundAssignmentOperation compound)
    {
        VisitExpression(compound.Value);
        if (compound.IsChecked && IsIntegerType(compound.Type))
        {
            _summary.ExceptionSources.Add(new CudaExceptionSource(
                CudaExceptionSourceKind.CheckedArithmetic,
                GetLine(compound),
                $"checked {compound.OperatorKind}",
                IsLimitComputable: false));
        }

        if (compound.OperatorKind is BinaryOperatorKind.Divide or BinaryOperatorKind.Remainder)
            CheckDivisionException(compound, compound.Value, compound.Type);

        VisitAssignmentTarget(compound.Target, compound.Value, isCompound: true);
    }

    private void VisitIncrementOrDecrement(IIncrementOrDecrementOperation incDec)
    {
        if (incDec.IsChecked && IsIntegerType(incDec.Target.Type))
        {
            _summary.ExceptionSources.Add(new CudaExceptionSource(
                CudaExceptionSourceKind.CheckedArithmetic,
                GetLine(incDec),
                $"checked {incDec.Kind}",
                IsLimitComputable: false));
        }

        VisitAssignmentTarget(incDec.Target, null, isCompound: true);
    }

    private void VisitAssignmentTarget(IOperation target, IOperation? value, bool isCompound)
    {
        if (CudaStorageAnalysis.IsPointerIndirection(target) || CudaStorageAnalysis.IsPointerElement(target))
        {
            foreach (var child in target.ChildOperations)
                VisitExpression(child);
            _summary.UnresolvedAccesses.Add(new CudaUnresolvedAccess(GetLine(target), target.Syntax.ToString(), IsWrite: true, _sequenceIndex++));
            return;
        }

        switch (target)
        {
            case ITupleOperation tuple:
                var valueTuple = value is null ? null : CudaLoopIndexAnalysis.UnwrapConversion(value) as ITupleOperation;
                for (var i = 0; i < tuple.Elements.Length; i++)
                {
                    var elemVal = valueTuple is not null && i < valueTuple.Elements.Length ? valueTuple.Elements[i] : null;
                    VisitAssignmentTarget(tuple.Elements[i], elemVal, isCompound);
                }

                return;
            case IArrayElementReferenceOperation arrayRef:
                VisitArrayAccess(arrayRef, isWrite: true, isReadAndWrite: isCompound);
                if (value is not null)
                    MarkIfLocalArrayEscapes(value);
                return;
            case IPropertyReferenceOperation propRef:
                VisitPropertyReference(propRef, isWrite: true, isReadAndWrite: isCompound);
                if (value is not null)
                    MarkIfLocalArrayEscapes(value);
                return;
            case IFieldReferenceOperation fieldRef:
                VisitFieldReference(fieldRef, isWrite: true, isReadAndWrite: isCompound);
                if (value is not null)
                    MarkIfLocalArrayEscapes(value);
                return;
            case ILocalReferenceOperation localRef:
                VisitLocalReference(localRef, isWrite: true, isReadAndWrite: isCompound);
                if (value is not null && (!_summary.DeclaredInsideLoop.Contains(localRef.Local) || localRef.Local.IsRef))
                    MarkIfLocalArrayEscapes(value);
                return;
            case IParameterReferenceOperation paramRef:
                RecordScalarAccess(paramRef.Parameter, GetLine(paramRef), isRead: isCompound, isWrite: true, isCompound: isCompound);
                if (value is not null && paramRef.Parameter.RefKind is RefKind.Ref or RefKind.Out)
                    MarkIfLocalArrayEscapes(value);
                return;
            case IDeclarationExpressionOperation declExpr:
                if (declExpr.Expression is ILocalReferenceOperation declaredLocal)
                    _summary.DeclaredInsideLoop.Add(declaredLocal.Local);
                return;
            default:
                VisitExpression(target);
                return;
        }
    }

    private void VisitBinary(IBinaryOperation binary)
    {
        if (binary.OperatorKind is BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.ConditionalOr)
        {
            VisitExpression(binary.LeftOperand);
            _conditionDepth++;
            VisitExpression(binary.RightOperand);
            _conditionDepth--;
            return;
        }

        if (binary.IsChecked && IsIntegerType(binary.Type) &&
            binary.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract or BinaryOperatorKind.Multiply)
        {
            _summary.ExceptionSources.Add(new CudaExceptionSource(
                CudaExceptionSourceKind.CheckedArithmetic,
                GetLine(binary),
                $"checked {binary.OperatorKind}",
                IsLimitComputable: false));
        }

        if (binary.OperatorKind is BinaryOperatorKind.Divide or BinaryOperatorKind.Remainder)
            CheckDivisionException(binary, binary.RightOperand, binary.Type);

        VisitExpression(binary.LeftOperand);
        VisitExpression(binary.RightOperand);
    }

    private void CheckDivisionException(IOperation op, IOperation divisor, ITypeSymbol? resultType)
    {
        if (!IsIntegerType(resultType))
            return;

        if (CudaLoopIndexAnalysis.TryGetConstantInt64(divisor, out var constant))
        {
            var isUnsigned = resultType?.SpecialType is SpecialType.System_Byte or SpecialType.System_UInt16 or
                SpecialType.System_UInt32 or SpecialType.System_UInt64 or SpecialType.System_UIntPtr;
            if (constant != 0 && (isUnsigned || constant != -1))
                return;
        }

        _summary.ExceptionSources.Add(new CudaExceptionSource(
            CudaExceptionSourceKind.DivisionOrRemainder,
            GetLine(op),
            "integer division or remainder",
            IsLimitComputable: false));
    }

    private void CheckCheckedConversion(IConversionOperation conv)
    {
        if (conv.IsChecked && IsIntegerType(conv.Type) && !IsImplicitWidening(conv))
        {
            _summary.ExceptionSources.Add(new CudaExceptionSource(
                CudaExceptionSourceKind.CheckedArithmetic,
                GetLine(conv),
                "checked conversion",
                IsLimitComputable: false));
        }
    }

    private void CheckCheckedUnary(IUnaryOperation unary)
    {
        if (unary.IsChecked && IsIntegerType(unary.Type) && unary.OperatorKind == UnaryOperatorKind.Minus)
        {
            _summary.ExceptionSources.Add(new CudaExceptionSource(
                CudaExceptionSourceKind.CheckedArithmetic,
                GetLine(unary),
                "checked negation",
                IsLimitComputable: false));
        }
    }

    private void VisitLocalReference(
        ILocalReferenceOperation localRef,
        bool isWrite,
        bool isReadAndWrite,
        HashSet<ILocalSymbol>? visited = null)
    {
        if (!localRef.Local.IsRef)
        {
            RecordScalarAccess(localRef.Local, GetLine(localRef), isRead: !isWrite || isReadAndWrite, isWrite: isWrite, isCompound: isReadAndWrite);
            return;
        }

        visited ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
        if (!visited.Add(localRef.Local) ||
            _unresolvedRefLocals.Contains(localRef.Local) ||
            !_refLocalTargets.TryGetValue(localRef.Local, out var target))
        {
            _summary.UnresolvedAccesses.Add(new CudaUnresolvedAccess(GetLine(localRef), localRef.Syntax.ToString(), IsWrite: isWrite, _sequenceIndex++));
            return;
        }

        switch (target)
        {
            case IArrayElementReferenceOperation arr:
                VisitArrayAccess(arr, isWrite, isReadAndWrite);
                break;
            case IPropertyReferenceOperation prop when prop.Property.IsIndexer:
                VisitPropertyReference(prop, isWrite, isReadAndWrite);
                break;
            case ILocalReferenceOperation innerLocal when innerLocal.Local.IsRef:
                if (visited.Contains(innerLocal.Local))
                    _summary.UnresolvedAccesses.Add(new CudaUnresolvedAccess(GetLine(localRef), localRef.Syntax.ToString(), IsWrite: isWrite, _sequenceIndex++));
                else
                    VisitLocalReference(innerLocal, isWrite, isReadAndWrite, visited);
                break;
            case ILocalReferenceOperation innerLocal:
                RecordScalarAccess(innerLocal.Local, GetLine(localRef), isRead: !isWrite || isReadAndWrite, isWrite: isWrite, isCompound: isReadAndWrite);
                break;
            case IParameterReferenceOperation innerParam:
                RecordScalarAccess(innerParam.Parameter, GetLine(localRef), isRead: !isWrite || isReadAndWrite, isWrite: isWrite, isCompound: isReadAndWrite);
                break;
            case IFieldReferenceOperation innerField:
                VisitFieldReference(innerField, isWrite, isReadAndWrite);
                break;
            default:
                _summary.UnresolvedAccesses.Add(new CudaUnresolvedAccess(GetLine(localRef), localRef.Syntax.ToString(), IsWrite: isWrite, _sequenceIndex++));
                break;
        }
    }

    private void VisitArrayAccess(IArrayElementReferenceOperation arrayRef, bool isWrite, bool isReadAndWrite)
    {
        foreach (var indexOp in arrayRef.Indices)
            VisitExpression(indexOp);

        var baseSymbol = CudaLoopIndexAnalysis.TryGetRootSymbol(arrayRef.ArrayReference);
        if (baseSymbol is null)
        {
            VisitExpression(arrayRef.ArrayReference);
            RecordUnresolvedIndexedAccess(arrayRef, isWrite);
            return;
        }

        var origin = _originTracker.Resolve(baseSymbol, _summary.DeclaredInsideLoop.Contains(baseSymbol));
        var indexBuilder = ImmutableArray.CreateBuilder<CudaLoopIndexExpression>(arrayRef.Indices.Length);
        foreach (var indexOp in arrayRef.Indices)
            indexBuilder.Add(CudaLoopIndexAnalysis.Classify(indexOp, _inductionVar, IndexScopeVars, _summary.MutatedSymbols));
        var indices = indexBuilder.MoveToImmutable();

        var access = new CudaMemoryAccess(
            baseSymbol, origin, isWrite, isReadAndWrite, _conditionDepth > 0,
            indices, GetLine(arrayRef), arrayRef.Syntax.ToString(), arrayRef, _sequenceIndex++);
        _summary.MemoryAccesses.Add(access);
        RecordBoundsExceptionIfNeeded(access);
    }

    private void VisitPropertyReference(IPropertyReferenceOperation propRef, bool isWrite, bool isReadAndWrite)
    {
        if (!propRef.Property.IsIndexer)
        {
            if (propRef.Instance is not null)
                VisitExpression(propRef.Instance);
            if (!IsPureProperty(propRef.Property))
                RecordScalarAccess(propRef.Property, GetLine(propRef), isRead: !isWrite || isReadAndWrite, isWrite: isWrite);
            return;
        }

        foreach (var arg in propRef.Arguments)
            VisitExpression(arg.Value);

        var baseSymbol = CudaLoopIndexAnalysis.TryGetRootSymbol(propRef.Instance);
        if (baseSymbol is null)
        {
            VisitExpression(propRef.Instance);
            RecordUnresolvedIndexedAccess(propRef, isWrite);
            return;
        }

        var origin = _originTracker.Resolve(baseSymbol, _summary.DeclaredInsideLoop.Contains(baseSymbol));
        var indexBuilder = ImmutableArray.CreateBuilder<CudaLoopIndexExpression>(propRef.Arguments.Length);
        foreach (var arg in propRef.Arguments)
            indexBuilder.Add(CudaLoopIndexAnalysis.Classify(arg.Value, _inductionVar, IndexScopeVars, _summary.MutatedSymbols));
        var indices = indexBuilder.MoveToImmutable();

        var access = new CudaMemoryAccess(
            baseSymbol, origin, isWrite, isReadAndWrite, _conditionDepth > 0,
            indices, GetLine(propRef), propRef.Syntax.ToString(), propRef, _sequenceIndex++);
        _summary.MemoryAccesses.Add(access);
        RecordBoundsExceptionIfNeeded(access);
    }

    private void RecordUnresolvedIndexedAccess(IOperation op, bool isWrite)
    {
        var line = GetLine(op);
        _summary.UnresolvedAccesses.Add(new CudaUnresolvedAccess(line, op.Syntax.ToString(), isWrite, _sequenceIndex++));
        _summary.ExceptionSources.Add(new CudaExceptionSource(
            _conditionDepth > 0 ? CudaExceptionSourceKind.ConditionalBoundsCheck : CudaExceptionSourceKind.IndirectBoundsCheck,
            line,
            $"bounds check on '{op.Syntax}'",
            IsLimitComputable: false));
    }

    private void VisitFieldReference(IFieldReferenceOperation fieldRef, bool isWrite, bool isReadAndWrite)
    {
        if (fieldRef.Field.IsConst)
            return;

        if (fieldRef.Instance is not null && fieldRef.Instance is not IInstanceReferenceOperation)
        {
            var root = CudaLoopIndexAnalysis.TryGetRootSymbol(fieldRef.Instance);
            if (root is ILocalSymbol { IsRef: false } local && _summary.DeclaredInsideLoop.Contains(local) && local.Type.IsValueType)
                return;

            VisitExpression(fieldRef.Instance);
            RecordScalarAccess(fieldRef.Field, GetLine(fieldRef), isRead: !isWrite || isReadAndWrite, isWrite: isWrite);
            return;
        }

        RecordScalarAccess(fieldRef.Field, GetLine(fieldRef), isRead: !isWrite || isReadAndWrite, isWrite: isWrite);
    }

    private void VisitInvocation(IInvocationOperation invocation)
    {
        var method = invocation.TargetMethod;
        var line = GetLine(invocation);

        CheckParallelIntent(method, line);

        if (invocation.Instance is not null)
        {
            if (IsRandomType(invocation.Instance.Type))
            {
                var rngSymbol = CudaLoopIndexAnalysis.TryGetRootSymbol(invocation.Instance);
                if (rngSymbol is not null && !_summary.DeclaredInsideLoop.Contains(rngSymbol))
                {
                    _summary.RandomAccesses.Add(new CudaRandomAccess(rngSymbol, rngSymbol.Name, line));
                    return;
                }
            }

            VisitExpression(invocation.Instance);
        }

        foreach (var arg in invocation.Arguments)
        {
            if (arg.Parameter?.RefKind is RefKind.Ref or RefKind.Out)
            {
                VisitAssignmentTarget(arg.Value, null, isCompound: arg.Parameter.RefKind == RefKind.Ref);
            }
            else
            {
                VisitExpression(arg.Value);
                if (!IsKnownPureMethod(method) && !IsListMutatingCall(method))
                    MarkIfLocalArrayEscapes(arg.Value);
            }
        }

        if (TryHandleSpecialCall(method, line))
            return;

        var analyzed = CudaLoopHelperInspector.InspectCall(invocation, _compilation, _containingMethod, _helperCache);
        _summary.Calls.Add(analyzed);
        if (analyzed.MayThrow)
        {
            _summary.ExceptionSources.Add(new CudaExceptionSource(
                CudaExceptionSourceKind.UnanalyzedCall,
                line,
                $"call to '{analyzed.DisplayName}' may throw",
                IsLimitComputable: false));
        }
    }

    private bool TryHandleSpecialCall(IMethodSymbol method, int line)
    {
        if (IsInterlockedMethod(method) && method.Name is "MemoryBarrier" or "MemoryBarrierProcessWide")
            return false;

        if (!IsListMutatingCall(method) && !IsInterlockedMethod(method) && !IsKnownPureMethod(method))
            return false;

        if (string.Equals(method.ContainingType?.Name, "Math", StringComparison.Ordinal) &&
            string.Equals(method.Name, "DivRem", StringComparison.Ordinal))
        {
            _summary.ExceptionSources.Add(new CudaExceptionSource(
                CudaExceptionSourceKind.DivisionOrRemainder,
                line,
                "Math.DivRem division or overflow",
                IsLimitComputable: false));
            return true;
        }

        if (string.Equals(method.ContainingType?.Name, "Math", StringComparison.Ordinal) &&
            string.Equals(method.Name, "Abs", StringComparison.Ordinal) &&
            method.Parameters.Length == 1 &&
            IsSignedIntegerType(method.Parameters[0].Type))
        {
            _summary.ExceptionSources.Add(new CudaExceptionSource(
                CudaExceptionSourceKind.CheckedArithmetic,
                line,
                "Math.Abs signed integer overflow",
                IsLimitComputable: false));
        }

        return true;
    }

    private void VisitObjectCreation(IObjectCreationOperation objCreation)
    {
        foreach (var arg in objCreation.Arguments)
        {
            VisitExpression(arg.Value);
            MarkIfLocalArrayEscapes(arg.Value);
        }

        if (objCreation.Initializer is not null)
        {
            foreach (var init in objCreation.Initializer.Initializers)
            {
                VisitExpression(init);
                MarkIfLocalArrayEscapes(init);
            }
        }
    }

    private void RecordScalarAccess(
        ISymbol symbol,
        int line,
        bool isRead,
        bool isWrite,
        bool isCompound = false)
    {
        if (symbol is ILocalSymbol local && _summary.DeclaredInsideLoop.Contains(local))
            return;

        if (_inductionVar is not null && SymbolEqualityComparer.Default.Equals(symbol, _inductionVar))
        {
            if (!isWrite)
                return;
        }

        if (symbol is IParameterSymbol { RefKind: RefKind.None } param && !isWrite && !isCompound && !param.Type.IsValueType)
            return;

        var isRefOrOut = symbol is IParameterSymbol { RefKind: RefKind.Ref or RefKind.Out };
        var isFieldOrStatic = symbol is IFieldSymbol or IPropertySymbol;
        var isLocalOutside = symbol is ILocalSymbol or IParameterSymbol { RefKind: RefKind.None };

        if (!_summary.Scalars.TryGetValue(symbol, out var summary))
        {
            summary = new CudaScalarAccessSummary(symbol, line, isLocalOutside, isRefOrOut, isFieldOrStatic);
            _summary.Scalars[symbol] = summary;
        }

        if (isRead)
        {
            summary.HasRead = true;
            if (!_definitelyWritten.Contains(symbol))
            {
                summary.ReadBeforeWrite = true;
                summary.FirstReadBeforeWriteLine ??= line;
            }
        }

        if (isWrite)
        {
            summary.HasWrite = true;
            summary.FirstWriteLine ??= line;
            if (isCompound)
                summary.IsCompoundAccumulation = true;
            if (_conditionDepth == 0)
            {
                summary.WrittenUnconditionally = true;
                _definitelyWritten.Add(symbol);
            }
        }
    }

    private void RecordBoundsExceptionIfNeeded(CudaMemoryAccess access)
    {
        if (IsAccessProvenInBounds(access))
            return;

        var kind = access.IsConditional
            ? CudaExceptionSourceKind.ConditionalBoundsCheck
            : access.Indices.Any(static i => i.Kind == CudaLoopIndexKind.Indirect)
                ? CudaExceptionSourceKind.IndirectBoundsCheck
                : CudaExceptionSourceKind.BoundsCheck;
        var isLimitComputable = kind == CudaExceptionSourceKind.BoundsCheck;
        _summary.ExceptionSources.Add(new CudaExceptionSource(
            kind,
            access.SourceLine,
            $"bounds check on '{access.BaseSymbol.Name}'",
            isLimitComputable));
    }

    private bool IsAccessProvenInBounds(CudaMemoryAccess access)
    {
        if (access.IsConditional || access.Indices.Length != 1)
            return false;

        if (_summary.MutatedSymbols.Contains(access.BaseSymbol) ||
            _summary.ListMutatedTargets.Contains(access.BaseSymbol, SymbolEqualityComparer.Default))
        {
            return false;
        }

        var index = access.Indices[0];
        if (index.Kind != CudaLoopIndexKind.Affine || index.Multiplier != 1 || index.Offset != 0)
            return false;

        if (_loop is not IForLoopOperation forLoop)
            return false;

        var induction = CudaLoopInductionAnalyzer.TryAnalyzeForHeader(
            forLoop, _containingMethod, _summary.MutatedSymbols, _summary.ListMutatedTargets);
        if (!induction.IsCanonical || !induction.HasUnitStep || induction.StartConstant != 0 ||
            induction.BoundKind != CudaLoopBoundKind.LessThan || induction.StepDirection != CudaLoopStepDirection.Ascending)
        {
            return false;
        }

        if (!SymbolEqualityComparer.Default.Equals(index.InductionVariable, induction.VariableSymbol))
            return false;

        if (induction.BoundSymbol is not null &&
            SymbolEqualityComparer.Default.Equals(induction.BoundSymbol, access.BaseSymbol))
        {
            return true;
        }

        if (access.Origin.Kind is CudaStorageOriginKind.LocalAllocationOutsideLoop or CudaStorageOriginKind.LocalAllocationInsideLoop)
        {
            if (induction.BoundSymbol is not null &&
                access.Origin.KnownLengthSymbol is not null &&
                SymbolEqualityComparer.Default.Equals(access.Origin.KnownLengthSymbol, induction.BoundSymbol) &&
                !_originTracker.IsSymbolMutatedInMethod(access.Origin.KnownLengthSymbol) &&
                !_summary.MutatedSymbols.Contains(access.Origin.KnownLengthSymbol))
            {
                return true;
            }

            if (induction.BoundConstant is not null &&
                access.Origin.KnownLengthConstant is not null &&
                induction.BoundConstant <= access.Origin.KnownLengthConstant)
            {
                return true;
            }
        }

        return false;
    }

    private void MarkIfLocalArrayEscapes(IOperation value)
    {
        var symbol = CudaLoopIndexAnalysis.TryGetRootSymbol(value);
        if (symbol is null)
            return;

        var origin = _originTracker.Resolve(symbol, _summary.DeclaredInsideLoop.Contains(symbol));
        if (origin.Kind is CudaStorageOriginKind.LocalAllocationOutsideLoop)
            AddUnique(_summary.EscapedLocalArrays, symbol);
    }

    private void CheckParallelIntent(IMethodSymbol method, int line)
    {
        var typeName = method.ContainingType?.ToDisplayString();
        if (string.Equals(typeName, "System.Threading.Tasks.Parallel", StringComparison.Ordinal))
        {
            if (string.Equals(method.Name, "For", StringComparison.Ordinal))
                _summary.ParallelIntents.Add(new CudaParallelIntent(CudaParallelIntentKind.ParallelFor, line, "Parallel.For"));
            else if (string.Equals(method.Name, "ForEach", StringComparison.Ordinal))
                _summary.ParallelIntents.Add(new CudaParallelIntent(CudaParallelIntentKind.ParallelForEach, line, "Parallel.ForEach"));
        }
        else if (string.Equals(typeName, "System.Linq.ParallelEnumerable", StringComparison.Ordinal) &&
                 string.Equals(method.Name, "AsParallel", StringComparison.Ordinal))
        {
            _summary.ParallelIntents.Add(new CudaParallelIntent(CudaParallelIntentKind.Plinq, line, "AsParallel"));
        }
    }

    private static bool IsPureProperty(IPropertySymbol property) =>
        string.Equals(property.Name, "Length", StringComparison.Ordinal) ||
        string.Equals(property.Name, "LongLength", StringComparison.Ordinal) ||
        string.Equals(property.Name, "Count", StringComparison.Ordinal) ||
        string.Equals(property.Name, "Rank", StringComparison.Ordinal);

    private static bool IsListMutatingCall(IMethodSymbol method) =>
        CudaOriginTracker.IsListType(method.ContainingType) &&
        method.Name is "Add" or "AddRange" or "Insert" or "InsertRange" or "Remove" or "RemoveAt" or "RemoveAll" or "RemoveRange" or "Clear";

    private static bool IsInterlockedMethod(IMethodSymbol method) =>
        string.Equals(method.ContainingType?.ToDisplayString(), "System.Threading.Interlocked", StringComparison.Ordinal);

    private static bool IsRandomType(ITypeSymbol? type)
    {
        for (var current = type; current is not null; current = current.BaseType)
        {
            if (string.Equals(current.ToDisplayString(), "System.Random", StringComparison.Ordinal))
                return true;
        }

        return false;
    }

    internal static bool IsKnownPureMethod(IMethodSymbol method)
    {
        var containingType = method.ContainingType?.ToDisplayString();
        if (containingType is "System.Math" or "System.MathF")
            return true;

        if (string.Equals(containingType, "Supprocom.CSharp2CUDA.Cuda", StringComparison.Ordinal) &&
            method.Name is "AnyOrder" or "Unroll")
        {
            return true;
        }

        if (method.ContainingType?.SpecialType is SpecialType.System_Double or SpecialType.System_Single or
            SpecialType.System_Int32 or SpecialType.System_Int64 or SpecialType.System_UInt32 or SpecialType.System_UInt64)
        {
            return method.Name is "Min" or "Max" or "Clamp" or "Abs" or "IsNaN" or "IsInfinity" or "IsFinite" or
                "IsNormal" or "IsSubnormal" or "IsNegative" or "IsNegativeInfinity" or "IsPositiveInfinity" or
                "TrailingZeroCount" or "LeadingZeroCount" or "PopCount" or "RotateLeft" or "RotateRight" or
                "CopySign" or "FusedMultiplyAdd" or "Sqrt" or "Floor" or "Ceiling" or "Round" or "Truncate";
        }

        if (CudaLoopFunctionsPurity.IsPureFunctionsMethod(method))
            return true;

        return method.ContainingType?.SpecialType == SpecialType.System_Array &&
            string.Equals(method.Name, "GetLength", StringComparison.Ordinal);
    }

    private static bool IsIntegerType(ITypeSymbol? type) =>
        type?.SpecialType is SpecialType.System_SByte or SpecialType.System_Byte or SpecialType.System_Int16 or
            SpecialType.System_UInt16 or SpecialType.System_Int32 or SpecialType.System_UInt32 or
            SpecialType.System_Int64 or SpecialType.System_UInt64 or SpecialType.System_IntPtr or SpecialType.System_UIntPtr;

    private static bool IsSignedIntegerType(ITypeSymbol? type) =>
        type?.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or
            SpecialType.System_Int32 or SpecialType.System_Int64 or SpecialType.System_IntPtr;

    private static bool IsImplicitWidening(IConversionOperation conv) =>
        conv.Conversion.IsImplicit && conv.Conversion.IsNumeric;

    private static void AddUnique(List<ISymbol> list, ISymbol symbol)
    {
        foreach (ref var existing in CollectionsMarshal.AsSpan(list))
        {
            if (SymbolEqualityComparer.Default.Equals(existing, symbol))
                return;
        }

        list.Add(symbol);
    }
}
