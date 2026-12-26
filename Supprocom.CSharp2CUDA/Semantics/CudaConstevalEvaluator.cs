using System.Collections.Immutable;
using System.Globalization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed class CudaConstevalEvaluator(Microsoft.CodeAnalysis.Compilation compilation)
{
    private const int MaxSteps = 10_000;
    private const int MaxDepth = 32;

    private int steps;
    private int depth;

    internal enum Status
    {
        Ok,
        NonConstantArgument,
        Unsupported
    }

    internal readonly record struct Result(
        Status Status,
        object? Value,
        ITypeSymbol? Type)
    {
        public static Result Ok(object? value, ITypeSymbol? type) =>
            new(Status.Ok, value, type);

        public static Result NonConstant() =>
            new(Status.NonConstantArgument, null, null);

        public static Result Unsupported() =>
            new(Status.Unsupported, null, null);
    }

    internal sealed class StructValue(INamedTypeSymbol type)
    {
        public INamedTypeSymbol Type { get; } = type;

        public Dictionary<IFieldSymbol, object> Fields { get; } = new(SymbolEqualityComparer.Default);
    }

    private enum FlowKind
    {
        None,
        Return,
        Break,
        Continue
    }

    public Result EvaluateInvocation(IInvocationOperation invocation, IMethodSymbol method)
    {
        if (!method.IsStatic || method.MethodKind != MethodKind.Ordinary)
            return Result.Unsupported();
        var env = new Dictionary<ISymbol, object>(SymbolEqualityComparer.Default);
        if (!BindArguments(invocation.Arguments, method, new Dictionary<ISymbol, object>(SymbolEqualityComparer.Default), null, env))
            return Result.NonConstant();
        return ExecuteMethod(method, env, null);
    }

    public Result EvaluateConstructor(
        IObjectCreationOperation creation,
        IMethodSymbol constructor,
        Dictionary<ISymbol, object>? callerEnv = null,
        StructValue? callerThis = null)
    {
        if (creation.Type is not INamedTypeSymbol { IsValueType: true } structType ||
            creation.Initializer is not null ||
            HasInlineArrayAttribute(structType))
        {
            return Result.Unsupported();
        }
        var env = new Dictionary<ISymbol, object>(SymbolEqualityComparer.Default);
        var argEnv = callerEnv ?? new Dictionary<ISymbol, object>(SymbolEqualityComparer.Default);
        if (!BindArguments(creation.Arguments, constructor, argEnv, callerThis, env))
            return Result.NonConstant();
        var instance = new StructValue(structType);
        if (!InitializeStructInstance(structType, instance))
            return Result.Unsupported();
        var executed = ExecuteMethod(constructor, env, instance);
        return executed.Status == Status.Ok
            ? Result.Ok(instance, structType)
            : executed;
    }

    internal static bool HasInlineArrayAttribute(INamedTypeSymbol type) =>
        type.GetAttributes().Any(static attribute =>
            string.Equals(
                attribute.AttributeClass?.ToDisplayString(),
                "System.Runtime.CompilerServices.InlineArrayAttribute",
                StringComparison.Ordinal));

    private bool InitializeStructInstance(INamedTypeSymbol structType, StructValue instance)
    {
        var members = structType.GetMembers().OfType<IFieldSymbol>()
            .Where(static field => !field.IsStatic && !field.IsConst)
            .ToArray();
        foreach (var member in members)
        {
            if (!TryCreateDefaultValue(member.Type, out var defaultValue, 0))
                return false;
            instance.Fields[member] = defaultValue;
        }
        foreach (var member in members)
        {
            if (!TryGetMemberInitializer(member, out var initExpr))
                continue;
            var model = compilation.GetSemanticModel(initExpr.SyntaxTree);
            var op = GetExpressionOperation(model, initExpr);
            if (op is null ||
                !TryEvalExpression(op, new Dictionary<ISymbol, object>(SymbolEqualityComparer.Default), instance, out var value) ||
                value is null ||
                !TryConvertValue(value, member.Type, out var converted))
            {
                return false;
            }
            instance.Fields[member] = converted;
        }
        return true;
    }

    private static bool TryGetMemberInitializer(IFieldSymbol field, out ExpressionSyntax initializer)
    {
        if (field.DeclaringSyntaxReferences.FirstOrDefault()?.GetSyntax() is VariableDeclaratorSyntax
            { Initializer.Value: { } fieldInit })
        {
            initializer = fieldInit;
            return true;
        }
        if (field.AssociatedSymbol is IPropertySymbol property &&
            property.DeclaringSyntaxReferences.FirstOrDefault()?.GetSyntax() is PropertyDeclarationSyntax
            { Initializer.Value: { } propInit })
        {
            initializer = propInit;
            return true;
        }
        initializer = null!;
        return false;
    }

    public bool TryEvaluateConstant(IOperation operation, out object? value)
    {
        value = null;
        if (operation.ConstantValue is { HasValue: true, Value: not null } constant)
        {
            value = constant.Value;
            return true;
        }
        if (operation is IInvocationOperation invocation &&
            CudaFunctionsMetadata.IsConstevalMethod(invocation.TargetMethod))
        {
            var evaluated = EvaluateInvocation(invocation, invocation.TargetMethod);
            if (evaluated.Status == Status.Ok && evaluated.Value is not StructValue)
            {
                value = evaluated.Value;
                return true;
            }
        }
        return false;
    }

    private bool BindArguments(
        ImmutableArray<IArgumentOperation> arguments,
        IMethodSymbol method,
        Dictionary<ISymbol, object> callerEnv,
        StructValue? callerThis,
        Dictionary<ISymbol, object> calleeEnv)
    {
        var seen = new HashSet<int>();
        foreach (var argument in arguments)
        {
            if (argument.Parameter is null || argument.Parameter.RefKind != RefKind.None)
                return false;
            var parameter = method.Parameters[argument.Parameter.Ordinal];
            seen.Add(parameter.Ordinal);
            if (!TryEvalExpression(argument.Value, callerEnv, callerThis, out var value) ||
                value is null ||
                !TryConvertValue(value, parameter.Type, out var converted))
            {
                return false;
            }
            calleeEnv[parameter] = converted;
        }
        foreach (var parameter in method.Parameters)
        {
            if (seen.Contains(parameter.Ordinal))
                continue;
            if (!parameter.HasExplicitDefaultValue || parameter.ExplicitDefaultValue is null)
                return false;
            calleeEnv[parameter] = parameter.ExplicitDefaultValue;
        }
        return true;
    }

    private Result ExecuteMethod(
        IMethodSymbol method,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue)
    {
        if (++depth > MaxDepth)
        {
            depth--;
            return Result.Unsupported();
        }
        try
        {
            if (method.MethodKind == MethodKind.Constructor && method.IsImplicitlyDeclared && method.Parameters.IsEmpty)
                return Result.Ok(null, method.ReturnType);
            if (!TryGetMethodSyntax(method, out var syntax))
                return Result.Unsupported();
            var model = compilation.GetSemanticModel(syntax.SyntaxTree);
            if (syntax is ConstructorDeclarationSyntax { Initializer: { } chained })
            {
                var chainedResult = ExecuteChainedConstructor(chained, model, env, thisValue);
                if (chainedResult.Status != Status.Ok)
                    return chainedResult;
            }
            if (syntax is BaseMethodDeclarationSyntax { Body: { } block })
            {
                object? returnValue = null;
                return ExecuteBlock(block, model, env, thisValue, method.ReturnType, out var flow, ref returnValue)
                    ? flow == FlowKind.Return
                        ? Result.Ok(returnValue, method.ReturnType)
                        : Result.Ok(null, method.ReturnType)
                    : Result.Unsupported();
            }
            if (syntax is BaseMethodDeclarationSyntax { ExpressionBody.Expression: { } expr })
            {
                var op = GetExpressionOperation(model, expr);
                if (op is null || !TryEvalExpression(op, env, thisValue, out var value))
                    return Result.Unsupported();
                if (method.ReturnsVoid)
                    return Result.Ok(null, method.ReturnType);
                return value is not null && TryConvertValue(value, method.ReturnType, out var converted)
                    ? Result.Ok(converted, method.ReturnType)
                    : Result.Unsupported();
            }
            return Result.Unsupported();
        }
        finally
        {
            depth--;
        }
    }

    private Result ExecuteChainedConstructor(
        ConstructorInitializerSyntax initializer,
        SemanticModel model,
        Dictionary<ISymbol, object> callerEnv,
        StructValue? thisValue)
    {
        if (thisValue is null ||
            !initializer.ThisOrBaseKeyword.IsKind(SyntaxKind.ThisKeyword) ||
            model.GetSymbolInfo(initializer).Symbol is not IMethodSymbol targetCtor)
        {
            return Result.Unsupported();
        }
        var calleeEnv = new Dictionary<ISymbol, object>(SymbolEqualityComparer.Default);
        if (!BindSyntaxArguments(initializer.ArgumentList.Arguments, targetCtor, model, callerEnv, thisValue, calleeEnv))
            return Result.Unsupported();
        return ExecuteMethod(targetCtor, calleeEnv, thisValue);
    }

    private bool BindSyntaxArguments(
        SeparatedSyntaxList<ArgumentSyntax> arguments,
        IMethodSymbol method,
        SemanticModel model,
        Dictionary<ISymbol, object> callerEnv,
        StructValue? callerThis,
        Dictionary<ISymbol, object> calleeEnv)
    {
        var seen = new HashSet<int>();
        for (var index = 0; index < arguments.Count; index++)
        {
            var argSyntax = arguments[index];
            var parameter = argSyntax.NameColon is { Name.Identifier.ValueText: { } name }
                ? method.Parameters.FirstOrDefault(p => string.Equals(p.Name, name, StringComparison.Ordinal))
                : index < method.Parameters.Length ? method.Parameters[index] : null;
            if (parameter is null || parameter.RefKind != RefKind.None)
                return false;
            var op = GetExpressionOperation(model, argSyntax.Expression);
            if (op is null ||
                !TryEvalExpression(op, callerEnv, callerThis, out var value) ||
                value is null ||
                !TryConvertValue(value, parameter.Type, out var converted))
            {
                return false;
            }
            seen.Add(parameter.Ordinal);
            calleeEnv[parameter] = converted;
        }
        foreach (var parameter in method.Parameters)
        {
            if (seen.Contains(parameter.Ordinal))
                continue;
            if (!parameter.HasExplicitDefaultValue || parameter.ExplicitDefaultValue is null)
                return false;
            calleeEnv[parameter] = parameter.ExplicitDefaultValue;
        }
        return true;
    }

    private bool Step() => ++steps <= MaxSteps;

    private bool ExecuteBlock(
        BlockSyntax block,
        SemanticModel model,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        ITypeSymbol returnType,
        out FlowKind flow,
        ref object? returnValue)
    {
        flow = FlowKind.None;
        foreach (var statement in block.Statements)
        {
            if (!ExecuteStatement(statement, model, env, thisValue, returnType, out flow, ref returnValue))
                return false;
            if (flow != FlowKind.None)
                return true;
        }
        return true;
    }

    private bool ExecuteStatement(
        StatementSyntax statement,
        SemanticModel model,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        ITypeSymbol returnType,
        out FlowKind flow,
        ref object? returnValue)
    {
        flow = FlowKind.None;
        if (!Step())
            return false;
        switch (statement)
        {
            case EmptyStatementSyntax:
                return true;
            case BlockSyntax block:
                return ExecuteBlock(block, model, env, thisValue, returnType, out flow, ref returnValue);
            case LocalDeclarationStatementSyntax local:
                return ExecuteLocalDeclaration(local.Declaration, model, env, thisValue);
            case ExpressionStatementSyntax exprStatement:
                var exprOp = GetExpressionOperation(model, exprStatement.Expression);
                return exprOp is not null && TryEvalExpression(exprOp, env, thisValue, out _);
            case ReturnStatementSyntax ret:
                return ExecuteReturn(ret, model, env, thisValue, returnType, out flow, ref returnValue);
            case IfStatementSyntax ifStatement:
                return ExecuteIf(ifStatement, model, env, thisValue, returnType, out flow, ref returnValue);
            case ForStatementSyntax forStatement:
                return ExecuteFor(forStatement, model, env, thisValue, returnType, out flow, ref returnValue);
            case WhileStatementSyntax whileStatement:
                return ExecuteWhile(whileStatement, model, env, thisValue, returnType, out flow, ref returnValue);
            case DoStatementSyntax doStatement:
                return ExecuteDo(doStatement, model, env, thisValue, returnType, out flow, ref returnValue);
            case BreakStatementSyntax:
                flow = FlowKind.Break;
                return true;
            case ContinueStatementSyntax:
                flow = FlowKind.Continue;
                return true;
            default:
                return false;
        }
    }

    private bool ExecuteLocalDeclaration(
        VariableDeclarationSyntax declaration,
        SemanticModel model,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue)
    {
        foreach (var variable in declaration.Variables)
        {
            if (model.GetDeclaredSymbol(variable) is not ILocalSymbol local)
                return false;
            object value;
            if (variable.Initializer is { Value: { } init })
            {
                var op = GetExpressionOperation(model, init);
                if (op is null || !TryEvalExpression(op, env, thisValue, out var evaluated) || evaluated is null)
                    return false;
                if (!TryConvertValue(evaluated, local.Type, out var converted))
                    return false;
                value = converted;
            }
            else if (!TryGetDefaultValue(local.Type, out value))
            {
                return false;
            }
            env[local] = value;
        }
        return true;
    }

    private bool ExecuteReturn(
        ReturnStatementSyntax ret,
        SemanticModel model,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        ITypeSymbol returnType,
        out FlowKind flow,
        ref object? returnValue)
    {
        flow = FlowKind.Return;
        if (ret.Expression is null)
        {
            returnValue = null;
            return true;
        }
        var op = GetExpressionOperation(model, ret.Expression);
        if (op is null || !TryEvalExpression(op, env, thisValue, out var evaluated) || evaluated is null)
            return false;
        if (!TryConvertValue(evaluated, returnType, out var converted))
            return false;
        returnValue = converted;
        return true;
    }

    private bool ExecuteIf(
        IfStatementSyntax syntax,
        SemanticModel model,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        ITypeSymbol returnType,
        out FlowKind flow,
        ref object? returnValue)
    {
        flow = FlowKind.None;
        var condOp = GetExpressionOperation(model, syntax.Condition);
        if (condOp is null || !TryEvalExpression(condOp, env, thisValue, out var cond) || cond is not bool flag)
            return false;
        if (flag)
            return ExecuteStatement(syntax.Statement, model, env, thisValue, returnType, out flow, ref returnValue);
        return syntax.Else is null || ExecuteStatement(syntax.Else.Statement, model, env, thisValue, returnType, out flow, ref returnValue);
    }

    private bool ExecuteFor(
        ForStatementSyntax syntax,
        SemanticModel model,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        ITypeSymbol returnType,
        out FlowKind flow,
        ref object? returnValue)
    {
        flow = FlowKind.None;
        if (syntax.Declaration is not null &&
            !ExecuteLocalDeclaration(syntax.Declaration, model, env, thisValue))
        {
            return false;
        }
        foreach (var initializer in syntax.Initializers)
        {
            var initOp = GetExpressionOperation(model, initializer);
            if (initOp is null || !TryEvalExpression(initOp, env, thisValue, out _))
                return false;
        }
        while (Step())
        {
            if (syntax.Condition is not null)
            {
                var condOp = GetExpressionOperation(model, syntax.Condition);
                if (condOp is null || !TryEvalExpression(condOp, env, thisValue, out var cond) || cond is not bool flag)
                    return false;
                if (!flag)
                    return true;
            }
            if (!ExecuteStatement(syntax.Statement, model, env, thisValue, returnType, out var bodyFlow, ref returnValue))
                return false;
            if (bodyFlow == FlowKind.Return)
            {
                flow = FlowKind.Return;
                return true;
            }
            if (bodyFlow == FlowKind.Break)
                return true;
            foreach (var incrementor in syntax.Incrementors)
            {
                var incOp = GetExpressionOperation(model, incrementor);
                if (incOp is null || !TryEvalExpression(incOp, env, thisValue, out _))
                    return false;
            }
        }
        return false;
    }

    private bool ExecuteWhile(
        WhileStatementSyntax syntax,
        SemanticModel model,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        ITypeSymbol returnType,
        out FlowKind flow,
        ref object? returnValue)
    {
        flow = FlowKind.None;
        while (Step())
        {
            var condOp = GetExpressionOperation(model, syntax.Condition);
            if (condOp is null || !TryEvalExpression(condOp, env, thisValue, out var cond) || cond is not bool flag)
                return false;
            if (!flag)
                return true;
            if (!ExecuteStatement(syntax.Statement, model, env, thisValue, returnType, out var bodyFlow, ref returnValue))
                return false;
            if (bodyFlow == FlowKind.Return)
            {
                flow = FlowKind.Return;
                return true;
            }
            if (bodyFlow == FlowKind.Break)
                return true;
        }
        return false;
    }

    private bool ExecuteDo(
        DoStatementSyntax syntax,
        SemanticModel model,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        ITypeSymbol returnType,
        out FlowKind flow,
        ref object? returnValue)
    {
        flow = FlowKind.None;
        do
        {
            if (!Step())
                return false;
            if (!ExecuteStatement(syntax.Statement, model, env, thisValue, returnType, out var bodyFlow, ref returnValue))
                return false;
            if (bodyFlow == FlowKind.Return)
            {
                flow = FlowKind.Return;
                return true;
            }
            if (bodyFlow == FlowKind.Break)
                return true;
            var condOp = GetExpressionOperation(model, syntax.Condition);
            if (condOp is null || !TryEvalExpression(condOp, env, thisValue, out var cond) || cond is not bool flag)
                return false;
            if (!flag)
                return true;
        } while (true);
    }

    private bool TryEvalExpression(
        IOperation operation,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? value)
    {
        value = null;
        if (!Step())
            return false;
        while (operation is IParenthesizedOperation parenthesized)
            operation = parenthesized.Operand;
        if (operation.Kind == OperationKind.None && operation.Syntax is CheckedExpressionSyntax checkedSyntax)
        {
            var innerOp = GetExpressionOperation(compilation.GetSemanticModel(checkedSyntax.SyntaxTree), checkedSyntax.Expression);
            return innerOp is not null && TryEvalExpression(innerOp, env, thisValue, out value);
        }
        if (operation.ConstantValue is { HasValue: true, Value: not null } constant &&
            operation is not IInvocationOperation)
        {
            value = constant.Value;
            return true;
        }
        return operation switch
        {
            IDefaultValueOperation def when def.Type is not null => TryEvalDefault(def.Type, out value),
            ILocalReferenceOperation local => env.TryGetValue(local.Local, out value),
            IParameterReferenceOperation param => env.TryGetValue(param.Parameter, out value),
            IFieldReferenceOperation field => TryEvalFieldRead(field, env, thisValue, out value),
            IConversionOperation conv => TryEvalConversion(conv, env, thisValue, out value),
            IUnaryOperation unary => TryEvalUnary(unary, env, thisValue, out value),
            IBinaryOperation binary => TryEvalBinary(binary, env, thisValue, out value),
            IConditionalOperation cond => TryEvalConditional(cond, env, thisValue, out value),
            ISimpleAssignmentOperation assign => TryEvalSimpleAssign(assign, env, thisValue, out value),
            ICompoundAssignmentOperation compound => TryEvalCompoundAssign(compound, env, thisValue, out value),
            IIncrementOrDecrementOperation inc => TryEvalIncrement(inc, env, thisValue, out value),
            IInvocationOperation call => TryEvalNestedCall(call, env, thisValue, out value),
            IObjectCreationOperation creation => TryEvalNestedCreation(creation, env, thisValue, out value),
            _ => false
        };
    }

    private static IOperation? GetExpressionOperation(SemanticModel model, ExpressionSyntax expression)
    {
        while (expression is ParenthesizedExpressionSyntax or CheckedExpressionSyntax)
        {
            expression = expression is ParenthesizedExpressionSyntax parenthesized
                ? parenthesized.Expression
                : ((CheckedExpressionSyntax)expression).Expression;
        }
        return model.GetOperation(expression);
    }

    private static bool TryEvalDefault(ITypeSymbol type, out object? value)
    {
        if (TryCreateDefaultValue(type, out var def, 0))
        {
            value = def;
            return true;
        }
        value = null;
        return false;
    }

    private bool TryEvalFieldRead(
        IFieldReferenceOperation field,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? value)
    {
        value = null;
        if (field.Field.IsConst && field.Field.HasConstantValue && field.Field.ConstantValue is not null)
        {
            value = field.Field.ConstantValue;
            return true;
        }
        if (field.Instance is IInstanceReferenceOperation && thisValue is not null)
            return thisValue.Fields.TryGetValue(field.Field, out value);
        if (field.Instance is not null &&
            TryEvalExpression(field.Instance, env, thisValue, out var owner) &&
            owner is StructValue structVal)
        {
            return structVal.Fields.TryGetValue(field.Field, out value);
        }
        return false;
    }

    private bool TryEvalConversion(
        IConversionOperation conv,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? value)
    {
        value = null;
        if (conv.Type is null || conv.OperatorMethod is not null)
            return false;
        if (!TryEvalExpression(conv.Operand, env, thisValue, out var inner) || inner is null)
            return false;
        if (!TryConvertValue(inner, conv.Type, out var converted, conv.IsChecked))
            return false;
        value = converted;
        return true;
    }

    private bool TryEvalUnary(
        IUnaryOperation unary,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? value)
    {
        value = null;
        if (unary.OperatorMethod is not null || unary.Type is null ||
            !TryEvalExpression(unary.Operand, env, thisValue, out var operand) || operand is null)
        {
            return false;
        }
        return unary.OperatorKind switch
        {
            UnaryOperatorKind.Plus => TryConvertValueOut(operand, unary.Type, out value, unary.IsChecked),
            UnaryOperatorKind.Not when operand is bool b => (value = !b) is not null,
            UnaryOperatorKind.Minus => TryNegate(operand, unary.Type, unary.IsChecked, out value),
            UnaryOperatorKind.BitwiseNegation => TryBitwiseNot(operand, unary.Type, out value),
            _ => false
        };
    }

    private static bool TryConvertValueOut(object input, ITypeSymbol targetType, out object? value, bool isChecked = false)
    {
        if (TryConvertValue(input, targetType, out var converted, isChecked))
        {
            value = converted;
            return true;
        }
        value = null;
        return false;
    }

    private bool TryEvalBinary(
        IBinaryOperation binary,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? value)
    {
        value = null;
        if (binary.OperatorMethod is not null || binary.Type is null)
            return false;
        if (binary.OperatorKind is BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.ConditionalOr)
        {
            if (!TryEvalExpression(binary.LeftOperand, env, thisValue, out var lCond) || lCond is not bool leftBool)
                return false;
            if (binary.OperatorKind == BinaryOperatorKind.ConditionalAnd && !leftBool)
            {
                value = false;
                return true;
            }
            if (binary.OperatorKind == BinaryOperatorKind.ConditionalOr && leftBool)
            {
                value = true;
                return true;
            }
            if (!TryEvalExpression(binary.RightOperand, env, thisValue, out var rCond) || rCond is not bool rightBool)
                return false;
            value = rightBool;
            return true;
        }
        if (!TryEvalExpression(binary.LeftOperand, env, thisValue, out var left) || left is null ||
            !TryEvalExpression(binary.RightOperand, env, thisValue, out var right) || right is null)
        {
            return false;
        }
        return TryApplyBinary(binary.OperatorKind, left, right, binary.Type, binary.IsChecked, out value);
    }

    private bool TryEvalConditional(
        IConditionalOperation cond,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? value)
    {
        value = null;
        if (!TryEvalExpression(cond.Condition, env, thisValue, out var test) || test is not bool flag)
            return false;
        var branch = flag ? cond.WhenTrue : cond.WhenFalse;
        return branch is not null && TryEvalExpression(branch, env, thisValue, out value);
    }

    private bool TryEvalSimpleAssign(
        ISimpleAssignmentOperation assign,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? value)
    {
        value = null;
        if (assign.IsRef || !TryEvalExpression(assign.Value, env, thisValue, out var raw) || raw is null)
            return false;
        return TryAssignTarget(assign.Target, raw, env, thisValue, out value);
    }

    private bool TryEvalCompoundAssign(
        ICompoundAssignmentOperation compound,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? value)
    {
        value = null;
        if (compound.OperatorMethod is not null || compound.Target.Type is null)
            return false;
        if (!TryEvalExpression(compound.Target, env, thisValue, out var current) || current is null ||
            !TryEvalExpression(compound.Value, env, thisValue, out var rhs) || rhs is null)
        {
            return false;
        }
        var calcType = compound.Target.Type;
        if (!TryApplyBinary(compound.OperatorKind, current, rhs, calcType, compound.IsChecked, out var computed) || computed is null)
            return false;
        return TryAssignTarget(compound.Target, computed, env, thisValue, out value, compound.IsChecked);
    }

    private bool TryEvalIncrement(
        IIncrementOrDecrementOperation inc,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? value)
    {
        value = null;
        if (inc.OperatorMethod is not null || inc.Target.Type is null ||
            !TryEvalExpression(inc.Target, env, thisValue, out var current) || current is null)
        {
            return false;
        }
        var op = inc.Kind == OperationKind.Increment ? BinaryOperatorKind.Add : BinaryOperatorKind.Subtract;
        if (!TryApplyBinary(op, current, 1, inc.Target.Type, inc.IsChecked, out var next) || next is null)
            return false;
        if (!TryAssignTarget(inc.Target, next, env, thisValue, out var assigned, inc.IsChecked))
            return false;
        value = inc.IsPostfix ? current : assigned;
        return true;
    }

    private static bool TryAssignTarget(
        IOperation target,
        object raw,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? assigned,
        bool isChecked = false)
    {
        assigned = null;
        if (target.Type is null || !TryConvertValue(raw, target.Type, out var converted, isChecked))
            return false;
        switch (target)
        {
            case ILocalReferenceOperation local:
                env[local.Local] = converted;
                assigned = converted;
                return true;
            case IParameterReferenceOperation param:
                env[param.Parameter] = converted;
                assigned = converted;
                return true;
            case IFieldReferenceOperation { Instance: IInstanceReferenceOperation } field when thisValue is not null:
                thisValue.Fields[field.Field] = converted;
                assigned = converted;
                return true;
            default:
                return false;
        }
    }

    private bool TryEvalNestedCall(
        IInvocationOperation call,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? value)
    {
        value = null;
        var method = call.TargetMethod;
        if (!CudaFunctionsMetadata.IsConstevalMethod(method) || !method.IsStatic)
            return false;
        var childEnv = new Dictionary<ISymbol, object>(SymbolEqualityComparer.Default);
        if (!BindArguments(call.Arguments, method, env, thisValue, childEnv))
            return false;
        var executed = ExecuteMethod(method, childEnv, null);
        if (executed.Status != Status.Ok)
            return false;
        value = executed.Value;
        return true;
    }

    private bool TryEvalNestedCreation(
        IObjectCreationOperation creation,
        Dictionary<ISymbol, object> env,
        StructValue? thisValue,
        out object? value)
    {
        value = null;
        if (creation.Constructor is null || !CudaFunctionsMetadata.IsConstevalMethod(creation.Constructor))
            return false;
        var executed = EvaluateConstructor(creation, creation.Constructor, env, thisValue);
        if (executed.Status != Status.Ok)
            return false;
        value = executed.Value;
        return true;
    }

    private static bool TryGetMethodSyntax(IMethodSymbol method, out SyntaxNode syntax)
    {
        var source = method.OriginalDefinition.DeclaringSyntaxReferences.FirstOrDefault();
        if (source is null)
        {
            syntax = null!;
            return false;
        }
        syntax = source.GetSyntax();
        return syntax is BaseMethodDeclarationSyntax;
    }

    private static bool TryCreateDefaultValue(ITypeSymbol type, out object value, int nestingDepth)
    {
        if (nestingDepth > MaxDepth)
        {
            value = null!;
            return false;
        }
        if (type is INamedTypeSymbol { TypeKind: TypeKind.Struct, SpecialType: SpecialType.None } structType)
        {
            if (HasInlineArrayAttribute(structType))
            {
                value = null!;
                return false;
            }
            var nested = new StructValue(structType);
            foreach (var field in structType.GetMembers().OfType<IFieldSymbol>())
            {
                if (field.IsStatic || field.IsConst)
                    continue;
                if (!TryCreateDefaultValue(field.Type, out var fieldDefault, nestingDepth + 1))
                {
                    value = null!;
                    return false;
                }
                nested.Fields[field] = fieldDefault;
            }
            value = nested;
            return true;
        }
        return TryGetDefaultValue(type, out value);
    }

    private static bool TryGetDefaultValue(ITypeSymbol type, out object value)
    {
        value = type.SpecialType switch
        {
            SpecialType.System_Boolean => false,
            SpecialType.System_SByte => (sbyte)0,
            SpecialType.System_Byte => (byte)0,
            SpecialType.System_Int16 => (short)0,
            SpecialType.System_UInt16 => (ushort)0,
            SpecialType.System_Char => '\0',
            SpecialType.System_Int32 => 0,
            SpecialType.System_UInt32 => 0u,
            SpecialType.System_Int64 => 0L,
            SpecialType.System_UInt64 => 0ul,
            SpecialType.System_Single => 0.0f,
            SpecialType.System_Double => 0.0d,
            _ when type is INamedTypeSymbol { TypeKind: TypeKind.Enum, EnumUnderlyingType: { } underlying } =>
                GetDefaultEnum(underlying),
            _ => null!
        };
        return value is not null;
    }

    private static object GetDefaultEnum(INamedTypeSymbol underlying) =>
        TryGetDefaultValue(underlying, out var value) ? value : 0;

    private static bool TryConvertValue(object input, ITypeSymbol targetType, out object output, bool isChecked = false)
    {
        output = null!;
        if (input is StructValue structValue)
        {
            if (SymbolEqualityComparer.Default.Equals(structValue.Type, targetType))
            {
                output = structValue;
                return true;
            }
            return false;
        }
        var effective = targetType is INamedTypeSymbol { TypeKind: TypeKind.Enum, EnumUnderlyingType: { } underlying }
            ? underlying.SpecialType
            : targetType.SpecialType;
        if (effective == SpecialType.System_Boolean)
        {
            if (input is not bool flag)
                return false;
            output = flag;
            return true;
        }
        if (input is bool)
            return false;
        if (effective == SpecialType.System_Single)
        {
            output = ConvertToFloat(input);
            return true;
        }
        if (effective == SpecialType.System_Double)
        {
            output = ConvertToDouble(input);
            return true;
        }
        return TryConvertInteger(input, effective, out output, isChecked);
    }

    private static bool TryConvertInteger(object input, SpecialType target, out object output, bool isChecked)
    {
        output = null!;
        if (input is float f)
            return TryConvertDoubleToInteger(f, target, out output, isChecked);
        if (input is double d)
            return TryConvertDoubleToInteger(d, target, out output, isChecked);
        if (input is ulong u)
            return isChecked ? TryBoxFromULongChecked(u, target, out output) : TryBoxFromULong(u, target, out output);
        var l = Convert.ToInt64(input, CultureInfo.InvariantCulture);
        return isChecked ? TryBoxFromLongChecked(l, target, out output) : TryBoxFromLong(l, target, out output);
    }

    private static bool TryConvertDoubleToInteger(double d, SpecialType target, out object output, bool isChecked)
    {
        output = null!;
        if (!double.IsFinite(d))
            return false;
        if (target == SpecialType.System_UInt64)
        {
            var truncated = Math.Truncate(d);
            if (isChecked && (truncated < 0.0 || truncated >= 18446744073709551616.0))
                return false;
            output = truncated == 0.0 ? 0UL : unchecked((ulong)truncated);
            return true;
        }
        if (target == SpecialType.System_Int64)
        {
            if (isChecked && (d < -9223372036854775808.0 || d >= 9223372036854775808.0))
                return false;
            output = unchecked((long)d);
            return true;
        }
        if (isChecked)
        {
            try
            {
                return TryBoxFromLongChecked(checked((long)d), target, out output);
            }
            catch (OverflowException)
            {
                return false;
            }
        }
        return TryBoxFromLong(unchecked((long)d), target, out output);
    }

    private static bool TryBoxFromLongChecked(long v, SpecialType target, out object output)
    {
        output = null!;
        try
        {
            output = target switch
            {
                SpecialType.System_SByte => checked((sbyte)v),
                SpecialType.System_Byte => checked((byte)v),
                SpecialType.System_Int16 => checked((short)v),
                SpecialType.System_UInt16 => checked((ushort)v),
                SpecialType.System_Char => checked((char)v),
                SpecialType.System_Int32 => checked((int)v),
                SpecialType.System_UInt32 => checked((uint)v),
                SpecialType.System_Int64 => v,
                SpecialType.System_UInt64 => checked((ulong)v),
                _ => null!
            };
            return output is not null;
        }
        catch (OverflowException)
        {
            return false;
        }
    }

    private static bool TryBoxFromULongChecked(ulong v, SpecialType target, out object output)
    {
        output = null!;
        try
        {
            output = target switch
            {
                SpecialType.System_SByte => checked((sbyte)v),
                SpecialType.System_Byte => checked((byte)v),
                SpecialType.System_Int16 => checked((short)v),
                SpecialType.System_UInt16 => checked((ushort)v),
                SpecialType.System_Char => checked((char)v),
                SpecialType.System_Int32 => checked((int)v),
                SpecialType.System_UInt32 => checked((uint)v),
                SpecialType.System_Int64 => checked((long)v),
                SpecialType.System_UInt64 => v,
                _ => null!
            };
            return output is not null;
        }
        catch (OverflowException)
        {
            return false;
        }
    }

    private static bool TryBoxFromLong(long v, SpecialType target, out object output)
    {
        output = target switch
        {
            SpecialType.System_SByte => unchecked((sbyte)v),
            SpecialType.System_Byte => unchecked((byte)v),
            SpecialType.System_Int16 => unchecked((short)v),
            SpecialType.System_UInt16 => unchecked((ushort)v),
            SpecialType.System_Char => unchecked((char)v),
            SpecialType.System_Int32 => unchecked((int)v),
            SpecialType.System_UInt32 => unchecked((uint)v),
            SpecialType.System_Int64 => v,
            SpecialType.System_UInt64 => unchecked((ulong)v),
            _ => null!
        };
        return output is not null;
    }

    private static bool TryBoxFromULong(ulong v, SpecialType target, out object output)
    {
        output = target switch
        {
            SpecialType.System_SByte => unchecked((sbyte)v),
            SpecialType.System_Byte => unchecked((byte)v),
            SpecialType.System_Int16 => unchecked((short)v),
            SpecialType.System_UInt16 => unchecked((ushort)v),
            SpecialType.System_Char => unchecked((char)v),
            SpecialType.System_Int32 => unchecked((int)v),
            SpecialType.System_UInt32 => unchecked((uint)v),
            SpecialType.System_Int64 => unchecked((long)v),
            SpecialType.System_UInt64 => v,
            _ => null!
        };
        return output is not null;
    }

    private static float ConvertToFloat(object input) => input switch
    {
        float f => f,
        double d => (float)d,
        ulong u => u,
        _ => Convert.ToInt64(input, CultureInfo.InvariantCulture)
    };

    private static double ConvertToDouble(object input) => input switch
    {
        float f => f,
        double d => d,
        ulong u => u,
        _ => Convert.ToInt64(input, CultureInfo.InvariantCulture)
    };

    private static bool TryNegate(object operand, ITypeSymbol targetType, bool isChecked, out object? value)
    {
        if (isChecked)
        {
            try
            {
                value = operand switch
                {
                    float f => -f,
                    double d => -d,
                    ulong => null,
                    int i => checked(-i),
                    _ => checked(-Convert.ToInt64(operand, CultureInfo.InvariantCulture))
                };
            }
            catch (OverflowException)
            {
                value = null;
                return false;
            }
        }
        else
        {
            value = operand switch
            {
                float f => -f,
                double d => -d,
                ulong => null,
                _ => unchecked(-Convert.ToInt64(operand, CultureInfo.InvariantCulture))
            };
        }
        if (value is null || !TryConvertValue(value, targetType, out var converted, isChecked))
            return false;
        value = converted;
        return true;
    }

    private static bool TryBitwiseNot(object operand, ITypeSymbol targetType, out object? value)
    {
        value = operand switch
        {
            ulong u => ~u,
            bool or float or double => null,
            _ => ~Convert.ToInt64(operand, CultureInfo.InvariantCulture)
        };
        if (value is null || !TryConvertValue(value, targetType, out var converted))
            return false;
        value = converted;
        return true;
    }

    private static bool TryApplyBinary(
        BinaryOperatorKind kind,
        object left,
        object right,
        ITypeSymbol resultType,
        bool isChecked,
        out object? value)
    {
        value = null;
        if (left is bool lb && right is bool rb)
            return TryApplyBoolBinary(kind, lb, rb, out value);
        if (left is double || right is double)
            return TryApplyDoubleBinary(kind, ConvertToDouble(left), ConvertToDouble(right), resultType, out value);
        if (left is float || right is float)
            return TryApplyFloatBinary(kind, ConvertToFloat(left), ConvertToFloat(right), resultType, out value);
        if (left is ulong || right is ulong || (left is uint && right is uint))
            return TryApplyUnsignedBinary(kind, ToULong(left), ToULong(right), resultType, isChecked, out value);
        return TryApplySignedBinary(kind, ToLong(left), ToLong(right), resultType, isChecked, out value);
    }

    private static bool TryApplyBoolBinary(BinaryOperatorKind kind, bool l, bool r, out object? value)
    {
        value = kind switch
        {
            BinaryOperatorKind.Equals => l == r,
            BinaryOperatorKind.NotEquals => l != r,
            BinaryOperatorKind.And => l & r,
            BinaryOperatorKind.Or => l | r,
            BinaryOperatorKind.ExclusiveOr => l ^ r,
            _ => null
        };
        return value is not null;
    }

    private static bool TryApplyDoubleBinary(
        BinaryOperatorKind kind,
        double l,
        double r,
        ITypeSymbol resultType,
        out object? value)
    {
        value = kind switch
        {
            BinaryOperatorKind.Add => l + r,
            BinaryOperatorKind.Subtract => l - r,
            BinaryOperatorKind.Multiply => l * r,
            BinaryOperatorKind.Divide => l / r,
            BinaryOperatorKind.Remainder => l % r,
            BinaryOperatorKind.Equals => l == r,
            BinaryOperatorKind.NotEquals => l != r,
            BinaryOperatorKind.LessThan => l < r,
            BinaryOperatorKind.LessThanOrEqual => l <= r,
            BinaryOperatorKind.GreaterThan => l > r,
            BinaryOperatorKind.GreaterThanOrEqual => l >= r,
            _ => null
        };
        if (value is null || value is bool)
            return value is not null;
        return TryConvertValueOut(value, resultType, out value);
    }

    private static bool TryApplyFloatBinary(
        BinaryOperatorKind kind,
        float l,
        float r,
        ITypeSymbol resultType,
        out object? value)
    {
        value = kind switch
        {
            BinaryOperatorKind.Add => l + r,
            BinaryOperatorKind.Subtract => l - r,
            BinaryOperatorKind.Multiply => l * r,
            BinaryOperatorKind.Divide => l / r,
            BinaryOperatorKind.Remainder => l % r,
            BinaryOperatorKind.Equals => l == r,
            BinaryOperatorKind.NotEquals => l != r,
            BinaryOperatorKind.LessThan => l < r,
            BinaryOperatorKind.LessThanOrEqual => l <= r,
            BinaryOperatorKind.GreaterThan => l > r,
            BinaryOperatorKind.GreaterThanOrEqual => l >= r,
            _ => null
        };
        if (value is null || value is bool)
            return value is not null;
        return TryConvertValueOut(value, resultType, out value);
    }

    private static bool TryApplyUnsignedBinary(
        BinaryOperatorKind kind,
        ulong l,
        ulong r,
        ITypeSymbol resultType,
        bool isChecked,
        out object? value)
    {
        if (kind is BinaryOperatorKind.Divide or BinaryOperatorKind.Remainder && r == 0)
        {
            value = null;
            return false;
        }
        var is64 = resultType.SpecialType is SpecialType.System_Int64 or SpecialType.System_UInt64;
        var shiftMask = is64 ? 63UL : 31UL;
        if (isChecked && kind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract or BinaryOperatorKind.Multiply)
        {
            if (!TryCheckedUnsignedArithmetic(kind, l, r, is64, out value))
                return false;
        }
        else
        {
            value = kind switch
            {
                BinaryOperatorKind.Add => unchecked(l + r),
                BinaryOperatorKind.Subtract => unchecked(l - r),
                BinaryOperatorKind.Multiply => unchecked(l * r),
                BinaryOperatorKind.Divide => l / r,
                BinaryOperatorKind.Remainder => l % r,
                BinaryOperatorKind.And => l & r,
                BinaryOperatorKind.Or => l | r,
                BinaryOperatorKind.ExclusiveOr => l ^ r,
                BinaryOperatorKind.LeftShift => l << (int)(r & shiftMask),
                BinaryOperatorKind.RightShift or BinaryOperatorKind.UnsignedRightShift => l >> (int)(r & shiftMask),
                BinaryOperatorKind.Equals => l == r,
                BinaryOperatorKind.NotEquals => l != r,
                BinaryOperatorKind.LessThan => l < r,
                BinaryOperatorKind.LessThanOrEqual => l <= r,
                BinaryOperatorKind.GreaterThan => l > r,
                BinaryOperatorKind.GreaterThanOrEqual => l >= r,
                _ => null
            };
        }
        if (value is null || value is bool)
            return value is not null;
        return TryConvertValueOut(value, resultType, out value, isChecked);
    }

    private static bool TryCheckedUnsignedArithmetic(
        BinaryOperatorKind kind,
        ulong l,
        ulong r,
        bool is64,
        out object? value)
    {
        value = null;
        try
        {
            value = (is64, kind) switch
            {
                (true, BinaryOperatorKind.Add) => checked(l + r),
                (true, BinaryOperatorKind.Subtract) => checked(l - r),
                (true, BinaryOperatorKind.Multiply) => checked(l * r),
                (false, BinaryOperatorKind.Add) => checked((uint)l + (uint)r),
                (false, BinaryOperatorKind.Subtract) => checked((uint)l - (uint)r),
                (false, BinaryOperatorKind.Multiply) => checked((uint)l * (uint)r),
                _ => null
            };
            return value is not null;
        }
        catch (OverflowException)
        {
            return false;
        }
    }

    private static bool TryApplySignedBinary(
        BinaryOperatorKind kind,
        long l,
        long r,
        ITypeSymbol resultType,
        bool isChecked,
        out object? value)
    {
        var is64 = resultType.SpecialType is SpecialType.System_Int64 or SpecialType.System_UInt64;
        if (kind is BinaryOperatorKind.Divide or BinaryOperatorKind.Remainder &&
            (r == 0 ||
             (is64 && l == long.MinValue && r == -1) ||
             (isChecked && !is64 && l == int.MinValue && r == -1)))
        {
            value = null;
            return false;
        }
        var shift = (int)(r & (is64 ? 63 : 31));
        if (isChecked && kind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract or BinaryOperatorKind.Multiply)
        {
            if (!TryCheckedSignedArithmetic(kind, l, r, out value))
                return false;
        }
        else
        {
            value = kind switch
            {
                BinaryOperatorKind.Add => unchecked(l + r),
                BinaryOperatorKind.Subtract => unchecked(l - r),
                BinaryOperatorKind.Multiply => unchecked(l * r),
                BinaryOperatorKind.Divide => l / r,
                BinaryOperatorKind.Remainder => l % r,
                BinaryOperatorKind.And => l & r,
                BinaryOperatorKind.Or => l | r,
                BinaryOperatorKind.ExclusiveOr => l ^ r,
                BinaryOperatorKind.LeftShift => l << shift,
                BinaryOperatorKind.RightShift => l >> shift,
                BinaryOperatorKind.UnsignedRightShift => is64 ? unchecked((long)((ulong)l >> shift)) : (long)((uint)l >> shift),
                BinaryOperatorKind.Equals => l == r,
                BinaryOperatorKind.NotEquals => l != r,
                BinaryOperatorKind.LessThan => l < r,
                BinaryOperatorKind.LessThanOrEqual => l <= r,
                BinaryOperatorKind.GreaterThan => l > r,
                BinaryOperatorKind.GreaterThanOrEqual => l >= r,
                _ => null
            };
        }
        if (value is null || value is bool)
            return value is not null;
        return TryConvertValueOut(value, resultType, out value, isChecked);
    }

    private static bool TryCheckedSignedArithmetic(
        BinaryOperatorKind kind,
        long l,
        long r,
        out object? value)
    {
        value = null;
        try
        {
            value = kind switch
            {
                BinaryOperatorKind.Add => checked(l + r),
                BinaryOperatorKind.Subtract => checked(l - r),
                BinaryOperatorKind.Multiply => checked(l * r),
                _ => null
            };
            return value is not null;
        }
        catch (OverflowException)
        {
            return false;
        }
    }

    private static long ToLong(object value) => value is ulong u
        ? unchecked((long)u)
        : Convert.ToInt64(value, CultureInfo.InvariantCulture);

    private static ulong ToULong(object value) => value is ulong u
        ? u
        : unchecked((ulong)Convert.ToInt64(value, CultureInfo.InvariantCulture));
}
