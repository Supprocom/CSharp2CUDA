using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaOperationLowerer
{
    private HashSet<ITypeSymbol>? recordedFunctionsHeaderTypes;
    private Dictionary<IMethodSymbol, bool>? constevalCtorCache;

    private void RecordFunctionsTypeHeaders(ITypeSymbol? type)
    {
        if (type is null)
            return;
        while (type is IPointerTypeSymbol pointer)
            type = pointer.PointedAtType;
        if (type.SpecialType != SpecialType.None || type is not INamedTypeSymbol named)
            return;
        var ns = named.ContainingNamespace;
        if (ns is null)
            return;
        if (!CudaFunctionsMetadata.IsFunctionsNamespace(ns) &&
            !(named.ContainingType is null &&
              named.Name is "Half" or "Memory" or "ReadOnlyMemory" &&
              string.Equals(ns.Name, "System", StringComparison.Ordinal) &&
              ns.ContainingNamespace is { IsGlobalNamespace: true }))
        {
            return;
        }
        recordedFunctionsHeaderTypes ??= new HashSet<ITypeSymbol>(ReferenceEqualityComparer.Instance);
        if (recordedFunctionsHeaderTypes.Add(named))
            plan.RecordFunctionsTypeHeaders(named);
    }

    private bool TryLowerConstevalInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        out CudaExpressionIr result)
    {
        result = null!;
        if (!CudaFunctionsMetadata.IsConstevalMethod(targetMethod))
            return false;
        var evaluator = new CudaConstevalEvaluator(semanticModel.Compilation);
        var evaluated = evaluator.EvaluateInvocation(invocation, targetMethod);
        result = FormatConstevalResult(evaluated, targetMethod, invocation.Syntax);
        return true;
    }

    private bool TryLowerConstevalObjectCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        out CudaExpressionIr result)
    {
        result = null!;
        var ctor = creation.Constructor;
        if (ctor is null || ctor.IsImplicitlyDeclared || !IsConstevalConstructor(ctor))
            return false;
        var evaluator = new CudaConstevalEvaluator(semanticModel.Compilation);
        var evaluated = evaluator.EvaluateConstructor(creation, ctor);
        RecordFunctionsTypeHeaders(structure);
        result = FormatConstevalResult(evaluated, ctor, creation.Syntax);
        return true;
    }

    private bool IsConstevalConstructor(IMethodSymbol constructor)
    {
        var cache = constevalCtorCache ??=
            new Dictionary<IMethodSymbol, bool>(ReferenceEqualityComparer.Instance);
        if (cache.TryGetValue(constructor, out var cached))
            return cached;
        var isConsteval = CudaFunctionsMetadata.IsConstevalMethod(constructor);
        cache[constructor] = isConsteval;
        return isConsteval;
    }

    private CudaExpressionIr FormatConstevalResult(
        CudaConstevalEvaluator.Result evaluated,
        IMethodSymbol targetMethod,
        SyntaxNode locationSyntax)
    {
        if (evaluated.Status == CudaConstevalEvaluator.Status.NonConstantArgument)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidTemplateArgument,
                locationSyntax.GetLocation(),
                targetMethod.Name));
            return InvalidExpression(locationSyntax);
        }
        if (evaluated.Status != CudaConstevalEvaluator.Status.Ok)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                locationSyntax.GetLocation(),
                targetMethod.Name));
            return InvalidExpression(locationSyntax);
        }
        if (evaluated.Value is CudaConstevalEvaluator.StructValue structValue)
        {
            if (TryFormatConstevalStruct(structValue, locationSyntax, out var formatted))
                return ValueExpression(new CudaValueIr(formatted, structValue.Type, CudaEffectIr.None, true, locationSyntax));
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                locationSyntax.GetLocation(),
                targetMethod.Name));
            return InvalidExpression(locationSyntax);
        }
        var targetType = ResolveType(evaluated.Type) ?? evaluated.Type;
        RecordFunctionsTypeHeaders(targetType);
        return ValueExpression(new CudaValueIr(
            FormatConstant(evaluated.Value, targetType),
            targetType,
            CudaEffectIr.None,
            true,
            locationSyntax));
    }

    private bool TryFormatConstevalStruct(
        CudaConstevalEvaluator.StructValue structValue,
        SyntaxNode locationSyntax,
        out string formatted)
    {
        formatted = string.Empty;
        if (CudaConstevalEvaluator.HasInlineArrayAttribute(structValue.Type))
            return false;
        var typeName = FormatType(structValue.Type, false, locationSyntax);
        var fields = GetOrderedInstanceFields(structValue.Type);
        var values = new List<string>(fields.Length);
        foreach (var field in fields)
        {
            if (structValue.Fields.TryGetValue(field, out var fieldVal))
            {
                if (fieldVal is CudaConstevalEvaluator.StructValue nested)
                {
                    if (!TryFormatConstevalStruct(nested, locationSyntax, out var nestedFormatted))
                        return false;
                    values.Add(nestedFormatted);
                }
                else
                {
                    values.Add(FormatConstant(fieldVal, field.Type));
                }
            }
            else if (field.Type.TypeKind == TypeKind.Struct && field.Type.SpecialType == SpecialType.None)
            {
                values.Add($"{FormatType(field.Type, false, locationSyntax)}{{}}");
            }
            else
            {
                values.Add("0");
            }
        }
        formatted = $"{typeName}{{ {JoinArguments(values)} }}";
        return true;
    }

    private IFieldSymbol[] GetOrderedInstanceFields(INamedTypeSymbol type)
    {
        if (plan.TryGetStruct(type, out var structPlan))
        {
            var planned = new IFieldSymbol[structPlan.Fields.Count];
            var plannedIndex = 0;
            foreach (ref readonly var field in CollectionsMarshal.AsSpan(structPlan.Fields))
                planned[plannedIndex++] = field.Symbol;
            return planned;
        }
        var members = type.GetMembers();
        var fields = new List<IFieldSymbol>(members.Length);
        foreach (var member in members)
        {
            if (member is IFieldSymbol { IsStatic: false, IsConst: false } field)
                fields.Add(field);
        }
        return [.. fields];
    }

    private bool TryLowerFunctionsValueCtor(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        out CudaExpressionIr result)
    {
        result = null!;
        if (creation.Initializer is not null ||
            structure.IsGenericType ||
            structure.TypeKind != TypeKind.Struct ||
            !CudaFunctionsMetadata.IsFunctionsNamespace(structure.ContainingNamespace) ||
            !CudaFunctionsMetadata.IsFunctionsBuiltInValueCtorType(structure, out var cudaType))
        {
            return false;
        }
        RecordFunctionsTypeHeaders(structure);
        if (creation.Arguments.IsEmpty)
        {
            result = ValueExpression(new CudaValueIr(
                $"{cudaType}()",
                structure,
                CudaEffectIr.None,
                false,
                creation.Syntax));
            return true;
        }
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        string argsCode;
        if (ArePositionalValueCtorArguments(creation))
        {
            argsCode = LowerPositionalValueCtorArguments(creation.Arguments, creation.Syntax, ref prefix);
        }
        else
        {
            var ordered = OrderArgumentsBySpan(creation.Arguments);
            var args = new string?[creation.Constructor?.Parameters.Length ?? ordered.Length];
            foreach (var argument in ordered)
            {
                var ordinal = argument.Parameter?.Ordinal ?? 0;
                args[ordinal] = LowerFunctionsValueCtorArgument(argument, creation.Syntax, ref prefix);
            }
            argsCode = JoinNullableArray(CompactNonNull(args));
        }
        result = new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr(
                $"{cudaType}({argsCode})",
                structure,
                CudaEffectIr.None,
                false,
                creation.Syntax));
        return true;
    }

    private static bool ArePositionalValueCtorArguments(IObjectCreationOperation creation)
    {
        var arguments = creation.Arguments;
        if (arguments.Length is < 1 or > 4 ||
            creation.Constructor is not { } constructor ||
            constructor.Parameters.Length != arguments.Length)
        {
            return false;
        }
        if (arguments.Length == 1)
            return arguments[0].Parameter?.Ordinal == 0;
        var previousSpan = int.MinValue;
        for (var index = 0; index < arguments.Length; index++)
        {
            var argument = arguments[index];
            if (argument.Parameter?.Ordinal != index)
                return false;
            var spanStart = argument.Syntax.SpanStart;
            if (spanStart < previousSpan)
                return false;
            previousSpan = spanStart;
        }
        return true;
    }

    private string LowerPositionalValueCtorArguments(
        ImmutableArray<IArgumentOperation> arguments,
        SyntaxNode locationSyntax,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        var a0 = LowerFunctionsValueCtorArgument(arguments[0], locationSyntax, ref prefix);
        if (arguments.Length == 1)
            return a0;
        var a1 = LowerFunctionsValueCtorArgument(arguments[1], locationSyntax, ref prefix);
        if (arguments.Length == 2)
            return $"{a0}, {a1}";
        var a2 = LowerFunctionsValueCtorArgument(arguments[2], locationSyntax, ref prefix);
        if (arguments.Length == 3)
            return $"{a0}, {a1}, {a2}";
        var a3 = LowerFunctionsValueCtorArgument(arguments[3], locationSyntax, ref prefix);
        return $"{a0}, {a1}, {a2}, {a3}";
    }

    private string LowerFunctionsValueCtorArgument(
        IArgumentOperation argument,
        SyntaxNode locationSyntax,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        var value = MaterializeFunctionsLazy(LowerOperation(argument.Value), ref prefix).Code;
        var paramType = argument.Parameter?.Type;
        if (paramType is not null && TryFormatPrimitiveSpecialType(paramType.SpecialType) is { } primitiveType)
            return $"(({primitiveType})({value}))";
        var resolvedParam = paramType is not null ? ResolveType(paramType) ?? paramType : null;
        RecordFunctionsTypeHeaders(resolvedParam ?? ResolveType(argument.Value.Type));
        if (resolvedParam is not null && CudaFunctionsMetadata.IsScalarOrCLongCastType(paramType))
        {
            var castType = FormatType(resolvedParam, false, locationSyntax);
            return $"(({castType})({value}))";
        }
        return value;
    }

    private static string?[] CompactNonNull(string?[] items)
    {
        var count = 0;
        foreach (var item in items)
        {
            if (item is not null)
                count++;
        }
        if (count == items.Length)
            return items;
        var result = new string?[count];
        var next = 0;
        foreach (var item in items)
        {
            if (item is not null)
                result[next++] = item;
        }
        return result;
    }

    private bool TryLowerFunctionsExtendedConversion(
        IConversionOperation conversion,
        IMethodSymbol method,
        bool hasCudaName,
        string cudaName,
        out CudaExpressionIr result)
    {
        result = null!;
        string? explicitTarget = null;
        if (hasCudaName && CudaFunctionsMetadata.TryParseOperatorConversionType(cudaName, out var parsed))
            explicitTarget = parsed;
        if (explicitTarget is null &&
            !CudaFunctionsMetadata.IsFunctionsBuiltInOperatorType(method.ContainingType) &&
            !CudaFunctionsMetadata.IsFunctionsRawHalfConversion(method))
        {
            return false;
        }
        if (explicitTarget is not null &&
            HasTypeParameterNamed(method.ContainingType.OriginalDefinition.TypeParameters, explicitTarget))
        {
            explicitTarget = null;
        }
        var resolvedTarget = conversion.Type is { SpecialType: not SpecialType.None }
            ? conversion.Type
            : ResolveType(conversion.Type) ?? conversion.Type!;
        var operandType = conversion.Operand.Type;
        if (operandType is { SpecialType: SpecialType.None })
            RecordFunctionsTypeHeaders(ResolveType(operandType));
        if (resolvedTarget.SpecialType == SpecialType.None)
            RecordFunctionsTypeHeaders(resolvedTarget);
        var targetType = explicitTarget ?? FormatType(resolvedTarget, false, conversion.Syntax);
        var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(conversion.Operand));
        result = new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                $"static_cast<{targetType}>({value})",
                conversion.Type,
                CudaEffectIr.None,
                false,
                conversion.Syntax));
        return true;
    }

    private static string? TryGetFunctionsBuiltInBinaryOperator(BinaryOperatorKind kind) => kind switch
    {
        BinaryOperatorKind.Add => "+",
        BinaryOperatorKind.Subtract => "-",
        BinaryOperatorKind.Multiply => "*",
        BinaryOperatorKind.Divide => "/",
        BinaryOperatorKind.Remainder => "%",
        BinaryOperatorKind.And => "&",
        BinaryOperatorKind.Or => "|",
        BinaryOperatorKind.ExclusiveOr => "^",
        BinaryOperatorKind.LeftShift => "<<",
        BinaryOperatorKind.RightShift => ">>",
        BinaryOperatorKind.Equals => "==",
        BinaryOperatorKind.NotEquals => "!=",
        BinaryOperatorKind.LessThan => "<",
        BinaryOperatorKind.LessThanOrEqual => "<=",
        BinaryOperatorKind.GreaterThan => ">",
        BinaryOperatorKind.GreaterThanOrEqual => ">=",
        _ => null
    };

    private bool TryLowerFunctionsBuiltInBinary(IBinaryOperation binary, out CudaExpressionIr result)
    {
        result = null!;
        if (binary.OperatorMethod is not { MethodKind: MethodKind.UserDefinedOperator } opMethod ||
            !CudaFunctionsMetadata.IsFunctionsNamespace(opMethod.ContainingType?.ContainingNamespace) ||
            TryGetFunctionsBuiltInBinaryOperator(binary.OperatorKind) is not { } op ||
            !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(opMethod))
        {
            return false;
        }
        var leftType = binary.LeftOperand.Type;
        if (leftType is { SpecialType: SpecialType.None })
            RecordFunctionsTypeHeaders(ResolveType(leftType));
        var rightType = binary.RightOperand.Type;
        if (rightType is { SpecialType: SpecialType.None } && !ReferenceEquals(rightType, leftType))
            RecordFunctionsTypeHeaders(ResolveType(rightType));
        if (binary.Type is { SpecialType: SpecialType.None } &&
            !ReferenceEquals(binary.Type, leftType) &&
            !ReferenceEquals(binary.Type, rightType))
        {
            RecordFunctionsTypeHeaders(ResolveType(binary.Type));
        }
        var prefix = LowerBinaryOperands(binary.LeftOperand, binary.RightOperand, out var left, out var right);
        result = new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                $"(({left.Code}) {op} ({right.Code}))",
                binary.Type,
                CudaEffectIr.None,
                false,
                binary.Syntax));
        return true;
    }

    private bool TryLowerFunctionsBuiltInUnary(IUnaryOperation unary, out CudaExpressionIr result)
    {
        result = null!;
        if (unary.OperatorMethod is not { MethodKind: MethodKind.UserDefinedOperator } opMethod ||
            !CudaFunctionsMetadata.IsFunctionsNamespace(opMethod.ContainingType?.ContainingNamespace) ||
            !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(opMethod))
        {
            return false;
        }
        var op = unary.OperatorKind switch
        {
            UnaryOperatorKind.Plus => "+",
            UnaryOperatorKind.Minus => "-",
            UnaryOperatorKind.BitwiseNegation => "~",
            UnaryOperatorKind.Not => "!",
            _ => null
        };
        if (op is null)
            return false;
        var operandType = unary.Operand.Type;
        if (operandType is { SpecialType: SpecialType.None })
            RecordFunctionsTypeHeaders(ResolveType(operandType));
        if (unary.Type is { SpecialType: SpecialType.None } && !ReferenceEquals(unary.Type, operandType))
            RecordFunctionsTypeHeaders(ResolveType(unary.Type));
        var (prefix, operandCode) = MaterializeFunctionsSingle(LowerOperation(unary.Operand));
        result = new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                $"({op}({operandCode}))",
                unary.Type,
                CudaEffectIr.None,
                false,
                unary.Syntax));
        return true;
    }

    private CudaExpressionIr LowerFunctionsNewArray(IInvocationOperation invocation, IMethodSymbol targetMethod)
    {
        var location = invocation.Syntax.GetLocation();
        var countArg = FindArgumentByOrdinal(invocation.Arguments, 0)?.Value;
        if (countArg is null)
        {
            ReportUnsupported(invocation.Syntax);
            return InvalidExpression(location);
        }
        var elementType = ResolveType(targetMethod.TypeArguments[0]) ?? targetMethod.TypeArguments[0];
        RecordFunctionsTypeHeaders(elementType);
        plan.RequireArrayViews();
        var elemTypeName = FormatType(elementType, false, location);
        var loweredCount = LowerOperation(countArg);
        var (prefix, countCode) = countArg.ConstantValue.HasValue || loweredCount.Value.IsSimple
            ? MaterializeFunctionsSingle(loweredCount)
            : DeclareFunctionsTemporary(
                loweredCount.Prefix,
                FormatType(ResolveType(countArg.Type) ?? countArg.Type!, false, location),
                loweredCount.Value);
        if (countArg.ConstantValue is { HasValue: true, Value: int constCount })
        {
            if (constCount < 0)
                prefix = AppendPrefix(prefix, new CudaTrapStatementIr(location));
        }
        else
        {
            prefix = AppendPrefix(
                prefix,
                new CudaIfStatementIr(
                    ValueExpression(new CudaValueIr($"({countCode} < 0)", BoolType, CudaEffectIr.None, false, location)),
                    new CudaTrapStatementIr(location),
                    null,
                    location));
        }
        return new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                $"csharp2cuda_array_view<{elemTypeName}>(new {elemTypeName}[{countCode}], {countCode}, false)",
                invocation.Type,
                CudaEffectIr.Call,
                false,
                location)
            {
                ViewMutability = CudaViewMutability.Writable
            });
    }

    private CudaExpressionIr LowerFunctionsDeleteArray(IInvocationOperation invocation, IMethodSymbol targetMethod)
    {
        var blockArg = FindArgumentByOrdinal(invocation.Arguments, 0)?.Value;
        if (blockArg is null)
        {
            ReportUnsupported(invocation.Syntax);
            return InvalidExpression(invocation.Syntax);
        }
        var elementType = ResolveType(targetMethod.TypeArguments[0]) ?? targetMethod.TypeArguments[0];
        RecordFunctionsTypeHeaders(elementType);
        plan.RequireArrayViews();
        var (prefix, viewCode) = MaterializeFunctionsSingle(LowerOperation(blockArg));
        return new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                $"delete[] (({viewCode}).data)",
                invocation.Type,
                CudaEffectIr.Call,
                false,
                invocation.Syntax));
    }

    private bool TryLowerFunctionsBuiltInCompound(
        ICompoundAssignmentOperation assignment,
        string target,
        string currentCode,
        string valueCode,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        out CudaExpressionIr result)
    {
        result = null!;
        if (assignment.OperatorMethod is not { MethodKind: MethodKind.UserDefinedOperator } opMethod ||
            !CudaFunctionsMetadata.IsFunctionsNamespace(opMethod.ContainingType?.ContainingNamespace) ||
            TryGetFunctionsBuiltInBinaryOperator(assignment.OperatorKind) is not { } op ||
            !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(opMethod))
        {
            return false;
        }
        var targetType = assignment.Target.Type;
        if (targetType is { SpecialType: SpecialType.None })
            RecordFunctionsTypeHeaders(ResolveType(targetType));
        if (assignment.Value.Type is { SpecialType: SpecialType.None } &&
            !ReferenceEquals(assignment.Value.Type, targetType))
        {
            RecordFunctionsTypeHeaders(ResolveType(assignment.Value.Type));
        }
        result = new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target} = (({currentCode}) {op} ({valueCode})))",
                assignment.Type,
                CudaEffectIr.Read | CudaEffectIr.Write,
                false,
                assignment.Syntax));
        return true;
    }

    private bool TryLowerFunctionsBuiltInIncrement(
        IIncrementOrDecrementOperation increment,
        string target,
        bool holdsReadOnlyPointer,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        out CudaExpressionIr result)
    {
        result = null!;
        if (increment.OperatorMethod is not { MethodKind: MethodKind.UserDefinedOperator } opMethod ||
            !CudaFunctionsMetadata.IsFunctionsNamespace(opMethod.ContainingType?.ContainingNamespace) ||
            !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(opMethod))
        {
            return false;
        }
        if (increment.Target.Type is { SpecialType: SpecialType.None })
            RecordFunctionsTypeHeaders(ResolveType(increment.Target.Type));
        var op = increment.Kind == OperationKind.Increment ? "++" : "--";
        var code = increment.IsPostfix ? $"({target}){op}" : $"{op}({target})";
        result = new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                code,
                increment.Type,
                CudaEffectIr.Read | CudaEffectIr.Write,
                false,
                increment.Syntax)
            {
                PointsToReadOnly = holdsReadOnlyPointer
            });
        return true;
    }

    private bool TryLowerRuntimeStackAllocDeclaration(
        LocalDeclarationStatementSyntax syntax,
        out CudaStatementGroupIr result)
    {
        result = null!;
        if (syntax.Declaration.Variables.Count != 1)
            return false;
        var variable = syntax.Declaration.Variables[0];
        if (variable.Initializer?.Value is not StackAllocArrayCreationExpressionSyntax
            {
                Initializer: null,
                Type: ArrayTypeSyntax
                {
                    ElementType: var stackElement,
                    RankSpecifiers: [{ Sizes: [var stackSize] }]
                }
            } ||
            stackSize is OmittedArraySizeExpressionSyntax ||
            syntax.Declaration.Type is IdentifierNameSyntax { Identifier.ValueText: "var" } ||
            GetDeclaredLocalSymbol(variable) is not { } local ||
            !plan.TryGetFixedArrayElementType(local.Type, out var elementType, out var readOnly) ||
            !SymbolEqualityComparer.Default.Equals(semanticModel.GetTypeInfo(stackElement).Type, elementType) ||
            plan.TryEvaluateInt(stackSize, semanticModel, out _))
        {
            return false;
        }
        if (IsInsideLoop(syntax))
        {
            ReportUnsupported(syntax);
            result = new CudaStatementGroupIr([], syntax.GetLocation());
            return true;
        }
        result = BuildRuntimeStackAllocStatements(syntax, local, elementType, readOnly, stackElement, stackSize);
        return true;
    }

    private static bool IsInsideLoop(SyntaxNode node)
    {
        for (var current = node.Parent; current is not null; current = current.Parent)
        {
            if (current is LocalFunctionStatementSyntax or AnonymousFunctionExpressionSyntax or BaseMethodDeclarationSyntax)
                return false;
            if (current is ForStatementSyntax or CommonForEachStatementSyntax or WhileStatementSyntax or DoStatementSyntax)
                return true;
        }
        return false;
    }

    private CudaStatementGroupIr BuildRuntimeStackAllocStatements(
        LocalDeclarationStatementSyntax syntax,
        ILocalSymbol local,
        ITypeSymbol elementType,
        bool readOnly,
        TypeSyntax stackElement,
        ExpressionSyntax stackSize)
    {
        var location = syntax.GetLocation();
        var loweredSize = LowerExpression(stackSize);
        var boolType = BoolType;
        var countName = NewTemporaryName();
        var countDecl = new CudaVariableDeclarationStatementIr(
            "int",
            countName,
            loweredSize.Value,
            false,
            loweredSize.Value.Location);
        var trapCheck = new CudaIfStatementIr(
            ValueExpression(new CudaValueIr($"({countName} < 0)", boolType, CudaEffectIr.None, false, location)),
            new CudaTrapStatementIr(location),
            null,
            location);
        var resolvedElement = ResolveType(elementType) ?? elementType;
        RecordFunctionsTypeHeaders(resolvedElement);
        plan.RequireSystemHeader("<alloca.h>");
        var elemTypeName = FormatType(resolvedElement, false, stackElement.GetLocation());
        var ptrName = NewTemporaryName() + "_alloca";
        var bytesExpr = $"((size_t)({countName})) * sizeof({elemTypeName})";
        var allocaDecl = new CudaVariableDeclarationStatementIr(
            $"{elemTypeName}*",
            ptrName,
            new CudaValueIr($"(({elemTypeName}*)alloca({bytesExpr}))", null, CudaEffectIr.Call, false, location),
            false,
            location);
        var binding = CreateRuntimeStackAllocBinding(local, elemTypeName, ptrName, countName, readOnly, location);
        ImmutableArray<CudaStatementIr> body = CudaEmissionPlan.IsSkipLocalsInit(local)
            ? [countDecl, trapCheck, allocaDecl, binding]
            : [
                countDecl,
                trapCheck,
                allocaDecl,
                new CudaIfStatementIr(
                    ValueExpression(new CudaValueIr($"({countName} > 0)", boolType, CudaEffectIr.None, false, location)),
                    new CudaExpressionStatementIr(
                        ValueExpression(new CudaValueIr($"memset({ptrName}, 0, {bytesExpr})", null, CudaEffectIr.Call, false, location)),
                        location),
                    null,
                    location),
                binding
            ];
        return new CudaStatementGroupIr(ConcatPrefix(loweredSize.Prefix, body), location);
    }

    private CudaVariableDeclarationStatementIr CreateRuntimeStackAllocBinding(
        ILocalSymbol local,
        string elemTypeName,
        string ptrName,
        string countName,
        bool readOnly,
        Location location)
    {
        if (local.Type is IPointerTypeSymbol)
        {
            return new CudaVariableDeclarationStatementIr(
                $"{elemTypeName}*",
                plan.GetIdentifier(local),
                new CudaValueIr(ptrName, local.Type, CudaEffectIr.None, false, location),
                false,
                location);
        }
        plan.RequireArrayViews();
        var viewName = readOnly ? "csharp2cuda_readonly_array_view" : "csharp2cuda_array_view";
        var mutability = readOnly ? CudaViewMutability.ReadOnly : CudaViewMutability.Writable;
        viewMutabilities[local] = mutability;
        return new CudaVariableDeclarationStatementIr(
            $"{viewName}<{elemTypeName}>",
            plan.GetIdentifier(local),
            new CudaValueIr(
                $"{viewName}<{elemTypeName}>({ptrName}, {countName}, false)",
                local.Type,
                CudaEffectIr.None,
                false,
                location)
            {
                ViewMutability = mutability
            },
            false,
            location);
    }

    private bool TryLowerUtf8StringLiteral(IOperation operation, out CudaExpressionIr result)
    {
        result = null!;
        if (!operation.Syntax.IsKind(SyntaxKind.Utf8StringLiteralExpression) ||
            operation.Syntax is not LiteralExpressionSyntax literal)
        {
            return false;
        }
        var location = literal.GetLocation();
        var bytes = Encoding.UTF8.GetBytes(literal.Token.ValueText);
        var arrayName = NewTemporaryName() + "_utf8";
        var arrayLength = bytes.Length == 0 ? 1 : bytes.Length;
        var initializer = FormatUtf8ByteInitializer(bytes);
        var byteArrayDecl = new CudaVariableDeclarationStatementIr(
            "static const unsigned char",
            $"{arrayName}[{arrayLength.ToString(CultureInfo.InvariantCulture)}]",
            new CudaValueIr(initializer, null, CudaEffectIr.None, true, location),
            false,
            location);
        plan.RequireArrayViews();
        var spanType = operation.Type ??
            (plan.CompilationAnalysis is { } analysis
                ? analysis.Catalog.ReadOnlySpanType
                : semanticModel.Compilation.GetTypeByMetadataName("System.ReadOnlySpan`1"))
                ?.Construct(semanticModel.Compilation.GetSpecialType(SpecialType.System_Byte));
        var lenText = bytes.Length.ToString(CultureInfo.InvariantCulture);
        result = new CudaExpressionIr(
            [byteArrayDecl],
            new CudaValueIr(
                $"csharp2cuda_readonly_array_view<unsigned char>({arrayName}, {lenText}, false)",
                spanType,
                CudaEffectIr.None,
                false,
                location)
            {
                ViewMutability = CudaViewMutability.ReadOnly
            });
        return true;
    }

    private string FormatFunctionsStaticCallee(IMethodSymbol targetMethod, string callName)
    {
        if (!targetMethod.IsStatic ||
            targetMethod.ContainingType is not { IsStatic: false } containingType ||
            callName.Contains("::", StringComparison.Ordinal))
        {
            return callName;
        }
        if (containingType.TypeKind == TypeKind.Struct && CudaFunctionsMetadata.IsBarrierType(containingType))
        {
            plan.RequireSystemHeader("<cuda/barrier>");
            return $"cuda::barrier<cuda::thread_scope_block>::{callName}";
        }
        if (CudaFunctionsMetadata.TryGetBuiltInTypeName(containingType, out var ownerName) &&
            !ownerName.Contains('<', StringComparison.Ordinal) &&
            ownerName is not (
                "cuda::pipeline" or
                "cuda::pipeline_shared_state" or
                "cuda::binary_semaphore" or
                "cuda::counting_semaphore" or
                "cuda::aligned_size_t"))
        {
            CudaFunctionsMetadata.CollectHeadersForTypeName(ownerName, plan);
            return $"{ownerName}::{callName}";
        }
        return callName;
    }

    private CudaExpressionIr FinalizeFunctionsCallResult(
        IMethodSymbol targetMethod,
        ITypeSymbol? resultType,
        string callCode,
        string? spanViewCode,
        CudaViewMutability spanViewMutability,
        bool preserveReference,
        ImmutableArray<CudaStatementIr>.Builder? prefix,
        SyntaxNode locationSyntax)
    {
        if (spanViewCode is not null && resultType is not null && plan.IsArrayViewType(resultType))
            return WrapFunctionsSpanViewResult(resultType, callCode, spanViewCode, spanViewMutability, prefix, locationSyntax);
        if (targetMethod.ReturnsByRef || targetMethod.ReturnsByRefReadonly)
        {
            if (preserveReference)
                resultType = GetPointerType(targetMethod.ReturnType);
            else
                callCode = $"*({callCode})";
        }
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr(callCode, resultType, CudaEffectIr.Call, false, locationSyntax)
            {
                PointsToReadOnly = preserveReference && targetMethod.ReturnsByRefReadonly
            });
    }

    private CudaExpressionIr WrapFunctionsSpanViewResult(
        ITypeSymbol resultType,
        string callCode,
        string spanViewCode,
        CudaViewMutability spanViewMutability,
        ImmutableArray<CudaStatementIr>.Builder? prefix,
        SyntaxNode locationSyntax)
    {
        var isReadOnlyView = (plan.IsSpanType(resultType, out var readOnlySpan) && readOnlySpan) ||
            spanViewMutability == CudaViewMutability.ReadOnly;
        var elementSymbol = resultType is IArrayTypeSymbol arrayResult
            ? arrayResult.ElementType
            : ((INamedTypeSymbol)resultType).TypeArguments[0];
        var elemType = FormatType(elementSymbol, false, locationSyntax);
        plan.RequireArrayViews();
        var viewTypeName = isReadOnlyView ? "csharp2cuda_readonly_array_view" : "csharp2cuda_array_view";
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr($"{viewTypeName}<{elemType}>({callCode}, {spanViewCode}.length)", resultType, CudaEffectIr.Call, false, locationSyntax)
            {
                ViewMutability = isReadOnlyView ? CudaViewMutability.ReadOnly : CudaViewMutability.Writable
            });
    }

    private string? TryGetPipelineStateLocalTypeName(
        ILocalSymbol local,
        ExpressionSyntax? initializerSyntax,
        Location location,
        IOperation? initializerOperation = null)
    {
        if (initializerSyntax is not null)
        {
            var stateOperation = initializerOperation ?? GetOperation(initializerSyntax);
            while (stateOperation is IParenthesizedOperation parenthesizedStateOp)
                stateOperation = parenthesizedStateOp.Operand;
            if (stateOperation is IObjectCreationOperation stateCreation)
            {
                var stateType = FormatPipelineSharedStateTypeName(stateCreation, location, out _);
                (functionsPipelineStateTypes ??= new Dictionary<ILocalSymbol, string>(SymbolEqualityComparer.Default))[local] = stateType;
                return stateType;
            }
            if (stateOperation is ILocalReferenceOperation { Local: var prev } &&
                functionsPipelineStateTypes is not null &&
                functionsPipelineStateTypes.TryGetValue(prev, out var prevType))
            {
                functionsPipelineStateTypes[local] = prevType;
                return prevType;
            }
        }
        return FormatType(local.Type, false, location);
    }

    private string TryGetAtomicRefLocalTypeName(
        ILocalSymbol local,
        ExpressionSyntax? initializerSyntax,
        Location location,
        IOperation? initializerOperation = null)
    {
        if (initializerSyntax is not null)
        {
            var operation = initializerOperation ?? GetOperation(initializerSyntax);
            while (operation is IParenthesizedOperation parenthesizedOp)
                operation = parenthesizedOp.Operand;
            if (operation is IObjectCreationOperation creation &&
                CudaFunctionsMetadata.IsAtomicRefCtor(creation.Constructor))
            {
                var createdType = FormatAtomicRefTypeName(creation, (INamedTypeSymbol)local.Type, location, out _);
                (functionsAtomicRefTypes ??= new Dictionary<ILocalSymbol, string>(SymbolEqualityComparer.Default))[local] = createdType;
                return createdType;
            }
            if (operation is ILocalReferenceOperation { Local: var source } &&
                functionsAtomicRefTypes is not null &&
                functionsAtomicRefTypes.TryGetValue(source, out var sourceType))
            {
                functionsAtomicRefTypes[local] = sourceType;
                return sourceType;
            }
            ReportUnsupported(initializerSyntax);
            return FormatType(local.Type, false, location);
        }
        var defaultType = FormatType(local.Type, false, location);
        (functionsAtomicRefTypes ??= new Dictionary<ILocalSymbol, string>(SymbolEqualityComparer.Default))[local] = defaultType;
        return defaultType;
    }

    private string LowerFunctionsTemplateConstructorArgument(
        IOperation operation,
        IParameterSymbol parameter,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        while (operation is IParenthesizedOperation parenthesized)
            operation = parenthesized.Operand;
        var isDirectCreation = operation is IObjectCreationOperation creation &&
            CudaFunctionsMetadata.HasTemplateArgumentParameters(creation.Constructor);
        var isTrackedStructLocal = !parameter.Type.IsReferenceType &&
            operation is ILocalReferenceOperation { Local: var local } &&
            functionsTemplateLocalTypes is not null &&
            functionsTemplateLocalTypes.ContainsKey(local);
        if (parameter.RefKind == RefKind.None && (isDirectCreation || isTrackedStructLocal))
            return MaterializeFunctionsLazy(LowerOperation(operation), ref prefix).Code;
        ReportUnsupported(operation.Syntax);
        return "csharp2cuda_invalid";
    }

    private string TryGetFunctionsTemplateLocalTypeName(
        ILocalSymbol local,
        ExpressionSyntax? initializerSyntax,
        IOperation? initializerOperation = null)
    {
        if (initializerSyntax is not null)
        {
            var operation = initializerOperation ?? GetOperation(initializerSyntax);
            while (operation is IParenthesizedOperation parenthesized)
                operation = parenthesized.Operand;
            if (operation is IObjectCreationOperation creation &&
                CudaFunctionsMetadata.HasTemplateArgumentParameters(creation.Constructor))
            {
                var templateType = FormatFunctionsTemplateCreationType(creation, initializerSyntax, out _);
                (functionsTemplateLocalTypes ??= new Dictionary<ILocalSymbol, string>(SymbolEqualityComparer.Default))[local] = templateType;
                return templateType;
            }
        }
        return "csharp2cuda_invalid";
    }

    private string FormatFunctionsTemplateCreationType(
        IObjectCreationOperation creation,
        SyntaxNode locationSyntax,
        out OrdinalSet templateOrdinals)
    {
        templateOrdinals = default;
        RecordFunctionsTypeHeaders(creation.Type);
        if (creation.Type is not { } createdType)
            return "csharp2cuda_invalid";
        if (!CudaFunctionsMetadata.TryGetBuiltInTypeName(createdType, out var cudaName) ||
            creation.Constructor is null)
        {
            return FormatType(createdType, false, locationSyntax);
        }
        string? firstArg = null;
        List<string>? templateArgs = null;
        foreach (var parameter in creation.Constructor.Parameters)
        {
            if (!CudaFunctionsMetadata.IsTemplateArgumentParameter(parameter))
                continue;
            templateOrdinals.Add(parameter.Ordinal);
            var arg = FindArgumentByOrdinal(creation.Arguments, parameter.Ordinal)?.Value;
            AppendTemplateArg(
                ReadFunctionsTemplateConstant(arg, parameter, cudaName, locationSyntax, creation.Syntax),
                ref firstArg,
                ref templateArgs);
        }
        if (templateArgs is not null)
            return $"{cudaName}<{JoinArguments(templateArgs)}>";
        return firstArg is not null ? $"{cudaName}<{firstArg}>" : cudaName;
    }

    private bool TryLowerFunctionsAdditionalCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        out CudaExpressionIr result)
    {
        var isFunctionsNamed = CudaFunctionsMetadata.IsFunctionsNamedType(structure);
        if (isFunctionsNamed &&
            CudaFunctionsMetadata.HasTemplateArgumentParameters(creation.Constructor))
        {
            result = LowerFunctionsTemplateCreation(creation, structure, creation.Syntax);
            return true;
        }
        if (!structure.IsGenericType && CudaFunctionsMetadata.IsFunctionsClassType(structure) &&
            creation.Initializer is null)
        {
            result = LowerFunctionsClassCreation(creation, structure, creation.Syntax);
            return true;
        }
        if (structure.IsGenericType && isFunctionsNamed && creation.Initializer is null)
        {
            result = LowerFunctionsGenericCreation(creation, structure);
            return true;
        }
        result = null!;
        return false;
    }

    private CudaExpressionIr LowerFunctionsGenericCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure)
    {
        ImmutableArray<CudaStatementIr>.Builder? genericPrefix = null;
        string argsCode;
        var ordered = OrderArgumentsBySpan(creation.Arguments);
        if (ordered.IsEmpty)
        {
            argsCode = string.Empty;
        }
        else if (ordered.Length <= 3)
        {
            var a0 = MaterializeFunctionsLazy(LowerOperation(ordered[0].Value), ref genericPrefix).Code;
            if (ordered.Length == 1)
            {
                argsCode = a0;
            }
            else
            {
                var a1 = MaterializeFunctionsLazy(LowerOperation(ordered[1].Value), ref genericPrefix).Code;
                argsCode = ordered.Length == 2
                    ? $"{a0}, {a1}"
                    : $"{a0}, {a1}, {MaterializeFunctionsLazy(LowerOperation(ordered[2].Value), ref genericPrefix).Code}";
            }
        }
        else
        {
            var genericArgs = new string[ordered.Length];
            var nextGenericArg = 0;
            foreach (var argument in ordered)
                genericArgs[nextGenericArg++] = MaterializeFunctionsLazy(LowerOperation(argument.Value), ref genericPrefix).Code;
            argsCode = JoinArray(genericArgs);
        }
        var genericType = FormatType(structure, false, creation.Syntax);
        return new CudaExpressionIr(
            FinishFunctionsPrefix(genericPrefix),
            new CudaValueIr($"{genericType}({argsCode})", structure, CudaEffectIr.None, false, creation.Syntax));
    }

    private CudaExpressionIr LowerFunctionsTemplateCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        SyntaxNode locationSyntax)
    {
        var typeName = FormatFunctionsTemplateCreationType(creation, locationSyntax, out var templateOrdinals);
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var argsCode = LowerFunctionsCtorArgsCode(creation, templateOrdinals, ref prefix, locationSyntax);
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr($"{typeName}({argsCode})", structure, CudaEffectIr.None, false, locationSyntax));
    }

    private CudaExpressionIr LowerFunctionsClassCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        SyntaxNode locationSyntax)
    {
        RecordFunctionsTypeHeaders(structure);
        var typeName = FormatType(structure, false, locationSyntax);
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var argsCode = LowerFunctionsCtorArgsCode(creation, default, ref prefix, locationSyntax);
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr($"{typeName}({argsCode})", structure, CudaEffectIr.None, false, locationSyntax));
    }

    private string LowerFunctionsCtorArgsCode(
        IObjectCreationOperation creation,
        OrdinalSet templateOrdinals,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
        SyntaxNode locationSyntax)
    {
        if (creation.Arguments.IsEmpty)
            return string.Empty;
        string? a0 = null;
        string? a1 = null;
        string? a2 = null;
        List<string>? extra = null;
        var count = 0;
        foreach (var argument in OrderArgumentsBySpan(creation.Arguments, excludeDefaultValues: true))
        {
            if (!templateOrdinals.IsEmpty && argument.Parameter is { } param && templateOrdinals.Contains(param.Ordinal))
                continue;
            var lowered = LowerFunctionsValueCtorArgument(argument, locationSyntax, ref prefix);
            if (count == 0)
                a0 = lowered;
            else if (count == 1)
                a1 = lowered;
            else if (count == 2)
                a2 = lowered;
            else
            {
                extra ??= [a0!, a1!, a2!];
                extra.Add(lowered);
            }
            count++;
        }
        return count switch
        {
            0 => string.Empty,
            1 => a0!,
            2 => $"{a0}, {a1}",
            3 => $"{a0}, {a1}, {a2}",
            _ => JoinArguments(extra!)
        };
    }

    private static bool HasTypeParameterNamed(ImmutableArray<ITypeParameterSymbol> typeParameters, string name)
    {
        foreach (var typeParameter in typeParameters)
        {
            if (string.Equals(typeParameter.Name, name, StringComparison.Ordinal))
                return true;
        }
        return false;
    }

    private static string FormatUtf8ByteInitializer(byte[] bytes)
    {
        if (bytes.Length == 0)
            return "{ 0 }";
        const string hex = "0123456789abcdef";
        var builder = new StringBuilder(bytes.Length * 6 + 2);
        builder.Append("{ ");
        for (var index = 0; index < bytes.Length; index++)
        {
            if (index > 0)
                builder.Append(", ");
            var value = bytes[index];
            builder.Append("0x").Append(hex[value >> 4]).Append(hex[value & 0xF]);
        }
        builder.Append(" }");
        return builder.ToString();
    }
}
