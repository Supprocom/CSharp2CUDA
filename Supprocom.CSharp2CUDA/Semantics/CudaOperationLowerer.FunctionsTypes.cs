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

    private void RecordFunctionsTypeHeaders(ITypeSymbol? type)
    {
        if (type is null)
            return;
        while (type is IPointerTypeSymbol pointer)
            type = pointer.PointedAtType;
        if (type.SpecialType != SpecialType.None ||
            type.TypeKind is TypeKind.Array or TypeKind.TypeParameter)
        {
            return;
        }
        recordedFunctionsHeaderTypes ??= new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
        if (recordedFunctionsHeaderTypes.Add(type))
            plan.RecordFunctionsTypeHeaders(type);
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
        result = FormatConstevalResult(evaluated, targetMethod, invocation.Syntax.GetLocation());
        return true;
    }

    private bool TryLowerConstevalObjectCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        out CudaExpressionIr result)
    {
        result = null!;
        if (creation.Constructor is null || !CudaFunctionsMetadata.IsConstevalMethod(creation.Constructor))
            return false;
        var evaluator = new CudaConstevalEvaluator(semanticModel.Compilation);
        var evaluated = evaluator.EvaluateConstructor(creation, creation.Constructor);
        RecordFunctionsTypeHeaders(structure);
        result = FormatConstevalResult(evaluated, creation.Constructor, creation.Syntax.GetLocation());
        return true;
    }

    private CudaExpressionIr FormatConstevalResult(
        CudaConstevalEvaluator.Result evaluated,
        IMethodSymbol targetMethod,
        Location location)
    {
        if (evaluated.Status == CudaConstevalEvaluator.Status.NonConstantArgument)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidTemplateArgument,
                location,
                targetMethod.Name));
            return InvalidExpression(location);
        }
        if (evaluated.Status != CudaConstevalEvaluator.Status.Ok)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                location,
                targetMethod.Name));
            return InvalidExpression(location);
        }
        if (evaluated.Value is CudaConstevalEvaluator.StructValue structValue)
        {
            if (TryFormatConstevalStruct(structValue, location, out var formatted))
                return ValueExpression(new CudaValueIr(formatted, structValue.Type, CudaEffectIr.None, true, location));
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                location,
                targetMethod.Name));
            return InvalidExpression(location);
        }
        var targetType = ResolveType(evaluated.Type) ?? evaluated.Type;
        RecordFunctionsTypeHeaders(targetType);
        return ValueExpression(new CudaValueIr(
            FormatConstant(evaluated.Value, targetType),
            targetType,
            CudaEffectIr.None,
            true,
            location));
    }

    private bool TryFormatConstevalStruct(
        CudaConstevalEvaluator.StructValue structValue,
        Location location,
        out string formatted)
    {
        formatted = string.Empty;
        if (CudaConstevalEvaluator.HasInlineArrayAttribute(structValue.Type))
            return false;
        var typeName = FormatType(structValue.Type, false, location);
        var fields = GetOrderedInstanceFields(structValue.Type);
        var values = new List<string>(fields.Length);
        foreach (var field in fields)
        {
            if (structValue.Fields.TryGetValue(field, out var fieldVal))
            {
                if (fieldVal is CudaConstevalEvaluator.StructValue nested)
                {
                    if (!TryFormatConstevalStruct(nested, location, out var nestedFormatted))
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
                values.Add($"{FormatType(field.Type, false, location)}{{}}");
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
            !CudaFunctionsMetadata.IsFunctionsBuiltInValueCtorType(structure, out var cudaType))
        {
            return false;
        }
        var location = creation.Syntax.GetLocation();
        RecordFunctionsTypeHeaders(structure);
        if (creation.Arguments.IsEmpty)
        {
            result = ValueExpression(new CudaValueIr(
                $"{cudaType}()",
                structure,
                CudaEffectIr.None,
                false,
                location));
            return true;
        }
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        string argsCode;
        if (ArePositionalValueCtorArguments(creation))
        {
            argsCode = LowerPositionalValueCtorArguments(creation.Arguments, location, ref prefix);
        }
        else
        {
            var ordered = OrderArgumentsBySpan(creation.Arguments);
            var args = new string?[creation.Constructor?.Parameters.Length ?? ordered.Length];
            foreach (var argument in ordered)
            {
                var ordinal = argument.Parameter?.Ordinal ?? 0;
                args[ordinal] = LowerFunctionsValueCtorArgument(argument, location, ref prefix);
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
                location));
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
        Location location,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        var a0 = LowerFunctionsValueCtorArgument(arguments[0], location, ref prefix);
        if (arguments.Length == 1)
            return a0;
        var a1 = LowerFunctionsValueCtorArgument(arguments[1], location, ref prefix);
        if (arguments.Length == 2)
            return $"{a0}, {a1}";
        var a2 = LowerFunctionsValueCtorArgument(arguments[2], location, ref prefix);
        if (arguments.Length == 3)
            return $"{a0}, {a1}, {a2}";
        var a3 = LowerFunctionsValueCtorArgument(arguments[3], location, ref prefix);
        return $"{a0}, {a1}, {a2}, {a3}";
    }

    private string LowerFunctionsValueCtorArgument(
        IArgumentOperation argument,
        Location location,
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
            var castType = FormatType(resolvedParam, false, location);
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
        out CudaExpressionIr result)
    {
        result = null!;
        string? explicitTarget = null;
        if (CudaFunctionsMetadata.IsInFunctionsNamespace(method.ContainingType) &&
            CudaFunctionsMetadata.TryGetCudaName(method, out var cudaName) &&
            CudaFunctionsMetadata.TryParseOperatorConversionType(cudaName, out var parsed))
        {
            explicitTarget = parsed;
        }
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
        var location = conversion.Syntax.GetLocation();
        var resolvedTarget = conversion.Type is { SpecialType: not SpecialType.None }
            ? conversion.Type
            : ResolveType(conversion.Type) ?? conversion.Type!;
        var operandType = conversion.Operand.Type;
        if (operandType is { SpecialType: SpecialType.None })
            RecordFunctionsTypeHeaders(ResolveType(operandType));
        RecordFunctionsTypeHeaders(resolvedTarget);
        var targetType = explicitTarget ?? FormatType(resolvedTarget, false, location);
        var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(conversion.Operand));
        result = new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                $"static_cast<{targetType}>({value})",
                conversion.Type,
                CudaEffectIr.None,
                false,
                location));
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
        if (binary.OperatorMethod is null ||
            !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(binary.OperatorMethod) ||
            TryGetFunctionsBuiltInBinaryOperator(binary.OperatorKind) is not { } op)
        {
            return false;
        }
        var leftType = binary.LeftOperand.Type;
        RecordFunctionsTypeHeaders(ResolveType(leftType));
        var rightType = binary.RightOperand.Type;
        if (!ReferenceEquals(rightType, leftType))
            RecordFunctionsTypeHeaders(ResolveType(rightType));
        if (!ReferenceEquals(binary.Type, leftType) && !ReferenceEquals(binary.Type, rightType))
            RecordFunctionsTypeHeaders(ResolveType(binary.Type));
        var prefix = LowerBinaryOperands(binary.LeftOperand, binary.RightOperand, out var left, out var right);
        result = new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                $"(({left.Code}) {op} ({right.Code}))",
                binary.Type,
                CudaEffectIr.None,
                false,
                binary.Syntax.GetLocation()));
        return true;
    }

    private bool TryLowerFunctionsBuiltInUnary(IUnaryOperation unary, out CudaExpressionIr result)
    {
        result = null!;
        if (unary.OperatorMethod is null || !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(unary.OperatorMethod))
            return false;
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
        RecordFunctionsTypeHeaders(ResolveType(operandType));
        if (!ReferenceEquals(unary.Type, operandType))
            RecordFunctionsTypeHeaders(ResolveType(unary.Type));
        var (prefix, operandCode) = MaterializeFunctionsSingle(LowerOperation(unary.Operand));
        result = new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                $"({op}({operandCode}))",
                unary.Type,
                CudaEffectIr.None,
                false,
                unary.Syntax.GetLocation()));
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
            var boolType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);
            prefix = AppendPrefix(
                prefix,
                new CudaIfStatementIr(
                    ValueExpression(new CudaValueIr($"({countCode} < 0)", boolType, CudaEffectIr.None, false, location)),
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
        var location = invocation.Syntax.GetLocation();
        var blockArg = FindArgumentByOrdinal(invocation.Arguments, 0)?.Value;
        if (blockArg is null)
        {
            ReportUnsupported(invocation.Syntax);
            return InvalidExpression(location);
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
                location));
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
        if (assignment.OperatorMethod is null ||
            !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(assignment.OperatorMethod) ||
            TryGetFunctionsBuiltInBinaryOperator(assignment.OperatorKind) is not { } op)
        {
            return false;
        }
        var targetType = assignment.Target.Type;
        RecordFunctionsTypeHeaders(ResolveType(targetType));
        if (!ReferenceEquals(assignment.Value.Type, targetType))
            RecordFunctionsTypeHeaders(ResolveType(assignment.Value.Type));
        result = new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target} = (({currentCode}) {op} ({valueCode})))",
                assignment.Type,
                CudaEffectIr.Read | CudaEffectIr.Write,
                false,
                assignment.Syntax.GetLocation()));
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
        if (increment.OperatorMethod is null || !CudaFunctionsMetadata.IsFunctionsBuiltInOperator(increment.OperatorMethod))
            return false;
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
                increment.Syntax.GetLocation())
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
            semanticModel.GetDeclaredSymbol(variable) is not ILocalSymbol local ||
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
        var boolType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);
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
            semanticModel.Compilation.GetTypeByMetadataName("System.ReadOnlySpan`1")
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
        Location location)
    {
        if (spanViewCode is not null && resultType is not null && plan.IsArrayViewType(resultType))
            return WrapFunctionsSpanViewResult(resultType, callCode, spanViewCode, spanViewMutability, prefix, location);
        if (targetMethod.ReturnsByRef || targetMethod.ReturnsByRefReadonly)
        {
            if (preserveReference)
                resultType = semanticModel.Compilation.CreatePointerTypeSymbol(targetMethod.ReturnType);
            else
                callCode = $"*({callCode})";
        }
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr(callCode, resultType, CudaEffectIr.Call, false, location)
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
        Location location)
    {
        var isReadOnlyView = (plan.IsSpanType(resultType, out var readOnlySpan) && readOnlySpan) ||
            spanViewMutability == CudaViewMutability.ReadOnly;
        var elementSymbol = resultType is IArrayTypeSymbol arrayResult
            ? arrayResult.ElementType
            : ((INamedTypeSymbol)resultType).TypeArguments[0];
        var elemType = FormatType(elementSymbol, false, location);
        plan.RequireArrayViews();
        var viewTypeName = isReadOnlyView ? "csharp2cuda_readonly_array_view" : "csharp2cuda_array_view";
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr($"{viewTypeName}<{elemType}>({callCode}, {spanViewCode}.length)", resultType, CudaEffectIr.Call, false, location)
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
                var templateType = FormatFunctionsTemplateCreationType(creation, initializerSyntax.GetLocation(), out _);
                (functionsTemplateLocalTypes ??= new Dictionary<ILocalSymbol, string>(SymbolEqualityComparer.Default))[local] = templateType;
                return templateType;
            }
        }
        return "csharp2cuda_invalid";
    }

    private string FormatFunctionsTemplateCreationType(
        IObjectCreationOperation creation,
        Location location,
        out HashSet<int> templateOrdinals)
    {
        templateOrdinals = [];
        RecordFunctionsTypeHeaders(creation.Type);
        if (creation.Type is not { } createdType)
            return "csharp2cuda_invalid";
        if (!CudaFunctionsMetadata.TryGetBuiltInTypeName(createdType, out var cudaName) ||
            creation.Constructor is null)
        {
            return FormatType(createdType, false, location);
        }
        var templateArgs = new List<string>();
        foreach (var parameter in creation.Constructor.Parameters)
        {
            if (!CudaFunctionsMetadata.IsTemplateArgumentParameter(parameter))
                continue;
            templateOrdinals.Add(parameter.Ordinal);
            var arg = FindArgumentByOrdinal(creation.Arguments, parameter.Ordinal)?.Value;
            templateArgs.Add(ReadFunctionsTemplateConstant(arg, parameter, cudaName, location, creation.Syntax));
        }
        return templateArgs.Count > 0 ? $"{cudaName}<{JoinArguments(templateArgs)}>" : cudaName;
    }

    private bool TryLowerFunctionsAdditionalCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        out CudaExpressionIr result)
    {
        if (CudaFunctionsMetadata.IsFunctionsNamedType(structure) &&
            CudaFunctionsMetadata.HasTemplateArgumentParameters(creation.Constructor))
        {
            result = LowerFunctionsTemplateCreation(creation, structure, creation.Syntax.GetLocation());
            return true;
        }
        if (!structure.IsGenericType && CudaFunctionsMetadata.IsFunctionsClassType(structure) &&
            creation.Initializer is null)
        {
            result = LowerFunctionsClassCreation(creation, structure, creation.Syntax.GetLocation());
            return true;
        }
        if (structure.IsGenericType && CudaFunctionsMetadata.IsFunctionsNamedType(structure) &&
            creation.Initializer is null)
        {
            var location = creation.Syntax.GetLocation();
            ImmutableArray<CudaStatementIr>.Builder? genericPrefix = null;
            var orderedGenericArgs = OrderArgumentsBySpan(creation.Arguments);
            var genericArgs = new string[orderedGenericArgs.Length];
            var nextGenericArg = 0;
            foreach (var argument in orderedGenericArgs)
                genericArgs[nextGenericArg++] = MaterializeFunctionsLazy(LowerOperation(argument.Value), ref genericPrefix).Code;
            var genericType = FormatType(structure, false, location);
            result = new CudaExpressionIr(
                FinishFunctionsPrefix(genericPrefix),
                new CudaValueIr($"{genericType}({JoinArray(genericArgs)})", structure, CudaEffectIr.None, false, location));
            return true;
        }
        result = null!;
        return false;
    }

    private CudaExpressionIr LowerFunctionsTemplateCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        Location location)
    {
        var typeName = FormatFunctionsTemplateCreationType(creation, location, out var templateOrdinals);
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var args = LowerFunctionsCtorArguments(creation, templateOrdinals, ref prefix, location);
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr($"{typeName}({JoinArguments(args)})", structure, CudaEffectIr.None, false, location));
    }

    private CudaExpressionIr LowerFunctionsClassCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        Location location)
    {
        RecordFunctionsTypeHeaders(structure);
        var typeName = FormatType(structure, false, location);
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var args = LowerFunctionsCtorArguments(creation, null, ref prefix, location);
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr($"{typeName}({JoinArguments(args)})", structure, CudaEffectIr.None, false, location));
    }

    private List<string> LowerFunctionsCtorArguments(
        IObjectCreationOperation creation,
        HashSet<int>? templateOrdinals,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
        Location location)
    {
        if (creation.Arguments.IsEmpty)
            return EmptyArguments;
        var args = new List<string>(creation.Arguments.Length);
        foreach (var argument in OrderArgumentsBySpan(creation.Arguments, excludeDefaultValues: true))
        {
            if (templateOrdinals is not null && argument.Parameter is { } param && templateOrdinals.Contains(param.Ordinal))
                continue;
            args.Add(LowerFunctionsValueCtorArgument(argument, location, ref prefix));
        }
        return args;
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
