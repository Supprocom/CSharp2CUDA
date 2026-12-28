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
        if (type is null ||
            type.SpecialType == SpecialType.System_String ||
            TryFormatPrimitiveSpecialType(type.SpecialType) is not null)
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
        formatted = $"{typeName}{{ {string.Join(", ", values)} }}";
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var ordered = OrderArgumentsBySpan(creation.Arguments);
        var args = new string?[creation.Constructor?.Parameters.Length ?? ordered.Length];
        var slotOperands = new List<OperandSlot>();
        foreach (var argument in ordered)
        {
            var ordinal = argument.Parameter?.Ordinal ?? 0;
            PinEarlierOperands(slotOperands, argument.Value, prefix);
            var value = Materialize(LowerOperation(argument.Value), prefix).Code;
            var paramType = argument.Parameter?.Type;
            RecordFunctionsTypeHeaders(ResolveType(paramType ?? argument.Value.Type));
            if (paramType is not null && CudaFunctionsMetadata.IsScalarOrCLongCastType(paramType))
            {
                var castType = FormatType(ResolveType(paramType) ?? paramType, false, location);
                value = $"(({castType})({value}))";
            }
            slotOperands.Add(new OperandSlot(argument.Value, value));
            args[ordinal] = value;
        }
        var finalArgs = CompactNonNull(args);
        result = new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"{cudaType}({string.Join(", ", finalArgs)})",
                structure,
                CudaEffectIr.None,
                false,
                location));
        return true;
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
        out CudaExpressionIr result)
    {
        result = null!;
        if (conversion.OperatorMethod is not { } method)
            return false;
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
        var resolvedTarget = ResolveType(conversion.Type) ?? conversion.Type!;
        RecordFunctionsTypeHeaders(ResolveType(conversion.Operand.Type));
        RecordFunctionsTypeHeaders(resolvedTarget);
        var targetType = explicitTarget ?? FormatType(resolvedTarget, false, location);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var value = Materialize(LowerOperation(conversion.Operand), prefix).Code;
        result = new CudaExpressionIr(
            prefix.ToImmutable(),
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
        if (!CudaFunctionsMetadata.IsFunctionsBuiltInOperator(binary.OperatorMethod) ||
            TryGetFunctionsBuiltInBinaryOperator(binary.OperatorKind) is not { } op)
        {
            return false;
        }
        RecordFunctionsTypeHeaders(ResolveType(binary.LeftOperand.Type));
        RecordFunctionsTypeHeaders(ResolveType(binary.RightOperand.Type));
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
        if (!CudaFunctionsMetadata.IsFunctionsBuiltInOperator(unary.OperatorMethod))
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
        RecordFunctionsTypeHeaders(ResolveType(unary.Operand.Type));
        RecordFunctionsTypeHeaders(ResolveType(unary.Type));
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var operand = Materialize(LowerOperation(unary.Operand), prefix);
        result = new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({op}({operand.Code}))",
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var loweredCount = LowerOperation(countArg);
        prefix.AddRange(loweredCount.Prefix);
        var countCode = countArg.ConstantValue.HasValue || loweredCount.Value.IsSimple
            ? MaterializeValue(loweredCount.Value, prefix).Code
            : DeclareTemporary(FormatType(ResolveType(countArg.Type) ?? countArg.Type!, false, location), loweredCount.Value, prefix).Code;
        if (countArg.ConstantValue is { HasValue: true, Value: int constCount })
        {
            if (constCount < 0)
                prefix.Add(new CudaTrapStatementIr(location));
        }
        else
        {
            var boolType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);
            prefix.Add(new CudaIfStatementIr(
                ValueExpression(new CudaValueIr($"({countCode} < 0)", boolType, CudaEffectIr.None, false, location)),
                new CudaTrapStatementIr(location),
                null,
                location));
        }
        return new CudaExpressionIr(
            prefix.ToImmutable(),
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var viewCode = Materialize(LowerOperation(blockArg), prefix).Code;
        return new CudaExpressionIr(
            prefix.ToImmutable(),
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
        if (!CudaFunctionsMetadata.IsFunctionsBuiltInOperator(assignment.OperatorMethod) ||
            TryGetFunctionsBuiltInBinaryOperator(assignment.OperatorKind) is not { } op)
        {
            return false;
        }
        RecordFunctionsTypeHeaders(ResolveType(assignment.Target.Type));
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
        if (!CudaFunctionsMetadata.IsFunctionsBuiltInOperator(increment.OperatorMethod))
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
        if (syntax.Declaration.Variables.Count != 1 ||
            syntax.Declaration.Type is IdentifierNameSyntax { Identifier.ValueText: "var" })
        {
            return false;
        }
        var variable = syntax.Declaration.Variables[0];
        if (variable.Initializer?.Value is not { } rawInit || rawInit is ParenthesizedExpressionSyntax)
            return false;
        if (rawInit is not StackAllocArrayCreationExpressionSyntax
            {
                Initializer: null,
                Type: ArrayTypeSyntax
                {
                    ElementType: var stackElement,
                    RankSpecifiers: [{ Sizes: [var stackSize] }]
                }
            } ||
            stackSize is OmittedArraySizeExpressionSyntax ||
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
        var statements = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var loweredSize = LowerExpression(stackSize);
        statements.AddRange(loweredSize.Prefix);
        var boolType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);
        var countName = DeclareTemporary("int", loweredSize.Value, statements).Code;
        statements.Add(new CudaIfStatementIr(
            ValueExpression(new CudaValueIr($"({countName} < 0)", boolType, CudaEffectIr.None, false, location)),
            new CudaTrapStatementIr(location),
            null,
            location));
        var resolvedElement = ResolveType(elementType) ?? elementType;
        RecordFunctionsTypeHeaders(resolvedElement);
        plan.RequireSystemHeader("<alloca.h>");
        var elemTypeName = FormatType(resolvedElement, false, stackElement.GetLocation());
        var ptrName = NewTemporaryName() + "_alloca";
        var bytesExpr = $"((size_t)({countName})) * sizeof({elemTypeName})";
        statements.Add(new CudaVariableDeclarationStatementIr(
            $"{elemTypeName}*",
            ptrName,
            new CudaValueIr($"(({elemTypeName}*)alloca({bytesExpr}))", null, CudaEffectIr.Call, false, location),
            false,
            location));
        if (!CudaEmissionPlan.IsSkipLocalsInit(local))
        {
            statements.Add(new CudaIfStatementIr(
                ValueExpression(new CudaValueIr($"({countName} > 0)", boolType, CudaEffectIr.None, false, location)),
                new CudaExpressionStatementIr(
                    ValueExpression(new CudaValueIr($"memset({ptrName}, 0, {bytesExpr})", null, CudaEffectIr.Call, false, location)),
                    location),
                null,
                location));
        }
        statements.Add(CreateRuntimeStackAllocBinding(local, elemTypeName, ptrName, countName, readOnly, location));
        return new CudaStatementGroupIr(statements.ToImmutable(), location);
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
        if (operation.Syntax is not LiteralExpressionSyntax literal ||
            !literal.IsKind(SyntaxKind.Utf8StringLiteralExpression))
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
        if (!targetMethod.IsStatic || callName.Contains("::", StringComparison.Ordinal))
            return callName;
        if (CudaFunctionsMetadata.IsBarrierType(targetMethod.ContainingType))
        {
            plan.RequireSystemHeader("<cuda/barrier>");
            return $"cuda::barrier<cuda::thread_scope_block>::{callName}";
        }
        if (CudaFunctionsMetadata.TryGetBuiltInTypeName(targetMethod.ContainingType, out var ownerName) &&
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
        ImmutableArray<CudaStatementIr>.Builder prefix,
        Location location)
    {
        if (resultType is not null && plan.IsArrayViewType(resultType) && spanViewCode is not null)
            return WrapFunctionsSpanViewResult(resultType, callCode, spanViewCode, spanViewMutability, prefix, location);
        if (targetMethod.ReturnsByRef || targetMethod.ReturnsByRefReadonly)
        {
            if (preserveReference)
                resultType = semanticModel.Compilation.CreatePointerTypeSymbol(targetMethod.ReturnType);
            else
                callCode = $"*({callCode})";
        }
        return new CudaExpressionIr(
            prefix.ToImmutable(),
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
        ImmutableArray<CudaStatementIr>.Builder prefix,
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
            prefix.ToImmutable(),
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
            var stateOperation = initializerOperation ?? semanticModel.GetOperation(initializerSyntax);
            while (stateOperation is IParenthesizedOperation parenthesizedStateOp)
                stateOperation = parenthesizedStateOp.Operand;
            if (stateOperation is IObjectCreationOperation stateCreation)
            {
                var stateType = FormatPipelineSharedStateTypeName(stateCreation, location, out _);
                functionsPipelineStateTypes[local] = stateType;
                return stateType;
            }
            if (stateOperation is ILocalReferenceOperation { Local: var prev } &&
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
            var operation = initializerOperation ?? semanticModel.GetOperation(initializerSyntax);
            while (operation is IParenthesizedOperation parenthesizedOp)
                operation = parenthesizedOp.Operand;
            if (operation is IObjectCreationOperation creation &&
                CudaFunctionsMetadata.IsAtomicRefCtor(creation.Constructor))
            {
                var createdType = FormatAtomicRefTypeName(creation, (INamedTypeSymbol)local.Type, location, out _);
                functionsAtomicRefTypes[local] = createdType;
                return createdType;
            }
            if (operation is ILocalReferenceOperation { Local: var source } &&
                functionsAtomicRefTypes.TryGetValue(source, out var sourceType))
            {
                functionsAtomicRefTypes[local] = sourceType;
                return sourceType;
            }
            ReportUnsupported(initializerSyntax);
            return FormatType(local.Type, false, location);
        }
        var defaultType = FormatType(local.Type, false, location);
        functionsAtomicRefTypes[local] = defaultType;
        return defaultType;
    }

    private string LowerFunctionsTemplateConstructorArgument(
        IOperation operation,
        IParameterSymbol parameter,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        while (operation is IParenthesizedOperation parenthesized)
            operation = parenthesized.Operand;
        var isDirectCreation = operation is IObjectCreationOperation creation &&
            CudaFunctionsMetadata.HasTemplateArgumentParameters(creation.Constructor);
        var isTrackedStructLocal = !parameter.Type.IsReferenceType &&
            operation is ILocalReferenceOperation { Local: var local } &&
            functionsTemplateLocalTypes.ContainsKey(local);
        if (parameter.RefKind == RefKind.None && (isDirectCreation || isTrackedStructLocal))
            return Materialize(LowerOperation(operation), prefix).Code;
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
            var operation = initializerOperation ?? semanticModel.GetOperation(initializerSyntax);
            while (operation is IParenthesizedOperation parenthesized)
                operation = parenthesized.Operand;
            if (operation is IObjectCreationOperation creation &&
                CudaFunctionsMetadata.HasTemplateArgumentParameters(creation.Constructor))
            {
                var templateType = FormatFunctionsTemplateCreationType(creation, initializerSyntax.GetLocation(), out _);
                functionsTemplateLocalTypes[local] = templateType;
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
        return templateArgs.Count > 0 ? $"{cudaName}<{string.Join(", ", templateArgs)}>" : cudaName;
    }

    private bool TryLowerFunctionsAdditionalCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        Location location,
        out CudaExpressionIr result)
    {
        if (CudaFunctionsMetadata.IsFunctionsNamedType(structure) &&
            CudaFunctionsMetadata.HasTemplateArgumentParameters(creation.Constructor))
        {
            result = LowerFunctionsTemplateCreation(creation, structure, location);
            return true;
        }
        if (!structure.IsGenericType && CudaFunctionsMetadata.IsFunctionsClassType(structure) &&
            creation.Initializer is null)
        {
            result = LowerFunctionsClassCreation(creation, structure, location);
            return true;
        }
        if (structure.IsGenericType && CudaFunctionsMetadata.IsFunctionsNamedType(structure) &&
            creation.Initializer is null)
        {
            var genericPrefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var orderedGenericArgs = OrderArgumentsBySpan(creation.Arguments);
            var genericArgs = new string[orderedGenericArgs.Length];
            var nextGenericArg = 0;
            foreach (var argument in orderedGenericArgs)
                genericArgs[nextGenericArg++] = Materialize(LowerOperation(argument.Value), genericPrefix).Code;
            var genericType = FormatType(structure, false, location);
            result = new CudaExpressionIr(
                genericPrefix.ToImmutable(),
                new CudaValueIr($"{genericType}({string.Join(", ", genericArgs)})", structure, CudaEffectIr.None, false, location));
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var args = LowerFunctionsCtorArguments(creation, templateOrdinals, prefix, location);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr($"{typeName}({string.Join(", ", args)})", structure, CudaEffectIr.None, false, location));
    }

    private CudaExpressionIr LowerFunctionsClassCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        Location location)
    {
        RecordFunctionsTypeHeaders(structure);
        var typeName = FormatType(structure, false, location);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var args = LowerFunctionsCtorArguments(creation, ImmutableHashSet<int>.Empty, prefix, location);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr($"{typeName}({string.Join(", ", args)})", structure, CudaEffectIr.None, false, location));
    }

    private List<string> LowerFunctionsCtorArguments(
        IObjectCreationOperation creation,
        IReadOnlySet<int> templateOrdinals,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        Location location)
    {
        var args = new List<string>();
        var slotOperands = new List<OperandSlot>();
        foreach (var argument in OrderArgumentsBySpan(creation.Arguments, excludeDefaultValues: true))
        {
            if (argument.Parameter is { } param && templateOrdinals.Contains(param.Ordinal))
                continue;
            PinEarlierOperands(slotOperands, argument.Value, prefix);
            var value = Materialize(LowerOperation(argument.Value), prefix).Code;
            var paramType = argument.Parameter?.Type;
            RecordFunctionsTypeHeaders(ResolveType(paramType ?? argument.Value.Type));
            if (paramType is not null && CudaFunctionsMetadata.IsScalarOrCLongCastType(paramType))
            {
                var castType = FormatType(ResolveType(paramType) ?? paramType, false, location);
                value = $"(({castType})({value}))";
            }
            slotOperands.Add(new OperandSlot(argument.Value, value));
            args.Add(value);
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
