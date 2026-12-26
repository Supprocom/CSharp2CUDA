using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaOperationLowerer
{
    private bool TryLowerFunctionsLayoutInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        out CudaExpressionIr result)
    {
        if (call.Kind != CudaCallKind.FunctionsCall ||
            !targetMethod.IsStatic ||
            !CudaFunctionsMetadata.IsInFunctionsNamespace(targetMethod.ContainingType))
        {
            result = default!;
            return false;
        }

        switch (call.Name)
        {
            case "sizeof" when targetMethod.TypeArguments.Length == 1 && targetMethod.Parameters.IsEmpty:
                result = LowerFunctionsSizeOf(invocation, targetMethod);
                return true;
            case "static_assert" when targetMethod.Parameters.Length == 2:
                result = LowerFunctionsStaticAssert(invocation);
                return true;
            case "__func__" when targetMethod.Parameters.Length <= 1:
                result = LowerFunctionsFuncName(invocation);
                return true;
            case "std::is_standard_layout_v" when targetMethod.TypeArguments.Length == 1 && targetMethod.Parameters.IsEmpty:
                result = LowerFunctionsTypeTrait(invocation, targetMethod, "std::is_standard_layout_v");
                return true;
            case "std::is_layout_compatible_v" when targetMethod.TypeArguments.Length == 2 && targetMethod.Parameters.IsEmpty:
                result = LowerFunctionsTypeTrait(invocation, targetMethod, "std::is_layout_compatible_v");
                return true;
            default:
                result = default!;
                return false;
        }
    }

    private CudaExpressionIr LowerFunctionsSizeOf(IInvocationOperation invocation, IMethodSymbol targetMethod)
    {
        var location = invocation.Syntax.GetLocation();
        var type = ResolveType(targetMethod.TypeArguments[0]);
        if (type is null || type.IsReferenceType || plan.IsArrayViewType(type) || !type.IsUnmanagedType)
            return UnsupportedExpression(invocation);
        plan.RecordFunctionsTypeHeaders(type);
        return ValueExpression(new CudaValueIr(
            $"((int)sizeof({FormatType(type, false, location)}))",
            invocation.Type,
            CudaEffectIr.None,
            true,
            location));
    }

    private CudaExpressionIr LowerFunctionsStaticAssert(IInvocationOperation invocation)
    {
        var location = invocation.Syntax.GetLocation();
        var conditionArg = invocation.Arguments.FirstOrDefault(static item => item.Parameter?.Ordinal == 0)?.Value;
        var messageArg = invocation.Arguments.FirstOrDefault(static item => item.Parameter?.Ordinal == 1)?.Value;
        if (conditionArg?.ConstantValue is not { HasValue: true, Value: bool conditionValue })
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidTemplateArgument,
                conditionArg?.Syntax.GetLocation() ?? location,
                "static_assert"));
            return InvalidExpression(location);
        }
        if (messageArg?.ConstantValue is not { HasValue: true, Value: string messageText } ||
            messageText.Contains('\0', StringComparison.Ordinal))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidStringArgument,
                messageArg?.Syntax.GetLocation() ?? location,
                "static_assert"));
            return InvalidExpression(location);
        }

        var literal = FormatCudaStringLiteral(messageText);
        if (!conditionValue)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                location,
                $"static_assert(false, {literal})"));
            return InvalidExpression(location);
        }

        return ValueExpression(new CudaValueIr(
            $"static_assert(true, {literal})",
            invocation.Type,
            CudaEffectIr.Call,
            false,
            location));
    }

    private CudaExpressionIr LowerFunctionsFuncName(IInvocationOperation invocation)
    {
        var location = invocation.Syntax.GetLocation();
        plan.RequireArrayViews();
        var resultType = ResolveType(invocation.Type);
        return ValueExpression(new CudaValueIr(
            "csharp2cuda_readonly_array_view<unsigned char>((const unsigned char*)__func__, (int)(sizeof(__func__) - 1))",
            resultType,
            CudaEffectIr.None,
            false,
            location)
        {
            ViewMutability = CudaViewMutability.ReadOnly
        });
    }

    private CudaExpressionIr LowerFunctionsTypeTrait(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        string traitName)
    {
        var location = invocation.Syntax.GetLocation();
        var formattedArgs = new List<string>(targetMethod.TypeArguments.Length);
        foreach (var rawType in targetMethod.TypeArguments)
        {
            var type = ResolveType(rawType);
            if (type is null || type.IsReferenceType || plan.IsArrayViewType(type) || !type.IsUnmanagedType)
                return UnsupportedExpression(invocation);
            plan.RecordFunctionsTypeHeaders(type);
            formattedArgs.Add(FormatType(type, false, location));
        }

        plan.RequireSystemHeader("<type_traits>");
        return ValueExpression(new CudaValueIr(
            $"{traitName}<{string.Join(", ", formattedArgs)}>",
            invocation.Type,
            CudaEffectIr.None,
            true,
            location));
    }

    private string BuildUserTemplateCallSuffix(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        bool isReducedExtension,
        ImmutableArray<int> templateOrdinals)
    {
        var location = invocation.Syntax.GetLocation();
        var formattedArgs = new List<string>(templateOrdinals.Length);
        foreach (var ordinal in templateOrdinals)
        {
            var parameter = targetMethod.Parameters[ordinal];
            var callOrdinal = isReducedExtension ? ordinal - 1 : ordinal;
            var argument = invocation.Arguments.FirstOrDefault(item => item.Parameter?.Ordinal == callOrdinal)?.Value;
            if (argument is not null &&
                TryFormatTemplateArgumentConstant(argument, parameter.Type, location, out var formatted))
            {
                formattedArgs.Add(formatted);
                continue;
            }

            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidTemplateArgument,
                argument?.Syntax.GetLocation() ?? location,
                targetMethod.Name));
            formattedArgs.Add(FormatDefaultTemplateValue(parameter.Type, location));
        }

        return $"<{string.Join(", ", formattedArgs)}>";
    }

    private bool TryFormatTemplateArgumentConstant(
        IOperation operation,
        ITypeSymbol expectedType,
        Location location,
        out string formatted)
    {
        while (operation is IParenthesizedOperation parenthesized)
            operation = parenthesized.Operand;
        while (operation is IConversionOperation { Conversion.IsIdentity: true } identity)
            operation = identity.Operand;

        if (operation is IParameterReferenceOperation parameterRef &&
            plan.IsTemplateArgumentParameter(function, parameterRef.Parameter) &&
            SymbolEqualityComparer.Default.Equals(parameterRef.Type, expectedType))
        {
            formatted = plan.GetIdentifier(parameterRef.Parameter);
            return true;
        }

        if (operation is IDefaultValueOperation)
        {
            formatted = FormatDefaultTemplateValue(expectedType, location);
            return true;
        }

        if (expectedType.TypeKind == TypeKind.Enum &&
            expectedType is INamedTypeSymbol { EnumUnderlyingType: { } underlying } &&
            operation.ConstantValue is { HasValue: true, Value: not null } enumConstant)
        {
            formatted = FormatConstant(enumConstant.Value, underlying);
            return true;
        }

        if (expectedType.SpecialType != SpecialType.None &&
            operation.ConstantValue is { HasValue: true, Value: not null } primitiveConstant)
        {
            formatted = FormatConstant(primitiveConstant.Value, expectedType);
            return true;
        }

        if (expectedType is INamedTypeSymbol { TypeKind: TypeKind.Struct } structType)
            return TryFormatConstantStructTemplateArgument(operation, structType, location, out formatted);

        formatted = string.Empty;
        return false;
    }

    private bool TryFormatConstantStructTemplateArgument(
        IOperation operation,
        INamedTypeSymbol structType,
        Location location,
        out string formatted)
    {
        formatted = string.Empty;
        if (operation is not IObjectCreationOperation { Constructor: { } constructor } creation ||
            !plan.TryGetStruct(structType, out var structPlan))
        {
            return false;
        }

        var isDefaultCtor = constructor.IsImplicitlyDeclared && creation.Arguments.IsEmpty;
        var isRecordCtor = !constructor.IsImplicitlyDeclared && CudaEmissionPlan.IsGeneratedRecordMember(constructor);
        if (!isDefaultCtor && !isRecordCtor)
            return false;

        var members = structPlan.StorageMembers;
        var values = new string?[members.Length];
        if (isRecordCtor && !TryPopulateRecordTemplateMembers(creation, members, location, values))
            return false;
        if (creation.Initializer is { } initializer &&
            !TryPopulateInitializerTemplateMembers(initializer, members, location, values))
        {
            return false;
        }

        for (var index = 0; index < members.Length; index++)
            values[index] ??= FormatDefaultTemplateValue(members[index].ElementType, location);

        formatted = $"{FormatType(structType, false, location)}{{{string.Join(", ", values)}}}";
        return true;
    }

    private bool TryPopulateRecordTemplateMembers(
        IObjectCreationOperation creation,
        ImmutableArray<CudaStorageMember> members,
        Location location,
        string?[] values)
    {
        foreach (var argument in creation.Arguments)
        {
            if (argument.Parameter is not { } parameter || parameter.Ordinal >= members.Length)
                return false;
            if (!TryFormatTemplateArgumentConstant(
                    argument.Value,
                    members[parameter.Ordinal].ElementType,
                    location,
                    out var formatted))
            {
                return false;
            }
            values[parameter.Ordinal] = formatted;
        }
        return true;
    }

    private bool TryPopulateInitializerTemplateMembers(
        IObjectOrCollectionInitializerOperation initializer,
        ImmutableArray<CudaStorageMember> members,
        Location location,
        string?[] values)
    {
        foreach (var entry in initializer.Initializers)
        {
            if (entry is not ISimpleAssignmentOperation assignment)
                return false;
            ISymbol? targetSymbol = assignment.Target switch
            {
                IFieldReferenceOperation field => field.Field,
                IPropertyReferenceOperation property => property.Property,
                _ => null
            };
            if (targetSymbol is null)
                return false;
            var memberIndex = FindStorageMemberIndex(members, targetSymbol);
            if (memberIndex < 0)
                return false;
            if (!TryFormatTemplateArgumentConstant(
                    assignment.Value,
                    members[memberIndex].ElementType,
                    location,
                    out var formatted))
            {
                return false;
            }
            values[memberIndex] = formatted;
        }
        return true;
    }

    private static int FindStorageMemberIndex(ImmutableArray<CudaStorageMember> members, ISymbol targetSymbol)
    {
        for (var index = 0; index < members.Length; index++)
        {
            if (SymbolEqualityComparer.Default.Equals(members[index].Symbol, targetSymbol))
                return index;
        }
        return -1;
    }

    private string FormatDefaultTemplateValue(ITypeSymbol type, Location location) => type.SpecialType switch
    {
        SpecialType.System_Boolean => "false",
        SpecialType.System_Single => "0.0f",
        SpecialType.System_Double => "0.0",
        SpecialType.System_UInt32 => "0u",
        SpecialType.System_Int64 => "0LL",
        SpecialType.System_UInt64 => "0ull",
        SpecialType.System_SByte or
            SpecialType.System_Byte or
            SpecialType.System_Int16 or
            SpecialType.System_UInt16 or
            SpecialType.System_Char or
            SpecialType.System_Int32 => "0",
        _ when type.TypeKind == TypeKind.Enum => "0",
        _ => $"{FormatType(type, false, location)}{{}}"
    };
}
