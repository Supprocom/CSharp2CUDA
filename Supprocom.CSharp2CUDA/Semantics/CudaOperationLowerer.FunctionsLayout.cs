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
        if (call.Kind != CudaCallKind.FunctionsCall || !targetMethod.IsStatic)
        {
            result = default!;
            return false;
        }

        switch (call.Name)
        {
            case "sizeof" when targetMethod.TypeArguments.Length == 1 &&
                               targetMethod.Parameters.IsEmpty &&
                               CudaFunctionsMetadata.IsInFunctionsNamespace(targetMethod.ContainingType):
                result = LowerFunctionsSizeOf(invocation, targetMethod);
                return true;
            case "static_assert" when targetMethod.Parameters.Length == 2 &&
                                      CudaFunctionsMetadata.IsInFunctionsNamespace(targetMethod.ContainingType):
                result = LowerFunctionsStaticAssert(invocation);
                return true;
            case "__func__" when targetMethod.Parameters.Length <= 1 &&
                                 CudaFunctionsMetadata.IsInFunctionsNamespace(targetMethod.ContainingType):
                result = LowerFunctionsFuncName(invocation);
                return true;
            case "std::is_standard_layout_v" when targetMethod.TypeArguments.Length == 1 &&
                                                   targetMethod.Parameters.IsEmpty &&
                                                   CudaFunctionsMetadata.IsInFunctionsNamespace(targetMethod.ContainingType):
                result = LowerFunctionsTypeTrait(invocation, targetMethod, "std::is_standard_layout_v");
                return true;
            case "std::is_layout_compatible_v" when targetMethod.TypeArguments.Length == 2 &&
                                                     targetMethod.Parameters.IsEmpty &&
                                                     CudaFunctionsMetadata.IsInFunctionsNamespace(targetMethod.ContainingType):
                result = LowerFunctionsTypeTrait(invocation, targetMethod, "std::is_layout_compatible_v");
                return true;
            default:
                result = default!;
                return false;
        }
    }

    private CudaExpressionIr LowerFunctionsSizeOf(IInvocationOperation invocation, IMethodSymbol targetMethod)
    {
        var type = ResolveType(targetMethod.TypeArguments[0]);
        if (type is null || type.IsReferenceType || plan.IsArrayViewType(type) || !type.IsUnmanagedType)
            return UnsupportedExpression(invocation);
        RecordFunctionsTypeHeaders(type);
        return ValueExpression(new CudaValueIr(
            $"((int)sizeof({FormatType(type, false, invocation.Syntax)}))",
            invocation.Type,
            CudaEffectIr.None,
            true,
            invocation.Syntax));
    }

    private CudaExpressionIr LowerFunctionsStaticAssert(IInvocationOperation invocation)
    {
        var location = invocation.Syntax.GetLocation();
        var conditionArg = FindArgumentByOrdinal(invocation.Arguments, 0)?.Value;
        var messageArg = FindArgumentByOrdinal(invocation.Arguments, 1)?.Value;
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
        plan.RequireArrayViews();
        var resultType = ResolveType(invocation.Type);
        return ValueExpression(new CudaValueIr(
            "csharp2cuda_readonly_array_view<unsigned char>((const unsigned char*)__func__, (int)(sizeof(__func__) - 1))",
            resultType,
            CudaEffectIr.None,
            false,
            invocation.Syntax)
        {
            ViewMutability = CudaViewMutability.ReadOnly
        });
    }

    private CudaExpressionIr LowerFunctionsTypeTrait(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        string traitName)
    {
        var typeArgs = targetMethod.TypeArguments;
        string formattedArgs;
        if (typeArgs.Length == 1)
        {
            if (!TryFormatLayoutTraitType(typeArgs[0], invocation.Syntax, out var arg0))
                return UnsupportedExpression(invocation);
            formattedArgs = arg0;
        }
        else if (typeArgs.Length == 2)
        {
            if (!TryFormatLayoutTraitType(typeArgs[0], invocation.Syntax, out var arg0) ||
                !TryFormatLayoutTraitType(typeArgs[1], invocation.Syntax, out var arg1))
            {
                return UnsupportedExpression(invocation);
            }
            formattedArgs = $"{arg0}, {arg1}";
        }
        else
        {
            var argsList = new List<string>(typeArgs.Length);
            foreach (var rawType in typeArgs)
            {
                if (!TryFormatLayoutTraitType(rawType, invocation.Syntax, out var formatted))
                    return UnsupportedExpression(invocation);
                argsList.Add(formatted);
            }
            formattedArgs = JoinArguments(argsList);
        }

        plan.RequireSystemHeader("<type_traits>");
        return ValueExpression(new CudaValueIr(
            $"{traitName}<{formattedArgs}>",
            invocation.Type,
            CudaEffectIr.None,
            true,
            invocation.Syntax));
    }

    private bool TryFormatLayoutTraitType(ITypeSymbol rawType, SyntaxNode locationSyntax, out string formatted)
    {
        var type = ResolveType(rawType);
        if (type is null || type.IsReferenceType || plan.IsArrayViewType(type) || !type.IsUnmanagedType)
        {
            formatted = string.Empty;
            return false;
        }
        RecordFunctionsTypeHeaders(type);
        formatted = FormatType(type, false, locationSyntax);
        return true;
    }

    private string BuildUserTemplateCallSuffix(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        bool isReducedExtension,
        ImmutableArray<int> templateOrdinals)
    {
        var syntax = invocation.Syntax;
        if (templateOrdinals.Length == 1)
            return $"<{FormatSingleUserTemplateArg(invocation, targetMethod, isReducedExtension, templateOrdinals[0], syntax)}>";
        if (templateOrdinals.Length == 2)
        {
            var a0 = FormatSingleUserTemplateArg(invocation, targetMethod, isReducedExtension, templateOrdinals[0], syntax);
            var a1 = FormatSingleUserTemplateArg(invocation, targetMethod, isReducedExtension, templateOrdinals[1], syntax);
            return $"<{a0}, {a1}>";
        }
        if (templateOrdinals.Length == 3)
        {
            var a0 = FormatSingleUserTemplateArg(invocation, targetMethod, isReducedExtension, templateOrdinals[0], syntax);
            var a1 = FormatSingleUserTemplateArg(invocation, targetMethod, isReducedExtension, templateOrdinals[1], syntax);
            var a2 = FormatSingleUserTemplateArg(invocation, targetMethod, isReducedExtension, templateOrdinals[2], syntax);
            return $"<{a0}, {a1}, {a2}>";
        }
        var formattedArgs = new List<string>(templateOrdinals.Length);
        foreach (var ordinal in templateOrdinals)
            formattedArgs.Add(FormatSingleUserTemplateArg(invocation, targetMethod, isReducedExtension, ordinal, syntax));
        return $"<{JoinArguments(formattedArgs)}>";
    }

    private string FormatSingleUserTemplateArg(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        bool isReducedExtension,
        int ordinal,
        SyntaxNode locationSyntax)
    {
        var parameter = targetMethod.Parameters[ordinal];
        var callOrdinal = isReducedExtension ? ordinal - 1 : ordinal;
        var argument = FindArgumentByOrdinal(invocation.Arguments, callOrdinal)?.Value;
        if (argument is not null &&
            TryFormatTemplateArgumentConstant(argument, parameter.Type, locationSyntax, out var formatted))
        {
            return formatted;
        }

        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.InvalidTemplateArgument,
            argument?.Syntax.GetLocation() ?? locationSyntax.GetLocation(),
            targetMethod.Name));
        return FormatDefaultTemplateValue(parameter.Type, locationSyntax);
    }

    private bool TryFormatTemplateArgumentConstant(
        IOperation operation,
        ITypeSymbol expectedType,
        SyntaxNode locationSyntax,
        out string formatted)
    {
        while (operation.Kind == OperationKind.Parenthesized)
            operation = ((IParenthesizedOperation)operation).Operand;
        while (operation.Kind == OperationKind.Conversion && ((IConversionOperation)operation).Conversion.IsIdentity)
            operation = ((IConversionOperation)operation).Operand;

        if (operation.Kind == OperationKind.ParameterReference)
        {
            var parameterRef = (IParameterReferenceOperation)operation;
            if (plan.IsTemplateArgumentParameter(function, parameterRef.Parameter) &&
                (ReferenceEquals(parameterRef.Type, expectedType) ||
                 SymbolEqualityComparer.Default.Equals(parameterRef.Type, expectedType)))
            {
                formatted = plan.GetIdentifier(parameterRef.Parameter);
                return true;
            }
        }

        if (operation.Kind == OperationKind.DefaultValue ||
            (operation.Kind == OperationKind.Conversion &&
             (IConversionOperation)operation is { IsImplicit: true, Operand.Kind: OperationKind.DefaultValue }))
        {
            formatted = FormatDefaultTemplateValue(expectedType, locationSyntax);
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
            if (IsUnsupportedFloatingTemplateConstant(primitiveConstant.Value))
            {
                formatted = string.Empty;
                return false;
            }
            formatted = FormatConstant(primitiveConstant.Value, expectedType);
            return true;
        }

        if (expectedType is INamedTypeSymbol { TypeKind: TypeKind.Struct } structType)
            return TryFormatConstantStructTemplateArgument(operation, structType, locationSyntax, out formatted);

        formatted = string.Empty;
        return false;
    }

    private static bool IsUnsupportedFloatingTemplateConstant(object value) => value switch
    {
        float singleValue => !float.IsFinite(singleValue) || BitConverter.SingleToUInt32Bits(singleValue) == 0x80000000u,
        double doubleValue => !double.IsFinite(doubleValue) || BitConverter.DoubleToUInt64Bits(doubleValue) == 0x8000000000000000ul,
        _ => false
    };

    private bool TryFormatConstantStructTemplateArgument(
        IOperation operation,
        INamedTypeSymbol structType,
        SyntaxNode locationSyntax,
        out string formatted)
    {
        formatted = string.Empty;
        if (operation is not IObjectCreationOperation { Constructor: { } constructor } creation ||
            !plan.TryGetStruct(structType, out var structPlan) ||
            CudaEmissionPlan.IsUnionStruct(structPlan) ||
            structPlan.Layout is { IsExplicit: true })
        {
            return false;
        }

        var isDefaultCtor = (constructor.IsImplicitlyDeclared ||
            (CudaEmissionPlan.IsGeneratedRecordMember(constructor) &&
             constructor.Parameters.IsEmpty &&
             !CudaEmissionPlan.HasRecordInitializers(constructor))) &&
            creation.Arguments.IsEmpty;
        var isRecordCtor = !isDefaultCtor &&
            !constructor.IsImplicitlyDeclared &&
            CudaEmissionPlan.IsGeneratedRecordMember(constructor) &&
            !CudaEmissionPlan.HasRecordInitializers(constructor);
        if (!isDefaultCtor && !isRecordCtor)
            return false;

        var members = structPlan.StorageMembers;
        var values = new string?[members.Length];
        if (isRecordCtor && !TryPopulateRecordTemplateMembers(creation, structType, members, locationSyntax, values))
            return false;
        if (creation.Initializer is { } initializer &&
            !TryPopulateInitializerTemplateMembers(initializer, members, locationSyntax, values))
        {
            return false;
        }

        for (var index = 0; index < members.Length; index++)
            values[index] ??= FormatDefaultTemplateValue(members[index].ElementType, locationSyntax);

        formatted = $"{FormatType(structType, false, locationSyntax)}{{{JoinNullableArray(values)}}}";
        return true;
    }

    private bool TryPopulateRecordTemplateMembers(
        IObjectCreationOperation creation,
        INamedTypeSymbol structType,
        ImmutableArray<CudaStorageMember> members,
        SyntaxNode locationSyntax,
        string?[] values)
    {
        var components = CudaEmissionPlan.GetRecordComponents(structType);
        if (components.Length < creation.Arguments.Length)
            return false;
        foreach (var argument in creation.Arguments)
        {
            if (argument.Parameter is not { } parameter || parameter.Ordinal >= components.Length)
                return false;
            var component = components[parameter.Ordinal];
            var memberIndex = FindStorageMemberIndex(members, component);
            if (memberIndex < 0)
            {
                if (component is IPropertySymbol { SetMethod: not null })
                    return false;
                continue;
            }
            if (!TryFormatTemplateArgumentConstant(
                    argument.Value,
                    members[memberIndex].ElementType,
                    locationSyntax,
                    out var formatted))
            {
                return false;
            }
            values[memberIndex] = formatted;
        }
        return true;
    }

    private bool TryPopulateInitializerTemplateMembers(
        IObjectOrCollectionInitializerOperation initializer,
        ImmutableArray<CudaStorageMember> members,
        SyntaxNode locationSyntax,
        string?[] values)
    {
        foreach (var entry in initializer.Initializers)
        {
            if (entry is not ISimpleAssignmentOperation assignment)
                return false;
            ISymbol? targetSymbol = assignment.Target.Kind switch
            {
                OperationKind.FieldReference => ((IFieldReferenceOperation)assignment.Target).Field,
                OperationKind.PropertyReference => ((IPropertyReferenceOperation)assignment.Target).Property,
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
                    locationSyntax,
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
            if (SymbolEqualityComparer.Default.Equals(members[index].Symbol, targetSymbol) ||
                (members[index].Symbol is IFieldSymbol field &&
                 SymbolEqualityComparer.Default.Equals(field.AssociatedSymbol, targetSymbol)))
            {
                return index;
            }
        }
        return -1;
    }

    private string FormatDefaultTemplateValue(ITypeSymbol type, SyntaxNode locationSyntax) => type.SpecialType switch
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
        _ when type is INamedTypeSymbol { TypeKind: TypeKind.Enum, EnumUnderlyingType: { } underlying } =>
            FormatDefaultTemplateValue(underlying, locationSyntax),
        _ => $"{FormatType(type, false, locationSyntax)}{{}}"
    };
}
