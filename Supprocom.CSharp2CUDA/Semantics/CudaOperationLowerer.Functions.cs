using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Emission;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaOperationLowerer
{
    private readonly List<CudaStatementIr> functionsSharedDeclarations = [];
    private readonly Dictionary<string, (string TypeName, int Length)> functionsSharedNames =
        new(StringComparer.Ordinal);
    private readonly Dictionary<string, string> functionsDynamicSharedNames =
        new(StringComparer.Ordinal);
    private readonly Dictionary<ILocalSymbol, string> functionsAtomicRefTypes =
        new(SymbolEqualityComparer.Default);
    private HashSet<string>? functionsReservedSharedNames;

    private CudaExpressionIr LowerFunctionsInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        bool preserveReference) => call.Kind switch
        {
            CudaCallKind.FunctionsLaunch => LowerFunctionsLaunch(invocation),
            CudaCallKind.FunctionsShared => LowerFunctionsShared(invocation, targetMethod, preserveReference),
            CudaCallKind.FunctionsSharedArray => LowerFunctionsSharedArray(invocation, targetMethod),
            CudaCallKind.FunctionsSharedDynamic => LowerFunctionsSharedDynamic(invocation, targetMethod),
            CudaCallKind.FunctionsVolatileLoad => LowerFunctionsVolatileLoad(invocation),
            CudaCallKind.FunctionsVolatileStore => LowerFunctionsVolatileStore(invocation),
            CudaCallKind.FunctionsAtomicRefMethod => LowerFunctionsAtomicRefMethod(invocation, targetMethod, call),
            CudaCallKind.FunctionsCall
                when string.Equals(call.Name, "__builtin_assume_aligned", StringComparison.Ordinal) &&
                     targetMethod.ReturnsByRef => LowerFunctionsAssumeAligned(invocation, targetMethod, preserveReference),
            _ => LowerFunctionsCall(invocation, targetMethod, call, preserveReference)
        };

    private CudaExpressionIr LowerFunctionsCall(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        bool preserveReference)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var arguments = new string?[targetMethod.Parameters.Length];
        var slots = new List<(OperandSlot Slot, int Index)>();
        var slotOperands = new List<OperandSlot>();
        foreach (var argument in invocation.Arguments
                     .Where(static item => item.ArgumentKind != ArgumentKind.DefaultValue)
                     .OrderBy(static item => item.Syntax.SpanStart))
        {
            if (argument.Parameter is null)
            {
                ReportArgList(argument.Syntax);
                continue;
            }
            var parameter = targetMethod.Parameters[argument.Parameter.Ordinal];
            PinEarlierOperands(slotOperands, argument.Value, prefix);
            var code = LowerFunctionsArgument(argument.Value, parameter, call.Name, prefix);
            var slot = new OperandSlot(argument.Value, code);
            slotOperands.Add(slot);
            slots.Add((slot, parameter.Ordinal));
        }
        foreach (var (slot, index) in slots)
            arguments[index] = slot.Code;
        PopulateFunctionsDefaultArguments(targetMethod, arguments, invocation.Syntax.GetLocation());

        var callCode = $"{call.Name}({string.Join(", ", arguments)})";
        var resultType = ResolveType(invocation.Type);
        plan.RecordFunctionsTypeHeaders(resultType);
        if (targetMethod.ReturnsByRef || targetMethod.ReturnsByRefReadonly)
        {
            if (preserveReference)
                resultType = semanticModel.Compilation.CreatePointerTypeSymbol(targetMethod.ReturnType);
            else
                callCode = $"*({callCode})";
        }
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(callCode, resultType, CudaEffectIr.Call, false, invocation.Syntax.GetLocation())
            {
                PointsToReadOnly = preserveReference && targetMethod.ReturnsByRefReadonly
            });
    }

    private string LowerFunctionsArgument(
        IOperation operation,
        IParameterSymbol parameter,
        string callName,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        var location = operation.Syntax.GetLocation();
        var parameterType = ResolveType(parameter.Type) ?? parameter.Type;
        var cudaType = FormatType(parameterType, false, location);
        if (parameter.RefKind == RefKind.None)
        {
            RejectReadOnlyArgument(operation, parameter);
            if (parameterType is IPointerTypeSymbol { PointedAtType.SpecialType: SpecialType.System_Void } &&
                operation is IConversionOperation { Conversion.IsImplicit: true } conversion &&
                (IsReadOnlyPointerExpression(conversion.Operand) ||
                 CudaStorageAnalysis.IsConstInCuda(conversion.Operand, function)))
            {
                var readOnlyPointer = Materialize(LowerOperation(conversion.Operand), prefix).Code;
                return $"((const void*)({readOnlyPointer}))";
            }
            var value = Materialize(LowerOperation(operation), prefix).Code;
            if (string.Equals(callName, "__builtin_assume_aligned", StringComparison.Ordinal) &&
                parameter.Ordinal == 2)
            {
                return $"((size_t)({value}))";
            }
            return CudaFunctionsMetadata.IsScalarOrCLongCastType(parameterType)
                ? $"(({cudaType})({value}))"
                : value;
        }
        if (!IsVariable(operation))
        {
            if (parameter.RefKind == RefKind.In)
            {
                var value = Materialize(LowerOperation(operation), prefix);
                return $"(({cudaType} const*)({AddressOfCopy(value, parameterType, prefix, location)}))";
            }
            ReportUnsupported(operation.Syntax);
            return "nullptr";
        }
        var place = LowerPlace(operation);
        var isReadOnlyRef = CudaFunctionsMetadata.IsReadOnlyRefParameter(callName, parameter);
        if (!isReadOnlyRef)
            RejectWrite(place, operation);
        var address = PinAddress(isReadOnlyRef ? place with { IsConst = true } : place, prefix);
        var refCudaType = isReadOnlyRef && place.HoldsReadOnlyPointer
            ? FormatType(parameterType, true, location)
            : cudaType;
        return isReadOnlyRef ? $"(({refCudaType} const*)({address}))" : $"(({cudaType}*)({address}))";
    }

    private CudaExpressionIr LowerFunctionsAssumeAligned(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        bool preserveReference)
    {
        var location = invocation.Syntax.GetLocation();
        var ordered = invocation.Arguments.OrderBy(static item => item.Syntax.SpanStart).ToArray();
        var addressArg = ordered.FirstOrDefault(static item => item.Parameter?.Ordinal == 0)?.Value;
        if (addressArg is null || !IsVariable(addressArg))
        {
            ReportUnsupported(addressArg?.Syntax ?? invocation.Syntax);
            return InvalidExpression(location);
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var place = LowerPlace(addressArg);
        var isConstSlot = IsReadOnlyPlace(addressArg, throughCasts: true) ||
            CudaStorageAnalysis.IsConstInCuda(addressArg, function);
        var arguments = new string?[targetMethod.Parameters.Length];
        var slotOperands = new List<OperandSlot>();
        foreach (var argument in ordered)
        {
            var ordinal = argument.Parameter?.Ordinal ?? 0;
            PinEarlierOperands(slotOperands, argument.Value, prefix);
            var operandValue = argument.Value;
            while (ordinal != 0 &&
                   operandValue is IConversionOperation { Conversion.IsImplicit: true } implicitConv &&
                   implicitConv.Type?.IsNativeIntegerType == true)
            {
                operandValue = implicitConv.Operand;
            }
            var code = ordinal == 0
                ? PinAddress(isConstSlot ? place with { IsConst = true } : place, prefix)
                : $"((size_t)({Materialize(LowerOperation(operandValue), prefix).Code}))";
            slotOperands.Add(new OperandSlot(argument.Value, code));
            arguments[ordinal] = code;
        }
        foreach (ref var argument in arguments.AsSpan())
            argument ??= "0";
        var elementType = ResolveType(targetMethod.ReturnType) ?? targetMethod.ReturnType;
        var cudaType = FormatType(elementType, place.HoldsReadOnlyPointer, location);
        var pointerType = isConstSlot ? $"{cudaType} const*" : $"{cudaType}*";
        var castCall = $"static_cast<{pointerType}>(__builtin_assume_aligned({string.Join(", ", arguments)}))";
        var resultCode = preserveReference ? castCall : $"(*{castCall})";
        var resultType = preserveReference
            ? semanticModel.Compilation.CreatePointerTypeSymbol(elementType)
            : elementType;
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(resultCode, resultType, CudaEffectIr.Call, false, location)
            {
                PointsToReadOnly = preserveReference ? (isConstSlot || place.HoldsReadOnlyPointer) : place.HoldsReadOnlyPointer,
                PointsToReadOnlySlot = preserveReference && isConstSlot,
                HoldsReadOnlyPointer = preserveReference && place.HoldsReadOnlyPointer
            });
    }

    private CudaExpressionIr LowerFunctionsAtomicRefMethod(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call)
    {
        var location = invocation.Syntax.GetLocation();
        plan.RequireAtomics();
        plan.RequireCudaAtomicHeader();
        if (invocation.Instance is null)
            return InvalidExpression(location);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var receiverOperation = invocation.Instance;
        while (receiverOperation is IParenthesizedOperation parenthesized)
            receiverOperation = parenthesized.Operand;
        string wrappedReceiver;
        if (receiverOperation is IObjectCreationOperation)
        {
            var created = LowerOperation(receiverOperation);
            prefix.AddRange(created.Prefix);
            wrappedReceiver = $"({created.Value.Code})";
        }
        else
        {
            wrappedReceiver = Materialize(LowerOperation(invocation.Instance), prefix).Code;
        }
        var arguments = LowerFunctionsAtomicRefArguments(invocation, targetMethod, prefix);
        var code = $"{wrappedReceiver}.{call.Name}({string.Join(", ", arguments)})";
        var resultType = ResolveType(invocation.Type);
        plan.RecordFunctionsTypeHeaders(resultType);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(code, resultType, CudaEffectIr.Call, false, location));
    }

    private string[] LowerFunctionsAtomicRefArguments(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        var arguments = new string?[targetMethod.Parameters.Length];
        var slotOperands = new List<OperandSlot>();
        foreach (var argument in invocation.Arguments
                     .Where(static item => item.ArgumentKind != ArgumentKind.DefaultValue)
                     .OrderBy(static item => item.Syntax.SpanStart))
        {
            if (argument.Parameter is null)
                continue;
            var parameter = targetMethod.Parameters[argument.Parameter.Ordinal];
            PinEarlierOperands(slotOperands, argument.Value, prefix);
            var code = LowerFunctionsAtomicRefArgument(argument.Value, parameter, prefix);
            slotOperands.Add(new OperandSlot(argument.Value, code));
            arguments[parameter.Ordinal] = code;
        }
        foreach (ref var argument in arguments.AsSpan())
            argument ??= "csharp2cuda_invalid";
        return arguments!;
    }

    private string LowerFunctionsAtomicRefArgument(
        IOperation operation,
        IParameterSymbol parameter,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (CudaFunctionsMetadata.IsAtomicRefOrderParameter(parameter))
        {
            if (CudaFunctionsMetadata.TryGetCudaMemoryOrder(operation, out var order))
                return order;
            ReportUnsupported(operation.Syntax);
            return "cuda::memory_order_seq_cst";
        }
        if (parameter.RefKind != RefKind.None)
        {
            if (!IsVariable(operation))
            {
                ReportUnsupported(operation.Syntax);
                return "csharp2cuda_invalid";
            }
            var place = LowerPlace(operation);
            RejectWrite(place, operation);
            return LowerCppReferencePlace(operation, place, prefix);
        }
        var location = operation.Syntax.GetLocation();
        var parameterType = ResolveType(parameter.Type) ?? parameter.Type;
        var cudaType = FormatType(parameterType, false, location);
        var value = Materialize(LowerOperation(operation), prefix).Code;
        return CudaFunctionsMetadata.IsScalarOrCLongCastType(parameterType)
            ? $"(({cudaType})({value}))"
            : value;
    }

    private string LowerCppReferencePlace(
        IOperation operation,
        CudaPlaceIr place,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (place.Packed is null &&
            operation is ILocalReferenceOperation { Local.RefKind: RefKind.None } or
                IParameterReferenceOperation { Parameter.RefKind: RefKind.None })
        {
            prefix.AddRange(place.Prefix);
            return place.AccessCode;
        }
        return MaterializeTarget(place, prefix);
    }

    private void PopulateFunctionsDefaultArguments(
        IMethodSymbol targetMethod,
        string?[] arguments,
        Location location)
    {
        for (var index = 0; index < arguments.Length; index++)
        {
            if (arguments[index] is not null)
                continue;
            var parameter = targetMethod.Parameters[index];
            if (!parameter.HasExplicitDefaultValue)
            {
                arguments[index] = "csharp2cuda_invalid";
                continue;
            }
            var parameterType = ResolveType(parameter.Type) ?? parameter.Type;
            var cudaType = FormatType(parameterType, false, location);
            if (parameter.ExplicitDefaultValue is null && parameterType.IsValueType)
            {
                plan.RecordFunctionsTypeHeaders(parameterType);
                arguments[index] = $"{cudaType}{{}}";
                continue;
            }
            var literal = FormatConstant(parameter.ExplicitDefaultValue, parameterType);
            arguments[index] = CudaFunctionsMetadata.IsScalarOrCLongCastType(parameterType)
                ? $"(({cudaType})({literal}))"
                : literal;
        }
    }

    private string? TryGetFunctionsLocalTypeName(
        ILocalSymbol local,
        ExpressionSyntax? initializerSyntax,
        Location location)
    {
        if (!CudaFunctionsMetadata.IsAtomicRefType(local.Type))
            return null;
        while (initializerSyntax is ParenthesizedExpressionSyntax parenthesized)
            initializerSyntax = parenthesized.Expression;
        if (initializerSyntax is not null)
        {
            var operation = semanticModel.GetOperation(initializerSyntax);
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

    private bool RejectScopedAtomicRefArgument(IOperation argumentValue, IParameterSymbol parameter)
    {
        if (!CudaFunctionsMetadata.IsAtomicRefType(parameter.Type))
            return false;
        while (argumentValue is IParenthesizedOperation parenthesized)
            argumentValue = parenthesized.Operand;
        var hasNonDefaultScope = argumentValue switch
        {
            ILocalReferenceOperation { Local: var local } =>
                functionsAtomicRefTypes.TryGetValue(local, out var localType) &&
                localType.Contains("thread_scope_", StringComparison.Ordinal),
            IObjectCreationOperation creation =>
                creation.Arguments.Any(static item => item.Parameter?.Ordinal == 1),
            _ => false
        };
        if (!hasNonDefaultScope)
            return false;
        ReportUnsupported(argumentValue.Syntax);
        return true;
    }

    private string FormatAtomicRefTypeName(
        IObjectCreationOperation creation,
        INamedTypeSymbol atomicRefType,
        Location location,
        out bool valid)
    {
        valid = true;
        plan.RequireCudaAtomicHeader();
        var elementType = ResolveType(atomicRefType.TypeArguments[0]) ?? atomicRefType.TypeArguments[0];
        var cudaElement = FormatType(elementType, false, location);
        var scopeArg = creation.Arguments.FirstOrDefault(static item => item.Parameter?.Ordinal == 1)?.Value;
        if (scopeArg is null)
            return $"cuda::atomic_ref<{cudaElement}>";
        if (CudaFunctionsMetadata.TryGetCudaScope(scopeArg, out var scope))
            return $"cuda::atomic_ref<{cudaElement}, {scope}>";
        valid = false;
        return $"cuda::atomic_ref<{cudaElement}>";
    }

    private CudaExpressionIr LowerFunctionsLaunch(IInvocationOperation invocation)
    {
        var location = invocation.Syntax.GetLocation();
        var ordered = invocation.Arguments.OrderBy(static item => item.Syntax.SpanStart).ToArray();
        var kernelArg = ordered.FirstOrDefault(item =>
            item.Parameter?.Ordinal == invocation.TargetMethod.Parameters.Length - 1);
        var kernelName = ResolveLaunchKernelName(kernelArg?.Value);
        if (kernelName is null)
        {
            ReportUnsupported(kernelArg?.Syntax ?? invocation.Syntax);
            return InvalidExpression(location);
        }

        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var slotOperands = new List<OperandSlot>();
        var configCodes = new string?[invocation.TargetMethod.Parameters.Length - 1];
        foreach (var argument in ordered)
        {
            var ordinal = argument.Parameter?.Ordinal ?? 0;
            if (ordinal >= configCodes.Length)
                continue;
            PinEarlierOperands(slotOperands, argument.Value, prefix);
            var value = Materialize(LowerOperation(argument.Value), prefix).Code;
            var slot = new OperandSlot(argument.Value, value);
            slotOperands.Add(slot);
            configCodes[ordinal] = value;
        }
        var config = string.Join(", ", configCodes.Select(static code => $"({code ?? "csharp2cuda_invalid"})"));
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr($"{kernelName}<<<{config}>>>()", invocation.Type, CudaEffectIr.Call, false, location));
    }

    private string? ResolveLaunchKernelName(IOperation? value)
    {
        while (value is IParenthesizedOperation parenthesized)
            value = parenthesized.Operand;
        if (value is not IDelegateCreationOperation { Target: IMethodReferenceOperation reference })
            return null;
        var method = plan.ResolveMethod(reference.Method, function);
        if (!plan.TryGetFunction(method, out var target) || target.Kind != CudaFunctionKind.Global)
            return null;
        return target.EmittedName;
    }

    private CudaExpressionIr LowerFunctionsShared(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        bool preserveReference)
    {
        var location = invocation.Syntax.GetLocation();
        var nameArg = invocation.Arguments.FirstOrDefault(static item => item.Parameter?.Ordinal == 0)?.Value;
        if (!TryGetValidSharedName(nameArg, out var name))
            return InvalidExpression(location);
        var elementType = ResolveType(targetMethod.TypeArguments[0]) ?? targetMethod.TypeArguments[0];
        var typeName = FormatType(elementType, false, location);
        if (!RegisterFunctionsShared(name, typeName, 0, location))
            return InvalidExpression(location);
        var code = preserveReference ? $"&({name})" : name;
        var resultType = preserveReference
            ? semanticModel.Compilation.CreatePointerTypeSymbol(elementType)
            : elementType;
        return ValueExpression(new CudaValueIr(code, resultType, CudaEffectIr.None, false, location));
    }

    private CudaExpressionIr LowerFunctionsSharedArray(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod)
    {
        var location = invocation.Syntax.GetLocation();
        var nameArg = invocation.Arguments.FirstOrDefault(static item => item.Parameter?.Ordinal == 0)?.Value;
        var lengthArg = invocation.Arguments.FirstOrDefault(static item => item.Parameter?.Ordinal == 1)?.Value;
        if (!TryGetValidSharedName(nameArg, out var name))
            return InvalidExpression(location);
        if (lengthArg?.ConstantValue is not { HasValue: true, Value: int length } || length <= 0)
        {
            ReportUnsupported(lengthArg?.Syntax ?? invocation.Syntax);
            return InvalidExpression(location);
        }
        var elementType = ResolveType(targetMethod.TypeArguments[0]) ?? targetMethod.TypeArguments[0];
        var typeName = FormatType(elementType, false, location);
        if (!RegisterFunctionsShared(name, typeName, length, location))
            return InvalidExpression(location);
        plan.RequireArrayViews();
        return ValueExpression(new CudaValueIr(
            $"csharp2cuda_array_view<{typeName}>({name}, {length})",
            invocation.Type,
            CudaEffectIr.None,
            false,
            location)
        {
            ViewMutability = CudaViewMutability.Writable
        });
    }

    private CudaExpressionIr LowerFunctionsSharedDynamic(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod)
    {
        var location = invocation.Syntax.GetLocation();
        var elementType = ResolveType(targetMethod.TypeArguments[0]) ?? targetMethod.TypeArguments[0];
        var typeName = FormatType(elementType, false, location);
        if (!functionsDynamicSharedNames.TryGetValue(typeName, out var name))
        {
            name = NewTemporaryName() + "_dynamic_shared";
            functionsDynamicSharedNames.Add(typeName, name);
            functionsSharedDeclarations.Add(new CudaStorageDeclarationStatementIr(
                typeName,
                name,
                CudaStorageKind.DynamicSharedArray,
                0,
                0,
                location));
        }
        plan.RequireArrayViews();
        // Dynamic shared byte count is only supplied at launch time and CUDA does not expose it to device code,
        // so use INT_MAX as the view length to avoid trapping on indexing/slicing (Length reports INT_MAX).
        return ValueExpression(new CudaValueIr(
            $"csharp2cuda_array_view<{typeName}>({name}, 2147483647)",
            invocation.Type,
            CudaEffectIr.None,
            false,
            location)
        {
            ViewMutability = CudaViewMutability.Writable
        });
    }

    private CudaExpressionIr LowerFunctionsVolatileLoad(IInvocationOperation invocation)
    {
        var location = invocation.Syntax.GetLocation();
        var target = invocation.Arguments.FirstOrDefault(static item => item.Parameter?.Ordinal == 0)?.Value;
        if (target is null || !IsVariable(target))
        {
            ReportUnsupported(target?.Syntax ?? invocation.Syntax);
            return InvalidExpression(location);
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var place = LowerPlace(target);
        var readOnly = place.HoldsReadOnlyPointer ||
            IsReadOnlyPlace(target, throughCasts: true) ||
            CudaStorageAnalysis.IsConstInCuda(target, function);
        var address = PinAddress(readOnly ? place with { IsConst = true } : place, prefix);
        var elementType = ResolveType(invocation.Type) ?? invocation.Type!;
        var cudaType = FormatType(elementType, place.HoldsReadOnlyPointer, location);
        var pointerCast = readOnly ? $"{cudaType} const volatile*" : $"{cudaType} volatile*";
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr($"(*(({pointerCast})({address})))", elementType, CudaEffectIr.Call, false, location)
            {
                PointsToReadOnly = place.HoldsReadOnlyPointer
            });
    }

    private CudaExpressionIr LowerFunctionsVolatileStore(IInvocationOperation invocation)
    {
        var location = invocation.Syntax.GetLocation();
        var ordered = invocation.Arguments.OrderBy(static item => item.Syntax.SpanStart).ToArray();
        var targetArg = ordered.FirstOrDefault(static item => item.Parameter?.Ordinal == 0)?.Value;
        var valueArg = ordered.FirstOrDefault(static item => item.Parameter?.Ordinal == 1)?.Value;
        if (targetArg is null || valueArg is null || !IsVariable(targetArg))
        {
            ReportUnsupported(targetArg?.Syntax ?? invocation.Syntax);
            return InvalidExpression(location);
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var place = LowerPlace(targetArg);
        RejectWrite(place, targetArg);
        var address = "nullptr";
        var value = "0";
        var slotOperands = new List<OperandSlot>();
        foreach (var argument in ordered)
        {
            PinEarlierOperands(slotOperands, argument.Value, prefix);
            var code = argument.Parameter?.Ordinal == 0
                ? PinAddress(place, prefix)
                : Materialize(LowerOperation(argument.Value), prefix).Code;
            slotOperands.Add(new OperandSlot(argument.Value, code));
            if (argument.Parameter?.Ordinal == 0)
                address = code;
            else if (argument.Parameter?.Ordinal == 1)
                value = code;
        }
        var elementType = ResolveType(targetArg.Type) ?? targetArg.Type!;
        var cudaType = FormatType(elementType, false, location);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"(*(({cudaType} volatile*)({address})) = ({cudaType})({value}))",
                invocation.Type,
                CudaEffectIr.Call,
                false,
                location));
    }

    private bool TryGetValidSharedName(IOperation? nameArg, out string name)
    {
        if (nameArg?.ConstantValue is not { HasValue: true, Value: string value })
        {
            ReportUnsupported(nameArg?.Syntax ?? function.Syntax.Node);
            name = string.Empty;
            return false;
        }
        if (!CudaIdentifier.IsValid(value))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidIdentifier,
                nameArg.Syntax.GetLocation(),
                value));
            name = string.Empty;
            return false;
        }
        name = value;
        return true;
    }

    private bool RegisterFunctionsShared(string name, string typeName, int length, Location location)
    {
        if (functionsSharedNames.TryGetValue(name, out var existing))
        {
            if (string.Equals(existing.TypeName, typeName, StringComparison.Ordinal) && existing.Length == length)
                return true;
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                location,
                $"shared '{name}'"));
            return false;
        }
        if (GetReservedSharedNames().Contains(name))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidIdentifier,
                location,
                name));
            return false;
        }
        functionsSharedNames.Add(name, (typeName, length));
        functionsSharedDeclarations.Add(new CudaStorageDeclarationStatementIr(
            typeName,
            name,
            length == 0 ? CudaStorageKind.SharedScalar : CudaStorageKind.SharedArray,
            length,
            0,
            location));
        return true;
    }

    private HashSet<string> GetReservedSharedNames()
    {
        if (functionsReservedSharedNames is not null)
            return functionsReservedSharedNames;
        var reserved = new HashSet<string>(StringComparer.Ordinal);
        foreach (var parameter in function.Symbol.Parameters)
        {
            reserved.Add(parameter.Name);
            if (plan.TryGetIdentifier(parameter, out var parameterId))
                reserved.Add(parameterId);
        }
        CollectOwnLocalNames(function.Syntax.Node, reserved);
        foreach (var other in plan.Functions)
            reserved.Add(other.EmittedName);
        foreach (var structure in plan.Structs)
            reserved.Add(structure.EmittedName);
        foreach (var constant in plan.ConstantArrays)
            reserved.Add(constant.EmittedName);
        functionsReservedSharedNames = reserved;
        return reserved;
    }

    private void CollectOwnLocalNames(SyntaxNode root, HashSet<string> reserved)
    {
        var stack = new Stack<SyntaxNode>();
        foreach (var child in root.ChildNodes())
            stack.Push(child);
        while (stack.Count > 0)
        {
            var node = stack.Pop();
            if (node is LocalFunctionStatementSyntax or AnonymousFunctionExpressionSyntax)
                continue;
            if (node is VariableDeclaratorSyntax or ForEachStatementSyntax or SingleVariableDesignationSyntax &&
                semanticModel.GetDeclaredSymbol(node) is ILocalSymbol local)
            {
                reserved.Add(local.Name);
                if (plan.TryGetIdentifier(local, out var localId))
                    reserved.Add(localId);
            }
            foreach (var child in node.ChildNodes())
                stack.Push(child);
        }
    }

    private bool TryLowerFunctionsObjectCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        out CudaExpressionIr result)
    {
        var location = creation.Syntax.GetLocation();
        if (CudaFunctionsMetadata.IsCLongOrCULong(structure))
        {
            result = LowerCLongCreation(creation, structure, location);
            return true;
        }
        if (CudaFunctionsMetadata.IsAtomicRefType(structure))
        {
            result = LowerFunctionsAtomicRefCreation(creation, structure, location);
            return true;
        }
        if (CudaFunctionsMetadata.TryGetBuiltInTypeName(structure, out var cudaName) &&
            string.Equals(cudaName, "dim3", StringComparison.Ordinal))
        {
            result = LowerDim3Creation(creation, structure, location);
            return true;
        }
        result = null!;
        return false;
    }

    private CudaExpressionIr LowerCLongCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        Location location)
    {
        var cudaType = CudaFunctionsMetadata.IsCLong(structure) ? "long" : "unsigned long";
        if (creation.Arguments.IsEmpty)
            return ValueExpression(new CudaValueIr($"(({cudaType})0)", structure, CudaEffectIr.None, false, location));
        var operand = creation.Arguments[0].Value;
        while (operand is IConversionOperation { Conversion.IsImplicit: true } conversion &&
               conversion.Type?.SpecialType is SpecialType.System_IntPtr or SpecialType.System_UIntPtr)
        {
            operand = conversion.Operand;
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var value = Materialize(LowerOperation(operand), prefix).Code;
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr($"(({cudaType})({value}))", structure, CudaEffectIr.None, false, location));
    }

    private CudaExpressionIr LowerFunctionsAtomicRefCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        Location location)
    {
        plan.RequireAtomics();
        plan.RequireCudaAtomicHeader();
        var typeName = FormatAtomicRefTypeName(creation, structure, location, out var valid);
        if (!valid)
        {
            var scopeArg = creation.Arguments.FirstOrDefault(static item => item.Parameter?.Ordinal == 1);
            ReportUnsupported(scopeArg?.Syntax ?? creation.Syntax);
            return InvalidExpression(location);
        }
        var targetArg = creation.Arguments.FirstOrDefault(static item => item.Parameter?.Ordinal == 0)?.Value;
        if (targetArg is null || !IsVariable(targetArg))
        {
            ReportUnsupported(targetArg?.Syntax ?? creation.Syntax);
            return InvalidExpression(location);
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var place = LowerPlace(targetArg);
        RejectWrite(place, targetArg);
        var reference = LowerCppReferencePlace(targetArg, place, prefix);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr($"{typeName}({reference})", structure, CudaEffectIr.None, false, location));
    }

    private CudaExpressionIr LowerDim3Creation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        Location location)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var ordered = creation.Arguments.OrderBy(static item => item.Syntax.SpanStart).ToArray();
        var args = new string?[ordered.Length];
        var slotOperands = new List<OperandSlot>();
        foreach (var argument in ordered)
        {
            var ordinal = argument.Parameter?.Ordinal ?? 0;
            PinEarlierOperands(slotOperands, argument.Value, prefix);
            var value = Materialize(LowerOperation(argument.Value), prefix).Code;
            slotOperands.Add(new OperandSlot(argument.Value, value));
            args[ordinal] = argument.Value.Type?.SpecialType == SpecialType.System_UInt32
                ? $"((unsigned int)({value}))"
                : value;
        }
        var constructed = new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"dim3({string.Join(", ", args)})",
                structure,
                CudaEffectIr.None,
                false,
                location));
        return LowerInitializedCreation(creation, structure, constructed);
    }

    private bool TryLowerFunctionsConversion(IConversionOperation conversion, out CudaExpressionIr result)
    {
        var location = conversion.Syntax.GetLocation();
        if (conversion.Operand is IPropertyReferenceOperation { Instance: { } instance } prop &&
            CudaFunctionsMetadata.IsCLongValueProperty(prop.Property))
        {
            var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var value = Materialize(LowerOperation(instance), prefix).Code;
            var targetType = FormatType(conversion.Type!, false, location);
            result = new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr($"(({targetType})({value}))", conversion.Type, CudaEffectIr.None, false, location));
            return true;
        }
        if (conversion.OperatorMethod is { } method && CudaFunctionsMetadata.IsCLongOrCULong(method.ContainingType))
        {
            var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var value = Materialize(LowerOperation(conversion.Operand), prefix).Code;
            var targetType = FormatType(conversion.Type!, false, location);
            result = new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr($"(({targetType})({value}))", conversion.Type, CudaEffectIr.None, false, location));
            return true;
        }
        if (conversion.OperatorMethod is { } dimMethod &&
            CudaFunctionsMetadata.IsInFunctionsNamespace(dimMethod.ContainingType) &&
            CudaFunctionsMetadata.TryGetCudaName(dimMethod, out var cudaName) &&
            cudaName is "dim3" or "operator uint3")
        {
            var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var value = Materialize(LowerOperation(conversion.Operand), prefix).Code;
            var code = string.Equals(cudaName, "dim3", StringComparison.Ordinal)
                ? conversion.Operand.Type?.SpecialType == SpecialType.System_UInt32
                    ? $"dim3(((unsigned int)({value})))"
                    : $"dim3({value})"
                : $"static_cast<uint3>({value})";
            result = new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr(code, conversion.Type, CudaEffectIr.None, false, location));
            return true;
        }
        if (IsNativeIntegerCast(conversion))
        {
            var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var value = Materialize(LowerOperation(conversion.Operand), prefix).Code;
            var targetType = FormatType(conversion.Type!, false, location);
            result = new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr($"(({targetType})({value}))", conversion.Type, CudaEffectIr.None, false, location));
            return true;
        }
        result = null!;
        return false;
    }

    private bool IsNativeIntegerCast(IConversionOperation conversion) =>
        conversion.OperatorMethod is null &&
        conversion.Type is { } target &&
        conversion.Operand.Type is { } source &&
        (target.IsNativeIntegerType || source.IsNativeIntegerType) &&
        (IsIntegral(EffectiveType(source)) || source.IsNativeIntegerType || source is IPointerTypeSymbol) &&
        (IsIntegral(EffectiveType(target)) || target.IsNativeIntegerType || target is IPointerTypeSymbol);
}
