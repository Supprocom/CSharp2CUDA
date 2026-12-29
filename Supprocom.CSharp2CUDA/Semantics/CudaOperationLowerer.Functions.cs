using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Emission;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaOperationLowerer
{
    private static readonly List<string> EmptyArguments = [];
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
            CudaCallKind.FunctionsFloatFtz => LowerFunctionsFloatFtzCall(invocation, targetMethod, call, preserveReference),
            CudaCallKind.FunctionsLaunch => LowerFunctionsLaunchCore(invocation, isClusterLaunch: false),
            CudaCallKind.FunctionsClusterLaunch => LowerFunctionsLaunchCore(invocation, isClusterLaunch: true),
            CudaCallKind.FunctionsTileLaunch => LowerFunctionsTileLaunch(invocation),
            CudaCallKind.FunctionsShared => LowerFunctionsShared(invocation, targetMethod, preserveReference),
            CudaCallKind.FunctionsSharedArray => LowerFunctionsSharedArray(invocation, targetMethod),
            CudaCallKind.FunctionsSharedDynamic => LowerFunctionsSharedDynamic(invocation, targetMethod),
            CudaCallKind.FunctionsVolatileLoad => LowerFunctionsVolatileLoad(invocation),
            CudaCallKind.FunctionsVolatileStore => LowerFunctionsVolatileStore(invocation),
            CudaCallKind.FunctionsAtomicRefMethod => LowerFunctionsAtomicRefMethod(invocation, targetMethod, call),
            CudaCallKind.FunctionsNewArray => LowerFunctionsNewArray(invocation, targetMethod),
            CudaCallKind.FunctionsDeleteArray => LowerFunctionsDeleteArray(invocation, targetMethod),
            CudaCallKind.FunctionsCall
                when string.Equals(call.Name, "__builtin_assume_aligned", StringComparison.Ordinal) &&
                     targetMethod.ReturnsByRef => LowerFunctionsAssumeAligned(invocation, targetMethod, preserveReference),
            _ => LowerFunctionsCall(invocation, targetMethod, call, preserveReference)
        };

    private CudaExpressionIr LowerFunctionsFloatFtzCall(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        bool preserveReference)
    {
        if (!CudaFloatFtzMetadata.TryGetPlan(call.Name, out var ftzPlan))
            return UnsupportedExpression(invocation);
        var location = invocation.Syntax.GetLocation();
        CudaFunctionsMetadata.CollectHeadersForCallName(call.Name, targetMethod, plan);
        plan.RecordFloatFtzHelpers(ftzPlan);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var (argList, spanViewCode, spanViewMutability) = LowerFunctionsCallArguments(
            invocation, targetMethod, call.Name, null, prefix, location);
        var callCode = FormatFunctionsFloatFtzCall(ftzPlan, targetMethod, argList);
        if (callCode is null)
            return UnsupportedExpression(invocation);
        var resultType = ResolveType(invocation.Type);
        RecordFunctionsTypeHeaders(resultType);
        return FinalizeFunctionsCallResult(
            targetMethod, resultType, callCode, spanViewCode, spanViewMutability, preserveReference, prefix, location);
    }

    private string? FormatFunctionsFloatFtzCall(
        CudaFloatFtzPlan ftzPlan,
        IMethodSymbol targetMethod,
        List<string> arguments) => ftzPlan.Strategy switch
        {
            CudaFloatFtzStrategy.HelperCall =>
                $"{ftzPlan.TargetName}({JoinArguments(arguments)})",
            CudaFloatFtzStrategy.WrapAllFloatInOut =>
                $"{CudaFloatFtzMetadata.FlushHelperName}({ftzPlan.TargetName}({FormatWrappedFloatFtzArguments(arguments, targetMethod, wrapFloatOnly: false)}))",
            CudaFloatFtzStrategy.WrapFloatArgsOnly =>
                $"{CudaFloatFtzMetadata.FlushHelperName}({ftzPlan.TargetName}({FormatWrappedFloatFtzArguments(arguments, targetMethod, wrapFloatOnly: true)}))",
            CudaFloatFtzStrategy.WrapInputOnly =>
                $"{ftzPlan.TargetName}({FormatWrappedFloatFtzArguments(arguments, targetMethod, wrapFloatOnly: false)})",
            _ => null
        };

    private static string JoinArguments(List<string> arguments) => arguments.Count switch
    {
        0 => string.Empty,
        1 => arguments[0],
        2 => $"{arguments[0]}, {arguments[1]}",
        3 => $"{arguments[0]}, {arguments[1]}, {arguments[2]}",
        _ => string.Join(", ", arguments)
    };

    private string FormatWrappedFloatFtzArguments(
        List<string> arguments,
        IMethodSymbol targetMethod,
        bool wrapFloatOnly)
    {
        if (arguments.Count == 0)
            return string.Empty;
        var wrapped = new string[arguments.Count];
        for (var index = 0; index < arguments.Count; index++)
        {
            var shouldWrap = !wrapFloatOnly ||
                (index < targetMethod.Parameters.Length &&
                 (ResolveType(targetMethod.Parameters[index].Type) ?? targetMethod.Parameters[index].Type).SpecialType ==
                     SpecialType.System_Single);
            wrapped[index] = shouldWrap
                ? $"{CudaFloatFtzMetadata.FlushHelperName}({arguments[index]})"
                : arguments[index];
        }
        return string.Join(", ", wrapped);
    }

    private CudaExpressionIr LowerFunctionsCall(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        bool preserveReference)
    {
        var location = invocation.Syntax.GetLocation();
        CudaFunctionsMetadata.CollectHeadersForCallName(call.Name, targetMethod, plan);
        if (CheckBarrierInitCompletion(invocation, targetMethod, call.Name))
            return InvalidExpression(location);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        if (string.Equals(call.Name, "&", StringComparison.Ordinal))
        {
            var ptrCode = LowerFunctionsMakePtr(invocation, prefix);
            return new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr(ptrCode, ResolveType(invocation.Type), CudaEffectIr.None, false, location));
        }
        var receiver = LowerFunctionsInstanceReceiver(invocation, targetMethod, prefix);
        HashSet<int>? templateParamOrdinals = null;
        var templateSuffix = string.Empty;
        if (targetMethod.IsGenericMethod ||
            call.Name.StartsWith("cuda::tiles::", StringComparison.Ordinal) ||
            CudaFunctionsMetadata.HasTemplateArgumentParameters(targetMethod))
        {
            templateSuffix = BuildFunctionsTemplateSuffix(invocation, targetMethod, call.Name, location, ref templateParamOrdinals);
        }
        var (argList, spanViewCode, spanViewMutability) = LowerFunctionsCallArguments(invocation, targetMethod, call.Name, templateParamOrdinals, prefix, location);
        var callee = receiver is null
            ? FormatFunctionsStaticCallee(targetMethod, call.Name)
            : $"{receiver}.{call.Name}";
        var argsCode = JoinArguments(argList);
        var callCode = call.Name is "cuda::tiles::extents" or "cuda::tiles::tensor_span" or "cuda::tiles::partition_view"
            ? $"{callee}{{{argsCode}}}"
            : $"{callee}{templateSuffix}({argsCode})";
        var resultType = ResolveType(invocation.Type);
        RecordFunctionsTypeHeaders(resultType);
        return FinalizeFunctionsCallResult(
            targetMethod, resultType, callCode, spanViewCode, spanViewMutability, preserveReference, prefix, location);
    }

    private string? LowerFunctionsInstanceReceiver(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (targetMethod.IsStatic || invocation.Instance is null)
            return null;
        if (IsVariable(invocation.Instance))
            return LowerCppReferencePlace(invocation.Instance, LowerPlace(invocation.Instance), prefix);
        return Materialize(LowerOperation(invocation.Instance), prefix).Code;
    }

    private (List<string> Args, string? SpanViewCode, CudaViewMutability SpanViewMutability) LowerFunctionsCallArguments(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        string callName,
        HashSet<int>? templateParamOrdinals,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        Location location)
    {
        var paramCount = targetMethod.Parameters.Length;
        if (paramCount == 0 && invocation.Arguments.IsEmpty)
            return (EmptyArguments, null, CudaViewMutability.None);
        var arguments = new string?[paramCount];
        var slots = new List<(OperandSlot Slot, int Index)>(paramCount);
        var slotOperands = new List<OperandSlot>(paramCount);
        var hasCallerInfo = CudaFunctionsMetadata.HasCallerInfoParameters(targetMethod);
        List<string>? paramsExpanded = null;
        string? spanViewCode = null;
        var spanViewMutability = CudaViewMutability.None;
        foreach (var argument in OrderArgumentsBySpan(invocation.Arguments, excludeDefaultValues: true))
        {
            if (argument.Parameter is null)
            {
                ReportArgList(argument.Syntax);
                continue;
            }
            var parameter = targetMethod.Parameters[argument.Parameter.Ordinal];
            if ((templateParamOrdinals is not null && templateParamOrdinals.Contains(parameter.Ordinal)) ||
                (hasCallerInfo && CudaFunctionsMetadata.IsCallerInfoParameter(parameter)))
                continue;
            if (argument.ArgumentKind is ArgumentKind.ParamArray or ArgumentKind.ParamCollection || parameter.IsParams)
            {
                paramsExpanded = [];
                ExpandFunctionsParamsArgument(argument, callName, paramsExpanded, prefix);
                continue;
            }
            PinEarlierOperands(slotOperands, argument.Value, prefix);
            var code = LowerFunctionsArgument(argument.Value, parameter, callName, prefix, out var usedSpanView, out var usedSpanMutability);
            if (usedSpanView is not null && spanViewCode is null)
            {
                spanViewCode = usedSpanView;
                spanViewMutability = usedSpanMutability;
            }
            var slot = new OperandSlot(argument.Value, code);
            slotOperands.Add(slot);
            slots.Add((slot, parameter.Ordinal));
        }
        foreach (var (slot, index) in slots)
            arguments[index] = slot.Code;
        var result = AssembleFunctionsCallArguments(targetMethod, arguments, paramsExpanded, templateParamOrdinals, hasCallerInfo, location);
        return (result, spanViewCode, spanViewMutability);
    }

    private List<string> AssembleFunctionsCallArguments(
        IMethodSymbol targetMethod,
        string?[] arguments,
        List<string>? paramsExpanded,
        HashSet<int>? templateParamOrdinals,
        bool hasCallerInfo,
        Location location)
    {
        var result = new List<string>(arguments.Length + (paramsExpanded?.Count ?? 0));
        for (var index = 0; index < targetMethod.Parameters.Length; index++)
        {
            if (templateParamOrdinals is not null && templateParamOrdinals.Contains(index))
                continue;
            var parameter = targetMethod.Parameters[index];
            if (hasCallerInfo && CudaFunctionsMetadata.IsCallerInfoParameter(parameter))
                continue;
            if (parameter.IsParams && paramsExpanded is not null)
            {
                result.AddRange(paramsExpanded);
                continue;
            }
            if (arguments[index] is { } supplied)
            {
                result.Add(supplied);
                continue;
            }
            if (parameter.IsParams)
                continue;
            if (TryFormatFunctionsDefaultArgument(parameter, location) is { } defaulted)
                result.Add(defaulted);
        }
        return result;
    }

    private string LowerFunctionsArgument(
        IOperation operation,
        IParameterSymbol parameter,
        string callName,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        out string? usedSpanView,
        out CudaViewMutability usedSpanMutability)
    {
        usedSpanView = null;
        usedSpanMutability = CudaViewMutability.None;
        var location = operation.Syntax.GetLocation();
        var parameterType = ResolveType(parameter.Type) ?? parameter.Type;
        if (parameterType.SpecialType == SpecialType.System_String)
            return LowerFunctionsStringArgument(operation, callName);
        if (parameterType.TypeKind == TypeKind.Delegate)
            return LowerFunctionsDelegateArgument(operation, prefix);
        if (parameterType.TypeKind == TypeKind.Enum)
        {
            RecordFunctionsTypeHeaders(parameterType);
            if (parameter.RefKind == RefKind.None &&
                operation.ConstantValue is { HasValue: true, Value: not null } enumConst &&
                CudaFunctionsMetadata.TryGetEnumValueCudaName(parameterType, enumConst.Value, out var enumCudaName))
            {
                return enumCudaName;
            }
        }
        if (CudaFunctionsMetadata.IsTemplateConstructorType(parameterType))
            return LowerFunctionsTemplateConstructorArgument(operation, parameter, prefix);
        var cudaType = FormatType(parameterType, false, location);
        if (parameter.RefKind == RefKind.None)
            return LowerFunctionsValueArgument(operation, parameter, parameterType, cudaType, callName, prefix, out usedSpanView, out usedSpanMutability);
        return LowerFunctionsRefArgument(operation, parameter, parameterType, cudaType, callName, location, prefix);
    }

    private string LowerFunctionsValueArgument(
        IOperation operation,
        IParameterSymbol parameter,
        ITypeSymbol parameterType,
        string cudaType,
        string callName,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        out string? usedSpanView,
        out CudaViewMutability usedSpanMutability)
    {
        usedSpanView = null;
        usedSpanMutability = CudaViewMutability.None;
        RejectReadOnlyArgument(operation, parameter);
        if (plan.IsArrayViewType(parameterType))
        {
            var loweredView = LowerOperation(operation);
            usedSpanMutability = loweredView.Value.ViewMutability;
            var view = Materialize(loweredView, prefix).Code;
            usedSpanView = view;
            return $"({view}.data)";
        }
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

    private string LowerFunctionsRefArgument(
        IOperation operation,
        IParameterSymbol parameter,
        ITypeSymbol parameterType,
        string cudaType,
        string callName,
        Location location,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (operation is IDeclarationExpressionOperation { Expression: ILocalReferenceOperation declared })
        {
            var localType = ResolveType(declared.Type) ?? declared.Type!;
            var localCudaType = FormatType(localType, false, location);
            var localName = plan.GetIdentifier(declared.Local);
            prefix.Add(new CudaVariableDeclarationStatementIr(localCudaType, localName, null, false, location));
            operation = declared;
        }
        if (CudaFunctionsMetadata.IsFunctionsRefObjectType(parameterType) ||
            CudaFunctionsMetadata.IsFillFragmentValueParameter(callName, parameter))
        {
            if (IsVariable(operation))
                return LowerCppReferencePlace(operation, LowerPlace(operation), prefix);
            if (parameter.RefKind == RefKind.In)
                return Materialize(LowerOperation(operation), prefix).Code;
            ReportUnsupported(operation.Syntax);
            return "csharp2cuda_invalid";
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
        var ordered = OrderArgumentsBySpan(invocation.Arguments);
        var addressArg = FindArgumentByOrdinal(ordered, 0)?.Value;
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
        RecordFunctionsTypeHeaders(resultType);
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
        foreach (var argument in OrderArgumentsBySpan(invocation.Arguments, excludeDefaultValues: true))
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

    private string? TryFormatFunctionsDefaultArgument(IParameterSymbol parameter, Location location)
    {
        if (!parameter.HasExplicitDefaultValue)
            return "csharp2cuda_invalid";
        var parameterType = ResolveType(parameter.Type) ?? parameter.Type;
        if (parameterType.TypeKind == TypeKind.Enum &&
            parameter.ExplicitDefaultValue is not null &&
            CudaFunctionsMetadata.TryGetEnumValueCudaName(parameterType, parameter.ExplicitDefaultValue, out var enumName))
        {
            RecordFunctionsTypeHeaders(parameterType);
            return enumName;
        }
        var cudaType = FormatType(parameterType, false, location);
        if (parameter.ExplicitDefaultValue is null && parameterType.IsValueType)
        {
            RecordFunctionsTypeHeaders(parameterType);
            return $"{cudaType}{{}}";
        }
        var literal = FormatConstant(parameter.ExplicitDefaultValue, parameterType);
        if (parameterType.TypeKind == TypeKind.Enum &&
            CudaFunctionsMetadata.TryGetBuiltInTypeName(parameterType, out _))
        {
            RecordFunctionsTypeHeaders(parameterType);
            return $"(({cudaType})({literal}))";
        }
        return CudaFunctionsMetadata.IsScalarOrCLongCastType(parameterType)
            ? $"(({cudaType})({literal}))"
            : literal;
    }

    private string? TryGetFunctionsLocalTypeName(
        ILocalSymbol local,
        ExpressionSyntax? initializerSyntax,
        Location location,
        IOperation? initializerOperation = null)
    {
        if (CudaFunctionsMetadata.IsTileBraceType(local.Type))
            return "auto";
        while (initializerSyntax is ParenthesizedExpressionSyntax parenthesized)
            initializerSyntax = parenthesized.Expression;
        if (CudaFunctionsMetadata.IsPipelineSharedStateType(local.Type))
            return TryGetPipelineStateLocalTypeName(local, initializerSyntax, location, initializerOperation);
        if (CudaFunctionsMetadata.IsTemplateConstructorType(local.Type))
            return TryGetFunctionsTemplateLocalTypeName(local, initializerSyntax, initializerOperation);
        if (!CudaFunctionsMetadata.IsAtomicRefType(local.Type))
            return null;
        return TryGetAtomicRefLocalTypeName(local, initializerSyntax, location, initializerOperation);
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
                FindArgumentByOrdinal(creation.Arguments, 1) is not null,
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
        var scopeArg = FindArgumentByOrdinal(creation.Arguments, 1)?.Value;
        if (scopeArg is null)
            return $"cuda::atomic_ref<{cudaElement}>";
        if (CudaFunctionsMetadata.TryGetCudaScope(scopeArg, out var scope))
            return $"cuda::atomic_ref<{cudaElement}, {scope}>";
        valid = false;
        return $"cuda::atomic_ref<{cudaElement}>";
    }

    private CudaExpressionIr LowerFunctionsShared(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        bool preserveReference)
    {
        var location = invocation.Syntax.GetLocation();
        var nameArg = FindArgumentByOrdinal(invocation.Arguments, 0)?.Value;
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
        var nameArg = FindArgumentByOrdinal(invocation.Arguments, 0)?.Value;
        var lengthArg = FindArgumentByOrdinal(invocation.Arguments, 1)?.Value;
        if (!TryGetValidSharedName(nameArg, out var name))
            return InvalidExpression(location);
        if (!TryGetSharedArrayLength(lengthArg, out var length) || length <= 0)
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

    private bool TryGetSharedArrayLength(IOperation? lengthArg, out int length)
    {
        if (lengthArg?.ConstantValue is { HasValue: true, Value: int constant })
        {
            length = constant;
            return true;
        }
        if (lengthArg?.Syntax is ExpressionSyntax expression &&
            plan.TryGetCompileTimeInt(expression, semanticModel, out length))
        {
            return true;
        }
        length = 0;
        return false;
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
        var target = FindArgumentByOrdinal(invocation.Arguments, 0)?.Value;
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
        RecordFunctionsTypeHeaders(elementType);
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
        var ordered = OrderArgumentsBySpan(invocation.Arguments);
        var targetArg = FindArgumentByOrdinal(ordered, 0)?.Value;
        var valueArg = FindArgumentByOrdinal(ordered, 1)?.Value;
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
        RecordFunctionsTypeHeaders(elementType);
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
        if (CudaFunctionsMetadata.IsPipelineSharedStateType(structure))
        {
            var stateType = FormatPipelineSharedStateTypeName(creation, location, out _);
            result = ValueExpression(new CudaValueIr($"{stateType}()", structure, CudaEffectIr.None, false, location));
            return true;
        }
        if (CudaFunctionsMetadata.IsTileBraceType(structure) &&
            CudaFunctionsMetadata.TryGetBuiltInTypeName(structure, out var braceName))
        {
            var bracePrefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var braceArgs = new List<string>();
            foreach (var argument in OrderArgumentsBySpan(creation.Arguments))
            {
                if (argument.ArgumentKind is ArgumentKind.ParamArray or ArgumentKind.ParamCollection || argument.Parameter?.IsParams == true)
                    ExpandFunctionsParamsArgument(argument, braceName, braceArgs, bracePrefix);
                else
                    braceArgs.Add(Materialize(LowerOperation(argument.Value), bracePrefix).Code);
            }
            result = new CudaExpressionIr(
                bracePrefix.ToImmutable(),
                new CudaValueIr($"{braceName}{{{string.Join(", ", braceArgs)}}}", structure, CudaEffectIr.None, false, location));
            return true;
        }
        if (CudaFunctionsMetadata.TryGetBuiltInTypeName(structure, out var cudaName) &&
            string.Equals(cudaName, "dim3", StringComparison.Ordinal))
        {
            result = LowerDim3Creation(creation, structure, location);
            return true;
        }
        return TryLowerFunctionsAdditionalCreation(creation, structure, location, out result);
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
            var scopeArg = FindArgumentByOrdinal(creation.Arguments, 1);
            ReportUnsupported(scopeArg?.Syntax ?? creation.Syntax);
            return InvalidExpression(location);
        }
        var targetArg = FindArgumentByOrdinal(creation.Arguments, 0)?.Value;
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
        var ordered = OrderArgumentsBySpan(creation.Arguments);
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
            string.Equals(cudaName, "dim3", StringComparison.Ordinal))
        {
            var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var value = Materialize(LowerOperation(conversion.Operand), prefix).Code;
            var code = conversion.Operand.Type?.SpecialType == SpecialType.System_UInt32
                ? $"dim3(((unsigned int)({value})))"
                : $"dim3({value})";
            result = new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr(code, conversion.Type, CudaEffectIr.None, false, location));
            return true;
        }
        if (TryLowerFunctionsExtendedConversion(conversion, out result))
            return true;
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
