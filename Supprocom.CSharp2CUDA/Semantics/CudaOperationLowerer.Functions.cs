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
    private Dictionary<string, (string TypeName, int Length)>? functionsSharedNames;
    private Dictionary<string, string>? functionsDynamicSharedNames;
    private Dictionary<ILocalSymbol, string>? functionsAtomicRefTypes;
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
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        string? callCode;
        string? spanViewCode;
        CudaViewMutability spanViewMutability;
        if (ftzPlan.Strategy == CudaFloatFtzStrategy.HelperCall)
        {
            var (argsCode, svCode, svMutability) = LowerFunctionsCallArgsCode(
                invocation, targetMethod, call.Name, null, ref prefix, location);
            callCode = $"{ftzPlan.TargetName}({argsCode})";
            spanViewCode = svCode;
            spanViewMutability = svMutability;
        }
        else if (!TryLowerStandardFloatFtzCall(
                     invocation, targetMethod, call.Name, ftzPlan, ref prefix,
                     out callCode, out spanViewCode, out spanViewMutability))
        {
            var (argList, svCode, svMutability) = LowerFunctionsCallArguments(
                invocation, targetMethod, call.Name, null, ref prefix, location);
            callCode = FormatFunctionsFloatFtzCall(ftzPlan, targetMethod, argList);
            spanViewCode = svCode;
            spanViewMutability = svMutability;
        }
        if (callCode is null)
            return UnsupportedExpression(invocation);
        var resultType = invocation.Type is { SpecialType: not SpecialType.None }
            ? invocation.Type
            : ResolveType(invocation.Type);
        RecordFunctionsTypeHeaders(resultType);
        return FinalizeFunctionsCallResult(
            targetMethod, resultType, callCode, spanViewCode, spanViewMutability, preserveReference, prefix, location);
    }

    private bool TryLowerStandardFloatFtzCall(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        string callName,
        CudaFloatFtzPlan ftzPlan,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
        out string? callCode,
        out string? spanViewCode,
        out CudaViewMutability spanViewMutability)
    {
        callCode = null;
        spanViewCode = null;
        spanViewMutability = CudaViewMutability.None;
        var paramCount = targetMethod.Parameters.Length;
        if (paramCount is < 1 or > 3 ||
            invocation.Arguments.Length != paramCount ||
            CudaFunctionsMetadata.HasCallerInfoParameters(targetMethod) ||
            !AreStandardPositionalArguments(invocation.Arguments, targetMethod.Parameters))
        {
            return false;
        }
        var wrapFloatOnly = ftzPlan.Strategy == CudaFloatFtzStrategy.WrapFloatArgsOnly;
        var wrappedArgs = LowerStandardFloatFtzWrappedArgs(
            invocation.Arguments, targetMethod, callName, wrapFloatOnly, ref prefix,
            out spanViewCode, out spanViewMutability);
        callCode = ftzPlan.Strategy switch
        {
            CudaFloatFtzStrategy.WrapAllFloatInOut or CudaFloatFtzStrategy.WrapFloatArgsOnly =>
                $"{CudaFloatFtzMetadata.FlushHelperName}({ftzPlan.TargetName}({wrappedArgs}))",
            CudaFloatFtzStrategy.WrapInputOnly =>
                $"{ftzPlan.TargetName}({wrappedArgs})",
            _ => null
        };
        return true;
    }

    private string LowerStandardFloatFtzWrappedArgs(
        ImmutableArray<IArgumentOperation> arguments,
        IMethodSymbol targetMethod,
        string callName,
        bool wrapFloatOnly,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
        out string? spanViewCode,
        out CudaViewMutability spanViewMutability)
    {
        spanViewCode = null;
        spanViewMutability = CudaViewMutability.None;
        var parameters = targetMethod.Parameters;
        var a0 = WrapFloatFtzArgument(
            LowerFunctionsArgument(arguments[0].Value, parameters[0], callName, ref prefix, out var sv0, out var sm0),
            parameters[0], wrapFloatOnly);
        if (sv0 is not null)
        {
            spanViewCode = sv0;
            spanViewMutability = sm0;
        }
        if (arguments.Length == 1)
            return a0;
        var a1 = WrapFloatFtzArgument(
            LowerFunctionsArgument(arguments[1].Value, parameters[1], callName, ref prefix, out var sv1, out var sm1),
            parameters[1], wrapFloatOnly);
        if (sv1 is not null && spanViewCode is null)
        {
            spanViewCode = sv1;
            spanViewMutability = sm1;
        }
        if (arguments.Length == 2)
            return $"{a0}, {a1}";
        var a2 = WrapFloatFtzArgument(
            LowerFunctionsArgument(arguments[2].Value, parameters[2], callName, ref prefix, out var sv2, out var sm2),
            parameters[2], wrapFloatOnly);
        if (sv2 is not null && spanViewCode is null)
        {
            spanViewCode = sv2;
            spanViewMutability = sm2;
        }
        return $"{a0}, {a1}, {a2}";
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
        4 => $"{arguments[0]}, {arguments[1]}, {arguments[2]}, {arguments[3]}",
        _ => string.Join(", ", arguments)
    };

    private static string JoinArray(string[] arguments) => arguments.Length switch
    {
        0 => string.Empty,
        1 => arguments[0],
        2 => $"{arguments[0]}, {arguments[1]}",
        3 => $"{arguments[0]}, {arguments[1]}, {arguments[2]}",
        4 => $"{arguments[0]}, {arguments[1]}, {arguments[2]}, {arguments[3]}",
        _ => string.Join(", ", arguments)
    };

    private static string JoinNullableArray(string?[] arguments) => arguments.Length switch
    {
        0 => string.Empty,
        1 => arguments[0] ?? string.Empty,
        2 => $"{arguments[0]}, {arguments[1]}",
        3 => $"{arguments[0]}, {arguments[1]}, {arguments[2]}",
        4 => $"{arguments[0]}, {arguments[1]}, {arguments[2]}, {arguments[3]}",
        _ => string.Join(", ", arguments)
    };

    private string WrapFloatFtzArgument(string argument, IParameterSymbol parameter, bool wrapFloatOnly)
    {
        var shouldWrap = !wrapFloatOnly ||
            parameter.Type.SpecialType == SpecialType.System_Single ||
            (parameter.Type.SpecialType == SpecialType.None &&
             (ResolveType(parameter.Type) ?? parameter.Type).SpecialType == SpecialType.System_Single);
        return shouldWrap
            ? $"{CudaFloatFtzMetadata.FlushHelperName}({argument})"
            : argument;
    }

    private string FormatWrappedFloatFtzArguments(
        List<string> arguments,
        IMethodSymbol targetMethod,
        bool wrapFloatOnly)
    {
        if (arguments.Count == 0)
            return string.Empty;
        if (arguments.Count == 1 && targetMethod.Parameters.Length >= 1)
            return WrapFloatFtzArgument(arguments[0], targetMethod.Parameters[0], wrapFloatOnly);
        if (arguments.Count == 2 && targetMethod.Parameters.Length >= 2)
        {
            return $"{WrapFloatFtzArgument(arguments[0], targetMethod.Parameters[0], wrapFloatOnly)}, " +
                WrapFloatFtzArgument(arguments[1], targetMethod.Parameters[1], wrapFloatOnly);
        }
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
        return JoinArray(wrapped);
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
        if (string.Equals(call.Name, "&", StringComparison.Ordinal))
        {
            var (ptrPrefix, ptrCode) = LowerFunctionsMakePtr(invocation);
            return new CudaExpressionIr(
                ptrPrefix,
                new CudaValueIr(ptrCode, ResolveType(invocation.Type), CudaEffectIr.None, false, location));
        }
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var receiver = LowerFunctionsInstanceReceiver(invocation, targetMethod, ref prefix);
        HashSet<int>? templateParamOrdinals = null;
        var templateSuffix = string.Empty;
        if (targetMethod.IsGenericMethod ||
            call.Name.StartsWith("cuda::tiles::", StringComparison.Ordinal) ||
            (!targetMethod.Parameters.IsEmpty && CudaFunctionsMetadata.HasTemplateArgumentParameters(targetMethod)))
        {
            templateSuffix = BuildFunctionsTemplateSuffix(invocation, targetMethod, call.Name, location, ref templateParamOrdinals);
        }
        var (argsCode, spanViewCode, spanViewMutability) = LowerFunctionsCallArgsCode(
            invocation, targetMethod, call.Name, templateParamOrdinals, ref prefix, location);
        var callee = receiver is null
            ? FormatFunctionsStaticCallee(targetMethod, call.Name)
            : $"{receiver}.{call.Name}";
        var callCode = call.Name is "cuda::tiles::extents" or "cuda::tiles::tensor_span" or "cuda::tiles::partition_view"
            ? $"{callee}{{{argsCode}}}"
            : templateSuffix.Length == 0
                ? $"{callee}({argsCode})"
                : $"{callee}{templateSuffix}({argsCode})";
        var resultType = invocation.Type is { SpecialType: not SpecialType.None }
            ? invocation.Type
            : ResolveType(invocation.Type);
        RecordFunctionsTypeHeaders(resultType);
        return FinalizeFunctionsCallResult(
            targetMethod, resultType, callCode, spanViewCode, spanViewMutability, preserveReference, prefix, location);
    }

    private (string ArgsCode, string? SpanViewCode, CudaViewMutability SpanViewMutability) LowerFunctionsCallArgsCode(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        string callName,
        HashSet<int>? templateParamOrdinals,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
        Location location)
    {
        var paramCount = targetMethod.Parameters.Length;
        if (paramCount == 0 && invocation.Arguments.IsEmpty)
            return (string.Empty, null, CudaViewMutability.None);
        if (templateParamOrdinals is null &&
            paramCount <= 4 &&
            invocation.Arguments.Length == paramCount &&
            !CudaFunctionsMetadata.HasCallerInfoParameters(targetMethod) &&
            AreStandardPositionalArguments(invocation.Arguments, targetMethod.Parameters))
        {
            return LowerStandardFunctionsCallArgs(invocation.Arguments, targetMethod.Parameters, callName, ref prefix);
        }
        var (argList, spanViewCode, spanViewMutability) = LowerFunctionsCallArguments(
            invocation, targetMethod, callName, templateParamOrdinals, ref prefix, location);
        return (JoinArguments(argList), spanViewCode, spanViewMutability);
    }

    private static bool AreStandardPositionalArguments(
        ImmutableArray<IArgumentOperation> arguments,
        ImmutableArray<IParameterSymbol> parameters)
    {
        var previousSpan = int.MinValue;
        for (var index = 0; index < arguments.Length; index++)
        {
            var argument = arguments[index];
            if (argument.ArgumentKind is ArgumentKind.DefaultValue or ArgumentKind.ParamArray or ArgumentKind.ParamCollection ||
                argument.Parameter?.Ordinal != index ||
                parameters[index].IsParams)
            {
                return false;
            }
            var spanStart = argument.Syntax.SpanStart;
            if (spanStart < previousSpan)
                return false;
            previousSpan = spanStart;
        }
        return true;
    }

    private (string ArgsCode, string? SpanViewCode, CudaViewMutability SpanViewMutability) LowerStandardFunctionsCallArgs(
        ImmutableArray<IArgumentOperation> arguments,
        ImmutableArray<IParameterSymbol> parameters,
        string callName,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        string? spanViewCode = null;
        var spanViewMutability = CudaViewMutability.None;
        var a0 = LowerFunctionsArgument(arguments[0].Value, parameters[0], callName, ref prefix, out var sv0, out var sm0);
        if (sv0 is not null)
        {
            spanViewCode = sv0;
            spanViewMutability = sm0;
        }
        if (arguments.Length == 1)
            return (a0, spanViewCode, spanViewMutability);

        var a1 = LowerFunctionsArgument(arguments[1].Value, parameters[1], callName, ref prefix, out var sv1, out var sm1);
        if (sv1 is not null && spanViewCode is null)
        {
            spanViewCode = sv1;
            spanViewMutability = sm1;
        }
        if (arguments.Length == 2)
            return ($"{a0}, {a1}", spanViewCode, spanViewMutability);

        var a2 = LowerFunctionsArgument(arguments[2].Value, parameters[2], callName, ref prefix, out var sv2, out var sm2);
        if (sv2 is not null && spanViewCode is null)
        {
            spanViewCode = sv2;
            spanViewMutability = sm2;
        }
        if (arguments.Length == 3)
            return ($"{a0}, {a1}, {a2}", spanViewCode, spanViewMutability);

        var a3 = LowerFunctionsArgument(arguments[3].Value, parameters[3], callName, ref prefix, out var sv3, out var sm3);
        if (sv3 is not null && spanViewCode is null)
        {
            spanViewCode = sv3;
            spanViewMutability = sm3;
        }
        return ($"{a0}, {a1}, {a2}, {a3}", spanViewCode, spanViewMutability);
    }

    private string? LowerFunctionsInstanceReceiver(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        if (targetMethod.IsStatic || invocation.Instance is null)
            return null;
        if (IsVariable(invocation.Instance))
            return LowerCppReferencePlace(invocation.Instance, LowerPlace(invocation.Instance), ref prefix);
        return MaterializeFunctionsLazy(LowerOperation(invocation.Instance), ref prefix).Code;
    }

    private (List<string> Args, string? SpanViewCode, CudaViewMutability SpanViewMutability) LowerFunctionsCallArguments(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        string callName,
        HashSet<int>? templateParamOrdinals,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
        Location location)
    {
        var paramCount = targetMethod.Parameters.Length;
        if (paramCount == 0 && invocation.Arguments.IsEmpty)
            return (EmptyArguments, null, CudaViewMutability.None);
        var arguments = new string?[paramCount];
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
                ExpandFunctionsParamsArgument(argument, callName, paramsExpanded, ref prefix);
                continue;
            }
            var code = LowerFunctionsArgument(argument.Value, parameter, callName, ref prefix, out var usedSpanView, out var usedSpanMutability);
            if (usedSpanView is not null && spanViewCode is null)
            {
                spanViewCode = usedSpanView;
                spanViewMutability = usedSpanMutability;
            }
            arguments[parameter.Ordinal] = code;
        }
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
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
        out string? usedSpanView,
        out CudaViewMutability usedSpanMutability)
    {
        usedSpanView = null;
        usedSpanMutability = CudaViewMutability.None;
        var parameterType = parameter.Type.SpecialType != SpecialType.None
            ? parameter.Type
            : ResolveType(parameter.Type) ?? parameter.Type;
        if (parameter.RefKind == RefKind.None &&
            TryFormatPrimitiveSpecialType(parameterType.SpecialType) is { } primitiveCudaType)
        {
            var value = MaterializeFunctionsLazy(LowerOperation(operation), ref prefix).Code;
            if (parameter.Ordinal == 2 &&
                string.Equals(callName, "__builtin_assume_aligned", StringComparison.Ordinal))
            {
                return $"((size_t)({value}))";
            }
            return $"(({primitiveCudaType})({value}))";
        }
        if (parameterType.SpecialType == SpecialType.System_String)
            return LowerFunctionsStringArgument(operation, callName);
        if (parameterType.TypeKind == TypeKind.Delegate)
            return LowerFunctionsDelegateArgument(operation);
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
            return LowerFunctionsTemplateConstructorArgument(operation, parameter, ref prefix);
        var location = operation.Syntax.GetLocation();
        var cudaType = FormatType(parameterType, false, location);
        if (parameter.RefKind == RefKind.None)
            return LowerFunctionsValueArgument(operation, parameter, parameterType, cudaType, callName, ref prefix, out usedSpanView, out usedSpanMutability);
        return LowerFunctionsRefArgument(operation, parameter, parameterType, cudaType, callName, location, ref prefix);
    }

    private string LowerFunctionsValueArgument(
        IOperation operation,
        IParameterSymbol parameter,
        ITypeSymbol parameterType,
        string cudaType,
        string callName,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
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
            var view = MaterializeFunctionsLazy(loweredView, ref prefix).Code;
            usedSpanView = view;
            return $"({view}.data)";
        }
        if (parameterType is IPointerTypeSymbol { PointedAtType.SpecialType: SpecialType.System_Void } &&
            operation is IConversionOperation { Conversion.IsImplicit: true } conversion &&
            (IsReadOnlyPointerExpression(conversion.Operand) ||
             CudaStorageAnalysis.IsConstInCuda(conversion.Operand, function)))
        {
            var readOnlyPointer = MaterializeFunctionsLazy(LowerOperation(conversion.Operand), ref prefix).Code;
            return $"((const void*)({readOnlyPointer}))";
        }
        var value = MaterializeFunctionsLazy(LowerOperation(operation), ref prefix).Code;
        if (parameter.Ordinal == 2 &&
            string.Equals(callName, "__builtin_assume_aligned", StringComparison.Ordinal))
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
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        if (operation is IDeclarationExpressionOperation { Expression: ILocalReferenceOperation declared })
        {
            var localType = ResolveType(declared.Type) ?? declared.Type!;
            var localCudaType = FormatType(localType, false, location);
            var localName = plan.GetIdentifier(declared.Local);
            AddFunctionsPrefix(ref prefix, new CudaVariableDeclarationStatementIr(localCudaType, localName, null, false, location));
            operation = declared;
        }
        if (CudaFunctionsMetadata.IsFunctionsRefObjectType(parameterType) ||
            CudaFunctionsMetadata.IsFillFragmentValueParameter(callName, parameter))
        {
            if (IsVariable(operation))
                return LowerCppReferencePlace(operation, LowerPlace(operation), ref prefix);
            if (parameter.RefKind == RefKind.In)
                return MaterializeFunctionsLazy(LowerOperation(operation), ref prefix).Code;
            ReportUnsupported(operation.Syntax);
            return "csharp2cuda_invalid";
        }
        if (!IsVariable(operation))
        {
            if (parameter.RefKind == RefKind.In)
            {
                var value = MaterializeFunctionsLazy(LowerOperation(operation), ref prefix);
                var builder = prefix ??= ImmutableArray.CreateBuilder<CudaStatementIr>();
                return $"(({cudaType} const*)({AddressOfCopy(value, parameterType, builder, location)}))";
            }
            ReportUnsupported(operation.Syntax);
            return "nullptr";
        }
        var place = LowerPlace(operation);
        var isReadOnlyRef = CudaFunctionsMetadata.IsReadOnlyRefParameter(callName, parameter);
        if (!isReadOnlyRef)
            RejectWrite(place, operation);
        var address = PinFunctionsAddress(isReadOnlyRef ? place with { IsConst = true } : place, ref prefix);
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
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var place = LowerPlace(addressArg);
        var isConstSlot = IsReadOnlyPlace(addressArg, throughCasts: true) ||
            CudaStorageAnalysis.IsConstInCuda(addressArg, function);
        var arguments = new string?[targetMethod.Parameters.Length];
        foreach (var argument in ordered)
        {
            var ordinal = argument.Parameter?.Ordinal ?? 0;
            var operandValue = argument.Value;
            while (ordinal != 0 &&
                   operandValue is IConversionOperation { Conversion.IsImplicit: true } implicitConv &&
                   implicitConv.Type?.IsNativeIntegerType == true)
            {
                operandValue = implicitConv.Operand;
            }
            var code = ordinal == 0
                ? PinFunctionsAddress(isConstSlot ? place with { IsConst = true } : place, ref prefix)
                : $"((size_t)({MaterializeFunctionsLazy(LowerOperation(operandValue), ref prefix).Code}))";
            arguments[ordinal] = code;
        }
        foreach (ref var argument in arguments.AsSpan())
            argument ??= "0";
        var elementType = ResolveType(targetMethod.ReturnType) ?? targetMethod.ReturnType;
        var cudaType = FormatType(elementType, place.HoldsReadOnlyPointer, location);
        var pointerType = isConstSlot ? $"{cudaType} const*" : $"{cudaType}*";
        var castCall = $"static_cast<{pointerType}>(__builtin_assume_aligned({JoinNullableArray(arguments)}))";
        var resultCode = preserveReference ? castCall : $"(*{castCall})";
        var resultType = preserveReference
            ? semanticModel.Compilation.CreatePointerTypeSymbol(elementType)
            : elementType;
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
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
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var receiverOperation = invocation.Instance;
        while (receiverOperation is IParenthesizedOperation parenthesized)
            receiverOperation = parenthesized.Operand;
        string wrappedReceiver;
        if (receiverOperation is IObjectCreationOperation)
        {
            var created = LowerOperation(receiverOperation);
            AddFunctionsPrefixRange(ref prefix, created.Prefix);
            wrappedReceiver = $"({created.Value.Code})";
        }
        else
        {
            wrappedReceiver = MaterializeFunctionsLazy(LowerOperation(invocation.Instance), ref prefix).Code;
        }
        var arguments = LowerFunctionsAtomicRefArguments(invocation, targetMethod, ref prefix);
        var code = $"{wrappedReceiver}.{call.Name}({JoinArray(arguments)})";
        var resultType = ResolveType(invocation.Type);
        RecordFunctionsTypeHeaders(resultType);
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr(code, resultType, CudaEffectIr.Call, false, location));
    }

    private string[] LowerFunctionsAtomicRefArguments(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        var arguments = new string?[targetMethod.Parameters.Length];
        foreach (var argument in OrderArgumentsBySpan(invocation.Arguments, excludeDefaultValues: true))
        {
            if (argument.Parameter is null)
                continue;
            var parameter = targetMethod.Parameters[argument.Parameter.Ordinal];
            arguments[parameter.Ordinal] = LowerFunctionsAtomicRefArgument(argument.Value, parameter, ref prefix);
        }
        foreach (ref var argument in arguments.AsSpan())
            argument ??= "csharp2cuda_invalid";
        return arguments!;
    }

    private string LowerFunctionsAtomicRefArgument(
        IOperation operation,
        IParameterSymbol parameter,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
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
            return LowerCppReferencePlace(operation, place, ref prefix);
        }
        var parameterType = parameter.Type.SpecialType != SpecialType.None
            ? parameter.Type
            : ResolveType(parameter.Type) ?? parameter.Type;
        var value = MaterializeFunctionsLazy(LowerOperation(operation), ref prefix).Code;
        if (TryFormatPrimitiveSpecialType(parameterType.SpecialType) is { } primitiveCudaType)
            return $"(({primitiveCudaType})({value}))";
        var cudaType = FormatType(parameterType, false, operation.Syntax.GetLocation());
        return CudaFunctionsMetadata.IsScalarOrCLongCastType(parameterType)
            ? $"(({cudaType})({value}))"
            : value;
    }

    private string LowerCppReferencePlace(
        IOperation operation,
        CudaPlaceIr place,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        if (place.Packed is null &&
            operation is ILocalReferenceOperation { Local.RefKind: RefKind.None } or
                IParameterReferenceOperation { Parameter.RefKind: RefKind.None })
        {
            AddFunctionsPrefixRange(ref prefix, place.Prefix);
            return place.AccessCode;
        }
        return MaterializeFunctionsTarget(place, ref prefix);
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
        var type = local.Type;
        if (type.SpecialType != SpecialType.None ||
            type.TypeKind is not (TypeKind.Struct or TypeKind.Class) ||
            !CudaFunctionsMetadata.IsInFunctionsNamespace(type))
        {
            return null;
        }
        if (CudaFunctionsMetadata.IsTileBraceType(type))
            return "auto";
        while (initializerSyntax is ParenthesizedExpressionSyntax parenthesized)
            initializerSyntax = parenthesized.Expression;
        if (CudaFunctionsMetadata.IsPipelineSharedStateType(type))
            return TryGetPipelineStateLocalTypeName(local, initializerSyntax, location, initializerOperation);
        if (CudaFunctionsMetadata.IsTemplateConstructorType(type))
            return TryGetFunctionsTemplateLocalTypeName(local, initializerSyntax, initializerOperation);
        if (!CudaFunctionsMetadata.IsAtomicRefType(type))
            return null;
        return TryGetAtomicRefLocalTypeName(local, initializerSyntax, location, initializerOperation);
    }

    private bool RejectScopedAtomicRefArgument(IOperation argumentValue, IParameterSymbol parameter)
    {
        if (parameter.Type.SpecialType != SpecialType.None || !CudaFunctionsMetadata.IsAtomicRefType(parameter.Type))
            return false;
        while (argumentValue is IParenthesizedOperation parenthesized)
            argumentValue = parenthesized.Operand;
        var hasNonDefaultScope = argumentValue switch
        {
            ILocalReferenceOperation { Local: var local } =>
                functionsAtomicRefTypes is not null &&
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
        var dynamicShared = functionsDynamicSharedNames ??= new Dictionary<string, string>(StringComparer.Ordinal);
        if (!dynamicShared.TryGetValue(typeName, out var name))
        {
            name = NewTemporaryName() + "_dynamic_shared";
            dynamicShared.Add(typeName, name);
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
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var place = LowerPlace(target);
        var readOnly = place.HoldsReadOnlyPointer ||
            IsReadOnlyPlace(target, throughCasts: true) ||
            CudaStorageAnalysis.IsConstInCuda(target, function);
        var address = PinFunctionsAddress(readOnly ? place with { IsConst = true } : place, ref prefix);
        var elementType = ResolveType(invocation.Type) ?? invocation.Type!;
        RecordFunctionsTypeHeaders(elementType);
        var cudaType = FormatType(elementType, place.HoldsReadOnlyPointer, location);
        var pointerCast = readOnly ? $"{cudaType} const volatile*" : $"{cudaType} volatile*";
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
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
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var place = LowerPlace(targetArg);
        RejectWrite(place, targetArg);
        var address = "nullptr";
        var value = "0";
        foreach (var argument in ordered)
        {
            var code = argument.Parameter?.Ordinal == 0
                ? PinFunctionsAddress(place, ref prefix)
                : MaterializeFunctionsLazy(LowerOperation(argument.Value), ref prefix).Code;
            if (argument.Parameter?.Ordinal == 0)
                address = code;
            else if (argument.Parameter?.Ordinal == 1)
                value = code;
        }
        var elementType = ResolveType(targetArg.Type) ?? targetArg.Type!;
        RecordFunctionsTypeHeaders(elementType);
        var cudaType = FormatType(elementType, false, location);
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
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
        var sharedNames = functionsSharedNames ??= new Dictionary<string, (string TypeName, int Length)>(StringComparer.Ordinal);
        if (sharedNames.TryGetValue(name, out var existing))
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
        sharedNames.Add(name, (typeName, length));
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
        if (CudaFunctionsMetadata.IsCLongOrCULong(structure))
        {
            result = LowerCLongCreation(creation, structure, creation.Syntax.GetLocation());
            return true;
        }
        if (CudaFunctionsMetadata.IsAtomicRefType(structure))
        {
            result = LowerFunctionsAtomicRefCreation(creation, structure, creation.Syntax.GetLocation());
            return true;
        }
        if (CudaFunctionsMetadata.IsPipelineSharedStateType(structure))
        {
            var location = creation.Syntax.GetLocation();
            var stateType = FormatPipelineSharedStateTypeName(creation, location, out _);
            result = ValueExpression(new CudaValueIr($"{stateType}()", structure, CudaEffectIr.None, false, location));
            return true;
        }
        if (CudaFunctionsMetadata.IsTileBraceType(structure) &&
            CudaFunctionsMetadata.TryGetBuiltInTypeName(structure, out var braceName))
        {
            var location = creation.Syntax.GetLocation();
            ImmutableArray<CudaStatementIr>.Builder? bracePrefix = null;
            var braceArgs = new List<string>();
            foreach (var argument in OrderArgumentsBySpan(creation.Arguments))
            {
                if (argument.ArgumentKind is ArgumentKind.ParamArray or ArgumentKind.ParamCollection || argument.Parameter?.IsParams == true)
                    ExpandFunctionsParamsArgument(argument, braceName, braceArgs, ref bracePrefix);
                else
                    braceArgs.Add(MaterializeFunctionsLazy(LowerOperation(argument.Value), ref bracePrefix).Code);
            }
            result = new CudaExpressionIr(
                FinishFunctionsPrefix(bracePrefix),
                new CudaValueIr($"{braceName}{{{JoinArguments(braceArgs)}}}", structure, CudaEffectIr.None, false, location));
            return true;
        }
        if (CudaFunctionsMetadata.TryGetBuiltInTypeName(structure, out var cudaName) &&
            string.Equals(cudaName, "dim3", StringComparison.Ordinal))
        {
            result = LowerDim3Creation(creation, structure, creation.Syntax.GetLocation());
            return true;
        }
        return TryLowerFunctionsAdditionalCreation(creation, structure, out result);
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
        var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(operand));
        return new CudaExpressionIr(
            prefix,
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
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var place = LowerPlace(targetArg);
        RejectWrite(place, targetArg);
        var reference = LowerCppReferencePlace(targetArg, place, ref prefix);
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr($"{typeName}({reference})", structure, CudaEffectIr.None, false, location));
    }

    private CudaExpressionIr LowerDim3Creation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        Location location)
    {
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var ordered = OrderArgumentsBySpan(creation.Arguments);
        var args = new string?[ordered.Length];
        foreach (var argument in ordered)
        {
            var ordinal = argument.Parameter?.Ordinal ?? 0;
            var value = MaterializeFunctionsLazy(LowerOperation(argument.Value), ref prefix).Code;
            args[ordinal] = argument.Value.Type?.SpecialType == SpecialType.System_UInt32
                ? $"((unsigned int)({value}))"
                : value;
        }
        var constructed = new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr(
                $"dim3({JoinNullableArray(args)})",
                structure,
                CudaEffectIr.None,
                false,
                location));
        return LowerInitializedCreation(creation, structure, constructed);
    }

    private bool TryLowerFunctionsConversion(IConversionOperation conversion, out CudaExpressionIr result)
    {
        if (conversion.Operand.Kind == OperationKind.PropertyReference &&
            (IPropertyReferenceOperation)conversion.Operand is { Instance: { } instance } prop &&
            CudaFunctionsMetadata.IsCLongValueProperty(prop.Property))
        {
            var location = conversion.Syntax.GetLocation();
            var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(instance));
            var targetType = FormatType(conversion.Type!, false, location);
            result = new CudaExpressionIr(
                prefix,
                new CudaValueIr($"(({targetType})({value}))", conversion.Type, CudaEffectIr.None, false, location));
            return true;
        }
        if (conversion.OperatorMethod is { } method &&
            TryLowerFunctionsOperatorConversion(conversion, method, out result))
        {
            return true;
        }
        if (IsNativeIntegerCast(conversion))
        {
            var location = conversion.Syntax.GetLocation();
            var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(conversion.Operand));
            var targetType = FormatType(conversion.Type!, false, location);
            result = new CudaExpressionIr(
                prefix,
                new CudaValueIr($"(({targetType})({value}))", conversion.Type, CudaEffectIr.None, false, location));
            return true;
        }
        result = null!;
        return false;
    }

    private bool TryLowerFunctionsOperatorConversion(
        IConversionOperation conversion,
        IMethodSymbol method,
        out CudaExpressionIr result)
    {
        if (CudaFunctionsMetadata.IsCLongOrCULong(method.ContainingType))
        {
            var location = conversion.Syntax.GetLocation();
            var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(conversion.Operand));
            var targetType = FormatType(conversion.Type!, false, location);
            result = new CudaExpressionIr(
                prefix,
                new CudaValueIr($"(({targetType})({value}))", conversion.Type, CudaEffectIr.None, false, location));
            return true;
        }
        if (CudaFunctionsMetadata.IsInFunctionsNamespace(method.ContainingType) &&
            CudaFunctionsMetadata.TryGetCudaName(method, out var cudaName) &&
            string.Equals(cudaName, "dim3", StringComparison.Ordinal))
        {
            var location = conversion.Syntax.GetLocation();
            var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(conversion.Operand));
            var code = conversion.Operand.Type?.SpecialType == SpecialType.System_UInt32
                ? $"dim3(((unsigned int)({value})))"
                : $"dim3({value})";
            result = new CudaExpressionIr(
                prefix,
                new CudaValueIr(code, conversion.Type, CudaEffectIr.None, false, location));
            return true;
        }
        return TryLowerFunctionsExtendedConversion(conversion, method, out result);
    }

    private bool IsNativeIntegerCast(IConversionOperation conversion) =>
        conversion.OperatorMethod is null &&
        conversion.Type is { } target &&
        conversion.Operand.Type is { } source &&
        (target.IsNativeIntegerType || source.IsNativeIntegerType) &&
        (IsIntegral(EffectiveType(source)) || source.IsNativeIntegerType || source is IPointerTypeSymbol) &&
        (IsIntegral(EffectiveType(target)) || target.IsNativeIntegerType || target is IPointerTypeSymbol);

    private static ImmutableArray<CudaStatementIr> FinishFunctionsPrefix(
        ImmutableArray<CudaStatementIr>.Builder? prefix) =>
        prefix is null ? [] : prefix.ToImmutable();

    private static void AddFunctionsPrefix(
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
        CudaStatementIr statement) =>
        (prefix ??= ImmutableArray.CreateBuilder<CudaStatementIr>()).Add(statement);

    private static void AddFunctionsPrefixRange(
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
        ImmutableArray<CudaStatementIr> statements)
    {
        if (!statements.IsEmpty)
            (prefix ??= ImmutableArray.CreateBuilder<CudaStatementIr>()).AddRange(statements);
    }

    private (ImmutableArray<CudaStatementIr> Prefix, string Code) MaterializeFunctionsSingle(
        CudaExpressionIr expression)
    {
        var value = ResolveValueType(expression.Value);
        if (value.Type is null || !NeedsMaterialization(value))
            return (expression.Prefix, value.Code);
        return DeclareFunctionsTemporary(expression.Prefix, TemporaryTypeName(value.Type, value), value);
    }

    private (ImmutableArray<CudaStatementIr> Prefix, string Code) DeclareFunctionsTemporary(
        ImmutableArray<CudaStatementIr> prefix,
        string typeName,
        CudaValueIr value)
    {
        var name = NewTemporaryName();
        return (
            AppendPrefix(prefix, new CudaVariableDeclarationStatementIr(typeName, name, value, false, value.Location)),
            name);
    }

    private CudaValueIr MaterializeFunctionsLazy(
        CudaExpressionIr expression,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        if (prefix is not null)
            return Materialize(expression, prefix);
        var value = ResolveValueType(expression.Value);
        if (!expression.Prefix.IsEmpty || (value.Type is not null && NeedsMaterialization(value)))
        {
            prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            return Materialize(expression, prefix);
        }
        return value;
    }

    private CudaValueIr MaterializeFunctionsValueLazy(
        CudaValueIr value,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        if (prefix is not null)
            return MaterializeValue(value, prefix);
        value = ResolveValueType(value);
        if (value.Type is null || !NeedsMaterialization(value))
            return value;
        prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        return DeclareTemporary(TemporaryTypeName(value.Type, value), value, prefix);
    }

    private string PinFunctionsAddress(
        CudaPlaceIr place,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        if (place.IsAddressPinned)
        {
            AddFunctionsPrefixRange(ref prefix, place.Prefix);
            return place.AddressCode;
        }
        if (prefix is null &&
            place.Prefix.IsEmpty &&
            !place.HoldsReadOnlyPointer &&
            !place.IsConst &&
            place.Effects == CudaEffectIr.None)
        {
            RefuseMisaligned(place);
            return place.AddressCode;
        }
        return MaterializeAddress(place, prefix ??= ImmutableArray.CreateBuilder<CudaStatementIr>()).Code;
    }

    private string MaterializeFunctionsTarget(
        CudaPlaceIr place,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        if (place.Packed is null)
        {
            if (prefix is null &&
                place.Prefix.IsEmpty &&
                !place.HoldsReadOnlyPointer &&
                !place.IsConst &&
                place.Effects == CudaEffectIr.None)
            {
                RefuseMisaligned(place);
                return $"*({place.AddressCode})";
            }
            var address = MaterializeAddress(place, prefix ??= ImmutableArray.CreateBuilder<CudaStatementIr>()).Code;
            return $"*({address})";
        }
        if (place.Packed.Container is null)
        {
            AddFunctionsPrefixRange(ref prefix, place.Prefix);
            return place.AccessCode;
        }
        return MaterializeTarget(place, prefix ??= ImmutableArray.CreateBuilder<CudaStatementIr>());
    }
}
