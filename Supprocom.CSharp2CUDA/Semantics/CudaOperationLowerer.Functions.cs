using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Emission;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaOperationLowerer
{
    private readonly record struct FunctionsCallMethodInfo(
        CudaFloatFtzPlan? FtzPlan,
        bool HasTemplateArgParams,
        bool HasCallerInfoParams,
        bool HasUnmentionedGenericTypeArgs,
        bool IsBarrierInitWithDelegate,
        bool IsBraceCall,
        bool IsTileCall,
        bool IsAddressOf,
        string StaticCallee);

    private struct OrdinalSet
    {
        private ulong mask;
        private HashSet<int>? overflow;

        public readonly bool IsEmpty => mask == 0 && overflow is null;

        public void Add(int ordinal)
        {
            if ((uint)ordinal < 64u)
                mask |= 1UL << ordinal;
            else
                (overflow ??= []).Add(ordinal);
        }

        public readonly bool Contains(int ordinal) =>
            (uint)ordinal < 64u
                ? (mask & (1UL << ordinal)) != 0
                : overflow is not null && overflow.Contains(ordinal);
    }

    private readonly List<CudaStatementIr> functionsSharedDeclarations = [];
    private Dictionary<IMethodSymbol, FunctionsCallMethodInfo>? functionsCallMethodCache;
    private Dictionary<string, (string TypeName, int Length)>? functionsSharedNames;
    private Dictionary<string, string>? functionsDynamicSharedNames;
    private Dictionary<ILocalSymbol, string>? functionsAtomicRefTypes;
    private HashSet<string>? functionsReservedSharedNames;

    private FunctionsCallMethodInfo GetFunctionsCallMethodInfo(
        IMethodSymbol targetMethod,
        string callName,
        bool isFloatFtz)
    {
        var cache = functionsCallMethodCache ??=
            new Dictionary<IMethodSymbol, FunctionsCallMethodInfo>(ReferenceEqualityComparer.Instance);
        if (cache.TryGetValue(targetMethod, out var cached))
            return cached;
        var computed = ComputeFunctionsCallMethodInfo(targetMethod, callName, isFloatFtz);
        cache[targetMethod] = computed;
        return computed;
    }

    private FunctionsCallMethodInfo ComputeFunctionsCallMethodInfo(
        IMethodSymbol targetMethod,
        string callName,
        bool isFloatFtz)
    {
        if (isFloatFtz)
            return ComputeFloatFtzCallMethodInfo(targetMethod, callName);
        CudaFunctionsMetadata.CollectHeadersForCallName(callName, targetMethod, plan);
        var isBarrierInit = IsBarrierInitWithDelegate(targetMethod, callName);
        var isAddressOf = !isBarrierInit && string.Equals(callName, "&", StringComparison.Ordinal);
        var isTileCall = !isBarrierInit && !isAddressOf && callName.StartsWith("cuda::tiles::", StringComparison.Ordinal);
        var hasTemplateArgParams = !isBarrierInit && !isAddressOf &&
            !targetMethod.Parameters.IsEmpty &&
            CudaFunctionsMetadata.HasTemplateArgumentParameters(targetMethod);
        var hasCallerInfoParams = !isBarrierInit && !isAddressOf &&
            !targetMethod.Parameters.IsEmpty &&
            CudaFunctionsMetadata.HasCallerInfoParameters(targetMethod);
        var hasUnmentionedGenericTypeArgs = !isBarrierInit && !isAddressOf &&
            !isTileCall &&
            targetMethod.IsGenericMethod &&
            HasUnmentionedGenericTypeArguments(targetMethod);
        var isBraceCall = isTileCall &&
            callName is "cuda::tiles::extents" or "cuda::tiles::tensor_span" or "cuda::tiles::partition_view";
        var staticCallee = !isBarrierInit && !isAddressOf && targetMethod.IsStatic
            ? FormatFunctionsStaticCallee(targetMethod, callName)
            : callName;
        return new FunctionsCallMethodInfo(
            FtzPlan: null,
            hasTemplateArgParams,
            hasCallerInfoParams,
            hasUnmentionedGenericTypeArgs,
            isBarrierInit,
            isBraceCall,
            isTileCall,
            isAddressOf,
            staticCallee);
    }

    private FunctionsCallMethodInfo ComputeFloatFtzCallMethodInfo(IMethodSymbol targetMethod, string callName)
    {
        if (!CudaFloatFtzMetadata.TryGetPlan(callName, out var ftzPlan))
            return default;
        CudaFunctionsMetadata.CollectHeadersForCallName(callName, targetMethod, plan);
        plan.RecordFloatFtzHelpers(ftzPlan);
        var hasCallerInfo = !targetMethod.Parameters.IsEmpty &&
            CudaFunctionsMetadata.HasCallerInfoParameters(targetMethod);
        return new FunctionsCallMethodInfo(
            ftzPlan,
            HasTemplateArgParams: false,
            HasCallerInfoParams: hasCallerInfo,
            HasUnmentionedGenericTypeArgs: false,
            IsBarrierInitWithDelegate: false,
            IsBraceCall: false,
            IsTileCall: false,
            IsAddressOf: false,
            StaticCallee: callName);
    }

    private static bool HasUnmentionedGenericTypeArguments(IMethodSymbol targetMethod)
    {
        var original = targetMethod.OriginalDefinition;
        for (var index = 0; index < original.TypeParameters.Length; index++)
        {
            if (!CudaFunctionsMetadata.IsGenericTypeArgMentioned(original.TypeParameters[index], original))
                return true;
        }
        return false;
    }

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
        var methodInfo = GetFunctionsCallMethodInfo(targetMethod, call.Name, isFloatFtz: true);
        if (methodInfo.FtzPlan is not { } ftzPlan)
            return UnsupportedExpression(invocation);
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        string? callCode;
        string? spanViewCode;
        CudaViewMutability spanViewMutability;
        if (ftzPlan.Strategy == CudaFloatFtzStrategy.HelperCall)
        {
            var (argsCode, svCode, svMutability) = LowerFunctionsCallArgsCode(
                invocation, targetMethod, call.Name, default, methodInfo.HasCallerInfoParams, ref prefix, invocation.Syntax);
            callCode = $"{ftzPlan.TargetName}({argsCode})";
            spanViewCode = svCode;
            spanViewMutability = svMutability;
        }
        else if (!TryLowerStandardFloatFtzCall(
                     invocation, targetMethod, call.Name, ftzPlan, methodInfo.HasCallerInfoParams, ref prefix,
                     out callCode, out spanViewCode, out spanViewMutability))
        {
            var (argList, svCode, svMutability) = LowerFunctionsCallArguments(
                invocation, targetMethod, call.Name, default, methodInfo.HasCallerInfoParams, ref prefix, invocation.Syntax);
            callCode = FormatFunctionsFloatFtzCall(ftzPlan, targetMethod, argList);
            spanViewCode = svCode;
            spanViewMutability = svMutability;
        }
        if (callCode is null)
            return UnsupportedExpression(invocation);
        var resultType = invocation.Type is { SpecialType: not SpecialType.None }
            ? invocation.Type
            : ResolveType(invocation.Type);
        if (resultType is { SpecialType: SpecialType.None })
            RecordFunctionsTypeHeaders(resultType);
        return FinalizeFunctionsCallResult(
            targetMethod, resultType, callCode, spanViewCode, spanViewMutability, preserveReference, prefix, invocation.Syntax);
    }

    private bool TryLowerStandardFloatFtzCall(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        string callName,
        CudaFloatFtzPlan ftzPlan,
        bool hasCallerInfo,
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
            hasCallerInfo ||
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
        var methodInfo = GetFunctionsCallMethodInfo(targetMethod, call.Name, isFloatFtz: false);
        if (methodInfo.IsBarrierInitWithDelegate)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedBarrierCompletion,
                invocation.Syntax.GetLocation(),
                call.Name));
            return InvalidExpression(invocation.Syntax);
        }
        if (methodInfo.IsAddressOf)
        {
            var (ptrPrefix, ptrCode) = LowerFunctionsMakePtr(invocation);
            return new CudaExpressionIr(
                ptrPrefix,
                new CudaValueIr(ptrCode, ResolveType(invocation.Type), CudaEffectIr.None, false, invocation.Syntax));
        }
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var receiver = LowerFunctionsInstanceReceiver(invocation, targetMethod, ref prefix);
        OrdinalSet templateParamOrdinals = default;
        var templateSuffix = string.Empty;
        if (methodInfo.HasUnmentionedGenericTypeArgs || methodInfo.IsTileCall || methodInfo.HasTemplateArgParams)
        {
            templateSuffix = BuildFunctionsTemplateSuffix(
                invocation,
                targetMethod,
                call.Name,
                methodInfo.HasTemplateArgParams,
                methodInfo.IsTileCall,
                invocation.Syntax,
                ref templateParamOrdinals);
        }
        var (argsCode, spanViewCode, spanViewMutability) = LowerFunctionsCallArgsCode(
            invocation, targetMethod, call.Name, templateParamOrdinals, methodInfo.HasCallerInfoParams, ref prefix, invocation.Syntax);
        var callee = receiver is null
            ? methodInfo.StaticCallee
            : $"{receiver}.{call.Name}";
        var callCode = methodInfo.IsBraceCall
            ? $"{callee}{{{argsCode}}}"
            : templateSuffix.Length == 0
                ? $"{callee}({argsCode})"
                : $"{callee}{templateSuffix}({argsCode})";
        var resultType = invocation.Type is { SpecialType: not SpecialType.None }
            ? invocation.Type
            : ResolveType(invocation.Type);
        if (resultType is { SpecialType: SpecialType.None })
            RecordFunctionsTypeHeaders(resultType);
        return FinalizeFunctionsCallResult(
            targetMethod, resultType, callCode, spanViewCode, spanViewMutability, preserveReference, prefix, invocation.Syntax);
    }

    private (string ArgsCode, string? SpanViewCode, CudaViewMutability SpanViewMutability) LowerFunctionsCallArgsCode(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        string callName,
        OrdinalSet templateParamOrdinals,
        bool hasCallerInfo,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
        SyntaxNode locationSyntax)
    {
        var paramCount = targetMethod.Parameters.Length;
        if (paramCount == 0 && invocation.Arguments.IsEmpty)
            return (string.Empty, null, CudaViewMutability.None);
        if (templateParamOrdinals.IsEmpty &&
            paramCount <= 4 &&
            invocation.Arguments.Length == paramCount &&
            !hasCallerInfo &&
            AreStandardPositionalArguments(invocation.Arguments, targetMethod.Parameters))
        {
            return LowerStandardFunctionsCallArgs(invocation.Arguments, targetMethod.Parameters, callName, ref prefix);
        }
        var (argList, spanViewCode, spanViewMutability) = LowerFunctionsCallArguments(
            invocation, targetMethod, callName, templateParamOrdinals, hasCallerInfo, ref prefix, locationSyntax);
        return (JoinArguments(argList), spanViewCode, spanViewMutability);
    }

    private static bool AreStandardPositionalArguments(
        ImmutableArray<IArgumentOperation> arguments,
        ImmutableArray<IParameterSymbol> parameters)
    {
        if (arguments.Length == 1)
        {
            var arg0 = arguments[0];
            return arg0.ArgumentKind is not (ArgumentKind.DefaultValue or ArgumentKind.ParamArray or ArgumentKind.ParamCollection) &&
                arg0.Parameter?.Ordinal == 0 &&
                !parameters[0].IsParams;
        }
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
        OrdinalSet templateParamOrdinals,
        bool hasCallerInfo,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix,
        SyntaxNode locationSyntax)
    {
        var paramCount = targetMethod.Parameters.Length;
        if (paramCount == 0 && invocation.Arguments.IsEmpty)
            return ([], null, CudaViewMutability.None);
        var arguments = new string?[paramCount];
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
            if ((!templateParamOrdinals.IsEmpty && templateParamOrdinals.Contains(parameter.Ordinal)) ||
                (hasCallerInfo && CudaFunctionsMetadata.IsCallerInfoParameter(parameter)))
            {
                continue;
            }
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
        var result = AssembleFunctionsCallArguments(targetMethod, arguments, paramsExpanded, templateParamOrdinals, hasCallerInfo, locationSyntax);
        return (result, spanViewCode, spanViewMutability);
    }

    private List<string> AssembleFunctionsCallArguments(
        IMethodSymbol targetMethod,
        string?[] arguments,
        List<string>? paramsExpanded,
        OrdinalSet templateParamOrdinals,
        bool hasCallerInfo,
        SyntaxNode locationSyntax)
    {
        var result = new List<string>(arguments.Length + (paramsExpanded?.Count ?? 0));
        for (var index = 0; index < targetMethod.Parameters.Length; index++)
        {
            if (!templateParamOrdinals.IsEmpty && templateParamOrdinals.Contains(index))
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
            if (TryFormatFunctionsDefaultArgument(parameter, locationSyntax) is { } defaulted)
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
        var cudaType = FormatType(parameterType, false, operation.Syntax);
        if (parameter.RefKind == RefKind.None)
            return LowerFunctionsValueArgument(operation, parameter, parameterType, cudaType, callName, ref prefix, out usedSpanView, out usedSpanMutability);
        return LowerFunctionsRefArgument(operation, parameter, parameterType, cudaType, callName, operation.Syntax, ref prefix);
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
        SyntaxNode locationSyntax,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        if (operation is IDeclarationExpressionOperation { Expression: ILocalReferenceOperation declared })
        {
            var localType = ResolveType(declared.Type) ?? declared.Type!;
            var localCudaType = FormatType(localType, false, locationSyntax);
            var localName = plan.GetIdentifier(declared.Local);
            AddFunctionsPrefix(ref prefix, new CudaVariableDeclarationStatementIr(localCudaType, localName, null, false, locationSyntax.GetLocation()));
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
                return $"(({cudaType} const*)({AddressOfCopy(value, parameterType, builder, locationSyntax.GetLocation())}))";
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
            ? FormatType(parameterType, true, locationSyntax)
            : cudaType;
        return isReadOnlyRef ? $"(({refCudaType} const*)({address}))" : $"(({cudaType}*)({address}))";
    }

    private CudaExpressionIr LowerFunctionsAssumeAligned(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        bool preserveReference)
    {
        var ordered = OrderArgumentsBySpan(invocation.Arguments);
        var addressArg = FindArgumentByOrdinal(ordered, 0)?.Value;
        if (addressArg is null || !IsVariable(addressArg))
        {
            ReportUnsupported(addressArg?.Syntax ?? invocation.Syntax);
            return InvalidExpression(invocation.Syntax);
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
        var cudaType = FormatType(elementType, place.HoldsReadOnlyPointer, invocation.Syntax);
        var pointerType = isConstSlot ? $"{cudaType} const*" : $"{cudaType}*";
        var castCall = $"static_cast<{pointerType}>(__builtin_assume_aligned({JoinNullableArray(arguments)}))";
        var resultCode = preserveReference ? castCall : $"(*{castCall})";
        var resultType = preserveReference
            ? GetPointerType(elementType)
            : elementType;
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr(resultCode, resultType, CudaEffectIr.Call, false, invocation.Syntax)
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
        plan.RequireAtomics();
        plan.RequireCudaAtomicHeader();
        if (invocation.Instance is null)
            return InvalidExpression(invocation.Syntax);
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
        var argsCode = LowerFunctionsAtomicRefArgsCode(invocation, targetMethod, ref prefix);
        var code = $"{wrappedReceiver}.{call.Name}({argsCode})";
        var resultType = invocation.Type is { SpecialType: not SpecialType.None }
            ? invocation.Type
            : ResolveType(invocation.Type);
        if (resultType is { SpecialType: SpecialType.None })
            RecordFunctionsTypeHeaders(resultType);
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr(code, resultType, CudaEffectIr.Call, false, invocation.Syntax));
    }

    private string LowerFunctionsAtomicRefArgsCode(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        var paramCount = targetMethod.Parameters.Length;
        if (paramCount == 0 && invocation.Arguments.IsEmpty)
            return string.Empty;
        if (paramCount <= 3 &&
            invocation.Arguments.Length == paramCount &&
            AreStandardPositionalArguments(invocation.Arguments, targetMethod.Parameters))
        {
            var a0 = LowerFunctionsAtomicRefArgument(invocation.Arguments[0].Value, targetMethod.Parameters[0], ref prefix);
            if (paramCount == 1)
                return a0;
            var a1 = LowerFunctionsAtomicRefArgument(invocation.Arguments[1].Value, targetMethod.Parameters[1], ref prefix);
            if (paramCount == 2)
                return $"{a0}, {a1}";
            var a2 = LowerFunctionsAtomicRefArgument(invocation.Arguments[2].Value, targetMethod.Parameters[2], ref prefix);
            return $"{a0}, {a1}, {a2}";
        }
        return JoinArray(LowerFunctionsAtomicRefArguments(invocation, targetMethod, ref prefix));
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
        var cudaType = FormatType(parameterType, false, operation.Syntax);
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

    private string? TryFormatFunctionsDefaultArgument(IParameterSymbol parameter, SyntaxNode locationSyntax)
    {
        if (!parameter.HasExplicitDefaultValue)
            return "csharp2cuda_invalid";
        var parameterType = parameter.Type.SpecialType != SpecialType.None
            ? parameter.Type
            : ResolveType(parameter.Type) ?? parameter.Type;
        if (parameterType.TypeKind == TypeKind.Enum &&
            parameter.ExplicitDefaultValue is not null &&
            CudaFunctionsMetadata.TryGetEnumValueCudaName(parameterType, parameter.ExplicitDefaultValue, out var enumName))
        {
            RecordFunctionsTypeHeaders(parameterType);
            return enumName;
        }
        var cudaType = FormatType(parameterType, false, locationSyntax);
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
        if (argumentValue.Kind is not (OperationKind.ObjectCreation or OperationKind.Parenthesized) &&
            (functionsAtomicRefTypes is null || argumentValue.Kind != OperationKind.LocalReference))
        {
            return false;
        }
        if (parameter.Type is not INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct, IsGenericType: true, TypeArguments.Length: 1 } named ||
            !CudaFunctionsMetadata.IsFunctionsNamespace(named.ContainingNamespace) ||
            !CudaFunctionsMetadata.IsAtomicRefType(named))
        {
            return false;
        }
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
            ? GetPointerType(elementType)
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
        var target = FindArgumentByOrdinal(invocation.Arguments, 0)?.Value;
        if (target is null || !IsVariable(target))
        {
            ReportUnsupported(target?.Syntax ?? invocation.Syntax);
            return InvalidExpression(invocation.Syntax);
        }
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var place = LowerPlace(target);
        var readOnly = place.HoldsReadOnlyPointer ||
            IsReadOnlyPlace(target, throughCasts: true) ||
            CudaStorageAnalysis.IsConstInCuda(target, function);
        var address = PinFunctionsAddress(readOnly ? place with { IsConst = true } : place, ref prefix);
        var elementType = invocation.Type is { SpecialType: not SpecialType.None }
            ? invocation.Type
            : ResolveType(invocation.Type) ?? invocation.Type!;
        if (elementType.SpecialType == SpecialType.None)
            RecordFunctionsTypeHeaders(elementType);
        var cudaType = FormatType(elementType, place.HoldsReadOnlyPointer, invocation.Syntax);
        var pointerCast = readOnly ? $"{cudaType} const volatile*" : $"{cudaType} volatile*";
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr($"(*(({pointerCast})({address})))", elementType, CudaEffectIr.Call, false, invocation.Syntax)
            {
                PointsToReadOnly = place.HoldsReadOnlyPointer
            });
    }

    private CudaExpressionIr LowerFunctionsVolatileStore(IInvocationOperation invocation)
    {
        var ordered = OrderArgumentsBySpan(invocation.Arguments);
        var targetArg = FindArgumentByOrdinal(ordered, 0)?.Value;
        var valueArg = FindArgumentByOrdinal(ordered, 1)?.Value;
        if (targetArg is null || valueArg is null || !IsVariable(targetArg))
        {
            ReportUnsupported(targetArg?.Syntax ?? invocation.Syntax);
            return InvalidExpression(invocation.Syntax);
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
        var elementType = targetArg.Type is { SpecialType: not SpecialType.None }
            ? targetArg.Type
            : ResolveType(targetArg.Type) ?? targetArg.Type!;
        if (elementType.SpecialType == SpecialType.None)
            RecordFunctionsTypeHeaders(elementType);
        var cudaType = FormatType(elementType, false, invocation.Syntax);
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr(
                $"(*(({cudaType} volatile*)({address})) = ({cudaType})({value}))",
                invocation.Type,
                CudaEffectIr.Call,
                false,
                invocation.Syntax));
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
        if (!CudaFunctionsMetadata.IsFunctionsNamespace(structure.ContainingNamespace))
        {
            if (structure.ContainingType is null)
            {
                if (structure.Arity == 0 && CudaFunctionsMetadata.IsCLongOrCULong(structure))
                {
                    result = LowerCLongCreation(creation, structure, creation.Syntax);
                    return true;
                }
                if (structure.IsGenericType &&
                    creation.Initializer is null &&
                    CudaFunctionsMetadata.IsSystemMemoryType(structure))
                {
                    result = LowerFunctionsGenericCreation(creation, structure);
                    return true;
                }
            }
            result = null!;
            return false;
        }
        if (structure.TypeKind == TypeKind.Struct)
        {
            if (structure.IsGenericType &&
                structure.TypeArguments.Length == 1 &&
                CudaFunctionsMetadata.IsAtomicRefType(structure))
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
                result = LowerTileBraceCreation(creation, structure, braceName);
                return true;
            }
            if (CudaFunctionsMetadata.TryGetBuiltInTypeName(structure, out var cudaName) &&
                string.Equals(cudaName, "dim3", StringComparison.Ordinal))
            {
                result = LowerDim3Creation(creation, structure, creation.Syntax);
                return true;
            }
        }
        return TryLowerFunctionsAdditionalCreation(creation, structure, out result);
    }

    private CudaExpressionIr LowerTileBraceCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        string braceName)
    {
        if (creation.Arguments.IsEmpty)
            return ValueExpression(new CudaValueIr($"{braceName}{{}}", structure, CudaEffectIr.None, false, creation.Syntax));
        ImmutableArray<CudaStatementIr>.Builder? bracePrefix = null;
        var braceArgs = new List<string>(creation.Arguments.Length);
        foreach (var argument in OrderArgumentsBySpan(creation.Arguments))
        {
            if (argument.ArgumentKind is ArgumentKind.ParamArray or ArgumentKind.ParamCollection || argument.Parameter?.IsParams == true)
                ExpandFunctionsParamsArgument(argument, braceName, braceArgs, ref bracePrefix);
            else
                braceArgs.Add(MaterializeFunctionsLazy(LowerOperation(argument.Value), ref bracePrefix).Code);
        }
        return new CudaExpressionIr(
            FinishFunctionsPrefix(bracePrefix),
            new CudaValueIr($"{braceName}{{{JoinArguments(braceArgs)}}}", structure, CudaEffectIr.None, false, creation.Syntax));
    }

    private CudaExpressionIr LowerCLongCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        SyntaxNode locationSyntax)
    {
        var cudaType = CudaFunctionsMetadata.IsCLong(structure) ? "long" : "unsigned long";
        if (creation.Arguments.IsEmpty)
            return ValueExpression(new CudaValueIr($"(({cudaType})0)", structure, CudaEffectIr.None, false, locationSyntax));
        var operand = creation.Arguments[0].Value;
        while (operand is IConversionOperation { Conversion.IsImplicit: true } conversion &&
               conversion.Type?.SpecialType is SpecialType.System_IntPtr or SpecialType.System_UIntPtr)
        {
            operand = conversion.Operand;
        }
        var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(operand));
        return new CudaExpressionIr(
            prefix,
            new CudaValueIr($"(({cudaType})({value}))", structure, CudaEffectIr.None, false, locationSyntax));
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
        SyntaxNode locationSyntax)
    {
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        string argsCode;
        if (creation.Arguments.IsEmpty)
        {
            argsCode = string.Empty;
        }
        else if (creation.Arguments.Length <= 3 && ArePositionalValueCtorArguments(creation))
        {
            var a0 = LowerDim3Argument(creation.Arguments[0], ref prefix);
            if (creation.Arguments.Length == 1)
            {
                argsCode = a0;
            }
            else
            {
                var a1 = LowerDim3Argument(creation.Arguments[1], ref prefix);
                argsCode = creation.Arguments.Length == 2
                    ? $"{a0}, {a1}"
                    : $"{a0}, {a1}, {LowerDim3Argument(creation.Arguments[2], ref prefix)}";
            }
        }
        else
        {
            var ordered = OrderArgumentsBySpan(creation.Arguments);
            var args = new string?[ordered.Length];
            foreach (var argument in ordered)
            {
                var ordinal = argument.Parameter?.Ordinal ?? 0;
                args[ordinal] = LowerDim3Argument(argument, ref prefix);
            }
            argsCode = JoinNullableArray(args);
        }
        var constructed = new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr(
                $"dim3({argsCode})",
                structure,
                CudaEffectIr.None,
                false,
                locationSyntax));
        return LowerInitializedCreation(creation, structure, constructed);
    }

    private string LowerDim3Argument(
        IArgumentOperation argument,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        var value = MaterializeFunctionsLazy(LowerOperation(argument.Value), ref prefix).Code;
        return argument.Value.Type?.SpecialType == SpecialType.System_UInt32
            ? $"((unsigned int)({value}))"
            : value;
    }

    private bool TryLowerFunctionsConversion(IConversionOperation conversion, out CudaExpressionIr result)
    {
        if (conversion.Operand.Kind == OperationKind.PropertyReference &&
            (IPropertyReferenceOperation)conversion.Operand is { Instance: { } instance } prop &&
            CudaFunctionsMetadata.IsCLongValueProperty(prop.Property))
        {
            var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(instance));
            var targetType = FormatType(conversion.Type!, false, conversion.Syntax);
            result = new CudaExpressionIr(
                prefix,
                new CudaValueIr($"(({targetType})({value}))", conversion.Type, CudaEffectIr.None, false, conversion.Syntax));
            return true;
        }
        if (conversion.OperatorMethod is { } method &&
            TryLowerFunctionsOperatorConversion(conversion, method, out result))
        {
            return true;
        }
        if (IsNativeIntegerCast(conversion))
        {
            var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(conversion.Operand));
            var targetType = FormatType(conversion.Type!, false, conversion.Syntax);
            result = new CudaExpressionIr(
                prefix,
                new CudaValueIr($"(({targetType})({value}))", conversion.Type, CudaEffectIr.None, false, conversion.Syntax));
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
        var containingType = method.ContainingType;
        if (!CudaFunctionsMetadata.IsInFunctionsNamespace(containingType))
        {
            if (CudaFunctionsMetadata.IsCLongOrCULong(containingType))
            {
                var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(conversion.Operand));
                var targetType = FormatType(conversion.Type!, false, conversion.Syntax);
                result = new CudaExpressionIr(
                    prefix,
                    new CudaValueIr($"(({targetType})({value}))", conversion.Type, CudaEffectIr.None, false, conversion.Syntax));
                return true;
            }
            result = null!;
            return false;
        }
        var hasCudaName = CudaFunctionsMetadata.TryGetCudaName(method, out var cudaName);
        if (hasCudaName && string.Equals(cudaName, "dim3", StringComparison.Ordinal))
        {
            var (prefix, value) = MaterializeFunctionsSingle(LowerOperation(conversion.Operand));
            var code = conversion.Operand.Type?.SpecialType == SpecialType.System_UInt32
                ? $"dim3(((unsigned int)({value})))"
                : $"dim3({value})";
            result = new CudaExpressionIr(
                prefix,
                new CudaValueIr(code, conversion.Type, CudaEffectIr.None, false, conversion.Syntax));
            return true;
        }
        return TryLowerFunctionsExtendedConversion(conversion, method, hasCudaName, cudaName, out result);
    }

    private bool IsNativeIntegerCast(IConversionOperation conversion)
    {
        if (conversion.OperatorMethod is not null ||
            conversion.Type is not { } target ||
            conversion.Operand.Type is not { } source)
        {
            return false;
        }
        var targetNative = target.SpecialType is SpecialType.System_IntPtr or SpecialType.System_UIntPtr &&
            target.IsNativeIntegerType;
        var sourceNative = source.SpecialType is SpecialType.System_IntPtr or SpecialType.System_UIntPtr &&
            source.IsNativeIntegerType;
        if (!targetNative && !sourceNative)
            return false;
        return (sourceNative || IsIntegral(EffectiveType(source)) || source is IPointerTypeSymbol) &&
            (targetNative || IsIntegral(EffectiveType(target)) || target is IPointerTypeSymbol);
    }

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
