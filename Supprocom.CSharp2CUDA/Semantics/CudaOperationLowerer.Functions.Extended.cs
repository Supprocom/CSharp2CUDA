using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Compilation;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaOperationLowerer
{
    private Dictionary<ILocalSymbol, string>? functionsPipelineStateTypes;
    private Dictionary<ILocalSymbol, string>? functionsTemplateLocalTypes;
    private HashSet<SyntaxNode>? reportedInvalidTemplateCreations;

    private string LowerFunctionsStringArgument(IOperation operation, string callName)
    {
        if (operation.ConstantValue is not { HasValue: true, Value: string text } ||
            text.Contains('\0', StringComparison.Ordinal))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidStringArgument,
                operation.Syntax.GetLocation(),
                callName));
            return "\"\"";
        }
        return FormatCudaStringLiteral(text);
    }

    private static string FormatCudaStringLiteral(string text)
    {
        if (text.Length == 0)
            return "\"\"";
        var builder = new StringBuilder(text.Length + 2);
        builder.Append('"');
        if (Ascii.IsValid(text.AsSpan()))
        {
            foreach (var ch in text)
                AppendCudaEscapedByte(builder, (byte)ch);
        }
        else
        {
            foreach (var value in Encoding.UTF8.GetBytes(text))
                AppendCudaEscapedByte(builder, value);
        }
        builder.Append('"');
        return builder.ToString();
    }

    private static void AppendCudaEscapedByte(StringBuilder builder, byte value)
    {
        switch (value)
        {
            case (byte)'\\':
                builder.Append("\\\\");
                break;
            case (byte)'"':
                builder.Append("\\\"");
                break;
            case (byte)'\n':
                builder.Append("\\n");
                break;
            case (byte)'\r':
                builder.Append("\\r");
                break;
            case (byte)'\t':
                builder.Append("\\t");
                break;
            case < 0x20:
            case 0x7f:
            case >= 0x80:
                builder.Append('\\')
                    .Append((char)('0' + ((value >> 6) & 7)))
                    .Append((char)('0' + ((value >> 3) & 7)))
                    .Append((char)('0' + (value & 7)));
                break;
            default:
                builder.Append((char)value);
                break;
        }
    }

    private void ExpandFunctionsParamsArgument(
        IArgumentOperation argument,
        string callName,
        List<string> expanded,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        ImmutableArray<IOperation> elements;
        switch (argument.Value)
        {
            case IArrayCreationOperation { Initializer: { } initializer }:
                elements = initializer.ElementValues;
                break;
            case ICollectionExpressionOperation collection:
                elements = collection.Elements;
                break;
            default:
                ReportUnsupported(argument.Syntax);
                return;
        }
        var isPrintf = string.Equals(callName, "printf", StringComparison.Ordinal);
        foreach (var rawElement in elements)
        {
            var element = rawElement;
            while (element is IConversionOperation { Conversion.IsImplicit: true, Type.SpecialType: SpecialType.System_Object })
                element = ((IConversionOperation)element).Operand;
            var elementType = ResolveType(element.Type) ?? element.Type;
            if (elementType?.SpecialType == SpecialType.System_String)
            {
                expanded.Add(LowerFunctionsStringArgument(element, callName));
                continue;
            }
            var code = MaterializeFunctionsLazy(LowerOperation(element), ref prefix).Code;
            if (isPrintf && elementType is not null)
                expanded.Add(PromotePrintfArgument(code, elementType));
            else if (elementType is not null && CudaFunctionsMetadata.IsScalarOrCLongCastType(elementType))
                expanded.Add($"(({FormatType(elementType, false, element.Syntax)})({code}))");
            else
                expanded.Add(code);
        }
    }

    private static string PromotePrintfArgument(string code, ITypeSymbol elementType) =>
        elementType.SpecialType switch
        {
            SpecialType.System_Single => $"((double)({code}))",
            SpecialType.System_Boolean or
                SpecialType.System_Char or
                SpecialType.System_Byte or
                SpecialType.System_SByte or
                SpecialType.System_Int16 or
                SpecialType.System_UInt16 => $"((int)({code}))",
            _ => code
        };

    private string LowerFunctionsDelegateArgument(IOperation operation)
    {
        while (operation is IParenthesizedOperation parenthesized)
            operation = parenthesized.Operand;
        if (operation is IDelegateCreationOperation creation)
            operation = creation.Target;
        if (operation is IMethodReferenceOperation methodRef)
        {
            var resolved = plan.ResolveMethod(methodRef.Method, function);
            if (plan.TryGetFunction(resolved, out var target))
                return target.EmittedName;
            ReportUnsupported(operation.Syntax);
            return "csharp2cuda_invalid";
        }
        if (operation is IAnonymousFunctionOperation anonymous &&
            plan.TryGetFunction(anonymous.Symbol, out var helper))
        {
            var paramDecls = new List<string>(anonymous.Symbol.Parameters.Length);
            var callArgs = new List<string>(anonymous.Symbol.Parameters.Length + helper.Captures.Length);
            foreach (var parameter in anonymous.Symbol.Parameters)
            {
                var paramType = FormatType(
                    ResolveType(parameter.Type) ?? parameter.Type,
                    false,
                    operation.Syntax);
                var paramName = plan.GetIdentifier(parameter);
                paramDecls.Add($"{paramType} {paramName}");
                callArgs.Add(paramName);
            }
            foreach (var capture in helper.Captures)
                callArgs.Add(LowerFunctionsCaptureArgument(capture));
            var helperCall = $"{helper.EmittedName}({JoinArguments(callArgs)})";
            var body = anonymous.Symbol.ReturnsVoid ? $"{helperCall};" : $"return {helperCall};";
            return $"[&]({JoinArguments(paramDecls)}) {{ {body} }}";
        }
        ReportUnsupported(operation.Syntax);
        return "csharp2cuda_invalid";
    }

    private string LowerFunctionsCaptureArgument(CudaCapturePlan capture)
    {
        if (function.TryGetCapture(capture.Symbol, out var forwarded))
        {
            if (capture.ByReference)
                return forwarded.ByReference ? forwarded.EmittedName : $"&({forwarded.EmittedName})";
            return forwarded.ByReference ? $"*({forwarded.EmittedName})" : forwarded.EmittedName;
        }
        var name = plan.GetIdentifier(capture.Symbol);
        var sourceIsReference = capture.Symbol switch
        {
            IParameterSymbol parameter => parameter.RefKind != RefKind.None && !IsGridConstantParameter(function, parameter),
            ILocalSymbol local => local.RefKind != RefKind.None,
            _ => false
        };
        if (capture.ByReference)
            return sourceIsReference ? name : $"&({name})";
        return sourceIsReference ? $"*({name})" : name;
    }

    private string BuildFunctionsTemplateSuffix(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        string cudaName,
        bool hasTemplateArgParams,
        bool isTileCall,
        SyntaxNode locationSyntax,
        ref OrdinalSet templateParamOrdinals)
    {
        if (isTileCall)
        {
            if (CudaFunctionsMetadata.IsTileResultTypeFactory(cudaName))
            {
                var resultType = ResolveType(invocation.Type) ?? invocation.Type!;
                return $"<{FormatType(resultType, false, locationSyntax)}>";
            }
            if (CudaFunctionsMetadata.IsTileCat(cudaName))
            {
                var axisParam = FindCatAxisParameter(targetMethod.Parameters);
                if (axisParam is null)
                    return string.Empty;
                templateParamOrdinals.Add(axisParam.Ordinal);
                var axisArg = FindArgumentByOrdinal(invocation.Arguments, axisParam.Ordinal)?.Value;
                return $"<{ReadFunctionsTemplateConstant(axisArg, axisParam, cudaName, locationSyntax)}>";
            }
        }
        string? firstArg = null;
        List<string>? args = null;
        if (!isTileCall && targetMethod.IsGenericMethod)
        {
            var original = targetMethod.OriginalDefinition;
            for (var index = 0; index < original.TypeParameters.Length; index++)
            {
                var tp = original.TypeParameters[index];
                if (!CudaFunctionsMetadata.IsGenericTypeArgMentioned(tp, original))
                {
                    var resolvedArg = ResolveType(targetMethod.TypeArguments[index]) ?? targetMethod.TypeArguments[index];
                    AppendTemplateArg(FormatType(resolvedArg, false, locationSyntax), ref firstArg, ref args);
                }
            }
        }
        if (hasTemplateArgParams)
        {
            foreach (var parameter in targetMethod.Parameters)
            {
                if (!CudaFunctionsMetadata.IsTemplateArgumentParameter(parameter))
                    continue;
                templateParamOrdinals.Add(parameter.Ordinal);
                var arg = FindArgumentByOrdinal(invocation.Arguments, parameter.Ordinal)?.Value;
                AppendTemplateArg(ReadFunctionsTemplateConstant(arg, parameter, cudaName, locationSyntax), ref firstArg, ref args);
            }
        }
        if (args is not null)
            return $"<{JoinArguments(args)}>";
        return firstArg is not null ? $"<{firstArg}>" : string.Empty;
    }

    private static void AppendTemplateArg(string value, ref string? firstArg, ref List<string>? args)
    {
        if (args is not null)
            args.Add(value);
        else if (firstArg is null)
            firstArg = value;
        else
            args = [firstArg, value];
    }

    private string ReadFunctionsTemplateConstant(
        IOperation? argument,
        IParameterSymbol? parameter,
        string callName,
        SyntaxNode locationSyntax,
        SyntaxNode? fallbackKey = null)
    {
        if (!TryResolveTemplateConstantValue(argument, parameter, out var value, out var argumentType) ||
            IsNonFiniteOrNegativeZero(value))
        {
            var diagnosticKey = argument?.Syntax ?? fallbackKey;
            if (diagnosticKey is null ||
                (reportedInvalidTemplateCreations ??= new HashSet<SyntaxNode>(SyntaxNodeReferenceComparer.Instance)).Add(diagnosticKey))
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.InvalidTemplateArgument,
                    argument?.Syntax.GetLocation() ?? locationSyntax.GetLocation(),
                    callName));
            }
            return "0";
        }
        RecordFunctionsTypeHeaders(ResolveType(argumentType));
        if (CudaFunctionsMetadata.TryGetEnumValueCudaName(argumentType, value, out var enumName))
            return enumName;
        return CudaOperationLowerer.FormatConstant(value, argumentType);
    }

    private bool TryResolveTemplateConstantValue(
        IOperation? argument,
        IParameterSymbol? parameter,
        out object value,
        out ITypeSymbol argumentType)
    {
        object? resolvedValue = null;
        var resolvedType = argument?.Type;
        if (argument is not null)
        {
            if (argument.ConstantValue is { HasValue: true, Value: not null } constant)
                resolvedValue = constant.Value;
            else
                new CudaConstevalEvaluator(semanticModel.Compilation).TryEvaluateConstant(argument, out resolvedValue);
        }
        else if (parameter is { HasExplicitDefaultValue: true, ExplicitDefaultValue: not null })
        {
            resolvedValue = parameter.ExplicitDefaultValue;
            resolvedType = parameter.Type;
        }
        value = resolvedValue!;
        argumentType = resolvedType!;
        return resolvedValue is not null && resolvedType is not null;
    }

    private static bool IsNonFiniteOrNegativeZero(object value) => value switch
    {
        float f => !float.IsFinite(f) || BitConverter.SingleToUInt32Bits(f) == 0x80000000u,
        double d => !double.IsFinite(d) || BitConverter.DoubleToUInt64Bits(d) == 0x8000000000000000ul,
        _ => false
    };

    private static bool IsBarrierInitWithDelegate(IMethodSymbol targetMethod, string cudaName)
    {
        var maybeInit = string.Equals(cudaName, "init", StringComparison.Ordinal) ||
            (string.Equals(targetMethod.Name, "init", StringComparison.Ordinal) &&
             cudaName.StartsWith("cuda::barrier", StringComparison.Ordinal));
        if (!maybeInit || !HasDelegateParameter(targetMethod.Parameters))
            return false;
        return cudaName.StartsWith("cuda::barrier", StringComparison.Ordinal) ||
            CudaFunctionsMetadata.IsBarrierType(targetMethod.ContainingType);
    }

    private string FormatPipelineSharedStateTypeName(
        IObjectCreationOperation creation,
        Location location,
        out bool valid)
    {
        plan.RequireSystemHeader("<cuda/pipeline>");
        var stageArg = FindArgumentByOrdinal(creation.Arguments, 0)?.Value;
        if (stageArg?.ConstantValue is { HasValue: true, Value: not null } constant &&
            TryGetPositiveStageCount(constant.Value, out var stages))
        {
            valid = true;
            return $"cuda::pipeline_shared_state<cuda::thread_scope_block, {stages}>";
        }
        valid = false;
        if ((reportedInvalidTemplateCreations ??= new HashSet<SyntaxNode>(SyntaxNodeReferenceComparer.Instance)).Add(creation.Syntax))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidTemplateArgument,
                stageArg?.Syntax.GetLocation() ?? location,
                "cuda::pipeline_shared_state"));
        }
        return "cuda::pipeline_shared_state<cuda::thread_scope_block, 1>";
    }

    private static bool TryGetPositiveStageCount(object value, out string stages)
    {
        var positive = value switch
        {
            sbyte v => v > 0,
            byte v => v > 0,
            short v => v > 0,
            ushort v => v > 0,
            int v => v > 0,
            uint v => v > 0,
            long v => v > 0,
            ulong v => v > 0,
            _ => false
        };
        stages = positive ? Convert.ToString(value, CultureInfo.InvariantCulture) ?? "1" : "1";
        return positive;
    }

    private CudaExpressionIr LowerFunctionsLaunchCore(
        IInvocationOperation invocation,
        bool isClusterLaunch)
    {
        var ordered = OrderArgumentsBySpan(invocation.Arguments);
        var kernelOrdinal = CudaFunctionsMetadata.FindLaunchKernelParameterOrdinal(invocation.TargetMethod);
        var kernelArg = FindArgumentByOrdinal(ordered, kernelOrdinal);
        if (!TryResolveLaunchTarget(kernelArg?.Value, out var target, out var callInvocation))
        {
            ReportUnsupported(kernelArg?.Syntax ?? invocation.Syntax);
            return InvalidExpression(invocation.Syntax);
        }
        if (target.IsTile)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidQualifierOrLaunch,
                invocation.Syntax.GetLocation(),
                target.Symbol.Name,
                "a tile kernel can only be launched by the host"));
            return InvalidExpression(invocation.Syntax);
        }
        if (isClusterLaunch && !ValidateClusterLaunchDims(target, ordered, invocation.Syntax))
            return InvalidExpression(invocation.Syntax);
        ImmutableArray<CudaStatementIr>.Builder? prefix = null;
        var configList = LowerLaunchConfig(ordered, kernelOrdinal, isClusterLaunch, ref prefix);
        var launchArgs = LowerLaunchArguments(target, callInvocation, ref prefix);
        var config = JoinArguments(configList);
        return new CudaExpressionIr(
            FinishFunctionsPrefix(prefix),
            new CudaValueIr(
                $"{target.EmittedName}<<<{config}>>>({launchArgs})",
                invocation.Type,
                CudaEffectIr.Call,
                false,
                invocation.Syntax));
    }

    private bool ValidateClusterLaunchDims(
        CudaFunctionPlan target,
        ImmutableArray<IArgumentOperation> ordered,
        SyntaxNode locationSyntax)
    {
        var clusterArg = FindArgumentByOrdinal(ordered, 2)?.Value;
        if (target.ClusterDims is { IsEmpty: false } dims &&
            TryReadConstantDim3(clusterArg, out var cx, out var cy, out var cz) &&
            cx == dims.X && cy == dims.Y && cz == dims.Z)
        {
            return true;
        }
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.InvalidQualifierOrLaunch,
            locationSyntax.GetLocation(),
            target.Symbol.Name,
            "the cluster size can't be passed from device code"));
        return false;
    }

    private List<string> LowerLaunchConfig(
        ImmutableArray<IArgumentOperation> ordered,
        int kernelOrdinal,
        bool isClusterLaunch,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        var configSlots = new List<(int Ordinal, string Code)>();
        foreach (var argument in ordered)
        {
            var ordinal = argument.Parameter?.Ordinal ?? 0;
            if (ordinal == kernelOrdinal || (isClusterLaunch && ordinal == 2))
                continue;
            if (isClusterLaunch && ordinal > kernelOrdinal && argument.ArgumentKind == ArgumentKind.DefaultValue)
                continue;
            var value = MaterializeFunctionsLazy(LowerOperation(argument.Value), ref prefix).Code;
            configSlots.Add((ordinal, $"({value})"));
        }
        configSlots.Sort(static (left, right) => left.Ordinal.CompareTo(right.Ordinal));
        var configList = new List<string>(configSlots.Count);
        foreach (ref readonly var slot in CollectionsMarshal.AsSpan(configSlots))
            configList.Add(slot.Code);
        return configList;
    }

    private string LowerLaunchArguments(
        CudaFunctionPlan target,
        IInvocationOperation? callInvocation,
        ref ImmutableArray<CudaStatementIr>.Builder? prefix)
    {
        if (callInvocation is null || target.Symbol.Parameters.IsEmpty)
            return string.Empty;
        var launchOrdered = OrderArgumentsBySpan(callInvocation.Arguments);
        var argSlots = new string?[target.Symbol.Parameters.Length];
        foreach (var argument in launchOrdered)
        {
            if (argument.Parameter is null)
                continue;
            var lowered = LowerOperation(argument.Value);
            AddFunctionsPrefixRange(ref prefix, lowered.Prefix);
            var resolvedType = ResolveType(lowered.Value.Type);
            var valueIr = resolvedType is not null &&
                !ReferenceEquals(resolvedType, lowered.Value.Type) &&
                !SymbolEqualityComparer.Default.Equals(resolvedType, lowered.Value.Type)
                ? lowered.Value with { Type = resolvedType }
                : lowered.Value;
            CudaValueIr value;
            if (valueIr.Type is not null &&
                valueIr.Type.SpecialType != SpecialType.System_Void &&
                !argument.Value.ConstantValue.HasValue &&
                !valueIr.IsSimple)
            {
                var builder = prefix ??= ImmutableArray.CreateBuilder<CudaStatementIr>();
                value = DeclareTemporary(TemporaryTypeName(valueIr.Type, valueIr), valueIr, builder);
            }
            else
            {
                value = MaterializeFunctionsValueLazy(valueIr, ref prefix);
            }
            argSlots[argument.Parameter.Ordinal] = value.Code;
        }
        foreach (ref var argSlot in argSlots.AsSpan())
            argSlot ??= "csharp2cuda_invalid";
        return JoinNullableArray(argSlots);
    }

    private CudaExpressionIr LowerFunctionsTileLaunch(IInvocationOperation invocation)
    {
        var location = invocation.Syntax.GetLocation();
        var kernelArg = FindArgumentByOrdinal(
            invocation.Arguments,
            CudaFunctionsMetadata.FindLaunchKernelParameterOrdinal(invocation.TargetMethod));
        var name = TryResolveLaunchTarget(kernelArg?.Value, out var target, out _)
            ? target.Symbol.Name
            : invocation.TargetMethod.Name;
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.InvalidQualifierOrLaunch,
            location,
            name,
            "a tile kernel can only be launched by the host"));
        return InvalidExpression(location);
    }

    private bool TryResolveLaunchTarget(
        IOperation? value,
        out CudaFunctionPlan target,
        out IInvocationOperation? callInvocation)
    {
        target = null!;
        callInvocation = null;
        while (value is IParenthesizedOperation parenthesized)
            value = parenthesized.Operand;
        if (value is not IDelegateCreationOperation delegateCreation)
            return false;
        if (delegateCreation.Target is IMethodReferenceOperation reference)
        {
            var method = plan.ResolveMethod(reference.Method, function);
            return plan.TryGetFunction(method, out target) && target.Kind == CudaFunctionKind.Global;
        }
        if (delegateCreation.Target is IAnonymousFunctionOperation { Symbol.Parameters.Length: 0 } anonymous &&
            CudaEmissionPlan.TryExtractSingleLaunchInvocation(anonymous, out var invocation))
        {
            var method = plan.ResolveMethod(invocation.TargetMethod, function);
            if (plan.TryGetFunction(method, out target) && target.Kind == CudaFunctionKind.Global)
            {
                callInvocation = invocation;
                return true;
            }
        }
        return false;
    }

    private static bool TryReadConstantDim3(IOperation? operation, out uint x, out uint y, out uint z)
    {
        x = y = z = 1;
        while (operation is IParenthesizedOperation parenthesized)
            operation = parenthesized.Operand;
        if (operation is IConversionOperation { Operand: { } convOperand } &&
            TryReadConstantUInt(convOperand, out var single))
        {
            x = single;
            return true;
        }
        if (operation is not IObjectCreationOperation creation || creation.Initializer is not null)
            return false;
        var ordered = OrderArgumentsByOrdinal(creation.Arguments);
        if (ordered.Length is < 1 or > 3)
            return false;
        if (!TryReadConstantUInt(ordered[0].Value, out x))
            return false;
        if (ordered.Length >= 2 && !TryReadConstantUInt(ordered[1].Value, out y))
            return false;
        if (ordered.Length >= 3 && !TryReadConstantUInt(ordered[2].Value, out z))
            return false;
        return true;
    }

    private static bool TryReadConstantUInt(IOperation? operation, out uint value)
    {
        value = 0;
        if (operation?.ConstantValue is not { HasValue: true, Value: { } raw })
            return false;
        return raw switch
        {
            uint u => (value = u) == u,
            int i when i > 0 => (value = (uint)i) == (uint)i,
            _ => false
        };
    }

    private (ImmutableArray<CudaStatementIr> Prefix, string Code) LowerFunctionsMakePtr(
        IInvocationOperation invocation)
    {
        var arg = invocation.Arguments.IsEmpty ? null : invocation.Arguments[0].Value;
        if (arg is null)
            return ([], "nullptr");
        var (prefix, code) = MaterializeFunctionsSingle(LowerOperation(arg));
        var argType = ResolveType(arg.Type) ?? arg.Type;
        if (CudaFunctionsMetadata.IsSystemMemoryType(argType))
            return (prefix, $"&({code})[0]");
        if (argType is not null && plan.IsArrayViewType(argType))
            return (prefix, $"&(({code}).data)[0]");
        return (prefix, $"&({code})");
    }

    private static IArgumentOperation? FindArgumentByOrdinal(ImmutableArray<IArgumentOperation> arguments, int ordinal)
    {
        if ((uint)ordinal < (uint)arguments.Length && arguments[ordinal].Parameter?.Ordinal == ordinal)
            return arguments[ordinal];
        foreach (var argument in arguments)
        {
            if (argument.Parameter?.Ordinal == ordinal)
                return argument;
        }
        return null;
    }

    private static IParameterSymbol? FindCatAxisParameter(ImmutableArray<IParameterSymbol> parameters)
    {
        IParameterSymbol? last = null;
        foreach (var parameter in parameters)
        {
            if (string.Equals(parameter.Name, "axis", StringComparison.Ordinal))
                return parameter;
            last = parameter;
        }
        return last;
    }

    private static bool HasDelegateParameter(ImmutableArray<IParameterSymbol> parameters)
    {
        foreach (var parameter in parameters)
        {
            if (parameter.Type.TypeKind == TypeKind.Delegate)
                return true;
        }
        return false;
    }

    private static ImmutableArray<IArgumentOperation> OrderArgumentsBySpan(
        ImmutableArray<IArgumentOperation> arguments,
        bool excludeDefaultValues = false)
    {
        if (arguments.IsEmpty)
            return [];
        if (arguments.Length == 1)
        {
            return excludeDefaultValues && arguments[0].ArgumentKind == ArgumentKind.DefaultValue
                ? []
                : arguments;
        }
        var count = 0;
        var isSorted = true;
        var previousSpan = int.MinValue;
        foreach (var argument in arguments)
        {
            if (excludeDefaultValues && argument.ArgumentKind == ArgumentKind.DefaultValue)
                continue;
            count++;
            var spanStart = argument.Syntax.SpanStart;
            if (spanStart < previousSpan)
                isSorted = false;
            previousSpan = spanStart;
        }
        if (isSorted && count == arguments.Length)
            return arguments;
        if (count == 0)
            return [];
        var sorted = new IArgumentOperation[count];
        var filled = 0;
        foreach (var argument in arguments)
        {
            if (excludeDefaultValues && argument.ArgumentKind == ArgumentKind.DefaultValue)
                continue;
            var spanStart = argument.Syntax.SpanStart;
            var insertAt = filled;
            while (insertAt > 0 && sorted[insertAt - 1].Syntax.SpanStart > spanStart)
            {
                sorted[insertAt] = sorted[insertAt - 1];
                insertAt--;
            }
            sorted[insertAt] = argument;
            filled++;
        }
        return ImmutableCollectionsMarshal.AsImmutableArray(sorted);
    }

    private static ImmutableArray<IArgumentOperation> OrderArgumentsByOrdinal(
        ImmutableArray<IArgumentOperation> arguments)
    {
        if (arguments.Length <= 1)
            return arguments;
        var isSorted = true;
        var previousOrdinal = int.MinValue;
        foreach (var argument in arguments)
        {
            var ordinal = argument.Parameter?.Ordinal ?? 0;
            if (ordinal < previousOrdinal)
                isSorted = false;
            previousOrdinal = ordinal;
        }
        if (isSorted)
            return arguments;
        var sorted = new IArgumentOperation[arguments.Length];
        var filled = 0;
        foreach (var argument in arguments)
        {
            var ordinal = argument.Parameter?.Ordinal ?? 0;
            var insertAt = filled;
            while (insertAt > 0 && (sorted[insertAt - 1].Parameter?.Ordinal ?? 0) > ordinal)
            {
                sorted[insertAt] = sorted[insertAt - 1];
                insertAt--;
            }
            sorted[insertAt] = argument;
            filled++;
        }
        return ImmutableCollectionsMarshal.AsImmutableArray(sorted);
    }
}
