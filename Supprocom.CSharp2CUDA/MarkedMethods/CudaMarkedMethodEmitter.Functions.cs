using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal sealed partial class CudaMarkedMethodEmitter
{
    private void EmitFunctionsHeaders()
    {
        if (context.FunctionsHeaders.Count == 0)
            return;

        var sorted = new List<string>(context.FunctionsHeaders.Count);
        foreach (var header in context.FunctionsHeaders)
        {
            var formatted = FormatFunctionsInclude(header);
            if (context.UsesWait && string.Equals(formatted, "<cooperative_groups.h>", StringComparison.Ordinal))
                continue;
            sorted.Add(formatted);
        }
        if (sorted.Count == 0)
            return;

        sorted.Sort(StringComparer.Ordinal);
        var last = string.Empty;
        foreach (ref readonly var header in CollectionsMarshal.AsSpan(sorted))
        {
            if (string.Equals(header, last, StringComparison.Ordinal))
                continue;
            builder.Append("#include ").Append(header).Append(nl);
            last = header;
        }
        builder.Append(nl);
    }

    private static string FormatFunctionsInclude(string header) =>
        header.Length > 0 && header[0] is '<' or '"'
            ? header
            : $"<{header}>";

    private bool TryFormatFunctionsType(ITypeSymbol type, out string cudaType)
    {
        if (type is IPointerTypeSymbol ptr)
        {
            cudaType = $"{FormatType(ptr.PointedAtType)}*";
            return true;
        }
        if (CudaFunctionsMetadata.TryGetBuiltInTypeName(type, out var builtInName))
        {
            RecordFunctionsTypeHeaders(builtInName);
            cudaType = builtInName;
            return true;
        }
        cudaType = string.Empty;
        return false;
    }

    private string LowerObjectCreation(BaseObjectCreationExpressionSyntax creation, EmitState state, List<string> pre) =>
        TryLowerFunctionsObjectCreation(creation, state, pre, out var funcObj)
            ? funcObj
            : LowerUserObjectCreation(creation, state, pre);

    private bool TryLowerFunctionsObjectCreation(
        BaseObjectCreationExpressionSyntax creation,
        EmitState state,
        List<string> pre,
        out string lowered)
    {
        var type = state.Method.Model.GetTypeInfo(creation).Type;
        if (!CudaFunctionsMetadata.TryGetBuiltInTypeName(type, out var cudaName))
        {
            lowered = string.Empty;
            return false;
        }

        RecordFunctionsTypeHeaders(cudaName);
        var ctorSym = state.Method.Model.GetSymbolInfo(creation).Symbol as IMethodSymbol;
        var args = creation.ArgumentList is { } argList
            ? LowerFunctionsArguments(argList, ctorSym, cudaName, state, pre)
            : [];
        var constructed = $"{cudaName}({string.Join(", ", args)})";
        if (creation.Initializer is { Expressions.Count: > 0 } init)
        {
            lowered = LowerFunctionsObjectInitializer(cudaName, constructed, init, state, pre);
            return true;
        }
        lowered = constructed;
        return true;
    }

    private string LowerFunctionsObjectInitializer(
        string cudaName,
        string constructed,
        InitializerExpressionSyntax init,
        EmitState state,
        List<string> pre)
    {
        var temp = state.NextTemp("c2c_val");
        pre.Add($"{cudaName} {temp} = {constructed};");
        foreach (var item in init.Expressions)
        {
            if (item is AssignmentExpressionSyntax { Left: IdentifierNameSyntax fieldId } assign)
            {
                var val = LowerExpression(assign.Right, state, pre);
                pre.Add($"{temp}.{fieldId.Identifier.ValueText} = {val};");
            }
        }
        return temp;
    }

    private bool TryLowerFunctionsIdentifier(ISymbol? symbol, out string lowered)
    {
        if (symbol is IFieldSymbol field)
        {
            if (CudaFunctionsMetadata.TryGetConstFieldCudaName(field, out var constName))
            {
                RecordFunctionsTypeHeaders(constName);
                lowered = constName;
                return true;
            }
            if (field.IsStatic &&
                CudaFunctionsMetadata.IsInFunctionsNamespace(field.ContainingType) &&
                CudaFunctionsMetadata.TryGetCudaName(field, out var staticName) &&
                CudaFunctionsMetadata.IsValidCudaName(staticName))
            {
                RecordFunctionsTypeHeadersIfBuiltIn(field.Type);
                RecordFunctionsTypeHeaders(staticName);
                lowered = staticName;
                return true;
            }
        }
        if (symbol is IPropertySymbol { IsStatic: true } prop &&
            CudaFunctionsMetadata.TryGetBuiltInPropertyName(prop, out var propName))
        {
            RecordFunctionsTypeHeadersIfBuiltIn(prop.Type);
            RecordFunctionsTypeHeaders(propName);
            lowered = propName;
            return true;
        }
        lowered = string.Empty;
        return false;
    }

    private bool TryLowerFunctionsMemberAccess(
        MemberAccessExpressionSyntax member,
        ISymbol? symbol,
        EmitState state,
        List<string> pre,
        out string lowered)
    {
        if (TryLowerFunctionsIdentifier(symbol, out lowered))
            return true;

        if (symbol is IPropertySymbol prop)
        {
            if (CudaFunctionsMetadata.IsCLongValueProperty(prop))
            {
                lowered = LowerExpression(member.Expression, state, pre);
                return true;
            }
            if (!prop.IsStatic && CudaFunctionsMetadata.TryGetBuiltInPropertyName(prop, out var propName))
            {
                RecordFunctionsTypeHeadersIfBuiltIn(prop.Type);
                RecordFunctionsTypeHeaders(propName);
                var receiver = LowerExpression(member.Expression, state, pre);
                lowered = FormatReceiverAccess(receiver, propName);
                return true;
            }
        }

        if (symbol is IFieldSymbol instField &&
            CudaFunctionsMetadata.TryGetVectorFieldName(instField, out var fieldName))
        {
            RecordFunctionsTypeHeadersIfBuiltIn(instField.ContainingType);
            var receiver = LowerExpression(member.Expression, state, pre);
            lowered = FormatReceiverAccess(receiver, fieldName);
            return true;
        }

        lowered = string.Empty;
        return false;
    }

    private bool TryLowerFunctionsInvocation(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        EmitState state,
        List<string> pre,
        out string lowered)
    {
        if (!CudaFunctionsMetadata.TryGetMethodCallPlan(method, out var callPlan))
        {
            lowered = string.Empty;
            return false;
        }

        if (callPlan.Kind == CudaCallKind.FunctionsFloatFtz)
            return TryLowerFloatFtzInvocation(invocation, method, callPlan.Name, state, pre, out lowered);

        if (callPlan.Kind != CudaCallKind.FunctionsCall)
        {
            lowered = string.Empty;
            return false;
        }

        RecordFunctionsCallHeaders(callPlan.Name, method);
        if (string.Equals(callPlan.Name, "&", StringComparison.Ordinal) &&
            invocation.ArgumentList.Arguments.Count == 1)
        {
            var target = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
            lowered = $"&({target})";
            return true;
        }

        var args = LowerFunctionsArguments(invocation.ArgumentList, method, callPlan.Name, state, pre);
        if (!method.IsStatic && invocation.Expression is MemberAccessExpressionSyntax ma)
        {
            var receiver = LowerExpression(ma.Expression, state, pre);
            lowered = $"({receiver}).{callPlan.Name}({string.Join(", ", args)})";
            return true;
        }

        lowered = $"{callPlan.Name}({string.Join(", ", args)})";
        return true;
    }

    private bool TryLowerFloatFtzInvocation(
        InvocationExpressionSyntax invocation,
        IMethodSymbol method,
        string cudaName,
        EmitState state,
        List<string> pre,
        out string lowered)
    {
        if (!CudaFloatFtzMetadata.TryGetPlan(cudaName, out var ftzPlan))
        {
            lowered = string.Empty;
            return false;
        }

        CudaFloatFtzMetadata.CollectHelperDependencies(ftzPlan, k => context.FloatFtzHelpers.Add(k));
        context.RecordFunctionsCallHeaders(method, cudaName);
        var args = LowerFunctionsArguments(invocation.ArgumentList, method, cudaName, state, pre);
        lowered = FormatFloatFtzCall(ftzPlan, method, args);
        return true;
    }

    private static string FormatFloatFtzCall(
        CudaFloatFtzPlan ftzPlan,
        IMethodSymbol method,
        List<string> args) => ftzPlan.Strategy switch
        {
            CudaFloatFtzStrategy.HelperCall =>
                $"{ftzPlan.TargetName}({string.Join(", ", args)})",
            CudaFloatFtzStrategy.WrapAllFloatInOut =>
                $"{CudaFloatFtzMetadata.FlushHelperName}({ftzPlan.TargetName}({string.Join(", ", WrapAllArgs(args))}))",
            CudaFloatFtzStrategy.WrapFloatArgsOnly =>
                $"{CudaFloatFtzMetadata.FlushHelperName}({ftzPlan.TargetName}({string.Join(", ", WrapFloatArgs(method, args))}))",
            CudaFloatFtzStrategy.WrapInputOnly =>
                $"{ftzPlan.TargetName}({string.Join(", ", WrapFloatArgs(method, args))})",
            _ =>
                $"{ftzPlan.TargetName}({string.Join(", ", args)})"
        };

    private static List<string> WrapAllArgs(List<string> args)
    {
        var wrapped = new List<string>(args.Count);
        foreach (ref readonly var arg in CollectionsMarshal.AsSpan(args))
            wrapped.Add($"{CudaFloatFtzMetadata.FlushHelperName}({arg})");
        return wrapped;
    }

    private static List<string> WrapFloatArgs(IMethodSymbol method, List<string> args)
    {
        var wrapped = new List<string>(args.Count);
        var argIndex = 0;
        foreach (var param in method.Parameters)
        {
            if (CudaFunctionsMetadata.IsCallerInfoParameter(param) ||
                CudaFunctionsMetadata.IsTemplateArgumentParameter(param))
            {
                continue;
            }
            if (argIndex >= args.Count)
                break;
            var arg = args[argIndex++];
            wrapped.Add(param.Type.SpecialType == SpecialType.System_Single && param.RefKind == RefKind.None
                ? $"{CudaFloatFtzMetadata.FlushHelperName}({arg})"
                : arg);
        }
        return wrapped;
    }

    private List<string> LowerFunctionsArguments(
        ArgumentListSyntax argList,
        IMethodSymbol? method,
        string callName,
        EmitState state,
        List<string> pre)
    {
        if (method is null || method.Parameters.Length == 0)
            return LowerPositionalFunctionsArgs(argList, state, pre);

        var slots = new ArgumentSyntax?[method.Parameters.Length];
        MapFunctionsArguments(argList, method, slots);

        var result = new List<string>(method.Parameters.Length);
        foreach (var param in method.Parameters)
        {
            var arg = slots[param.Ordinal];
            if (CudaFunctionsMetadata.IsCallerInfoParameter(param) ||
                CudaFunctionsMetadata.IsTemplateArgumentParameter(param))
            {
                continue;
            }
            result.Add(arg is not null
                ? LowerSingleFunctionsArgument(arg, param, callName, state, pre)
                : FormatFunctionsDefaultArgument(param));
        }
        return result;
    }

    private List<string> LowerPositionalFunctionsArgs(ArgumentListSyntax argList, EmitState state, List<string> pre)
    {
        var result = new List<string>(argList.Arguments.Count);
        for (var i = 0; i < argList.Arguments.Count; i++)
            result.Add(LowerExpression(argList.Arguments[i].Expression, state, pre));
        return result;
    }

    private static void MapFunctionsArguments(
        ArgumentListSyntax argList,
        IMethodSymbol method,
        ArgumentSyntax?[] slots)
    {
        for (var i = 0; i < argList.Arguments.Count; i++)
        {
            var arg = argList.Arguments[i];
            var targetOrdinal = arg.NameColon is { } named
                ? FindParameterOrdinal(method, named.Name.Identifier.ValueText)
                : i;
            if (targetOrdinal >= 0 && targetOrdinal < slots.Length)
                slots[targetOrdinal] = arg;
        }
    }

    private static int FindParameterOrdinal(IMethodSymbol method, string name)
    {
        foreach (var param in method.Parameters)
        {
            if (string.Equals(param.Name, name, StringComparison.Ordinal))
                return param.Ordinal;
        }
        return -1;
    }

    private string LowerSingleFunctionsArgument(
        ArgumentSyntax arg,
        IParameterSymbol param,
        string callName,
        EmitState state,
        List<string> pre)
    {
        if (param.RefKind is RefKind.Ref or RefKind.Out or RefKind.In)
            return LowerFunctionsRefParamArgument(arg, param, callName, state, pre);

        if (CudaMarkedMethodTranspiler.IsSequenceType(param.Type, out var elementType))
            return LowerFunctionsSequencePointerArgument(arg.Expression, param.Type, elementType, state, pre);

        if (param.Type.SpecialType == SpecialType.System_String &&
            state.Method.Model.GetConstantValue(arg.Expression) is { HasValue: true, Value: string literal })
        {
            return FormatCStringLiteral(literal);
        }

        if (param.Type.TypeKind == TypeKind.Enum &&
            state.Method.Model.GetConstantValue(arg.Expression) is { HasValue: true, Value: not null } enumVal &&
            CudaFunctionsMetadata.TryGetEnumValueCudaName(param.Type, enumVal.Value, out var enumCudaName))
        {
            RecordFunctionsTypeHeaders(enumCudaName);
            return enumCudaName;
        }

        var lowered = LowerExpression(arg.Expression, state, pre);
        var argType = state.Method.Model.GetTypeInfo(arg.Expression).Type;
        if (CudaFunctionsMetadata.IsScalarOrCLongCastType(param.Type) &&
            argType is not null &&
            !SymbolEqualityComparer.Default.Equals(argType, param.Type))
        {
            return $"(({FormatType(param.Type)})({lowered}))";
        }
        return lowered;
    }

    private string LowerFunctionsSequencePointerArgument(
        ExpressionSyntax expr,
        ITypeSymbol paramType,
        ITypeSymbol elementType,
        EmitState state,
        List<string> pre) => expr switch
        {
            ParenthesizedExpressionSyntax paren =>
                LowerFunctionsSequencePointerArgument(paren.Expression, paramType, elementType, state, pre),
            CastExpressionSyntax cast
                when CudaMarkedMethodTranspiler.IsSequenceType(state.Method.Model.GetTypeInfo(cast).Type, out _) =>
                LowerFunctionsSequencePointerArgument(cast.Expression, paramType, elementType, state, pre),
            DefaultExpressionSyntax =>
                "nullptr",
            LiteralExpressionSyntax lit
                when lit.IsKind(SyntaxKind.NullLiteralExpression) || lit.IsKind(SyntaxKind.DefaultLiteralExpression) =>
                "nullptr",
            MemberAccessExpressionSyntax member
                when string.Equals(member.Name.Identifier.ValueText, "Empty", StringComparison.Ordinal) &&
                     CudaMarkedMethodTranspiler.IsSequenceType(state.Method.Model.GetTypeInfo(member).Type, out _) =>
                "nullptr",
            BaseObjectCreationExpressionSyntax creation =>
                LowerFunctionsSequenceCreationPointer(creation, paramType, elementType, state, pre),
            InvocationExpressionSyntax inv
                when TryLowerFunctionsSequenceInvocationPointer(inv, paramType, elementType, state, pre, out var invPtr) =>
                invPtr,
            _ =>
                LowerFunctionsSequenceFallbackPointer(expr, state, pre)
        };

    private string LowerFunctionsSequenceCreationPointer(
        BaseObjectCreationExpressionSyntax creation,
        ITypeSymbol paramType,
        ITypeSymbol elementType,
        EmitState state,
        List<string> pre)
    {
        if (creation.ArgumentList is not { Arguments.Count: > 0 } argList)
            return "nullptr";

        var args = argList.Arguments;
        var firstExpr = args[0].Expression;
        if (args.Count == 1)
            return LowerFunctionsSequencePointerArgument(firstExpr, paramType, elementType, state, pre);

        if (args.Count == 2)
        {
            var ptr = LowerExpression(firstExpr, state, pre);
            if (state.Method.Model.GetTypeInfo(firstExpr).Type is IPointerTypeSymbol { PointedAtType.SpecialType: SpecialType.System_Void })
            {
                var qualifier = paramType is INamedTypeSymbol { Name: "ReadOnlySpan" } ? "const " : string.Empty;
                return $"(({qualifier}{FormatType(elementType)}*)({ptr}))";
            }
            return ptr;
        }

        var basePtr = LowerFunctionsSequencePointerArgument(firstExpr, paramType, elementType, state, pre);
        var start = LowerExpression(args[1].Expression, state, pre);
        return $"(({basePtr}) + ({start}))";
    }

    private bool TryLowerFunctionsSequenceInvocationPointer(
        InvocationExpressionSyntax inv,
        ITypeSymbol paramType,
        ITypeSymbol elementType,
        EmitState state,
        List<string> pre,
        out string pointer)
    {
        if (state.Method.Model.GetSymbolInfo(inv).Symbol is not IMethodSymbol invMethod ||
            invMethod.Name is not ("AsSpan" or "Slice"))
        {
            pointer = string.Empty;
            return false;
        }

        var args = inv.ArgumentList.Arguments;
        if (inv.Expression is MemberAccessExpressionSyntax ma &&
            (!invMethod.IsStatic || invMethod.ReducedFrom is not null))
        {
            var basePtr = LowerFunctionsSequencePointerArgument(ma.Expression, paramType, elementType, state, pre);
            pointer = args.Count == 0
                ? basePtr
                : $"(({basePtr}) + ({LowerExpression(args[0].Expression, state, pre)}))";
            return true;
        }

        if (args.Count > 0)
        {
            var basePtr = LowerFunctionsSequencePointerArgument(args[0].Expression, paramType, elementType, state, pre);
            pointer = args.Count == 1
                ? basePtr
                : $"(({basePtr}) + ({LowerExpression(args[1].Expression, state, pre)}))";
            return true;
        }

        pointer = string.Empty;
        return false;
    }

    private string LowerFunctionsSequenceFallbackPointer(ExpressionSyntax expr, EmitState state, List<string> pre)
    {
        var lowered = LowerExpression(expr, state, pre);
        var sym = state.Method.Model.GetSymbolInfo(expr).Symbol;
        if (sym is not null && state.LocalLists.Contains(sym))
            return $"{lowered}.data";
        if (IsLocalListRefParam(sym, state.Method))
            return $"{lowered}->data";
        return lowered;
    }

    private string LowerFunctionsRefParamArgument(
        ArgumentSyntax arg,
        IParameterSymbol param,
        string callName,
        EmitState state,
        List<string> pre)
    {
        var refExpr = LowerExpression(arg.Expression, state, pre);
        if (CudaFunctionsMetadata.IsFunctionsRefObjectType(param.Type) ||
            CudaFunctionsMetadata.IsFillFragmentValueParameter(callName, param))
        {
            return refExpr;
        }
        if (param.RefKind == RefKind.In &&
            arg.Expression is not (IdentifierNameSyntax or MemberAccessExpressionSyntax or ElementAccessExpressionSyntax))
        {
            var temp = state.NextTemp("c2c_in");
            pre.Add($"const {FormatType(param.Type)} {temp} = {refExpr};");
            return $"&({temp})";
        }
        return $"&({refExpr})";
    }

    private string FormatFunctionsDefaultArgument(IParameterSymbol param)
    {
        if (!param.HasExplicitDefaultValue)
            return $"{FormatType(param.Type)}{{}}";

        if (param.Type.TypeKind == TypeKind.Enum &&
            CudaFunctionsMetadata.TryGetEnumValueCudaName(param.Type, param.ExplicitDefaultValue, out var enumName))
        {
            RecordFunctionsTypeHeaders(enumName);
            return enumName;
        }
        if (param.ExplicitDefaultValue is null && param.Type.IsValueType)
            return $"{FormatType(param.Type)}{{}}";

        return MarkedLiteralFormatter.Format(param.ExplicitDefaultValue, param.Type);
    }

    private static string FormatReceiverAccess(string receiver, string memberName) =>
        IsPlainReceiverText(receiver)
            ? $"{receiver}.{memberName}"
            : $"({receiver}).{memberName}";

    private static bool IsPlainReceiverText(string text)
    {
        if (text.Length == 0)
            return false;
        foreach (var ch in text)
        {
            if (!char.IsLetterOrDigit(ch) && ch is not ('_' or '.'))
                return false;
        }
        return true;
    }

    private static string FormatCStringLiteral(string value)
    {
        var sb = new StringBuilder(value.Length + 2);
        sb.Append('"');
        foreach (var ch in value)
        {
            switch (ch)
            {
                case '\\': sb.Append("\\\\"); break;
                case '"': sb.Append("\\\""); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                default: sb.Append(ch); break;
            }
        }
        sb.Append('"');
        return sb.ToString();
    }

    private void RecordFunctionsCallHeaders(string cudaName, IMethodSymbol method)
    {
        RecordFunctionsPrecisionHeaders(cudaName);
        RecordFunctionsNamespaceHeaders(cudaName);
        if (cudaName.StartsWith("__nv_fp128_", StringComparison.Ordinal) ||
            CudaFunctionsMetadata.IsFloat128Type(method.ReturnType))
        {
            context.FunctionsHeaders.Add("<crt/device_fp128_functions.h>");
        }
        RecordFunctionsTypeHeadersIfBuiltIn(method.ReturnType);
        foreach (var param in method.Parameters)
            RecordFunctionsTypeHeadersIfBuiltIn(param.Type);
    }

    private void RecordFunctionsTypeHeadersIfBuiltIn(ITypeSymbol type)
    {
        while (type is IPointerTypeSymbol ptr)
            type = ptr.PointedAtType;
        if (CudaFunctionsMetadata.TryGetBuiltInTypeName(type, out var cudaName))
            RecordFunctionsTypeHeaders(cudaName);
    }

    private void RecordFunctionsTypeHeaders(string cudaName)
    {
        if (CudaFunctionsMetadata.IsHalfHeaderTypeName(cudaName))
            context.FunctionsHeaders.Add("<cuda_fp16.h>");
        else if (CudaFunctionsMetadata.IsBFloat16HeaderTypeName(cudaName))
            context.FunctionsHeaders.Add("<cuda_bf16.h>");
        else if (CudaFunctionsMetadata.IsComplexTypeName(cudaName))
            RecordComplexTypeHeaders(cudaName);
        else if (string.Equals(cudaName, "__float128", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<crt/device_fp128_functions.h>");
        else if (string.Equals(cudaName, "__nv_saturation_t", StringComparison.Ordinal) ||
                 cudaName.StartsWith("__nv_fp8", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_fp8.h>");
        else if (cudaName.StartsWith("__nv_fp6", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_fp6.h>");
        else if (cudaName.StartsWith("__nv_fp4", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_fp4.h>");
        else if (cudaName is "__mbarrier_t" or "__mbarrier_token_t")
            context.FunctionsHeaders.Add("<cuda_awbarrier_primitives.h>");
        else
            RecordFunctionsNamespaceHeaders(cudaName);
    }

    private void RecordComplexTypeHeaders(string cudaName)
    {
        context.FunctionsHeaders.Add("<cuda/std/complex>");
        if (string.Equals(cudaName, "cuda::std::complex<__half>", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_fp16.h>");
        else if (string.Equals(cudaName, "cuda::std::complex<__nv_bfloat16>", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_bf16.h>");
    }

    private void RecordFunctionsPrecisionHeaders(string cudaName)
    {
        if (string.Equals(cudaName, "printf", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<stdio.h>");
        else if (string.Equals(cudaName, "assert", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<assert.h>");
        if (cudaName.Contains("fp8", StringComparison.Ordinal) ||
            cudaName.Contains("e8m0", StringComparison.Ordinal) ||
            cudaName.Contains("ue5m3", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_fp8.h>");
        if (cudaName.Contains("fp6", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_fp6.h>");
        if (cudaName.Contains("fp4", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_fp4.h>");
        if (cudaName.Contains("bf16", StringComparison.Ordinal) ||
            cudaName.Contains("bfloat16", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_bf16.h>");
        if (cudaName.Contains("half", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_fp16.h>");
        if (cudaName.StartsWith("__pipeline_", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_pipeline.h>");
        if (cudaName.StartsWith("__mbarrier_", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda_awbarrier_primitives.h>");
        if (CudaFunctionsMetadata.IsComplexHeaderFunction(cudaName))
            context.FunctionsHeaders.Add("<cuComplex.h>");
    }

    private void RecordFunctionsNamespaceHeaders(string cudaName)
    {
        if (cudaName.StartsWith("cooperative_groups::", StringComparison.Ordinal))
            RecordCooperativeGroupsHeaders(cudaName);
        if (cudaName.StartsWith("cuda::barrier", StringComparison.Ordinal) ||
            string.Equals(cudaName, "cuda::aligned_size_t", StringComparison.Ordinal) ||
            string.Equals(cudaName, "cuda::memcpy_async", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda/barrier>");
        if (cudaName.StartsWith("cuda::pipeline", StringComparison.Ordinal) ||
            string.Equals(cudaName, "cuda::make_pipeline", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda/pipeline>");
        if (cudaName is "cuda::binary_semaphore" or "cuda::counting_semaphore")
            context.FunctionsHeaders.Add("<cuda/semaphore>");
        if (cudaName.StartsWith("cuda::ptx::", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda/ptx>");
        if (cudaName.StartsWith("cuda::device::warp_", StringComparison.Ordinal) ||
            string.Equals(cudaName, "cuda::device::lane_mask", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda/warp>");
        if (string.Equals(cudaName, "cuda::atomic_thread_fence", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::thread_scope", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::std::memory_order", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda/atomic>");
        RecordFunctionsStdHeaders(cudaName);
    }

    private void RecordFunctionsStdHeaders(string cudaName)
    {
        if (cudaName.StartsWith("cuda::std::bit", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda/std/bit>");
        else if (string.Equals(cudaName, "cuda::std::assume_aligned", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda/std/memory>");
        else if (string.Equals(cudaName, "cuda::std::terminate", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda/std/exception>");
        else if (CudaFunctionsMetadata.IsStdComplexFunction(cudaName))
            context.FunctionsHeaders.Add("<cuda/std/complex>");
        if (cudaName.StartsWith("cuda::memory", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::device::address_space", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<cuda/memory>");
        if (cudaName.StartsWith("cuda::tiles::", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("\"cuda_tile.h\"");
        if (cudaName.StartsWith("nvcuda::wmma::", StringComparison.Ordinal))
            context.FunctionsHeaders.Add("<mma.h>");
    }

    private void RecordCooperativeGroupsHeaders(string cudaName)
    {
        context.FunctionsHeaders.Add("<cooperative_groups.h>");
        if (cudaName is "cooperative_groups::reduce" or "cooperative_groups::reduce_store_async" or "cooperative_groups::reduce_update_async")
            context.FunctionsHeaders.Add("<cooperative_groups/reduce.h>");
        else if (cudaName is "cooperative_groups::inclusive_scan" or "cooperative_groups::exclusive_scan")
            context.FunctionsHeaders.Add("<cooperative_groups/scan.h>");
        else if (cudaName is "cooperative_groups::memcpy_async" or "cooperative_groups::wait" or "cooperative_groups::wait_prior")
            context.FunctionsHeaders.Add("<cooperative_groups/memcpy_async.h>");
    }
}
