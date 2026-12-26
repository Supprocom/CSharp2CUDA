using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal static partial class CudaFunctionsMetadata
{
    private static readonly HashSet<string> ComplexHeaderFunctions = new(StringComparer.Ordinal)
    {
        "cuCrealf", "cuCimagf", "cuConjf",
        "make_cuFloatComplex", "make_cuComplex", "make_cuDoubleComplex",
        "cuCreal", "cuCimag", "cuConj",
        "cuCadd", "cuCsub", "cuCmul", "cuCdiv", "cuCfma", "cuCabs",
        "cuCaddf", "cuCsubf", "cuCmulf", "cuCdivf", "cuCfmaf", "cuCabsf",
        "cuComplexDoubleToFloat", "cuComplexFloatToDouble"
    };

    private static readonly HashSet<string> CallerInfoAttributes = new(StringComparer.Ordinal)
    {
        "System.Runtime.CompilerServices.CallerFilePathAttribute",
        "System.Runtime.CompilerServices.CallerLineNumberAttribute",
        "System.Runtime.CompilerServices.CallerMemberNameAttribute",
        "System.Runtime.CompilerServices.CallerArgumentExpressionAttribute"
    };

    // Identifiers joined by "::" or ".", optionally starting with "::".
    public static bool IsValidCudaName(string name)
    {
        if (name.Length == 0)
            return false;
        var index = 0;
        if (name.StartsWith("::", StringComparison.Ordinal))
        {
            index = 2;
            if (index >= name.Length)
                return false;
        }
        while (index < name.Length)
        {
            if (!IsIdentifierStart(name[index]))
                return false;
            index++;
            while (index < name.Length && IsIdentifierPart(name[index]))
                index++;
            if (index == name.Length)
                return true;
            if (name[index] == '.')
            {
                index++;
            }
            else if (index + 1 < name.Length && name[index] == ':' && name[index + 1] == ':')
            {
                index += 2;
            }
            else
            {
                return false;
            }
            if (index >= name.Length)
                return false;
        }
        return false;
    }

    public static bool IsNumericMarker(string name)
    {
        if (name.Length == 0)
            return false;
        var parts = name.Split(',');
        foreach (var raw in parts)
        {
            var part = raw.Trim();
            if (part.Length == 0 || !part.All(static ch => ch is >= '0' and <= '9'))
                return false;
        }
        return true;
    }

    public static bool IsFloat128Type(ITypeSymbol? type) =>
        type is INamedTypeSymbol { TypeKind: TypeKind.Struct } named &&
        IsInFunctionsNamespace(named) &&
        TryGetCudaName(named, out var name) &&
        string.Equals(name, "__float128", StringComparison.Ordinal);

    public static bool IsBarrierType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { TypeKind: TypeKind.Struct } named &&
        IsInFunctionsNamespace(named) &&
        TryGetCudaName(named, out var name) &&
        string.Equals(name, "cuda::barrier", StringComparison.Ordinal);

    public static bool IsPipelineSharedStateType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { TypeKind: TypeKind.Struct } named &&
        IsInFunctionsNamespace(named) &&
        (string.Equals(named.Name, "CudaPipelineSharedState", StringComparison.Ordinal) ||
         (TryGetCudaName(named, out var name) &&
          string.Equals(name, "cuda::pipeline_shared_state", StringComparison.Ordinal)));

    public static bool IsTilePtrType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { TypeKind: TypeKind.Struct, IsGenericType: true, TypeArguments.Length: 1 } named &&
        IsInFunctionsNamespace(named) &&
        TryGetCudaName(named, out var name) &&
        string.Equals(name, "*", StringComparison.Ordinal);

    public static bool IsSystemMemoryType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { TypeKind: TypeKind.Struct, IsGenericType: true, TypeArguments.Length: 1 } named &&
        string.Equals(named.OriginalDefinition.ToDisplayString(), "System.Memory<T>", StringComparison.Ordinal);

    public static bool IsFunctionsRefObjectType(ITypeSymbol? type)
    {
        if (type is not INamedTypeSymbol { TypeKind: TypeKind.Struct } named || !IsInFunctionsNamespace(named))
            return false;
        if (string.Equals(named.Name, "CudaPipeline", StringComparison.Ordinal) ||
            string.Equals(named.Name, "CudaBarrier", StringComparison.Ordinal))
        {
            return true;
        }
        return TryGetCudaName(named, out var name) && name is
            "nvcuda::wmma::fragment" or
            "cuda::tiles::tile" or
            "cuda::pipeline" or
            "cuda::barrier" or
            "cooperative_groups::block_tile_memory" or
            "block_tile_memory";
    }

    public static bool IsTileBraceType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { TypeKind: TypeKind.Struct } named &&
        IsInFunctionsNamespace(named) &&
        TryGetCudaName(named, out var name) &&
        name is "cuda::tiles::extents" or "cuda::tiles::tensor_span" or "cuda::tiles::partition_view";

    public static bool IsTileResultTypeFactory(string cudaName) => cudaName is
        "cuda::tiles::zeros" or
        "cuda::tiles::ones" or
        "cuda::tiles::full" or
        "cuda::tiles::iota";

    public static bool IsTileCat(string cudaName) =>
        string.Equals(cudaName, "cuda::tiles::cat", StringComparison.Ordinal);

    public static bool IsFillFragmentValueParameter(string cudaName, IParameterSymbol parameter) =>
        string.Equals(cudaName, "nvcuda::wmma::fill_fragment", StringComparison.Ordinal) &&
        (parameter.Ordinal == 1 || string.Equals(parameter.Name, "v", StringComparison.Ordinal));

    public static bool IsCallerInfoParameter(IParameterSymbol parameter) =>
        parameter.GetAttributes().Any(static attribute =>
            attribute.AttributeClass is not null &&
            CallerInfoAttributes.Contains(attribute.AttributeClass.ToDisplayString()));

    public static bool IsTemplateArgumentParameter(IParameterSymbol parameter) =>
        parameter.GetAttributes().Any(static attribute =>
            string.Equals(
                attribute.AttributeClass?.ToDisplayString(),
                CudaTemplateArgumentAttributeName,
                StringComparison.Ordinal));

    public static bool IsComplexHeaderFunction(string cudaName) =>
        ComplexHeaderFunctions.Contains(cudaName);

    public static bool IsAnyFunctionsLaunch(CudaCallKind kind) => kind is
        CudaCallKind.FunctionsLaunch or
        CudaCallKind.FunctionsClusterLaunch or
        CudaCallKind.FunctionsTileLaunch;

    public static bool IsGenericTypeArgMentioned(ITypeParameterSymbol typeParameter, IMethodSymbol method)
    {
        foreach (var parameter in method.Parameters)
        {
            if (IsCallerInfoParameter(parameter) || IsTemplateArgumentParameter(parameter))
                continue;
            if (MentionsTypeParameter(parameter.Type, typeParameter))
                return true;
        }
        return false;
    }

    private static bool MentionsTypeParameter(ITypeSymbol type, ITypeParameterSymbol target) => type switch
    {
        ITypeParameterSymbol candidate => SymbolEqualityComparer.Default.Equals(candidate, target),
        IPointerTypeSymbol pointer => MentionsTypeParameter(pointer.PointedAtType, target),
        IArrayTypeSymbol array => MentionsTypeParameter(array.ElementType, target),
        INamedTypeSymbol named => named.TypeArguments.Any(arg => MentionsTypeParameter(arg, target)),
        _ => false
    };

    public static bool TryParseOperatorConversionType(string cudaName, out string targetType)
    {
        const string prefix = "operator ";
        targetType = string.Empty;
        if (!cudaName.StartsWith(prefix, StringComparison.Ordinal))
            return false;
        var candidate = cudaName[prefix.Length..].Trim();
        if (candidate.Length == 0)
            return false;
        foreach (var ch in candidate)
        {
            if (!IsIdentifierPart(ch) && ch is not (' ' or ':'))
                return false;
        }
        targetType = candidate;
        return true;
    }

    public static bool IsFunctionsBuiltInOperatorType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { TypeKind: TypeKind.Struct } named &&
        IsInFunctionsNamespace(named) &&
        TryGetCudaName(named, out var name) &&
        name is "__nv_bfloat16" or "__half2" or "__nv_bfloat162";

    public static bool IsFunctionsRawHalfConversion(IMethodSymbol? method) =>
        method is { MethodKind: MethodKind.Conversion } &&
        IsInFunctionsNamespace(method.ContainingType) &&
        TryGetCudaName(method.ContainingType, out var name) &&
        string.Equals(name, "__half_raw", StringComparison.Ordinal) &&
        (IsHalf(method.ReturnType) ||
         (method.Parameters.Length == 1 && IsHalf(method.Parameters[0].Type)));

    public static bool IsFunctionsBuiltInOperator(IMethodSymbol? method) =>
        method is { MethodKind: MethodKind.UserDefinedOperator } &&
        IsFunctionsBuiltInOperatorType(method.ContainingType);

    public static bool IsFunctionsBuiltInValueCtorType(ITypeSymbol? type, out string cudaTypeName)
    {
        cudaTypeName = string.Empty;
        if (type is not INamedTypeSymbol { TypeKind: TypeKind.Struct, IsGenericType: false } named ||
            !IsInFunctionsNamespace(named) ||
            !TryGetCudaName(named, out var name))
        {
            return false;
        }
        if (name is "__nv_bfloat16" or "__half2" or "__nv_bfloat162" or "__nv_tf32" ||
            name.StartsWith("__nv_fp8", StringComparison.Ordinal) ||
            name.StartsWith("__nv_fp6", StringComparison.Ordinal) ||
            name.StartsWith("__nv_fp4", StringComparison.Ordinal))
        {
            cudaTypeName = name;
            return true;
        }
        return false;
    }

    public static bool IsConstevalMethod(IMethodSymbol? method) =>
        method is not null &&
        method.GetAttributes().Any(static attribute =>
            string.Equals(attribute.AttributeClass?.ToDisplayString(), CudaConstevalAttributeName, StringComparison.Ordinal));

    public static void CollectHeadersForTypeName(string cudaName, CudaEmissionPlan plan)
    {
        if (IsHalfHeaderTypeName(cudaName))
            plan.RequireHalfHeader();
        else if (IsBFloat16HeaderTypeName(cudaName))
            plan.RequireBFloat16Header();
        else if (string.Equals(cudaName, "__nv_saturation_t", StringComparison.Ordinal) ||
            cudaName.StartsWith("__nv_fp8", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda_fp8.h>");
        else if (cudaName.StartsWith("__nv_fp6", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda_fp6.h>");
        else if (cudaName.StartsWith("__nv_fp4", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda_fp4.h>");
        else if (cudaName.StartsWith("cooperative_groups::", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cooperative_groups.h>");
        else if (cudaName.StartsWith("cuda::barrier", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/barrier>");
        else if (cudaName.StartsWith("cuda::pipeline", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/pipeline>");
        else if (cudaName.StartsWith("cuda::ptx::", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/ptx>");
        else if (cudaName.StartsWith("cuda::device::warp_", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/warp>");
        else if (cudaName.StartsWith("cuda::std::bit", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/std/bit>");
        else if (cudaName.StartsWith("cuda::memory", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/memory>");
        else if (cudaName is "__mbarrier_t" or "__mbarrier_token_t")
            plan.RequireSystemHeader("<cuda_awbarrier_primitives.h>");
        else if (cudaName.StartsWith("cuda::tiles::", StringComparison.Ordinal))
            plan.RequireTileHeader();
        else if (cudaName.StartsWith("nvcuda::wmma::", StringComparison.Ordinal))
            plan.RequireSystemHeader("<mma.h>");
    }

    public static void CollectHeadersForCallName(string cudaName, IMethodSymbol method, CudaEmissionPlan plan)
    {
        CollectPrecisionAndLibraryHeaders(cudaName, method, plan);
        CollectNamespaceHeaders(cudaName, plan);
    }

    private static void CollectPrecisionAndLibraryHeaders(string cudaName, IMethodSymbol method, CudaEmissionPlan plan)
    {
        if (string.Equals(cudaName, "printf", StringComparison.Ordinal))
            plan.RequireSystemHeader("<stdio.h>");
        else if (string.Equals(cudaName, "assert", StringComparison.Ordinal))
            plan.RequireSystemHeader("<assert.h>");
        if (cudaName.Contains("fp8", StringComparison.Ordinal) ||
            cudaName.Contains("e8m0", StringComparison.Ordinal) ||
            cudaName.Contains("ue5m3", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda_fp8.h>");
        if (cudaName.Contains("fp6", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda_fp6.h>");
        if (cudaName.Contains("fp4", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda_fp4.h>");
        if (cudaName.Contains("bf16", StringComparison.Ordinal) ||
            cudaName.Contains("bfloat16", StringComparison.Ordinal))
            plan.RequireBFloat16Header();
        if (cudaName.Contains("half", StringComparison.Ordinal))
            plan.RequireHalfHeader();
        if (cudaName.StartsWith("__pipeline_", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda_pipeline.h>");
        if (cudaName.StartsWith("__mbarrier_", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda_awbarrier_primitives.h>");
        if (IsComplexHeaderFunction(cudaName))
            plan.RequireSystemHeader("<cuComplex.h>");
        if (IsFloat128Type(method.ReturnType) || method.Parameters.Any(static p => IsFloat128Type(p.Type)))
            plan.RequireSystemHeader("<crt/device_fp128_functions.h>");
        plan.RecordFunctionsTypeHeaders(method.ReturnType);
        foreach (var parameter in method.Parameters)
            plan.RecordFunctionsTypeHeaders(parameter.Type);
    }

    private static void CollectNamespaceHeaders(string cudaName, CudaEmissionPlan plan)
    {
        if (cudaName.StartsWith("cooperative_groups::", StringComparison.Ordinal))
        {
            plan.RequireSystemHeader("<cooperative_groups.h>");
            if (string.Equals(cudaName, "cooperative_groups::reduce", StringComparison.Ordinal))
                plan.RequireSystemHeader("<cooperative_groups/reduce.h>");
            else if (cudaName is "cooperative_groups::inclusive_scan" or "cooperative_groups::exclusive_scan")
                plan.RequireSystemHeader("<cooperative_groups/scan.h>");
            else if (cudaName is "cooperative_groups::memcpy_async" or "cooperative_groups::wait")
                plan.RequireSystemHeader("<cooperative_groups/memcpy_async.h>");
        }
        if (cudaName.StartsWith("cuda::barrier", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::device::barrier_", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/barrier>");
        if (cudaName.StartsWith("cuda::pipeline", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/pipeline>");
        if (cudaName.StartsWith("cuda::ptx::", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/ptx>");
        if (cudaName.StartsWith("cuda::device::warp_", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/warp>");
        if (cudaName.StartsWith("cuda::std::bit", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/std/bit>");
        if (cudaName.StartsWith("cuda::memory", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/memory>");
        if (cudaName.StartsWith("cuda::tiles::", StringComparison.Ordinal))
            plan.RequireTileHeader();
        if (cudaName.StartsWith("nvcuda::wmma::", StringComparison.Ordinal))
            plan.RequireSystemHeader("<mma.h>");
    }

    public static bool TryGetEnumValueCudaName(ITypeSymbol? enumType, object? constantValue, out string cudaName)
    {
        cudaName = string.Empty;
        if (enumType is not INamedTypeSymbol { TypeKind: TypeKind.Enum } named || constantValue is null)
            return false;
        foreach (var member in named.GetMembers())
        {
            if (member is IFieldSymbol { IsConst: true, HasConstantValue: true } field &&
                Equals(field.ConstantValue, constantValue) &&
                TryGetConstFieldCudaName(field, out var name))
            {
                cudaName = name;
                return true;
            }
        }
        return false;
    }

    public static bool IsMarkerCallReceiver(IMethodSymbol method) =>
        method.MethodKind != MethodKind.Constructor &&
        !method.IsStatic &&
        IsInFunctionsNamespace(method.ContainingType) &&
        TryGetCudaName(method, out var name) &&
        IsValidCudaName(name);

    public static bool IsFunctionsNonAtomicInstanceMethod(IMethodSymbol method) =>
        method.MethodKind == MethodKind.Ordinary &&
        !method.IsStatic &&
        !IsAtomicRefType(method.ContainingType) &&
        IsInFunctionsNamespace(method.ContainingType) &&
        TryGetCudaName(method, out var name) &&
        IsValidCudaName(name);

    public static bool IsFunctionsLaunchKernelArgument(IDelegateCreationOperation creation) =>
        creation.Parent is IArgumentOperation argument &&
        argument.Parent is IInvocationOperation invocation &&
        TryGetMethodCallPlan(invocation.TargetMethod, out var plan) &&
        IsAnyFunctionsLaunch(plan.Kind) &&
        argument.Parameter?.Ordinal == invocation.TargetMethod.Parameters.Length - 1;

    public static bool IsFunctionsDelegateArgument(IDelegateCreationOperation creation) =>
        creation.Parent is IArgumentOperation argument &&
        argument.Parent is IInvocationOperation invocation &&
        TryGetMethodCallPlan(invocation.TargetMethod, out var plan) &&
        plan.Kind == CudaCallKind.FunctionsCall;
}
