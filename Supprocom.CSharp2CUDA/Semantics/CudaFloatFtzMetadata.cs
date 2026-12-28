using System.Collections.Immutable;
using System.Text;

namespace Supprocom.CSharp2CUDA.Semantics;

#pragma warning disable MA0048 // Kept in CudaFloatFtzMetadata.cs to match the assigned file scope.
internal enum CudaFloatFtzStrategy
{
    HelperCall,
    WrapAllFloatInOut,
    WrapFloatArgsOnly,
    WrapInputOnly,
}

internal sealed record CudaFloatFtzPlan(
    string CudaName,
    CudaFloatFtzStrategy Strategy,
    string TargetName,
    ImmutableArray<string> RequiredHelpers);
#pragma warning restore MA0048

internal static class CudaFloatFtzMetadata
{
    public const string FlushHelperKey = "ftz_f32";
    public const string FlushHelperName = "csharp2cuda_ftz_f32";

    private const string HelperPrefix = "csharp2cuda_ftz_";

    private sealed record HelperDefinition(
        string Key,
        string Source,
        ImmutableArray<string> Dependencies);

    private static readonly ImmutableArray<string> NoHelpers = [];
    private static readonly ImmutableArray<string> FlushOnlyHelpers = [FlushHelperKey];
    private static readonly ImmutableArray<string> AddRnDependencies = ["fadd_rn"];
    private static readonly ImmutableArray<string> SubRnDependencies = ["fsub_rn"];
    private static readonly ImmutableArray<string> DoubleToFloatRnDependencies = ["double2float_rn"];
    private static readonly ImmutableArray<string> NormDependencies = [FlushHelperKey, "double2float_rn"];
    private static readonly ImmutableArray<string> ComplexMulDependencies = ["fadd_rn", "fsub_rn", "fmul_rn"];
    private static readonly ImmutableArray<string> ComplexFmaDependencies = ["fadd_rn", "fmul_rn"];

    private static readonly (string CudaSuffix, string PtxFloatSuffix, string PtxIntSuffix)[] RoundingModes =
    [
        ("rn", "rn", "rni"),
        ("rz", "rz", "rzi"),
        ("ru", "rp", "rpi"),
        ("rd", "rm", "rmi"),
    ];

    private static readonly string[] WrapAllFloatMathNames =
    [
        "expf",
        "exp2f",
        "exp10f",
        "expm1f",
        "logf",
        "log2f",
        "log10f",
        "log1pf",
        "powf",
        "cbrtf",
        "hypotf",
        "sinf",
        "cosf",
        "tanf",
        "asinf",
        "acosf",
        "atanf",
        "atan2f",
        "sinhf",
        "coshf",
        "tanhf",
        "asinhf",
        "acoshf",
        "atanhf",
        "erff",
        "erfcf",
        "tgammaf",
        "lgammaf",
        "rsqrtf",
        "sinpif",
        "cospif",
        "__expf",
        "__exp10f",
        "__logf",
        "__log2f",
        "__log10f",
        "__sinf",
        "__cosf",
        "__sin2pif",
        "__cos2pif",
        "__tanf",
        "__fdividef",
    ];

    private static readonly string[] WrapAllFloatSpecialNames =
    [
        "norm3df",
        "norm4df",
        "rhypotf",
        "rnorm3df",
        "rnorm4df",
        "rcbrtf",
        "normcdff",
        "normcdfinvf",
        "erfinvf",
        "erfcinvf",
        "erfcxf",
        "cyl_bessel_i0f",
        "cyl_bessel_i1f",
        "j0f",
        "j1f",
        "y0f",
        "y1f",
    ];

    private static readonly string[] WrapFloatArgsOnlySpecialNames =
    [
        "jnf",
        "ynf",
    ];

    private static readonly ImmutableArray<HelperDefinition> OrderedHelpers = BuildOrderedHelpers();
    private static readonly Dictionary<string, HelperDefinition> HelpersByKey = BuildHelpersByKey(OrderedHelpers);
    private static readonly Dictionary<string, CudaFloatFtzPlan> Plans = BuildPlans();

    public static bool IsSupported(string cudaName) =>
        !string.IsNullOrEmpty(cudaName) && Plans.ContainsKey(cudaName);

    public static bool TryGetPlan(string cudaName, out CudaFloatFtzPlan plan)
    {
        if (!string.IsNullOrEmpty(cudaName) && Plans.TryGetValue(cudaName, out var found))
        {
            plan = found;
            return true;
        }

        plan = null!;
        return false;
    }

    public static void CollectHelperDependencies(CudaFloatFtzPlan plan, Action<string> recordHelper)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(recordHelper);

        var visited = new HashSet<string>(StringComparer.Ordinal);
        foreach (var helperKey in plan.RequiredHelpers)
        {
            CollectHelperRecursive(helperKey, visited, recordHelper);
        }
    }

    public static string EmitHelpers(IEnumerable<string> usedHelperKeys)
    {
        ArgumentNullException.ThrowIfNull(usedHelperKeys);

        var needed = new HashSet<string>(StringComparer.Ordinal);
        foreach (var helperKey in usedHelperKeys)
        {
            AddHelperWithDependencies(helperKey, needed);
        }

        if (needed.Count == 0)
        {
            return string.Empty;
        }

        var builder = new StringBuilder();
        builder.Append("#ifndef CSHARP2CUDA_FLOAT_FTZ_HELPERS\n#define CSHARP2CUDA_FLOAT_FTZ_HELPERS\n");
        var emittedAny = false;
        foreach (var helper in OrderedHelpers)
        {
            if (!needed.Contains(helper.Key))
            {
                continue;
            }

            if (emittedAny)
            {
                builder.Append("\n\n");
            }

            builder.Append(helper.Source);
            emittedAny = true;
        }

        builder.Append("\n#endif");
        return builder.ToString();
    }

    private static void CollectHelperRecursive(string helperKey, HashSet<string> visited, Action<string> recordHelper)
    {
        if (string.IsNullOrEmpty(helperKey) || !visited.Add(helperKey) || !HelpersByKey.TryGetValue(helperKey, out var helper))
        {
            return;
        }

        foreach (var dependency in helper.Dependencies)
        {
            CollectHelperRecursive(dependency, visited, recordHelper);
        }

        recordHelper(helperKey);
    }

    private static void AddHelperWithDependencies(string helperKey, HashSet<string> needed)
    {
        if (string.IsNullOrEmpty(helperKey) || !HelpersByKey.TryGetValue(helperKey, out var helper) || !needed.Add(helperKey))
        {
            return;
        }

        foreach (var dependency in helper.Dependencies)
        {
            AddHelperWithDependencies(dependency, needed);
        }
    }

    private static ImmutableArray<HelperDefinition> BuildOrderedHelpers()
    {
        var helpers = ImmutableArray.CreateBuilder<HelperDefinition>(81);
        AddFlushHelper(helpers);
        AddRoundingHelpers(helpers);
        AddConversionHelpers(helpers);
        AddExactHelpers(helpers);
        AddFloat2Helpers(helpers);
        AddComplexHelpers(helpers);
        AddSinCosHelpers(helpers);
        AddNormHelpers(helpers);
        return helpers.ToImmutable();
    }

    private static Dictionary<string, HelperDefinition> BuildHelpersByKey(ImmutableArray<HelperDefinition> helpers)
    {
        var map = new Dictionary<string, HelperDefinition>(helpers.Length, StringComparer.Ordinal);
        foreach (var helper in helpers)
        {
            map.Add(helper.Key, helper);
        }

        return map;
    }

    private static Dictionary<string, CudaFloatFtzPlan> BuildPlans()
    {
        var plans = new Dictionary<string, CudaFloatFtzPlan>(149, StringComparer.Ordinal);
        AddRoundingPlans(plans);
        AddConversionPlans(plans);
        AddExactPlans(plans);
        AddFloat2Plans(plans);
        AddComplexPlans(plans);
        AddMathPlans(plans);
        AddSpecialPlans(plans);
        return plans;
    }

    private static void AddFlushHelper(ImmutableArray<HelperDefinition>.Builder helpers)
    {
        const string source =
            "static __device__ __forceinline__ float csharp2cuda_ftz_f32(float x)\n" +
            "{\n" +
            "    unsigned int bits = __float_as_uint(x);\n" +
            "    return (bits & 0x7f800000u) == 0u ? __uint_as_float(bits & 0x80000000u) : x;\n" +
            "}";
        helpers.Add(new HelperDefinition(FlushHelperKey, source, NoHelpers));
    }

    private static void AddRoundingHelpers(ImmutableArray<HelperDefinition>.Builder helpers)
    {
        foreach (var mode in RoundingModes)
        {
            var suffix = mode.CudaSuffix;
            var ptx = mode.PtxFloatSuffix;
            AddScalarHelper(helpers, $"fadd_{suffix}", BuildFloatBinaryPtxHelper($"{HelperPrefix}fadd_{suffix}", $"add.{ptx}.ftz.f32"));
            AddScalarHelper(helpers, $"fsub_{suffix}", BuildFloatBinaryPtxHelper($"{HelperPrefix}fsub_{suffix}", $"sub.{ptx}.ftz.f32"));
            AddScalarHelper(helpers, $"fmul_{suffix}", BuildFloatBinaryPtxHelper($"{HelperPrefix}fmul_{suffix}", $"mul.{ptx}.ftz.f32"));
            AddScalarHelper(helpers, $"fdiv_{suffix}", BuildFloatBinaryPtxHelper($"{HelperPrefix}fdiv_{suffix}", $"div.{ptx}.ftz.f32"));
            AddScalarHelper(helpers, $"frcp_{suffix}", BuildFloatUnaryPtxHelper($"{HelperPrefix}frcp_{suffix}", $"rcp.{ptx}.ftz.f32"));
            AddScalarHelper(helpers, $"fsqrt_{suffix}", BuildFloatUnaryPtxHelper($"{HelperPrefix}fsqrt_{suffix}", $"sqrt.{ptx}.ftz.f32"));
            AddScalarHelper(helpers, $"fmaf_{suffix}", BuildFloatTernaryPtxHelper($"{HelperPrefix}fmaf_{suffix}", $"fma.{ptx}.ftz.f32"));
        }
    }

    private static void AddConversionHelpers(ImmutableArray<HelperDefinition>.Builder helpers)
    {
        foreach (var mode in RoundingModes)
        {
            var suffix = mode.CudaSuffix;
            var ptxInt = mode.PtxIntSuffix;
            var ptxFloat = mode.PtxFloatSuffix;
            AddScalarHelper(helpers, $"float2int_{suffix}", BuildFloatToIntPtxHelper($"{HelperPrefix}float2int_{suffix}", "int", $"cvt.{ptxInt}.ftz.s32.f32", "=r"));
            AddScalarHelper(helpers, $"float2uint_{suffix}", BuildFloatToIntPtxHelper($"{HelperPrefix}float2uint_{suffix}", "unsigned int", $"cvt.{ptxInt}.ftz.u32.f32", "=r"));
            AddScalarHelper(helpers, $"float2ll_{suffix}", BuildFloatToIntPtxHelper($"{HelperPrefix}float2ll_{suffix}", "long long", $"cvt.{ptxInt}.ftz.s64.f32", "=l"));
            AddScalarHelper(helpers, $"float2ull_{suffix}", BuildFloatToIntPtxHelper($"{HelperPrefix}float2ull_{suffix}", "unsigned long long", $"cvt.{ptxInt}.ftz.u64.f32", "=l"));
            AddScalarHelper(helpers, $"double2float_{suffix}", BuildDoubleToFloatPtxHelper($"{HelperPrefix}double2float_{suffix}", $"cvt.{ptxFloat}.ftz.f32.f64"));
        }
    }

    private static void AddExactHelpers(ImmutableArray<HelperDefinition>.Builder helpers)
    {
        AddScalarHelper(helpers, "fabsf", BuildFloatUnaryPtxHelper($"{HelperPrefix}fabsf", "abs.ftz.f32"));
        AddScalarHelper(helpers, "fmaxf", BuildFloatBinaryPtxHelper($"{HelperPrefix}fmaxf", "max.ftz.f32"));
        AddScalarHelper(helpers, "fminf", BuildFloatBinaryPtxHelper($"{HelperPrefix}fminf", "min.ftz.f32"));
        AddScalarHelper(helpers, "ceilf", BuildFloatUnaryPtxHelper($"{HelperPrefix}ceilf", "cvt.rpi.ftz.f32.f32"));
        AddScalarHelper(helpers, "floorf", BuildFloatUnaryPtxHelper($"{HelperPrefix}floorf", "cvt.rmi.ftz.f32.f32"));
        AddScalarHelper(helpers, "saturatef", BuildFloatUnaryPtxHelper($"{HelperPrefix}saturatef", "cvt.ftz.sat.f32.f32"));
    }

    private static void AddFloat2Helpers(ImmutableArray<HelperDefinition>.Builder helpers)
    {
        foreach (var mode in RoundingModes)
        {
            var suffix = mode.CudaSuffix;
            var addKey = $"fadd_{suffix}";
            var mulKey = $"fmul_{suffix}";
            var fmaKey = $"fmaf_{suffix}";
            helpers.Add(new HelperDefinition(
                $"fadd2_{suffix}",
                BuildFloat2BinaryHelper($"{HelperPrefix}fadd2_{suffix}", $"{HelperPrefix}{addKey}"),
                [addKey]));
            helpers.Add(new HelperDefinition(
                $"fmul2_{suffix}",
                BuildFloat2BinaryHelper($"{HelperPrefix}fmul2_{suffix}", $"{HelperPrefix}{mulKey}"),
                [mulKey]));
            helpers.Add(new HelperDefinition(
                $"ffma2_{suffix}",
                BuildFloat2TernaryHelper($"{HelperPrefix}ffma2_{suffix}", $"{HelperPrefix}{fmaKey}"),
                [fmaKey]));
        }
    }

    private static void AddComplexHelpers(ImmutableArray<HelperDefinition>.Builder helpers)
    {
        AddExactComplexHelpers(helpers);
        AddCustomComplexHelpers(helpers);
    }

    private static void AddExactComplexHelpers(ImmutableArray<HelperDefinition>.Builder helpers)
    {
        helpers.Add(new HelperDefinition(
            "cuCaddf",
            BuildFloat2BinaryHelper($"{HelperPrefix}cuCaddf", $"{HelperPrefix}fadd_rn"),
            AddRnDependencies));
        helpers.Add(new HelperDefinition(
            "cuCsubf",
            BuildFloat2BinaryHelper($"{HelperPrefix}cuCsubf", $"{HelperPrefix}fsub_rn"),
            SubRnDependencies));

        const string doubleToFloat =
            "static __device__ __forceinline__ float2 csharp2cuda_ftz_cuComplexDoubleToFloat(double2 z)\n" +
            "{\n" +
            "    return make_float2(csharp2cuda_ftz_double2float_rn(z.x), csharp2cuda_ftz_double2float_rn(z.y));\n" +
            "}";
        helpers.Add(new HelperDefinition("cuComplexDoubleToFloat", doubleToFloat, DoubleToFloatRnDependencies));

        const string floatToDouble =
            "static __device__ __forceinline__ double2 csharp2cuda_ftz_cuComplexFloatToDouble(float2 z)\n" +
            "{\n" +
            "    return make_double2((double)csharp2cuda_ftz_f32(z.x), (double)csharp2cuda_ftz_f32(z.y));\n" +
            "}";
        helpers.Add(new HelperDefinition("cuComplexFloatToDouble", floatToDouble, FlushOnlyHelpers));
    }

    private static void AddCustomComplexHelpers(ImmutableArray<HelperDefinition>.Builder helpers)
    {
        const string cuCabsf =
            "static __device__ __forceinline__ float csharp2cuda_ftz_cuCabsf(float2 z)\n" +
            "{\n" +
            "    return csharp2cuda_ftz_f32(cuCabsf(make_float2(csharp2cuda_ftz_f32(z.x), csharp2cuda_ftz_f32(z.y))));\n" +
            "}";
        helpers.Add(new HelperDefinition("cuCabsf", cuCabsf, FlushOnlyHelpers));

        const string cuCdivf =
            "static __device__ __forceinline__ float2 csharp2cuda_ftz_cuCdivf(float2 x, float2 y)\n" +
            "{\n" +
            "    float2 result = cuCdivf(\n" +
            "        make_float2(csharp2cuda_ftz_f32(x.x), csharp2cuda_ftz_f32(x.y)),\n" +
            "        make_float2(csharp2cuda_ftz_f32(y.x), csharp2cuda_ftz_f32(y.y)));\n" +
            "    return make_float2(csharp2cuda_ftz_f32(result.x), csharp2cuda_ftz_f32(result.y));\n" +
            "}";
        helpers.Add(new HelperDefinition("cuCdivf", cuCdivf, FlushOnlyHelpers));

        const string cuCmulf =
            "static __device__ __forceinline__ float2 csharp2cuda_ftz_cuCmulf(float2 x, float2 y)\n" +
            "{\n" +
            "    float xx = csharp2cuda_ftz_fmul_rn(x.x, y.x);\n" +
            "    float yy = csharp2cuda_ftz_fmul_rn(x.y, y.y);\n" +
            "    float yx = csharp2cuda_ftz_fmul_rn(x.y, y.x);\n" +
            "    float xy = csharp2cuda_ftz_fmul_rn(x.x, y.y);\n" +
            "    float real = csharp2cuda_ftz_fsub_rn(xx, yy);\n" +
            "    float imag = csharp2cuda_ftz_fadd_rn(yx, xy);\n" +
            "    return make_float2(real, imag);\n" +
            "}";
        helpers.Add(new HelperDefinition("cuCmulf", cuCmulf, ComplexMulDependencies));

        const string cuCfmaf =
            "static __device__ __forceinline__ float2 csharp2cuda_ftz_cuCfmaf(float2 p, float2 q, float2 r)\n" +
            "{\n" +
            "    float pqReal = csharp2cuda_ftz_fmul_rn(p.x, q.x);\n" +
            "    float real = csharp2cuda_ftz_fadd_rn(pqReal, r.x);\n" +
            "    float pqImag = csharp2cuda_ftz_fmul_rn(q.x, p.y);\n" +
            "    float imag = csharp2cuda_ftz_fadd_rn(pqImag, r.y);\n" +
            "    float pyy = csharp2cuda_ftz_fmul_rn(p.y, q.y);\n" +
            "    real = csharp2cuda_ftz_fadd_rn(-pyy, real);\n" +
            "    float pxy = csharp2cuda_ftz_fmul_rn(p.x, q.y);\n" +
            "    imag = csharp2cuda_ftz_fadd_rn(pxy, imag);\n" +
            "    return make_float2(real, imag);\n" +
            "}";
        helpers.Add(new HelperDefinition("cuCfmaf", cuCfmaf, ComplexFmaDependencies));
    }

    private static void AddSinCosHelpers(ImmutableArray<HelperDefinition>.Builder helpers)
    {
        helpers.Add(new HelperDefinition("sincosf", BuildSinCosHelper($"{HelperPrefix}sincosf", "sincosf"), FlushOnlyHelpers));
        helpers.Add(new HelperDefinition("sincospif", BuildSinCosHelper($"{HelperPrefix}sincospif", "sincospif"), FlushOnlyHelpers));
        helpers.Add(new HelperDefinition("fast_sincosf", BuildSinCosHelper($"{HelperPrefix}fast_sincosf", "__sincosf"), FlushOnlyHelpers));
        helpers.Add(new HelperDefinition("fast_sincos2pif", BuildSinCosHelper($"{HelperPrefix}fast_sincos2pif", "__sincos2pif"), FlushOnlyHelpers));
    }

    private static void AddNormHelpers(ImmutableArray<HelperDefinition>.Builder helpers)
    {
        helpers.Add(new HelperDefinition(
            "normf",
            BuildNormHelper($"{HelperPrefix}normf", "csharp2cuda_ftz_double2float_rn(__dsqrt_rn(total))"),
            NormDependencies));
        helpers.Add(new HelperDefinition(
            "rnormf",
            BuildNormHelper($"{HelperPrefix}rnormf", "csharp2cuda_ftz_double2float_rn(__ddiv_rn(1.0, __dsqrt_rn(total)))"),
            NormDependencies));
    }

    private static void AddScalarHelper(
        ImmutableArray<HelperDefinition>.Builder helpers,
        string key,
        string source) =>
        helpers.Add(new HelperDefinition(key, source, NoHelpers));

    private static void AddRoundingPlans(Dictionary<string, CudaFloatFtzPlan> plans)
    {
        foreach (var mode in RoundingModes)
        {
            var suffix = mode.CudaSuffix;
            AddHelperPlan(plans, $"__fadd_{suffix}", $"fadd_{suffix}");
            AddHelperPlan(plans, $"__fsub_{suffix}", $"fsub_{suffix}");
            AddHelperPlan(plans, $"__fmul_{suffix}", $"fmul_{suffix}");
            AddHelperPlan(plans, $"__fdiv_{suffix}", $"fdiv_{suffix}");
            AddHelperPlan(plans, $"__frcp_{suffix}", $"frcp_{suffix}");
            AddHelperPlan(plans, $"__fsqrt_{suffix}", $"fsqrt_{suffix}");
            AddHelperPlan(plans, $"__fmaf_{suffix}", $"fmaf_{suffix}");
        }

        AddWrapPlan(plans, "__frsqrt_rn", CudaFloatFtzStrategy.WrapAllFloatInOut);
    }

    private static void AddConversionPlans(Dictionary<string, CudaFloatFtzPlan> plans)
    {
        foreach (var mode in RoundingModes)
        {
            var suffix = mode.CudaSuffix;
            AddHelperPlan(plans, $"__float2int_{suffix}", $"float2int_{suffix}");
            AddHelperPlan(plans, $"__float2uint_{suffix}", $"float2uint_{suffix}");
            AddHelperPlan(plans, $"__float2ll_{suffix}", $"float2ll_{suffix}");
            AddHelperPlan(plans, $"__float2ull_{suffix}", $"float2ull_{suffix}");
            AddHelperPlan(plans, $"__double2float_{suffix}", $"double2float_{suffix}");
        }
    }

    private static void AddExactPlans(Dictionary<string, CudaFloatFtzPlan> plans)
    {
        AddHelperPlan(plans, "fabsf", "fabsf");
        AddHelperPlan(plans, "fmaf", "fmaf_rn");
        AddHelperPlan(plans, "fmaxf", "fmaxf");
        AddHelperPlan(plans, "fminf", "fminf");
        AddHelperPlan(plans, "max", "fmaxf");
        AddHelperPlan(plans, "min", "fminf");
        AddHelperPlan(plans, "sqrtf", "fsqrt_rn");
        AddHelperPlan(plans, "ceilf", "ceilf");
        AddHelperPlan(plans, "floorf", "floorf");
        AddHelperPlan(plans, "__saturatef", "saturatef");
        AddHelperPlan(plans, "fdividef", "fdiv_rn");
    }

    private static void AddFloat2Plans(Dictionary<string, CudaFloatFtzPlan> plans)
    {
        foreach (var mode in RoundingModes)
        {
            var suffix = mode.CudaSuffix;
            AddHelperPlan(plans, $"__fadd2_{suffix}", $"fadd2_{suffix}");
            AddHelperPlan(plans, $"__fmul2_{suffix}", $"fmul2_{suffix}");
            AddHelperPlan(plans, $"__ffma2_{suffix}", $"ffma2_{suffix}");
        }
    }

    private static void AddComplexPlans(Dictionary<string, CudaFloatFtzPlan> plans)
    {
        AddHelperPlan(plans, "cuCaddf", "cuCaddf");
        AddHelperPlan(plans, "cuCsubf", "cuCsubf");
        AddHelperPlan(plans, "cuCmulf", "cuCmulf");
        AddHelperPlan(plans, "cuCdivf", "cuCdivf");
        AddHelperPlan(plans, "cuCfmaf", "cuCfmaf");
        AddHelperPlan(plans, "cuCabsf", "cuCabsf");
        AddHelperPlan(plans, "cuComplexDoubleToFloat", "cuComplexDoubleToFloat");
        AddHelperPlan(plans, "cuComplexFloatToDouble", "cuComplexFloatToDouble");
    }

    private static void AddMathPlans(Dictionary<string, CudaFloatFtzPlan> plans)
    {
        AddWrapPlans(plans, WrapAllFloatMathNames, CudaFloatFtzStrategy.WrapAllFloatInOut);
        AddWrapPlan(plans, "__powf", CudaFloatFtzStrategy.WrapAllFloatInOut);
        AddWrapPlan(plans, "__tanhf", CudaFloatFtzStrategy.WrapInputOnly);
        AddHelperPlan(plans, "sincosf", "sincosf");
        AddHelperPlan(plans, "sincospif", "sincospif");
        AddHelperPlan(plans, "__sincosf", "fast_sincosf");
        AddHelperPlan(plans, "__sincos2pif", "fast_sincos2pif");
    }

    private static void AddSpecialPlans(Dictionary<string, CudaFloatFtzPlan> plans)
    {
        AddWrapPlans(plans, WrapAllFloatSpecialNames, CudaFloatFtzStrategy.WrapAllFloatInOut);
        AddWrapPlans(plans, WrapFloatArgsOnlySpecialNames, CudaFloatFtzStrategy.WrapFloatArgsOnly);
        AddHelperPlan(plans, "normf", "normf");
        AddHelperPlan(plans, "rnormf", "rnormf");
    }

    private static void AddHelperPlan(Dictionary<string, CudaFloatFtzPlan> plans, string cudaName, string helperKey) =>
        plans.Add(
            cudaName,
            new CudaFloatFtzPlan(
                cudaName,
                CudaFloatFtzStrategy.HelperCall,
                $"{HelperPrefix}{helperKey}",
                [helperKey]));

    private static void AddWrapPlan(Dictionary<string, CudaFloatFtzPlan> plans, string cudaName, CudaFloatFtzStrategy strategy) =>
        plans.Add(
            cudaName,
            new CudaFloatFtzPlan(
                cudaName,
                strategy,
                cudaName,
                FlushOnlyHelpers));

    private static void AddWrapPlans(
        Dictionary<string, CudaFloatFtzPlan> plans,
        string[] cudaNames,
        CudaFloatFtzStrategy strategy)
    {
        foreach (var cudaName in cudaNames)
        {
            AddWrapPlan(plans, cudaName, strategy);
        }
    }

    private static string BuildFloatUnaryPtxHelper(string functionName, string ptxInstruction) =>
        $"static __device__ __forceinline__ float {functionName}(float x)\n" +
        "{\n" +
        "    float result;\n" +
        $"    asm(\"{ptxInstruction} %0, %1;\" : \"=f\"(result) : \"f\"(x));\n" +
        "    return result;\n" +
        "}";

    private static string BuildFloatBinaryPtxHelper(string functionName, string ptxInstruction) =>
        $"static __device__ __forceinline__ float {functionName}(float x, float y)\n" +
        "{\n" +
        "    float result;\n" +
        $"    asm(\"{ptxInstruction} %0, %1, %2;\" : \"=f\"(result) : \"f\"(x), \"f\"(y));\n" +
        "    return result;\n" +
        "}";

    private static string BuildFloatTernaryPtxHelper(string functionName, string ptxInstruction) =>
        $"static __device__ __forceinline__ float {functionName}(float x, float y, float z)\n" +
        "{\n" +
        "    float result;\n" +
        $"    asm(\"{ptxInstruction} %0, %1, %2, %3;\" : \"=f\"(result) : \"f\"(x), \"f\"(y), \"f\"(z));\n" +
        "    return result;\n" +
        "}";

    private static string BuildFloatToIntPtxHelper(
        string functionName,
        string returnType,
        string ptxInstruction,
        string outputConstraint) =>
        $"static __device__ __forceinline__ {returnType} {functionName}(float x)\n" +
        "{\n" +
        $"    {returnType} result;\n" +
        $"    asm(\"{ptxInstruction} %0, %1;\" : \"{outputConstraint}\"(result) : \"f\"(x));\n" +
        "    return result;\n" +
        "}";

    private static string BuildDoubleToFloatPtxHelper(string functionName, string ptxInstruction) =>
        $"static __device__ __forceinline__ float {functionName}(double x)\n" +
        "{\n" +
        "    float result;\n" +
        $"    asm(\"{ptxInstruction} %0, %1;\" : \"=f\"(result) : \"d\"(x));\n" +
        "    return result;\n" +
        "}";

    private static string BuildFloat2BinaryHelper(string functionName, string scalarHelperName) =>
        $"static __device__ __forceinline__ float2 {functionName}(float2 x, float2 y)\n" +
        "{\n" +
        $"    return make_float2({scalarHelperName}(x.x, y.x), {scalarHelperName}(x.y, y.y));\n" +
        "}";

    private static string BuildFloat2TernaryHelper(string functionName, string scalarHelperName) =>
        $"static __device__ __forceinline__ float2 {functionName}(float2 x, float2 y, float2 z)\n" +
        "{\n" +
        $"    return make_float2({scalarHelperName}(x.x, y.x, z.x), {scalarHelperName}(x.y, y.y, z.y));\n" +
        "}";

    private static string BuildSinCosHelper(string functionName, string cudaCallName) =>
        $"static __device__ __forceinline__ void {functionName}(float x, float* sptr, float* cptr)\n" +
        "{\n" +
        "    float s;\n" +
        "    float c;\n" +
        $"    {cudaCallName}({FlushHelperName}(x), &s, &c);\n" +
        $"    *sptr = {FlushHelperName}(s);\n" +
        $"    *cptr = {FlushHelperName}(c);\n" +
        "}";

    private static string BuildNormHelper(string functionName, string returnExpression) =>
        $"static __device__ __forceinline__ float {functionName}(int dim, const float* p)\n" +
        "{\n" +
        "    double sum = 0.0;\n" +
        "    bool infinite = false;\n" +
        "    for (int i = 0; i < dim; ++i)\n" +
        "    {\n" +
        "        float x = p[i];\n" +
        "        if (isinf(x))\n" +
        "        {\n" +
        "            infinite = true;\n" +
        "        }\n" +
        $"        double value = (double){FlushHelperName}(x);\n" +
        "        sum = __dadd_rn(sum, __dmul_rn(value, value));\n" +
        "    }\n" +
        "    double total = infinite ? __longlong_as_double(0x7ff0000000000000LL) : sum;\n" +
        $"    return {returnExpression};\n" +
        "}";
}
