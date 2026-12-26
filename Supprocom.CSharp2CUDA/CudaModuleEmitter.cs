using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.Emission;

namespace Supprocom.CSharp2CUDA;

internal sealed class CudaModuleEmitter(
    CudaEmissionPlan plan,
    CudaTranspilationOptions options)
{
    private readonly CudaSourcePathMapper sourceMapper = new(options.SourceRoot);
    private readonly Dictionary<CudaFunctionPlan, CudaFunctionSignature> signatures =
        new(ReferenceEqualityComparer.Instance);

    public CudaModuleEmission Emit()
    {
        var sections = new List<CudaModuleSection>();
        var structures = plan.Structs.Where(static structure => !structure.IsExternal).ToArray();
        var functions = plan.Functions.Where(static function => !function.IsExternal).ToArray();
        var prototypes = plan.Functions.Where(static function =>
            !function.IsExternal || function.EmitsDeclaration).ToArray();

        foreach (var constant in plan.ConstantArrays)
        {
            sections.Add(CreateMappedSection(
                EmitConstantArray(constant),
                constant.Declaration.GetLocation()));
        }
        AddRuntimeParameterSections(sections);
        if (structures.Length > 0)
        {
            sections.Add(CudaModuleSection.Raw(
                EmitStructForwardDeclarations(structures)));
        }
        foreach (var structure in structures)
        {
            sections.Add(CreateMappedSection(
                EmitStruct(structure),
                structure.Syntax.GetLocation()));
        }
        foreach (var variable in plan.DeviceVariables)
        {
            sections.Add(CreateMappedSection(
                EmitDeviceVariable(variable),
                variable.Declaration.GetLocation()));
        }
        foreach (var function in prototypes)
            sections.Add(EmitFunctionPrototype(function));
        EmitFunctions(sections, functions);

        // Lowering the bodies records which helpers they use, so the helpers are chosen last and placed first.
        AddHelpersAndHeaders(sections, functions, structures);

        var source = JoinSections(sections);
        var sourceMap = CombineSourceMaps(sections);
        var entryPoints = plan.Functions
            .Where(static function => function.Kind == CudaFunctionKind.Global)
            .Select(function => new CudaEntryPoint(
                GetManagedName(function),
                function.EmittedName))
            .ToImmutableArray();
        var manifest = CreateManifest(structures, prototypes);
        return new CudaModuleEmission(source, entryPoints, sourceMap, manifest);
    }

    private void AddHelpersAndHeaders(
        List<CudaModuleSection> sections,
        CudaFunctionPlan[] functions,
        CudaStructPlan[] structures)
    {
        var helpers = new List<CudaModuleSection>();
        if (functions.Length > 0)
        {
            if (options.RequireExactMathOptions)
                helpers.Add(CudaModuleSection.Raw(NormalizeNewLines(FloatingPointConfigurationGuard)));
            helpers.Add(CudaModuleSection.Raw(NormalizeNewLines(IntegerSemantics)));
        }
        AddMathHelpers(helpers);
        if (plan.UsesTupleTypes)
            helpers.Add(CudaModuleSection.Raw(NormalizeNewLines(TupleTypes)));
        // A local array names its view type without formatting an array or span type.
        if (plan.UsesArrayViews || sections.Exists(static section => section.Source.Contains("array_view<", StringComparison.Ordinal)))
            helpers.Add(CudaModuleSection.Raw(NormalizeNewLines(ArrayViewTypes)));
        if (plan.UsesInlineArrayIndex)
            helpers.Add(CudaModuleSection.Raw(NormalizeNewLines(InlineArrayIndex)));
        if (plan.UsesArrayRows)
            helpers.Add(CudaModuleSection.Raw(NormalizeNewLines(ArrayRowHelper)));
        if (structures.Any(EmitsOffsetAssertions))
            helpers.Add(CudaModuleSection.Raw(NormalizeNewLines(OffsetOfMacro)));
        if (plan.UsesVolatileMappedMemory)
            helpers.Add(CudaModuleSection.Raw(NormalizeNewLines(VolatileMappedMemoryIntrinsics)));
        if (plan.UsesGlobalTimer)
            helpers.Add(CudaModuleSection.Raw(NormalizeNewLines(GlobalTimerIntrinsic)));
        sections.InsertRange(0, helpers);
        AddConditionalHeaders(sections);
    }

    private void AddConditionalHeaders(List<CudaModuleSection> sections)
    {
        var headers = new List<CudaModuleSection>();
        if (plan.UsesHalfHeader)
            headers.Add(CudaModuleSection.Raw("#include <cuda_fp16.h>"));
        if (plan.UsesBFloat16Header)
            headers.Add(CudaModuleSection.Raw("#include <cuda_bf16.h>"));
        if (plan.UsesCudaAtomicHeader)
            headers.Add(CudaModuleSection.Raw("#include <cuda/atomic>"));
        if (plan.UsesTileHeader)
            headers.Add(CudaModuleSection.Raw("#include \"cuda_tile.h\""));
        foreach (var header in plan.SystemHeaders)
            headers.Add(CudaModuleSection.Raw($"#include {header}"));
        if (headers.Count > 0)
            sections.InsertRange(0, headers);
    }

    private void AddMathHelpers(List<CudaModuleSection> helpers)
    {
        // A helper comes after the helpers it calls.
        foreach (var (name, source) in new[]
        {
            ("is_negative", IsNegativeHelpers), ("is_normal", IsNormalHelpers), ("scale_b", ScaleBHelpers),
            ("ieee_remainder", IeeeRemainderHelpers), ("ilogb", ILogBHelpers)
        })
        {
            if (plan.UsesDotNetHelper(name))
                helpers.Add(CudaModuleSection.Raw(NormalizeNewLines(source)));
        }
    }

    private void AddRuntimeParameterSections(List<CudaModuleSection> sections)
    {
        foreach (var parameter in plan.Parameters)
        {
            if (parameter.IsArray)
            {
                sections.Add(CreateMappedSection(
                    parameter.Mode == CudaParameterMode.Baked
                        ? EmitConstantArrayText(
                            parameter.ElementCType!,
                            parameter.CudaName,
                            parameter.ArrayLength,
                            parameter.BakedLiteral!,
                            parameter.Memory)
                        : $"__device__ __constant__ const {parameter.ElementCType}* {parameter.CudaName};" +
                          options.NewLine +
                          $"__device__ __constant__ int {parameter.LengthName};",
                    parameter.Declaration.GetLocation()));
            }
            else if (parameter.Mode == CudaParameterMode.Runtime)
            {
                sections.Add(CreateMappedSection(
                    $"__device__ __constant__ {parameter.CudaType} {parameter.CudaName};",
                    parameter.Declaration.GetLocation()));
            }
        }
    }

    private (ImmutableArray<CudaManifestKernel> Kernels,
        ImmutableArray<CudaManifestFunction> DeviceFunctions) CreateFunctionManifest(
        CudaFunctionPlan[] prototypes)
    {
        var kernels = plan.Functions
            .Where(static function => function.Kind == CudaFunctionKind.Global)
            .Select(function => new CudaManifestKernel(
                function.EmittedName,
                GetManagedName(function),
                GetSignature(function).Parameters))
            .ToImmutableArray();

        // Every non-kernel function in the plan. Those in the prototype list were emitted as
        // text; the remaining externals emit nothing but are dependencies of the module.
        var emittedPrototypes = new HashSet<CudaFunctionPlan>(
            prototypes,
            ReferenceEqualityComparer.Instance);
        var deviceFunctions = plan.Functions
            .Where(static function => function.Kind != CudaFunctionKind.Global)
            .Select(function =>
            {
                if (function.IsExternal && !emittedPrototypes.Contains(function))
                {
                    return new CudaManifestFunction(
                        function.EmittedName,
                        GetManagedName(function),
                        null,
                        [],
                        CudaManifestFunctionKind.External);
                }

                var signature = GetSignature(function);
                return new CudaManifestFunction(
                    function.EmittedName,
                    GetManagedName(function),
                    signature.ReturnType,
                    signature.Parameters,
                    function.IsExternal
                        ? CudaManifestFunctionKind.ExternalDeclaration
                        : CudaManifestFunctionKind.Defined);
            })
            .ToImmutableArray();

        return (kernels, deviceFunctions);
    }

    private ImmutableArray<CudaManifestStruct> CreateStructManifest(
        CudaStructPlan[] structures)
    {
        var manifestStructs = ImmutableArray.CreateBuilder<CudaManifestStruct>();
        foreach (var structure in structures)
        {
            if (structure.Layout is { } layout)
            {
                manifestStructs.Add(new CudaManifestStruct(
                    structure.EmittedName,
                    GetManagedName(structure),
                    layout.Size,
                    layout.Alignment,
                    layout.Fields
                        .Select(field => new CudaManifestField(
                            plan.GetIdentifier(field.Member.Symbol),
                            plan.FormatType(field.Member.ElementType, false, field.Member.TypeLocation),
                            field.Offset,
                            field.Member.InlineArrayLength))
                        .ToImmutableArray()));
                continue;
            }

            // No layout was computed for this structure, so no size, alignment or offsets exist.
            var members = ImmutableArray.CreateBuilder<CudaManifestField>();
            foreach (ref readonly var field in CollectionsMarshal.AsSpan(structure.Fields))
            {
                members.Add(new CudaManifestField(
                    plan.GetIdentifier(field.Symbol),
                    FormatFieldType(field),
                    null,
                    field.InlineArrayLength));
            }
            foreach (ref readonly var property in CollectionsMarshal.AsSpan(structure.Properties))
            {
                members.Add(new CudaManifestField(
                    plan.GetIdentifier(property.Symbol),
                    FormatPropertyType(property),
                    null,
                    0));
            }
            manifestStructs.Add(new CudaManifestStruct(
                structure.EmittedName,
                GetManagedName(structure),
                null,
                null,
                members.ToImmutable()));
        }

        return manifestStructs.ToImmutable();
    }

    private CudaModuleManifest CreateManifest(
        CudaStructPlan[] structures,
        CudaFunctionPlan[] prototypes)
    {
        var (kernels, deviceFunctions) = CreateFunctionManifest(prototypes);
        var constantArrays = plan.ConstantArrays
            .Select(static constant => new CudaManifestConstantArray(
                constant.EmittedName,
                constant.ElementCType,
                constant.Values.Length,
                constant.Memory))
            .ToImmutableArray();

        var manifestStructs = CreateStructManifest(structures);

        var parameters = plan.Parameters
            .Select(static parameter => new CudaManifestSpecialization(
                parameter.ManagedName,
                parameter.CudaName,
                parameter.CudaType,
                parameter.Mode,
                parameter.BakedLiteral,
                parameter.IsArray && parameter.Mode == CudaParameterMode.Baked
                    ? parameter.ArrayLength
                    : null,
                parameter.Memory))
            .ToImmutableArray();

        return new CudaModuleManifest(
            kernels,
            deviceFunctions,
            constantArrays,
            manifestStructs,
            parameters);
    }

    private static string GetManagedName(CudaFunctionPlan function) =>
        function.Symbol.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat);

    private string EmitConstantArray(CudaConstantArrayPlan constant) =>
        EmitConstantArrayText(
            constant.ElementCType,
            constant.EmittedName,
            constant.Values.Length,
            CudaEmissionPlan.FormatConstantList(constant.Values, constant.ElementType),
            constant.Memory);

    private string EmitConstantArrayText(string elementType, string name, int length, string list, CudaMemory memory)
    {
        using var output = CreateWriter();
        output.Write(memory == CudaMemory.Global ? "__device__ const " : "__device__ __constant__ ");
        output.Write(elementType);
        output.Write(' ');
        output.Write(name);
        output.Write('[');
        output.Write(length.ToString(CultureInfo.InvariantCulture));
        output.Write("] = ");
        output.Write(list);
        output.Write(';');
        return output.ToString();
    }

    private string EmitStructForwardDeclarations(IEnumerable<CudaStructPlan> structures)
    {
        using var output = CreateWriter();
        var first = true;
        foreach (var structure in structures)
        {
            if (!first)
                output.WriteLine();
            output.Write(CudaEmissionPlan.IsUnionStruct(structure) ? "union " : "struct ");
            output.Write(structure.EmittedName);
            output.Write(';');
            first = false;
        }
        return output.ToString();
    }

    private string EmitStruct(CudaStructPlan structure)
    {
        using var output = CreateWriter();
        if (structure.Layout is { Pack: not 8 } packedLayout)
        {
            output.Write("#pragma pack(push, ");
            output.Write(packedLayout.Pack.ToString(CultureInfo.InvariantCulture));
            output.WriteLine(")");
        }
        output.Write(CudaEmissionPlan.IsUnionStruct(structure) ? "union " : "struct ");
        if (plan.TryGetFunctionsStructAlign(structure, out var cudaAlign))
        {
            output.Write("__align__(");
            output.Write(cudaAlign.ToString(CultureInfo.InvariantCulture));
            output.Write(") ");
        }
        else if (structure.Layout is { IsExplicit: true } explicitLayout)
        {
            output.Write("alignas(");
            output.Write(explicitLayout.Alignment.ToString(CultureInfo.InvariantCulture));
            output.Write(") ");
        }
        output.Write(structure.EmittedName);
        output.WriteLine();
        output.WriteLine("{");
        EmitStructMembers(output, structure);
        output.Write("};");
        if (structure.Layout is { Pack: not 8 })
        {
            output.WriteLine();
            output.Write("#pragma pack(pop)");
        }
        if (structure.Layout is { } layout &&
            (plan.HasInlineArrayLayout(structure) || plan.RequiresAbiLayout(structure)))
        {
            EmitStructLayoutAssertions(output, structure, layout);
        }
        return output.ToString();
    }

    private string FormatPropertyType(CudaPropertyPlan property) =>
        plan.FormatType(
            property.Symbol.Type,
            false,
            property.TypeSyntax.GetLocation());

    private static string GetManagedName(CudaStructPlan structure) =>
        structure.Symbol.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat);

    private string FormatFieldType(CudaFieldPlan field) =>
        plan.FormatType(
            field.ElementType,
            false,
            field.Declaration.Declaration.Type.GetLocation());

    private void EmitStructMembers(TextWriter output, CudaStructPlan structure)
    {
        if (structure.Layout is { IsExplicit: true } rawLayout && !CudaEmissionPlan.IsUnionStruct(structure))
        {
            output.Write("    unsigned char csharp2cuda_storage[");
            output.Write(rawLayout.Size.ToString(CultureInfo.InvariantCulture));
            output.WriteLine("];");
        }
        else
        {
            foreach (var member in structure.StorageMembers)
            {
                output.Write("    ");
                if (plan.HasNoUniqueAddress(member.Symbol))
                    output.Write("[[no_unique_address]] ");
                output.Write(plan.FormatType(member.ElementType, false, member.TypeLocation));
                output.Write(' ');
                output.Write(plan.GetIdentifier(member.Symbol));
                if (member.InlineArrayLength > 0)
                {
                    output.Write('[');
                    output.Write(member.InlineArrayLength.ToString(CultureInfo.InvariantCulture));
                    output.Write(']');
                }
                output.WriteLine(";");
            }
        }
    }

    private bool EmitsOffsetAssertions(CudaStructPlan structure) =>
        structure.Layout is { IsExplicit: false, Fields.Length: > 0 } &&
        (plan.HasInlineArrayLayout(structure) || plan.RequiresAbiLayout(structure));

    private void EmitStructLayoutAssertions(
        TextWriter output,
        CudaStructPlan structure,
        CudaStructLayout layout)
    {
        output.WriteLine();
        output.Write("static_assert(sizeof(");
        output.Write(structure.EmittedName);
        output.Write(") == ");
        output.Write(layout.Size.ToString(CultureInfo.InvariantCulture));
        output.WriteLine(", \"CUDA structure size mismatch\");");
        output.Write("static_assert(alignof(");
        output.Write(structure.EmittedName);
        output.Write(") == ");
        output.Write(layout.Alignment.ToString(CultureInfo.InvariantCulture));
        output.WriteLine(", \"CUDA structure alignment mismatch\");");
        foreach (var field in layout.Fields)
        {
            if (!layout.IsExplicit)
            {
                output.Write("static_assert(CSHARP2CUDA_OFFSETOF(");
                output.Write(structure.EmittedName);
                output.Write(", ");
                output.Write(plan.GetIdentifier(field.Member.Symbol));
                output.Write(") == ");
                output.Write(field.Offset.ToString(CultureInfo.InvariantCulture));
                output.WriteLine(", \"CUDA structure field offset mismatch\");");
            }
        }
    }

    private CudaModuleSection EmitFunctionPrototype(CudaFunctionPlan function)
    {
        using var output = CreateWriter();
        EmitFunctionHeader(output, function);
        output.Write(';');
        return CreateMappedSection(output.ToString(), function.Syntax.GetLocation());
    }

    private void EmitFunctions(List<CudaModuleSection> sections, CudaFunctionPlan[] functions)
    {
        if (functions.Length == 0)
            return;
        if (functions.Length < 4)
        {
            foreach (var function in functions)
                sections.Add(EmitFunction(function));
            return;
        }

        // Emit headers sequentially (touches plan and signature cache), then emit bodies in parallel.
        var headers = new CudaModuleSection[functions.Length];
        for (var index = 0; index < functions.Length; index++)
            headers[index] = EmitFunctionHeaderSection(functions[index]);

        var bodies = new CudaBodyEmission[functions.Length];
        Parallel.For(0, functions.Length, index =>
            bodies[index] = TranslateBody(functions[index]));

        for (var index = 0; index < functions.Length; index++)
            sections.Add(CombineFunctionSection(headers[index], bodies[index]));
    }

    private CudaModuleSection EmitFunction(CudaFunctionPlan function) =>
        CombineFunctionSection(EmitFunctionHeaderSection(function), TranslateBody(function));

    private CudaModuleSection EmitFunctionHeaderSection(CudaFunctionPlan function)
    {
        using var output = CreateWriter();
        EmitFunctionHeader(output, function);
        output.WriteLine();
        return CreateMappedSection(
            output.ToString(),
            function.Syntax.GetLocation());
    }

    private static CudaModuleSection CombineFunctionSection(
        CudaModuleSection header,
        CudaBodyEmission body)
    {
        var sourceMap = ImmutableArray.CreateBuilder<CudaSourceMapEntry>(
            header.SourceMap.Length + body.SourceMap.Length);
        sourceMap.AddRange(header.SourceMap);
        var bodyLineOffset = CountLinesBeforeNextText(header.Source);
        foreach (var entry in body.SourceMap)
        {
            sourceMap.Add(entry with
            {
                GeneratedLine = entry.GeneratedLine + bodyLineOffset
            });
        }
        return new CudaModuleSection(
            header.Source + body.Source,
            sourceMap.ToImmutable());
    }

    private string JoinSections(List<CudaModuleSection> sections)
    {
        if (sections.Count == 0)
            return string.Empty;
        var separator = options.NewLine + options.NewLine;
        var totalLength = separator.Length * (sections.Count - 1);
        foreach (ref readonly var section in CollectionsMarshal.AsSpan(sections))
            totalLength += section.Source.Length;
        var builder = new StringBuilder(totalLength);
        for (var index = 0; index < sections.Count; index++)
        {
            if (index > 0)
                builder.Append(separator);
            builder.Append(sections[index].Source);
        }
        return builder.ToString();
    }

    private static string EmitDeviceVariable(CudaDeviceVariablePlan variable)
    {
        var qualifier = variable.Kind switch
        {
            CudaDeviceVariableKind.Device => "__device__",
            CudaDeviceVariableKind.Managed => "__device__ __managed__",
            CudaDeviceVariableKind.TileMemory => "__tile__",
            _ => "__constant__"
        };
        var suffix = variable.IsArray
            ? $"[{variable.ArrayLength.ToString(CultureInfo.InvariantCulture)}]"
            : string.Empty;
        var initializer = variable.InitializerLiteral is { } literal
            ? $" = {literal}"
            : string.Empty;
        return $"{qualifier} {variable.CudaType} {variable.EmittedName}{suffix}{initializer};";
    }

    private void EmitFunctionHeader(TextWriter output, CudaFunctionPlan function)
    {
        EmitFunctionPragmas(output, function);
        EmitTemplateParameterList(output, function);
        EmitFunctionKindQualifiers(output, function);

        var signature = GetSignature(function);
        output.Write(signature.ReturnType);
        output.Write(' ');
        EmitKernelLaunchQualifiers(output, function);
        output.Write(function.EmittedName);
        output.Write('(');
        var parameterOffset = function.HasInstance ? 1 : 0;
        for (var index = 0; index < signature.Parameters.Length; index++)
        {
            WriteParameterStart(output, signature.Multiline, index > 0);
            var parameterIndex = index - parameterOffset;
            var parameter = parameterIndex >= 0
                ? plan.GetNonTemplateParameter(function, parameterIndex)
                : null;
            var isGridConstant = parameter is not null && plan.IsGridConstantParameter(function, parameter);
            var isPointer = parameter?.Type is IPointerTypeSymbol;
            if (isGridConstant && !isPointer)
                output.Write("const __grid_constant__ ");
            output.Write(signature.Parameters[index].CudaType);
            if (isGridConstant && isPointer)
                output.Write(" const __grid_constant__");
            if (isPointer &&
                plan.HasAttribute(parameter!, CudaEmissionPlan.RestrictAttributeName))
            {
                output.Write(" __restrict__");
            }
            output.Write(' ');
            output.Write(signature.Parameters[index].Name);
        }
        output.Write(')');
    }

    private static void EmitFunctionKindQualifiers(TextWriter output, CudaFunctionPlan function)
    {
        if (function.Kind == CudaFunctionKind.Device)
        {
            EmitCutileHints(output, function);
            output.Write(function.IsTile ? "__tile__ " : "__device__ ");
            if (function.Inlining is { } inlining)
            {
                output.Write(inlining switch
                {
                    CudaInlining.Always => "__forceinline__ ",
                    CudaInlining.Hint => "__inline_hint__ ",
                    _ => "__noinline__ "
                });
            }
            if (function.IsNvPure)
                output.Write("__nv_pure__ ");
            return;
        }
        if (function.ExternC)
        {
            output.Write("extern \"C\"");
            if (function.CutileHints.IsEmpty)
                output.Write(' ');
            else
                output.WriteLine();
        }
        EmitCutileHints(output, function);
        output.Write(function.IsTile ? "__tile_global__ " : "__global__ ");
    }

    private static void EmitCutileHints(TextWriter output, CudaFunctionPlan function)
    {
        for (var index = 0; index < function.CutileHints.Length; index++)
        {
            var hint = function.CutileHints[index];
            output.Write("[[cutile::hint(");
            output.Write(hint.Arch.ToString(CultureInfo.InvariantCulture));
            if (hint.NumCtaInCga != 0)
                output.Write($", num_cta_in_cga={hint.NumCtaInCga.ToString(CultureInfo.InvariantCulture)}");
            if (hint.Occupancy != 0)
                output.Write($", occupancy={hint.Occupancy.ToString(CultureInfo.InvariantCulture)}");
            if (hint.NumWorkerWarpsPerCta != 0)
                output.Write($", num_worker_warps_per_cta={hint.NumWorkerWarpsPerCta.ToString(CultureInfo.InvariantCulture)}");
            if (hint.Latency != 0)
                output.Write($", latency={hint.Latency.ToString(CultureInfo.InvariantCulture)}");
            if (hint.HasAllowTma)
                output.Write(hint.AllowTma ? ", allow_tma=true" : ", allow_tma=false");
            output.WriteLine(")]]");
        }
    }

    private void EmitTemplateParameterList(TextWriter output, CudaFunctionPlan function)
    {
        var ordinals = plan.GetTemplateParameterOrdinals(function);
        if (ordinals.IsEmpty)
            return;
        output.Write("template<");
        for (var index = 0; index < ordinals.Length; index++)
        {
            if (index > 0)
                output.Write(", ");
            var parameter = function.Symbol.Parameters[ordinals[index]];
            output.Write(plan.FormatType(
                parameter.Type,
                false,
                function.Syntax.ParameterList.Parameters[parameter.Ordinal].Type?.GetLocation() ??
                    function.Syntax.Identifier.GetLocation()));
            output.Write(' ');
            output.Write(plan.GetIdentifier(parameter));
        }
        output.WriteLine(">");
    }

    private static void EmitFunctionPragmas(TextWriter output, CudaFunctionPlan function)
    {
        if (function.NvAbi is { } nvAbi)
        {
            output.Write("#pragma nv_abi");
            if (nvAbi.PreserveData is { } preserveData)
                output.Write($" preserve_n_data({preserveData.ToString(CultureInfo.InvariantCulture)})");
            if (nvAbi.PreserveControl is { } preserveControl)
                output.Write($" preserve_n_control({preserveControl.ToString(CultureInfo.InvariantCulture)})");
            output.WriteLine();
        }
        if (function.IsMmaThroughput)
            output.WriteLine("#pragma nv_mma_throughput");
    }

    private static void EmitKernelLaunchQualifiers(TextWriter output, CudaFunctionPlan function)
    {
        if (!function.LaunchBounds.IsEmpty)
        {
            output.Write("__launch_bounds__(");
            output.Write(string.Join(", ", function.LaunchBounds.Select(static value => value.ToString(CultureInfo.InvariantCulture))));
            output.Write(") ");
        }
        else if (function.MaxRegisters is { } registers)
        {
            output.Write($"__maxnreg__({registers.ToString(CultureInfo.InvariantCulture)}) ");
        }
        if (function.ClusterDims is { } dims)
        {
            output.Write(dims.IsEmpty
                ? "__cluster_dims__() "
                : $"__cluster_dims__({dims.X.ToString(CultureInfo.InvariantCulture)}, {dims.Y.ToString(CultureInfo.InvariantCulture)}, {dims.Z.ToString(CultureInfo.InvariantCulture)}) ");
        }
    }

    // The single place that formats a function's return type and parameters. The prototype, the
    // definition header and the manifest all read this, so they cannot disagree.
    private CudaFunctionSignature GetSignature(CudaFunctionPlan function)
    {
        if (signatures.TryGetValue(function, out var cached))
            return cached;

        var returnType = plan.FormatType(
            function.IsConstructor
                ? function.Symbol.ContainingType
                : function.Symbol.ReturnType,
            false,
            function.Syntax.ReturnType?.GetLocation() ??
                function.Syntax.Identifier.GetLocation());
        if (!function.IsConstructor &&
            (function.Symbol.ReturnsByRef || function.Symbol.ReturnsByRefReadonly))
        {
            returnType = (function.Symbol.ReturnsByRefReadonly ? "const " : string.Empty) +
                returnType + "*";
        }

        var syntaxParameters = function.Syntax.ParameterList;
        var parameterText = syntaxParameters.SyntaxTree is { } tree
            ? tree.GetText().ToString(syntaxParameters.Span)
            : syntaxParameters.ToString();
        var multiline = parameterText.Contains('\n', StringComparison.Ordinal) ||
            parameterText.Contains('\r', StringComparison.Ordinal);

        var parameters = ImmutableArray.CreateBuilder<CudaManifestParameter>();
        AddSignatureParameters(function, syntaxParameters, parameters);
        var signature = new CudaFunctionSignature(returnType, parameters.ToImmutable(), multiline);
        signatures.Add(function, signature);
        return signature;
    }

    private void AddSignatureParameters(
        CudaFunctionPlan function,
        Microsoft.CodeAnalysis.CSharp.Syntax.ParameterListSyntax syntaxParameters,
        ImmutableArray<CudaManifestParameter>.Builder parameters)
    {
        if (function.HasInstance)
        {
            var instanceType = (function.IsReadOnlyInstance ? "const " : string.Empty) +
                plan.FormatType(
                    function.Symbol.ContainingType,
                    false,
                    function.Syntax.Identifier.GetLocation()) + "*";
            parameters.Add(new CudaManifestParameter(instanceType, "csharp2cuda_this"));
        }
        var templateOrdinals = plan.GetTemplateParameterOrdinals(function);
        for (var index = 0; index < syntaxParameters.Parameters.Count; index++)
        {
            if (templateOrdinals.Contains(index))
                continue;
            parameters.Add(new CudaManifestParameter(
                plan.FormatParameterType(function, index),
                plan.GetIdentifier(function.Symbol.Parameters[index])));
        }
        foreach (var capture in function.Captures)
        {
            var captureType = (capture.ByReference && capture.IsReadOnly ? "const " : string.Empty) +
                plan.FormatType(
                    capture.Type,
                    plan.IsArrayViewType(capture.Type) && !capture.IsWritableView,
                    capture.Symbol.Locations.FirstOrDefault() ?? function.Syntax.GetLocation()) +
                (capture.ByReference ? "*" : string.Empty);
            parameters.Add(new CudaManifestParameter(captureType, capture.EmittedName));
        }
    }

    private static void WriteParameterStart(TextWriter output, bool multiline, bool hasPrevious)
    {
        if (hasPrevious)
            output.Write(',');
        if (multiline)
        {
            output.WriteLine();
            output.Write("    ");
        }
        else if (hasPrevious)
        {
            output.Write(' ');
        }
    }

    private CudaBodyEmission TranslateBody(CudaFunctionPlan function)
    {
        if (function.Body is null)
            return new CudaBodyEmission(string.Empty, []);
        return new CudaCppBodyEmitter(
            options.NewLine,
            sourceMapper,
            options.EmitLineDirectives).Emit(function.Body);
    }

    private CudaModuleSection CreateMappedSection(string source, Location location)
    {
        var mapped = sourceMapper.Map(location);
        if (mapped is null)
            return CudaModuleSection.Raw(source);

        var generatedLine = 1;
        if (options.EmitLineDirectives)
        {
            source = $"#line {mapped.SourceLine.ToString(CultureInfo.InvariantCulture)} \"{CudaSourcePathMapper.EscapeDirectivePath(mapped.SourcePath)}\"{options.NewLine}{source}";
            generatedLine++;
        }

        return new CudaModuleSection(
            source,
            [new CudaSourceMapEntry(mapped.SourcePath, mapped.SourceLine, generatedLine)]);
    }

    private static ImmutableArray<CudaSourceMapEntry> CombineSourceMaps(
        List<CudaModuleSection> sections)
    {
        var result = ImmutableArray.CreateBuilder<CudaSourceMapEntry>();
        var sectionStartLine = 1;
        for (var index = 0; index < sections.Count; index++)
        {
            var section = sections[index];
            foreach (var entry in section.SourceMap)
            {
                result.Add(entry with
                {
                    GeneratedLine = entry.GeneratedLine + sectionStartLine - 1
                });
            }
            if (index + 1 < sections.Count)
                sectionStartLine += CountNewLines(section.Source) + 2;
        }
        return result.ToImmutable();
    }

    private static int CountLinesBeforeNextText(string text) => CountNewLines(text);

    private static int CountNewLines(string text) => text.AsSpan().Count('\n');

    private StringWriter CreateWriter() => new() { NewLine = options.NewLine };

    private string NormalizeNewLines(string text) =>
        text.Replace("\r\n", "\n", StringComparison.Ordinal)
            .Replace('\r', '\n')
            .Replace("\n", options.NewLine, StringComparison.Ordinal);

    private const string ArrayRowHelper = """
        template<typename T, int N>
        static __device__ __forceinline__ bool csharp2cuda_points_into(const void* address, const T (&row)[N])
        {
            return (unsigned long long)address >= (unsigned long long)row &&
                (unsigned long long)address < (unsigned long long)(row + N);
        }
        """;

    private const string OffsetOfMacro = """
        #ifndef CSHARP2CUDA_OFFSETOF
        #if defined(__CUDACC_RTC__)
        #define CSHARP2CUDA_OFFSETOF(type, member) __INTADDR__(&(((type*)0)->member))
        #else
        #include <cstddef>
        #define CSHARP2CUDA_OFFSETOF(type, member) offsetof(type, member)
        #endif
        #endif
        """;

    private const string VolatileMappedMemoryIntrinsics = """
        #ifndef CSHARP2CUDA_VOLATILE_MAPPED_MEMORY_0_1
        #define CSHARP2CUDA_VOLATILE_MAPPED_MEMORY_0_1
        static __device__ __forceinline__ int csharp2cuda_volatile_load_i32(
            const int* address)
        {
            return *((const volatile int*)address);
        }

        static __device__ __forceinline__ unsigned long long csharp2cuda_volatile_load_u64(
            const unsigned long long* address)
        {
            return *((const volatile unsigned long long*)address);
        }

        static __device__ __forceinline__ int csharp2cuda_volatile_load_i32_bytes(
            const unsigned char* address,
            unsigned long long byte_offset)
        {
            return *((const volatile int*)(address + byte_offset));
        }

        static __device__ __forceinline__ unsigned long long csharp2cuda_volatile_load_u64_bytes(
            const unsigned char* address,
            unsigned long long byte_offset)
        {
            return *((const volatile unsigned long long*)(address + byte_offset));
        }

        static __device__ __forceinline__ void csharp2cuda_volatile_store_i32(
            int* address,
            int value)
        {
            *((volatile int*)address) = value;
        }

        static __device__ __forceinline__ void csharp2cuda_volatile_store_u64(
            unsigned long long* address,
            unsigned long long value)
        {
            *((volatile unsigned long long*)address) = value;
        }

        static __device__ __forceinline__ void csharp2cuda_volatile_store_i32_bytes(
            unsigned char* address,
            unsigned long long byte_offset,
            int value)
        {
            *((volatile int*)(address + byte_offset)) = value;
        }

        static __device__ __forceinline__ void csharp2cuda_volatile_store_u64_bytes(
            unsigned char* address,
            unsigned long long byte_offset,
            unsigned long long value)
        {
            *((volatile unsigned long long*)(address + byte_offset)) = value;
        }
        #endif
        """;

    private const string InlineArrayIndex = """
        #ifndef CSHARP2CUDA_INLINE_ARRAY_INDEX_0_3_3
        #define CSHARP2CUDA_INLINE_ARRAY_INDEX_0_3_3
        static __device__ __forceinline__ int csharp2cuda_inline_index(int index, int length)
        {
            if ((unsigned int)index >= (unsigned int)length)
                asm volatile("trap;");
            return index;
        }
        #endif
        """;

    private const string ArrayViewTypes = """
        #ifndef CSHARP2CUDA_ARRAY_VIEWS_0_3
        #define CSHARP2CUDA_ARRAY_VIEWS_0_3
        template <typename T>
        struct csharp2cuda_readonly_array_view
        {
            const T* data;
            int length;
            bool is_null;

            __device__ csharp2cuda_readonly_array_view()
                : data(nullptr), length(0), is_null(false)
            {
            }

            __device__ csharp2cuda_readonly_array_view(const T* address, int count)
                : data(address), length(count), is_null(false)
            {
                if (count < 0 || (address == nullptr && count != 0))
                    asm volatile("trap;");
            }

            __device__ csharp2cuda_readonly_array_view(
                const T* address,
                int count,
                bool null_state)
                : data(address), length(count), is_null(null_state)
            {
                if (count < 0) asm volatile("trap;");
            }

            __device__ int get_length() const
            {
                if (is_null) asm volatile("trap;");
                return length;
            }

            __device__ bool is_empty() const
            {
                return get_length() == 0;
            }

            __device__ csharp2cuda_readonly_array_view<T> as_span() const
            {
                return is_null
                    ? csharp2cuda_readonly_array_view<T>(nullptr, 0, false)
                    : csharp2cuda_readonly_array_view<T>(data, length, false);
            }

            __device__ const T& operator[](int index) const
            {
                if (is_null || (unsigned int)index >= (unsigned int)length)
                    asm volatile("trap;");
                return data[index];
            }

            __device__ csharp2cuda_readonly_array_view<T> slice(int start) const
            {
                if (is_null || (unsigned int)start > (unsigned int)length)
                    asm volatile("trap;");
                return csharp2cuda_readonly_array_view<T>(
                    data == nullptr ? nullptr : data + start,
                    length - start);
            }

            __device__ csharp2cuda_readonly_array_view<T> slice(int start, int count) const
            {
                if (is_null ||
                    (unsigned int)start > (unsigned int)length ||
                    (unsigned int)count > (unsigned int)(length - start))
                    asm volatile("trap;");
                return csharp2cuda_readonly_array_view<T>(
                    data == nullptr ? nullptr : data + start,
                    count);
            }

            template <typename TDestination>
            __device__ void copy_to(TDestination destination) const
            {
                if (!try_copy_to(destination)) asm volatile("trap;");
            }

            template <typename TDestination>
            __device__ bool try_copy_to(TDestination destination) const
            {
                if (is_null || destination.is_null) asm volatile("trap;");
                if (destination.length < length)
                    return false;
                unsigned long long source_address = (unsigned long long)data;
                unsigned long long destination_address =
                    (unsigned long long)destination.data;
                unsigned long long byte_length =
                    (unsigned long long)length * (unsigned long long)sizeof(T);
                if (destination_address > source_address &&
                    destination_address < source_address + byte_length)
                {
                    for (int index = length; index-- > 0;)
                        destination.data[index] = data[index];
                }
                else
                {
                    for (int index = 0; index < length; index++)
                        destination.data[index] = data[index];
                }
                return true;
            }
        };

        template <typename T>
        struct csharp2cuda_array_view
        {
            T* data;
            int length;
            bool is_null;

            __device__ csharp2cuda_array_view()
                : data(nullptr), length(0), is_null(false)
            {
            }

            __device__ csharp2cuda_array_view(T* address, int count)
                : data(address), length(count), is_null(false)
            {
                if (count < 0 || (address == nullptr && count != 0))
                    asm volatile("trap;");
            }

            __device__ csharp2cuda_array_view(T* address, int count, bool null_state)
                : data(address), length(count), is_null(null_state)
            {
                if (count < 0) asm volatile("trap;");
            }

            __device__ int get_length() const
            {
                if (is_null) asm volatile("trap;");
                return length;
            }

            __device__ bool is_empty() const
            {
                return get_length() == 0;
            }

            __device__ T& operator[](int index) const
            {
                if (is_null || (unsigned int)index >= (unsigned int)length)
                    asm volatile("trap;");
                return data[index];
            }

            __device__ csharp2cuda_array_view<T> slice(int start) const
            {
                if (is_null || (unsigned int)start > (unsigned int)length)
                    asm volatile("trap;");
                return csharp2cuda_array_view<T>(
                    data == nullptr ? nullptr : data + start,
                    length - start);
            }

            __device__ csharp2cuda_array_view<T> slice(int start, int count) const
            {
                if (is_null ||
                    (unsigned int)start > (unsigned int)length ||
                    (unsigned int)count > (unsigned int)(length - start))
                    asm volatile("trap;");
                return csharp2cuda_array_view<T>(
                    data == nullptr ? nullptr : data + start,
                    count);
            }

            __device__ csharp2cuda_array_view<T> as_span() const
            {
                return is_null
                    ? csharp2cuda_array_view<T>(nullptr, 0, false)
                    : csharp2cuda_array_view<T>(data, length, false);
            }

            __device__ void clear() const
            {
                if (is_null) asm volatile("trap;");
                for (int index = 0; index < length; index++)
                    data[index] = T{};
            }

            __device__ void fill(T value) const
            {
                if (is_null) asm volatile("trap;");
                for (int index = 0; index < length; index++)
                    data[index] = value;
            }

            __device__ void copy_to(csharp2cuda_array_view<T> destination) const
            {
                if (!try_copy_to(destination)) asm volatile("trap;");
            }

            __device__ bool try_copy_to(csharp2cuda_array_view<T> destination) const
            {
                if (is_null || destination.is_null) asm volatile("trap;");
                if (destination.length < length)
                    return false;
                unsigned long long source_address = (unsigned long long)data;
                unsigned long long destination_address =
                    (unsigned long long)destination.data;
                unsigned long long byte_length =
                    (unsigned long long)length * (unsigned long long)sizeof(T);
                if (destination_address > source_address &&
                    destination_address < source_address + byte_length)
                {
                    for (int index = length; index-- > 0;)
                        destination.data[index] = data[index];
                }
                else
                {
                    for (int index = 0; index < length; index++)
                        destination.data[index] = data[index];
                }
                return true;
            }

            __device__ operator csharp2cuda_readonly_array_view<T>() const
            {
                return csharp2cuda_readonly_array_view<T>(data, length, is_null);
            }
        };

        template <typename TSourceView, typename T>
        static __device__ __forceinline__ csharp2cuda_array_view<T>
        csharp2cuda_copy_array(
            TSourceView source,
            T* destination,
            int capacity)
        {
            if (source.is_null || source.length < 0 || source.length > capacity)
                asm volatile("trap;");
            for (int index = 0; index < source.length; index++)
                destination[index] = source.data[index];
            return csharp2cuda_array_view<T>(destination, source.length, false);
        }
        #endif
        """;

    private const string TupleTypes = """
        #ifndef CSHARP2CUDA_TUPLE_TYPES_0_3_1
        #define CSHARP2CUDA_TUPLE_TYPES_0_3_1
        template <typename T1, typename T2>
        struct csharp2cuda_tuple2
        {
            T1 item1;
            T2 item2;
        };

        template <typename T1, typename T2, typename T3>
        struct csharp2cuda_tuple3
        {
            T1 item1;
            T2 item2;
            T3 item3;
        };

        template <typename T1, typename T2, typename T3, typename T4>
        struct csharp2cuda_tuple4
        {
            T1 item1;
            T2 item2;
            T3 item3;
            T4 item4;
        };

        template <typename T1, typename T2, typename T3, typename T4, typename T5>
        struct csharp2cuda_tuple5
        {
            T1 item1;
            T2 item2;
            T3 item3;
            T4 item4;
            T5 item5;
        };

        template <typename T1, typename T2, typename T3, typename T4, typename T5,
            typename T6>
        struct csharp2cuda_tuple6
        {
            T1 item1;
            T2 item2;
            T3 item3;
            T4 item4;
            T5 item5;
            T6 item6;
        };

        template <typename T1, typename T2, typename T3, typename T4, typename T5,
            typename T6, typename T7>
        struct csharp2cuda_tuple7
        {
            T1 item1;
            T2 item2;
            T3 item3;
            T4 item4;
            T5 item5;
            T6 item6;
            T7 item7;
        };
        #endif
        """;

    private const string IsNegativeHelpers = """
        #ifndef CSHARP2CUDA_IS_NEGATIVE_0_3_7
        #define CSHARP2CUDA_IS_NEGATIVE_0_3_7
        // Translated from .NET 10.0.0 double.IsNegative and float.IsNegative (MIT, .NET Foundation).
        static __device__ __forceinline__ bool csharp2cuda_net_f64_is_negative(double d)
        {
            return ((__double_as_longlong(d)) < (((long long)(0))));
        }

        static __device__ __forceinline__ bool csharp2cuda_net_f32_is_negative(float f)
        {
            return ((__float_as_int(f)) < (0));
        }
        #endif
        """;

    private const string IsNormalHelpers = """
        #ifndef CSHARP2CUDA_IS_NORMAL_0_3_7
        #define CSHARP2CUDA_IS_NORMAL_0_3_7
        // Translated from .NET 10.0.0 double.IsNormal and float.IsNormal (MIT, .NET Foundation).
        static __device__ __forceinline__ bool csharp2cuda_net_f64_is_normal(double d)
        {
            unsigned long long bits = ((unsigned long long)(__double_as_longlong(fabs(d))));
            return ((((bits) - (4503599627370496ull))) < (((9218868437227405312ull) - (4503599627370496ull))));
        }

        static __device__ __forceinline__ bool csharp2cuda_net_f32_is_normal(float f)
        {
            unsigned int bits = ((unsigned int)(__float_as_int(fabsf(f))));
            return ((((bits) - (8388608u))) < (((2139095040u) - (8388608u))));
        }
        #endif
        """;

    private const string ScaleBHelpers = """
        #ifndef CSHARP2CUDA_SCALE_B_0_3_7
        #define CSHARP2CUDA_SCALE_B_0_3_7
        // Translated from .NET 10.0.0 Math.ScaleB and MathF.ScaleB (MIT, .NET Foundation), which follow musl scalbln (MIT, Rich Felker et al.).
        static __device__ __forceinline__ double csharp2cuda_net_f64_scale_b(double x, int n)
        {
            double y = x;
            if (((n) > (1023)))
            {
                double* csharp2cuda_temp_0 = &(y);
                double csharp2cuda_temp_1 = *(csharp2cuda_temp_0);
                (*(csharp2cuda_temp_0) = __dmul_rn(csharp2cuda_temp_1, 8.98846567431158E+307));
                int* csharp2cuda_temp_2 = &(n);
                int csharp2cuda_temp_3 = *(csharp2cuda_temp_2);
                (*(csharp2cuda_temp_2) = csharp2cuda_i32_sub(csharp2cuda_temp_3, 1023));
                if (((n) > (1023)))
                {
                    double* csharp2cuda_temp_4 = &(y);
                    double csharp2cuda_temp_5 = *(csharp2cuda_temp_4);
                    (*(csharp2cuda_temp_4) = __dmul_rn(csharp2cuda_temp_5, 8.98846567431158E+307));
                    int* csharp2cuda_temp_6 = &(n);
                    int csharp2cuda_temp_7 = *(csharp2cuda_temp_6);
                    (*(csharp2cuda_temp_6) = csharp2cuda_i32_sub(csharp2cuda_temp_7, 1023));
                    if (((n) > (1023)))
                    {
                        int* csharp2cuda_temp_8 = &(n);
                        (*(csharp2cuda_temp_8) = 1023);
                    }
                }
            }
            else
            {
                if (((n) < (csharp2cuda_i32_neg(1022))))
                {
                    double* csharp2cuda_temp_9 = &(y);
                    double csharp2cuda_temp_10 = *(csharp2cuda_temp_9);
                    (*(csharp2cuda_temp_9) = __dmul_rn(csharp2cuda_temp_10, __dmul_rn(2.2250738585072014E-308, 9007199254740992.0)));
                    int* csharp2cuda_temp_11 = &(n);
                    int csharp2cuda_temp_12 = *(csharp2cuda_temp_11);
                    (*(csharp2cuda_temp_11) = csharp2cuda_i32_add(csharp2cuda_temp_12, csharp2cuda_i32_sub(1022, 53)));
                    if (((n) < (csharp2cuda_i32_neg(1022))))
                    {
                        double* csharp2cuda_temp_13 = &(y);
                        double csharp2cuda_temp_14 = *(csharp2cuda_temp_13);
                        (*(csharp2cuda_temp_13) = __dmul_rn(csharp2cuda_temp_14, __dmul_rn(2.2250738585072014E-308, 9007199254740992.0)));
                        int* csharp2cuda_temp_15 = &(n);
                        int csharp2cuda_temp_16 = *(csharp2cuda_temp_15);
                        (*(csharp2cuda_temp_15) = csharp2cuda_i32_add(csharp2cuda_temp_16, csharp2cuda_i32_sub(1022, 53)));
                        if (((n) < (csharp2cuda_i32_neg(1022))))
                        {
                            int* csharp2cuda_temp_17 = &(n);
                            (*(csharp2cuda_temp_17) = csharp2cuda_i32_neg(1022));
                        }
                    }
                }
            }
            double u = __longlong_as_double(csharp2cuda_i64_shl(((long long)(csharp2cuda_i32_add(1023, n))), 52));
            return __dmul_rn(y, u);
        }

        static __device__ __forceinline__ float csharp2cuda_net_f32_scale_b(float x, int n)
        {
            float y = x;
            if (((n) > (127)))
            {
                float* csharp2cuda_temp_0 = &(y);
                float csharp2cuda_temp_1 = *(csharp2cuda_temp_0);
                (*(csharp2cuda_temp_0) = __fmul_rn(csharp2cuda_temp_1, 1.7014118E+38f));
                int* csharp2cuda_temp_2 = &(n);
                int csharp2cuda_temp_3 = *(csharp2cuda_temp_2);
                (*(csharp2cuda_temp_2) = csharp2cuda_i32_sub(csharp2cuda_temp_3, 127));
                if (((n) > (127)))
                {
                    float* csharp2cuda_temp_4 = &(y);
                    float csharp2cuda_temp_5 = *(csharp2cuda_temp_4);
                    (*(csharp2cuda_temp_4) = __fmul_rn(csharp2cuda_temp_5, 1.7014118E+38f));
                    int* csharp2cuda_temp_6 = &(n);
                    int csharp2cuda_temp_7 = *(csharp2cuda_temp_6);
                    (*(csharp2cuda_temp_6) = csharp2cuda_i32_sub(csharp2cuda_temp_7, 127));
                    if (((n) > (127)))
                    {
                        int* csharp2cuda_temp_8 = &(n);
                        (*(csharp2cuda_temp_8) = 127);
                    }
                }
            }
            else
            {
                if (((n) < (csharp2cuda_i32_neg(126))))
                {
                    float* csharp2cuda_temp_9 = &(y);
                    float csharp2cuda_temp_10 = *(csharp2cuda_temp_9);
                    (*(csharp2cuda_temp_9) = __fmul_rn(csharp2cuda_temp_10, __fmul_rn(1.1754944E-38f, 16777216.0f)));
                    int* csharp2cuda_temp_11 = &(n);
                    int csharp2cuda_temp_12 = *(csharp2cuda_temp_11);
                    (*(csharp2cuda_temp_11) = csharp2cuda_i32_add(csharp2cuda_temp_12, csharp2cuda_i32_sub(126, 24)));
                    if (((n) < (csharp2cuda_i32_neg(126))))
                    {
                        float* csharp2cuda_temp_13 = &(y);
                        float csharp2cuda_temp_14 = *(csharp2cuda_temp_13);
                        (*(csharp2cuda_temp_13) = __fmul_rn(csharp2cuda_temp_14, __fmul_rn(1.1754944E-38f, 16777216.0f)));
                        int* csharp2cuda_temp_15 = &(n);
                        int csharp2cuda_temp_16 = *(csharp2cuda_temp_15);
                        (*(csharp2cuda_temp_15) = csharp2cuda_i32_add(csharp2cuda_temp_16, csharp2cuda_i32_sub(126, 24)));
                        if (((n) < (csharp2cuda_i32_neg(126))))
                        {
                            int* csharp2cuda_temp_17 = &(n);
                            (*(csharp2cuda_temp_17) = csharp2cuda_i32_neg(126));
                        }
                    }
                }
            }
            float u = __int_as_float(csharp2cuda_i32_shl(csharp2cuda_i32_add(127, n), 23));
            return __fmul_rn(y, u);
        }
        #endif
        """;

    private const string IeeeRemainderHelpers = """
        #ifndef CSHARP2CUDA_IEEE_REMAINDER_0_3_7
        #define CSHARP2CUDA_IEEE_REMAINDER_0_3_7
        // Translated from .NET 10.0.0 Math.IEEERemainder and MathF.IEEERemainder (MIT, .NET Foundation).
        static __device__ __forceinline__ double csharp2cuda_net_f64_ieee_remainder(double x, double y)
        {
            if (isnan(x))
            {
                return x;
            }
            if (isnan(y))
            {
                return y;
            }
            double regularMod = fmod(x, y);
            if (isnan(regularMod))
            {
                return __longlong_as_double(csharp2cuda_i64_from_bits(0xfff8000000000000ull));
            }
            bool csharp2cuda_temp_0;
            if (((regularMod) == (((double)(0)))))
            {
                csharp2cuda_temp_0 = csharp2cuda_net_f64_is_negative(x);
            }
            else
            {
                csharp2cuda_temp_0 = false;
            }
            if (csharp2cuda_temp_0)
            {
                return __longlong_as_double(csharp2cuda_i64_from_bits(0x8000000000000000ull));
            }
            double alternativeResult = __dsub_rn(regularMod, __dmul_rn(fabs(y), ((double)(csharp2cuda_f64_sign(x)))));
            if (((fabs(alternativeResult)) == (fabs(regularMod))))
            {
                double divisionResult = __ddiv_rn(x, y);
                double roundedResult = nearbyint(divisionResult);
                if (((fabs(roundedResult)) > (fabs(divisionResult))))
                {
                    return alternativeResult;
                }
                else
                {
                    return regularMod;
                }
            }
            if (((fabs(alternativeResult)) < (fabs(regularMod))))
            {
                return alternativeResult;
            }
            else
            {
                return regularMod;
            }
        }

        static __device__ __forceinline__ float csharp2cuda_net_f32_ieee_remainder(float x, float y)
        {
            if (isnan(x))
            {
                return x;
            }
            if (isnan(y))
            {
                return y;
            }
            float regularMod = fmodf(x, y);
            if (isnan(regularMod))
            {
                return __int_as_float(csharp2cuda_i32_from_bits(0xffc00000u));
            }
            bool csharp2cuda_temp_0;
            if (((regularMod) == (((float)(0)))))
            {
                csharp2cuda_temp_0 = csharp2cuda_net_f32_is_negative(x);
            }
            else
            {
                csharp2cuda_temp_0 = false;
            }
            if (csharp2cuda_temp_0)
            {
                return __int_as_float(csharp2cuda_i32_from_bits(0x80000000u));
            }
            float alternativeResult = __fsub_rn(regularMod, __fmul_rn(fabsf(y), ((float)(csharp2cuda_f32_sign(x)))));
            if (((fabsf(alternativeResult)) == (fabsf(regularMod))))
            {
                float divisionResult = __fdiv_rn(x, y);
                float roundedResult = nearbyintf(divisionResult);
                if (((fabsf(roundedResult)) > (fabsf(divisionResult))))
                {
                    return alternativeResult;
                }
                else
                {
                    return regularMod;
                }
            }
            if (((fabsf(alternativeResult)) < (fabsf(regularMod))))
            {
                return alternativeResult;
            }
            else
            {
                return regularMod;
            }
        }
        #endif
        """;

    private const string ILogBHelpers = """
        #ifndef CSHARP2CUDA_ILOGB_0_3_7
        #define CSHARP2CUDA_ILOGB_0_3_7
        // Translated from .NET 10.0.0 Math.ILogB and MathF.ILogB (MIT, .NET Foundation), which follow amd/aocl-libm-ose (BSD-3-Clause, AMD).
        static __device__ __forceinline__ int csharp2cuda_net_f64_ilogb(double x)
        {
            if ((!(csharp2cuda_net_f64_is_normal(x))))
            {
                if (((x) == (((double)(0)))))
                {
                    return (-2147483647 - 1);
                }
                if ((!(isfinite(x))))
                {
                    return 2147483647;
                }
                return csharp2cuda_i32_sub(csharp2cuda_i32_neg(1022), csharp2cuda_i32_sub(__clzll(((((unsigned long long)(__double_as_longlong(x)))) & (4503599627370495ull))), 11));
            }
            return ((int)(csharp2cuda_i16_from_bits(csharp2cuda_i32_sub(csharp2cuda_i32_from_bits(csharp2cuda_i64_and(csharp2cuda_i64_shr(__double_as_longlong(x), 52), ((long long)(2047)))), 1023))));
        }

        static __device__ __forceinline__ int csharp2cuda_net_f32_ilogb(float x)
        {
            if ((!(csharp2cuda_net_f32_is_normal(x))))
            {
                if (((x) == (((float)(0)))))
                {
                    return (-2147483647 - 1);
                }
                if ((!(isfinite(x))))
                {
                    return 2147483647;
                }
                return csharp2cuda_i32_sub(csharp2cuda_i32_neg(126), csharp2cuda_i32_sub(__clz(((((unsigned int)(__float_as_int(x)))) & (8388607u))), 8));
            }
            return ((int)(csharp2cuda_i8_from_bits(csharp2cuda_i32_sub(csharp2cuda_i32_and(csharp2cuda_i32_shr(__float_as_int(x), 23), 255), 127))));
        }
        #endif
        """;

    private const string GlobalTimerIntrinsic = """
        #ifndef CSHARP2CUDA_GLOBAL_TIMER_0_1
        #define CSHARP2CUDA_GLOBAL_TIMER_0_1
        static __device__ __forceinline__ unsigned long long csharp2cuda_global_timer()
        {
            unsigned long long value;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
            return value;
        }
        #endif
        """;

    // The generated code assumes IEEE-exact floating point. NVRTC always defines these macros
    // with the value 0 or 1, reflecting --use_fast_math, --prec-div, --prec-sqrt and --ftz.
    // --fmad has no macro, so a contracting fused multiply-add cannot be detected here; the
    // caller must pass --fmad=false.
    private const string FloatingPointConfigurationGuard = """
        #if defined(__CUDACC_RTC__) || defined(__CUDACC__)
        #if __USE_FAST_MATH__ || !__CUDA_PREC_DIV || !__CUDA_PREC_SQRT || __CUDA_FTZ
        #error "CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false"
        #endif
        #endif
        """;

    private const string IntegerSemantics = """
        #ifndef CSHARP2CUDA_INTEGER_SEMANTICS_0_1
        #define CSHARP2CUDA_INTEGER_SEMANTICS_0_1
        static_assert(sizeof(unsigned short) == 2, "C# char requires 16 bits");
        static_assert(sizeof(int) == 4, "CSharp2CUDA requires a 32-bit CUDA int.");
        static_assert(sizeof(long long) == 8, "CSharp2CUDA requires a 64-bit CUDA long long.");

        static __device__ __forceinline__ int csharp2cuda_index_from_end(
            int length,
            int value)
        {
            if (value < 0) __trap();
            return length - value;
        }

        static __device__ __forceinline__ int csharp2cuda_i32_from_bits(unsigned int bits)
        {
            return bits <= 0x7fffffffu ? (int)bits : -1 - (int)(~bits);
        }

        static __device__ __forceinline__ signed char csharp2cuda_i8_from_bits(
            unsigned int bits)
        {
            unsigned int value = bits & 0xffu;
            return value <= 0x7fu
                ? (signed char)value
                : (signed char)(-1 - (int)((~value) & 0xffu));
        }

        static __device__ __forceinline__ short csharp2cuda_i16_from_bits(
            unsigned int bits)
        {
            unsigned int value = bits & 0xffffu;
            return value <= 0x7fffu
                ? (short)value
                : (short)(-1 - (int)((~value) & 0xffffu));
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_from_bits(unsigned long long bits)
        {
            return bits <= 0x7fffffffffffffffull ? (long long)bits : -1LL - (long long)(~bits);
        }

        static __device__ __forceinline__ int csharp2cuda_f64_to_i32(double value)
        {
            if (isnan(value)) return 0;
            if (value >= 2147483648.0) return 2147483647;
            if (value <= -2147483648.0) return (-2147483647 - 1);
            return (int)value;
        }

        static __device__ __forceinline__ unsigned int csharp2cuda_f64_to_u32(double value)
        {
            if (isnan(value) || value <= 0.0) return 0u;
            if (value >= 4294967296.0) return 0xffffffffu;
            return (unsigned int)value;
        }

        static __device__ __forceinline__ long long csharp2cuda_f64_to_i64(double value)
        {
            if (isnan(value)) return 0LL;
            if (value >= 9223372036854775808.0) return 9223372036854775807LL;
            if (value <= -9223372036854775808.0) return (-9223372036854775807LL - 1LL);
            return (long long)value;
        }

        static __device__ __forceinline__ unsigned long long csharp2cuda_f64_to_u64(
            double value)
        {
            if (isnan(value) || value <= 0.0) return 0ull;
            if (value >= 18446744073709551616.0) return 0xffffffffffffffffull;
            return (unsigned long long)value;
        }

        static __device__ __forceinline__ signed char csharp2cuda_f64_to_i8(double value)
        {
            return csharp2cuda_i8_from_bits((unsigned int)csharp2cuda_f64_to_i32(value));
        }

        static __device__ __forceinline__ unsigned char csharp2cuda_f64_to_u8(double value)
        {
            return (unsigned char)csharp2cuda_f64_to_i32(value);
        }

        static __device__ __forceinline__ short csharp2cuda_f64_to_i16(double value)
        {
            return csharp2cuda_i16_from_bits((unsigned int)csharp2cuda_f64_to_i32(value));
        }

        static __device__ __forceinline__ unsigned short csharp2cuda_f64_to_u16(double value)
        {
            return (unsigned short)csharp2cuda_f64_to_i32(value);
        }

        template <typename T>
        static __device__ __forceinline__ T* csharp2cuda_pointer_add(T* pointer, unsigned long long offset)
        {
            // int arrives sign-extended and uint zero-extended; the arithmetic wraps in 64 bits.
            unsigned long long address = (unsigned long long)pointer;
            unsigned long long displacement = offset * (unsigned long long)sizeof(T);
            return (T*)(address + displacement);
        }

        template <typename T>
        static __device__ __forceinline__ T* csharp2cuda_pointer_add_reverse(unsigned long long offset, T* pointer)
        {
            return csharp2cuda_pointer_add(pointer, offset);
        }

        template <typename T>
        static __device__ __forceinline__ T* csharp2cuda_pointer_sub(T* pointer, unsigned long long offset)
        {
            return csharp2cuda_pointer_add(pointer, 0ULL - offset);
        }

        template <typename T>
        static __device__ __forceinline__ T* csharp2cuda_pointer_pre_increment(T*& target)
        {
            return target = csharp2cuda_pointer_add(target, 1ULL);
        }

        template <typename T>
        static __device__ __forceinline__ T* csharp2cuda_pointer_post_increment(T*& target)
        {
            T* result = target;
            target = csharp2cuda_pointer_add(target, 1ULL);
            return result;
        }

        template <typename T>
        static __device__ __forceinline__ T* csharp2cuda_pointer_pre_decrement(T*& target)
        {
            return target = csharp2cuda_pointer_sub(target, 1ULL);
        }

        template <typename T>
        static __device__ __forceinline__ T* csharp2cuda_pointer_post_decrement(T*& target)
        {
            T* result = target;
            target = csharp2cuda_pointer_sub(target, 1ULL);
            return result;
        }

        static __device__ __forceinline__ double csharp2cuda_f64_maximum(double left, double right)
        {
            if (left != right)
            {
                if (!isnan(left))
                    return right < left ? left : right;
                return left;
            }
            return signbit(right) ? left : right;
        }

        static __device__ __forceinline__ double csharp2cuda_f64_minimum(double left, double right)
        {
            if (left != right)
            {
                if (!isnan(left))
                    return left < right ? left : right;
                return left;
            }
            return signbit(left) ? left : right;
        }

        static __device__ __forceinline__ float csharp2cuda_f32_maximum(float left, float right)
        {
            if (left != right)
            {
                if (!isnan(left))
                    return right < left ? left : right;
                return left;
            }
            return signbit(right) ? left : right;
        }

        static __device__ __forceinline__ float csharp2cuda_f32_minimum(float left, float right)
        {
            if (left != right)
            {
                if (!isnan(left))
                    return left < right ? left : right;
                return left;
            }
            return signbit(left) ? left : right;
        }

        static __device__ __forceinline__ double csharp2cuda_f64_clamp(
            double value,
            double minimum,
            double maximum)
        {
            if (minimum > maximum)
            {
                __trap();
                return 0.0;
            }
            return value < minimum ? minimum : value > maximum ? maximum : value;
        }

        static __device__ __forceinline__ float csharp2cuda_f32_clamp(
            float value,
            float minimum,
            float maximum)
        {
            if (minimum > maximum)
            {
                __trap();
                return 0.0f;
            }
            return value < minimum ? minimum : value > maximum ? maximum : value;
        }

        static __device__ __forceinline__ int csharp2cuda_f64_sign(double value)
        {
            if (isnan(value))
            {
                __trap();
                return 0;
            }
            return value > 0.0 ? 1 : value < 0.0 ? -1 : 0;
        }

        static __device__ __forceinline__ int csharp2cuda_f32_sign(float value)
        {
            if (isnan(value))
            {
                __trap();
                return 0;
            }
            return value > 0.0f ? 1 : value < 0.0f ? -1 : 0;
        }

        static __device__ __forceinline__ signed char csharp2cuda_integral_abs(
            signed char value)
        {
            if (value == (signed char)-128)
            {
                __trap();
                return 0;
            }
            return value < 0 ? (signed char)(-(int)value) : value;
        }

        static __device__ __forceinline__ short csharp2cuda_integral_abs(short value)
        {
            if (value == (short)-32768)
            {
                __trap();
                return 0;
            }
            return value < 0 ? (short)(-(int)value) : value;
        }

        static __device__ __forceinline__ int csharp2cuda_integral_abs(int value)
        {
            if (value == (-2147483647 - 1))
            {
                __trap();
                return 0;
            }
            return value < 0 ? -value : value;
        }

        static __device__ __forceinline__ long long csharp2cuda_integral_abs(
            long long value)
        {
            if (value == (-9223372036854775807LL - 1LL))
            {
                __trap();
                return 0LL;
            }
            return value < 0LL ? -value : value;
        }

        template <typename T>
        static __device__ __forceinline__ int csharp2cuda_integral_sign(T value)
        {
            return value > (T)0 ? 1 : value < (T)0 ? -1 : 0;
        }

        template <typename T>
        static __device__ __forceinline__ T csharp2cuda_integral_minimum(T left, T right)
        {
            return left < right ? left : right;
        }

        template <typename T>
        static __device__ __forceinline__ T csharp2cuda_integral_maximum(T left, T right)
        {
            return left > right ? left : right;
        }

        template <typename T>
        static __device__ __forceinline__ T csharp2cuda_integral_clamp(
            T value,
            T minimum,
            T maximum)
        {
            if (minimum > maximum)
            {
                __trap();
                return (T)0;
            }
            return value < minimum ? minimum : value > maximum ? maximum : value;
        }

        template <typename T>
        static __device__ __forceinline__ bool csharp2cuda_is_pow2(T value)
        {
            return value > (T)0 && (value & (value - (T)1)) == (T)0;
        }

        static __device__ __forceinline__ unsigned int
        csharp2cuda_u32_round_up_to_power_of_two(unsigned int value)
        {
            value--;
            value |= value >> 1;
            value |= value >> 2;
            value |= value >> 4;
            value |= value >> 8;
            value |= value >> 16;
            return value + 1u;
        }

        static __device__ __forceinline__ unsigned long long
        csharp2cuda_u64_round_up_to_power_of_two(unsigned long long value)
        {
            value--;
            value |= value >> 1;
            value |= value >> 2;
            value |= value >> 4;
            value |= value >> 8;
            value |= value >> 16;
            value |= value >> 32;
            return value + 1ull;
        }

        static __device__ __forceinline__ int csharp2cuda_u32_trailing_zero_count(
            unsigned int value)
        {
            return value == 0u ? 32 : __ffs(value) - 1;
        }

        static __device__ __forceinline__ int csharp2cuda_u64_trailing_zero_count(
            unsigned long long value)
        {
            return value == 0ull ? 64 : __ffsll(value) - 1;
        }

        static __device__ __forceinline__ unsigned int csharp2cuda_u32_rotate_left(
            unsigned int value,
            int count)
        {
            unsigned int shift = (unsigned int)count & 31u;
            return shift == 0u ? value : (value << shift) | (value >> (32u - shift));
        }

        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_rotate_left(
            unsigned long long value,
            int count)
        {
            unsigned int shift = (unsigned int)count & 63u;
            return shift == 0u ? value : (value << shift) | (value >> (64u - shift));
        }

        static __device__ __forceinline__ unsigned int csharp2cuda_u32_rotate_right(
            unsigned int value,
            int count)
        {
            unsigned int shift = (unsigned int)count & 31u;
            return shift == 0u ? value : (value >> shift) | (value << (32u - shift));
        }

        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_rotate_right(
            unsigned long long value,
            int count)
        {
            unsigned int shift = (unsigned int)count & 63u;
            return shift == 0u ? value : (value >> shift) | (value << (64u - shift));
        }

        static __device__ __forceinline__ int csharp2cuda_u32_log2(unsigned int value)
        {
            return value == 0u ? 0 : 31 - __clz(value);
        }

        static __device__ __forceinline__ int csharp2cuda_u64_log2(unsigned long long value)
        {
            return value == 0ull ? 0 : 63 - __clzll(value);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_add(int left, int right)
        {
            return csharp2cuda_i32_from_bits((unsigned int)left + (unsigned int)right);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_sub(int left, int right)
        {
            return csharp2cuda_i32_from_bits((unsigned int)left - (unsigned int)right);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_mul(int left, int right)
        {
            return csharp2cuda_i32_from_bits((unsigned int)left * (unsigned int)right);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_div(int left, int right)
        {
            if (right == 0 || (left == (-2147483647 - 1) && right == -1))
            {
                __trap();
                return 0;
            }
            return left / right;
        }

        static __device__ __forceinline__ int csharp2cuda_i32_rem(int left, int right)
        {
            if (right == 0)
            {
                __trap();
                return 0;
            }
            if (left == (-2147483647 - 1) && right == -1)
            {
                __trap();
                return 0;
            }
            return left % right;
        }

        static __device__ __forceinline__ int csharp2cuda_i32_and(int left, int right)
        {
            return csharp2cuda_i32_from_bits((unsigned int)left & (unsigned int)right);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_or(int left, int right)
        {
            return csharp2cuda_i32_from_bits((unsigned int)left | (unsigned int)right);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_xor(int left, int right)
        {
            return csharp2cuda_i32_from_bits((unsigned int)left ^ (unsigned int)right);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_not(int value)
        {
            return csharp2cuda_i32_from_bits(~(unsigned int)value);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_neg(int value)
        {
            return csharp2cuda_i32_from_bits(0u - (unsigned int)value);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_shl(int value, int count)
        {
            unsigned int shift = (unsigned int)count & 31u;
            return csharp2cuda_i32_from_bits((unsigned int)value << shift);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_shr(int value, int count)
        {
            unsigned int shift = (unsigned int)count & 31u;
            if (shift == 0u)
                return value;
            unsigned int bits = (unsigned int)value >> shift;
            if (value < 0)
                bits |= ~0u << (32u - shift);
            return csharp2cuda_i32_from_bits(bits);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_ushr(int value, int count)
        {
            unsigned int shift = (unsigned int)count & 31u;
            return csharp2cuda_i32_from_bits((unsigned int)value >> shift);
        }

        static __device__ __forceinline__ unsigned int csharp2cuda_u32_div(unsigned int left, unsigned int right)
        {
            if (right == 0u)
            {
                __trap();
                return 0u;
            }
            return left / right;
        }

        static __device__ __forceinline__ unsigned int csharp2cuda_u32_rem(unsigned int left, unsigned int right)
        {
            if (right == 0u)
            {
                __trap();
                return 0u;
            }
            return left % right;
        }

        static __device__ __forceinline__ unsigned int csharp2cuda_u32_shl(unsigned int value, int count)
        {
            return value << ((unsigned int)count & 31u);
        }

        static __device__ __forceinline__ unsigned int csharp2cuda_u32_shr(unsigned int value, int count)
        {
            return value >> ((unsigned int)count & 31u);
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_add(long long left, long long right)
        {
            return csharp2cuda_i64_from_bits((unsigned long long)left + (unsigned long long)right);
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_sub(long long left, long long right)
        {
            return csharp2cuda_i64_from_bits((unsigned long long)left - (unsigned long long)right);
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_mul(long long left, long long right)
        {
            return csharp2cuda_i64_from_bits((unsigned long long)left * (unsigned long long)right);
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_div(long long left, long long right)
        {
            if (right == 0LL ||
                (left == (-9223372036854775807LL - 1LL) && right == -1LL))
            {
                __trap();
                return 0LL;
            }
            return left / right;
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_rem(long long left, long long right)
        {
            if (right == 0LL)
            {
                __trap();
                return 0LL;
            }
            if (left == (-9223372036854775807LL - 1LL) && right == -1LL)
            {
                __trap();
                return 0LL;
            }
            return left % right;
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_and(long long left, long long right)
        {
            return csharp2cuda_i64_from_bits((unsigned long long)left & (unsigned long long)right);
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_or(long long left, long long right)
        {
            return csharp2cuda_i64_from_bits((unsigned long long)left | (unsigned long long)right);
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_xor(long long left, long long right)
        {
            return csharp2cuda_i64_from_bits((unsigned long long)left ^ (unsigned long long)right);
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_not(long long value)
        {
            return csharp2cuda_i64_from_bits(~(unsigned long long)value);
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_neg(long long value)
        {
            return csharp2cuda_i64_from_bits(0ull - (unsigned long long)value);
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_shl(long long value, int count)
        {
            unsigned int shift = (unsigned int)count & 63u;
            return csharp2cuda_i64_from_bits((unsigned long long)value << shift);
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_shr(long long value, int count)
        {
            unsigned int shift = (unsigned int)count & 63u;
            if (shift == 0u)
                return value;
            unsigned long long bits = (unsigned long long)value >> shift;
            if (value < 0LL)
                bits |= ~0ull << (64u - shift);
            return csharp2cuda_i64_from_bits(bits);
        }

        static __device__ __forceinline__ long long csharp2cuda_i64_ushr(
            long long value,
            int count)
        {
            unsigned int shift = (unsigned int)count & 63u;
            return csharp2cuda_i64_from_bits((unsigned long long)value >> shift);
        }

        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_div(unsigned long long left, unsigned long long right)
        {
            if (right == 0ull)
            {
                __trap();
                return 0ull;
            }
            return left / right;
        }

        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_rem(unsigned long long left, unsigned long long right)
        {
            if (right == 0ull)
            {
                __trap();
                return 0ull;
            }
            return left % right;
        }

        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_shl(unsigned long long value, int count)
        {
            return value << ((unsigned int)count & 63u);
        }

        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_shr(unsigned long long value, int count)
        {
            return value >> ((unsigned int)count & 63u);
        }

        static __device__ __forceinline__ int csharp2cuda_i32_add_assign(int& target, int value) { return target = csharp2cuda_i32_add(target, value); }
        static __device__ __forceinline__ int csharp2cuda_i32_sub_assign(int& target, int value) { return target = csharp2cuda_i32_sub(target, value); }
        static __device__ __forceinline__ int csharp2cuda_i32_mul_assign(int& target, int value) { return target = csharp2cuda_i32_mul(target, value); }
        static __device__ __forceinline__ int csharp2cuda_i32_div_assign(int& target, int value) { return target = csharp2cuda_i32_div(target, value); }
        static __device__ __forceinline__ int csharp2cuda_i32_rem_assign(int& target, int value) { return target = csharp2cuda_i32_rem(target, value); }
        static __device__ __forceinline__ int csharp2cuda_i32_and_assign(int& target, int value) { return target = csharp2cuda_i32_and(target, value); }
        static __device__ __forceinline__ int csharp2cuda_i32_or_assign(int& target, int value) { return target = csharp2cuda_i32_or(target, value); }
        static __device__ __forceinline__ int csharp2cuda_i32_xor_assign(int& target, int value) { return target = csharp2cuda_i32_xor(target, value); }
        static __device__ __forceinline__ int csharp2cuda_i32_shl_assign(int& target, int value) { return target = csharp2cuda_i32_shl(target, value); }
        static __device__ __forceinline__ int csharp2cuda_i32_shr_assign(int& target, int value) { return target = csharp2cuda_i32_shr(target, value); }

        static __device__ __forceinline__ long long csharp2cuda_i64_add_assign(long long& target, long long value) { return target = csharp2cuda_i64_add(target, value); }
        static __device__ __forceinline__ long long csharp2cuda_i64_sub_assign(long long& target, long long value) { return target = csharp2cuda_i64_sub(target, value); }
        static __device__ __forceinline__ long long csharp2cuda_i64_mul_assign(long long& target, long long value) { return target = csharp2cuda_i64_mul(target, value); }
        static __device__ __forceinline__ long long csharp2cuda_i64_div_assign(long long& target, long long value) { return target = csharp2cuda_i64_div(target, value); }
        static __device__ __forceinline__ long long csharp2cuda_i64_rem_assign(long long& target, long long value) { return target = csharp2cuda_i64_rem(target, value); }
        static __device__ __forceinline__ long long csharp2cuda_i64_and_assign(long long& target, long long value) { return target = csharp2cuda_i64_and(target, value); }
        static __device__ __forceinline__ long long csharp2cuda_i64_or_assign(long long& target, long long value) { return target = csharp2cuda_i64_or(target, value); }
        static __device__ __forceinline__ long long csharp2cuda_i64_xor_assign(long long& target, long long value) { return target = csharp2cuda_i64_xor(target, value); }
        static __device__ __forceinline__ long long csharp2cuda_i64_shl_assign(long long& target, int value) { return target = csharp2cuda_i64_shl(target, value); }
        static __device__ __forceinline__ long long csharp2cuda_i64_shr_assign(long long& target, int value) { return target = csharp2cuda_i64_shr(target, value); }

        static __device__ __forceinline__ unsigned int csharp2cuda_u32_div_assign(unsigned int& target, unsigned int value) { return target = csharp2cuda_u32_div(target, value); }
        static __device__ __forceinline__ unsigned int csharp2cuda_u32_rem_assign(unsigned int& target, unsigned int value) { return target = csharp2cuda_u32_rem(target, value); }
        static __device__ __forceinline__ unsigned int csharp2cuda_u32_shl_assign(unsigned int& target, int value) { return target = csharp2cuda_u32_shl(target, value); }
        static __device__ __forceinline__ unsigned int csharp2cuda_u32_shr_assign(unsigned int& target, int value) { return target = csharp2cuda_u32_shr(target, value); }

        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_div_assign(unsigned long long& target, unsigned long long value) { return target = csharp2cuda_u64_div(target, value); }
        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_rem_assign(unsigned long long& target, unsigned long long value) { return target = csharp2cuda_u64_rem(target, value); }
        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_shl_assign(unsigned long long& target, int value) { return target = csharp2cuda_u64_shl(target, value); }
        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_shr_assign(unsigned long long& target, int value) { return target = csharp2cuda_u64_shr(target, value); }

        static __device__ __forceinline__ int csharp2cuda_i32_pre_increment(int& target) { return target = csharp2cuda_i32_add(target, 1); }
        static __device__ __forceinline__ int csharp2cuda_i32_post_increment(int& target) { int result = target; target = csharp2cuda_i32_add(target, 1); return result; }
        static __device__ __forceinline__ int csharp2cuda_i32_pre_decrement(int& target) { return target = csharp2cuda_i32_sub(target, 1); }
        static __device__ __forceinline__ int csharp2cuda_i32_post_decrement(int& target) { int result = target; target = csharp2cuda_i32_sub(target, 1); return result; }
        static __device__ __forceinline__ long long csharp2cuda_i64_pre_increment(long long& target) { return target = csharp2cuda_i64_add(target, 1LL); }
        static __device__ __forceinline__ long long csharp2cuda_i64_post_increment(long long& target) { long long result = target; target = csharp2cuda_i64_add(target, 1LL); return result; }
        static __device__ __forceinline__ long long csharp2cuda_i64_pre_decrement(long long& target) { return target = csharp2cuda_i64_sub(target, 1LL); }
        static __device__ __forceinline__ long long csharp2cuda_i64_post_decrement(long long& target) { long long result = target; target = csharp2cuda_i64_sub(target, 1LL); return result; }
        static __device__ __forceinline__ signed char csharp2cuda_i8_pre_increment(signed char& target) { return target = csharp2cuda_i8_from_bits((unsigned int)(int)target + 1u); }
        static __device__ __forceinline__ signed char csharp2cuda_i8_post_increment(signed char& target) { signed char result = target; target = csharp2cuda_i8_from_bits((unsigned int)(int)target + 1u); return result; }
        static __device__ __forceinline__ signed char csharp2cuda_i8_pre_decrement(signed char& target) { return target = csharp2cuda_i8_from_bits((unsigned int)(int)target - 1u); }
        static __device__ __forceinline__ signed char csharp2cuda_i8_post_decrement(signed char& target) { signed char result = target; target = csharp2cuda_i8_from_bits((unsigned int)(int)target - 1u); return result; }
        static __device__ __forceinline__ short csharp2cuda_i16_pre_increment(short& target) { return target = csharp2cuda_i16_from_bits((unsigned int)(int)target + 1u); }
        static __device__ __forceinline__ short csharp2cuda_i16_post_increment(short& target) { short result = target; target = csharp2cuda_i16_from_bits((unsigned int)(int)target + 1u); return result; }
        static __device__ __forceinline__ short csharp2cuda_i16_pre_decrement(short& target) { return target = csharp2cuda_i16_from_bits((unsigned int)(int)target - 1u); }
        static __device__ __forceinline__ short csharp2cuda_i16_post_decrement(short& target) { short result = target; target = csharp2cuda_i16_from_bits((unsigned int)(int)target - 1u); return result; }
        #endif
        """;
}
