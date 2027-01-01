using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.Emission;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA;

internal sealed class CudaModuleEmitter(
    CudaEmissionPlan plan,
    CudaTranspilationOptions options)
{
    private static readonly string NormalizedFloatingPointConfigurationGuard =
        NormalizeNewLines(FloatingPointConfigurationGuard);
    private static readonly string NormalizedIntegerSemantics =
        NormalizeNewLines(IntegerSemantics);
    private static readonly string NormalizedTupleTypes =
        NormalizeNewLines(TupleTypes);
    private static readonly string NormalizedArrayViewTypes =
        NormalizeNewLines(ArrayViewTypes);
    private static readonly string NormalizedInlineArrayIndex =
        NormalizeNewLines(InlineArrayIndex);
    private static readonly string NormalizedArrayRowHelper =
        NormalizeNewLines(ArrayRowHelper);
    private static readonly string NormalizedOffsetOfMacro =
        NormalizeNewLines(OffsetOfMacro);
    private static readonly string NormalizedVolatileMappedMemoryIntrinsics =
        NormalizeNewLines(VolatileMappedMemoryIntrinsics);
    private static readonly string NormalizedGlobalTimerIntrinsic =
        NormalizeNewLines(GlobalTimerIntrinsic);
    private static readonly (string Name, string Source)[] NormalizedMathHelpers =
    [
        ("is_negative", NormalizeNewLines(IsNegativeHelpers)),
        ("is_normal", NormalizeNewLines(IsNormalHelpers)),
        ("scale_b", NormalizeNewLines(ScaleBHelpers)),
        ("ieee_remainder", NormalizeNewLines(IeeeRemainderHelpers)),
        ("ilogb", NormalizeNewLines(ILogBHelpers))
    ];

    private readonly CudaSourcePathMapper sourceMapper = new(options.SourceRoot);
    private readonly Dictionary<CudaFunctionPlan, CudaFunctionSignature> signatures =
        new(ReferenceEqualityComparer.Instance);
    private readonly StringBuilder scratch = new(512);

    internal static string GetFloatingPointConfigurationGuard() => NormalizedFloatingPointConfigurationGuard;

    internal static string GetIntegerSemantics() => NormalizedIntegerSemantics;

    internal static string GetArrayViewTypes() => NormalizedArrayViewTypes;

    internal static string GetOffsetOfMacro() => NormalizedOffsetOfMacro;

    internal static (string Name, string Source)[] GetMathHelpers() => NormalizedMathHelpers;

    public CudaModuleEmission Emit()
    {
        var usesArrayViews = plan.UsesArrayViews;
        var structures = CollectEmittedStructs();
        var (functions, prototypes, entryPoints) = CollectEmittedFunctions();
        var sections = new List<EmittedSection>(
            CalculateSectionCapacity(structures.Length, prototypes.Length, functions.Length));

        foreach (var constant in plan.ConstantArrays)
        {
            AddSection(
                sections,
                CreateMappedSection(EmitConstantArray(constant), constant.Declaration.GetLocation()),
                ref usesArrayViews);
        }
        AddBakedParameterArraySections(sections, ref usesArrayViews);
        if (structures.Length > 0)
            AddSection(sections, EmitStructForwardDeclarations(structures), ref usesArrayViews);
        foreach (var structure in structures)
            AddSection(sections, EmitMappedStruct(structure), ref usesArrayViews);
        foreach (var variable in plan.DeviceVariables)
            AddSection(sections, EmitMappedDeviceVariable(variable), ref usesArrayViews);
        var functionHeaders = EmitPrototypesAndHeaders(sections, prototypes, functions.Length, ref usesArrayViews);
        EmitFunctions(sections, functions, functionHeaders, ref usesArrayViews);

        // Lowering the bodies records which helpers they use, so the helpers are chosen last and placed first.
        var preamble = BuildPreamble(functions, structures, usesArrayViews);
        var source = JoinSections(preamble, sections);
        return new CudaModuleEmission(source, entryPoints);
    }

    private CudaStructPlan[] CollectEmittedStructs()
    {
        var count = 0;
        foreach (var structure in plan.Structs)
        {
            if (!structure.IsExternal)
                count++;
        }
        if (count == 0)
            return [];
        var result = new CudaStructPlan[count];
        var index = 0;
        foreach (var structure in plan.Structs)
        {
            if (!structure.IsExternal)
                result[index++] = structure;
        }
        return result;
    }

    private (CudaFunctionPlan[] Functions, CudaFunctionPlan[] Prototypes, ImmutableArray<CudaEntryPoint> EntryPoints)
        CollectEmittedFunctions()
    {
        var functionCount = 0;
        var prototypeCount = 0;
        var entryPointCount = 0;
        foreach (var function in plan.Functions)
        {
            if (!function.IsExternal)
            {
                functionCount++;
                prototypeCount++;
            }
            else if (function.EmitsDeclaration)
            {
                prototypeCount++;
            }
            if (function.Kind == CudaFunctionKind.Global)
                entryPointCount++;
        }

        var entryPoints = BuildEntryPoints(entryPointCount);
        if (prototypeCount == 0)
            return ([], [], entryPoints);

        CudaFunctionPlan[] functions = functionCount == 0 ? [] : new CudaFunctionPlan[functionCount];
        var prototypes = new CudaFunctionPlan[prototypeCount];
        var functionIndex = 0;
        var prototypeIndex = 0;
        foreach (var function in plan.Functions)
        {
            if (!function.IsExternal)
            {
                functions[functionIndex++] = function;
                prototypes[prototypeIndex++] = function;
            }
            else if (function.EmitsDeclaration)
            {
                prototypes[prototypeIndex++] = function;
            }
        }
        return (functions, prototypes, entryPoints);
    }

    private ImmutableArray<CudaEntryPoint> BuildEntryPoints(int count)
    {
        if (count == 0)
            return [];
        var builder = ImmutableArray.CreateBuilder<CudaEntryPoint>(count);
        foreach (var function in plan.Functions)
        {
            if (function.Kind == CudaFunctionKind.Global)
                builder.Add(new CudaEntryPoint(GetManagedName(function), function.EmittedName));
        }
        return builder.MoveToImmutable();
    }

    private int CalculateSectionCapacity(int structureCount, int prototypeCount, int functionCount)
    {
        var bakedArrayCount = 0;
        foreach (var parameter in plan.Parameters)
        {
            if (parameter.IsArray)
                bakedArrayCount++;
        }
        return plan.ConstantArrays.Length +
            bakedArrayCount +
            (structureCount > 0 ? structureCount + 1 : 0) +
            plan.DeviceVariables.Length +
            prototypeCount +
            functionCount;
    }

    private List<string> BuildPreamble(
        CudaFunctionPlan[] functions,
        CudaStructPlan[] structures,
        bool usesArrayViews)
    {
        var preamble = new List<string>(16);
        AddConditionalHeaders(preamble);
        if (functions.Length > 0)
        {
            if (options.RequireExactMathOptions)
                preamble.Add(NormalizedFloatingPointConfigurationGuard);
            preamble.Add(NormalizedIntegerSemantics);
        }
        var floatFtzHelpers = plan.FloatFtzHelpers;
        if (floatFtzHelpers.Count > 0)
        {
            var floatFtzSource = CudaFloatFtzMetadata.EmitHelpers(floatFtzHelpers);
            if (floatFtzSource.Length > 0)
                preamble.Add(NormalizeNewLines(floatFtzSource));
        }
        AddMathHelpers(preamble);
        if (plan.UsesTupleTypes)
            preamble.Add(NormalizedTupleTypes);
        // A local array names its view type without formatting an array or span type.
        if (plan.UsesArrayViews || usesArrayViews)
            preamble.Add(NormalizedArrayViewTypes);
        if (plan.UsesInlineArrayIndex)
            preamble.Add(NormalizedInlineArrayIndex);
        if (plan.UsesArrayRows)
            preamble.Add(NormalizedArrayRowHelper);
        if (AnyStructEmitsOffsetAssertions(structures))
            preamble.Add(NormalizedOffsetOfMacro);
        if (plan.UsesVolatileMappedMemory)
            preamble.Add(NormalizedVolatileMappedMemoryIntrinsics);
        if (plan.UsesGlobalTimer)
            preamble.Add(NormalizedGlobalTimerIntrinsic);
        return preamble;
    }

    private void AddConditionalHeaders(List<string> headers)
    {
        if (plan.UsesHalfHeader)
            headers.Add("#include <cuda_fp16.h>");
        if (plan.UsesBFloat16Header)
            headers.Add("#include <cuda_bf16.h>");
        if (plan.UsesCudaAtomicHeader)
            headers.Add("#include <cuda/atomic>");
        if (plan.UsesTileHeader)
            headers.Add("#include \"cuda_tile.h\"");
        foreach (var header in plan.SystemHeaders)
            headers.Add($"#include {header}");
    }

    private void AddMathHelpers(List<string> helpers)
    {
        // A helper comes after the helpers it calls.
        foreach (var (name, source) in NormalizedMathHelpers)
        {
            if (plan.UsesDotNetHelper(name))
                helpers.Add(source);
        }
    }

    private bool AnyStructEmitsOffsetAssertions(CudaStructPlan[] structures)
    {
        foreach (var structure in structures)
        {
            if (EmitsOffsetAssertions(structure))
                return true;
        }
        return false;
    }

    private void AddBakedParameterArraySections(
        List<EmittedSection> sections,
        ref bool usesArrayViews)
    {
        foreach (var parameter in plan.Parameters)
        {
            if (parameter.IsArray)
            {
                AddSection(
                    sections,
                    CreateMappedSection(
                        EmitConstantArrayText(
                            parameter.ElementCType!,
                            parameter.CudaName,
                            parameter.ArrayLength,
                            parameter.BakedLiteral!,
                            isDeviceMemory: false),
                        parameter.Declaration.GetLocation()),
                    ref usesArrayViews);
            }
        }
    }

    private void AddSection(
        List<EmittedSection> sections,
        string text,
        ref bool usesArrayViews)
    {
        if (!usesArrayViews && !plan.UsesArrayViews &&
            text.Contains("array_view<", StringComparison.Ordinal))
        {
            usesArrayViews = true;
        }
        sections.Add(new EmittedSection(text, null));
    }

    private static string GetManagedName(CudaFunctionPlan function) =>
        function.Symbol.ToDisplayString(SymbolDisplayFormat.CSharpErrorMessageFormat);

    private static string EmitConstantArray(CudaConstantArrayPlan constant) =>
        EmitConstantArrayText(
            constant.ElementCType,
            constant.EmittedName,
            constant.Values.Length,
            CudaEmissionPlan.FormatConstantList(constant.Values, constant.ElementType),
            constant.IsDeviceMemory);

    private static string EmitConstantArrayText(
        string elementType,
        string name,
        int length,
        string list,
        bool isDeviceMemory)
    {
        var prefix = isDeviceMemory ? "__device__ " : "__device__ __constant__ ";
        var lengthText = length.ToString(CultureInfo.InvariantCulture);
        var totalLength = prefix.Length + elementType.Length + 1 + name.Length + 1 + lengthText.Length + 4 + list.Length + 1;
        return string.Create(
            totalLength,
            (prefix, elementType, name, lengthText, list),
            static (destination, state) =>
            {
                var offset = 0;
                Copy(state.prefix, destination, ref offset);
                Copy(state.elementType, destination, ref offset);
                destination[offset++] = ' ';
                Copy(state.name, destination, ref offset);
                destination[offset++] = '[';
                Copy(state.lengthText, destination, ref offset);
                Copy("] = ", destination, ref offset);
                Copy(state.list, destination, ref offset);
                destination[offset] = ';';
            });
    }

    private static string EmitStructForwardDeclarations(CudaStructPlan[] structures)
    {
        var totalLength = structures.Length - 1;
        foreach (var structure in structures)
        {
            totalLength += (CudaEmissionPlan.IsUnionStruct(structure) ? 6 : 7) +
                structure.EmittedName.Length + 1;
        }
        return string.Create(totalLength, structures, static (destination, items) =>
        {
            var offset = 0;
            for (var index = 0; index < items.Length; index++)
            {
                if (index > 0)
                    destination[offset++] = '\n';
                var structure = items[index];
                Copy(CudaEmissionPlan.IsUnionStruct(structure) ? "union " : "struct ", destination, ref offset);
                Copy(structure.EmittedName, destination, ref offset);
                destination[offset++] = ';';
            }
        });
    }

    private string EmitMappedStruct(CudaStructPlan structure)
    {
        var output = scratch;
        output.Clear();
        AppendLineDirectivePrefix(output, structure.Syntax.GetLocation());
        if (structure.Layout is { Pack: not 8 } packedLayout)
        {
            output.Append("#pragma pack(push, ");
            AppendInt(output, packedLayout.Pack);
            output.Append(")\n");
        }
        output.Append(CudaEmissionPlan.IsUnionStruct(structure) ? "union " : "struct ");
        if (plan.TryGetFunctionsStructAlign(structure, out var cudaAlign))
        {
            output.Append("__align__(");
            AppendInt(output, cudaAlign);
            output.Append(") ");
        }
        else if (structure.Layout is { IsExplicit: true } explicitLayout)
        {
            output.Append("alignas(");
            AppendInt(output, explicitLayout.Alignment);
            output.Append(") ");
        }
        output.Append(structure.EmittedName).Append("\n{\n");
        EmitStructMembers(output, structure);
        output.Append("};");
        if (structure.Layout is { Pack: not 8 })
            output.Append("\n#pragma pack(pop)");
        if (structure.Layout is { } layout &&
            (plan.HasInlineArrayLayout(structure) || plan.RequiresAbiLayout(structure)))
        {
            EmitStructLayoutAssertions(output, structure, layout);
        }
        return output.ToString();
    }

    private void EmitStructMembers(StringBuilder output, CudaStructPlan structure)
    {
        if (structure.Layout is { IsExplicit: true } rawLayout && !CudaEmissionPlan.IsUnionStruct(structure))
        {
            output.Append("    unsigned char csharp2cuda_storage[");
            AppendInt(output, rawLayout.Size);
            output.Append("];\n");
            return;
        }
        foreach (var member in structure.StorageMembers)
        {
            output.Append("    ");
            if (plan.HasNoUniqueAddress(member.Symbol))
                output.Append("[[no_unique_address]] ");
            output.Append(plan.FormatType(member.ElementType, false, member.TypeLocation))
                .Append(' ')
                .Append(plan.GetIdentifier(member.Symbol));
            if (member.InlineArrayLength > 0)
            {
                output.Append('[');
                AppendInt(output, member.InlineArrayLength);
                output.Append(']');
            }
            output.Append(";\n");
        }
    }

    private bool EmitsOffsetAssertions(CudaStructPlan structure) =>
        structure.Layout is { IsExplicit: false, Fields.Length: > 0 } &&
        (plan.HasInlineArrayLayout(structure) || plan.RequiresAbiLayout(structure));

    private void EmitStructLayoutAssertions(
        StringBuilder output,
        CudaStructPlan structure,
        CudaStructLayout layout)
    {
        output.Append("\nstatic_assert(sizeof(")
            .Append(structure.EmittedName)
            .Append(") == ");
        AppendInt(output, layout.Size);
        output.Append(", \"CUDA structure size mismatch\");\nstatic_assert(alignof(")
            .Append(structure.EmittedName)
            .Append(") == ");
        AppendInt(output, layout.Alignment);
        output.Append(", \"CUDA structure alignment mismatch\");\n");
        if (layout.IsExplicit)
            return;
        foreach (var field in layout.Fields)
        {
            output.Append("static_assert(CSHARP2CUDA_OFFSETOF(")
                .Append(structure.EmittedName)
                .Append(", ")
                .Append(plan.GetIdentifier(field.Member.Symbol))
                .Append(") == ");
            AppendInt(output, field.Offset);
            output.Append(", \"CUDA structure field offset mismatch\");\n");
        }
    }

    private string[] EmitPrototypesAndHeaders(
        List<EmittedSection> sections,
        CudaFunctionPlan[] prototypes,
        int functionCount,
        ref bool usesArrayViews)
    {
        if (prototypes.Length == 0)
            return [];
        var headers = new string[functionCount];
        var functionIndex = 0;
        foreach (var function in prototypes)
        {
            var (prototype, header) = EmitFunctionPrototypeAndHeader(
                function,
                includeHeader: !function.IsExternal);
            AddSection(sections, prototype, ref usesArrayViews);
            if (header is not null)
                headers[functionIndex++] = header;
        }
        return headers;
    }

    private (string Prototype, string? Header) EmitFunctionPrototypeAndHeader(
        CudaFunctionPlan function,
        bool includeHeader)
    {
        var output = scratch;
        output.Clear();
        AppendLineDirectivePrefix(output, function.Syntax.GetLocation());
        EmitFunctionHeader(output, function);
        output.Append(';');
        var prototype = output.ToString();
        if (!includeHeader)
            return (prototype, null);
        output[^1] = '\n';
        return (prototype, output.ToString());
    }

    private void EmitFunctions(
        List<EmittedSection> sections,
        CudaFunctionPlan[] functions,
        string[] headers,
        ref bool usesArrayViews)
    {
        if (functions.Length == 0)
            return;
        if (functions.Length < 4)
        {
            EmitFunctionsSequential(sections, functions, headers, ref usesArrayViews);
            return;
        }

        var needArrayViewScan = !usesArrayViews && !plan.UsesArrayViews;
        var foundArrayViews = false;
        var emittedSections = new EmittedSection[functions.Length];
        Parallel.For(
            0,
            functions.Length,
            () => new CudaCppBodyEmitter(sourceMapper, options.EmitLineDirectives),
            (index, _, bodyEmitter) =>
            {
                var body = functions[index].Body;
                if (body is null)
                {
                    emittedSections[index] = new EmittedSection(headers[index], null);
                    return bodyEmitter;
                }
                var checkArrayViews = needArrayViewScan && !Volatile.Read(ref foundArrayViews);
                var emission = bodyEmitter.Emit(body, checkArrayViews);
                if (emission.UsesArrayViews)
                    Volatile.Write(ref foundArrayViews, true);
                emittedSections[index] = new EmittedSection(
                    headers[index],
                    emission.Source.Length == 0 ? null : emission.Source);
                return bodyEmitter;
            },
            static bodyEmitter => bodyEmitter.Release());
        if (foundArrayViews)
            usesArrayViews = true;
        sections.AddRange(emittedSections);
    }

    private void EmitFunctionsSequential(
        List<EmittedSection> sections,
        CudaFunctionPlan[] functions,
        string[] headers,
        ref bool usesArrayViews)
    {
        var bodyEmitter = new CudaCppBodyEmitter(sourceMapper, options.EmitLineDirectives);
        try
        {
            for (var index = 0; index < functions.Length; index++)
            {
                var body = functions[index].Body;
                if (body is null)
                {
                    sections.Add(new EmittedSection(headers[index], null));
                    continue;
                }
                var checkArrayViews = !usesArrayViews && !plan.UsesArrayViews;
                var emission = bodyEmitter.Emit(body, checkArrayViews);
                if (emission.UsesArrayViews)
                    usesArrayViews = true;
                sections.Add(new EmittedSection(
                    headers[index],
                    emission.Source.Length == 0 ? null : emission.Source));
            }
        }
        finally
        {
            bodyEmitter.Release();
        }
    }

    private static string JoinSections(List<string> preamble, List<EmittedSection> sections)
    {
        var totalCount = preamble.Count + sections.Count;
        if (totalCount == 0)
            return string.Empty;

        const int separatorLength = 2;
        var totalLength = separatorLength * (totalCount - 1);
        foreach (ref readonly var item in CollectionsMarshal.AsSpan(preamble))
            totalLength += item.Length;
        foreach (ref readonly var section in CollectionsMarshal.AsSpan(sections))
        {
            totalLength += section.First.Length;
            if (section.Second is { } second)
                totalLength += second.Length;
        }

        return string.Create(totalLength, (preamble, sections), static (destination, state) =>
        {
            var offset = 0;
            var hasWritten = false;
            foreach (ref readonly var item in CollectionsMarshal.AsSpan(state.preamble))
            {
                if (hasWritten)
                {
                    destination[offset++] = '\n';
                    destination[offset++] = '\n';
                }
                item.AsSpan().CopyTo(destination[offset..]);
                offset += item.Length;
                hasWritten = true;
            }
            foreach (ref readonly var section in CollectionsMarshal.AsSpan(state.sections))
            {
                if (hasWritten)
                {
                    destination[offset++] = '\n';
                    destination[offset++] = '\n';
                }
                section.First.AsSpan().CopyTo(destination[offset..]);
                offset += section.First.Length;
                if (section.Second is { } second)
                {
                    second.AsSpan().CopyTo(destination[offset..]);
                    offset += second.Length;
                }
                hasWritten = true;
            }
        });
    }

    private string EmitMappedDeviceVariable(CudaDeviceVariablePlan variable)
    {
        var output = scratch;
        output.Clear();
        AppendLineDirectivePrefix(output, variable.Declaration.GetLocation());
        var qualifier = variable.Kind switch
        {
            CudaDeviceVariableKind.Device => "__device__",
            CudaDeviceVariableKind.Managed => "__device__ __managed__",
            CudaDeviceVariableKind.TileMemory => "__tile__",
            _ => "__device__ __constant__"
        };
        output.Append(qualifier)
            .Append(' ')
            .Append(variable.CudaType)
            .Append(' ')
            .Append(variable.EmittedName);
        if (variable.IsArray)
        {
            output.Append('[');
            AppendInt(output, variable.ArrayLength);
            output.Append(']');
        }
        if (variable.InitializerLiteral is { } literal)
            output.Append(" = ").Append(literal);
        output.Append(';');
        return output.ToString();
    }

    private void EmitFunctionHeader(StringBuilder output, CudaFunctionPlan function)
    {
        var templateOrdinals = plan.GetTemplateParameterOrdinals(function);
        EmitFunctionPragmas(output, function);
        EmitTemplateParameterList(output, function, templateOrdinals);
        EmitFunctionKindQualifiers(output, function);

        var signature = GetSignature(function);
        output.Append(signature.ReturnType).Append(' ');
        EmitKernelLaunchQualifiers(output, function);
        output.Append(function.EmittedName).Append('(');
        var parameterOffset = function.HasInstance ? 1 : 0;
        var symbolParameters = function.Symbol.Parameters;
        var symbolParamIndex = 0;
        for (var index = 0; index < signature.Parameters.Length; index++)
        {
            WriteParameterStart(output, signature.Multiline, index > 0);
            IParameterSymbol? parameter = null;
            if (index >= parameterOffset)
            {
                while (symbolParamIndex < symbolParameters.Length &&
                    !templateOrdinals.IsEmpty &&
                    templateOrdinals.Contains(symbolParameters[symbolParamIndex].Ordinal))
                {
                    symbolParamIndex++;
                }
                if (symbolParamIndex < symbolParameters.Length)
                    parameter = symbolParameters[symbolParamIndex++];
            }
            var isGridConstant = parameter is not null && plan.IsGridConstantParameter(function, parameter);
            var isPointer = parameter?.Type is IPointerTypeSymbol;
            if (isGridConstant && !isPointer)
                output.Append("const __grid_constant__ ");
            output.Append(signature.Parameters[index].CudaType);
            if (isGridConstant && isPointer)
                output.Append(" const __grid_constant__");
            if (isPointer &&
                plan.HasAttribute(parameter!, CudaEmissionPlan.RestrictAttributeName))
            {
                output.Append(" __restrict__");
            }
            output.Append(' ').Append(signature.Parameters[index].Name);
        }
        output.Append(')');
    }

    private static void EmitFunctionKindQualifiers(StringBuilder output, CudaFunctionPlan function)
    {
        if (function.Kind == CudaFunctionKind.Device)
        {
            EmitCutileHints(output, function);
            output.Append(function.IsTile ? "__tile__ " : "__device__ ");
            switch (function.Inlining)
            {
                case CudaDeviceInlining.ForceInline:
                    output.Append("__forceinline__ ");
                    break;
                case CudaDeviceInlining.InlineHint:
                    output.Append("__inline_hint__ ");
                    break;
                case CudaDeviceInlining.NoInline:
                    output.Append("__noinline__ ");
                    break;
                case CudaDeviceInlining.None:
                    break;
            }
            if (function.IsNvPure)
                output.Append("__nv_pure__ ");
            return;
        }
        if (function.ExternC)
        {
            output.Append("extern \"C\"")
                .Append(function.CutileHints.IsEmpty ? ' ' : '\n');
        }
        EmitCutileHints(output, function);
        output.Append(function.IsTile ? "__tile_global__ " : "__global__ ");
    }

    private static void EmitCutileHints(StringBuilder output, CudaFunctionPlan function)
    {
        for (var index = 0; index < function.CutileHints.Length; index++)
        {
            var hint = function.CutileHints[index];
            output.Append("[[cutile::hint(");
            AppendInt(output, hint.Arch);
            if (hint.NumCtaInCga != 0)
            {
                output.Append(", num_cta_in_cga=");
                AppendInt(output, hint.NumCtaInCga);
            }
            if (hint.Occupancy != 0)
            {
                output.Append(", occupancy=");
                AppendInt(output, hint.Occupancy);
            }
            if (hint.NumWorkerWarpsPerCta != 0)
            {
                output.Append(", num_worker_warps_per_cta=");
                AppendInt(output, hint.NumWorkerWarpsPerCta);
            }
            if (hint.Latency != 0)
            {
                output.Append(", latency=");
                AppendInt(output, hint.Latency);
            }
            if (hint.HasAllowTma)
                output.Append(hint.AllowTma ? ", allow_tma=true" : ", allow_tma=false");
            output.Append(")]]\n");
        }
    }

    private void EmitTemplateParameterList(
        StringBuilder output,
        CudaFunctionPlan function,
        ImmutableArray<int> ordinals)
    {
        if (ordinals.IsEmpty)
            return;
        output.Append("template<");
        for (var index = 0; index < ordinals.Length; index++)
        {
            if (index > 0)
                output.Append(", ");
            var parameter = function.Symbol.Parameters[ordinals[index]];
            output.Append(plan.FormatType(
                parameter.Type,
                false,
                function.Syntax.ParameterList.Parameters[parameter.Ordinal].Type?.GetLocation() ??
                    function.Syntax.Identifier.GetLocation()))
                .Append(' ')
                .Append(plan.GetIdentifier(parameter));
        }
        output.Append(">\n");
    }

    private static void EmitFunctionPragmas(StringBuilder output, CudaFunctionPlan function)
    {
        if (function.NvAbi is { } nvAbi)
        {
            output.Append("#pragma nv_abi");
            if (nvAbi.PreserveData is { } preserveData)
            {
                output.Append(" preserve_n_data(");
                AppendInt(output, preserveData);
                output.Append(')');
            }
            if (nvAbi.PreserveControl is { } preserveControl)
            {
                output.Append(" preserve_n_control(");
                AppendInt(output, preserveControl);
                output.Append(')');
            }
            output.Append('\n');
        }
        if (function.IsMmaThroughput)
            output.Append("#pragma nv_mma_throughput\n");
    }

    private static void EmitKernelLaunchQualifiers(StringBuilder output, CudaFunctionPlan function)
    {
        if (!function.LaunchBounds.IsEmpty)
        {
            output.Append("__launch_bounds__(");
            for (var index = 0; index < function.LaunchBounds.Length; index++)
            {
                if (index > 0)
                    output.Append(", ");
                AppendInt(output, function.LaunchBounds[index]);
            }
            output.Append(") ");
        }
        else if (function.MaxRegisters is { } registers)
        {
            output.Append("__maxnreg__(");
            AppendInt(output, registers);
            output.Append(") ");
        }
        if (function.ClusterDims is { } dims)
        {
            if (dims.IsEmpty)
            {
                output.Append("__cluster_dims__() ");
            }
            else
            {
                output.Append("__cluster_dims__(");
                AppendUInt(output, dims.X);
                output.Append(", ");
                AppendUInt(output, dims.Y);
                output.Append(", ");
                AppendUInt(output, dims.Z);
                output.Append(") ");
            }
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
        var multiline = IsMultilineParameterList(syntaxParameters);

        var parameterCapacity = (function.HasInstance ? 1 : 0) +
            syntaxParameters.Parameters.Count +
            function.Captures.Length;
        var parameters = ImmutableArray.CreateBuilder<(string CudaType, string Name)>(parameterCapacity);
        AddSignatureParameters(function, syntaxParameters, parameters);
        var signature = new CudaFunctionSignature(returnType, parameters.ToImmutable(), multiline);
        signatures.Add(function, signature);
        return signature;
    }

    private static bool IsMultilineParameterList(
        Microsoft.CodeAnalysis.CSharp.Syntax.ParameterListSyntax syntaxParameters)
    {
        if (syntaxParameters.SyntaxTree is { } tree)
        {
            var text = tree.GetText();
            var span = syntaxParameters.Span;
            var end = span.End;
            for (var index = span.Start; index < end; index++)
            {
                if (text[index] is '\n' or '\r')
                    return true;
            }
            return false;
        }

        var parameterText = syntaxParameters.ToString();
        return parameterText.Contains('\n', StringComparison.Ordinal) ||
            parameterText.Contains('\r', StringComparison.Ordinal);
    }

    private void AddSignatureParameters(
        CudaFunctionPlan function,
        Microsoft.CodeAnalysis.CSharp.Syntax.ParameterListSyntax syntaxParameters,
        ImmutableArray<(string CudaType, string Name)>.Builder parameters)
    {
        if (function.HasInstance)
        {
            var instanceType = (function.IsReadOnlyInstance ? "const " : string.Empty) +
                plan.FormatType(
                    function.Symbol.ContainingType,
                    false,
                    function.Syntax.Identifier.GetLocation()) + "*";
            parameters.Add((instanceType, "csharp2cuda_this"));
        }
        var templateOrdinals = plan.GetTemplateParameterOrdinals(function);
        for (var index = 0; index < syntaxParameters.Parameters.Count; index++)
        {
            if (templateOrdinals.Contains(index))
                continue;
            parameters.Add((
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
            parameters.Add((captureType, capture.EmittedName));
        }
    }

    private static void WriteParameterStart(StringBuilder output, bool multiline, bool hasPrevious)
    {
        if (hasPrevious)
            output.Append(',');
        if (multiline)
            output.Append("\n    ");
        else if (hasPrevious)
            output.Append(' ');
    }

    private void AppendLineDirectivePrefix(StringBuilder output, Location location)
    {
        if (!options.EmitLineDirectives)
            return;
        if (sourceMapper.Map(location) is not { } mapped)
            return;
        output.Append("#line ");
        AppendInt(output, mapped.SourceLine);
        output.Append(" \"")
            .Append(mapped.EscapedSourcePath)
            .Append("\"\n");
    }

    private string CreateMappedSection(string source, Location location)
    {
        if (!options.EmitLineDirectives)
            return source;

        if (sourceMapper.Map(location) is not { } mapped)
            return source;

        var lineText = mapped.SourceLine.ToString(CultureInfo.InvariantCulture);
        var totalLength = 6 + lineText.Length + 2 + mapped.EscapedSourcePath.Length + 2 + source.Length;
        return string.Create(
            totalLength,
            (lineText, mapped.EscapedSourcePath, source),
            static (destination, state) =>
            {
                var offset = 0;
                Copy("#line ", destination, ref offset);
                Copy(state.lineText, destination, ref offset);
                destination[offset++] = ' ';
                destination[offset++] = '"';
                Copy(state.EscapedSourcePath, destination, ref offset);
                destination[offset++] = '"';
                destination[offset++] = '\n';
                Copy(state.source, destination, ref offset);
            });
    }

    private static void AppendInt(StringBuilder target, int value)
    {
        Span<char> buffer = stackalloc char[11];
        if (value.TryFormat(buffer, out var written, default, CultureInfo.InvariantCulture))
            target.Append(buffer[..written]);
    }

    private static void AppendUInt(StringBuilder target, uint value)
    {
        Span<char> buffer = stackalloc char[10];
        if (value.TryFormat(buffer, out var written, default, CultureInfo.InvariantCulture))
            target.Append(buffer[..written]);
    }

    private static void Copy(string source, Span<char> destination, ref int offset)
    {
        source.AsSpan().CopyTo(destination[offset..]);
        offset += source.Length;
    }

    private static string NormalizeNewLines(string text)
    {
        var firstCarriageReturn = text.IndexOf('\r', StringComparison.Ordinal);
        if (firstCarriageReturn < 0)
            return text;

        var outputLength = text.Length;
        for (var index = firstCarriageReturn; index < text.Length; index++)
        {
            if (text[index] == '\r' && index + 1 < text.Length && text[index + 1] == '\n')
                outputLength--;
        }

        return string.Create(outputLength, (text, firstCarriageReturn), static (destination, state) =>
        {
            var source = state.text;
            var first = state.firstCarriageReturn;
            source.AsSpan(0, first).CopyTo(destination);
            var writeIndex = first;
            for (var readIndex = first; readIndex < source.Length; readIndex++)
            {
                var current = source[readIndex];
                if (current == '\r')
                {
                    if (readIndex + 1 < source.Length && source[readIndex + 1] == '\n')
                        readIndex++;
                    destination[writeIndex++] = '\n';
                }
                else
                {
                    destination[writeIndex++] = current;
                }
            }
        });
    }

    private readonly record struct EmittedSection(string First, string? Second);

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
