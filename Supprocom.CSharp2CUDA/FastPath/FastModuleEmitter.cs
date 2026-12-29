using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.Emission;

namespace Supprocom.CSharp2CUDA.FastPath;

internal static class FastModuleEmitter
{
    private const int ParallelLowerThreshold = 4;

    public static CudaTranspilationResult? TryEmit(
        FastModulePlan plan,
        CudaTranspilationOptions options)
    {
        var normalizedSourceRoot = options.SourceRoot is null
            ? null
            : Path.GetFullPath(options.SourceRoot);
        var pathCache = new Dictionary<string, MappedPath?>(StringComparer.Ordinal);
        var functions = CollectNonExternalFunctions(plan.OrderedFunctions);
        var functionPaths = ResolveFunctionPaths(functions, pathCache, normalizedSourceRoot);
        var lowered = TryLowerFunctions(plan, functions, functionPaths, options.EmitLineDirectives);
        if (lowered is null)
            return null;

        var sections = EmitAllSections(
            plan,
            functions,
            functionPaths,
            lowered,
            pathCache,
            normalizedSourceRoot,
            options.EmitLineDirectives,
            out var usesArrayViews);

        MergeLoweredMetadata(lowered, ref usesArrayViews, out var dotNetHelpers, out var systemHeaders);
        var preamble = BuildPreamble(
            functions.Length > 0,
            options.RequireExactMathOptions,
            usesArrayViews,
            dotNetHelpers,
            systemHeaders);
        var source = JoinSections(preamble, sections);
        return new CudaTranspilationResult(
            source,
            ImmutableArray<Diagnostic>.Empty,
            requestedOutputPath: null,
            entryPoints: plan.EntryPoints);
    }

    private static List<EmittedSection> EmitAllSections(
        FastModulePlan plan,
        FastMethodSymbol[] functions,
        MappedPath?[] functionPaths,
        FastLoweredFunction[] lowered,
        Dictionary<string, MappedPath?> pathCache,
        string? normalizedSourceRoot,
        bool emitLineDirectives,
        out bool usesArrayViews)
    {
        var sections = new List<EmittedSection>(
            plan.OrderedStructs.Length + plan.OrderedPrototypes.Length + functions.Length + 1);
        usesArrayViews = false;

        EmitStructSections(
            sections,
            plan.OrderedStructs,
            pathCache,
            normalizedSourceRoot,
            emitLineDirectives,
            ref usesArrayViews);
        EmitPrototypeSections(
            sections,
            plan.OrderedPrototypes,
            pathCache,
            normalizedSourceRoot,
            emitLineDirectives,
            ref usesArrayViews);
        EmitFunctionSections(
            sections,
            functions,
            functionPaths,
            lowered,
            emitLineDirectives,
            ref usesArrayViews);
        return sections;
    }

    private static FastMethodSymbol[] CollectNonExternalFunctions(FastMethodSymbol[] orderedFunctions)
    {
        var count = 0;
        for (var index = 0; index < orderedFunctions.Length; index++)
        {
            if (!orderedFunctions[index].IsExternal)
                count++;
        }

        if (count == orderedFunctions.Length)
            return orderedFunctions;
        if (count == 0)
            return [];

        var result = new FastMethodSymbol[count];
        var writeIndex = 0;
        for (var index = 0; index < orderedFunctions.Length; index++)
        {
            var method = orderedFunctions[index];
            if (!method.IsExternal)
                result[writeIndex++] = method;
        }

        return result;
    }

    private static MappedPath?[] ResolveFunctionPaths(
        FastMethodSymbol[] functions,
        Dictionary<string, MappedPath?> pathCache,
        string? normalizedSourceRoot)
    {
        if (functions.Length == 0)
            return [];

        var paths = new MappedPath?[functions.Length];
        for (var index = 0; index < functions.Length; index++)
            paths[index] = GetMappedPath(pathCache, normalizedSourceRoot, functions[index].FilePath);
        return paths;
    }

    private static FastLoweredFunction[]? TryLowerFunctions(
        FastModulePlan plan,
        FastMethodSymbol[] functions,
        MappedPath?[] mappedPaths,
        bool emitLineDirectives)
    {
        if (functions.Length == 0)
            return [];

        return functions.Length < ParallelLowerThreshold
            ? TryLowerFunctionsSequential(plan, functions, mappedPaths, emitLineDirectives)
            : TryLowerFunctionsParallel(plan, functions, mappedPaths, emitLineDirectives);
    }

    private static FastLoweredFunction[]? TryLowerFunctionsSequential(
        FastModulePlan plan,
        FastMethodSymbol[] functions,
        MappedPath?[] mappedPaths,
        bool emitLineDirectives)
    {
        var lowered = new FastLoweredFunction[functions.Length];
        for (var index = 0; index < functions.Length; index++)
        {
            var result = TryLowerSingleFunction(
                plan,
                functions[index],
                mappedPaths[index],
                emitLineDirectives);
            if (result is null)
                return null;
            lowered[index] = result;
        }

        return lowered;
    }

    private static FastLoweredFunction[]? TryLowerFunctionsParallel(
        FastModulePlan plan,
        FastMethodSymbol[] functions,
        MappedPath?[] mappedPaths,
        bool emitLineDirectives)
    {
        var lowered = new FastLoweredFunction[functions.Length];
        var failed = 0;
        _ = Parallel.For(0, functions.Length, (index, loopState) =>
        {
            if (Volatile.Read(ref failed) != 0)
            {
                loopState.Stop();
                return;
            }

            var result = TryLowerSingleFunction(
                plan,
                functions[index],
                mappedPaths[index],
                emitLineDirectives);
            if (result is null)
            {
                Volatile.Write(ref failed, 1);
                loopState.Stop();
                return;
            }

            lowered[index] = result;
        });

        return failed == 0 ? lowered : null;
    }

    private static FastLoweredFunction? TryLowerSingleFunction(
        FastModulePlan plan,
        FastMethodSymbol method,
        MappedPath? mappedPath,
        bool emitLineDirectives) =>
        FastLowerer.TryLowerFunction(
            plan,
            method,
            mappedPath?.Escaped ?? string.Empty,
            mappedPath?.Normalized ?? string.Empty,
            emitLineDirectives && mappedPath is not null);

    private static void EmitStructSections(
        List<EmittedSection> sections,
        FastStructSymbol[] structures,
        Dictionary<string, MappedPath?> pathCache,
        string? normalizedSourceRoot,
        bool emitLineDirectives,
        ref bool usesArrayViews)
    {
        if (structures.Length == 0)
            return;

        AddSection(sections, EmitStructForwardDeclarations(structures), ref usesArrayViews);
        for (var index = 0; index < structures.Length; index++)
        {
            var structure = structures[index];
            var mapped = GetMappedPath(pathCache, normalizedSourceRoot, structure.FilePath);
            var text = CreateMappedSection(
                EmitStruct(structure),
                mapped,
                structure.Declaration.Line,
                emitLineDirectives);
            AddSection(sections, text, ref usesArrayViews);
        }
    }

    private static void EmitPrototypeSections(
        List<EmittedSection> sections,
        FastMethodSymbol[] prototypes,
        Dictionary<string, MappedPath?> pathCache,
        string? normalizedSourceRoot,
        bool emitLineDirectives,
        ref bool usesArrayViews)
    {
        for (var index = 0; index < prototypes.Length; index++)
        {
            var prototype = prototypes[index];
            var mapped = GetMappedPath(pathCache, normalizedSourceRoot, prototype.FilePath);
            AddSection(
                sections,
                EmitFunctionPrototype(prototype, mapped, emitLineDirectives),
                ref usesArrayViews);
        }
    }

    private static void EmitFunctionSections(
        List<EmittedSection> sections,
        FastMethodSymbol[] functions,
        MappedPath?[] functionPaths,
        FastLoweredFunction[] lowered,
        bool emitLineDirectives,
        ref bool usesArrayViews)
    {
        for (var index = 0; index < functions.Length; index++)
        {
            var header = EmitFunctionHeaderSection(
                functions[index],
                functionPaths[index],
                emitLineDirectives);
            AddFunctionSection(sections, header, lowered[index].BodyCode, ref usesArrayViews);
        }
    }

    private static void MergeLoweredMetadata(
        FastLoweredFunction[] lowered,
        ref bool usesArrayViews,
        out HashSet<string>? dotNetHelpers,
        out HashSet<string>? systemHeaders)
    {
        dotNetHelpers = null;
        systemHeaders = null;
        for (var index = 0; index < lowered.Length; index++)
        {
            var item = lowered[index];
            if (item.UsesArrayViews)
                usesArrayViews = true;
            if (item.DotNetHelpers.Count > 0)
            {
                dotNetHelpers ??= new HashSet<string>(StringComparer.Ordinal);
                dotNetHelpers.UnionWith(item.DotNetHelpers);
            }

            if (item.SystemHeaders.Count > 0)
            {
                systemHeaders ??= new HashSet<string>(StringComparer.Ordinal);
                foreach (var header in item.SystemHeaders)
                    _ = systemHeaders.Add(NormalizeSystemHeader(header));
            }
        }
    }

    private static string NormalizeSystemHeader(string header) =>
        header.StartsWith('<') || header.StartsWith('"')
            ? header
            : $"<{header}>";

    private static List<string> BuildPreamble(
        bool hasFunctions,
        bool requireExactMathOptions,
        bool usesArrayViews,
        HashSet<string>? dotNetHelpers,
        HashSet<string>? systemHeaders)
    {
        var preamble = new List<string>(4);
        AddSystemHeaders(preamble, systemHeaders);
        if (hasFunctions)
        {
            if (requireExactMathOptions)
                preamble.Add(CudaModuleEmitter.GetFloatingPointConfigurationGuard());
            preamble.Add(CudaModuleEmitter.GetIntegerSemantics());
        }

        AddMathHelpers(preamble, dotNetHelpers);
        if (usesArrayViews)
            preamble.Add(CudaModuleEmitter.GetArrayViewTypes());

        return preamble;
    }

    private static void AddSystemHeaders(List<string> preamble, HashSet<string>? systemHeaders)
    {
        if (systemHeaders is not { Count: > 0 })
            return;

        var sortedHeaders = new List<string>(systemHeaders.Count);
        foreach (var header in systemHeaders)
            sortedHeaders.Add(header);
        sortedHeaders.Sort(StringComparer.Ordinal);
        foreach (ref readonly var header in CollectionsMarshal.AsSpan(sortedHeaders))
            preamble.Add($"#include {header}");
    }

    private static void AddMathHelpers(List<string> preamble, HashSet<string>? dotNetHelpers)
    {
        if (dotNetHelpers is not { Count: > 0 })
            return;

        var helpers = CudaModuleEmitter.GetMathHelpers();
        for (var index = 0; index < helpers.Length; index++)
        {
            var (name, source) = helpers[index];
            if (dotNetHelpers.Contains(name))
                preamble.Add(source);
        }
    }

    private static void AddSection(
        List<EmittedSection> sections,
        string text,
        ref bool usesArrayViews)
    {
        if (!usesArrayViews && text.Contains("array_view<", StringComparison.Ordinal))
            usesArrayViews = true;
        sections.Add(new EmittedSection(text, null));
    }

    private static void AddFunctionSection(
        List<EmittedSection> sections,
        string header,
        string body,
        ref bool usesArrayViews)
    {
        if (!usesArrayViews &&
            (header.Contains("array_view<", StringComparison.Ordinal) ||
             body.Contains("array_view<", StringComparison.Ordinal)))
        {
            usesArrayViews = true;
        }

        sections.Add(new EmittedSection(header, body.Length == 0 ? null : body));
    }

    private static string EmitStructForwardDeclarations(FastStructSymbol[] structures)
    {
        var output = new StringBuilder(structures.Length * 24);
        for (var index = 0; index < structures.Length; index++)
        {
            if (index > 0)
                output.Append('\n');
            output.Append("struct ");
            output.Append(structures[index].EmittedName);
            output.Append(';');
        }

        return output.ToString();
    }

    private static string EmitStruct(FastStructSymbol structure)
    {
        var output = new StringBuilder(64 + structure.Fields.Length * 32);
        output.Append("struct ");
        output.Append(structure.EmittedName);
        output.Append("\n{\n");
        for (var index = 0; index < structure.Fields.Length; index++)
        {
            var field = structure.Fields[index];
            output.Append("    ");
            output.Append(field.Type.FormatCudaType());
            output.Append(' ');
            output.Append(field.Name);
            output.Append(";\n");
        }

        output.Append("};");
        return output.ToString();
    }

    private static string EmitFunctionPrototype(
        FastMethodSymbol function,
        MappedPath? mappedPath,
        bool emitLineDirectives)
    {
        var output = new StringBuilder(128);
        EmitFunctionHeader(output, function);
        output.Append(';');
        return CreateMappedSection(
            output.ToString(),
            mappedPath,
            function.Declaration.SignatureLine,
            emitLineDirectives);
    }

    private static string EmitFunctionHeaderSection(
        FastMethodSymbol function,
        MappedPath? mappedPath,
        bool emitLineDirectives)
    {
        var output = new StringBuilder(128);
        EmitFunctionHeader(output, function);
        output.Append('\n');
        return CreateMappedSection(
            output.ToString(),
            mappedPath,
            function.Declaration.SignatureLine,
            emitLineDirectives);
    }

    private static void EmitFunctionHeader(StringBuilder output, FastMethodSymbol function)
    {
        EmitFunctionKindQualifiers(output, function);
        output.Append(function.ReturnType.FormatCudaType());
        output.Append(' ');
        EmitKernelLaunchQualifiers(output, function);
        output.Append(function.EmittedName);
        output.Append('(');
        var multiline = function.Declaration.IsMultilineParameterList;
        for (var index = 0; index < function.Parameters.Length; index++)
        {
            WriteParameterStart(output, multiline, index > 0);
            EmitFunctionParameter(output, function, function.Parameters[index]);
        }

        output.Append(')');
    }

    private static void EmitFunctionKindQualifiers(StringBuilder output, FastMethodSymbol function)
    {
        if (function.Kind == CudaFunctionKind.Device)
        {
            output.Append("__device__ ");
            if (function.ForceInline)
                output.Append("__forceinline__ ");
            else if (function.NoInline)
                output.Append("__noinline__ ");
            return;
        }

        if (function.ExternC)
            output.Append("extern \"C\" ");
        output.Append("__global__ ");
    }

    private static void EmitKernelLaunchQualifiers(StringBuilder output, FastMethodSymbol function)
    {
        if (!string.IsNullOrEmpty(function.LaunchBounds))
        {
            var bounds = function.LaunchBounds.TrimEnd();
            if (bounds.StartsWith("__launch_bounds__", StringComparison.Ordinal))
                output.Append(bounds);
            else
                output.Append("__launch_bounds__(").Append(bounds).Append(')');
            output.Append(' ');
        }
        else if (function.MaxRegisters is { } registers)
        {
            output.Append(CultureInfo.InvariantCulture, $"__maxnreg__({registers}) ");
        }
    }

    private static void EmitFunctionParameter(
        StringBuilder output,
        FastMethodSymbol function,
        FastParamSymbol parameter)
    {
        var isPointer = parameter.Type.IsPointer;
        var isGridConstant = function.Kind == CudaFunctionKind.Global &&
            parameter.RefKind == FastParamRefKind.In &&
            !parameter.Type.IsReadOnlySpan;
        var paramType = parameter.IsReadOnly && isPointer && !parameter.Type.IsReadOnlyPointee
            ? parameter.Type with { IsReadOnlyPointee = true }
            : parameter.Type;

        if (isGridConstant && !isPointer)
            output.Append("const __grid_constant__ ");
        else if (!isGridConstant && parameter.RefKind == FastParamRefKind.In)
            output.Append("const ");

        output.Append(paramType.FormatCudaType());

        if (isGridConstant && isPointer)
            output.Append(" const __grid_constant__");
        else if (!isGridConstant && parameter.RefKind != FastParamRefKind.None)
            output.Append('*');

        if (isPointer && parameter.IsRestrict)
            output.Append(" __restrict__");

        output.Append(' ');
        output.Append(parameter.Name);
    }

    private static void WriteParameterStart(StringBuilder output, bool multiline, bool hasPrevious)
    {
        if (hasPrevious)
            output.Append(',');
        if (multiline)
        {
            output.Append('\n');
            output.Append("    ");
        }
        else if (hasPrevious)
        {
            output.Append(' ');
        }
    }

    private static string CreateMappedSection(
        string source,
        MappedPath? mappedPath,
        int line,
        bool emitLineDirectives)
    {
        if (!emitLineDirectives || mappedPath is not { } mapped)
            return source;

        return string.Create(
            CultureInfo.InvariantCulture,
            $"#line {line} \"{mapped.Escaped}\"\n{source}");
    }

    private static MappedPath? GetMappedPath(
        Dictionary<string, MappedPath?> pathCache,
        string? normalizedSourceRoot,
        string rawPath)
    {
        if (string.IsNullOrWhiteSpace(rawPath))
            return null;

        if (pathCache.TryGetValue(rawPath, out var cached))
            return cached;

        var normalized = NormalizePath(rawPath, normalizedSourceRoot);
        var mapped = normalized.Length == 0
            ? (MappedPath?)null
            : new MappedPath(normalized, CudaSourcePathMapper.EscapeDirectivePath(normalized));
        pathCache.Add(rawPath, mapped);
        return mapped;
    }

    private static string NormalizePath(string path, string? normalizedSourceRoot)
    {
        try
        {
            var absolutePath = Path.IsPathFullyQualified(path)
                ? Path.GetFullPath(path)
                : normalizedSourceRoot is null
                    ? path
                    : Path.GetFullPath(Path.Combine(normalizedSourceRoot, path));
            path = normalizedSourceRoot is null
                ? absolutePath
                : Path.GetRelativePath(normalizedSourceRoot, absolutePath);
        }
        catch (Exception exception) when (
            exception is ArgumentException or NotSupportedException or PathTooLongException)
        {
            path = path.Trim();
        }

        var normalized = path.Replace('\\', '/');
        return ReplaceControlCharacters(normalized);
    }

    private static string ReplaceControlCharacters(string text)
    {
        var hasControl = false;
        for (var index = 0; index < text.Length; index++)
        {
            if (char.IsControl(text[index]))
            {
                hasControl = true;
                break;
            }
        }

        if (!hasControl)
            return text;

        return string.Create(text.Length, text, static (destination, source) =>
        {
            for (var index = 0; index < source.Length; index++)
            {
                var character = source[index];
                destination[index] = char.IsControl(character) ? '_' : character;
            }
        });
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

        return string.Create(
            totalLength,
            (preamble, sections),
            static (destination, state) => WriteJoinedSections(destination, state.preamble, state.sections));
    }

    private static void WriteJoinedSections(
        Span<char> destination,
        List<string> preamble,
        List<EmittedSection> sections)
    {
        var offset = 0;
        var hasWritten = false;
        foreach (ref readonly var item in CollectionsMarshal.AsSpan(preamble))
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

        foreach (ref readonly var section in CollectionsMarshal.AsSpan(sections))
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
    }

    private readonly record struct MappedPath(string Normalized, string Escaped);

    private readonly record struct EmittedSection(string First, string? Second);
}
