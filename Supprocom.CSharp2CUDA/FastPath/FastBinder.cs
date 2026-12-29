using System.Collections.Immutable;
using System.Globalization;
using System.Text;

namespace Supprocom.CSharp2CUDA.FastPath;

internal static class FastBinder
{
    private static readonly HashSet<string> AllowedNonStaticUsings = new(StringComparer.Ordinal)
    {
        "System",
        "Supprocom.CSharp2CUDA",
        "Supprocom.CSharp2CUDA.Functions",
        "System.Numerics",
        "System.Runtime.CompilerServices",
        "System.Runtime.InteropServices"
    };

    private static readonly HashSet<string> PureMathMethods = new(StringComparer.Ordinal)
    {
        "Abs",
        "BigMul",
        "BitDecrement",
        "BitIncrement",
        "Ceiling",
        "Clamp",
        "CopySign",
        "Floor",
        "FusedMultiplyAdd",
        "IEEERemainder",
        "ILogB",
        "Max",
        "MaxMagnitude",
        "Min",
        "MinMagnitude",
        "ReciprocalEstimate",
        "ReciprocalSqrtEstimate",
        "Round",
        "ScaleB",
        "Sign",
        "Sqrt",
        "Truncate"
    };

    private static readonly HashSet<string> PureBitConverterMethods = new(StringComparer.Ordinal)
    {
        "DoubleToInt64Bits",
        "DoubleToUInt64Bits",
        "Int32BitsToSingle",
        "Int64BitsToDouble",
        "SingleToInt32Bits",
        "SingleToUInt32Bits",
        "UInt32BitsToSingle",
        "UInt64BitsToDouble"
    };

    private static readonly HashSet<string> PureFloatStaticMethods = new(StringComparer.Ordinal)
    {
        "Abs",
        "Ceiling",
        "Clamp",
        "CopySign",
        "Floor",
        "FusedMultiplyAdd",
        "Hypot",
        "Ieee754Remainder",
        "ILogB",
        "IsFinite",
        "IsInfinity",
        "IsNaN",
        "IsNegative",
        "IsNegativeInfinity",
        "IsNormal",
        "IsPositiveInfinity",
        "IsSubnormal",
        "Max",
        "MaxNumber",
        "Min",
        "MinNumber",
        "RootN",
        "Round",
        "ScaleB",
        "Sign",
        "Sqrt",
        "Truncate"
    };

    private static readonly HashSet<string> PureCudaIntrinsics = new(StringComparer.Ordinal)
    {
        "__brev",
        "__brevll",
        "__clz",
        "__clzll",
        "__dadd_rn",
        "__ddiv_rn",
        "__dmul_rn",
        "__double_as_longlong",
        "__dsqrt_rn",
        "__dsub_rn",
        "__fadd_rn",
        "__fdiv_rn",
        "__ffs",
        "__ffsll",
        "__float_as_int",
        "__float_as_uint",
        "__fma_rn",
        "__fmaf_rn",
        "__fmul_rn",
        "__fsqrt_rn",
        "__fsub_rn",
        "__int_as_float",
        "__longlong_as_double",
        "__popc",
        "__popcll",
        "__uint_as_float",
        "abs",
        "acos",
        "acosf",
        "acosh",
        "acoshf",
        "asin",
        "asinf",
        "asinh",
        "asinhf",
        "atan",
        "atan2",
        "atan2f",
        "atanf",
        "atanh",
        "atanhf",
        "cbrt",
        "cbrtf",
        "ceil",
        "ceilf",
        "copysign",
        "copysignf",
        "cos",
        "cosf",
        "cosh",
        "coshf",
        "erf",
        "erfc",
        "erfcf",
        "erff",
        "exp",
        "exp10",
        "exp10f",
        "exp2",
        "exp2f",
        "expf",
        "expm1",
        "expm1f",
        "fabs",
        "fabsf",
        "floor",
        "floorf",
        "fma",
        "fmaf",
        "fmax",
        "fmaxf",
        "fmin",
        "fminf",
        "fmod",
        "fmodf",
        "hypot",
        "hypotf",
        "ilogb",
        "ilogbf",
        "isfinite",
        "isinf",
        "isnan",
        "ldexp",
        "ldexpf",
        "llabs",
        "llmax",
        "llmin",
        "log",
        "log10",
        "log10f",
        "log1p",
        "log1pf",
        "log2",
        "log2f",
        "logf",
        "max",
        "min",
        "nearbyint",
        "nearbyintf",
        "pow",
        "powf",
        "rint",
        "rintf",
        "round",
        "roundf",
        "rsqrt",
        "rsqrtf",
        "saturate",
        "signbit",
        "sin",
        "sinf",
        "sinh",
        "sinhf",
        "sqrt",
        "sqrtf",
        "tan",
        "tanf",
        "tanh",
        "tanhf",
        "trunc",
        "truncf",
        "ullmax",
        "ullmin",
        "umax",
        "umin"
    };

    public static FastModulePlan? TryBind(FastCompilationUnit[] units, CudaTranspilationOptions options)
    {
        if (units is null || units.Length == 0 || options is null || options.Specializations.Count > 0)
            return null;

        if (!TrySelectUnitsAndClasses(
                units, options, out var unitContexts, out var selectedClasses,
                out var hasStaticCudaCallsUsing, out var hasFunctionsUsing))
        {
            return null;
        }

        if (!TryBindStructs(
                unitContexts, selectedClasses, options.TranspileAttributedClassesOnly,
                out var orderedStructs, out var structsByName, out var scopeIndex))
        {
            return null;
        }

        if (!TryBindMethods(selectedClasses, scopeIndex, out var boundMethods) ||
            !TryFinalizeFunctions(
                boundMethods, structsByName, out var orderedFunctions, out var orderedPrototypes,
                out var functionsByName, out var entryPoints, out var boundStubChecks))
        {
            return null;
        }

        ComputePureFunctions(orderedFunctions, functionsByName, hasStaticCudaCallsUsing);
        if (!VerifyBoundStubPurity(boundStubChecks))
            return null;

        return new FastModulePlan(
            units, orderedStructs, structsByName, orderedFunctions, orderedPrototypes,
            functionsByName, new HashSet<string>(StringComparer.Ordinal), entryPoints,
            hasStaticCudaCallsUsing, hasFunctionsUsing);
    }

    private static bool TrySelectUnitsAndClasses(
        FastCompilationUnit[] units,
        CudaTranspilationOptions options,
        out UnitContext[] unitContexts,
        out SelectedClass[] selectedClasses,
        out bool hasStaticCudaCallsUsing,
        out bool hasFunctionsUsing)
    {
        unitContexts = [];
        selectedClasses = [];
        hasStaticCudaCallsUsing = false;
        hasFunctionsUsing = false;

        var contexts = new UnitContext[units.Length];
        var anyAttributedClass = false;
        List<SelectedClass> allClasses = [];
        var classFullNames = new HashSet<string>(StringComparer.Ordinal);

        for (var i = 0; i < units.Length; i++)
        {
            var unit = units[i];
            if (!TryValidateUnitUsings(unit.Usings, out var unitHasSystem, out var unitHasFunctions, ref hasStaticCudaCallsUsing, ref hasFunctionsUsing))
                return false;

            var context = new UnitContext(unit, unitHasSystem, unitHasFunctions);
            contexts[i] = context;
            if (!TryCollectUnitClasses(context, allClasses, classFullNames, ref anyAttributedClass))
                return false;
        }

        if (!TryValidateClassSelection(allClasses, anyAttributedClass, options.TranspileAttributedClassesOnly))
            return false;

        unitContexts = contexts;
        selectedClasses = [.. allClasses];
        return true;
    }

    private static bool TryValidateUnitUsings(
        FastUsingDirective[] usings,
        out bool unitHasSystem,
        out bool unitHasFunctions,
        ref bool hasStaticCudaCallsUsing,
        ref bool hasFunctionsUsing)
    {
        unitHasSystem = false;
        unitHasFunctions = false;

        for (var i = 0; i < usings.Length; i++)
        {
            var directive = usings[i];
            if (directive.IsStatic)
            {
                if (!string.Equals(directive.Target, "Supprocom.CSharp2CUDA.Functions.CudaCalls", StringComparison.Ordinal))
                    return false;
                hasStaticCudaCallsUsing = true;
                continue;
            }

            if (!AllowedNonStaticUsings.Contains(directive.Target))
                return false;

            if (string.Equals(directive.Target, "System", StringComparison.Ordinal))
            {
                unitHasSystem = true;
            }
            else if (string.Equals(directive.Target, "Supprocom.CSharp2CUDA.Functions", StringComparison.Ordinal))
            {
                unitHasFunctions = true;
                hasFunctionsUsing = true;
            }
        }

        return true;
    }

    private static bool TryCollectUnitClasses(
        UnitContext context,
        List<SelectedClass> allClasses,
        HashSet<string> classFullNames,
        ref bool anyAttributedClass)
    {
        var classes = context.Unit.Classes;
        for (var i = 0; i < classes.Length; i++)
        {
            var classDecl = classes[i];
            if (HasTranspileAttributeOnAnyMethod(classDecl.Methods))
                return false;

            if (!TryCheckClassAttributes(classDecl.Attributes, out var hasTranspileAttr))
                return false;

            if (hasTranspileAttr)
                anyAttributedClass = true;

            var fullName = string.IsNullOrEmpty(context.Unit.Namespace)
                ? classDecl.Name
                : string.Concat(context.Unit.Namespace, ".", classDecl.Name);
            if (!classFullNames.Add(fullName))
                return false;

            allClasses.Add(new SelectedClass(context, classDecl, hasTranspileAttr));
        }

        return true;
    }

    private static bool HasTranspileAttributeOnAnyMethod(FastMethodDecl[] methods)
    {
        for (var i = 0; i < methods.Length; i++)
        {
            var attrs = methods[i].Attributes;
            for (var j = 0; j < attrs.Length; j++)
            {
                if (string.Equals(NormalizeAttributeName(attrs[j].Name), "TranspileToCUDA", StringComparison.Ordinal))
                    return true;
            }
        }

        return false;
    }

    private static bool TryCheckClassAttributes(FastAttr[] attributes, out bool hasTranspileAttr)
    {
        hasTranspileAttr = false;
        for (var i = 0; i < attributes.Length; i++)
        {
            var attr = attributes[i];
            if (!string.Equals(NormalizeAttributeName(attr.Name), "TranspileToCUDA", StringComparison.Ordinal))
                return false;
            if (hasTranspileAttr || attr.Arguments.Length > 0)
                return false;
            hasTranspileAttr = true;
        }

        return true;
    }

    private static bool TryValidateClassSelection(
        List<SelectedClass> allClasses,
        bool anyAttributedClass,
        bool attributedClassesOnly)
    {
        if (allClasses.Count == 0)
            return false;

        if (attributedClassesOnly && !anyAttributedClass)
            return false;

        for (var i = 0; i < allClasses.Count; i++)
        {
            var item = allClasses[i];
            if (anyAttributedClass && !item.HasTranspileAttribute)
                return false;

            var decl = item.Declaration;
            if (!decl.IsStatic || !decl.IsUnsafe || decl.Fields.Length > 0)
                return false;
        }

        return true;
    }

    private static bool TryBindStructs(
        UnitContext[] unitContexts,
        SelectedClass[] selectedClasses,
        bool attributedClassesOnly,
        out FastStructSymbol[] orderedStructs,
        out Dictionary<string, FastStructSymbol> structsByName,
        out StructScopeIndex scopeIndex)
    {
        orderedStructs = [];
        structsByName = new Dictionary<string, FastStructSymbol>(StringComparer.Ordinal);
        scopeIndex = new StructScopeIndex();

        List<StructCandidate> candidates = [];
        if (!TryCollectStructCandidates(unitContexts, selectedClasses, attributedClassesOnly, candidates, scopeIndex))
            return false;

        var boundCandidates = new List<BoundStructCandidate>(candidates.Count);
        for (var i = 0; i < candidates.Count; i++)
        {
            if (!TryResolveStructCandidate(candidates[i], scopeIndex, out var symbol))
                return false;
            boundCandidates.Add(new BoundStructCandidate(candidates[i], symbol));
        }

        if (!TryMergeStructs(boundCandidates, out structsByName, out var emittedByName))
            return false;

        return TryOrderStructs(emittedByName, out orderedStructs);
    }

    private static bool TryCollectStructCandidates(
        UnitContext[] unitContexts,
        SelectedClass[] selectedClasses,
        bool attributedClassesOnly,
        List<StructCandidate> candidates,
        StructScopeIndex scopeIndex)
    {
        for (var i = 0; i < unitContexts.Length; i++)
        {
            var ctx = unitContexts[i];
            var topStructs = ctx.Unit.TopLevelStructs;
            if (attributedClassesOnly && topStructs.Length > 0)
                return false;

            for (var j = 0; j < topStructs.Length; j++)
            {
                if (!TryAddStructCandidate(topStructs[j], ctx, null, candidates, scopeIndex))
                    return false;
            }
        }

        for (var i = 0; i < selectedClasses.Length; i++)
        {
            var selected = selectedClasses[i];
            var nested = selected.Declaration.NestedStructs;
            for (var j = 0; j < nested.Length; j++)
            {
                if (!TryAddStructCandidate(nested[j], selected.UnitContext, selected.Declaration.Name, candidates, scopeIndex))
                    return false;
            }
        }

        return true;
    }

    private static bool TryAddStructCandidate(
        FastStructDecl decl,
        UnitContext ctx,
        string? containingClass,
        List<StructCandidate> candidates,
        StructScopeIndex scopeIndex)
    {
        if (containingClass is not null && string.Equals(decl.Name, containingClass, StringComparison.Ordinal))
            return false;

        if (!TryValidateStructDecl(decl, out var isExternal))
            return false;

        var candidate = new StructCandidate(
            decl,
            ctx.Unit.SourceFile.FilePath,
            ctx.Unit.Namespace,
            containingClass,
            isExternal,
            ctx.HasSystemUsing,
            ctx.HasFunctionsUsing);

        if (!scopeIndex.TryRegister(candidate))
            return false;

        candidates.Add(candidate);
        return true;
    }

    private static bool TryValidateStructDecl(FastStructDecl decl, out bool isExternal)
    {
        isExternal = false;
        if (!TryCheckStructAttributes(decl.Attributes, out isExternal))
            return false;

        if (!CudaIdentifier.IsValid(decl.Name) ||
            (!isExternal && CudaIdentifier.IsForExternalDeclarationsOnly(decl.Name)))
        {
            return false;
        }

        if (decl.Fields.Length == 0)
            return false;

        var fieldNames = new HashSet<string>(decl.Fields.Length, StringComparer.Ordinal);
        for (var i = 0; i < decl.Fields.Length; i++)
        {
            var field = decl.Fields[i];
            if (field.IsStatic || field.IsConst || field.Initializer is not null)
                return false;
            if (!CudaIdentifier.IsValid(field.Name) || CudaIdentifier.IsForExternalDeclarationsOnly(field.Name))
                return false;
            if (!fieldNames.Add(field.Name))
                return false;
        }

        return true;
    }

    private static bool TryCheckStructAttributes(FastAttr[] attributes, out bool isExternal)
    {
        isExternal = false;
        if (attributes.Length == 0)
            return true;

        if (attributes.Length > 1)
            return false;

        var attr = attributes[0];
        if (!string.Equals(NormalizeAttributeName(attr.Name), "CudaExternal", StringComparison.Ordinal))
            return false;
        if (attr.Arguments.Length > 0)
            return false;

        isExternal = true;
        return true;
    }

    private static bool TryResolveStructCandidate(
        StructCandidate candidate,
        StructScopeIndex scopeIndex,
        out FastStructSymbol symbol)
    {
        symbol = null!;
        var declFields = candidate.Declaration.Fields;
        var fields = new FastFieldSymbol[declFields.Length];
        var fieldsByName = new Dictionary<string, FastFieldSymbol>(declFields.Length, StringComparer.Ordinal);

        for (var i = 0; i < declFields.Length; i++)
        {
            var field = declFields[i];
            if (!TryResolveType(
                    field.Type,
                    candidate.Namespace,
                    candidate.ContainingClass,
                    candidate.HasSystemUsing,
                    candidate.HasFunctionsUsing,
                    scopeIndex,
                    out var fieldType,
                    out _))
            {
                return false;
            }

            if (fieldType.Kind == FastPrimitiveKind.Void && !fieldType.IsPointer)
                return false;

            var fieldSymbol = new FastFieldSymbol(field.Name, fieldType, field.Line);
            fields[i] = fieldSymbol;
            fieldsByName.Add(field.Name, fieldSymbol);
        }

        symbol = new FastStructSymbol(
            candidate.Declaration.Name,
            candidate.Declaration.Name,
            fields,
            fieldsByName,
            candidate.Declaration,
            candidate.FilePath);
        return true;
    }

    private static bool TryMergeStructs(
        List<BoundStructCandidate> boundCandidates,
        out Dictionary<string, FastStructSymbol> structsByName,
        out Dictionary<string, FastStructSymbol> emittedByName)
    {
        structsByName = new Dictionary<string, FastStructSymbol>(boundCandidates.Count, StringComparer.Ordinal);
        emittedByName = new Dictionary<string, FastStructSymbol>(boundCandidates.Count, StringComparer.Ordinal);

        var groups = new Dictionary<string, List<BoundStructCandidate>>(boundCandidates.Count, StringComparer.Ordinal);
        for (var i = 0; i < boundCandidates.Count; i++)
        {
            var entry = boundCandidates[i];
            if (!groups.TryGetValue(entry.Symbol.EmittedName, out var list))
            {
                list = [];
                groups.Add(entry.Symbol.EmittedName, list);
            }
            list.Add(entry);
        }

        foreach (var pair in groups)
        {
            if (!TryMergeStructGroup(pair.Key, pair.Value, structsByName, emittedByName))
                return false;
        }

        return true;
    }

    private static bool TryMergeStructGroup(
        string name,
        List<BoundStructCandidate> entries,
        Dictionary<string, FastStructSymbol> structsByName,
        Dictionary<string, FastStructSymbol> emittedByName)
    {
        BoundStructCandidate? definition = null;
        for (var i = 0; i < entries.Count; i++)
        {
            if (entries[i].Candidate.IsExternal)
                continue;
            if (definition is not null)
                return false;
            definition = entries[i];
        }

        if (definition is not null)
        {
            for (var i = 0; i < entries.Count; i++)
            {
                if (entries[i].Candidate.IsExternal &&
                    !ExternalViewMatchesDefinition(entries[i].Symbol, definition.Symbol))
                {
                    return false;
                }
            }

            structsByName.Add(name, definition.Symbol);
            emittedByName.Add(name, definition.Symbol);
            return true;
        }

        if (!TryMergeExternalOnlyStructs(entries, out var merged))
            return false;

        structsByName.Add(name, merged);
        return true;
    }

    private static bool ExternalViewMatchesDefinition(FastStructSymbol view, FastStructSymbol definition)
    {
        for (var i = 0; i < view.Fields.Length; i++)
        {
            var viewField = view.Fields[i];
            if (!definition.FieldsByName.TryGetValue(viewField.Name, out var defField))
                return false;
            if (viewField.Type != defField.Type)
                return false;
        }

        return true;
    }

    private static bool TryMergeExternalOnlyStructs(
        List<BoundStructCandidate> views,
        out FastStructSymbol merged)
    {
        merged = views[0].Symbol;
        if (views.Count == 1)
            return true;

        var fields = new List<FastFieldSymbol>(merged.Fields.Length);
        var fieldsByName = new Dictionary<string, FastFieldSymbol>(StringComparer.Ordinal);
        for (var i = 0; i < views.Count; i++)
        {
            var view = views[i].Symbol;
            for (var j = 0; j < view.Fields.Length; j++)
            {
                var field = view.Fields[j];
                if (!fieldsByName.TryGetValue(field.Name, out var existing))
                {
                    fieldsByName.Add(field.Name, field);
                    fields.Add(field);
                }
                else if (existing.Type != field.Type)
                {
                    return false;
                }
            }
        }

        merged = new FastStructSymbol(
            merged.Name,
            merged.EmittedName,
            [.. fields],
            fieldsByName,
            merged.Declaration,
            merged.FilePath);
        return true;
    }

    private static bool TryOrderStructs(
        Dictionary<string, FastStructSymbol> emittedByName,
        out FastStructSymbol[] orderedStructs)
    {
        if (emittedByName.Count == 0)
        {
            orderedStructs = [];
            return true;
        }

        var sorted = new FastStructSymbol[emittedByName.Count];
        var index = 0;
        foreach (var symbol in emittedByName.Values)
            sorted[index++] = symbol;

        Array.Sort(sorted, static (left, right) => string.CompareOrdinal(left.EmittedName, right.EmittedName));

        var ordered = new List<FastStructSymbol>(sorted.Length);
        var visited = new HashSet<string>(sorted.Length, StringComparer.Ordinal);
        var visiting = new HashSet<string>(StringComparer.Ordinal);

        for (var i = 0; i < sorted.Length; i++)
        {
            if (!TryVisitStruct(sorted[i], emittedByName, visited, visiting, ordered))
            {
                orderedStructs = [];
                return false;
            }
        }

        orderedStructs = [.. ordered];
        return true;
    }

    private static bool TryVisitStruct(
        FastStructSymbol structure,
        Dictionary<string, FastStructSymbol> emittedByName,
        HashSet<string> visited,
        HashSet<string> visiting,
        List<FastStructSymbol> ordered)
    {
        if (!visited.Add(structure.EmittedName))
            return true;

        visiting.Add(structure.EmittedName);
        var sortedFields = new FastFieldSymbol[structure.Fields.Length];
        Array.Copy(structure.Fields, sortedFields, structure.Fields.Length);
        Array.Sort(sortedFields, static (left, right) => string.CompareOrdinal(left.Name, right.Name));

        for (var i = 0; i < sortedFields.Length; i++)
        {
            var fieldType = sortedFields[i].Type;
            if (fieldType.IsPointer || !fieldType.IsStruct || fieldType.StructName is null)
                continue;
            if (!emittedByName.TryGetValue(fieldType.StructName, out var dependency))
                continue;
            if (visiting.Contains(dependency.EmittedName))
                return false;
            if (!TryVisitStruct(dependency, emittedByName, visited, visiting, ordered))
                return false;
        }

        visiting.Remove(structure.EmittedName);
        ordered.Add(structure);
        return true;
    }

    private static bool TryBindMethods(
        SelectedClass[] selectedClasses,
        StructScopeIndex scopeIndex,
        out BoundMethodEntry[] boundMethods)
    {
        List<BoundMethodEntry> list = [];
        for (var i = 0; i < selectedClasses.Length; i++)
        {
            var owner = selectedClasses[i];
            var methods = owner.Declaration.Methods;
            for (var j = 0; j < methods.Length; j++)
            {
                if (!TryBindMethod(owner, methods[j], scopeIndex, out var entry))
                {
                    boundMethods = [];
                    return false;
                }
                list.Add(entry);
            }
        }

        boundMethods = [.. list];
        return true;
    }

    private static bool TryBindMethod(
        SelectedClass owner,
        FastMethodDecl decl,
        StructScopeIndex scopeIndex,
        out BoundMethodEntry entry)
    {
        entry = null!;
        if (CudaIdentifier.ContainsNonAscii(decl.Name) ||
            !TryParseMethodAttributes(decl.Attributes, out var attrs) ||
            !ValidateMethodBodyShape(decl, attrs.IsExternal))
        {
            return false;
        }

        var emittedName = attrs.ChosenName ?? decl.Name;
        if (!IsValidMethodEmittedName(emittedName, attrs.IsExternal))
            return false;

        if (!TryResolveType(
                decl.ReturnType, owner.UnitContext.Unit.Namespace, owner.Declaration.Name,
                owner.UnitContext.HasSystemUsing, owner.UnitContext.HasFunctionsUsing,
                scopeIndex, out var returnType, out _))
        {
            return false;
        }

        if (attrs.Kind == CudaFunctionKind.Global && (returnType.Kind != FastPrimitiveKind.Void || returnType.IsPointer))
            return false;

        if (!TryBindParameters(owner, decl.Parameters, attrs.Kind, scopeIndex, out var parameters, out var managedParamTypes))
            return false;

        var symbol = new FastMethodSymbol(
            decl.Name, emittedName, attrs.Kind, attrs.IsExternal, attrs.EmitsDeclaration,
            attrs.ExternC, attrs.IsPure, returnType, parameters, decl,
            owner.UnitContext.Unit.SourceFile.FilePath, attrs.LaunchBounds,
            attrs.MaxRegisters, attrs.ForceInline, attrs.NoInline);

        entry = new BoundMethodEntry(symbol, owner, managedParamTypes);
        return true;
    }

    private static bool ValidateMethodBodyShape(FastMethodDecl decl, bool isExternal) =>
        isExternal
            ? decl.Body is null && decl.IsArrowThrowNotSupported
            : decl.Body is not null && !decl.IsArrowThrowNotSupported;

    private static bool IsValidMethodEmittedName(string emittedName, bool isExternal) =>
        CudaIdentifier.IsValid(emittedName) &&
        (isExternal ||
         (!CudaIdentifier.IsCudaMathName(emittedName) && !CudaIdentifier.IsForExternalDeclarationsOnly(emittedName)));

    private static bool TryParseMethodAttributes(FastAttr[] attributes, out MethodAttrInfo info)
    {
        info = new MethodAttrInfo();
        for (var i = 0; i < attributes.Length; i++)
        {
            if (!TryApplyMethodAttribute(attributes[i], info))
                return false;
        }

        return info.HasRole && ValidateMethodQualifiers(info);
    }

    private static bool TryApplyMethodAttribute(FastAttr attr, MethodAttrInfo info) =>
        NormalizeAttributeName(attr.Name) switch
        {
            "CudaGlobal" => TryParseGlobalAttr(attr, info),
            "CudaDevice" => TryParseDeviceAttr(attr, info),
            "CudaExternal" => TryParseExternalAttr(attr, info),
            "CudaExternalDevice" => TryParseExternalDeviceAttr(attr, info),
            "CudaLaunchBounds" => TryParseLaunchBoundsAttr(attr, info),
            "CudaMaxRegisters" => TryParseMaxRegistersAttr(attr, info),
            "MethodImpl" => TryParseMethodImplAttr(attr, info),
            _ => false
        };

    private static bool ValidateMethodQualifiers(MethodAttrInfo info)
    {
        var hasLaunchBounds = info.LaunchBounds is not null;
        var hasMaxRegisters = info.MaxRegisters.HasValue;
        if ((hasLaunchBounds && hasMaxRegisters) ||
            ((hasLaunchBounds || hasMaxRegisters) && info.Kind != CudaFunctionKind.Global) ||
            (info.ForceInline && info.NoInline))
        {
            return false;
        }

        return !((info.ForceInline || info.NoInline) && (info.Kind != CudaFunctionKind.Device || info.IsExternal));
    }

    private static bool TryParseGlobalAttr(FastAttr attr, MethodAttrInfo info)
    {
        if (info.HasRole)
            return false;

        info.HasRole = true;
        info.Kind = CudaFunctionKind.Global;
        info.ExternC = true;
        var seenName = false;
        var seenExternC = false;
        var seenTile = false;

        for (var i = 0; i < attr.Arguments.Length; i++)
        {
            if (!TryApplyGlobalArg(attr.Arguments[i], info, ref seenName, ref seenExternC, ref seenTile))
                return false;
        }

        return true;
    }

    private static bool TryApplyGlobalArg(
        FastAttrArg arg,
        MethodAttrInfo info,
        ref bool seenName,
        ref bool seenExternC,
        ref bool seenTile)
    {
        if (string.Equals(arg.Name, "Name", StringComparison.Ordinal) && !seenName)
        {
            if (!TryParseStringArg(arg, out var name))
                return false;
            info.ChosenName = name;
            seenName = true;
            return true;
        }

        if (string.Equals(arg.Name, "ExternC", StringComparison.Ordinal) && !seenExternC)
        {
            if (!TryParseBoolArg(arg, out var externC))
                return false;
            info.ExternC = externC;
            seenExternC = true;
            return true;
        }

        if (string.Equals(arg.Name, "Tile", StringComparison.Ordinal) && !seenTile)
        {
            if (!TryParseBoolArg(arg, out var tile) || tile)
                return false;
            seenTile = true;
            return true;
        }

        return false;
    }

    private static bool TryParseDeviceAttr(FastAttr attr, MethodAttrInfo info)
    {
        if (info.HasRole)
            return false;

        info.HasRole = true;
        info.Kind = CudaFunctionKind.Device;
        var seenName = false;
        var seenTile = false;

        for (var i = 0; i < attr.Arguments.Length; i++)
        {
            var arg = attr.Arguments[i];
            if (string.Equals(arg.Name, "Name", StringComparison.Ordinal) && !seenName)
            {
                if (!TryParseStringArg(arg, out var name))
                    return false;
                info.ChosenName = name;
                seenName = true;
            }
            else if (string.Equals(arg.Name, "Tile", StringComparison.Ordinal) && !seenTile)
            {
                if (!TryParseBoolArg(arg, out var tile) || tile)
                    return false;
                seenTile = true;
            }
            else
            {
                return false;
            }
        }

        return true;
    }

    private static bool TryParseExternalAttr(FastAttr attr, MethodAttrInfo info)
    {
        if (info.HasRole)
            return false;

        info.HasRole = true;
        info.Kind = CudaFunctionKind.External;
        info.IsExternal = true;
        var seenIsPure = false;

        for (var i = 0; i < attr.Arguments.Length; i++)
        {
            var arg = attr.Arguments[i];
            if (string.Equals(arg.Name, "IsPure", StringComparison.Ordinal) && !seenIsPure)
            {
                if (!TryParseBoolArg(arg, out var isPure))
                    return false;
                info.IsPure = isPure;
                seenIsPure = true;
            }
            else
            {
                return false;
            }
        }

        return true;
    }

    private static bool TryParseExternalDeviceAttr(FastAttr attr, MethodAttrInfo info)
    {
        if (info.HasRole)
            return false;

        info.HasRole = true;
        info.Kind = CudaFunctionKind.Device;
        info.IsExternal = true;
        info.EmitsDeclaration = true;
        var seenName = false;
        var seenIsPure = false;

        for (var i = 0; i < attr.Arguments.Length; i++)
        {
            var arg = attr.Arguments[i];
            if (string.Equals(arg.Name, "Name", StringComparison.Ordinal) && !seenName)
            {
                if (!TryParseStringArg(arg, out var name))
                    return false;
                info.ChosenName = name;
                seenName = true;
            }
            else if (string.Equals(arg.Name, "IsPure", StringComparison.Ordinal) && !seenIsPure)
            {
                if (!TryParseBoolArg(arg, out var isPure))
                    return false;
                info.IsPure = isPure;
                seenIsPure = true;
            }
            else
            {
                return false;
            }
        }

        return true;
    }

    private static bool TryParseLaunchBoundsAttr(FastAttr attr, MethodAttrInfo info)
    {
        if (info.LaunchBounds is not null || attr.Arguments.Length is < 1 or > 3)
            return false;

        var builder = new StringBuilder(16);
        for (var i = 0; i < attr.Arguments.Length; i++)
        {
            var arg = attr.Arguments[i];
            if (arg.Name is not null || !TryParsePositiveIntArg(arg, out var value))
                return false;
            if (i > 0)
                builder.Append(", ");
            builder.Append(value.ToString(CultureInfo.InvariantCulture));
        }

        info.LaunchBounds = builder.ToString();
        return true;
    }

    private static bool TryParseMaxRegistersAttr(FastAttr attr, MethodAttrInfo info)
    {
        if (info.MaxRegisters.HasValue || attr.Arguments.Length != 1)
            return false;

        var arg = attr.Arguments[0];
        if (arg.Name is not null || !TryParsePositiveIntArg(arg, out var value))
            return false;

        info.MaxRegisters = value;
        return true;
    }

    private static bool TryParseMethodImplAttr(FastAttr attr, MethodAttrInfo info)
    {
        if (info.HasMethodImpl || attr.Arguments.Length != 1)
            return false;

        info.HasMethodImpl = true;
        var arg = attr.Arguments[0];
        if (arg.Name is not null)
            return false;

        switch (arg.RawValue)
        {
            case "MethodImplOptions.AggressiveInlining":
            case "System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining":
            case "256":
                info.ForceInline = true;
                return true;
            case "MethodImplOptions.NoInlining":
            case "System.Runtime.CompilerServices.MethodImplOptions.NoInlining":
            case "8":
                info.NoInline = true;
                return true;
            default:
                return false;
        }
    }

    private static bool TryParseStringArg(FastAttrArg arg, out string? value)
    {
        value = null;
        if (arg.LiteralKind == FastLiteralKind.Null && string.Equals(arg.RawValue, "null", StringComparison.Ordinal))
            return true;

        var raw = arg.RawValue;
        if (raw.Length >= 2 && raw[0] == '"' && raw[^1] == '"')
        {
            var inner = raw[1..^1];
            if (inner.Contains('\\') || inner.Contains('"'))
                return false;
            value = inner;
            return true;
        }

        if (arg.LiteralKind is FastLiteralKind.Int or FastLiteralKind.UInt or FastLiteralKind.Long or
            FastLiteralKind.ULong or FastLiteralKind.Float or FastLiteralKind.Double or FastLiteralKind.Char)
        {
            return false;
        }

        if (raw.Length == 0 || raw.Contains('\\') || raw.Contains('"') ||
            string.Equals(raw, "true", StringComparison.Ordinal) ||
            string.Equals(raw, "false", StringComparison.Ordinal) ||
            string.Equals(raw, "null", StringComparison.Ordinal))
        {
            return false;
        }

        value = raw;
        return true;
    }

    private static bool TryParseBoolArg(FastAttrArg arg, out bool value)
    {
        value = false;
        if (arg.LiteralKind != FastLiteralKind.Bool)
            return false;
        if (string.Equals(arg.RawValue, "true", StringComparison.Ordinal))
        {
            value = true;
            return true;
        }
        return string.Equals(arg.RawValue, "false", StringComparison.Ordinal);
    }

    private static bool TryParsePositiveIntArg(FastAttrArg arg, out int value)
    {
        value = 0;
        if (arg.LiteralKind != FastLiteralKind.Int)
            return false;

        var text = arg.RawValue.Contains('_')
            ? arg.RawValue.Replace("_", string.Empty, StringComparison.Ordinal)
            : arg.RawValue;
        return int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out value) && value > 0;
    }

    private static bool TryBindParameters(
        SelectedClass owner,
        FastParamDecl[] paramDecls,
        CudaFunctionKind kind,
        StructScopeIndex scopeIndex,
        out FastParamSymbol[] parameters,
        out string[] managedParamTypes)
    {
        parameters = new FastParamSymbol[paramDecls.Length];
        managedParamTypes = new string[paramDecls.Length];
        var seenNames = new HashSet<string>(paramDecls.Length, StringComparer.Ordinal);

        for (var i = 0; i < paramDecls.Length; i++)
        {
            var param = paramDecls[i];
            if (!TryBindSingleParameter(owner, param, i, kind, scopeIndex, seenNames, out var symbol, out var managedType))
                return false;
            parameters[i] = symbol;
            managedParamTypes[i] = managedType;
        }

        return true;
    }

    private static bool TryBindSingleParameter(
        SelectedClass owner,
        FastParamDecl param,
        int ordinal,
        CudaFunctionKind kind,
        StructScopeIndex scopeIndex,
        HashSet<string> seenNames,
        out FastParamSymbol symbol,
        out string managedType)
    {
        symbol = null!;
        managedType = string.Empty;

        if (!CudaIdentifier.IsValid(param.Name) ||
            CudaIdentifier.IsForExternalDeclarationsOnly(param.Name) ||
            !seenNames.Add(param.Name) ||
            param.RefKind == FastParamRefKind.Out ||
            (kind == CudaFunctionKind.Global && param.RefKind != FastParamRefKind.None) ||
            !TryParseParamAttributes(param.Attributes, out var isReadOnly, out var isRestrict))
        {
            return false;
        }

        if (!TryResolveType(
                param.Type, owner.UnitContext.Unit.Namespace, owner.Declaration.Name,
                owner.UnitContext.HasSystemUsing, owner.UnitContext.HasFunctionsUsing,
                scopeIndex, out var paramType, out managedType))
        {
            return false;
        }

        if ((paramType.Kind == FastPrimitiveKind.Void && !paramType.IsPointer) ||
            (param.RefKind != FastParamRefKind.None && paramType.IsPointer) ||
            ((isReadOnly || isRestrict) && !paramType.IsPointer))
        {
            return false;
        }

        if (isReadOnly)
            paramType = paramType with { IsReadOnlyPointee = true };

        symbol = new FastParamSymbol(param.Name, paramType, param.RefKind, isReadOnly, isRestrict, ordinal);
        return true;
    }

    private static bool TryParseParamAttributes(
        FastAttr[] attributes,
        out bool isReadOnly,
        out bool isRestrict)
    {
        isReadOnly = false;
        isRestrict = false;

        for (var i = 0; i < attributes.Length; i++)
        {
            var attr = attributes[i];
            if (attr.Arguments.Length > 0)
                return false;

            var normalized = NormalizeAttributeName(attr.Name);
            if (string.Equals(normalized, "CudaReadOnly", StringComparison.Ordinal))
            {
                if (isReadOnly)
                    return false;
                isReadOnly = true;
            }
            else if (string.Equals(normalized, "CudaRestrict", StringComparison.Ordinal))
            {
                if (isRestrict)
                    return false;
                isRestrict = true;
            }
            else
            {
                return false;
            }
        }

        return true;
    }

    private static bool TryResolveType(
        FastTypeRef typeRef,
        string? currentNamespace,
        string? currentClass,
        bool hasSystemUsing,
        bool hasFunctionsUsing,
        StructScopeIndex scopeIndex,
        out FastType resolvedType,
        out string managedTypeName)
    {
        resolvedType = null!;
        managedTypeName = string.Empty;

        if (typeRef.IsReadOnlySpan || typeRef.TypeArgument is not null || typeRef.PointerDepth < 0)
            return false;

        if (!TryResolveBaseType(
                typeRef.Name,
                currentNamespace,
                currentClass,
                hasSystemUsing,
                hasFunctionsUsing,
                scopeIndex,
                out var baseType,
                out var baseManagedName))
        {
            return false;
        }

        if (typeRef.PointerDepth == 0)
        {
            resolvedType = baseType;
            managedTypeName = baseManagedName;
            return true;
        }

        resolvedType = baseType with { PointerDepth = typeRef.PointerDepth };
        managedTypeName = string.Concat(baseManagedName, new string('*', typeRef.PointerDepth));
        return true;
    }

    private static bool TryResolveBaseType(
        string name,
        string? currentNamespace,
        string? currentClass,
        bool hasSystemUsing,
        bool hasFunctionsUsing,
        StructScopeIndex scopeIndex,
        out FastType baseType,
        out string managedBaseName)
    {
        if (TryResolvePrimitive(name, hasSystemUsing, out baseType, out managedBaseName))
            return true;

        if (TryResolveFunctionsValueType(name, hasFunctionsUsing, out baseType, out managedBaseName))
            return true;

        if (scopeIndex.TryResolveVisible(name, currentNamespace, currentClass, out var structName, out managedBaseName))
        {
            baseType = new FastType(FastPrimitiveKind.Struct, StructName: structName);
            return true;
        }

        return false;
    }

    private static bool TryResolvePrimitive(
        string name,
        bool hasSystemUsing,
        out FastType type,
        out string managedName)
    {
        type = null!;
        managedName = string.Empty;

        var candidate = name;
        if (candidate.StartsWith("System.", StringComparison.Ordinal))
            candidate = candidate[7..];
        else if (!hasSystemUsing && candidate.Length > 0 && char.IsAsciiLetterUpper(candidate[0]))
            return false;

        (FastType? Type, string Name) matched = candidate switch
        {
            "void" => (FastType.VoidType, "void"),
            "bool" or "Boolean" => (FastType.BoolType, "bool"),
            "sbyte" or "SByte" => (FastType.SByteType, "sbyte"),
            "byte" or "Byte" => (FastType.ByteType, "byte"),
            "short" or "Int16" => (FastType.ShortType, "short"),
            "ushort" or "UInt16" => (FastType.UShortType, "ushort"),
            "char" or "Char" => (FastType.CharType, "char"),
            "int" or "Int32" => (FastType.IntType, "int"),
            "uint" or "UInt32" => (FastType.UIntType, "uint"),
            "long" or "Int64" => (FastType.LongType, "long"),
            "ulong" or "UInt64" => (FastType.ULongType, "ulong"),
            "float" or "Single" => (FastType.FloatType, "float"),
            "double" or "Double" => (FastType.DoubleType, "double"),
            _ => (null, string.Empty)
        };

        if (matched.Type is null)
            return false;

        type = matched.Type;
        managedName = matched.Name;
        return true;
    }

    private static bool TryResolveFunctionsValueType(
        string name,
        bool hasFunctionsUsing,
        out FastType type,
        out string managedName)
    {
        if ((hasFunctionsUsing && string.Equals(name, "uint3", StringComparison.Ordinal)) ||
            string.Equals(name, "Supprocom.CSharp2CUDA.Functions.uint3", StringComparison.Ordinal))
        {
            type = FastType.CudaUint3Type;
            managedName = "Supprocom.CSharp2CUDA.Functions.uint3";
            return true;
        }

        if ((hasFunctionsUsing && string.Equals(name, "dim3", StringComparison.Ordinal)) ||
            string.Equals(name, "Supprocom.CSharp2CUDA.Functions.dim3", StringComparison.Ordinal))
        {
            type = FastType.CudaDim3Type;
            managedName = "Supprocom.CSharp2CUDA.Functions.dim3";
            return true;
        }

        type = null!;
        managedName = string.Empty;
        return false;
    }

    private static bool TryFinalizeFunctions(
        BoundMethodEntry[] boundMethods,
        Dictionary<string, FastStructSymbol> structsByName,
        out FastMethodSymbol[] orderedFunctions,
        out FastMethodSymbol[] orderedPrototypes,
        out Dictionary<string, FastMethodSymbol> functionsByName,
        out ImmutableArray<CudaEntryPoint> entryPoints,
        out List<BoundStubPurityCheck> boundStubChecks)
    {
        orderedFunctions = [];
        orderedPrototypes = [];
        functionsByName = new Dictionary<string, FastMethodSymbol>(StringComparer.Ordinal);
        entryPoints = [];
        boundStubChecks = [];

        if (!TryDeduplicateBoundStubs(boundMethods, out var surviving, boundStubChecks))
            return false;

        if (surviving.Count == 0)
            return false;

        surviving.Sort(static (left, right) => string.CompareOrdinal(left.Symbol.EmittedName, right.Symbol.EmittedName));

        return TryBuildFunctionTables(
            surviving, structsByName, out orderedFunctions, out orderedPrototypes, out functionsByName, out entryPoints);
    }

    private static bool TryDeduplicateBoundStubs(
        BoundMethodEntry[] boundMethods,
        out List<BoundMethodEntry> surviving,
        List<BoundStubPurityCheck> boundStubChecks)
    {
        surviving = new List<BoundMethodEntry>(boundMethods.Length);
        var groups = new Dictionary<string, List<BoundMethodEntry>>(boundMethods.Length, StringComparer.Ordinal);
        for (var i = 0; i < boundMethods.Length; i++)
        {
            var item = boundMethods[i];
            if (!groups.TryGetValue(item.Symbol.EmittedName, out var list))
            {
                list = [];
                groups.Add(item.Symbol.EmittedName, list);
            }
            list.Add(item);
        }

        foreach (var list in groups.Values)
        {
            if (!TryResolveMethodGroup(list, surviving, boundStubChecks))
                return false;
        }

        return true;
    }

    private static bool TryResolveMethodGroup(
        List<BoundMethodEntry> entries,
        List<BoundMethodEntry> surviving,
        List<BoundStubPurityCheck> boundStubChecks)
    {
        if (entries.Count == 1)
        {
            surviving.Add(entries[0]);
            return true;
        }

        BoundMethodEntry? canonical = null;
        for (var i = 0; i < entries.Count; i++)
        {
            if (IsPlainExternal(entries[i].Symbol))
                continue;
            if (canonical is not null)
                return false;
            canonical = entries[i];
        }

        canonical ??= entries[0];
        for (var i = 0; i < entries.Count; i++)
        {
            var entry = entries[i];
            if (ReferenceEquals(entry, canonical))
                continue;
            if (!IsPlainExternal(entry.Symbol) || !MethodSignaturesMatch(entry.Symbol, canonical.Symbol))
                return false;
            boundStubChecks.Add(new BoundStubPurityCheck(canonical.Symbol, entry.Symbol.IsPure));
        }

        surviving.Add(canonical);
        return true;
    }

    private static bool IsPlainExternal(FastMethodSymbol method) =>
        method.IsExternal && !method.EmitsDeclaration;

    private static bool MethodSignaturesMatch(FastMethodSymbol stub, FastMethodSymbol target)
    {
        if (!string.Equals(stub.Name, target.Name, StringComparison.Ordinal))
            return false;
        if (stub.ReturnType != target.ReturnType)
            return false;
        if (stub.Parameters.Length != target.Parameters.Length)
            return false;

        for (var i = 0; i < stub.Parameters.Length; i++)
        {
            var left = stub.Parameters[i];
            var right = target.Parameters[i];
            if (left.RefKind != right.RefKind || left.Type != right.Type)
                return false;
        }

        return true;
    }

    private static bool TryBuildFunctionTables(
        List<BoundMethodEntry> surviving,
        Dictionary<string, FastStructSymbol> structsByName,
        out FastMethodSymbol[] orderedFunctions,
        out FastMethodSymbol[] orderedPrototypes,
        out Dictionary<string, FastMethodSymbol> functionsByName,
        out ImmutableArray<CudaEntryPoint> entryPoints)
    {
        orderedFunctions = new FastMethodSymbol[surviving.Count];
        functionsByName = new Dictionary<string, FastMethodSymbol>(surviving.Count, StringComparer.Ordinal);
        var prototypes = new List<FastMethodSymbol>(surviving.Count);
        var entries = ImmutableArray.CreateBuilder<CudaEntryPoint>();

        for (var i = 0; i < surviving.Count; i++)
        {
            var item = surviving[i];
            var method = item.Symbol;
            if (structsByName.ContainsKey(method.EmittedName))
                return false;
            if (!functionsByName.TryAdd(method.Name, method))
                return false;

            orderedFunctions[i] = method;
            if (!method.IsExternal || method.EmitsDeclaration)
                prototypes.Add(method);
            if (method.Kind == CudaFunctionKind.Global)
            {
                entries.Add(new CudaEntryPoint(
                    BuildManagedEntryName(item),
                    method.EmittedName));
            }
        }

        orderedPrototypes = [.. prototypes];
        entryPoints = entries.ToImmutable();
        return true;
    }

    private static string BuildManagedEntryName(BoundMethodEntry entry)
    {
        var builder = new StringBuilder(64);
        var ns = entry.Owner.UnitContext.Unit.Namespace;
        if (!string.IsNullOrEmpty(ns))
        {
            builder.Append(ns);
            builder.Append('.');
        }

        builder.Append(entry.Owner.Declaration.Name);
        builder.Append('.');
        builder.Append(entry.Symbol.Name);
        builder.Append('(');

        for (var i = 0; i < entry.ManagedParamTypeNames.Length; i++)
        {
            if (i > 0)
                builder.Append(", ");
            builder.Append(entry.ManagedParamTypeNames[i]);
        }

        builder.Append(')');
        return builder.ToString();
    }

    private static void ComputePureFunctions(
        FastMethodSymbol[] orderedFunctions,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing)
    {
        var unresolvedCounts = new Dictionary<FastMethodSymbol, int>(ReferenceEqualityComparer.Instance);
        var dependents = new Dictionary<FastMethodSymbol, List<FastMethodSymbol>>(ReferenceEqualityComparer.Instance);
        var worklist = new Queue<FastMethodSymbol>();

        for (var i = 0; i < orderedFunctions.Length; i++)
        {
            var method = orderedFunctions[i];
            if (method.IsExternal)
                continue;
            if (!TryCollectPurityDependencies(method, functionsByName, hasStaticCudaCallsUsing, out var dependencies))
                continue;

            RegisterPurityCandidate(method, dependencies, unresolvedCounts, dependents, worklist);
        }

        PropagatePurityWorklist(unresolvedCounts, dependents, worklist);
    }

    private static void RegisterPurityCandidate(
        FastMethodSymbol method,
        HashSet<FastMethodSymbol>? dependencies,
        Dictionary<FastMethodSymbol, int> unresolvedCounts,
        Dictionary<FastMethodSymbol, List<FastMethodSymbol>> dependents,
        Queue<FastMethodSymbol> worklist)
    {
        var remaining = 0;
        if (dependencies is not null)
        {
            foreach (var dependency in dependencies)
            {
                if (dependency.IsPure)
                    continue;
                remaining++;
                if (!dependents.TryGetValue(dependency, out var callers))
                {
                    callers = [];
                    dependents.Add(dependency, callers);
                }
                callers.Add(method);
            }
        }

        if (remaining == 0)
        {
            method.IsPure = true;
            worklist.Enqueue(method);
        }
        else
        {
            unresolvedCounts[method] = remaining;
        }
    }

    private static void PropagatePurityWorklist(
        Dictionary<FastMethodSymbol, int> unresolvedCounts,
        Dictionary<FastMethodSymbol, List<FastMethodSymbol>> dependents,
        Queue<FastMethodSymbol> worklist)
    {
        while (worklist.Count > 0)
        {
            var pureMethod = worklist.Dequeue();
            if (!dependents.TryGetValue(pureMethod, out var callers))
                continue;

            for (var i = 0; i < callers.Count; i++)
            {
                var caller = callers[i];
                var nextCount = unresolvedCounts[caller] - 1;
                unresolvedCounts[caller] = nextCount;
                if (nextCount == 0 && !caller.IsPure)
                {
                    caller.IsPure = true;
                    worklist.Enqueue(caller);
                }
            }
        }
    }

    private static bool VerifyBoundStubPurity(List<BoundStubPurityCheck> checks)
    {
        for (var i = 0; i < checks.Count; i++)
        {
            if (checks[i].Canonical.IsPure != checks[i].StubIsPure)
                return false;
        }

        return true;
    }

    private static bool TryCollectPurityDependencies(
        FastMethodSymbol method,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing,
        out HashSet<FastMethodSymbol>? dependencies)
    {
        dependencies = null;
        if (method.Declaration.Body is null || method.ReturnType.IsPointer || method.ReturnType.IsReadOnlySpan)
            return false;

        var ownVars = new HashSet<string>(method.Parameters.Length, StringComparer.Ordinal);
        for (var i = 0; i < method.Parameters.Length; i++)
        {
            var param = method.Parameters[i];
            if (param.RefKind != FastParamRefKind.None || param.Type.IsPointer || param.Type.IsReadOnlySpan)
                return false;
            ownVars.Add(param.Name);
        }

        return TryInspectPurityStmt(
            method.Declaration.Body,
            ownVars,
            functionsByName,
            hasStaticCudaCallsUsing,
            ref dependencies);
    }

    private static bool TryInspectPurityStmt(
        FastStmt stmt,
        HashSet<string> ownVars,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing,
        ref HashSet<FastMethodSymbol>? dependencies) =>
        stmt switch
        {
            FastEmptyStmt or FastBreakStmt or FastContinueStmt => true,
            FastBlockStmt block => TryInspectPurityStmtArray(block.Statements, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastLocalDeclStmt localDecl => TryInspectPurityLocalDecl(localDecl, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastExprStmt exprStmt => TryInspectPurityExpr(exprStmt.Expression, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastReturnStmt retStmt => retStmt.Expression is null || TryInspectPurityExpr(retStmt.Expression, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastIfStmt ifStmt =>
                TryInspectPurityExpr(ifStmt.Condition, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies) &&
                TryInspectPurityStmt(ifStmt.ThenBranch, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies) &&
                (ifStmt.ElseBranch is null || TryInspectPurityStmt(ifStmt.ElseBranch, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies)),
            FastWhileStmt whileStmt =>
                TryInspectPurityExpr(whileStmt.Condition, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies) &&
                TryInspectPurityStmt(whileStmt.Body, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastDoWhileStmt doWhile =>
                TryInspectPurityStmt(doWhile.Body, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies) &&
                TryInspectPurityExpr(doWhile.Condition, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastForStmt forStmt => TryInspectPurityForStmt(forStmt, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastSwitchStmt switchStmt => TryInspectPuritySwitchStmt(switchStmt, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            _ => false
        };

    private static bool TryInspectPurityStmtArray(
        FastStmt[] statements,
        HashSet<string> ownVars,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing,
        ref HashSet<FastMethodSymbol>? dependencies)
    {
        for (var i = 0; i < statements.Length; i++)
        {
            if (!TryInspectPurityStmt(statements[i], ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
                return false;
        }

        return true;
    }

    private static bool TryInspectPurityLocalDecl(
        FastLocalDeclStmt localDecl,
        HashSet<string> ownVars,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing,
        ref HashSet<FastMethodSymbol>? dependencies)
    {
        for (var i = 0; i < localDecl.Declarators.Length; i++)
        {
            var decl = localDecl.Declarators[i];
            if (decl.Initializer is not null &&
                !TryInspectPurityExpr(decl.Initializer, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
            {
                return false;
            }
            ownVars.Add(decl.Name);
        }

        return true;
    }

    private static bool TryInspectPurityForStmt(
        FastForStmt forStmt,
        HashSet<string> ownVars,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing,
        ref HashSet<FastMethodSymbol>? dependencies)
    {
        if (forStmt.Declaration is not null &&
            !TryInspectPurityLocalDecl(forStmt.Declaration, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
        {
            return false;
        }

        if (!TryInspectPurityExprArray(forStmt.Initializers, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
            return false;

        if (forStmt.Condition is not null &&
            !TryInspectPurityExpr(forStmt.Condition, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
        {
            return false;
        }

        if (!TryInspectPurityExprArray(forStmt.Incrementors, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
            return false;

        return TryInspectPurityStmt(forStmt.Body, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies);
    }

    private static bool TryInspectPuritySwitchStmt(
        FastSwitchStmt switchStmt,
        HashSet<string> ownVars,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing,
        ref HashSet<FastMethodSymbol>? dependencies)
    {
        if (!TryInspectPurityExpr(switchStmt.Expression, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
            return false;

        for (var i = 0; i < switchStmt.Sections.Length; i++)
        {
            var section = switchStmt.Sections[i];
            for (var j = 0; j < section.Labels.Length; j++)
            {
                var labelVal = section.Labels[j].Value;
                if (labelVal is not null &&
                    !TryInspectPurityExpr(labelVal, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
                {
                    return false;
                }
            }

            if (!TryInspectPurityStmtArray(section.Statements, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
                return false;
        }

        return true;
    }

    private static bool TryInspectPurityExprArray(
        FastExpr[] expressions,
        HashSet<string> ownVars,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing,
        ref HashSet<FastMethodSymbol>? dependencies)
    {
        for (var i = 0; i < expressions.Length; i++)
        {
            if (!TryInspectPurityExpr(expressions[i], ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
                return false;
        }

        return true;
    }

    private static bool TryInspectPurityExpr(
        FastExpr expr,
        HashSet<string> ownVars,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing,
        ref HashSet<FastMethodSymbol>? dependencies) =>
        expr switch
        {
            FastLiteralExpr or FastIdentExpr or FastDefaultExpr or FastSizeofExpr => true,
            FastParenExpr paren => TryInspectPurityExpr(paren.Inner, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastCastExpr cast => TryInspectPurityExpr(cast.Operand, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastMemberExpr member => TryInspectPurityExpr(member.Target, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastIndexExpr index =>
                TryInspectPurityExpr(index.Target, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies) &&
                TryInspectPurityExpr(index.Index, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastBinaryExpr binary =>
                TryInspectPurityExpr(binary.Left, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies) &&
                TryInspectPurityExpr(binary.Right, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastTernaryExpr ternary =>
                TryInspectPurityExpr(ternary.Condition, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies) &&
                TryInspectPurityExpr(ternary.WhenTrue, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies) &&
                TryInspectPurityExpr(ternary.WhenFalse, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastUnaryExpr unary => TryInspectPurityUnary(unary, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastAssignExpr assign =>
                IsOwnMutationTarget(assign.Target, ownVars) &&
                TryInspectPurityExpr(assign.Target, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies) &&
                TryInspectPurityExpr(assign.Value, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastCallExpr call => TryInspectPurityCall(call, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            FastObjectCreateExpr create => TryInspectPurityCallArgs(create.Arguments, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies),
            _ => false
        };

    private static bool TryInspectPurityUnary(
        FastUnaryExpr unary,
        HashSet<string> ownVars,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing,
        ref HashSet<FastMethodSymbol>? dependencies)
    {
        if (unary.Operator is FastTokenKind.PlusPlus or FastTokenKind.MinusMinus &&
            !IsOwnMutationTarget(unary.Operand, ownVars))
        {
            return false;
        }

        return TryInspectPurityExpr(unary.Operand, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies);
    }

    private static bool TryInspectPurityCall(
        FastCallExpr call,
        HashSet<string> ownVars,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing,
        ref HashSet<FastMethodSymbol>? dependencies)
    {
        if (!TryInspectPurityCallArgs(call.Arguments, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
            return false;

        if (call.Callee is FastIdentExpr ident)
        {
            if (functionsByName.TryGetValue(ident.Name, out var target))
            {
                (dependencies ??= new HashSet<FastMethodSymbol>(ReferenceEqualityComparer.Instance)).Add(target);
                return true;
            }

            return hasStaticCudaCallsUsing && PureCudaIntrinsics.Contains(ident.Name);
        }

        if (call.Callee is FastMemberExpr { IsArrow: false, Target: FastIdentExpr typeIdent } member)
            return IsKnownPureStaticMethod(typeIdent.Name, member.MemberName);

        return false;
    }

    private static bool TryInspectPurityCallArgs(
        FastCallArg[] arguments,
        HashSet<string> ownVars,
        Dictionary<string, FastMethodSymbol> functionsByName,
        bool hasStaticCudaCallsUsing,
        ref HashSet<FastMethodSymbol>? dependencies)
    {
        for (var i = 0; i < arguments.Length; i++)
        {
            var arg = arguments[i];
            if (arg.RefKind != FastParamRefKind.None)
                return false;
            if (!TryInspectPurityExpr(arg.Expression, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
                return false;
        }

        return true;
    }

    private static bool IsOwnMutationTarget(FastExpr expr, HashSet<string> ownVars)
    {
        while (expr is FastParenExpr paren)
            expr = paren.Inner;

        if (expr is FastIdentExpr ident)
            return ownVars.Contains(ident.Name);

        if (expr is FastMemberExpr { IsArrow: false } member)
            return IsOwnMutationTarget(member.Target, ownVars);

        return false;
    }

    private static bool IsKnownPureStaticMethod(string typeName, string methodName) =>
        typeName switch
        {
            "Math" or "MathF" => PureMathMethods.Contains(methodName),
            "BitConverter" => PureBitConverterMethods.Contains(methodName),
            "double" or "Double" or "float" or "Single" => PureFloatStaticMethods.Contains(methodName),
            "CudaCalls" => PureCudaIntrinsics.Contains(methodName),
            _ => false
        };

    private static string NormalizeAttributeName(string rawName)
    {
        var name = rawName;
        if (name.StartsWith("Supprocom.CSharp2CUDA.", StringComparison.Ordinal))
            name = name[22..];
        else if (name.StartsWith("System.Runtime.CompilerServices.", StringComparison.Ordinal))
            name = name[32..];

        if (name.EndsWith("Attribute", StringComparison.Ordinal))
            name = name[..^9];

        return name;
    }

    private sealed class UnitContext(FastCompilationUnit unit, bool hasSystemUsing, bool hasFunctionsUsing)
    {
        public FastCompilationUnit Unit { get; } = unit;

        public bool HasSystemUsing { get; } = hasSystemUsing;

        public bool HasFunctionsUsing { get; } = hasFunctionsUsing;
    }

    private sealed class SelectedClass(UnitContext unitContext, FastClassDecl declaration, bool hasTranspileAttribute)
    {
        public UnitContext UnitContext { get; } = unitContext;

        public FastClassDecl Declaration { get; } = declaration;

        public bool HasTranspileAttribute { get; } = hasTranspileAttribute;
    }

    private sealed class StructCandidate(
        FastStructDecl declaration,
        string filePath,
        string? @namespace,
        string? containingClass,
        bool isExternal,
        bool hasSystemUsing,
        bool hasFunctionsUsing)
    {
        public FastStructDecl Declaration { get; } = declaration;

        public string FilePath { get; } = filePath;

        public string? Namespace { get; } = @namespace;

        public string? ContainingClass { get; } = containingClass;

        public bool IsExternal { get; } = isExternal;

        public bool HasSystemUsing { get; } = hasSystemUsing;

        public bool HasFunctionsUsing { get; } = hasFunctionsUsing;
    }

    private readonly record struct BoundStructCandidate(StructCandidate Candidate, FastStructSymbol Symbol);

    private sealed class BoundMethodEntry(FastMethodSymbol symbol, SelectedClass owner, string[] managedParamTypeNames)
    {
        public FastMethodSymbol Symbol { get; } = symbol;

        public SelectedClass Owner { get; } = owner;

        public string[] ManagedParamTypeNames { get; } = managedParamTypeNames;
    }

    private readonly record struct BoundStubPurityCheck(FastMethodSymbol Canonical, bool StubIsPure);

    private sealed class MethodAttrInfo
    {
        public bool HasRole { get; set; }

        public CudaFunctionKind Kind { get; set; }

        public bool IsExternal { get; set; }

        public bool EmitsDeclaration { get; set; }

        public bool ExternC { get; set; }

        public bool IsPure { get; set; }

        public string? ChosenName { get; set; }

        public string? LaunchBounds { get; set; }

        public int? MaxRegisters { get; set; }

        public bool HasMethodImpl { get; set; }

        public bool ForceInline { get; set; }

        public bool NoInline { get; set; }
    }

    private sealed class StructScopeIndex
    {
        private readonly Dictionary<string, string> topLevelByScope = new(StringComparer.Ordinal);
        private readonly Dictionary<string, string> nestedByScope = new(StringComparer.Ordinal);

        public bool TryRegister(StructCandidate candidate)
        {
            var ns = candidate.Namespace ?? string.Empty;
            var name = candidate.Declaration.Name;

            if (candidate.ContainingClass is null)
            {
                var key = string.Concat(ns, "|", name);
                var managed = string.IsNullOrEmpty(ns) ? name : string.Concat(ns, ".", name);
                return topLevelByScope.TryAdd(key, managed);
            }

            var nestedKey = string.Concat(ns, "|", candidate.ContainingClass, "|", name);
            var nestedManaged = string.IsNullOrEmpty(ns)
                ? string.Concat(candidate.ContainingClass, ".", name)
                : string.Concat(ns, ".", candidate.ContainingClass, ".", name);
            return nestedByScope.TryAdd(nestedKey, nestedManaged);
        }

        public bool TryResolveVisible(
            string name,
            string? currentNamespace,
            string? currentClass,
            out string structName,
            out string managedName)
        {
            var ns = currentNamespace ?? string.Empty;
            if (currentClass is not null)
            {
                var nestedKey = string.Concat(ns, "|", currentClass, "|", name);
                if (nestedByScope.TryGetValue(nestedKey, out var foundNested))
                {
                    structName = name;
                    managedName = foundNested;
                    return true;
                }
            }

            if (topLevelByScope.TryGetValue(string.Concat(ns, "|", name), out var foundSameNs))
            {
                structName = name;
                managedName = foundSameNs;
                return true;
            }

            if (!string.IsNullOrEmpty(ns) && topLevelByScope.TryGetValue(string.Concat("|", name), out var foundGlobal))
            {
                structName = name;
                managedName = foundGlobal;
                return true;
            }

            structName = string.Empty;
            managedName = string.Empty;
            return false;
        }
    }
}
