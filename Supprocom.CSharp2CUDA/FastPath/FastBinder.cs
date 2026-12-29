using System.Collections.Immutable;
using System.Globalization;
using System.Text;

namespace Supprocom.CSharp2CUDA.FastPath;

internal static class FastBinder
{
    private static readonly HashSet<string> AllowedNonStaticUsings = new(StringComparer.Ordinal)
    {
        "System",
        "System.Collections.Generic",
        "System.IO",
        "System.Linq",
        "System.Net.Http",
        "System.Numerics",
        "System.Reflection",
        "System.Runtime.CompilerServices",
        "System.Runtime.InteropServices",
        "System.Runtime.Versioning",
        "System.Threading",
        "System.Threading.Tasks",
        "Supprocom.CSharp2CUDA",
        "Supprocom.CSharp2CUDA.Functions"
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

    public static FastModulePlan? TryBind(
        FastCompilationUnit[] units,
        CudaTranspilationOptions options,
        bool hasFunctionsReference = true)
    {
        if (units is null || units.Length == 0 || options is null || options.Specializations.Count > 0)
            return null;

        if (!TrySelectUnitsAndClasses(
                units, options, hasFunctionsReference, out var unitContexts, out var selectedClasses,
                out var classFullNames, out var hasStaticCudaCallsUsing, out var hasFunctionsUsing))
        {
            return null;
        }

        if (!TryBindStructs(
                unitContexts, selectedClasses, classFullNames, options.TranspileAttributedClassesOnly,
                hasFunctionsReference, out var orderedStructs, out var structsByName, out var scopeIndex))
        {
            return null;
        }

        if (!TryBindMethods(selectedClasses, hasFunctionsReference, scopeIndex, out var boundMethods) ||
            !TryFinalizeFunctions(
                boundMethods, structsByName, out var orderedFunctions, out var orderedPrototypes,
                out var functionsByName, out var entryPoints, out var boundStubChecks))
        {
            return null;
        }

        ComputePureFunctions(orderedFunctions, functionsByName);
        if (!VerifyBoundStubPurity(boundStubChecks))
            return null;

        return new FastModulePlan(
            units, orderedStructs, structsByName, orderedFunctions, orderedPrototypes,
            functionsByName, new HashSet<string>(StringComparer.Ordinal), entryPoints,
            hasStaticCudaCallsUsing, hasFunctionsUsing, hasFunctionsReference);
    }

    private static bool TrySelectUnitsAndClasses(
        FastCompilationUnit[] units,
        CudaTranspilationOptions options,
        bool hasFunctionsReference,
        out UnitContext[] unitContexts,
        out SelectedClass[] selectedClasses,
        out HashSet<string> classFullNames,
        out bool hasStaticCudaCallsUsing,
        out bool hasFunctionsUsing)
    {
        unitContexts = [];
        selectedClasses = [];
        classFullNames = new HashSet<string>(StringComparer.Ordinal);
        hasStaticCudaCallsUsing = false;
        hasFunctionsUsing = false;

        if (!TryBuildUnitContexts(
                units, hasFunctionsReference, out var contexts,
                out hasStaticCudaCallsUsing, out hasFunctionsUsing))
        {
            return false;
        }

        var anyAttributedClass = false;
        List<SelectedClass> allClasses = [];
        var seenSingleAssemblyAttrs = new HashSet<string>(StringComparer.Ordinal);
        for (var i = 0; i < contexts.Length; i++)
        {
            var context = contexts[i];
            if (!TryValidateAssemblyAttributes(context, seenSingleAssemblyAttrs) ||
                !TryCollectUnitClasses(context, allClasses, classFullNames, ref anyAttributedClass))
            {
                return false;
            }
        }

        if (!TryValidateClassSelection(allClasses, anyAttributedClass, options.TranspileAttributedClassesOnly))
            return false;

        unitContexts = contexts;
        selectedClasses = [.. allClasses];
        return true;
    }

    private static bool TryBuildUnitContexts(
        FastCompilationUnit[] units,
        bool hasFunctionsReference,
        out UnitContext[] contexts,
        out bool hasStaticCudaCallsUsing,
        out bool hasFunctionsUsing)
    {
        contexts = [];
        hasStaticCudaCallsUsing = false;
        hasFunctionsUsing = false;

        var unitFlagsList = new UnitUsingFlags[units.Length];
        var globalFlags = new UnitUsingFlags();
        var seenGlobalUsings = new HashSet<string>(StringComparer.Ordinal);

        for (var i = 0; i < units.Length; i++)
        {
            var unitFlags = new UnitUsingFlags();
            if (!TryValidateUnitUsings(units[i].Usings, seenGlobalUsings, unitFlags, globalFlags))
                return false;
            unitFlagsList[i] = unitFlags;
        }

        var built = new UnitContext[units.Length];
        for (var i = 0; i < units.Length; i++)
        {
            var local = unitFlagsList[i];
            var unitHasFunctions = local.HasFunctions || globalFlags.HasFunctions;
            var unitHasStaticCudaCalls = local.HasStaticCudaCalls || globalFlags.HasStaticCudaCalls;
            hasFunctionsUsing |= unitHasFunctions;
            hasStaticCudaCallsUsing |= unitHasStaticCudaCalls;

            built[i] = new UnitContext(
                units[i],
                local.HasSystem || globalFlags.HasSystem,
                local.HasCSharp2Cuda || globalFlags.HasCSharp2Cuda,
                unitHasFunctions,
                unitHasStaticCudaCalls,
                local.HasCompilerServices || globalFlags.HasCompilerServices,
                local.HasReflection || globalFlags.HasReflection,
                local.HasVersioning || globalFlags.HasVersioning);
        }

        if (!hasFunctionsReference && (hasFunctionsUsing || hasStaticCudaCallsUsing))
            return false;

        contexts = built;
        return true;
    }

    private static bool TryValidateUnitUsings(
        FastUsingDirective[] usings,
        HashSet<string> seenGlobalUsings,
        UnitUsingFlags unitFlags,
        UnitUsingFlags globalFlags)
    {
        var seenInUnit = new HashSet<string>(usings.Length, StringComparer.Ordinal);
        foreach (var directive in usings)
        {
            var target = directive.Target;
            if (target.StartsWith("global::", StringComparison.Ordinal))
                target = target[8..];

            var key = string.Concat(directive.IsStatic ? "S|" : "N|", target);
            if (!seenInUnit.Add(key))
                return false;

            if (directive.IsGlobal && !seenGlobalUsings.Add(key))
                return false;

            if (!TryRecordUsingFlag(target, directive.IsStatic, directive.IsGlobal ? globalFlags : unitFlags))
                return false;
        }

        return true;
    }

    private static bool TryRecordUsingFlag(string target, bool isStatic, UnitUsingFlags flags)
    {
        if (isStatic)
        {
            if (!string.Equals(target, "Supprocom.CSharp2CUDA.Functions.CudaCalls", StringComparison.Ordinal))
                return false;
            flags.HasStaticCudaCalls = true;
            return true;
        }

        if (!AllowedNonStaticUsings.Contains(target))
            return false;

        switch (target)
        {
            case "System":
                flags.HasSystem = true;
                break;
            case "Supprocom.CSharp2CUDA":
                flags.HasCSharp2Cuda = true;
                break;
            case "Supprocom.CSharp2CUDA.Functions":
                flags.HasFunctions = true;
                break;
            case "System.Runtime.CompilerServices":
                flags.HasCompilerServices = true;
                break;
            case "System.Reflection":
                flags.HasReflection = true;
                break;
            case "System.Runtime.Versioning":
                flags.HasVersioning = true;
                break;
        }

        return true;
    }

    private static bool TryValidateAssemblyAttributes(UnitContext context, HashSet<string> seenSingleAttrs)
    {
        var attrs = context.Unit.AssemblyAttributes;
        if (attrs is null || attrs.Length == 0)
            return true;

        foreach (var attr in attrs)
        {
            if (!TryValidateSingleAssemblyAttribute(attr, context, seenSingleAttrs))
                return false;
        }

        return true;
    }

    private static bool TryValidateSingleAssemblyAttribute(
        FastAssemblyAttr attr,
        UnitContext context,
        HashSet<string> seenSingleAttrs)
    {
        if (TryMatchAssemblyAttributeName(
                attr.Name, attr.IsGlobalQualified, "System.Runtime.Versioning.",
                context.HasVersioningUsing, out var versioningName) &&
            string.Equals(versioningName, "TargetFramework", StringComparison.Ordinal))
        {
            return seenSingleAttrs.Add("TargetFramework") && TryValidateTargetFrameworkArgs(attr.Arguments);
        }

        if (TryMatchAssemblyAttributeName(
                attr.Name, attr.IsGlobalQualified, "System.Reflection.",
                context.HasReflectionUsing, out var reflectionName))
        {
            switch (reflectionName)
            {
                case "AssemblyCompany":
                case "AssemblyConfiguration":
                case "AssemblyCopyright":
                case "AssemblyDescription":
                case "AssemblyInformationalVersion":
                case "AssemblyProduct":
                case "AssemblyTitle":
                    return seenSingleAttrs.Add(reflectionName) && TryValidateSingleStringAttrArg(attr.Arguments, out _);
                case "AssemblyVersion":
                case "AssemblyFileVersion":
                    return seenSingleAttrs.Add(reflectionName) &&
                        TryValidateSingleStringAttrArg(attr.Arguments, out var version) &&
                        IsValidAssemblyVersionString(version);
                case "AssemblyMetadata":
                    return TryValidateTwoStringAttrArgs(attr.Arguments);
            }
        }

        if (TryMatchAssemblyAttributeName(
                attr.Name, attr.IsGlobalQualified, "System.Runtime.CompilerServices.",
                context.HasCompilerServicesUsing, out var compilerName) &&
            string.Equals(compilerName, "InternalsVisibleTo", StringComparison.Ordinal))
        {
            return TryValidateSingleStringAttrArg(attr.Arguments, out var friendName) &&
                IsValidFriendAssemblyName(friendName);
        }

        return false;
    }

    private static bool TryValidateTargetFrameworkArgs(FastAttrArg[] args)
    {
        if (args.Length is < 1 or > 2)
            return false;

        if (args[0].Name is not null || !TryParseQuotedStringArg(args[0], out _))
            return false;

        if (args.Length == 1)
            return true;

        return string.Equals(args[1].Name, "FrameworkDisplayName", StringComparison.Ordinal) &&
            TryParseQuotedStringArg(args[1], out _);
    }

    private static bool TryValidateSingleStringAttrArg(FastAttrArg[] args, out string value)
    {
        value = string.Empty;
        return args.Length == 1 && args[0].Name is null && TryParseQuotedStringArg(args[0], out value);
    }

    private static bool TryValidateTwoStringAttrArgs(FastAttrArg[] args) =>
        args.Length == 2 &&
        args[0].Name is null &&
        args[1].Name is null &&
        TryParseQuotedStringArg(args[0], out _) &&
        TryParseQuotedStringArg(args[1], out _);

    private static bool TryParseQuotedStringArg(FastAttrArg arg, out string value)
    {
        value = string.Empty;
        var raw = arg.RawValue;
        if (raw.Length < 2 || raw[0] != '"' || raw[^1] != '"')
            return false;

        var inner = raw[1..^1];
        if (inner.Contains('\\', StringComparison.Ordinal) || inner.Contains('"', StringComparison.Ordinal))
            return false;

        value = inner;
        return true;
    }

    private static bool IsValidAssemblyVersionString(string version)
    {
        if (version.Length == 0)
            return false;

        var partCount = 0;
        var index = 0;
        while (index < version.Length)
        {
            partCount++;
            if (partCount > 4)
                return false;

            var value = 0;
            var digitCount = 0;
            while (index < version.Length && version[index] != '.')
            {
                var ch = version[index];
                if (ch is < '0' or > '9')
                    return false;

                value = (value * 10) + (ch - '0');
                if (value >= ushort.MaxValue)
                    return false;

                digitCount++;
                index++;
            }

            if (digitCount == 0)
                return false;

            if (index < version.Length)
            {
                index++;
                if (index == version.Length)
                    return false;
            }
        }

        return true;
    }

    private static bool IsValidFriendAssemblyName(string name)
    {
        if (name.Length == 0 || name[0] == '.' || name[^1] == '.')
            return false;

        var previousDot = false;
        for (var i = 0; i < name.Length; i++)
        {
            var ch = name[i];
            if (ch == '.')
            {
                if (previousDot)
                    return false;
                previousDot = true;
            }
            else if (char.IsAsciiLetterOrDigit(ch) || ch is '_' or '-')
            {
                previousDot = false;
            }
            else
            {
                return false;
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
        foreach (var classDecl in classes)
        {
            if (HasTranspileAttributeOnAnyMethod(classDecl.Methods))
                return false;

            if (!TryCheckClassAttributes(classDecl.Attributes, context.HasCSharp2CudaUsing, out var hasTranspileAttr))
                return false;

            if (!TryResolveTopLevelAccessibility(classDecl.Accessibility, out var classEffectiveAccessibility))
                return false;

            if (hasTranspileAttr)
                anyAttributedClass = true;

            var fullName = string.IsNullOrEmpty(context.Unit.Namespace)
                ? classDecl.Name
                : string.Concat(context.Unit.Namespace, ".", classDecl.Name);
            if (!classFullNames.Add(fullName))
                return false;

            allClasses.Add(new SelectedClass(context, classDecl, hasTranspileAttr, classEffectiveAccessibility));
        }

        return true;
    }

    private static bool HasTranspileAttributeOnAnyMethod(FastMethodDecl[] methods)
    {
        foreach (var item in methods)
        {
            foreach (var attr in item.Attributes)
            {
                if (IsTranspileAttributeName(attr.Name))
                    return true;
            }
        }

        return false;
    }

    private static bool TryCheckClassAttributes(
        FastAttr[] attributes,
        bool hasCSharp2CudaUsing,
        out bool hasTranspileAttr)
    {
        hasTranspileAttr = false;
        foreach (var attr in attributes)
        {
            if (!TryMatchScopedAttribute(attr.Name, "Supprocom.CSharp2CUDA.", hasCSharp2CudaUsing, out var shortName) ||
                !string.Equals(shortName, "TranspileToCUDA", StringComparison.Ordinal))
            {
                return false;
            }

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
        HashSet<string> classFullNames,
        bool attributedClassesOnly,
        bool hasFunctionsReference,
        out FastStructSymbol[] orderedStructs,
        out Dictionary<string, FastStructSymbol> structsByName,
        out StructScopeIndex scopeIndex)
    {
        orderedStructs = [];
        structsByName = new Dictionary<string, FastStructSymbol>(StringComparer.Ordinal);
        scopeIndex = new StructScopeIndex();

        List<StructCandidate> candidates = [];
        if (!TryCollectStructCandidates(unitContexts, selectedClasses, classFullNames, attributedClassesOnly, candidates, scopeIndex))
            return false;

        var boundCandidates = new List<BoundStructCandidate>(candidates.Count);
        for (var i = 0; i < candidates.Count; i++)
        {
            if (!TryResolveStructCandidate(candidates[i], hasFunctionsReference, scopeIndex, out var symbol))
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
        HashSet<string> classFullNames,
        bool attributedClassesOnly,
        List<StructCandidate> candidates,
        StructScopeIndex scopeIndex)
    {
        foreach (var ctx in unitContexts)
        {
            var topStructs = ctx.Unit.TopLevelStructs;
            if (attributedClassesOnly && topStructs.Length > 0)
                return false;

            foreach (var topStruct in topStructs)
            {
                if (!TryResolveTopLevelAccessibility(topStruct.Accessibility, out var effectiveAccessibility))
                    return false;

                var fullName = string.IsNullOrEmpty(ctx.Unit.Namespace)
                    ? topStruct.Name
                    : string.Concat(ctx.Unit.Namespace, ".", topStruct.Name);
                if (classFullNames.Contains(fullName))
                    return false;

                if (!TryAddStructCandidate(
                        topStruct, ctx, containingClass: null, effectiveAccessibility,
                        topStruct.IsUnsafe, candidates, scopeIndex))
                {
                    return false;
                }
            }
        }

        foreach (var selected in selectedClasses)
        {
            foreach (var nestedStruct in selected.Declaration.NestedStructs)
            {
                var ownAccessibility = ResolveMemberAccessibility(nestedStruct.Accessibility);
                var effectiveAccessibility = MinAccessibility(ownAccessibility, selected.EffectiveAccessibility);
                var isUnsafeContext = nestedStruct.IsUnsafe || selected.Declaration.IsUnsafe;

                if (!TryAddStructCandidate(
                        nestedStruct, selected.UnitContext, selected.Declaration.Name,
                        effectiveAccessibility, isUnsafeContext, candidates, scopeIndex))
                {
                    return false;
                }
            }
        }

        return true;
    }

    private static bool TryAddStructCandidate(
        FastStructDecl decl,
        UnitContext ctx,
        string? containingClass,
        FastAccessibility effectiveAccessibility,
        bool isUnsafeContext,
        List<StructCandidate> candidates,
        StructScopeIndex scopeIndex)
    {
        if (containingClass is not null && string.Equals(decl.Name, containingClass, StringComparison.Ordinal))
            return false;

        if (!TryValidateStructDecl(decl, ctx.HasCSharp2CudaUsing, out var isExternal))
            return false;

        var candidate = new StructCandidate(
            decl,
            ctx.Unit.SourceFile.FilePath,
            ctx.Unit.Namespace,
            containingClass,
            effectiveAccessibility,
            isUnsafeContext,
            isExternal,
            ctx.HasSystemUsing,
            ctx.HasFunctionsUsing);

        if (!scopeIndex.TryRegister(candidate))
            return false;

        candidates.Add(candidate);
        return true;
    }

    private static bool TryValidateStructDecl(FastStructDecl decl, bool hasCSharp2CudaUsing, out bool isExternal)
    {
        isExternal = false;
        if (!TryCheckStructAttributes(decl.Attributes, hasCSharp2CudaUsing, out isExternal))
            return false;

        if (!CudaIdentifier.IsValid(decl.Name) ||
            (!isExternal && CudaIdentifier.IsForExternalDeclarationsOnly(decl.Name)))
        {
            return false;
        }

        if (decl.Fields.Length == 0)
            return false;

        var fieldNames = new HashSet<string>(decl.Fields.Length, StringComparer.Ordinal);
        foreach (var field in decl.Fields)
        {
            if (field.IsStatic || field.IsConst || field.Initializer is not null)
                return false;
            if (decl.IsReadOnly && !field.IsReadOnly)
                return false;
            if (string.Equals(field.Name, decl.Name, StringComparison.Ordinal))
                return false;
            if (!CudaIdentifier.IsValid(field.Name) || CudaIdentifier.IsForExternalDeclarationsOnly(field.Name))
                return false;
            if (!fieldNames.Add(field.Name))
                return false;
        }

        return true;
    }

    private static bool TryCheckStructAttributes(FastAttr[] attributes, bool hasCSharp2CudaUsing, out bool isExternal)
    {
        isExternal = false;
        if (attributes.Length == 0)
            return true;

        if (attributes.Length > 1)
            return false;

        var attr = attributes[0];
        if (!TryMatchScopedAttribute(attr.Name, "Supprocom.CSharp2CUDA.", hasCSharp2CudaUsing, out var shortName) ||
            !string.Equals(shortName, "CudaExternal", StringComparison.Ordinal))
        {
            return false;
        }

        if (attr.Arguments.Length > 0)
            return false;

        isExternal = true;
        return true;
    }

    private static bool TryResolveStructCandidate(
        StructCandidate candidate,
        bool hasFunctionsReference,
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
            var fieldOwnAccessibility = ResolveMemberAccessibility(field.Accessibility);
            if (fieldOwnAccessibility == FastAccessibility.Private)
                return false;

            var fieldEffectiveAccessibility = MinAccessibility(fieldOwnAccessibility, candidate.EffectiveAccessibility);
            if (!TryResolveType(
                    field.Type,
                    candidate.Namespace,
                    candidate.ContainingClass,
                    candidate.HasSystemUsing,
                    candidate.HasFunctionsUsing,
                    hasFunctionsReference,
                    scopeIndex,
                    out var fieldType,
                    out _,
                    out var fieldStructAccessibility))
            {
                return false;
            }

            if ((fieldType.Kind == FastPrimitiveKind.Void && !fieldType.IsPointer) ||
                (fieldType.IsPointer && !candidate.IsUnsafeContext) ||
                (fieldStructAccessibility.HasValue && fieldStructAccessibility.Value < fieldEffectiveAccessibility))
            {
                return false;
            }

            var fieldSymbol = new FastFieldSymbol(field.Name, fieldType, field.Line, field.IsReadOnly);
            fields[i] = fieldSymbol;
            fieldsByName.Add(field.Name, fieldSymbol);
        }

        symbol = new FastStructSymbol(
            candidate.Declaration.Name,
            candidate.Declaration.Name,
            fields,
            fieldsByName,
            candidate.Declaration,
            candidate.FilePath,
            candidate.EffectiveAccessibility,
            candidate.ContainingClass,
            candidate.Namespace);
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

        if (definition is { } def)
        {
            for (var i = 0; i < entries.Count; i++)
            {
                if (entries[i].Candidate.IsExternal &&
                    !ExternalViewMatchesDefinition(entries[i].Symbol, def.Symbol))
                {
                    return false;
                }
            }

            structsByName.Add(name, def.Symbol);
            emittedByName.Add(name, def.Symbol);
            return true;
        }

        if (!TryMergeExternalOnlyStructs(entries, out var merged))
            return false;

        structsByName.Add(name, merged);
        return true;
    }

    private static bool ExternalViewMatchesDefinition(FastStructSymbol view, FastStructSymbol definition)
    {
        foreach (var viewField in view.Fields)
        {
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
            foreach (var field in view.Fields)
            {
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
            merged.FilePath,
            merged.EffectiveAccessibility,
            merged.ContainingClass,
            merged.Namespace);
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

        foreach (var item in sorted)
        {
            if (!TryVisitStruct(item, emittedByName, visited, visiting, ordered))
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

        foreach (var item in sortedFields)
        {
            var fieldType = item.Type;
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
        bool hasFunctionsReference,
        StructScopeIndex scopeIndex,
        out BoundMethodEntry[] boundMethods)
    {
        List<BoundMethodEntry> list = [];
        foreach (var owner in selectedClasses)
        {
            var classMethodNames = new HashSet<string>(owner.Declaration.Methods.Length, StringComparer.Ordinal);
            foreach (var methodDecl in owner.Declaration.Methods)
            {
                if (!classMethodNames.Add(methodDecl.Name) ||
                    !TryBindMethod(owner, methodDecl, hasFunctionsReference, scopeIndex, out var entry))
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
        bool hasFunctionsReference,
        StructScopeIndex scopeIndex,
        out BoundMethodEntry entry)
    {
        entry = null!;
        if (string.Equals(decl.Name, owner.Declaration.Name, StringComparison.Ordinal) ||
            HasNestedStructNamed(owner.Declaration.NestedStructs, decl.Name) ||
            CudaIdentifier.ContainsNonAscii(decl.Name) ||
            !TryParseMethodAttributes(
                decl.Attributes, owner.UnitContext.HasCSharp2CudaUsing,
                owner.UnitContext.HasCompilerServicesUsing, out var attrs) ||
            !ValidateMethodBodyShape(decl, attrs.IsExternal))
        {
            return false;
        }

        var emittedName = attrs.ChosenName ?? decl.Name;
        if (!IsValidMethodEmittedName(emittedName, attrs.IsExternal))
            return false;

        var methodEffectiveAccessibility = MinAccessibility(
            ResolveMemberAccessibility(decl.Accessibility), owner.EffectiveAccessibility);

        if (!TryResolveType(
                decl.ReturnType, owner.UnitContext.Unit.Namespace, owner.Declaration.Name,
                owner.UnitContext.HasSystemUsing, owner.UnitContext.HasFunctionsUsing,
                hasFunctionsReference, scopeIndex, out var returnType, out _, out var returnStructAccessibility) ||
            (returnStructAccessibility.HasValue && returnStructAccessibility.Value < methodEffectiveAccessibility))
        {
            return false;
        }

        if (attrs.Kind == CudaFunctionKind.Global && (returnType.Kind != FastPrimitiveKind.Void || returnType.IsPointer))
            return false;

        if (!TryBindParameters(
                owner, decl.Parameters, attrs.Kind, methodEffectiveAccessibility,
                hasFunctionsReference, scopeIndex, out var parameters, out var managedParamTypes) ||
            (attrs.IsExternal && attrs.IsPure && !ValidateExternalPureParameters(parameters)))
        {
            return false;
        }

        var symbol = new FastMethodSymbol(
            decl.Name, emittedName, attrs.Kind, attrs.IsExternal, attrs.EmitsDeclaration,
            attrs.ExternC, attrs.IsPure, returnType, parameters, decl,
            owner.UnitContext.Unit.SourceFile.FilePath, attrs.LaunchBounds,
            attrs.MaxRegisters, attrs.ForceInline, attrs.NoInline,
            methodEffectiveAccessibility, owner.Declaration.Name, owner.UnitContext.Unit.Namespace,
            owner.UnitContext.HasSystemUsing, owner.UnitContext.HasFunctionsUsing,
            owner.UnitContext.HasStaticCudaCallsUsing);

        entry = new BoundMethodEntry(symbol, owner, managedParamTypes);
        return true;
    }

    private static bool HasNestedStructNamed(FastStructDecl[] nestedStructs, string name)
    {
        foreach (var nested in nestedStructs)
        {
            if (string.Equals(nested.Name, name, StringComparison.Ordinal))
                return true;
        }

        return false;
    }

    private static bool ValidateExternalPureParameters(FastParamSymbol[] parameters)
    {
        foreach (var param in parameters)
        {
            if (param.RefKind is FastParamRefKind.Ref or FastParamRefKind.Out ||
                (param.Type.IsPointer && !param.IsReadOnly))
            {
                return false;
            }
        }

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

    private static bool TryParseMethodAttributes(
        FastAttr[] attributes,
        bool hasCSharp2CudaUsing,
        bool hasCompilerServicesUsing,
        out MethodAttrInfo info)
    {
        info = new MethodAttrInfo();
        foreach (var item in attributes)
        {
            if (!TryApplyMethodAttribute(item, hasCSharp2CudaUsing, hasCompilerServicesUsing, info))
                return false;
        }

        return info.HasRole && ValidateMethodQualifiers(info);
    }

    private static bool TryApplyMethodAttribute(
        FastAttr attr,
        bool hasCSharp2CudaUsing,
        bool hasCompilerServicesUsing,
        MethodAttrInfo info)
    {
        if (TryMatchScopedAttribute(attr.Name, "Supprocom.CSharp2CUDA.", hasCSharp2CudaUsing, out var cudaAttrName))
        {
            switch (cudaAttrName)
            {
                case "CudaGlobal":
                    return TryParseGlobalAttr(attr, info);
                case "CudaDevice":
                    return TryParseDeviceAttr(attr, info);
                case "CudaExternal":
                    return TryParseExternalAttr(attr, info);
                case "CudaExternalDevice":
                    return TryParseExternalDeviceAttr(attr, info);
                case "CudaLaunchBounds":
                    return TryParseLaunchBoundsAttr(attr, info);
                case "CudaMaxRegisters":
                    return TryParseMaxRegistersAttr(attr, info);
            }
        }

        if (TryMatchScopedAttribute(attr.Name, "System.Runtime.CompilerServices.", hasCompilerServicesUsing, out var compilerAttrName) &&
            string.Equals(compilerAttrName, "MethodImpl", StringComparison.Ordinal))
        {
            return TryParseMethodImplAttr(attr, hasCompilerServicesUsing, info);
        }

        return false;
    }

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

        foreach (var item in attr.Arguments)
        {
            if (!TryApplyGlobalArg(item, info, ref seenName, ref seenExternC, ref seenTile))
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

        foreach (var arg in attr.Arguments)
        {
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

        foreach (var arg in attr.Arguments)
        {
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

        foreach (var arg in attr.Arguments)
        {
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

    private static bool TryParseMethodImplAttr(FastAttr attr, bool hasCompilerServicesUsing, MethodAttrInfo info)
    {
        if (info.HasMethodImpl || attr.Arguments.Length != 1)
            return false;

        info.HasMethodImpl = true;
        var arg = attr.Arguments[0];
        if (arg.Name is not null)
            return false;

        switch (arg.RawValue)
        {
            case "MethodImplOptions.AggressiveInlining" when hasCompilerServicesUsing:
            case "System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining":
            case "256":
                info.ForceInline = true;
                return true;
            case "MethodImplOptions.NoInlining" when hasCompilerServicesUsing:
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
            if (inner.Contains('\\', StringComparison.Ordinal) || inner.Contains('"', StringComparison.Ordinal))
                return false;
            value = inner;
            return true;
        }

        if (arg.LiteralKind is FastLiteralKind.Int or FastLiteralKind.UInt or FastLiteralKind.Long or
            FastLiteralKind.ULong or FastLiteralKind.Float or FastLiteralKind.Double or FastLiteralKind.Char)
        {
            return false;
        }

        if (raw.Length == 0 || raw.Contains('\\', StringComparison.Ordinal) || raw.Contains('"', StringComparison.Ordinal) ||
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

        var text = arg.RawValue.Contains('_', StringComparison.Ordinal)
            ? arg.RawValue.Replace("_", string.Empty, StringComparison.Ordinal)
            : arg.RawValue;
        return int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out value) && value > 0;
    }

    private static bool TryBindParameters(
        SelectedClass owner,
        FastParamDecl[] paramDecls,
        CudaFunctionKind kind,
        FastAccessibility methodEffectiveAccessibility,
        bool hasFunctionsReference,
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
            if (!TryBindSingleParameter(
                    owner, param, i, kind, methodEffectiveAccessibility,
                    hasFunctionsReference, scopeIndex, seenNames, out var symbol, out var managedType))
            {
                return false;
            }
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
        FastAccessibility methodEffectiveAccessibility,
        bool hasFunctionsReference,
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
            !TryParseParamAttributes(param.Attributes, owner.UnitContext.HasCSharp2CudaUsing, out var isReadOnly, out var isRestrict))
        {
            return false;
        }

        if (!TryResolveType(
                param.Type, owner.UnitContext.Unit.Namespace, owner.Declaration.Name,
                owner.UnitContext.HasSystemUsing, owner.UnitContext.HasFunctionsUsing,
                hasFunctionsReference, scopeIndex, out var paramType, out managedType,
                out var paramStructAccessibility) ||
            (paramStructAccessibility.HasValue && paramStructAccessibility.Value < methodEffectiveAccessibility))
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
        bool hasCSharp2CudaUsing,
        out bool isReadOnly,
        out bool isRestrict)
    {
        isReadOnly = false;
        isRestrict = false;

        foreach (var attr in attributes)
        {
            if (attr.Arguments.Length > 0)
                return false;

            if (!TryMatchScopedAttribute(attr.Name, "Supprocom.CSharp2CUDA.", hasCSharp2CudaUsing, out var normalized))
                return false;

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
        bool hasFunctionsReference,
        StructScopeIndex scopeIndex,
        out FastType resolvedType,
        out string managedTypeName,
        out FastAccessibility? structAccessibility)
    {
        resolvedType = null!;
        managedTypeName = string.Empty;
        structAccessibility = null;

        if (typeRef.IsReadOnlySpan || typeRef.TypeArgument is not null || typeRef.PointerDepth < 0)
            return false;

        if (!TryResolveBaseType(
                typeRef.Name,
                currentNamespace,
                currentClass,
                hasSystemUsing,
                hasFunctionsUsing,
                hasFunctionsReference,
                scopeIndex,
                out var baseType,
                out var baseManagedName,
                out structAccessibility))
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
        bool hasFunctionsReference,
        StructScopeIndex scopeIndex,
        out FastType baseType,
        out string managedBaseName,
        out FastAccessibility? structAccessibility)
    {
        structAccessibility = null;
        if (TryResolvePrimitive(name, hasSystemUsing, out baseType, out managedBaseName))
            return true;

        if (TryResolveFunctionsValueType(name, hasFunctionsUsing, hasFunctionsReference, out baseType, out managedBaseName))
            return true;

        if (scopeIndex.TryResolveVisible(
                name, currentNamespace, currentClass,
                out var structName, out managedBaseName, out var effectiveAccessibility))
        {
            baseType = new FastType(FastPrimitiveKind.Struct, StructName: structName);
            structAccessibility = effectiveAccessibility;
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
        {
            candidate = candidate[7..];
            if (candidate.Length == 0 || !char.IsAsciiLetterUpper(candidate[0]))
                return false;
        }
        else if (!hasSystemUsing && candidate.Length > 0 && char.IsAsciiLetterUpper(candidate[0]))
        {
            return false;
        }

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
        bool hasFunctionsReference,
        out FastType type,
        out string managedName)
    {
        if (!hasFunctionsReference)
        {
            type = null!;
            managedName = string.Empty;
            return false;
        }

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
        foreach (var item in boundMethods)
        {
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
        orderedPrototypes = [];
        functionsByName = new Dictionary<string, FastMethodSymbol>(surviving.Count, StringComparer.Ordinal);
        entryPoints = [];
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
        Dictionary<string, FastMethodSymbol> functionsByName)
    {
        var unresolvedCounts = new Dictionary<FastMethodSymbol, int>(ReferenceEqualityComparer.Instance);
        var dependents = new Dictionary<FastMethodSymbol, List<FastMethodSymbol>>(ReferenceEqualityComparer.Instance);
        var worklist = new Queue<FastMethodSymbol>();

        foreach (var method in orderedFunctions)
        {
            if (method.IsExternal)
                continue;
            if (!TryCollectPurityDependencies(method, functionsByName, method.HasStaticCudaCallsUsing, out var dependencies))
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
        foreach (var param in method.Parameters)
        {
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
        foreach (var item in statements)
        {
            if (!TryInspectPurityStmt(item, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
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
        foreach (var decl in localDecl.Declarators)
        {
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

        foreach (var section in switchStmt.Sections)
        {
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
        foreach (var item in expressions)
        {
            if (!TryInspectPurityExpr(item, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies))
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
            FastStackallocExpr stackallocExpr =>
                (stackallocExpr.CountExpression is null ||
                 TryInspectPurityExpr(stackallocExpr.CountExpression, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies)) &&
                (stackallocExpr.Initializers is null ||
                 TryInspectPurityExprArray(stackallocExpr.Initializers, ownVars, functionsByName, hasStaticCudaCallsUsing, ref dependencies)),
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
        foreach (var arg in arguments)
        {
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

    private static bool TryResolveTopLevelAccessibility(
        FastAccessibility declared,
        out FastAccessibility effective)
    {
        switch (declared)
        {
            case FastAccessibility.Default:
            case FastAccessibility.Internal:
                effective = FastAccessibility.Internal;
                return true;
            case FastAccessibility.Public:
                effective = FastAccessibility.Public;
                return true;
            default:
                effective = FastAccessibility.Private;
                return false;
        }
    }

    private static FastAccessibility ResolveMemberAccessibility(FastAccessibility declared) =>
        declared == FastAccessibility.Default ? FastAccessibility.Private : declared;

    private static FastAccessibility MinAccessibility(FastAccessibility left, FastAccessibility right) =>
        left < right ? left : right;

    private static bool IsTranspileAttributeName(string rawName)
    {
        var name = rawName.StartsWith("Supprocom.CSharp2CUDA.", StringComparison.Ordinal)
            ? rawName[22..]
            : rawName;
        return string.Equals(name, "TranspileToCUDA", StringComparison.Ordinal) ||
            string.Equals(name, "TranspileToCUDAAttribute", StringComparison.Ordinal);
    }

    private static bool TryMatchScopedAttribute(
        string rawName,
        string expectedNamespacePrefix,
        bool hasNamespaceUsing,
        out string shortName)
    {
        shortName = string.Empty;
        string name;
        if (rawName.StartsWith(expectedNamespacePrefix, StringComparison.Ordinal))
        {
            name = rawName[expectedNamespacePrefix.Length..];
            if (name.Contains('.', StringComparison.Ordinal))
                return false;
        }
        else if (rawName.Contains('.', StringComparison.Ordinal))
        {
            return false;
        }
        else
        {
            if (!hasNamespaceUsing)
                return false;
            name = rawName;
        }

        if (name.EndsWith("Attribute", StringComparison.Ordinal))
            name = name[..^9];

        if (name.Length == 0)
            return false;

        shortName = name;
        return true;
    }

    private static bool TryMatchAssemblyAttributeName(
        string rawName,
        bool isGlobalQualified,
        string expectedNamespacePrefix,
        bool hasNamespaceUsing,
        out string shortName)
    {
        shortName = string.Empty;
        var name = rawName;
        if (name.StartsWith("global::", StringComparison.Ordinal))
        {
            isGlobalQualified = true;
            name = name[8..];
        }

        if (name.StartsWith(expectedNamespacePrefix, StringComparison.Ordinal))
        {
            name = name[expectedNamespacePrefix.Length..];
            if (name.Contains('.', StringComparison.Ordinal))
                return false;
        }
        else if (isGlobalQualified || name.Contains('.', StringComparison.Ordinal) || !hasNamespaceUsing)
        {
            return false;
        }

        if (name.EndsWith("Attribute", StringComparison.Ordinal))
            name = name[..^9];

        if (name.Length == 0)
            return false;

        shortName = name;
        return true;
    }

    private sealed class UnitUsingFlags
    {
        public bool HasSystem { get; set; }

        public bool HasCSharp2Cuda { get; set; }

        public bool HasFunctions { get; set; }

        public bool HasStaticCudaCalls { get; set; }

        public bool HasCompilerServices { get; set; }

        public bool HasReflection { get; set; }

        public bool HasVersioning { get; set; }
    }

    private sealed class UnitContext(
        FastCompilationUnit unit,
        bool hasSystemUsing,
        bool hasCSharp2CudaUsing,
        bool hasFunctionsUsing,
        bool hasStaticCudaCallsUsing,
        bool hasCompilerServicesUsing,
        bool hasReflectionUsing,
        bool hasVersioningUsing)
    {
        public FastCompilationUnit Unit { get; } = unit;

        public bool HasSystemUsing { get; } = hasSystemUsing;

        public bool HasCSharp2CudaUsing { get; } = hasCSharp2CudaUsing;

        public bool HasFunctionsUsing { get; } = hasFunctionsUsing;

        public bool HasStaticCudaCallsUsing { get; } = hasStaticCudaCallsUsing;

        public bool HasCompilerServicesUsing { get; } = hasCompilerServicesUsing;

        public bool HasReflectionUsing { get; } = hasReflectionUsing;

        public bool HasVersioningUsing { get; } = hasVersioningUsing;
    }

    private sealed class SelectedClass(
        UnitContext unitContext,
        FastClassDecl declaration,
        bool hasTranspileAttribute,
        FastAccessibility effectiveAccessibility)
    {
        public UnitContext UnitContext { get; } = unitContext;

        public FastClassDecl Declaration { get; } = declaration;

        public bool HasTranspileAttribute { get; } = hasTranspileAttribute;

        public FastAccessibility EffectiveAccessibility { get; } = effectiveAccessibility;
    }

    private sealed class StructCandidate(
        FastStructDecl declaration,
        string filePath,
        string? @namespace,
        string? containingClass,
        FastAccessibility effectiveAccessibility,
        bool isUnsafeContext,
        bool isExternal,
        bool hasSystemUsing,
        bool hasFunctionsUsing)
    {
        public FastStructDecl Declaration { get; } = declaration;

        public string FilePath { get; } = filePath;

        public string? Namespace { get; } = @namespace;

        public string? ContainingClass { get; } = containingClass;

        public FastAccessibility EffectiveAccessibility { get; } = effectiveAccessibility;

        public bool IsUnsafeContext { get; } = isUnsafeContext;

        public bool IsExternal { get; } = isExternal;

        public bool HasSystemUsing { get; } = hasSystemUsing;

        public bool HasFunctionsUsing { get; } = hasFunctionsUsing;
    }

    private readonly record struct BoundStructCandidate(StructCandidate Candidate, FastStructSymbol Symbol);

    private readonly record struct StructScopeEntry(string ManagedName, FastAccessibility EffectiveAccessibility);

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
        private readonly Dictionary<string, StructScopeEntry> topLevelByScope = new(StringComparer.Ordinal);
        private readonly Dictionary<string, StructScopeEntry> nestedByScope = new(StringComparer.Ordinal);

        public bool TryRegister(StructCandidate candidate)
        {
            var ns = candidate.Namespace ?? string.Empty;
            var name = candidate.Declaration.Name;

            if (candidate.ContainingClass is null)
            {
                var key = string.Concat(ns, "|", name);
                var managed = string.IsNullOrEmpty(ns) ? name : string.Concat(ns, ".", name);
                return topLevelByScope.TryAdd(key, new StructScopeEntry(managed, candidate.EffectiveAccessibility));
            }

            var nestedKey = string.Concat(ns, "|", candidate.ContainingClass, "|", name);
            var nestedManaged = string.IsNullOrEmpty(ns)
                ? string.Concat(candidate.ContainingClass, ".", name)
                : string.Concat(ns, ".", candidate.ContainingClass, ".", name);
            return nestedByScope.TryAdd(nestedKey, new StructScopeEntry(nestedManaged, candidate.EffectiveAccessibility));
        }

        public bool TryResolveVisible(
            string name,
            string? currentNamespace,
            string? currentClass,
            out string structName,
            out string managedName,
            out FastAccessibility effectiveAccessibility)
        {
            var ns = currentNamespace ?? string.Empty;
            if (currentClass is not null)
            {
                var nestedKey = string.Concat(ns, "|", currentClass, "|", name);
                if (nestedByScope.TryGetValue(nestedKey, out var foundNested))
                {
                    structName = name;
                    managedName = foundNested.ManagedName;
                    effectiveAccessibility = foundNested.EffectiveAccessibility;
                    return true;
                }
            }

            if (topLevelByScope.TryGetValue(string.Concat(ns, "|", name), out var foundSameNs))
            {
                structName = name;
                managedName = foundSameNs.ManagedName;
                effectiveAccessibility = foundSameNs.EffectiveAccessibility;
                return true;
            }

            if (!string.IsNullOrEmpty(ns) && topLevelByScope.TryGetValue(string.Concat("|", name), out var foundGlobal))
            {
                structName = name;
                managedName = foundGlobal.ManagedName;
                effectiveAccessibility = foundGlobal.EffectiveAccessibility;
                return true;
            }

            structName = string.Empty;
            managedName = string.Empty;
            effectiveAccessibility = FastAccessibility.Private;
            return false;
        }
    }
}
