using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.BclSources;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.Semantics;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedObjectLayout;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class CudaMarkedMethodTranspiler
{
    public static List<MethodDeclarationSyntax> FindMarkedMethods(
        CSharpCompilation compilation,
        INamedTypeSymbol? attribute,
        bool validateInvalidTargets,
        ImmutableArray<Diagnostic>.Builder diagnostics,
        CudaCompilationAnalysis? compilationAnalysis = null)
    {
        if (attribute is null)
            return [];

        var trees = compilation.SyntaxTrees;
        var perTree = ScanMarkedMethodCandidates(
            trees,
            out var hasTranspileAlias,
            out var hasDirectCandidate,
            out var hasUnmarkedPartial);
        if (!hasTranspileAlias && !hasDirectCandidate)
            return [];
        if (hasTranspileAlias)
            perTree = CollectMarkedCandidates(trees, includeAllAttributed: true);
        else if (hasUnmarkedPartial)
            perTree = CollectMarkedCandidates(trees, includeAllAttributed: false);
        if (perTree is null)
            return [];

        var methods = new List<MethodDeclarationSyntax>();
        for (var i = 0; i < perTree.Count; i++)
        {
            var (tree, candidates) = perTree[i];
            var model = compilationAnalysis is not null
                ? compilationAnalysis.GetSemanticModel(tree)
                : compilation.GetSemanticModel(tree, ignoreAccessibility: true);
            for (var j = 0; j < candidates.Count; j++)
            {
                var candidate = candidates[j];
                if (model.GetDeclaredSymbol(candidate) is not IMethodSymbol symbol || !HasAttribute(symbol, attribute))
                    continue;
                if (!IsValidEntryMethod(symbol))
                {
                    if (validateInvalidTargets)
                    {
                        diagnostics.Add(Diagnostic.Create(
                            CudaDiagnostics.InvalidTranslationUnit,
                            candidate.Identifier.GetLocation(),
                            symbol.Name));
                    }
                    continue;
                }
                methods.Add(candidate);
            }
        }
        return methods;
    }

    private static List<(SyntaxTree Tree, List<MethodDeclarationSyntax> Candidates)>? ScanMarkedMethodCandidates(
        ImmutableArray<SyntaxTree> trees,
        out bool hasTranspileAlias,
        out bool hasDirectCandidate,
        out bool hasUnmarkedPartial)
    {
        List<(SyntaxTree, List<MethodDeclarationSyntax>)>? result = null;
        hasTranspileAlias = false;
        hasDirectCandidate = false;
        hasUnmarkedPartial = false;
        foreach (var tree in trees)
        {
            if (tree.GetRoot() is not CompilationUnitSyntax cu)
                continue;
            if (HasTranspileAliasInUsings(cu.Usings))
            {
                hasTranspileAlias = true;
                return null;
            }
            List<MethodDeclarationSyntax>? candidates = null;
            ScanMembersForMarkedCandidates(
                cu.Members,
                ref candidates,
                ref hasTranspileAlias,
                ref hasDirectCandidate,
                ref hasUnmarkedPartial);
            if (hasTranspileAlias)
                return null;
            if (candidates is not null)
            {
                result ??= [];
                result.Add((tree, candidates));
            }
        }
        return result;
    }

    private static void ScanMembersForMarkedCandidates(
        SyntaxList<MemberDeclarationSyntax> members,
        ref List<MethodDeclarationSyntax>? candidates,
        ref bool hasTranspileAlias,
        ref bool hasDirectCandidate,
        ref bool hasUnmarkedPartial)
    {
        for (var i = 0; i < members.Count; i++)
        {
            switch (members[i])
            {
                case MethodDeclarationSyntax method:
                    if (method.AttributeLists.Count > 0 && HasTranspileAttributeSyntax(method))
                    {
                        hasDirectCandidate = true;
                        candidates ??= [];
                        candidates.Add(method);
                    }
                    else if (!hasUnmarkedPartial && HasPartialModifier(method))
                    {
                        hasUnmarkedPartial = true;
                    }
                    break;
                case TypeDeclarationSyntax typeDecl:
                    ScanMembersForMarkedCandidates(
                        typeDecl.Members,
                        ref candidates,
                        ref hasTranspileAlias,
                        ref hasDirectCandidate,
                        ref hasUnmarkedPartial);
                    break;
                case BaseNamespaceDeclarationSyntax nsDecl:
                    if (HasTranspileAliasInUsings(nsDecl.Usings))
                    {
                        hasTranspileAlias = true;
                        return;
                    }
                    ScanMembersForMarkedCandidates(
                        nsDecl.Members,
                        ref candidates,
                        ref hasTranspileAlias,
                        ref hasDirectCandidate,
                        ref hasUnmarkedPartial);
                    if (hasTranspileAlias)
                        return;
                    break;
            }
        }
    }

    private static bool HasTranspileAliasInUsings(SyntaxList<UsingDirectiveSyntax> usings)
    {
        for (var i = 0; i < usings.Count; i++)
        {
            var directive = usings[i];
            if (directive.Alias is not null &&
                directive.NamespaceOrType is NameSyntax targetName &&
                IsTranspileAttributeIdentifier(GetRightmostIdentifier(targetName)))
            {
                return true;
            }
        }
        return false;
    }

    private static List<(SyntaxTree Tree, List<MethodDeclarationSyntax> Candidates)>? CollectMarkedCandidates(
        ImmutableArray<SyntaxTree> trees,
        bool includeAllAttributed)
    {
        List<(SyntaxTree, List<MethodDeclarationSyntax>)>? result = null;
        foreach (var tree in trees)
        {
            if (tree.GetRoot() is not CompilationUnitSyntax cu)
                continue;
            List<MethodDeclarationSyntax>? candidates = null;
            CollectCandidatesFromMembers(cu.Members, includeAllAttributed, ref candidates);
            if (candidates is not null)
            {
                result ??= [];
                result.Add((tree, candidates));
            }
        }
        return result;
    }

    private static void CollectCandidatesFromMembers(
        SyntaxList<MemberDeclarationSyntax> members,
        bool includeAllAttributed,
        ref List<MethodDeclarationSyntax>? candidates)
    {
        for (var i = 0; i < members.Count; i++)
        {
            switch (members[i])
            {
                case MethodDeclarationSyntax method:
                    if ((method.AttributeLists.Count > 0 &&
                            (includeAllAttributed || HasTranspileAttributeSyntax(method))) ||
                        HasPartialModifier(method))
                    {
                        candidates ??= [];
                        candidates.Add(method);
                    }
                    break;
                case TypeDeclarationSyntax typeDecl:
                    CollectCandidatesFromMembers(typeDecl.Members, includeAllAttributed, ref candidates);
                    break;
                case BaseNamespaceDeclarationSyntax nsDecl:
                    CollectCandidatesFromMembers(nsDecl.Members, includeAllAttributed, ref candidates);
                    break;
            }
        }
    }

    private static bool HasTranspileAttributeSyntax(MethodDeclarationSyntax method)
    {
        var lists = method.AttributeLists;
        for (var i = 0; i < lists.Count; i++)
        {
            var attrs = lists[i].Attributes;
            for (var j = 0; j < attrs.Count; j++)
            {
                if (IsTranspileAttributeIdentifier(GetRightmostIdentifier(attrs[j].Name)))
                    return true;
            }
        }
        return false;
    }

    private static bool HasPartialModifier(MethodDeclarationSyntax method)
    {
        var modifiers = method.Modifiers;
        for (var i = 0; i < modifiers.Count; i++)
        {
            if (modifiers[i].RawKind == (int)SyntaxKind.PartialKeyword)
                return true;
        }
        return false;
    }

    private static string GetRightmostIdentifier(NameSyntax name) =>
        name switch
        {
            QualifiedNameSyntax qualified => qualified.Right.Identifier.ValueText,
            AliasQualifiedNameSyntax aliasQualified => aliasQualified.Name.Identifier.ValueText,
            SimpleNameSyntax simple => simple.Identifier.ValueText,
            _ => string.Empty
        };

    private static bool IsTranspileAttributeIdentifier(string identifier) =>
        identifier is "TranspileToCUDA" or "TranspileToCUDAAttribute";

    private static bool IsValidEntryMethod(IMethodSymbol symbol)
    {
        if (!symbol.IsStatic || symbol.IsGenericMethod || symbol.IsAsync ||
            symbol.ReturnsByRef || symbol.ReturnsByRefReadonly)
        {
            return false;
        }
        for (var t = symbol.ContainingType; t is not null; t = t.ContainingType)
        {
            if (t.IsGenericType)
                return false;
        }
        foreach (var parameter in symbol.Parameters)
        {
            if (parameter.RefKind == RefKind.In || parameter.IsParams)
                return false;
        }
        return true;
    }

    public static CudaTranspilationResult Transpile(
        CSharpCompilation compilation,
        IReadOnlyList<MethodDeclarationSyntax> markedMethods,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics,
        CudaCompilationAnalysis? compilationAnalysis = null)
    {
        var context = new MarkedContext(compilation, options, diagnostics, compilationAnalysis);
        var queue = new Queue<MarkedMethodPlan>();
        var requestedPath = GetRequestedOutputPath(markedMethods, context);
        if (context.HasErrors())
            return Failed(diagnostics);

        foreach (var syntax in markedMethods)
        {
            var model = context.GetSemanticModel(syntax.SyntaxTree);
            if (model.GetDeclaredSymbol(syntax) is not IMethodSymbol symbol)
                continue;
            var plan = CreateMethodPlan(symbol, syntax, model, isEntryPoint: true, context);
            context.EntryPoints.Add(plan);
            context.Methods[symbol] = plan;
            queue.Enqueue(plan);
        }

        DiscoverAllReachable(context, queue);
        if (context.HasErrors())
            return Failed(diagnostics);

        RunAnalysisAndLoweringPasses(context);
        if (context.HasErrors())
            return Failed(diagnostics);

        var emitter = new CudaMarkedMethodEmitter(context);
        var source = emitter.Emit();
        if (context.HasErrors())
            return Failed(diagnostics);

        var entryPoints = BuildEntryPointList(context);
        return new CudaTranspilationResult(
            source,
            diagnostics.ToImmutable(),
            requestedOutputPath: requestedPath,
            entryPoints: entryPoints);
    }

    private static ImmutableArray<CudaEntryPoint> BuildEntryPointList(MarkedContext context)
    {
        var builder = ImmutableArray.CreateBuilder<CudaEntryPoint>(context.EntryPoints.Count);
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(context.EntryPoints))
        {
            builder.Add(new CudaEntryPoint(
                $"{entry.Symbol.ContainingType?.ToDisplayString()}.{entry.Symbol.Name}",
                entry.EmittedName));
        }
        return builder.MoveToImmutable();
    }

    private static void RunAnalysisAndLoweringPasses(MarkedContext context)
    {
        ValidateYieldIterators(context);
        if (context.HasErrors())
            return;

        AssignDisambiguatedNames(context);
        PropagateHeapAllocationFlags(context);
        RunCombinedMutabilityStaticAndErrorFixpoint(context);
        SpecializeCollectionHelpers(context);
        PropagateHeapAllocationFlags(context);
        AnalyzeLambdas(context);
        if (context.HasErrors())
            return;

        ValidateRecursionSupport(context);
        ValidateObjectTypes(context);
        ValidateNonEntrySequenceHelpers(context);
        if (context.HasErrors())
            return;

        if (context.GenericMathCatalog is { } genericCatalog)
            CudaMarkedMethodEmitter.PropagateGenericSpecializationFlags(genericCatalog);
        RunCombinedMutabilityStaticAndErrorFixpoint(context);
        AssignParameterNames(context);
        LowerSupportedRecursion(context);
        if (context.HasErrors())
            return;

        AnalyzeAllLoops(context);
    }

    private static CudaTranspilationResult Failed(ImmutableArray<Diagnostic>.Builder diagnostics) =>
        new(string.Empty, diagnostics.ToImmutable());

    private static string? GetRequestedOutputPath(
        IReadOnlyList<MethodDeclarationSyntax> markedMethods,
        MarkedContext context)
    {
        var attribute = context.CompilationAnalysis is { } analysis
            ? analysis.Catalog.TranspileToCUDAAttributeType
            : new CudaSymbolCatalog(context.Compilation).TranspileToCUDAAttributeType;
        if (attribute is null)
            return null;
        string? normalizedPath = null;
        foreach (var syntax in markedMethods)
        {
            var model = context.GetSemanticModel(syntax.SyntaxTree);
            if (model.GetDeclaredSymbol(syntax) is not IMethodSymbol symbol)
                continue;
            var marker = FindAttribute(symbol, attribute);
            if (marker is not { ConstructorArguments: [{ Value: string raw }] } || string.IsNullOrWhiteSpace(raw))
                continue;
            if (!CudaOutputPath.TryNormalize(raw, out var candidate))
            {
                context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.InvalidOutputPath, syntax.Identifier.GetLocation(), raw));
                continue;
            }
            if (normalizedPath is null)
                normalizedPath = candidate;
            else if (!string.Equals(normalizedPath, candidate, StringComparison.Ordinal))
                context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.ConflictingOutputPaths, syntax.Identifier.GetLocation(), candidate, normalizedPath));
        }
        return normalizedPath;
    }

    private static MarkedMethodPlan CreateMethodPlan(
        IMethodSymbol symbol,
        MethodDeclarationSyntax syntax,
        SemanticModel model,
        bool isEntryPoint,
        MarkedContext context)
    {
        var symbolParams = symbol.Parameters;
        var paramBuilder = ImmutableArray.CreateBuilder<MarkedParam>(symbolParams.Length);
        var usesNullable = IsNullableType(symbol.ReturnType);
        foreach (var parameter in symbolParams)
        {
            paramBuilder.Add(CreateParam(parameter));
            if (!usesNullable && IsNullableType(parameter.Type))
                usesNullable = true;
        }
        var (returnKind, returnElem, tupleFields) = ClassifyReturnType(symbol.ReturnType);
        var plan = new MarkedMethodPlan(
            symbol,
            syntax,
            model,
            symbol.Name,
            isEntryPoint,
            paramBuilder.MoveToImmutable(),
            returnKind,
            returnElem,
            tupleFields);
        if (usesNullable)
        {
            plan.UsesNullable = true;
            context.UsesNullable = true;
        }
        if (!isEntryPoint && MarkedYieldInliner.IsYieldIteratorMethod(syntax))
            plan.IsUnspecializedTemplate = true;
        RecordMethodSignatureTypeUsage(symbol, plan, context);
        return plan;
    }

    private static void RecordMethodSignatureTypeUsage(IMethodSymbol symbol, MarkedMethodPlan plan, MarkedContext context)
    {
        for (var i = 0; i < symbol.Parameters.Length; i++)
            RecordTypeUsageForMethod(symbol.Parameters[i].Type, plan, context);
        RecordTypeUsageForMethod(symbol.ReturnType, plan, context);
    }

    private static void RecordTypeUsageForMethod(ITypeSymbol? type, MarkedMethodPlan method, MarkedContext context)
    {
        if (type is null)
            return;
        if (MarkedStringHelpers.IsStringType(type))
        {
            context.UsesStringHelper = true;
            return;
        }
        if (IsDictionaryType(type) || IsHashSetType(type))
        {
            context.UsesDictionaryHelper = true;
            return;
        }
        if (MarkedRandomHelper.IsRandomType(type))
        {
            context.UsesRandomHelper = true;
            return;
        }
        RecordMethodNumericType(type, method, context);
    }

    internal static MarkedMethodPlan CreateInstanceMethodPlan(
        IMethodSymbol symbol,
        MethodDeclarationSyntax syntax,
        SemanticModel model,
        MarkedClassPlan owner,
        MarkedContext context)
    {
        var plan = CreateMethodPlan(symbol, syntax, model, isEntryPoint: false, context);
        plan.IsInstanceMember = true;
        plan.OwnerClass = owner;
        if (symbol.IsAbstract || (syntax.Body is null && syntax.ExpressionBody is null))
            plan.IsUnspecializedTemplate = true;
        return plan;
    }

    private static void DiscoverAllReachable(MarkedContext context, Queue<MarkedMethodPlan> queue)
    {
        var scannedCtors = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        var scannedProps = new HashSet<IPropertySymbol>(SymbolEqualityComparer.Default);
        var scannedGenericMethods = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        var progress = true;
        while (progress)
        {
            var beforeClasses = context.ClassList.Count;
            var beforeMethods = context.Methods.Count;
            var beforeCtors = context.ConstructorPlans.Count;
            var beforeProps = context.PropertyPlans.Count;
            DiscoverReachableMembers(context, queue);
            ScanPendingConstructors(scannedCtors, context, queue);
            ScanPendingProperties(scannedProps, context, queue);
            AnalyzeClasses(context, queue);
            DiscoverGenericAndInterfaceCalls(scannedGenericMethods, context, queue);
            progress = queue.Count > 0 ||
                       context.ClassList.Count != beforeClasses ||
                       context.Methods.Count != beforeMethods ||
                       context.ConstructorPlans.Count != beforeCtors ||
                       context.PropertyPlans.Count != beforeProps;
        }
        context.GenericMathCatalog = MarkedGenericMathSpecializer.GetCatalog(context);
    }

    private static void DiscoverGenericAndInterfaceCalls(
        HashSet<IMethodSymbol> scannedGenericMethods,
        MarkedContext context,
        Queue<MarkedMethodPlan> queue)
    {
        var snapshot = new List<MarkedMethodPlan>(context.Methods.Count);
        var known = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        foreach (var pair in context.Methods)
        {
            snapshot.Add(pair.Value);
            known.Add(pair.Key);
        }

        for (var i = 0; i < snapshot.Count; i++)
        {
            var method = snapshot[i];
            if (!scannedGenericMethods.Add(method.Symbol))
                continue;
            MarkedGenericMathSpecializer.DiscoverGenericCallsInMethod(method, context);
        }

        if (context.Methods.Count == known.Count)
            return;

        foreach (var pair in context.Methods)
        {
            if (known.Add(pair.Key))
                queue.Enqueue(pair.Value);
        }
    }

    private static void ScanPendingConstructors(HashSet<IMethodSymbol> scanned, MarkedContext context, Queue<MarkedMethodPlan> queue)
    {
        if (context.ConstructorPlans.Count == scanned.Count)
            return;
        foreach (ref readonly var ctor in CollectionsMarshal.AsSpan(context.ConstructorPlans.Values.ToList()))
        {
            if (!scanned.Add(ctor.Symbol))
                continue;
            var temp = CreateTempPlanForScan(ctor.Symbol, ctor.Model, ctor.Owner, ctor.UsesMemoryArena, ctor.UsesError);
            var body = (SyntaxNode?)ctor.Syntax.Body ?? ctor.Syntax.ExpressionBody?.Expression;
            if (ctor.Syntax.Initializer is { } init)
                InspectSyntaxRoot(init, temp, context, queue);
            if (body is not null)
                InspectSyntaxRoot(body, temp, context, queue);
            ctor.UsesMemoryArena |= temp.UsesMemoryArena;
            ctor.UsesError |= temp.UsesError;
        }
    }

    private static void ScanPendingProperties(HashSet<IPropertySymbol> scanned, MarkedContext context, Queue<MarkedMethodPlan> queue)
    {
        if (context.PropertyPlans.Count == scanned.Count)
            return;
        foreach (ref readonly var prop in CollectionsMarshal.AsSpan(context.PropertyPlans.Values.ToList()))
        {
            if (!scanned.Add(prop.Symbol))
                continue;
            var sym = prop.Symbol.GetMethod ?? prop.Symbol.SetMethod;
            if (sym is null)
                continue;
            var temp = CreateTempPlanForScan(sym, prop.Model, prop.Owner, prop.UsesMemoryArena, prop.UsesError);
            InspectSyntaxRoot(prop.Syntax, temp, context, queue);
            prop.UsesMemoryArena |= temp.UsesMemoryArena;
            prop.UsesError |= temp.UsesError;
        }
    }

    private static MarkedMethodPlan CreateTempPlanForScan(IMethodSymbol sym, SemanticModel model, MarkedClassPlan owner, bool usesArena, bool usesError)
    {
        var syntax = SyntaxFactory.MethodDeclaration(SyntaxFactory.PredefinedType(SyntaxFactory.Token(SyntaxKind.VoidKeyword)), sym.Name);
        return new MarkedMethodPlan(sym, syntax, model, sym.Name, false, [], MarkedReturnKind.Void, null, [])
        {
            IsInstanceMember = true,
            OwnerClass = owner,
            UsesMemoryArena = usesArena,
            UsesError = usesError
        };
    }

    private static void InspectSyntaxRoot(SyntaxNode body, MarkedMethodPlan temp, MarkedContext context, Queue<MarkedMethodPlan> queue)
    {
        CheckUnsupportedCheckedSyntax(body, temp.Model, context);
        if (context.GetRootOperation(body, temp.Model) is not { } root)
            return;
        foreach (var node in root.DescendantsAndSelf())
            InspectNode(node, temp, context, queue);
    }

    private static void AnalyzeAllLoops(MarkedContext context)
    {
        foreach (var method in context.Methods.Values)
        {
            if (!method.IsUnspecializedTemplate && !context.RecursionHelpers.ContainsKey(method.Symbol))
                CudaMarkedLoopAdapter.Analyze(method, context);
        }
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
        {
            var spec = context.EmittedSpecializations[i];
            CudaMarkedLoopAdapter.Analyze(spec, context);
            if (HasLocalListRefParameter(spec.Parameters))
                spec.ForceSingleThread = true;
        }
        CudaMarkedLoopAdapter.PropagateLoopFlagsFixpoint(context);
    }

    private static bool HasLocalListRefParameter(ImmutableArray<MarkedParam> parameters)
    {
        foreach (var parameter in parameters)
        {
            if (parameter.Kind == MarkedParamKind.LocalListRef)
                return true;
        }
        return false;
    }

    private static void AssignDisambiguatedNames(MarkedContext context)
    {
        AssignEntryNames(context);
        AssignDeviceMethodNames(context);
        AssignStructNames(context);
        AssignObjectMemberNames(context);
        AssignStaticNames(context);
    }

    private static void AssignObjectMemberNames(MarkedContext context)
    {
        if (context.ClassList.Count > 0)
        {
            var usedTypes = new HashSet<string>(context.StructNames.Values, StringComparer.Ordinal);
            foreach (ref readonly var plan in CollectionsMarshal.AsSpan(context.ClassList))
            {
                if (!context.StructNames.TryGetValue(plan.Symbol, out var name))
                {
                    name = MakeUnique(SanitizeIdentifier(plan.Symbol.Name), usedTypes);
                    context.StructNames[plan.Symbol] = name;
                }
                plan.CudaName = name;
            }
        }
        if (context.ConstructorPlans.Count > 0)
        {
            var usedCtors = new HashSet<string>(StringComparer.Ordinal);
            foreach (var ctor in context.ConstructorPlans.Values)
                ctor.CudaName = MakeUnique($"{ctor.Owner.CudaName}_ctor", usedCtors);
        }
        if (context.PropertyPlans.Count > 0)
        {
            var usedProps = new HashSet<string>(StringComparer.Ordinal);
            foreach (var prop in context.PropertyPlans.Values)
            {
                if (prop.Symbol.GetMethod is not null)
                    prop.GetterName = MakeUnique($"{prop.Owner.CudaName}_get_{prop.Symbol.Name}", usedProps);
                if (prop.Symbol.SetMethod is not null)
                    prop.SetterName = MakeUnique($"{prop.Owner.CudaName}_set_{prop.Symbol.Name}", usedProps);
            }
        }
    }

    private static void AssignStaticNames(MarkedContext context)
    {
        if (context.Statics.Count == 0)
            return;
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var entry in context.Statics.Values)
            counts[entry.Symbol.Name] = counts.GetValueOrDefault(entry.Symbol.Name) + 1;

        var used = new HashSet<string>(StringComparer.Ordinal);
        foreach (ref readonly var key in CollectionsMarshal.AsSpan(context.Statics.Keys.OrderBy(static k => k.ToDisplayString(), StringComparer.Ordinal).ToList()))
        {
            var entry = context.Statics[key];
            var candidate = counts[entry.Symbol.Name] == 1
                ? entry.Symbol.Name
                : SanitizeIdentifier($"{entry.Symbol.ContainingType?.Name}_{entry.Symbol.Name}");
            context.Statics[key] = entry with { CudaName = MakeUnique(candidate, used) };
        }
    }

    private static void AssignParameterNames(MarkedContext context)
    {
        foreach (var method in context.Methods.Values)
            AssignSingleMethodParameterNames(method, context);
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
            AssignSingleMethodParameterNames(context.EmittedSpecializations[i], context);
    }

    private static void AssignSingleMethodParameterNames(MarkedMethodPlan method, MarkedContext context)
    {
        var reserved = new HashSet<string>(StringComparer.Ordinal)
        {
            "result", "result_length", "result_count", "error"
        };
        foreach (var field in method.TupleFields)
            reserved.Add("result_" + field.Name);
        foreach (var s in context.GetUsedStatics(method))
        {
            reserved.Add(s.CudaName);
            reserved.Add(s.CudaName + "_length");
        }

        var updated = ImmutableArray.CreateBuilder<MarkedParam>(method.Parameters.Length);
        foreach (var p in method.Parameters)
        {
            var candidate = reserved.Contains(p.Name) ||
                p.Name.StartsWith("c2c_", StringComparison.Ordinal) ||
                p.Name.StartsWith("csharp2cuda_", StringComparison.Ordinal)
                ? $"param_{p.Name}"
                : p.Name;
            var name = MakeUnique(candidate, reserved);
            reserved.Add(name + "_length");
            reserved.Add(name + "_count");
            reserved.Add(name + "_rows");
            reserved.Add(name + "_columns");
            updated.Add(p with { Name = name });
        }
        method.Parameters = updated.MoveToImmutable();
    }

    private static void AssignEntryNames(MarkedContext context)
    {
        var nameCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(context.EntryPoints))
            nameCounts[entry.Symbol.Name] = nameCounts.GetValueOrDefault(entry.Symbol.Name) + 1;

        var used = new HashSet<string>(StringComparer.Ordinal);
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(context.EntryPoints))
        {
            var baseName = nameCounts[entry.Symbol.Name] == 1
                ? entry.Symbol.Name
                : SanitizeIdentifier($"{entry.Symbol.ContainingType?.ToDisplayString()}_{entry.Symbol.Name}");
            entry.EmittedName = MakeUnique(baseName, used);
        }
    }

    private static void AssignDeviceMethodNames(MarkedContext context)
    {
        List<MarkedMethodPlan>? methods = null;
        foreach (var method in context.Methods.Values)
        {
            if (!method.IsEntryPoint)
                (methods ??= []).Add(method);
        }
        if (methods is null)
            return;

        var simpleCounts = new Dictionary<string, int>(methods.Count, StringComparer.Ordinal);
        foreach (ref readonly var m in CollectionsMarshal.AsSpan(methods))
        {
            var simple = BuildSimpleDeviceName(m.Symbol);
            simpleCounts[simple] = simpleCounts.GetValueOrDefault(simple) + 1;
        }

        var used = new HashSet<string>(context.EntryPoints.Count + methods.Count, StringComparer.Ordinal);
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(context.EntryPoints))
            used.Add(entry.EmittedName);
        foreach (ref readonly var m in CollectionsMarshal.AsSpan(methods))
        {
            var simple = BuildSimpleDeviceName(m.Symbol);
            var candidate = simpleCounts[simple] == 1
                ? simple
                : SanitizeIdentifier(
                    $"{m.Symbol.ContainingType?.ToDisplayString()}_{m.Symbol.Name}_" +
                    string.Join("_", m.Symbol.Parameters.Select(static p => p.Type.ToDisplayString())));
            m.EmittedName = MakeUnique(candidate, used);
        }
    }

    private static string BuildSimpleDeviceName(IMethodSymbol symbol)
    {
        var type = symbol.ContainingType?.Name;
        return string.IsNullOrEmpty(type) ? symbol.Name : $"{type}_{symbol.Name}";
    }

    private static void AssignStructNames(MarkedContext context)
    {
        if (context.Structs.Count == 0)
            return;
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (ref readonly var s in CollectionsMarshal.AsSpan(context.Structs))
            counts[s.Name] = counts.GetValueOrDefault(s.Name) + 1;

        var used = new HashSet<string>(StringComparer.Ordinal);
        foreach (ref readonly var s in CollectionsMarshal.AsSpan(context.Structs))
        {
            var candidate = counts[s.Name] == 1 ? s.Name : SanitizeIdentifier(s.ToDisplayString());
            context.StructNames[s] = MakeUnique(candidate, used);
        }
    }

    private static string MakeUnique(string candidate, HashSet<string> used)
    {
        var name = candidate;
        var suffix = 2;
        while (!used.Add(name))
            name = $"{candidate}_{suffix++}";
        return name;
    }

    private static void ValidateYieldIterators(MarkedContext context)
    {
        foreach (var method in context.Methods.Values)
            MarkedYieldInliner.ValidateNoEscapingIterators(method.Syntax, method.Symbol, method.Model, context, method.IsEntryPoint);
    }

    private static void AnalyzeLambdas(MarkedContext context)
    {
        var analysis = MarkedLambdaAnalyzer.Analyze(context);
        context.LambdaAnalysis = analysis;
        foreach (var templateSymbol in analysis.UnspecializedDelegateTemplates)
        {
            if (context.Methods.TryGetValue(templateSymbol, out var templatePlan))
                templatePlan.IsUnspecializedTemplate = true;
        }
    }

    private static void ValidateRecursionSupport(MarkedContext context)
    {
        var analysis = MarkedRecursionLowerer.Analyze(context);
        context.RecursionAnalysis = analysis;
        for (var i = 0; i < analysis.RecursiveComponents.Length; i++)
        {
            var component = analysis.RecursiveComponents[i];
            if (!IsLowerableRecursionComponent(component, context))
                ReportUnsupportedRecursionCycle(component, context);
        }
    }

    private static bool IsLowerableRecursionComponent(
        MarkedRecursionLowerer.RecursionComponent component,
        MarkedContext context)
    {
        for (var i = 0; i < component.Members.Length; i++)
        {
            if (!context.Methods.TryGetValue(component.Members[i], out var plan))
                return false;
            if (plan.IsEntryPoint || plan.IsInstanceMember ||
                plan.ReturnKind is MarkedReturnKind.Sequence or MarkedReturnKind.Tuple)
            {
                return false;
            }
            for (var p = 0; p < plan.Parameters.Length; p++)
            {
                if (plan.Parameters[p].Kind != MarkedParamKind.Scalar)
                    return false;
            }
        }
        return true;
    }

    private static void ReportUnsupportedRecursionCycle(
        MarkedRecursionLowerer.RecursionComponent component,
        MarkedContext context)
    {
        var count = component.Members.Length;
        if (count == 0)
            return;
        var names = new string[count + 1];
        for (var i = 0; i < count; i++)
            names[i] = component.Members[i].Name;
        names[count] = component.Members[0].Name;
        var cycle = string.Join(" -> ", names);
        var anchor = context.Methods.TryGetValue(component.Members[0], out var first)
            ? first.Syntax.Identifier.GetLocation()
            : Location.None;
        context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.RecursiveCall, anchor, cycle));
    }

    private static void LowerSupportedRecursion(MarkedContext context)
    {
        var analysis = context.RecursionAnalysis ??= MarkedRecursionLowerer.Analyze(context);
        if (analysis.RecursiveComponents.Length == 0)
            return;
        var addedStackHelper = false;
        var addedDivHelpers = false;
        var flagsChanged = false;
        for (var i = 0; i < analysis.RecursiveComponents.Length; i++)
        {
            var component = analysis.RecursiveComponents[i];
            if (!IsLowerableRecursionComponent(component, context))
                continue;
            if (component.IsMutual)
                LowerMutualRecursionComponent(component, analysis, context, ref addedStackHelper, ref addedDivHelpers, ref flagsChanged);
            else
                LowerSelfRecursionComponent(component, analysis, context, ref addedStackHelper, ref addedDivHelpers, ref flagsChanged);
        }
        if (flagsChanged)
            RunCombinedMutabilityStaticAndErrorFixpoint(context);
    }

    private static void LowerMutualRecursionComponent(
        MarkedRecursionLowerer.RecursionComponent component,
        MarkedRecursionLowerer.RecursionAnalysisResult analysis,
        MarkedContext context,
        ref bool addedStackHelper,
        ref bool addedDivHelpers,
        ref bool flagsChanged)
    {
        Func<ITypeSymbol, string> formatType = type => FormatRecursionCudaType(type, context);
        var dispatched = MarkedRecursionLowerer.LowerMutualComponent(component, context, formatType);
        ApplyRecursionExtraHelpers(dispatched, context, ref addedStackHelper, ref addedDivHelpers);
        for (var i = 0; i < component.Members.Length; i++)
        {
            var memberSymbol = component.Members[i];
            if (!context.Methods.TryGetValue(memberSymbol, out var plan))
                continue;
            var memberLowered = MarkedRecursionLowerer.LowerMethod(plan, analysis, context, formatType);
            ApplyRecursionExtraHelpers(memberLowered, context, ref addedStackHelper, ref addedDivHelpers);
            ApplyRecursionFlagsToMethod(plan, dispatched, context, ref flagsChanged);
            ApplyRecursionFlagsToMethod(plan, memberLowered, context, ref flagsChanged);
            context.RecursionHelpers[memberSymbol] = memberLowered.LoweredBody;
        }
    }

    private static void LowerSelfRecursionComponent(
        MarkedRecursionLowerer.RecursionComponent component,
        MarkedRecursionLowerer.RecursionAnalysisResult analysis,
        MarkedContext context,
        ref bool addedStackHelper,
        ref bool addedDivHelpers,
        ref bool flagsChanged)
    {
        var memberSymbol = component.Members[0];
        if (!context.Methods.TryGetValue(memberSymbol, out var plan))
            return;
        Func<ITypeSymbol, string> formatType = type => FormatRecursionCudaType(type, context);
        var lowered = MarkedRecursionLowerer.LowerMethod(plan, analysis, context, formatType);
        ApplyRecursionExtraHelpers(lowered, context, ref addedStackHelper, ref addedDivHelpers);
        ApplyRecursionFlagsToMethod(plan, lowered, context, ref flagsChanged);
        context.RecursionHelpers[memberSymbol] = lowered.LoweredBody;
    }

    private static void ApplyRecursionExtraHelpers(
        MarkedRecursionLowerer.RecursionLowerResult result,
        MarkedContext context,
        ref bool addedStackHelper,
        ref bool addedDivHelpers)
    {
        if (result.UsesStackHelper && !addedStackHelper)
        {
            addedStackHelper = true;
            context.EmittedExtraHelpers.Add(MarkedRecursionLowerer.StackHelper);
        }
        if (result.UsesDivHelpers && !addedDivHelpers)
        {
            addedDivHelpers = true;
            context.EmittedExtraHelpers.Add(MarkedRecursionLowerer.DivHelpers);
        }
        if (result.FrameStructDefinition.Length > 0)
            context.EmittedExtraHelpers.Add(result.FrameStructDefinition);
        if (result.DispatcherDefinition.Length > 0)
            context.EmittedExtraHelpers.Add(result.DispatcherDefinition);
        if (result.UsesIntHelpers)
            context.UsesIntHelpers = true;
    }

    private static void ApplyRecursionFlagsToMethod(
        MarkedMethodPlan plan,
        MarkedRecursionLowerer.RecursionLowerResult result,
        MarkedContext context,
        ref bool flagsChanged)
    {
        if (result.UsesMemoryArena)
        {
            context.UsesMemoryArena = true;
            if (!plan.UsesMemoryArena)
            {
                plan.UsesMemoryArena = true;
                flagsChanged = true;
            }
        }
        if (result.UsesError && !plan.UsesError)
        {
            plan.UsesError = true;
            flagsChanged = true;
        }
    }

    private static string FormatRecursionCudaType(ITypeSymbol type, MarkedContext context)
    {
        if (MarkedNumericTypes.TryFormatCudaType(type, elem => FormatRecursionCudaType(elem, context), out var numericCuda))
            return numericCuda;
        if (type is INamedTypeSymbol named && context.StructNames.TryGetValue(named, out var structName))
            return structName;
        return MarkedRecursionLowerer.DefaultFormatType(type);
    }

    private static void ValidateNonEntrySequenceHelpers(MarkedContext context)
    {
        foreach (var method in context.Methods.Values)
        {
            if (!method.IsEntryPoint && method.ReturnKind == MarkedReturnKind.Sequence)
            {
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.NoTranslation,
                    method.Syntax.ReturnType.GetLocation(),
                    $"{method.Symbol.ContainingType?.Name}.{method.Symbol.Name}",
                    "a helper method can't return a sequence",
                    "Allocate the array in the marked entry method and pass it into the helper"));
            }
        }
    }

    private static void ValidateObjectTypes(MarkedContext context)
    {
        foreach (var method in context.Methods.Values)
        {
            if (IsObjectType(method.Symbol.ReturnType))
                ReportUnsupportedObject(method.Syntax.ReturnType.GetLocation(), method.Symbol.ReturnType, context);
            foreach (var param in method.Symbol.Parameters)
            {
                if (IsObjectType(param.Type))
                    ReportUnsupportedObject(param.Locations.FirstOrDefault() ?? method.Syntax.GetLocation(), param.Type, context);
            }
            var body = (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression;
            if (body is null)
                continue;
            var lockObjects = CollectLockOnlyObjects(body, method.Model);
            foreach (var symbol in lockObjects)
                context.LockOnlyObjects.Add(symbol);

            foreach (var decl in body.DescendantNodes().OfType<VariableDeclaratorSyntax>())
            {
                if (method.Model.GetDeclaredSymbol(decl) is ILocalSymbol local &&
                    IsObjectType(local.Type) &&
                    !context.LockOnlyObjects.Contains(local))
                {
                    ReportUnsupportedObject(decl.Identifier.GetLocation(), local.Type, context);
                }
            }
        }
    }

    private static HashSet<ISymbol> CollectLockOnlyObjects(SyntaxNode body, SemanticModel model)
    {
        var lockTargets = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        foreach (var lockStmt in body.DescendantNodes().OfType<LockStatementSyntax>())
        {
            if (model.GetSymbolInfo(lockStmt.Expression).Symbol is ISymbol sym && IsObjectSymbol(sym))
                lockTargets.Add(sym);
        }
        if (lockTargets.Count == 0)
            return lockTargets;
        var nonLockUses = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        foreach (var id in body.DescendantNodes().OfType<IdentifierNameSyntax>())
        {
            if (id.Parent is LockStatementSyntax ls && ReferenceEquals(ls.Expression, id))
                continue;
            if (model.GetSymbolInfo(id).Symbol is ISymbol sym && lockTargets.Contains(sym))
                nonLockUses.Add(sym);
        }
        lockTargets.ExceptWith(nonLockUses);
        return lockTargets;
    }

    private static bool IsObjectSymbol(ISymbol sym) =>
        sym is ILocalSymbol l && IsObjectType(l.Type) ||
        sym is IFieldSymbol f && IsObjectType(f.Type);

    private static bool IsObjectType(ITypeSymbol type) => type.SpecialType == SpecialType.System_Object;

    private static void ReportUnsupportedObject(Location location, ITypeSymbol type, MarkedContext context) =>
        context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.UnsupportedType, location, type.ToDisplayString()));

    internal static MarkedParam CreateParam(IParameterSymbol param)
    {
        if (param.RefKind is RefKind.Ref or RefKind.Out && !IsSequenceType(param.Type, out _))
            return new MarkedParam(param, param.Name, MarkedParamKind.RefOrOutScalar, param.Type, false);
        if (param.Type is IArrayTypeSymbol { Rank: 2 } array2D)
            return new MarkedParam(param, param.Name, MarkedParamKind.Array2D, array2D.ElementType, true);
        if (IsSequenceType(param.Type, out var elemType))
            return new MarkedParam(param, param.Name, MarkedParamKind.ReadOnlySequence, elemType, true, IsCollectionInterface(param.Type, out _));
        return new MarkedParam(param, param.Name, MarkedParamKind.Scalar, param.Type, true);
    }

    internal static (MarkedReturnKind Kind, ITypeSymbol? ElementType, ImmutableArray<MarkedTupleField> TupleFields)
        ClassifyReturnType(ITypeSymbol returnType)
    {
        if (returnType.SpecialType == SpecialType.System_Void)
            return (MarkedReturnKind.Void, null, []);
        if (returnType is INamedTypeSymbol { IsTupleType: true } tuple)
        {
            var fields = tuple.TupleElements
                .Select(static (element, index) => new MarkedTupleField(
                    string.IsNullOrEmpty(element.Name) ? $"Item{index + 1}" : element.Name,
                    element.Type))
                .ToImmutableArray();
            return (MarkedReturnKind.Tuple, null, fields);
        }
        if (returnType is IArrayTypeSymbol { Rank: 1 } array)
            return (MarkedReturnKind.Sequence, array.ElementType, []);
        if (IsListType(returnType) && returnType is INamedTypeSymbol list)
            return (MarkedReturnKind.Sequence, list.TypeArguments[0], []);
        return (MarkedReturnKind.Scalar, returnType, []);
    }

    private static void DiscoverReachableMembers(MarkedContext context, Queue<MarkedMethodPlan> queue)
    {
        while (queue.Count > 0)
        {
            var current = queue.Dequeue();
            var body = (SyntaxNode?)current.Syntax.Body ?? current.Syntax.ExpressionBody?.Expression;
            if (body is null)
                continue;
            CheckUnsupportedCheckedSyntax(body, current.Model, context);
            var root = context.GetRootOperation(body, current.Model);
            if (root is null)
                continue;

            RegisterStructTypesInMethod(current, context);
            foreach (var node in root.DescendantsAndSelf())
                InspectNode(node, current, context, queue);
        }
    }

    private static void CheckUnsupportedCheckedSyntax(SyntaxNode body, SemanticModel model, MarkedContext context)
    {
        foreach (var node in body.DescendantNodesAndSelf())
        {
            if (node is CheckedExpressionSyntax ce && ce.IsKind(SyntaxKind.CheckedExpression) &&
                !CudaMarkedMethodEmitter.IsAllowedCheckedSumExpression(ce, model))
            {
                context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.CheckedOverflowCompilation, ce.GetLocation()));
            }
            else if (node is CheckedStatementSyntax cs && cs.IsKind(SyntaxKind.CheckedStatement) &&
                !CudaMarkedMethodEmitter.IsAllowedCheckedSumStatement(cs, model))
            {
                context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.CheckedOverflowCompilation, cs.GetLocation()));
            }
        }
    }

    private static void RegisterStructTypesInMethod(MarkedMethodPlan method, MarkedContext context)
    {
        foreach (var param in method.Symbol.Parameters)
        {
            RegisterStructIfNeeded(param.Type, context);
            RecordMethodNumericType(param.Type, method, context);
        }
        RegisterStructIfNeeded(method.Symbol.ReturnType, context);
        RecordMethodNumericType(method.Symbol.ReturnType, method, context);
    }

    private static void RegisterStructIfNeeded(ITypeSymbol? type, MarkedContext context)
    {
        if (type is null)
            return;
        if (IsNullableType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } nullable)
        {
            context.UsesNullable = true;
            RegisterStructIfNeeded(nullable.TypeArguments[0], context);
            return;
        }
        if (type is IArrayTypeSymbol array)
        {
            RegisterStructIfNeeded(array.ElementType, context);
            return;
        }
        if (type is INamedTypeSymbol { IsTupleType: true } tuple)
        {
            foreach (var elem in tuple.TupleElements)
                RegisterStructIfNeeded(elem.Type, context);
            return;
        }
        if (type is IPointerTypeSymbol ptrType)
        {
            RegisterStructIfNeeded(ptrType.PointedAtType, context);
            return;
        }
        if (TryRegisterSpecialRuntimeType(type, context))
            return;
        if (type is INamedTypeSymbol { TypeKind: TypeKind.Struct, SpecialType: SpecialType.None } named &&
            !IsSystemNamespace(named.ContainingNamespace) &&
            context.StructSet.Add(named))
        {
            foreach (var member in named.GetMembers())
            {
                if (member is IFieldSymbol { IsStatic: false } field)
                    RegisterStructIfNeeded(field.Type, context);
            }
            context.Structs.Add(named);
        }
        RegisterUserType(type, context);
    }

    private static bool TryRegisterSpecialRuntimeType(ITypeSymbol type, MarkedContext context)
    {
        if (CudaFunctionsMetadata.IsFunctionsNamedType(type) || CudaFunctionsMetadata.IsInFunctionsNamespace(type))
        {
            context.RecordFunctionsTypeHeaders(type);
            return true;
        }
        if (MarkedStringHelpers.IsStringType(type))
        {
            context.UsesStringHelper = true;
            return true;
        }
        if (IsDictionaryType(type) || IsHashSetType(type))
        {
            context.UsesDictionaryHelper = true;
            if (type is INamedTypeSymbol genericCol)
            {
                for (var i = 0; i < genericCol.TypeArguments.Length; i++)
                    RegisterStructIfNeeded(genericCol.TypeArguments[i], context);
            }
            return true;
        }
        if (MarkedRandomHelper.IsRandomType(type))
        {
            context.UsesRandomHelper = true;
            return true;
        }
        if (MarkedNumericTypes.IsSupportedNumericType(type))
        {
            RecordContextNumericType(type, context);
            if (type is INamedTypeSymbol { IsGenericType: true } numericGeneric)
            {
                for (var i = 0; i < numericGeneric.TypeArguments.Length; i++)
                    RegisterStructIfNeeded(numericGeneric.TypeArguments[i], context);
            }
            return true;
        }
        if (MarkedGenericMathSpecializer.IsUserInterface(type) && type is INamedTypeSymbol userIface)
        {
            MarkedGenericMathSpecializer.RegisterUserInterface(userIface, context);
            return true;
        }
        return MarkedLambdaAnalyzer.IsDelegateType(type);
    }

    private static void RecordContextNumericType(ITypeSymbol? type, MarkedContext context)
    {
        switch (MarkedNumericTypes.ClassifyType(type))
        {
            case MarkedNumericTypes.NumericTypeKind.Half:
                context.UsesHalfHelper = true;
                break;
            case MarkedNumericTypes.NumericTypeKind.Int128:
            case MarkedNumericTypes.NumericTypeKind.UInt128:
                context.UsesInt128Helper = true;
                context.UsesInt128ExtendedHelper = true;
                break;
            case MarkedNumericTypes.NumericTypeKind.Decimal:
                context.UsesDecimalHelper = true;
                break;
            case MarkedNumericTypes.NumericTypeKind.BigInteger:
                context.UsesMemoryArena = true;
                break;
            case MarkedNumericTypes.NumericTypeKind.Vector64:
            case MarkedNumericTypes.NumericTypeKind.Vector128:
            case MarkedNumericTypes.NumericTypeKind.Vector256:
            case MarkedNumericTypes.NumericTypeKind.Vector:
                if (type is INamedTypeSymbol { TypeArguments.Length: 1 } vec)
                    RecordContextNumericType(vec.TypeArguments[0], context);
                break;
        }
    }

    private static void RecordMethodNumericType(ITypeSymbol? type, MarkedMethodPlan method, MarkedContext context)
    {
        if (type is null)
            return;
        if (type is IArrayTypeSymbol array)
        {
            RecordMethodNumericType(array.ElementType, method, context);
            return;
        }
        if (IsNullableType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } nullable)
        {
            RecordMethodNumericType(nullable.TypeArguments[0], method, context);
            return;
        }
        var kind = MarkedNumericTypes.ClassifyType(type);
        if (kind == MarkedNumericTypes.NumericTypeKind.None)
            return;
        RecordContextNumericType(type, context);
        if (kind == MarkedNumericTypes.NumericTypeKind.Decimal)
        {
            method.UsesError = true;
        }
        else if (kind == MarkedNumericTypes.NumericTypeKind.BigInteger)
        {
            method.UsesMemoryArena = true;
            method.UsesError = true;
            context.UsesMemoryArena = true;
        }
        else if (type is INamedTypeSymbol { TypeArguments.Length: 1 } vec)
        {
            RecordMethodNumericType(vec.TypeArguments[0], method, context);
        }
    }

    private static void InspectNode(
        IOperation node,
        MarkedMethodPlan current,
        MarkedContext context,
        Queue<MarkedMethodPlan> queue)
    {
        switch (node)
        {
            case ILocalReferenceOperation localRef when IsNullableType(localRef.Local.Type):
                current.UsesNullable = true;
                context.UsesNullable = true;
                break;
            case IVariableDeclaratorOperation declarator:
                RegisterStructIfNeeded(declarator.Symbol.Type, context);
                RecordMethodNumericType(declarator.Symbol.Type, current, context);
                break;
            case IInvocationOperation invocation:
                HandleInvocationDiscovery(invocation, current, context, queue);
                break;
            case IDelegateCreationOperation { Target: IMethodReferenceOperation methodRef }:
                DiscoverMethodGroupTarget(methodRef.Method, current, context, queue);
                break;
            case IFieldReferenceOperation fieldRef when fieldRef.Field.IsStatic:
                HandleStaticFieldDiscovery(fieldRef, current, context);
                break;
            case IPropertyReferenceOperation propRef when propRef.Property.IsStatic:
                HandleStaticPropertyDiscovery(propRef, current, context);
                break;
            case IPropertyReferenceOperation propRef:
                InspectInstancePropertyReference(propRef, current, context);
                break;
            case IArrayElementReferenceOperation { Indices.Length: 2 }:
                current.UsesError = true;
                break;
            case IBinaryOperation bin:
                InspectBinaryOperation(bin, current, context);
                break;
            case ICompoundAssignmentOperation { OperatorKind: BinaryOperatorKind.Divide or BinaryOperatorKind.Remainder } comp
                when IsIntegralType(comp.Type):
                current.UsesError = true;
                break;
            case IThrowOperation:
            case ITryOperation:
                current.UsesError = true;
                break;
            default:
                InspectObjectAndTypeNode(node, current, context);
                break;
        }
    }

    private static void DiscoverMethodGroupTarget(
        IMethodSymbol target,
        MarkedMethodPlan current,
        MarkedContext context,
        Queue<MarkedMethodPlan> queue)
    {
        if (target.IsGenericMethod || target.MethodKind == MethodKind.LocalFunction)
            return;
        if (target.DeclaringSyntaxReferences.Length > 0 &&
            target.DeclaringSyntaxReferences[0].GetSyntax() is MethodDeclarationSyntax syntax &&
            context.Compilation.ContainsSyntaxTree(syntax.SyntaxTree))
        {
            RegisterUserCallee(target, syntax, current, context, queue);
        }
    }

    private static void InspectBinaryOperation(IBinaryOperation bin, MarkedMethodPlan current, MarkedContext context)
    {
        if (bin.OperatorKind is BinaryOperatorKind.Divide or BinaryOperatorKind.Remainder && IsIntegralType(bin.Type))
            current.UsesError = true;
        if (bin.OperatorKind == BinaryOperatorKind.Add && MarkedStringHelpers.IsStringType(bin.Type))
        {
            context.UsesStringHelper = true;
            current.UsesMemoryArena = true;
            current.UsesError = true;
            context.UsesMemoryArena = true;
        }
        if (MarkedNumericTypes.IsSupportedNumericType(bin.Type) ||
            MarkedNumericTypes.IsSupportedNumericType(bin.LeftOperand.Type))
        {
            RecordMethodNumericType(bin.Type, current, context);
            RecordMethodNumericType(bin.LeftOperand.Type, current, context);
        }
        if (bin.OperatorKind is BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals &&
            bin.LeftOperand.Type is INamedTypeSymbol recType &&
            recType.IsRecord &&
            IsUserObjectType(recType))
        {
            RegisterUserType(recType, context);
            context.RecordEqualityTypes.Add(recType);
        }
    }

    private static void InspectInstancePropertyReference(
        IPropertyReferenceOperation propRef,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        var instanceType = propRef.Instance?.Type;
        if (IsNullableType(instanceType) && string.Equals(propRef.Property.Name, "Value", StringComparison.Ordinal))
        {
            current.UsesError = true;
            return;
        }
        if (MarkedStringHelpers.IsStringType(instanceType))
        {
            context.UsesStringHelper = true;
            current.UsesError = true;
            return;
        }
        if (IsDictionaryType(instanceType) || IsHashSetType(instanceType))
        {
            context.UsesDictionaryHelper = true;
            if (propRef.Property.IsIndexer)
            {
                current.UsesError = true;
                if (IsWrittenTarget(propRef))
                {
                    current.UsesMemoryArena = true;
                    context.UsesMemoryArena = true;
                }
            }
            return;
        }
        if (MarkedNumericTypes.IsSupportedNumericType(propRef.Property.ContainingType))
        {
            RecordMethodNumericType(propRef.Property.ContainingType, current, context);
            return;
        }
        if (MarkedGenericMathSpecializer.IsUserInterface(propRef.Property.ContainingType) &&
            propRef.Property.ContainingType is INamedTypeSymbol userIface)
        {
            MarkedGenericMathSpecializer.RegisterUserInterface(userIface, context);
            current.UsesError = true;
            return;
        }
        if (CudaFunctionsMetadata.IsInFunctionsNamespace(propRef.Property.ContainingType))
        {
            context.RecordFunctionsTypeHeaders(propRef.Property.ContainingType);
            context.RecordFunctionsTypeHeaders(propRef.Property.Type);
            return;
        }
        if (IsUserObjectType(propRef.Property.ContainingType))
            HandleInstancePropertyDiscovery(propRef, current, context);
    }

    private static void InspectObjectAndTypeNode(IOperation node, MarkedMethodPlan current, MarkedContext context)
    {
        switch (node)
        {
            case IObjectCreationOperation creation:
                HandleObjectCreationDiscovery(creation, current, context);
                break;
            case IArrayCreationOperation arrayCreate when !IsEntryPointReturnArrayInitializer(arrayCreate, current):
                current.UsesMemoryArena = true;
                current.UsesError = true;
                context.UsesMemoryArena = true;
                break;
            case IConversionOperation conv:
                InspectConversionOperation(conv, current, context);
                break;
            case IUnaryOperation unary:
                RecordMethodNumericType(unary.Type, current, context);
                RecordMethodNumericType(unary.Operand.Type, current, context);
                break;
            case IWithOperation withOp:
                RegisterUserType(withOp.Type, context);
                break;
            case IIsTypeOperation isTypeOp:
                RegisterUserType(isTypeOp.TypeOperand, context);
                break;
        }
    }

    private static void InspectConversionOperation(IConversionOperation conv, MarkedMethodPlan current, MarkedContext context)
    {
        if (conv.OperatorMethod is { } opMethod && CudaFunctionsMetadata.IsBuiltInConversion(opMethod))
        {
            context.RecordFunctionsTypeHeaders(conv.Type);
            context.RecordFunctionsTypeHeaders(opMethod.ContainingType);
        }
        RecordMethodNumericType(conv.Type, current, context);
        RecordMethodNumericType(conv.Operand.Type, current, context);
    }

    private static bool IsEntryPointReturnArrayInitializer(IArrayCreationOperation arrayCreate, MarkedMethodPlan current)
    {
        if (!current.IsEntryPoint || current.ReturnKind != MarkedReturnKind.Sequence)
            return false;
        if (arrayCreate.Parent is not IVariableInitializerOperation { Parent: IVariableDeclaratorOperation decl })
            return false;
        var body = current.Syntax.Body;
        if (body is null)
            return false;
        return body.DescendantNodes().OfType<ReturnStatementSyntax>().Any(ret =>
            ret.Expression is IdentifierNameSyntax id &&
            SymbolEqualityComparer.Default.Equals(current.Model.GetSymbolInfo(id).Symbol, decl.Symbol));
    }

    private static void HandleInstancePropertyDiscovery(IPropertyReferenceOperation propRef, MarkedMethodPlan current, MarkedContext context)
    {
        var prop = propRef.Property;
        var owner = RegisterUserType(prop.ContainingType, context);
        if (owner is null || prop.IsIndexer || HasAutoBackingField(prop))
            return;
        if (prop.IsVirtual || prop.IsAbstract || prop.IsOverride)
            current.UsesError = true;
        if (!context.PropertyPlans.ContainsKey(prop) &&
            prop.DeclaringSyntaxReferences.Length > 0 &&
            prop.DeclaringSyntaxReferences[0].GetSyntax() is PropertyDeclarationSyntax syntax &&
            context.Compilation.ContainsSyntaxTree(syntax.SyntaxTree))
        {
            var model = context.GetSemanticModel(syntax.SyntaxTree);
            context.PropertyPlans[prop] = new MarkedPropertyPlan(prop, syntax, model, owner);
        }
    }

    private static bool HasAutoBackingField(IPropertySymbol prop)
    {
        foreach (var member in prop.ContainingType.GetMembers())
        {
            if (member is IFieldSymbol f && SymbolEqualityComparer.Default.Equals(f.AssociatedSymbol, prop))
                return true;
        }
        return false;
    }

    private static void HandleObjectCreationDiscovery(
        IObjectCreationOperation creation,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        var type = creation.Type;
        if (type is null)
            return;
        if (IsThrowOperand(creation))
        {
            current.UsesError = true;
            return;
        }
        if (TryHandleSupportedRuntimeObjectCreation(type, creation.Constructor, current, context))
            return;
        if (CudaFunctionsMetadata.IsFunctionsNamedType(type) ||
            (creation.Constructor is { } fnCtor && CudaFunctionsMetadata.IsFunctionsNamedType(fnCtor.ContainingType)))
        {
            context.RecordFunctionsTypeHeaders(type);
            if (creation.Constructor is not null)
            {
                foreach (var param in creation.Constructor.Parameters)
                    context.RecordFunctionsTypeHeaders(param.Type);
            }
            return;
        }
        if (IsUserObjectType(type))
        {
            var plan = RegisterUserType(type, context);
            if (plan is not null)
                HandleUserConstructorDiscovery(creation.Constructor, plan, current, context);
            return;
        }
        if (creation.Syntax.Ancestors().OfType<LockStatementSyntax>().Any() &&
            type.SpecialType == SpecialType.System_Object)
        {
            return;
        }
        context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.ManagedAllocation,
            creation.Syntax.GetLocation(),
            $"new {type.ToDisplayString()}()"));
    }

    private static bool TryHandleSupportedRuntimeObjectCreation(
        ITypeSymbol type,
        IMethodSymbol? constructor,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        if (IsListType(type))
        {
            current.UsesListHelper = true;
            current.UsesMemoryArena = true;
            current.UsesError = true;
            context.UsesListHelper = true;
            context.UsesMemoryArena = true;
            return true;
        }
        if (IsSupportedDictionaryOrHashSetCreation(type, constructor))
        {
            current.UsesMemoryArena = true;
            current.UsesError = true;
            context.UsesMemoryArena = true;
            context.UsesDictionaryHelper = true;
            RegisterStructIfNeeded(type, context);
            return true;
        }
        if (MarkedRandomHelper.IsRandomType(type) &&
            MarkedRandomHelper.IsSeededRandomConstructor(constructor))
        {
            context.UsesRandomHelper = true;
            current.UsesError = true;
            return true;
        }
        if (MarkedNumericTypes.IsSupportedNumericType(type))
        {
            RecordMethodNumericType(type, current, context);
            return true;
        }
        if (MarkedLambdaAnalyzer.IsDelegateType(type))
            return true;
        if (IsNullableType(type))
        {
            current.UsesNullable = true;
            context.UsesNullable = true;
            return true;
        }
        return false;
    }

    private static void PropagateHeapAllocationFlags(MarkedContext context)
    {
        var methodEntries = CollectMethodHeapEntries(context);
        var ctorEntries = CollectCtorHeapEntries(context);
        var propEntries = CollectPropHeapEntries(context);
        if (methodEntries.Count == 0 && ctorEntries.Count == 0 && propEntries.Count == 0)
            return;

        var changed = true;
        while (changed)
        {
            changed = false;
            if (PropagateMethodHeapEntries(methodEntries, context))
                changed = true;
            if (PropagateCtorHeapEntries(ctorEntries, context))
                changed = true;
            if (PropagatePropHeapEntries(propEntries, context))
                changed = true;
        }
    }

    private static List<(MarkedMethodPlan Plan, HeapFlagSummary Summary)> CollectMethodHeapEntries(MarkedContext context)
    {
        var entries = new List<(MarkedMethodPlan, HeapFlagSummary)>();
        foreach (var method in context.Methods.Values)
        {
            if (!method.IsUnspecializedTemplate)
                TryAddMethodHeapEntry(method, entries, context);
        }
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
        {
            var spec = context.EmittedSpecializations[i];
            if (HasLocalListRefParam(spec))
                spec.UsesListHelper = true;
            TryAddMethodHeapEntry(spec, entries, context);
        }
        return entries;
    }

    private static void TryAddMethodHeapEntry(
        MarkedMethodPlan plan,
        List<(MarkedMethodPlan Plan, HeapFlagSummary Summary)> entries,
        MarkedContext context)
    {
        if (plan.UsesMemoryArena && plan.UsesError)
            return;
        var root = (SyntaxNode?)plan.Syntax.Body ?? plan.Syntax.ExpressionBody?.Expression;
        var summary = GetOrBuildHeapFlagSummary(root, plan.Model, context);
        if (summary is null)
            return;
        if (summary.DirectMemoryArena && !plan.UsesMemoryArena)
        {
            plan.UsesMemoryArena = true;
            context.UsesMemoryArena = true;
        }
        if (summary.DirectError)
            plan.UsesError = true;
        if (!(plan.UsesMemoryArena && plan.UsesError) && HasAnyHeapFlagEdge(summary))
            entries.Add((plan, summary));
    }

    private static bool HasLocalListRefParam(MarkedMethodPlan method)
    {
        for (var i = 0; i < method.Parameters.Length; i++)
        {
            if (method.Parameters[i].Kind == MarkedParamKind.LocalListRef)
                return true;
        }
        return false;
    }

    private static List<(MarkedConstructorPlan Plan, List<HeapFlagSummary> Summaries, List<MarkedConstructorPlan> BaseCtors)> CollectCtorHeapEntries(MarkedContext context)
    {
        var entries = new List<(MarkedConstructorPlan, List<HeapFlagSummary>, List<MarkedConstructorPlan>)>();
        foreach (var ctor in context.ConstructorPlans.Values)
        {
            if (ctor.Owner.NeedsHeap)
                ctor.UsesError = true;
            var summaries = new List<HeapFlagSummary>();
            var baseCtors = new List<MarkedConstructorPlan>();
            CollectCtorDirectSummaries(ctor, summaries, context);
            CollectCtorBaseEdges(ctor, baseCtors, context);
            if (!(ctor.UsesMemoryArena && ctor.UsesError) && (summaries.Count > 0 || baseCtors.Count > 0))
                entries.Add((ctor, summaries, baseCtors));
        }
        return entries;
    }

    private static void CollectCtorDirectSummaries(
        MarkedConstructorPlan ctor,
        List<HeapFlagSummary> edgeSummaries,
        MarkedContext context)
    {
        var body = (SyntaxNode?)ctor.Syntax.Body ?? ctor.Syntax.ExpressionBody?.Expression;
        ApplyAndTrackCtorSummary(GetOrBuildHeapFlagSummary(body, ctor.Model, context), ctor, edgeSummaries, context);
        CollectClassFieldHeapSummaries(ctor.Owner, ctor, edgeSummaries, context);
        for (var bp = ctor.Owner.BasePlan; bp is not null; bp = bp.BasePlan)
            CollectClassFieldHeapSummaries(bp, ctor, edgeSummaries, context);
    }

    private static void CollectClassFieldHeapSummaries(
        MarkedClassPlan owner,
        MarkedConstructorPlan ctor,
        List<HeapFlagSummary> edgeSummaries,
        MarkedContext context)
    {
        foreach (ref readonly var f in CollectionsMarshal.AsSpan(owner.DeclaredFields))
        {
            if (f.Initializer is not { } fInit)
                continue;
            var fModel = context.GetSemanticModel(fInit.SyntaxTree);
            ApplyAndTrackCtorSummary(GetOrBuildHeapFlagSummary(fInit, fModel, context), ctor, edgeSummaries, context);
        }
    }

    private static void ApplyAndTrackCtorSummary(
        HeapFlagSummary? summary,
        MarkedConstructorPlan ctor,
        List<HeapFlagSummary> edgeSummaries,
        MarkedContext context)
    {
        if (summary is null)
            return;
        if (summary.DirectMemoryArena && !ctor.UsesMemoryArena)
        {
            ctor.UsesMemoryArena = true;
            context.UsesMemoryArena = true;
        }
        if (summary.DirectError)
            ctor.UsesError = true;
        if (HasAnyHeapFlagEdge(summary))
            edgeSummaries.Add(summary);
    }

    private static void CollectCtorBaseEdges(
        MarkedConstructorPlan ctor,
        List<MarkedConstructorPlan> baseCtors,
        MarkedContext context)
    {
        if (ctor.Syntax.Initializer is { } init &&
            ctor.Model.GetSymbolInfo(init).Symbol is IMethodSymbol target &&
            context.ConstructorPlans.TryGetValue(target, out var tp))
        {
            baseCtors.Add(tp);
        }
        for (var bp = ctor.Owner.BasePlan; bp is not null; bp = bp.BasePlan)
        {
            foreach (var baseCtor in context.ConstructorPlans.Values)
            {
                if (baseCtor.Owner == bp && baseCtor.Symbol.Parameters.Length == 0)
                    baseCtors.Add(baseCtor);
            }
        }
    }

    private static List<(MarkedPropertyPlan Plan, HeapFlagSummary? Summary, List<MarkedPropertyPlan>? Overrides)> CollectPropHeapEntries(MarkedContext context)
    {
        var entries = new List<(MarkedPropertyPlan, HeapFlagSummary?, List<MarkedPropertyPlan>?)>();
        foreach (var prop in context.PropertyPlans.Values)
        {
            if (prop.Owner.NeedsHeap)
                prop.UsesError = true;
            var summary = GetOrBuildHeapFlagSummary(prop.Syntax, prop.Model, context);
            if (summary is not null)
            {
                if (summary.DirectMemoryArena && !prop.UsesMemoryArena)
                {
                    prop.UsesMemoryArena = true;
                    context.UsesMemoryArena = true;
                }
                if (summary.DirectError)
                    prop.UsesError = true;
            }
            var overrides = CollectVirtualPropertyOverrides(prop, context);
            var trackedSummary = summary is not null && HasAnyHeapFlagEdge(summary) ? summary : null;
            if (!(prop.UsesMemoryArena && prop.UsesError) && (trackedSummary is not null || overrides is not null))
                entries.Add((prop, trackedSummary, overrides));
        }
        return entries;
    }

    private static List<MarkedPropertyPlan>? CollectVirtualPropertyOverrides(MarkedPropertyPlan prop, MarkedContext context)
    {
        if (!prop.Symbol.IsVirtual && !prop.Symbol.IsAbstract && !prop.Symbol.IsOverride)
            return null;
        List<MarkedPropertyPlan>? overrides = null;
        var root = GetHierarchyRoot(prop.Owner);
        foreach (ref readonly var concrete in CollectionsMarshal.AsSpan(GetConcreteTypes(root)))
        {
            var over = FindPropertyOverrideOnType(concrete.Symbol, prop.Symbol);
            if (over is not null && context.PropertyPlans.TryGetValue(over, out var overPlan))
            {
                overrides ??= [];
                overrides.Add(overPlan);
            }
        }
        return overrides;
    }

    private static bool PropagateMethodHeapEntries(
        List<(MarkedMethodPlan Plan, HeapFlagSummary Summary)> entries,
        MarkedContext context)
    {
        var changed = false;
        for (var i = 0; i < entries.Count; i++)
        {
            var (plan, summary) = entries[i];
            if (plan.UsesMemoryArena && plan.UsesError)
                continue;
            ReadSummaryEdgeFlags(summary, out var needArena, out var needError);
            if (needArena && !plan.UsesMemoryArena)
            {
                plan.UsesMemoryArena = true;
                context.UsesMemoryArena = true;
                changed = true;
            }
            if (needError && !plan.UsesError)
            {
                plan.UsesError = true;
                changed = true;
            }
        }
        return changed;
    }

    private static bool PropagateCtorHeapEntries(
        List<(MarkedConstructorPlan Plan, List<HeapFlagSummary> Summaries, List<MarkedConstructorPlan> BaseCtors)> entries,
        MarkedContext context)
    {
        var changed = false;
        for (var i = 0; i < entries.Count; i++)
        {
            var (ctor, summaries, baseCtors) = entries[i];
            if (ctor.UsesMemoryArena && ctor.UsesError)
                continue;
            for (var j = 0; j < summaries.Count; j++)
            {
                ReadSummaryEdgeFlags(summaries[j], out var needArena, out var needError);
                if (ApplyCtorFlags(ctor, needArena, needError, setContextArena: true, context))
                    changed = true;
            }
            for (var j = 0; j < baseCtors.Count; j++)
            {
                var baseCtor = baseCtors[j];
                if (ApplyCtorFlags(ctor, baseCtor.UsesMemoryArena, baseCtor.UsesError, setContextArena: false, context))
                    changed = true;
            }
        }
        return changed;
    }

    private static bool ApplyCtorFlags(
        MarkedConstructorPlan ctor,
        bool needArena,
        bool needError,
        bool setContextArena,
        MarkedContext context)
    {
        var changed = false;
        if (needArena && !ctor.UsesMemoryArena)
        {
            ctor.UsesMemoryArena = true;
            if (setContextArena)
                context.UsesMemoryArena = true;
            changed = true;
        }
        if (needError && !ctor.UsesError)
        {
            ctor.UsesError = true;
            changed = true;
        }
        return changed;
    }

    private static bool PropagatePropHeapEntries(
        List<(MarkedPropertyPlan Plan, HeapFlagSummary? Summary, List<MarkedPropertyPlan>? Overrides)> entries,
        MarkedContext context)
    {
        var changed = false;
        for (var i = 0; i < entries.Count; i++)
        {
            var (prop, summary, overrides) = entries[i];
            if (prop.UsesMemoryArena && prop.UsesError)
                continue;
            if (summary is not null)
            {
                ReadSummaryEdgeFlags(summary, out var needArena, out var needError);
                if (ApplyPropFlags(prop, needArena, needError, context))
                    changed = true;
            }
            if (overrides is not null)
            {
                for (var j = 0; j < overrides.Count; j++)
                {
                    if (ApplyPropFlags(prop, overrides[j].UsesMemoryArena, overrides[j].UsesError, context))
                        changed = true;
                }
            }
        }
        return changed;
    }

    private static bool ApplyPropFlags(MarkedPropertyPlan prop, bool needArena, bool needError, MarkedContext context)
    {
        var changed = false;
        if (needArena && !prop.UsesMemoryArena)
        {
            prop.UsesMemoryArena = true;
            context.UsesMemoryArena = true;
            changed = true;
        }
        if (needError && !prop.UsesError)
        {
            prop.UsesError = true;
            changed = true;
        }
        return changed;
    }

    private static HeapFlagSummary? GetOrBuildHeapFlagSummary(SyntaxNode? root, SemanticModel model, MarkedContext context)
    {
        if (root is null)
            return null;
        if (context.HeapFlagSummaries.TryGetValue(root, out var existing))
            return existing;

        var directArena = false;
        var directError = false;
        List<MarkedMethodPlan>? calledMethods = null;
        List<MarkedConstructorPlan>? calledCtors = null;
        List<MarkedPropertyPlan>? accessedProps = null;
        foreach (var node in root.DescendantNodesAndSelf())
        {
            CollectSingleNodeHeapSummary(
                node, model, ref directArena, ref directError,
                ref calledMethods, ref calledCtors, ref accessedProps, context);
        }
        var summary = new HeapFlagSummary(directArena, directError, calledMethods, calledCtors, accessedProps);
        context.HeapFlagSummaries[root] = summary;
        return summary;
    }

    private static void CollectSingleNodeHeapSummary(
        SyntaxNode node,
        SemanticModel model,
        ref bool directArena,
        ref bool directError,
        ref List<MarkedMethodPlan>? calledMethods,
        ref List<MarkedConstructorPlan>? calledCtors,
        ref List<MarkedPropertyPlan>? accessedProps,
        MarkedContext context)
    {
        if (node is BaseObjectCreationExpressionSyntax create)
        {
            var ct = model.GetTypeInfo(create).Type;
            if (IsHeapClass(ct, context) || IsListType(ct) ||
                IsDictionaryType(ct) || IsHashSetType(ct) ||
                MarkedNumericTypes.RequiresMemoryArena(ct))
            {
                directArena = true;
                directError = true;
            }
            if (model.GetSymbolInfo(create).Symbol is IMethodSymbol cs && context.ConstructorPlans.TryGetValue(cs, out var cp))
            {
                calledCtors ??= [];
                calledCtors.Add(cp);
            }
        }
        else if (node is WithExpressionSyntax we && IsHeapClass(model.GetTypeInfo(we).Type, context))
        {
            directArena = true;
            directError = true;
        }
        else if (node is InvocationExpressionSyntax inv && model.GetSymbolInfo(inv).Symbol is IMethodSymbol ms &&
                 context.Methods.TryGetValue(ms, out var mp))
        {
            calledMethods ??= [];
            calledMethods.Add(mp);
        }
        else if (node is MemberAccessExpressionSyntax ma)
        {
            if (IsHeapClass(model.GetTypeInfo(ma.Expression).Type, context))
                directError = true;
            if (model.GetSymbolInfo(ma).Symbol is IPropertySymbol ps && context.PropertyPlans.TryGetValue(ps, out var pp))
            {
                accessedProps ??= [];
                accessedProps.Add(pp);
            }
        }
    }

    private static bool HasAnyHeapFlagEdge(HeapFlagSummary summary) =>
        summary.CalledMethods is { Count: > 0 } ||
        summary.CalledConstructors is { Count: > 0 } ||
        summary.AccessedProperties is { Count: > 0 };

    private static void ReadSummaryEdgeFlags(HeapFlagSummary summary, out bool needArena, out bool needError)
    {
        needArena = false;
        needError = false;
        if (summary.CalledMethods is { } methods)
        {
            for (var i = 0; i < methods.Count; i++)
            {
                needArena |= methods[i].UsesMemoryArena;
                needError |= methods[i].UsesError;
                if (needArena && needError)
                    return;
            }
        }
        if (summary.CalledConstructors is { } ctors)
        {
            for (var i = 0; i < ctors.Count; i++)
            {
                needArena |= ctors[i].UsesMemoryArena;
                needError |= ctors[i].UsesError;
                if (needArena && needError)
                    return;
            }
        }
        if (summary.AccessedProperties is { } props)
        {
            for (var i = 0; i < props.Count; i++)
            {
                needArena |= props[i].UsesMemoryArena;
                needError |= props[i].UsesError;
                if (needArena && needError)
                    return;
            }
        }
    }

    private static void HandleUserConstructorDiscovery(IMethodSymbol? ctor, MarkedClassPlan owner, MarkedMethodPlan current, MarkedContext context)
    {
        _ = current;
        RegisterBaseParameterlessCtor(owner, context);
        if (ctor is null || ctor.IsImplicitlyDeclared || context.ConstructorPlans.ContainsKey(ctor))
            return;
        if (ctor.DeclaringSyntaxReferences.Length > 0 &&
            ctor.DeclaringSyntaxReferences[0].GetSyntax() is ConstructorDeclarationSyntax syntax &&
            context.Compilation.ContainsSyntaxTree(syntax.SyntaxTree))
        {
            var model = context.GetSemanticModel(syntax.SyntaxTree);
            context.ConstructorPlans[ctor] = new MarkedConstructorPlan(ctor, syntax, model, owner);
        }
    }

    private static void RegisterBaseParameterlessCtor(MarkedClassPlan owner, MarkedContext context)
    {
        for (var bp = owner.BasePlan; bp is not null; bp = bp.BasePlan)
        {
            foreach (var c in bp.Symbol.InstanceConstructors)
            {
                if (c.Parameters.Length != 0 || c.IsImplicitlyDeclared || context.ConstructorPlans.ContainsKey(c))
                    continue;
                if (c.DeclaringSyntaxReferences.Length > 0 &&
                    c.DeclaringSyntaxReferences[0].GetSyntax() is ConstructorDeclarationSyntax cs &&
                    context.Compilation.ContainsSyntaxTree(cs.SyntaxTree))
                {
                    var m = context.GetSemanticModel(cs.SyntaxTree);
                    context.ConstructorPlans[c] = new MarkedConstructorPlan(c, cs, m, bp);
                }
            }
        }
    }

    private static bool IsThrowOperand(IOperation op)
    {
        var current = op;
        while (current.Parent is IConversionOperation)
            current = current.Parent;
        return current.Parent is IThrowOperation;
    }

    internal static bool IsListType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { ContainingType: null, Name: "List", TypeArguments.Length: 1 } list &&
        IsNamespaceSystemCollectionsGeneric(list.ContainingNamespace);

    internal static bool IsDictionaryType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { ContainingType: null, Name: "Dictionary", TypeArguments.Length: 2 } dict &&
        IsNamespaceSystemCollectionsGeneric(dict.ContainingNamespace);

    internal static bool IsHashSetType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { ContainingType: null, Name: "HashSet", TypeArguments.Length: 1 } set &&
        IsNamespaceSystemCollectionsGeneric(set.ContainingNamespace);

    private static bool IsSupportedDictionaryOrHashSetCreation(ITypeSymbol type, IMethodSymbol? ctor)
    {
        if (!IsDictionaryType(type) && !IsHashSetType(type))
            return false;
        if (ctor is null || ctor.Parameters.Length == 0)
            return true;
        return ctor.Parameters.Length == 1 && ctor.Parameters[0].Type.SpecialType == SpecialType.System_Int32;
    }

    private static void HandleInvocationDiscovery(
        IInvocationOperation invocation,
        MarkedMethodPlan current,
        MarkedContext context,
        Queue<MarkedMethodPlan> queue)
    {
        var method = invocation.TargetMethod;
        if (TryRefuseKnownUnsupportedMethod(invocation, method, current, context))
            return;
        if (CudaMarkedLoopAdapter.IsCudaLoopDirectiveMethod(method) ||
            TryHandleConstructorInvocation(method, current, context))
        {
            return;
        }
        if (CudaFunctionsMetadata.TryGetMethodCallPlan(method, out var callPlan) &&
            IsSupportedFunctionsCallKind(callPlan.Kind))
        {
            context.RecordFunctionsCallHeaders(method, callPlan.Name);
            if (callPlan.Kind == CudaCallKind.FunctionsFloatFtz)
                context.FloatFtzHelpers.Add(callPlan.Name);
            return;
        }
        if (CudaFunctionsMetadata.IsBuiltInConversion(method))
        {
            context.RecordFunctionsTypeHeaders(method.ContainingType);
            context.RecordFunctionsTypeHeaders(method.ReturnType);
            return;
        }
        if (TryHandleSpecialInvocationDiscovery(invocation, method, current, context, queue))
            return;
        if (IsSupportedIntrinsic(method))
        {
            RecordIntrinsicUsage(method, current, context);
            return;
        }
        if (method.DeclaringSyntaxReferences.Length > 0 &&
            method.DeclaringSyntaxReferences[0].GetSyntax() is MethodDeclarationSyntax syntax &&
            context.Compilation.ContainsSyntaxTree(syntax.SyntaxTree))
        {
            RegisterUserCallee(method, syntax, current, context, queue);
            return;
        }
        context.RefuseMethod(
            method,
            current.Symbol,
            invocation.Syntax.GetLocation(),
            "it has no C# source available to translate",
            "Call it before the marked method and pass the result as a parameter");
    }

    private static bool TryHandleSpecialInvocationDiscovery(
        IInvocationOperation invocation,
        IMethodSymbol method,
        MarkedMethodPlan current,
        MarkedContext context,
        Queue<MarkedMethodPlan> queue)
    {
        if (method.MethodKind == MethodKind.DelegateInvoke && MarkedLambdaAnalyzer.IsDelegateType(method.ContainingType))
            return true;
        if (method.MethodKind == MethodKind.LocalFunction && HasInCompilationSyntax(method, context))
            return true;
        if (MarkedStringHelpers.IsStringType(method.ContainingType))
            return TryHandleStringInvocationDiscovery(invocation, current, context);
        if (MarkedLinqLowerer.IsLinqEnumerableMethod(method))
        {
            HandleLinqInvocationDiscovery(invocation, method, current, context);
            return true;
        }
        if (TryHandleGenericOrInterfaceInvocationDiscovery(invocation, method, current, context, queue))
            return true;
        return TryHandleBclCatalogInvocation(method, current, context);
    }

    private static bool TryHandleStringInvocationDiscovery(
        IInvocationOperation invocation,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        if (MarkedStringHelpers.TryRefuseUnsupportedStringCall(invocation, current.Symbol, context))
            return true;
        if (!MarkedStringHelpers.TryClassifyStringCall(invocation, current.Symbol, context, out var strOp))
            return false;
        context.UsesStringHelper = true;
        current.UsesError = true;
        if (MarkedStringHelpers.RequiresMemoryArena(strOp))
        {
            current.UsesMemoryArena = true;
            context.UsesMemoryArena = true;
        }
        return true;
    }

    private static void HandleLinqInvocationDiscovery(
        IInvocationOperation invocation,
        IMethodSymbol method,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        if (MarkedLinqLowerer.IsRefusedSetOrDictionaryOperator(method.Name))
        {
            context.RefuseMethod(
                method,
                current.Symbol,
                invocation.Syntax.GetLocation(),
                $"LINQ operator '{method.Name}' requires set/dictionary hashing and is not supported",
                "Rewrite this LINQ operator with an explicit loop");
            return;
        }
        if (!IsSupportedLinqMethod(method.Name))
        {
            context.RefuseMethod(
                method,
                current.Symbol,
                invocation.Syntax.GetLocation(),
                $"LINQ operator '{method.Name}' is not supported",
                "Rewrite this LINQ operator with an explicit loop");
            return;
        }
        RecordLinqMethodFlags(method.Name, current, context);
    }

    private static bool IsSupportedLinqMethod(string name) => name is
        "Where" or "Select" or "Take" or "Skip" or "Reverse" or "Zip" or "SelectMany" or "Range" or
        "Sum" or "Average" or "Count" or "LongCount" or "Any" or "All" or
        "First" or "FirstOrDefault" or "Last" or "LastOrDefault" or
        "Min" or "Max" or "Aggregate" or "ToArray" or "ToList";

    private static void RecordLinqMethodFlags(string name, MarkedMethodPlan current, MarkedContext context)
    {
        if (string.Equals(name, "ToArray", StringComparison.Ordinal))
        {
            current.UsesMemoryArena = true;
            current.UsesError = true;
            context.UsesMemoryArena = true;
        }
        else if (string.Equals(name, "ToList", StringComparison.Ordinal))
        {
            current.UsesListHelper = true;
            current.UsesMemoryArena = true;
            current.UsesError = true;
            context.UsesListHelper = true;
            context.UsesMemoryArena = true;
        }
        else if (name is "Sum" or "Average" or "First" or "Last" or "Min" or "Max" or
                 "Range" or "Take" or "Skip" or "Reverse" or "Zip" or "Aggregate")
        {
            current.UsesError = true;
        }
    }

    private static bool TryHandleGenericOrInterfaceInvocationDiscovery(
        IInvocationOperation invocation,
        IMethodSymbol method,
        MarkedMethodPlan current,
        MarkedContext context,
        Queue<MarkedMethodPlan> queue)
    {
        if (MarkedGenericMathSpecializer.IsSupportedGenericMathInterface(method.ContainingType) ||
            method.ContainingType is ITypeParameterSymbol)
        {
            if (MarkedGenericMathSpecializer.IsNonExactGenericMathMethod(method))
            {
                context.RefuseMethod(
                    method,
                    current.Symbol,
                    invocation.Syntax.GetLocation(),
                    $"generic math '{method.ContainingType?.Name}.{method.Name}' has no bit-exact CUDA equivalent",
                    "Use Supprocom.CSharp2CUDA.Functions or [CudaExternal] where CUDA rounding is intended");
            }
            return true;
        }
        if (!method.IsStatic &&
            MarkedGenericMathSpecializer.IsUserInterface(method.ContainingType) &&
            method.ContainingType is INamedTypeSymbol userIface)
        {
            HandleUserInterfaceInvocationDiscovery(userIface, method, current, context, queue);
            return true;
        }
        if (method.IsGenericMethod && HasInCompilationMethodSyntax(method.OriginalDefinition, context))
        {
            HandleGenericUserCalleeDiscovery(invocation, method, current, context);
            return true;
        }
        return false;
    }

    private static void HandleUserInterfaceInvocationDiscovery(
        INamedTypeSymbol userIface,
        IMethodSymbol ifaceMethod,
        MarkedMethodPlan current,
        MarkedContext context,
        Queue<MarkedMethodPlan> queue)
    {
        var dispatch = MarkedGenericMathSpecializer.RegisterUserInterface(userIface, context);
        current.UsesError = true;
        for (var i = 0; i < dispatch.Implementers.Length; i++)
        {
            if (dispatch.Implementers[i].NeedsHeapBox)
            {
                current.UsesMemoryArena = true;
                context.UsesMemoryArena = true;
                break;
            }
        }
        var known = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        foreach (var key in context.Methods.Keys)
            known.Add(key);
        MarkedGenericMathSpecializer.EnsureInterfaceMethodImplementationsRegistered(userIface, ifaceMethod, context);
        if (context.Methods.Count == known.Count)
            return;
        foreach (var pair in context.Methods)
        {
            if (known.Add(pair.Key))
                queue.Enqueue(pair.Value);
        }
    }

    private static void HandleGenericUserCalleeDiscovery(
        IInvocationOperation invocation,
        IMethodSymbol method,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        if (!MarkedGenericMathSpecializer.AreAllConstraintsSupported(method))
        {
            context.RefuseMethod(
                method,
                current.Symbol,
                invocation.Syntax.GetLocation(),
                "generic method has an unsupported type constraint",
                "Use numeric generic math interfaces or user-defined interfaces as constraints");
            return;
        }
        MarkedGenericMathSpecializer.RegisterClosedGenericMethod(method, context);
    }

    private static bool TryHandleBclCatalogInvocation(IMethodSymbol method, MarkedMethodPlan current, MarkedContext context)
    {
        if (!BclSourceCatalog.TryResolve(method, out var bclEntry) ||
            bclEntry.ResolutionKind is not (BclSourceCatalog.BclResolutionKind.ExactCudaHelper or BclSourceCatalog.BclResolutionKind.TranspiledBclHelper))
        {
            return false;
        }
        if (bclEntry.UsesError)
            current.UsesError = true;
        if (bclEntry.RequiresMemoryArena)
        {
            current.UsesMemoryArena = true;
            context.UsesMemoryArena = true;
        }
        return true;
    }

    private static bool HasInCompilationSyntax(IMethodSymbol method, MarkedContext context)
    {
        if (method.DeclaringSyntaxReferences.Length == 0)
            return false;
        var tree = method.DeclaringSyntaxReferences[0].SyntaxTree;
        return context.Compilation.ContainsSyntaxTree(tree);
    }

    private static bool HasInCompilationMethodSyntax(IMethodSymbol method, MarkedContext context) =>
        method.DeclaringSyntaxReferences.Length > 0 &&
        method.DeclaringSyntaxReferences[0].GetSyntax() is MethodDeclarationSyntax syntax &&
        context.Compilation.ContainsSyntaxTree(syntax.SyntaxTree);

    private static bool TryRefuseKnownUnsupportedMethod(
        IInvocationOperation invocation,
        IMethodSymbol method,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        if (CudaFunctionsMetadata.IsRefusedFunctionsCall(method))
        {
            context.RefuseMethod(
                method,
                current.Symbol,
                invocation.Syntax.GetLocation(),
                "it has no CUDA translation in device code",
                "Use a supported device function or move the call outside the marked method");
            return true;
        }
        if (MarkedContext.IsNonExactMathMethod(method))
        {
            context.RefuseMethod(
                method,
                current.Symbol,
                invocation.Syntax.GetLocation(),
                $".NET's {method.ContainingType.Name}.{method.Name} differs from CUDA's version in the last digits and has no C# source",
                "Use Supprocom.CSharp2CUDA.Functions if CUDA's rounding is intended");
            return true;
        }
        return false;
    }

    private static bool TryHandleConstructorInvocation(
        IMethodSymbol method,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        if (method.MethodKind != MethodKind.Constructor)
            return false;
        if (method.ContainingType?.SpecialType == SpecialType.System_Object)
            return true;
        if (!IsUserObjectType(method.ContainingType))
            return false;
        var owner = RegisterUserType(method.ContainingType, context);
        if (owner is not null)
            HandleUserConstructorDiscovery(method, owner, current, context);
        return true;
    }

    private static bool IsSupportedFunctionsCallKind(CudaCallKind kind) => kind is
        CudaCallKind.FunctionsCall or
        CudaCallKind.FunctionsFloatFtz or
        CudaCallKind.FunctionsShared or
        CudaCallKind.FunctionsSharedArray or
        CudaCallKind.FunctionsSharedDynamic or
        CudaCallKind.FunctionsVolatileLoad or
        CudaCallKind.FunctionsVolatileStore or
        CudaCallKind.FunctionsAtomicRefMethod or
        CudaCallKind.FunctionsNewArray or
        CudaCallKind.FunctionsDeleteArray;

    private static void RecordIntrinsicUsage(IMethodSymbol method, MarkedMethodPlan current, MarkedContext context)
    {
        if (IsErrorThrowingIntrinsic(method))
            current.UsesError = true;
        if (IsListType(method.ContainingType))
        {
            RecordListIntrinsicUsage(method, current, context);
            return;
        }
        if (IsDictionaryType(method.ContainingType) || IsHashSetType(method.ContainingType))
        {
            RecordDictionaryOrHashSetIntrinsicUsage(method, current, context);
            return;
        }
        if (MarkedRandomHelper.IsRandomType(method.ContainingType))
        {
            context.UsesRandomHelper = true;
            current.UsesError = true;
            return;
        }
        if (IsSpanType(method.ContainingType) && string.Equals(method.Name, "ToArray", StringComparison.Ordinal))
        {
            current.UsesMemoryArena = true;
            current.UsesError = true;
            context.UsesMemoryArena = true;
            return;
        }
        if (IsExactSystemType(method.ContainingType, "BitConverter") &&
            method.Name.Contains("Half", StringComparison.Ordinal))
        {
            context.UsesHalfHelper = true;
            return;
        }
        RecordMethodNumericType(method.ContainingType, current, context);
        RecordMethodNumericType(method.ReturnType, current, context);
    }

    private static void RecordListIntrinsicUsage(IMethodSymbol method, MarkedMethodPlan current, MarkedContext context)
    {
        if (string.Equals(method.Name, "Add", StringComparison.Ordinal))
        {
            current.UsesListHelper = true;
            current.UsesError = true;
            context.UsesListHelper = true;
        }
        else if (string.Equals(method.Name, "ToArray", StringComparison.Ordinal))
        {
            current.UsesMemoryArena = true;
            current.UsesError = true;
            context.UsesMemoryArena = true;
        }
        else if (method.Name is "Contains" or "IndexOf")
        {
            context.UsesListSearchHelpers = true;
        }
    }

    private static void RecordDictionaryOrHashSetIntrinsicUsage(IMethodSymbol method, MarkedMethodPlan current, MarkedContext context)
    {
        context.UsesDictionaryHelper = true;
        if (method.Name is "Add" or "TryAdd")
        {
            current.UsesMemoryArena = true;
            current.UsesError = true;
            context.UsesMemoryArena = true;
        }
    }

    private static void RegisterUserCallee(
        IMethodSymbol method,
        MethodDeclarationSyntax syntax,
        MarkedMethodPlan current,
        MarkedContext context,
        Queue<MarkedMethodPlan> queue)
    {
        current.Callees.Add(method);
        if (context.Methods.ContainsKey(method))
            return;
        var model = context.GetSemanticModel(syntax.SyntaxTree);
        MarkedMethodPlan plan;
        if (!method.IsStatic && IsUserObjectType(method.ContainingType))
        {
            var owner = RegisterUserType(method.ContainingType, context)!;
            plan = CreateInstanceMethodPlan(method, syntax, model, owner, context);
        }
        else
        {
            plan = CreateMethodPlan(method, syntax, model, isEntryPoint: false, context);
        }
        context.Methods[method] = plan;
        queue.Enqueue(plan);
    }

    private static void HandleStaticFieldDiscovery(
        IFieldReferenceOperation fieldRef,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        var field = fieldRef.Field;
        if (CudaFunctionsMetadata.TryGetConstFieldCudaName(field, out var constName))
        {
            context.RecordFunctionsTypeHeaders(field.ContainingType);
            context.RecordFunctionsHeadersForTypeName(constName);
            return;
        }
        if (field.HasConstantValue &&
            CudaFunctionsMetadata.TryGetEnumValueCudaName(field.ContainingType, field.ConstantValue, out var enumName))
        {
            context.RecordFunctionsTypeHeaders(field.ContainingType);
            context.RecordFunctionsHeadersForTypeName(enumName);
            return;
        }
        if (field.HasConstantValue)
            return;
        if (MarkedStringHelpers.IsStringType(field.ContainingType) &&
            string.Equals(field.Name, "Empty", StringComparison.Ordinal))
        {
            context.UsesStringHelper = true;
            return;
        }
        if (MarkedNumericTypes.IsSupportedNumericType(field.ContainingType))
        {
            RecordMethodNumericType(field.ContainingType, current, context);
            return;
        }
        if (IsObjectType(field.Type) && IsLockOperand(fieldRef))
        {
            context.LockOnlyObjects.Add(field);
            return;
        }
        var written = IsWrittenTarget(fieldRef);
        if (written)
        {
            context.WrittenStatics.Add(field);
            current.WritesAnyStatic = true;
        }

        if (!context.Statics.TryGetValue(field, out var entry))
        {
            entry = ClassifyStaticField(field, context);
            context.Statics[field] = entry;
        }
        else if (context.WrittenStatics.Contains(field) && entry.Kind != MarkedStaticKind.WrittenParameter)
        {
            entry = entry with { Kind = MarkedStaticKind.WrittenParameter };
            context.Statics[field] = entry;
        }
        current.UsedStaticSymbols.Add(field);
    }

    private static bool IsLockOperand(IOperation op) =>
        op.Syntax.Parent is LockStatementSyntax ls && ReferenceEquals(ls.Expression, op.Syntax);

    private static MarkedStaticEntry ClassifyStaticField(IFieldSymbol field, MarkedContext context)
    {
        var sourceDisplay = $"{field.ContainingType?.Name}.{field.Name}";
        var isArray = field.Type is IArrayTypeSymbol { Rank: 1 };
        var elemType = field.Type is IArrayTypeSymbol arr ? arr.ElementType : field.Type;
        var syntax = field.DeclaringSyntaxReferences.FirstOrDefault()?.GetSyntax() as VariableDeclaratorSyntax;

        if (isArray && field.IsReadOnly && !context.WrittenStatics.Contains(field) && syntax?.Initializer?.Value is { } initExpr)
        {
            var model = context.GetSemanticModel(initExpr.SyntaxTree);
            if (TryExtractLiteralElements(initExpr, model, elemType, out var values))
            {
                return new MarkedStaticEntry(
                    field,
                    field.Name,
                    MarkedStaticKind.LiteralDeviceConst,
                    elemType,
                    true,
                    values.Length,
                    values,
                    sourceDisplay);
            }
            return new MarkedStaticEntry(
                field,
                field.Name,
                MarkedStaticKind.ComputedParameter,
                elemType,
                true,
                0,
                [],
                sourceDisplay);
        }

        if (field.IsReadOnly && !context.WrittenStatics.Contains(field))
        {
            return new MarkedStaticEntry(
                field,
                field.Name,
                MarkedStaticKind.ComputedParameter,
                elemType,
                isArray,
                0,
                [],
                sourceDisplay);
        }

        return new MarkedStaticEntry(
            field,
            field.Name,
            MarkedStaticKind.WrittenParameter,
            elemType,
            isArray,
            0,
            [],
            sourceDisplay);
    }

    private static void HandleStaticPropertyDiscovery(
        IPropertyReferenceOperation propRef,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        var property = propRef.Property;
        if (TryHandleSpecialStaticProperty(propRef, property, current, context))
            return;
        if (property.Type is not INamedTypeSymbol { Name: "ReadOnlySpan", TypeArguments.Length: 1 } spanType)
            return;
        if (context.Statics.ContainsKey(property))
        {
            current.UsedStaticSymbols.Add(property);
            return;
        }
        var syntax = property.DeclaringSyntaxReferences.FirstOrDefault()?.GetSyntax() as PropertyDeclarationSyntax;
        var expr = syntax?.ExpressionBody?.Expression ?? syntax?.Initializer?.Value;
        var elemType = spanType.TypeArguments[0];
        if (expr is not null)
        {
            var model = context.GetSemanticModel(expr.SyntaxTree);
            if (TryExtractLiteralElements(expr, model, elemType, out var values))
            {
                context.Statics[property] = new MarkedStaticEntry(
                    property,
                    property.Name,
                    MarkedStaticKind.LiteralDeviceConst,
                    elemType,
                    true,
                    values.Length,
                    values,
                    $"{property.ContainingType?.Name}.{property.Name}");
                current.UsedStaticSymbols.Add(property);
                return;
            }
        }
        context.Statics[property] = new MarkedStaticEntry(
            property,
            property.Name,
            MarkedStaticKind.ComputedParameter,
            elemType,
            true,
            0,
            [],
            $"{property.ContainingType?.Name}.{property.Name}");
        current.UsedStaticSymbols.Add(property);
    }

    private static bool TryHandleSpecialStaticProperty(
        IPropertyReferenceOperation propRef,
        IPropertySymbol property,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        if (CudaFunctionsMetadata.TryGetBuiltInPropertyName(property, out var propName))
        {
            context.RecordFunctionsTypeHeaders(property.ContainingType);
            context.RecordFunctionsTypeHeaders(property.Type);
            context.RecordFunctionsHeadersForTypeName(propName);
            return true;
        }
        if (MarkedRandomHelper.IsSharedRandomProperty(property))
        {
            MarkedRandomHelper.RefuseSharedRandom(property, current.Symbol, propRef.Syntax.GetLocation(), context);
            return true;
        }
        if (MarkedNumericTypes.TryTranslateVectorStaticProperty(property, out _) ||
            MarkedNumericTypes.IsSupportedNumericType(property.ContainingType))
        {
            RecordMethodNumericType(property.ContainingType, current, context);
            return true;
        }
        return BclSourceCatalog.TryFoldHardwareAccelerationQuery(property, out _);
    }

    private static bool TryExtractLiteralElements(
        ExpressionSyntax expr,
        SemanticModel model,
        ITypeSymbol elementType,
        out ImmutableArray<string> literals)
    {
        IEnumerable<ExpressionSyntax>? items = expr switch
        {
            CollectionExpressionSyntax collection => collection.Elements
                .OfType<ExpressionElementSyntax>()
                .Select(static e => e.Expression),
            ArrayCreationExpressionSyntax { Initializer: { } init } => init.Expressions,
            ImplicitArrayCreationExpressionSyntax { Initializer: { } init } => init.Expressions,
            _ => null
        };
        if (items is null)
        {
            literals = [];
            return false;
        }
        var builder = ImmutableArray.CreateBuilder<string>();
        foreach (var item in items)
        {
            var constant = model.GetConstantValue(item);
            if (!constant.HasValue || constant.Value is null)
            {
                literals = [];
                return false;
            }
            if (!MarkedLiteralFormatter.TryFormatStatic(constant.Value, elementType, out var formatted))
            {
                literals = [];
                return false;
            }
            builder.Add(formatted);
        }
        literals = builder.ToImmutable();
        return builder.Count > 0;
    }

    private static void RunCombinedMutabilityStaticAndErrorFixpoint(MarkedContext context)
    {
        foreach (var method in context.Methods.Values)
            EnsureWrittenParamsAndCallEdgesCollected(method, context, collectCallEdges: true);
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
            EnsureWrittenParamsAndCallEdgesCollected(context.EmittedSpecializations[i], context, collectCallEdges: false);

        var worklist = BuildFixpointWorklist(context);
        var changed = worklist.Count > 0;
        while (changed)
        {
            changed = false;
            for (var i = 0; i < worklist.Count; i++)
            {
                var (method, flagCallees, argEdges) = worklist[i];
                if (argEdges is not null && PropagatePrecollectedCallArguments(method, argEdges, context))
                    changed = true;
                for (var j = 0; j < flagCallees.Count; j++)
                {
                    if (PropagateCalleeFlags(method, flagCallees[j]))
                        changed = true;
                }
            }
        }

        foreach (var method in context.Methods.Values)
            ApplyWrittenParameterKinds(method);
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
            ApplyWrittenParameterKinds(context.EmittedSpecializations[i]);
    }

    private static void EnsureWrittenParamsAndCallEdgesCollected(
        MarkedMethodPlan method,
        MarkedContext context,
        bool collectCallEdges)
    {
        if (!context.CollectedWrittenParams.Add(method))
            return;
        if (method.IsEntryPoint && method.ReturnKind == MarkedReturnKind.Sequence)
            method.UsesError = true;
        for (var i = 0; i < method.Parameters.Length; i++)
        {
            if (method.Parameters[i].IsInterfaceSequence || method.Parameters[i].Kind == MarkedParamKind.LocalListRef)
                method.UsesError = true;
        }
        var body = (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression;
        if (body is null || context.GetRootOperation(body, method.Model) is not { } root)
            return;
        var written = new HashSet<IParameterSymbol>(SymbolEqualityComparer.Default);
        List<MarkedCallArgEdge>? argEdges = null;
        CollectWrittenParamsAndEdgesFromRoot(method, root, written, collectCallEdges, ref argEdges, context);
        for (var i = 0; i < method.Parameters.Length; i++)
        {
            if (written.Contains(method.Parameters[i].Symbol))
                method.WrittenParamIndices.Add(i);
        }
        if (argEdges is not null)
            context.CallArgEdges[method] = argEdges;
    }

    private static List<(MarkedMethodPlan Method, List<MarkedMethodPlan> FlagCallees, List<MarkedCallArgEdge>? ArgEdges)> BuildFixpointWorklist(MarkedContext context)
    {
        Dictionary<(IMethodSymbol Caller, string? SpecKey), List<MarkedMethodPlan>>? callTargetsByCaller = null;
        if (context.CallTargets.Count > 0)
        {
            callTargetsByCaller = [];
            foreach (var pair in context.CallTargets)
            {
                var key = (pair.Key.Caller, pair.Key.SpecKey);
                if (!callTargetsByCaller.TryGetValue(key, out var list))
                {
                    list = [];
                    callTargetsByCaller[key] = list;
                }
                list.Add(pair.Value);
            }
        }

        var worklist = new List<(MarkedMethodPlan, List<MarkedMethodPlan>, List<MarkedCallArgEdge>?)>();
        foreach (var method in context.Methods.Values)
        {
            var flagCallees = CollectMethodFlagCallees(method, callTargetsByCaller, context);
            var argEdges = context.CallArgEdges.GetValueOrDefault(method);
            if (flagCallees.Count > 0 || argEdges is not null)
                worklist.Add((method, flagCallees, argEdges));
        }
        return worklist;
    }

    private static List<MarkedMethodPlan> CollectMethodFlagCallees(
        MarkedMethodPlan method,
        Dictionary<(IMethodSymbol Caller, string? SpecKey), List<MarkedMethodPlan>>? callTargetsByCaller,
        MarkedContext context)
    {
        var callees = new List<MarkedMethodPlan>();
        foreach (var calleeSymbol in method.Callees)
        {
            if (context.Methods.TryGetValue(calleeSymbol, out var callee))
                callees.Add(callee);
        }
        if (callTargetsByCaller is not null &&
            callTargetsByCaller.TryGetValue((method.Symbol, method.SpecializationKey), out var specs))
        {
            for (var i = 0; i < specs.Count; i++)
                callees.Add(specs[i]);
        }
        if (method.IsInstanceMember && method.OwnerClass is not null &&
            (method.Symbol.IsVirtual || method.Symbol.IsAbstract || method.Symbol.IsOverride))
        {
            var classRoot = GetHierarchyRoot(method.OwnerClass);
            foreach (ref readonly var concrete in CollectionsMarshal.AsSpan(GetConcreteTypes(classRoot)))
            {
                var impl = FindOverrideOnType(concrete.Symbol, method.Symbol);
                if (impl is not null && context.Methods.TryGetValue(impl, out var implPlan))
                    callees.Add(implPlan);
            }
        }
        return callees;
    }

    private static bool PropagateCalleeFlags(MarkedMethodPlan method, MarkedMethodPlan callee)
    {
        var changed = false;
        if (callee.UsesError && !method.UsesError)
        {
            method.UsesError = true;
            changed = true;
        }
        if (callee.UsesMemoryArena && !method.UsesMemoryArena)
        {
            method.UsesMemoryArena = true;
            changed = true;
        }
        if (callee.UsesListHelper && !method.UsesListHelper)
        {
            method.UsesListHelper = true;
            changed = true;
        }
        if (callee.WritesAnyStatic && !method.WritesAnyStatic)
        {
            method.WritesAnyStatic = true;
            changed = true;
        }
        foreach (var sym in callee.UsedStaticSymbols)
        {
            if (method.UsedStaticSymbols.Add(sym))
                changed = true;
        }
        return changed;
    }

    private static bool PropagatePrecollectedCallArguments(
        MarkedMethodPlan method,
        List<MarkedCallArgEdge> argEdges,
        MarkedContext context)
    {
        var changed = false;
        for (var i = 0; i < argEdges.Count; i++)
        {
            var edge = argEdges[i];
            if (!edge.Callee.WrittenParamIndices.Contains(edge.CalleeParamIndex))
                continue;
            if (edge.CallerParamIndex >= 0)
            {
                if (method.WrittenParamIndices.Add(edge.CallerParamIndex))
                    changed = true;
            }
            else if (edge.StaticField is { } field &&
                     context.Statics.TryGetValue(field, out var staticEntry) &&
                     staticEntry.Kind != MarkedStaticKind.WrittenParameter)
            {
                context.WrittenStatics.Add(field);
                context.Statics[field] = staticEntry with { Kind = MarkedStaticKind.WrittenParameter };
                method.WritesAnyStatic = true;
                changed = true;
            }
        }
        return changed;
    }

    private static void ApplyWrittenParameterKinds(MarkedMethodPlan method)
    {
        var updated = ImmutableArray.CreateBuilder<MarkedParam>(method.Parameters.Length);
        for (var i = 0; i < method.Parameters.Length; i++)
        {
            var param = method.Parameters[i];
            if (!method.WrittenParamIndices.Contains(i))
            {
                updated.Add(param);
                continue;
            }
            var isList = param.Symbol.Type is INamedTypeSymbol { Name: "List" };
            var newKind = param.Kind switch
            {
                MarkedParamKind.ReadOnlySequence when isList => MarkedParamKind.WritableList,
                MarkedParamKind.ReadOnlySequence => MarkedParamKind.WritableSequence,
                _ => param.Kind
            };
            updated.Add(param with { Kind = newKind, IsReadOnly = false });
        }
        method.Parameters = updated.MoveToImmutable();
    }

    private static void CollectWrittenParamsAndEdgesFromRoot(
        MarkedMethodPlan method,
        IOperation root,
        HashSet<IParameterSymbol> written,
        bool collectCallEdges,
        ref List<MarkedCallArgEdge>? argEdges,
        MarkedContext context)
    {
        foreach (var node in root.DescendantsAndSelf())
        {
            switch (node)
            {
                case ISimpleAssignmentOperation assignment:
                    MarkWrittenParam(assignment.Target, written);
                    break;
                case ICompoundAssignmentOperation compound:
                    MarkWrittenParam(compound.Target, written);
                    break;
                case IIncrementOrDecrementOperation increment:
                    MarkWrittenParam(increment.Target, written);
                    break;
                case IInvocationOperation invocation:
                    InspectInvocationForWrittenParamsAndEdges(method, invocation, written, collectCallEdges, ref argEdges, context);
                    break;
            }
        }
    }

    private static void InspectInvocationForWrittenParamsAndEdges(
        MarkedMethodPlan method,
        IInvocationOperation invocation,
        HashSet<IParameterSymbol> written,
        bool collectCallEdges,
        ref List<MarkedCallArgEdge>? argEdges,
        MarkedContext context)
    {
        var target = invocation.TargetMethod;
        if (context.Methods.TryGetValue(target, out var callee))
        {
            if (collectCallEdges)
                RecordCallArgEdges(method, invocation, callee, ref argEdges, context);
            return;
        }
        var owner = target.ContainingType;
        if (owner?.SpecialType == SpecialType.System_Array &&
            target.Name is "Fill" or "Clear" or "Sort" or "Reverse" &&
            invocation.Arguments.Length >= 1)
        {
            MarkWrittenParam(invocation.Arguments[0].Value, written);
        }
        else if (MarkedRandomHelper.IsRandomType(owner) &&
                 string.Equals(target.Name, "NextBytes", StringComparison.Ordinal) &&
                 invocation.Arguments.Length >= 1)
        {
            MarkWrittenParam(invocation.Arguments[0].Value, written);
        }
        else if (IsSpanType(owner) &&
                 target.Name is "Fill" or "Clear" &&
                 invocation.Instance is IParameterReferenceOperation spanParam)
        {
            written.Add(spanParam.Parameter);
        }
        else if (owner is { SpecialType: SpecialType.None, ContainingType: null, Arity: 0, Name: "Interlocked" } &&
                 IsNamespaceSystemThreading(owner.ContainingNamespace) &&
                 target.Name is "Increment" or "Decrement" or "Add" &&
                 invocation.Arguments.Length >= 1)
        {
            MarkWrittenParam(invocation.Arguments[0].Value, written);
        }
        else if ((IsListType(owner) || IsCollectionInterface(owner, out _)) &&
                 target.Name is "Add" or "Clear" &&
                 invocation.Instance is IParameterReferenceOperation listParam)
        {
            written.Add(listParam.Parameter);
        }
    }

    private static void RecordCallArgEdges(
        MarkedMethodPlan method,
        IInvocationOperation invocation,
        MarkedMethodPlan callee,
        ref List<MarkedCallArgEdge>? argEdges,
        MarkedContext context)
    {
        for (var i = 0; i < invocation.Arguments.Length; i++)
        {
            var paramIndex = invocation.Arguments[i].Parameter?.Ordinal ?? i;
            var argValue = UnwrapConversions(invocation.Arguments[i].Value);
            if (argValue is IParameterReferenceOperation pr)
            {
                var callerIndex = FindParameterIndex(method, pr.Parameter);
                if (callerIndex >= 0)
                {
                    argEdges ??= [];
                    argEdges.Add(new MarkedCallArgEdge(callee, paramIndex, callerIndex, null));
                }
            }
            else if (argValue is IFieldReferenceOperation { Field.IsStatic: true } fr &&
                     context.Statics.ContainsKey(fr.Field))
            {
                argEdges ??= [];
                argEdges.Add(new MarkedCallArgEdge(callee, paramIndex, -1, fr.Field));
            }
        }
    }

    private static int FindParameterIndex(MarkedMethodPlan method, IParameterSymbol parameter)
    {
        for (var i = 0; i < method.Parameters.Length; i++)
        {
            if (SymbolEqualityComparer.Default.Equals(method.Parameters[i].Symbol, parameter))
                return i;
        }
        return -1;
    }

    private static void MarkWrittenParam(IOperation target, HashSet<IParameterSymbol> written)
    {
        target = UnwrapConversions(target);
        switch (target)
        {
            case IArrayElementReferenceOperation { ArrayReference: var arr }:
                if (UnwrapConversions(arr) is IParameterReferenceOperation arrParam)
                    written.Add(arrParam.Parameter);
                break;
            case IPropertyReferenceOperation { Property.IsIndexer: true, Instance: { } inst }:
                if (UnwrapConversions(inst) is IParameterReferenceOperation idxParam)
                    written.Add(idxParam.Parameter);
                break;
            case IParameterReferenceOperation param:
                written.Add(param.Parameter);
                break;
        }
    }

    private static bool IsWrittenTarget(IOperation op)
    {
        var current = op;
        while (current.Parent is IConversionOperation { Conversion.IsIdentity: true })
            current = current.Parent;

        if (current.Parent is IArrayElementReferenceOperation elem && ReferenceEquals(elem.ArrayReference, current))
            current = elem;
        else if (current.Parent is IPropertyReferenceOperation { Property.IsIndexer: true } idx && ReferenceEquals(idx.Instance, current))
            current = idx;

        return current.Parent is ISimpleAssignmentOperation a && ReferenceEquals(a.Target, current) ||
               current.Parent is ICompoundAssignmentOperation c && ReferenceEquals(c.Target, current) ||
               current.Parent is IIncrementOrDecrementOperation ||
               current.Parent is IArgumentOperation { Parameter.RefKind: RefKind.Ref or RefKind.Out } ||
               (current.Parent is IArgumentOperation { Parameter.Ordinal: 0, Parent: IInvocationOperation inv } &&
                inv.TargetMethod.ContainingType?.SpecialType == SpecialType.System_Array &&
                inv.TargetMethod.Name is "Fill" or "Clear");
    }

    private static IOperation UnwrapConversions(IOperation op)
    {
        while (op is IConversionOperation conversion)
            op = conversion.Operand;
        return op;
    }

    internal static bool IsSupportedIntrinsic(IMethodSymbol method)
    {
        if (MarkedContext.IsExactMathMethod(method) || MarkedContext.IsExactMinMaxMethod(method) || IsSupportedExactMathIntrinsic(method))
            return true;
        if (method.ContainingType?.SpecialType is SpecialType.System_Double or SpecialType.System_Single)
            return IsSupportedFloatingPointMethod(method.Name);
        if (method.ContainingType?.SpecialType == SpecialType.System_Array)
            return IsSupportedArrayMethod(method.Name);
        if (IsSupportedCompareToMethod(method) || IsSupportedNumericTypeMethod(method))
            return true;
        return IsSupportedBclOrCollectionIntrinsic(method);
    }

    private static bool IsSupportedExactMathIntrinsic(IMethodSymbol method)
    {
        if (!IsMathOrMathFType(method.ContainingType))
            return false;
        return method.Name is "Abs" or "Clamp" or "Sign" or "Truncate" or "Round" or "CopySign" or
            "Min" or "Max" or "DivRem" or "BigMul" or "BitIncrement" or "BitDecrement" or
            "ScaleB" or "ILogB" or "MaxMagnitude" or "MinMagnitude";
    }

    private static bool IsSupportedFloatingPointMethod(string name) => name is
        "IsNaN" or "IsInfinity" or "IsFinite" or "IsPositiveInfinity" or
        "IsNegativeInfinity" or "IsNegative" or "IsNormal" or "IsSubnormal" or
        "CopySign" or "ScaleB" or "BitIncrement" or "BitDecrement" or "ILogB" or
        "FusedMultiplyAdd" or "MaxMagnitude" or "MinMagnitude";

    private static bool IsSupportedArrayMethod(string name) => name is
        "Fill" or "Clear" or "GetLength" or "Sort" or "BinarySearch" or "Reverse" or
        "IndexOf" or "LastIndexOf" or "Copy" or "Resize" or "Exists" or "FindIndex";

    private static bool IsSupportedCompareToMethod(IMethodSymbol method)
    {
        if (method.IsStatic || !string.Equals(method.Name, "CompareTo", StringComparison.Ordinal))
            return false;
        var owner = method.ContainingType;
        if (owner is null)
            return false;
        if (IsIntegralType(owner) || owner.SpecialType is SpecialType.System_Boolean or SpecialType.System_Single or SpecialType.System_Double)
            return true;
        return MarkedNumericTypes.ClassifyType(owner) is MarkedNumericTypes.NumericTypeKind.Half or
            MarkedNumericTypes.NumericTypeKind.Int128 or MarkedNumericTypes.NumericTypeKind.UInt128 or
            MarkedNumericTypes.NumericTypeKind.Decimal or MarkedNumericTypes.NumericTypeKind.BigInteger;
    }

    private static bool IsSupportedNumericTypeMethod(IMethodSymbol method)
    {
        var owner = method.ContainingType;
        if (owner is null)
            return false;
        if (MarkedNumericTypes.IsVectorStaticHelperType(owner))
        {
            return method.Name is "Create" or "Add" or "Subtract" or "Multiply" or "Divide" or
                "Min" or "Max" or "Abs" or "Sqrt" or "Sum" or "Dot" or "GetElement" or "WithElement";
        }
        if (!MarkedNumericTypes.IsSupportedNumericType(owner))
            return false;
        return method.Name is "Floor" or "Ceiling" or "Truncate" or "Negate" or "Round" or "Compare" or "Equals" or
            "Conjugate" or "Abs" or "GreatestCommonDivisor" or "Add" or "Subtract" or "Multiply" or "Divide" or
            "Remainder" or "Min" or "Max" or "Clamp" or "Sign" or "CopySign" or "Sqrt" or "DivRem" or
            "IsNaN" or "IsInfinity" or "IsFinite" or "IsPositiveInfinity" or "IsNegativeInfinity" or
            "IsNegative" or "IsNormal" or "IsSubnormal" or "LeadingZeroCount" or "TrailingZeroCount" or
            "PopCount" or "RotateLeft" or "RotateRight" or "CreateChecked" or "CreateTruncating" or
            "CreateSaturating" or "GetElement" or "WithElement";
    }

    private static bool IsSupportedBclOrCollectionIntrinsic(IMethodSymbol method)
    {
        if (method.ContainingType is { SpecialType: SpecialType.None, ContainingType: null, Arity: 0 } owner &&
            IsSupportedStaticBclIntrinsic(owner, method.Name))
        {
            return true;
        }
        return IsSupportedGenericCollectionOrRandomIntrinsic(method);
    }

    private static bool IsSupportedStaticBclIntrinsic(INamedTypeSymbol owner, string methodName)
    {
        var ns = owner.ContainingNamespace;
        if (IsNamespaceSystem(ns))
        {
            return owner.Name switch
            {
                "ArgumentNullException" => string.Equals(methodName, "ThrowIfNull", StringComparison.Ordinal),
                "ArgumentOutOfRangeException" => methodName is "ThrowIfNegative" or "ThrowIfNegativeOrZero" or "ThrowIfZero" or
                    "ThrowIfEqual" or "ThrowIfNotEqual" or "ThrowIfGreaterThan" or
                    "ThrowIfGreaterThanOrEqual" or "ThrowIfLessThan" or "ThrowIfLessThanOrEqual",
                "BitConverter" => methodName is "SingleToInt32Bits" or "Int32BitsToSingle" or
                    "SingleToUInt32Bits" or "UInt32BitsToSingle" or
                    "DoubleToInt64Bits" or "Int64BitsToDouble" or
                    "DoubleToUInt64Bits" or "UInt64BitsToDouble" or
                    "HalfToInt16Bits" or "Int16BitsToHalf" or
                    "HalfToUInt16Bits" or "UInt16BitsToHalf",
                "MemoryExtensions" => methodName is "AsSpan" or "Clear" or "Fill" or "CopyTo" or "TryCopyTo" or
                    "IndexOf" or "Contains" or "SequenceEqual",
                _ => false
            };
        }
        if (IsNamespaceSystemThreading(ns))
        {
            return owner.Name switch
            {
                "Interlocked" => methodName is "Increment" or "Decrement" or "Add",
                "Volatile" => methodName is "Read" or "Write",
                _ => false
            };
        }
        if (IsNamespaceSystemNumerics(ns) && string.Equals(owner.Name, "BitOperations", StringComparison.Ordinal))
        {
            return methodName is "PopCount" or "LeadingZeroCount" or "TrailingZeroCount" or
                "RotateLeft" or "RotateRight" or "Log2" or "IsPow2" or "RoundUpToPowerOf2";
        }
        return IsNamespaceSystemRuntimeInteropServices(ns) &&
            string.Equals(owner.Name, "CollectionsMarshal", StringComparison.Ordinal) &&
            string.Equals(methodName, "AsSpan", StringComparison.Ordinal);
    }

    private static bool IsSupportedGenericCollectionOrRandomIntrinsic(IMethodSymbol method)
    {
        var owner = method.ContainingType;
        if (IsNullableType(owner))
            return string.Equals(method.Name, "GetValueOrDefault", StringComparison.Ordinal);
        if (IsListType(owner))
            return method.Name is "Add" or "Clear" or "Contains" or "IndexOf" or "ToArray";
        if (IsDictionaryType(owner))
            return method.Name is "Add" or "TryAdd" or "TryGetValue" or "ContainsKey" or "Remove" or "Clear";
        if (IsHashSetType(owner))
            return method.Name is "Add" or "Contains" or "Remove" or "Clear";
        if (MarkedRandomHelper.IsRandomType(owner))
            return method.Name is "Next" or "NextDouble" or "NextSingle" or "NextInt64" or "NextBytes";
        if (IsSpanType(owner))
            return method.Name is "Slice" or "Clear" or "Fill" or "CopyTo" or "TryCopyTo" or "ToArray";
        return false;
    }

    private static bool IsSpanType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { ContainingType: null, TypeArguments.Length: 1, Name: "Span" or "ReadOnlySpan" } named &&
        IsNamespaceSystem(named.ContainingNamespace);

    private static bool IsErrorThrowingIntrinsic(IMethodSymbol method)
    {
        var owner = method.ContainingType;
        if (owner?.SpecialType == SpecialType.System_Array &&
            method.Name is "Fill" or "Clear" or "Sort" or "BinarySearch" or "Reverse" or "Copy" or "Resize")
        {
            return true;
        }
        if (owner is { SpecialType: SpecialType.None, ContainingType: null, Arity: 0 } named &&
            IsNamespaceSystem(named.ContainingNamespace))
        {
            if (named.Name is "ArgumentNullException" or "ArgumentOutOfRangeException")
                return true;
            if (named.Name is "Math" or "MathF")
            {
                return method.Name is "Clamp" or "DivRem" or "Sign" or "Abs" &&
                    (method.Name is "Clamp" or "DivRem" ||
                     (method.Parameters.Length > 0 &&
                      (string.Equals(method.Name, "Abs", StringComparison.Ordinal)
                          ? method.Parameters[0].Type.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64
                          : method.Parameters[0].Type.SpecialType is SpecialType.System_Single or SpecialType.System_Double)));
            }
        }
        return IsSpanType(owner) && method.Name is "Slice" or "CopyTo";
    }

    internal static bool IsIntegralType(ITypeSymbol? type) =>
        type?.SpecialType is SpecialType.System_SByte or SpecialType.System_Byte or
            SpecialType.System_Int16 or SpecialType.System_UInt16 or SpecialType.System_Char or
            SpecialType.System_Int32 or SpecialType.System_UInt32 or
            SpecialType.System_Int64 or SpecialType.System_UInt64;

    internal static bool IsSequenceType(ITypeSymbol? type, out ITypeSymbol elementType)
    {
        if (type is IArrayTypeSymbol { Rank: 1 } array)
        {
            elementType = array.ElementType;
            return true;
        }
        if (type is INamedTypeSymbol { ContainingType: null, TypeArguments.Length: 1 } named &&
            ((named.Name is "Span" or "ReadOnlySpan" && IsNamespaceSystem(named.ContainingNamespace)) ||
             (named.Name is "List" or "IReadOnlyList" or "IList" or "IEnumerable" && IsNamespaceSystemCollectionsGeneric(named.ContainingNamespace))))
        {
            elementType = named.TypeArguments[0];
            return true;
        }
        elementType = null!;
        return false;
    }

    internal static bool IsNullableType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { OriginalDefinition.SpecialType: SpecialType.System_Nullable_T };

    private static AttributeData? FindAttribute(ISymbol symbol, INamedTypeSymbol attribute)
    {
        foreach (var attr in symbol.GetAttributes())
        {
            if (ReferenceEquals(attr.AttributeClass, attribute) ||
                SymbolEqualityComparer.Default.Equals(attr.AttributeClass, attribute))
            {
                return attr;
            }
        }
        return null;
    }

    private static bool HasAttribute(ISymbol symbol, INamedTypeSymbol attribute) =>
        FindAttribute(symbol, attribute) is not null;
}
