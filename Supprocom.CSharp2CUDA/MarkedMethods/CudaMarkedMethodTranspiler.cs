using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Semantics;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedObjectLayout;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class CudaMarkedMethodTranspiler
{
    private const string TranspileAttributeName = "Supprocom.CSharp2CUDA.TranspileToCUDAAttribute";

    public static List<MethodDeclarationSyntax> FindMarkedMethods(
        CSharpCompilation compilation,
        INamedTypeSymbol? attribute,
        bool validateInvalidTargets,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var methods = new List<MethodDeclarationSyntax>();
        if (attribute is null)
            return methods;

        foreach (var tree in compilation.SyntaxTrees)
        {
            var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
            foreach (var candidate in tree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>())
            {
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
        return symbol.Parameters.All(static p => p.RefKind != RefKind.In && !p.IsParams);
    }

    public static CudaTranspilationResult Transpile(
        CSharpCompilation compilation,
        IReadOnlyList<MethodDeclarationSyntax> markedMethods,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var context = new MarkedContext(compilation, options, diagnostics);
        var queue = new Queue<MarkedMethodPlan>();
        var requestedPath = GetRequestedOutputPath(markedMethods, compilation, diagnostics);
        if (context.HasErrors())
            return Failed(diagnostics);

        foreach (var syntax in markedMethods)
        {
            var model = compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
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

        AssignDisambiguatedNames(context);
        PropagateHeapAllocationFlags(context);
        RunCombinedMutabilityStaticAndErrorFixpoint(context);
        SpecializeCollectionHelpers(context);
        PropagateHeapAllocationFlags(context);
        DetectRecursion(context);
        ValidateObjectTypes(context);
        ValidateNonEntrySequenceHelpers(context);
        if (context.HasErrors())
            return Failed(diagnostics);

        RunCombinedMutabilityStaticAndErrorFixpoint(context);
        AssignParameterNames(context);
        AnalyzeAllLoops(context);
        if (context.HasErrors())
            return Failed(diagnostics);

        var emitter = new CudaMarkedMethodEmitter(context);
        var output = emitter.Emit();
        if (context.HasErrors())
            return Failed(diagnostics);

        var entryPoints = context.EntryPoints
            .Select(static m => new CudaEntryPoint(
                $"{m.Symbol.ContainingType?.ToDisplayString()}.{m.Symbol.Name}",
                m.EmittedName))
            .ToImmutableArray();
        return new CudaTranspilationResult(
            output.Source,
            diagnostics.ToImmutable(),
            requestedPath,
            entryPoints,
            output.SourceMap);
    }

    private static CudaTranspilationResult Failed(ImmutableArray<Diagnostic>.Builder diagnostics) =>
        new(string.Empty, diagnostics.ToImmutable());

    private static string? GetRequestedOutputPath(
        IReadOnlyList<MethodDeclarationSyntax> markedMethods,
        CSharpCompilation compilation,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var attribute = compilation.GetTypeByMetadataName(TranspileAttributeName);
        string? normalizedPath = null;
        foreach (var syntax in markedMethods)
        {
            var model = compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
            if (model.GetDeclaredSymbol(syntax) is not IMethodSymbol symbol)
                continue;
            var marker = symbol.GetAttributes().FirstOrDefault(item =>
                SymbolEqualityComparer.Default.Equals(item.AttributeClass, attribute));
            if (marker is not { ConstructorArguments: [{ Value: string raw }] } || string.IsNullOrWhiteSpace(raw))
                continue;
            if (!CudaOutputPath.TryNormalize(raw, out var candidate))
            {
                diagnostics.Add(Diagnostic.Create(CudaDiagnostics.InvalidOutputPath, syntax.Identifier.GetLocation(), raw));
                continue;
            }
            if (normalizedPath is null)
                normalizedPath = candidate;
            else if (!string.Equals(normalizedPath, candidate, StringComparison.Ordinal))
                diagnostics.Add(Diagnostic.Create(CudaDiagnostics.ConflictingOutputPaths, syntax.Identifier.GetLocation(), candidate, normalizedPath));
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
        var parameters = symbol.Parameters.Select(CreateParam).ToImmutableArray();
        var (returnKind, returnElem, tupleFields) = ClassifyReturnType(symbol.ReturnType);
        var plan = new MarkedMethodPlan(
            symbol,
            syntax,
            model,
            symbol.Name,
            isEntryPoint,
            parameters,
            returnKind,
            returnElem,
            tupleFields);
        if (symbol.Parameters.Any(static p => IsNullableType(p.Type)) || IsNullableType(symbol.ReturnType))
        {
            plan.UsesNullable = true;
            context.UsesNullable = true;
        }
        return plan;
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
            progress = queue.Count > 0 ||
                       context.ClassList.Count != beforeClasses ||
                       context.Methods.Count != beforeMethods ||
                       context.ConstructorPlans.Count != beforeCtors ||
                       context.PropertyPlans.Count != beforeProps;
        }
    }

    private static void ScanPendingConstructors(HashSet<IMethodSymbol> scanned, MarkedContext context, Queue<MarkedMethodPlan> queue)
    {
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
        if (temp.Model.GetOperation(body) is not { } root)
            return;
        foreach (var node in root.DescendantsAndSelf())
            InspectNode(node, temp, context, queue);
    }

    private static void AnalyzeAllLoops(MarkedContext context)
    {
        foreach (var method in context.Methods.Values)
        {
            if (!method.IsUnspecializedTemplate)
                CudaMarkedLoopAdapter.Analyze(method, context);
        }
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
        {
            var spec = context.EmittedSpecializations[i];
            CudaMarkedLoopAdapter.Analyze(spec, context);
            if (spec.Parameters.Any(static p => p.Kind == MarkedParamKind.LocalListRef))
                spec.ForceSingleThread = true;
        }
        CudaMarkedLoopAdapter.PropagateLoopFlagsFixpoint(context);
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
        var usedCtors = new HashSet<string>(StringComparer.Ordinal);
        foreach (var ctor in context.ConstructorPlans.Values)
            ctor.CudaName = MakeUnique($"{ctor.Owner.CudaName}_ctor", usedCtors);
        var usedProps = new HashSet<string>(StringComparer.Ordinal);
        foreach (var prop in context.PropertyPlans.Values)
        {
            if (prop.Symbol.GetMethod is not null)
                prop.GetterName = MakeUnique($"{prop.Owner.CudaName}_get_{prop.Symbol.Name}", usedProps);
            if (prop.Symbol.SetMethod is not null)
                prop.SetterName = MakeUnique($"{prop.Owner.CudaName}_set_{prop.Symbol.Name}", usedProps);
        }
    }

    private static void AssignStaticNames(MarkedContext context)
    {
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
        var methods = context.Methods.Values.Where(static m => !m.IsEntryPoint).ToList();
        var simpleCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (ref readonly var m in CollectionsMarshal.AsSpan(methods))
        {
            var simple = BuildSimpleDeviceName(m.Symbol);
            simpleCounts[simple] = simpleCounts.GetValueOrDefault(simple) + 1;
        }

        var used = new HashSet<string>(context.EntryPoints.Select(static e => e.EmittedName), StringComparer.Ordinal);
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

    private static void DetectRecursion(MarkedContext context)
    {
        var state = new Dictionary<IMethodSymbol, int>(SymbolEqualityComparer.Default);
        var path = new List<IMethodSymbol>();
        foreach (var method in context.Methods.Values)
        {
            if (!method.IsUnspecializedTemplate && state.GetValueOrDefault(method.Symbol) == 0)
                VisitForCycle(method, context, state, path);
        }
    }

    private static void VisitForCycle(
        MarkedMethodPlan current,
        MarkedContext context,
        Dictionary<IMethodSymbol, int> state,
        List<IMethodSymbol> path)
    {
        state[current.Symbol] = 1;
        path.Add(current.Symbol);
        foreach (var calleeSymbol in current.Callees)
        {
            if (!context.Methods.TryGetValue(calleeSymbol, out var callee))
                continue;
            var calleeState = state.GetValueOrDefault(calleeSymbol);
            if (calleeState == 1)
            {
                var start = path.IndexOf(calleeSymbol);
                var cycle = string.Join(" -> ", path.Skip(start).Append(calleeSymbol).Select(static s => s.Name));
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.RecursiveCall,
                    current.Syntax.Identifier.GetLocation(),
                    cycle));
            }
            else if (calleeState == 0)
            {
                VisitForCycle(callee, context, state, path);
            }
        }
        path.RemoveAt(path.Count - 1);
        state[current.Symbol] = 2;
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
        var nonLockUses = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        foreach (var lockStmt in body.DescendantNodes().OfType<LockStatementSyntax>())
        {
            if (model.GetSymbolInfo(lockStmt.Expression).Symbol is ISymbol sym && IsObjectSymbol(sym))
                lockTargets.Add(sym);
        }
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
        if (returnType is INamedTypeSymbol { Name: "List", TypeArguments.Length: 1 } list &&
            string.Equals(list.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal))
        {
            return (MarkedReturnKind.Sequence, list.TypeArguments[0], []);
        }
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
            var root = current.Model.GetOperation(body);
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
            RegisterStructIfNeeded(param.Type, context);
        RegisterStructIfNeeded(method.Symbol.ReturnType, context);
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
        if (CudaFunctionsMetadata.IsFunctionsNamedType(type) || CudaFunctionsMetadata.IsInFunctionsNamespace(type))
        {
            context.RecordFunctionsTypeHeaders(type);
            return;
        }
        if (type is INamedTypeSymbol { TypeKind: TypeKind.Struct, SpecialType: SpecialType.None } named &&
            !IsSystemNamespace(named.ContainingNamespace) &&
            context.StructSet.Add(named))
        {
            foreach (var field in named.GetMembers().OfType<IFieldSymbol>().Where(static f => !f.IsStatic))
                RegisterStructIfNeeded(field.Type, context);
            context.Structs.Add(named);
        }
        RegisterUserType(type, context);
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
                break;
            case IInvocationOperation invocation:
                HandleInvocationDiscovery(invocation, current, context, queue);
                break;
            case IFieldReferenceOperation fieldRef when fieldRef.Field.IsStatic:
                HandleStaticFieldDiscovery(fieldRef, current, context);
                break;
            case IPropertyReferenceOperation propRef when propRef.Property.IsStatic:
                HandleStaticPropertyDiscovery(propRef, current, context);
                break;
            case IPropertyReferenceOperation propRef
                when IsNullableType(propRef.Instance?.Type) &&
                     string.Equals(propRef.Property.Name, "Value", StringComparison.Ordinal):
                current.UsesError = true;
                break;
            case IArrayElementReferenceOperation { Indices.Length: 2 }:
                current.UsesError = true;
                break;
            case IBinaryOperation { OperatorKind: BinaryOperatorKind.Divide or BinaryOperatorKind.Remainder } bin
                when IsIntegralType(bin.Type):
                current.UsesError = true;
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
                InspectPatch4Node(node, current, context);
                break;
        }
    }

    private static void InspectPatch4Node(IOperation node, MarkedMethodPlan current, MarkedContext context)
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
            case IConversionOperation conv when conv.OperatorMethod is { } opMethod && CudaFunctionsMetadata.IsBuiltInConversion(opMethod):
                context.RecordFunctionsTypeHeaders(conv.Type);
                context.RecordFunctionsTypeHeaders(opMethod.ContainingType);
                break;
            case IPropertyReferenceOperation propRef
                when !propRef.Property.IsStatic && CudaFunctionsMetadata.IsInFunctionsNamespace(propRef.Property.ContainingType):
                context.RecordFunctionsTypeHeaders(propRef.Property.ContainingType);
                context.RecordFunctionsTypeHeaders(propRef.Property.Type);
                break;
            case IPropertyReferenceOperation propRef
                when !propRef.Property.IsStatic && IsUserObjectType(propRef.Property.ContainingType):
                HandleInstancePropertyDiscovery(propRef, current, context);
                break;
            case IWithOperation withOp:
                RegisterUserType(withOp.Type, context);
                break;
            case IIsTypeOperation isTypeOp:
                RegisterUserType(isTypeOp.TypeOperand, context);
                break;
            case IBinaryOperation { OperatorKind: BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals } eqBin
                when eqBin.LeftOperand.Type is INamedTypeSymbol recType && recType.IsRecord && IsUserObjectType(recType):
                RegisterUserType(recType, context);
                context.RecordEqualityTypes.Add(recType);
                break;
        }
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
            var model = context.Compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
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
        if (IsListType(type))
        {
            current.UsesListHelper = true;
            current.UsesMemoryArena = true;
            current.UsesError = true;
            context.UsesListHelper = true;
            context.UsesMemoryArena = true;
            return;
        }
        if (IsNullableType(type))
        {
            current.UsesNullable = true;
            context.UsesNullable = true;
            return;
        }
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

    private static void PropagateHeapAllocationFlags(MarkedContext context)
    {
        var changed = true;
        while (changed)
        {
            changed = false;
            foreach (var method in context.Methods.Values)
            {
                if (!method.IsUnspecializedTemplate && ScanBodyHeapAndObjectFlags(
                    (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression, method.Model,
                    method.UsesMemoryArena, method.UsesError, out var ma, out var er, context))
                {
                    if (ma && !method.UsesMemoryArena)
                    {
                        method.UsesMemoryArena = true;
                        context.UsesMemoryArena = true;
                        changed = true;
                    }
                    if (er && !method.UsesError)
                    {
                        method.UsesError = true;
                        changed = true;
                    }
                }
            }
            for (var i = 0; i < context.EmittedSpecializations.Count; i++)
            {
                var spec = context.EmittedSpecializations[i];
                if (spec.Parameters.Any(static p => p.Kind == MarkedParamKind.LocalListRef) && !spec.UsesListHelper)
                {
                    spec.UsesListHelper = true;
                    changed = true;
                }
                if (ScanBodyHeapAndObjectFlags(
                    (SyntaxNode?)spec.Syntax.Body ?? spec.Syntax.ExpressionBody?.Expression, spec.Model,
                    spec.UsesMemoryArena, spec.UsesError, out var ma, out var er, context))
                {
                    if (ma && !spec.UsesMemoryArena)
                    {
                        spec.UsesMemoryArena = true;
                        context.UsesMemoryArena = true;
                        changed = true;
                    }
                    if (er && !spec.UsesError)
                    {
                        spec.UsesError = true;
                        changed = true;
                    }
                }
            }
            if (PropagateCtorAndPropHeapFlags(context))
                changed = true;
        }
    }

    private static bool PropagateCtorAndPropHeapFlags(MarkedContext context)
    {
        var changed = false;
        foreach (var ctor in context.ConstructorPlans.Values)
        {
            if (ctor.Owner.NeedsHeap && !ctor.UsesError)
            {
                ctor.UsesError = true;
                changed = true;
            }
            if (PropagateBaseChainFlags(ctor, context))
                changed = true;
            if (ScanCtorInitAndFields(ctor, context))
                changed = true;
        }
        foreach (var prop in context.PropertyPlans.Values)
        {
            if (prop.Owner.NeedsHeap && !prop.UsesError)
            {
                prop.UsesError = true;
                changed = true;
            }
            if (ScanBodyHeapAndObjectFlags(prop.Syntax, prop.Model, prop.UsesMemoryArena, prop.UsesError, out var ma, out var er, context))
            {
                if (ma && !prop.UsesMemoryArena)
                {
                    prop.UsesMemoryArena = true;
                    context.UsesMemoryArena = true;
                    changed = true;
                }
                if (er && !prop.UsesError)
                {
                    prop.UsesError = true;
                    changed = true;
                }
            }
            if (PropagateVirtualPropertyFlags(prop, context))
                changed = true;
        }
        return changed;
    }

    private static bool PropagateBaseChainFlags(MarkedConstructorPlan ctor, MarkedContext context)
    {
        var changed = false;
        for (var bp = ctor.Owner.BasePlan; bp is not null; bp = bp.BasePlan)
        {
            foreach (var baseCtor in context.ConstructorPlans.Values)
            {
                if (baseCtor.Owner == bp && baseCtor.Symbol.Parameters.Length == 0)
                {
                    if (baseCtor.UsesMemoryArena && !ctor.UsesMemoryArena)
                    {
                        ctor.UsesMemoryArena = true;
                        changed = true;
                    }
                    if (baseCtor.UsesError && !ctor.UsesError)
                    {
                        ctor.UsesError = true;
                        changed = true;
                    }
                }
            }
            if (ScanFieldInitializersHeapFlags(bp, ctor, context))
                changed = true;
        }
        return changed;
    }

    private static bool PropagateVirtualPropertyFlags(MarkedPropertyPlan prop, MarkedContext context)
    {
        if (!prop.Symbol.IsVirtual && !prop.Symbol.IsAbstract && !prop.Symbol.IsOverride)
            return false;
        var changed = false;
        var root = GetHierarchyRoot(prop.Owner);
        foreach (ref readonly var concrete in CollectionsMarshal.AsSpan(GetConcreteTypes(root)))
        {
            var over = FindPropertyOverrideOnType(concrete.Symbol, prop.Symbol);
            if (over is null || !context.PropertyPlans.TryGetValue(over, out var overPlan))
                continue;
            if (overPlan.UsesMemoryArena && !prop.UsesMemoryArena)
            {
                prop.UsesMemoryArena = true;
                context.UsesMemoryArena = true;
                changed = true;
            }
            if (overPlan.UsesError && !prop.UsesError)
            {
                prop.UsesError = true;
                changed = true;
            }
        }
        return changed;
    }

    private static bool ScanCtorInitAndFields(MarkedConstructorPlan ctor, MarkedContext context)
    {
        var changed = false;
        var root = (SyntaxNode?)ctor.Syntax.Body ?? ctor.Syntax.ExpressionBody?.Expression;
        if (ScanBodyHeapAndObjectFlags(root, ctor.Model, ctor.UsesMemoryArena, ctor.UsesError, out var ma, out var er, context))
        {
            if (ma && !ctor.UsesMemoryArena)
            {
                ctor.UsesMemoryArena = true;
                context.UsesMemoryArena = true;
                changed = true;
            }
            if (er && !ctor.UsesError)
            {
                ctor.UsesError = true;
                changed = true;
            }
        }
        if (ctor.Syntax.Initializer is { } init && ctor.Model.GetSymbolInfo(init).Symbol is IMethodSymbol target &&
            context.ConstructorPlans.TryGetValue(target, out var tp))
        {
            if (tp.UsesMemoryArena && !ctor.UsesMemoryArena)
            {
                ctor.UsesMemoryArena = true;
                changed = true;
            }
            if (tp.UsesError && !ctor.UsesError)
            {
                ctor.UsesError = true;
                changed = true;
            }
        }
        if (ScanFieldInitializersHeapFlags(ctor.Owner, ctor, context))
            changed = true;
        return changed;
    }

    private static bool ScanFieldInitializersHeapFlags(MarkedClassPlan owner, MarkedConstructorPlan ctor, MarkedContext context)
    {
        var changed = false;
        foreach (ref readonly var f in CollectionsMarshal.AsSpan(owner.DeclaredFields))
        {
            if (f.Initializer is not { } fInit)
                continue;
            var fModel = fInit.SyntaxTree == ctor.Model.SyntaxTree
                ? ctor.Model
                : ctor.Model.Compilation.GetSemanticModel(fInit.SyntaxTree);
            if (ScanBodyHeapAndObjectFlags(fInit, fModel, ctor.UsesMemoryArena, ctor.UsesError, out var fma, out var fer, context))
            {
                if (fma && !ctor.UsesMemoryArena)
                {
                    ctor.UsesMemoryArena = true;
                    context.UsesMemoryArena = true;
                    changed = true;
                }
                if (fer && !ctor.UsesError)
                {
                    ctor.UsesError = true;
                    changed = true;
                }
            }
        }
        return changed;
    }

    private static bool ScanBodyHeapAndObjectFlags(
        SyntaxNode? root, SemanticModel model, bool curArena, bool curError, out bool needArena, out bool needError, MarkedContext context)
    {
        needArena = curArena;
        needError = curError;
        if (root is null)
            return false;
        foreach (var node in root.DescendantNodesAndSelf())
            ScanSingleNodeHeapFlags(node, model, ref needArena, ref needError, context);
        return (needArena && !curArena) || (needError && !curError);
    }

    private static void ScanSingleNodeHeapFlags(
        SyntaxNode node, SemanticModel model, ref bool needArena, ref bool needError, MarkedContext context)
    {
        if (node is BaseObjectCreationExpressionSyntax create)
        {
            var ct = model.GetTypeInfo(create).Type;
            if (IsHeapClass(ct, context) || IsListType(ct))
            {
                needArena = true;
                needError = true;
            }
            if (model.GetSymbolInfo(create).Symbol is IMethodSymbol cs && context.ConstructorPlans.TryGetValue(cs, out var cp))
            {
                needArena |= cp.UsesMemoryArena;
                needError |= cp.UsesError;
            }
        }
        else if (node is WithExpressionSyntax we && IsHeapClass(model.GetTypeInfo(we).Type, context))
        {
            needArena = true;
            needError = true;
        }
        else if (node is InvocationExpressionSyntax inv && model.GetSymbolInfo(inv).Symbol is IMethodSymbol ms &&
                 context.Methods.TryGetValue(ms, out var mp))
        {
            needArena |= mp.UsesMemoryArena;
            needError |= mp.UsesError;
        }
        else if (node is MemberAccessExpressionSyntax ma)
        {
            if (IsHeapClass(model.GetTypeInfo(ma.Expression).Type, context))
                needError = true;
            if (model.GetSymbolInfo(ma).Symbol is IPropertySymbol ps && context.PropertyPlans.TryGetValue(ps, out var pp))
            {
                needArena |= pp.UsesMemoryArena;
                needError |= pp.UsesError;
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
            var model = context.Compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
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
                    var m = context.Compilation.GetSemanticModel(cs.SyntaxTree, ignoreAccessibility: true);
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
        type is INamedTypeSymbol { Name: "List", TypeArguments.Length: 1 } list &&
        string.Equals(list.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal);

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
            return;
        }
        if (CudaFunctionsMetadata.IsBuiltInConversion(method))
        {
            context.RecordFunctionsTypeHeaders(method.ContainingType);
            context.RecordFunctionsTypeHeaders(method.ReturnType);
            return;
        }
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
                $"Use Cuda.{method.Name} if CUDA's rounding is intended");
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
        if (!IsListType(method.ContainingType))
            return;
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
        var model = context.Compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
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
            var model = context.Compilation.GetSemanticModel(initExpr.SyntaxTree, ignoreAccessibility: true);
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
        if (CudaFunctionsMetadata.TryGetBuiltInPropertyName(property, out var propName))
        {
            context.RecordFunctionsTypeHeaders(property.ContainingType);
            context.RecordFunctionsTypeHeaders(property.Type);
            context.RecordFunctionsHeadersForTypeName(propName);
            return;
        }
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
            var model = context.Compilation.GetSemanticModel(expr.SyntaxTree, ignoreAccessibility: true);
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
            CollectMethodWrittenParams(method);
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
            CollectMethodWrittenParams(context.EmittedSpecializations[i]);

        var changed = true;
        while (changed)
        {
            changed = false;
            foreach (var method in context.Methods.Values)
            {
                if (PropagateFromMethodCalls(method, context))
                    changed = true;
            }
        }

        foreach (var method in context.Methods.Values)
            ApplyWrittenParameterKinds(method);
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
            ApplyWrittenParameterKinds(context.EmittedSpecializations[i]);
    }

    private static void CollectMethodWrittenParams(MarkedMethodPlan method)
    {
        if (method.IsEntryPoint && method.ReturnKind == MarkedReturnKind.Sequence)
            method.UsesError = true;
        for (var i = 0; i < method.Parameters.Length; i++)
        {
            if (method.Parameters[i].IsInterfaceSequence || method.Parameters[i].Kind == MarkedParamKind.LocalListRef)
                method.UsesError = true;
        }
        var body = (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression;
        if (body is null || method.Model.GetOperation(body) is not { } root)
            return;
        var written = CollectWrittenParameters(root);
        for (var i = 0; i < method.Parameters.Length; i++)
        {
            if (written.Contains(method.Parameters[i].Symbol))
                method.WrittenParamIndices.Add(i);
        }
    }

    private static bool PropagateFromMethodCalls(MarkedMethodPlan method, MarkedContext context)
    {
        var changed = false;
        var body = (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression;
        if (body is not null && method.Model.GetOperation(body) is { } root)
        {
            foreach (var invocation in root.DescendantsAndSelf().OfType<IInvocationOperation>())
            {
                if (!context.Methods.TryGetValue(invocation.TargetMethod, out var callee))
                    continue;
                if (PropagateCallArguments(method, invocation, callee, context))
                    changed = true;
            }
        }

        foreach (var calleeSymbol in method.Callees)
        {
            if (context.Methods.TryGetValue(calleeSymbol, out var callee) && PropagateCalleeFlags(method, callee))
                changed = true;
        }
        if (body is not null)
        {
            foreach (var inv in body.DescendantNodesAndSelf().OfType<InvocationExpressionSyntax>())
            {
                if (context.CallTargets.TryGetValue((method.Symbol, method.SpecializationKey, inv), out var spec) && PropagateCalleeFlags(method, spec))
                    changed = true;
            }
        }
        if (method.IsInstanceMember && method.OwnerClass is not null && (method.Symbol.IsVirtual || method.Symbol.IsAbstract || method.Symbol.IsOverride))
        {
            var classRoot = GetHierarchyRoot(method.OwnerClass);
            foreach (ref readonly var concrete in CollectionsMarshal.AsSpan(GetConcreteTypes(classRoot)))
            {
                var impl = FindOverrideOnType(concrete.Symbol, method.Symbol);
                if (impl is not null && context.Methods.TryGetValue(impl, out var implPlan) && PropagateCalleeFlags(method, implPlan))
                    changed = true;
            }
        }
        return changed;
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

    private static bool PropagateCallArguments(
        MarkedMethodPlan method,
        IInvocationOperation invocation,
        MarkedMethodPlan callee,
        MarkedContext context)
    {
        var changed = false;
        for (var i = 0; i < invocation.Arguments.Length; i++)
        {
            var paramIndex = invocation.Arguments[i].Parameter?.Ordinal ?? i;
            if (!callee.WrittenParamIndices.Contains(paramIndex))
                continue;
            var argValue = UnwrapConversions(invocation.Arguments[i].Value);
            if (argValue is IParameterReferenceOperation pr)
            {
                var callerIndex = method.Parameters.IndexOf(
                    method.Parameters.FirstOrDefault(p => SymbolEqualityComparer.Default.Equals(p.Symbol, pr.Parameter))!);
                if (callerIndex >= 0 && method.WrittenParamIndices.Add(callerIndex))
                    changed = true;
            }
            else if (argValue is IFieldReferenceOperation { Field.IsStatic: true } fr &&
                     context.Statics.TryGetValue(fr.Field, out var staticEntry) &&
                     staticEntry.Kind != MarkedStaticKind.WrittenParameter)
            {
                context.WrittenStatics.Add(fr.Field);
                context.Statics[fr.Field] = staticEntry with { Kind = MarkedStaticKind.WrittenParameter };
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

    private static HashSet<IParameterSymbol> CollectWrittenParameters(IOperation root)
    {
        var written = new HashSet<IParameterSymbol>(SymbolEqualityComparer.Default);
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
                case IInvocationOperation invocation
                    when invocation.TargetMethod.ContainingType?.SpecialType == SpecialType.System_Array &&
                         invocation.TargetMethod.Name is "Fill" or "Clear" &&
                         invocation.Arguments.Length >= 1:
                    MarkWrittenParam(invocation.Arguments[0].Value, written);
                    break;
                case IInvocationOperation invocation
                    when string.Equals(invocation.TargetMethod.ContainingType?.ToDisplayString(), "System.Threading.Interlocked", StringComparison.Ordinal) &&
                         invocation.TargetMethod.Name is "Increment" or "Decrement" or "Add" &&
                         invocation.Arguments.Length >= 1:
                    MarkWrittenParam(invocation.Arguments[0].Value, written);
                    break;
                case IInvocationOperation invocation
                    when (IsListType(invocation.TargetMethod.ContainingType) || IsCollectionInterface(invocation.TargetMethod.ContainingType, out _)) &&
                         invocation.TargetMethod.Name is "Add" or "Clear" &&
                         invocation.Instance is IParameterReferenceOperation listParam:
                    written.Add(listParam.Parameter);
                    break;
            }
        }
        return written;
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
        if (MarkedContext.IsExactMathMethod(method) || MarkedContext.IsExactMinMaxMethod(method))
            return true;
        if (method.ContainingType?.SpecialType is SpecialType.System_Double or SpecialType.System_Single)
        {
            return method.Name is "IsNaN" or "IsInfinity" or "IsFinite" or "IsPositiveInfinity" or
                "IsNegativeInfinity" or "IsNegative" or "IsNormal" or "IsSubnormal";
        }
        if (method.ContainingType?.SpecialType == SpecialType.System_Array)
            return method.Name is "Fill" or "Clear" or "GetLength";
        var typeName = method.ContainingType?.ToDisplayString();
        return typeName switch
        {
            "System.ArgumentNullException" =>
                string.Equals(method.Name, "ThrowIfNull", StringComparison.Ordinal),
            "System.ArgumentOutOfRangeException" =>
                method.Name is "ThrowIfNegative" or "ThrowIfNegativeOrZero" or "ThrowIfZero" or
                    "ThrowIfEqual" or "ThrowIfNotEqual" or "ThrowIfGreaterThan" or
                    "ThrowIfGreaterThanOrEqual" or "ThrowIfLessThan" or "ThrowIfLessThanOrEqual",
            "System.Threading.Interlocked" =>
                method.Name is "Increment" or "Decrement" or "Add",
            _ when IsNullableType(method.ContainingType) &&
                   string.Equals(method.Name, "GetValueOrDefault", StringComparison.Ordinal) => true,
            _ when IsListType(method.ContainingType) &&
                   method.Name is "Add" or "Clear" or "Contains" or "IndexOf" or "ToArray" => true,
            _ => false
        };
    }

    private static bool IsErrorThrowingIntrinsic(IMethodSymbol method)
    {
        if (method.ContainingType?.SpecialType == SpecialType.System_Array && method.Name is "Fill" or "Clear")
            return true;
        var typeName = method.ContainingType?.ToDisplayString();
        return typeName is "System.ArgumentNullException" or "System.ArgumentOutOfRangeException";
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
        if (type is INamedTypeSymbol { TypeArguments.Length: 1 } named)
        {
            var ns = named.ContainingNamespace?.ToDisplayString();
            if ((string.Equals(ns, "System", StringComparison.Ordinal) &&
                 named.Name is "Span" or "ReadOnlySpan") ||
                (string.Equals(ns, "System.Collections.Generic", StringComparison.Ordinal) &&
                 named.Name is "List" or "IReadOnlyList" or "IList" or "IEnumerable"))
            {
                elementType = named.TypeArguments[0];
                return true;
            }
        }
        elementType = null!;
        return false;
    }

    internal static bool IsNullableType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { OriginalDefinition.SpecialType: SpecialType.System_Nullable_T };

    private static bool HasAttribute(ISymbol symbol, INamedTypeSymbol attribute) =>
        symbol.GetAttributes().Any(item => SymbolEqualityComparer.Default.Equals(item.AttributeClass, attribute));
}
