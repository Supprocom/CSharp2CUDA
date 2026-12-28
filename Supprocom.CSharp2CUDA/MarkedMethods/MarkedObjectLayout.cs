using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class MarkedObjectLayout
{
    internal sealed record MarkedFieldSlot(string Name, ITypeSymbol Type, ISymbol Symbol, ExpressionSyntax? Initializer);

    internal sealed class MarkedClassPlan(INamedTypeSymbol symbol, bool isValueType)
    {
        public INamedTypeSymbol Symbol { get; } = symbol;
        public string CudaName { get; set; } = symbol.Name;
        public bool IsValueType { get; } = isValueType;
        public bool IsRecord { get; } = symbol.IsRecord;
        public bool IsAbstract { get; } = symbol.IsAbstract;
        public bool IsPolymorphic { get; set; }
        public bool NeedsHeap { get; set; }
        public int TypeTag { get; set; }
        public MarkedClassPlan? BasePlan { get; set; }
        public List<MarkedClassPlan> DerivedPlans { get; } = [];
        public List<MarkedFieldSlot> DeclaredFields { get; } = [];
        public List<MarkedFieldSlot> AllFields { get; } = [];
    }

    internal sealed class MarkedConstructorPlan(
        IMethodSymbol symbol,
        ConstructorDeclarationSyntax syntax,
        SemanticModel model,
        MarkedClassPlan owner)
    {
        public IMethodSymbol Symbol { get; } = symbol;
        public ConstructorDeclarationSyntax Syntax { get; } = syntax;
        public SemanticModel Model { get; } = model;
        public MarkedClassPlan Owner { get; } = owner;
        public string CudaName { get; set; } = $"{owner.CudaName}_ctor";
        public bool UsesMemoryArena { get; set; }
        public bool UsesError { get; set; }
    }

    internal sealed class MarkedPropertyPlan(
        IPropertySymbol symbol,
        PropertyDeclarationSyntax syntax,
        SemanticModel model,
        MarkedClassPlan owner)
    {
        public IPropertySymbol Symbol { get; } = symbol;
        public PropertyDeclarationSyntax Syntax { get; } = syntax;
        public SemanticModel Model { get; } = model;
        public MarkedClassPlan Owner { get; } = owner;
        public string? GetterName { get; set; }
        public string? SetterName { get; set; }
        public bool UsesMemoryArena { get; set; }
        public bool UsesError { get; set; }
    }

    public static bool IsSystemNamespace(INamespaceSymbol? ns)
    {
        var text = ns?.ToDisplayString();
        return string.Equals(text, "System", StringComparison.Ordinal) ||
               (text?.StartsWith("System.", StringComparison.Ordinal) ?? false);
    }

    public static bool IsCollectionInterface(ITypeSymbol? type, out ITypeSymbol elementType)
    {
        if (type is INamedTypeSymbol { TypeArguments.Length: 1 } named &&
            string.Equals(named.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal) &&
            named.Name is "IReadOnlyList" or "IList" or "IEnumerable")
        {
            elementType = named.TypeArguments[0];
            return true;
        }
        elementType = null!;
        return false;
    }

    public static bool IsUserClassOrRecord(ITypeSymbol? type)
    {
        if (type is not INamedTypeSymbol { TypeKind: TypeKind.Class, SpecialType: SpecialType.None } named)
            return false;
        return !IsSystemNamespace(named.ContainingNamespace) && !CudaMarkedMethodTranspiler.IsListType(named);
    }

    public static bool IsUserStructOrRecordStruct(ITypeSymbol? type)
    {
        if (type is not INamedTypeSymbol { TypeKind: TypeKind.Struct, SpecialType: SpecialType.None } named)
            return false;
        return !named.IsTupleType && !CudaMarkedMethodTranspiler.IsNullableType(named) &&
               !IsSystemNamespace(named.ContainingNamespace);
    }

    public static bool IsUserObjectType(ITypeSymbol? type) =>
        IsUserClassOrRecord(type) || IsUserStructOrRecordStruct(type);

    public static bool IsHeapClass(ITypeSymbol? type, MarkedContext context) =>
        type is INamedTypeSymbol named &&
        context.ClassPlans.TryGetValue(named, out var plan) &&
        plan.NeedsHeap;

    public static MarkedClassPlan? RegisterUserType(ITypeSymbol? type, MarkedContext context)
    {
        if (type is null)
            return null;
        if (CudaMarkedMethodTranspiler.IsNullableType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } nul)
            return RegisterUserType(nul.TypeArguments[0], context);
        if (type is IArrayTypeSymbol arr)
            return RegisterUserType(arr.ElementType, context);
        if (type is INamedTypeSymbol { IsTupleType: true } tuple)
        {
            for (var i = 0; i < tuple.TupleElements.Length; i++)
                RegisterUserType(tuple.TupleElements[i].Type, context);
            return null;
        }
        if (CudaMarkedMethodTranspiler.IsListType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } list)
            return RegisterUserType(list.TypeArguments[0], context);
        if (!IsUserObjectType(type) || type is not INamedTypeSymbol named)
            return null;
        if (context.ClassPlans.TryGetValue(named, out var existing))
            return existing;

        ValidateSupportedClassFeatures(named, context);
        var plan = new MarkedClassPlan(named, named.TypeKind == TypeKind.Struct);
        context.ClassPlans[named] = plan;
        context.ClassList.Add(plan);
        if (IsUserClassOrRecord(named.BaseType))
            plan.BasePlan = RegisterUserType(named.BaseType, context);
        CollectDeclaredFields(plan, context);
        return plan;
    }

    private static void ValidateSupportedClassFeatures(INamedTypeSymbol type, MarkedContext context)
    {
        foreach (var member in type.GetMembers())
        {
            if (member is IMethodSymbol { MethodKind: MethodKind.Destructor } dtor)
            {
                ReportUnsupportedClass(dtor, type, "finalizers are not supported in CUDA", "Remove the finalizer", context);
            }
            else if (member is IFieldSymbol { Type.TypeKind: TypeKind.Dynamic } dynField)
            {
                ReportUnsupportedClass(dynField, type, "dynamic fields are not supported in CUDA", "Use a concrete type", context);
            }
        }
    }

    private static void ReportUnsupportedClass(ISymbol member, INamedTypeSymbol owner, string reason, string fix, MarkedContext context)
    {
        var loc = member.Locations.Length > 0 ? member.Locations[0] : owner.Locations.Length > 0 ? owner.Locations[0] : Location.None;
        context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.NoTranslation, loc, $"{owner.Name}.{member.Name}", reason, fix));
    }

    private static void CollectDeclaredFields(MarkedClassPlan plan, MarkedContext context)
    {
        foreach (var member in plan.Symbol.GetMembers())
        {
            if (member is not IFieldSymbol { IsStatic: false } field)
                continue;
            if (field.AssociatedSymbol is IPropertySymbol prop)
            {
                if (string.Equals(prop.Name, "EqualityContract", StringComparison.Ordinal))
                    continue;
                var propInit = GetPropertyInitializer(prop);
                plan.DeclaredFields.Add(new MarkedFieldSlot(prop.Name, prop.Type, prop, propInit));
                RegisterUserType(prop.Type, context);
            }
            else if (!field.IsImplicitlyDeclared)
            {
                var fieldInit = GetFieldInitializer(field);
                plan.DeclaredFields.Add(new MarkedFieldSlot(field.Name, field.Type, field, fieldInit));
                RegisterUserType(field.Type, context);
            }
        }
    }

    private static ExpressionSyntax? GetFieldInitializer(IFieldSymbol field) =>
        field.DeclaringSyntaxReferences.Length > 0 &&
        field.DeclaringSyntaxReferences[0].GetSyntax() is VariableDeclaratorSyntax v
            ? v.Initializer?.Value
            : null;

    private static ExpressionSyntax? GetPropertyInitializer(IPropertySymbol prop) =>
        prop.DeclaringSyntaxReferences.Length > 0 &&
        prop.DeclaringSyntaxReferences[0].GetSyntax() is PropertyDeclarationSyntax p
            ? p.Initializer?.Value
            : null;

    public static void AnalyzeClasses(MarkedContext context, Queue<MarkedMethodPlan> queue)
    {
        LinkHierarchies(context);
        MarkPolymorphicClasses(context);
        BuildFlattenedFields(context);
        ComputeHeapEscapeFixpoint(context);
        DiscoverConcreteOverrides(context, queue);
        AssignTypeTags(context);
    }

    private static void LinkHierarchies(MarkedContext context)
    {
        foreach (ref readonly var plan in CollectionsMarshal.AsSpan(context.ClassList))
            plan.DerivedPlans.Clear();
        foreach (ref readonly var plan in CollectionsMarshal.AsSpan(context.ClassList))
        {
            if (plan.BasePlan is { } parent)
                parent.DerivedPlans.Add(plan);
        }
    }

    private static void MarkPolymorphicClasses(MarkedContext context)
    {
        foreach (ref readonly var plan in CollectionsMarshal.AsSpan(context.ClassList))
        {
            if (plan.IsValueType)
                continue;
            if (plan.BasePlan is not null || plan.DerivedPlans.Count > 0 || plan.IsAbstract || HasVirtualMember(plan.Symbol))
                plan.IsPolymorphic = true;
        }
        var changed = true;
        while (changed)
        {
            changed = false;
            foreach (ref readonly var plan in CollectionsMarshal.AsSpan(context.ClassList))
            {
                if (!plan.IsPolymorphic)
                    continue;
                if (plan.BasePlan is { IsPolymorphic: false } bp)
                {
                    bp.IsPolymorphic = true;
                    changed = true;
                }
                foreach (ref readonly var dp in CollectionsMarshal.AsSpan(plan.DerivedPlans))
                {
                    if (!dp.IsPolymorphic)
                    {
                        dp.IsPolymorphic = true;
                        changed = true;
                    }
                }
            }
        }
    }

    private static bool HasVirtualMember(INamedTypeSymbol symbol)
    {
        foreach (var m in symbol.GetMembers())
        {
            if (m.IsVirtual || m.IsAbstract || m.IsOverride)
                return true;
        }
        return false;
    }

    private static void BuildFlattenedFields(MarkedContext context)
    {
        foreach (ref readonly var plan in CollectionsMarshal.AsSpan(context.ClassList))
        {
            plan.AllFields.Clear();
            var chain = new List<MarkedClassPlan>();
            for (var cur = plan; cur is not null; cur = cur.BasePlan)
                chain.Add(cur);
            for (var i = chain.Count - 1; i >= 0; i--)
                plan.AllFields.AddRange(chain[i].DeclaredFields);
        }
    }

    private static void ComputeHeapEscapeFixpoint(MarkedContext context)
    {
        MarkDirectHeapReasons(context);
        var changed = true;
        while (changed)
        {
            changed = false;
            foreach (ref readonly var plan in CollectionsMarshal.AsSpan(context.ClassList))
            {
                if (plan.IsValueType || !plan.NeedsHeap)
                    continue;
                if (plan.BasePlan is { NeedsHeap: false } bp)
                {
                    bp.NeedsHeap = true;
                    changed = true;
                }
                foreach (ref readonly var dp in CollectionsMarshal.AsSpan(plan.DerivedPlans))
                {
                    if (!dp.NeedsHeap)
                    {
                        dp.NeedsHeap = true;
                        changed = true;
                    }
                }
                foreach (ref readonly var field in CollectionsMarshal.AsSpan(plan.DeclaredFields))
                {
                    if (MarkReferencedClassHeap(field.Type, context))
                        changed = true;
                }
            }
        }
    }

    private static void MarkDirectHeapReasons(MarkedContext context)
    {
        foreach (ref readonly var plan in CollectionsMarshal.AsSpan(context.ClassList))
        {
            if (plan.IsValueType)
                continue;
            if (plan.IsPolymorphic || IsSelfReferential(plan, context))
                plan.NeedsHeap = true;
            foreach (ref readonly var field in CollectionsMarshal.AsSpan(plan.DeclaredFields))
            {
                MarkTypeHeap(field.Type, context);
                MarkContainerElementHeap(field.Type, context);
            }
        }
        foreach (ref readonly var st in CollectionsMarshal.AsSpan(context.Structs))
        {
            foreach (var field in st.GetMembers().OfType<IFieldSymbol>().Where(static f => !f.IsStatic))
            {
                MarkTypeHeap(field.Type, context);
                MarkContainerElementHeap(field.Type, context);
            }
        }
        foreach (var method in context.Methods.Values)
            MarkMethodHeapEscapes(method.Symbol, (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression, method.Model, context);
        foreach (var ctor in context.ConstructorPlans.Values)
            MarkMethodHeapEscapes(ctor.Symbol, ctor.Syntax.Body ?? (SyntaxNode?)ctor.Syntax.ExpressionBody?.Expression, ctor.Model, context);
        foreach (var prop in context.PropertyPlans.Values)
            MarkMethodHeapEscapes(null, prop.Syntax, prop.Model, context);
    }

    private static void MarkMethodHeapEscapes(IMethodSymbol? symbol, SyntaxNode? root, SemanticModel model, MarkedContext context)
    {
        if (symbol is not null)
        {
            MarkTypeHeap(symbol.ReturnType, context);
            for (var i = 0; i < symbol.Parameters.Length; i++)
            {
                MarkTypeHeap(symbol.Parameters[i].Type, context);
                MarkContainerElementHeap(symbol.Parameters[i].Type, context);
            }
        }
        if (root is null)
            return;
        foreach (var node in root.DescendantNodesAndSelf())
            MarkNodeHeapEscape(node, model, context);
    }

    private static void MarkNodeHeapEscape(SyntaxNode node, SemanticModel model, MarkedContext context)
    {
        switch (node)
        {
            case AssignmentExpressionSyntax assign:
                if (assign.Right.IsKind(SyntaxKind.NullLiteralExpression) ||
                    assign.Right is not BaseObjectCreationExpressionSyntax)
                {
                    MarkTypeHeap(model.GetTypeInfo(assign.Left).Type, context);
                    MarkTypeHeap(model.GetTypeInfo(assign.Right).Type, context);
                }
                else if (assign.Left is MemberAccessExpressionSyntax or ElementAccessExpressionSyntax)
                {
                    MarkTypeHeap(model.GetTypeInfo(assign.Right).Type, context);
                }
                break;
            case VariableDeclaratorSyntax v:
                var vt = model.GetDeclaredSymbol(v) is ILocalSymbol l ? l.Type : null;
                MarkContainerElementHeap(vt, context);
                if (v.Initializer?.Value is { } initVal && initVal is not BaseObjectCreationExpressionSyntax)
                    MarkTypeHeap(vt, context);
                break;
            case ArgumentSyntax arg:
                MarkTypeHeap(model.GetTypeInfo(arg.Expression).Type, context);
                break;
            case BinaryExpressionSyntax bin
                when bin.Left.IsKind(SyntaxKind.NullLiteralExpression) || bin.Right.IsKind(SyntaxKind.NullLiteralExpression):
                MarkTypeHeap(model.GetTypeInfo(bin.Left.IsKind(SyntaxKind.NullLiteralExpression) ? bin.Right : bin.Left).Type, context);
                break;
            case IsPatternExpressionSyntax ip:
                MarkTypeHeap(model.GetTypeInfo(ip.Expression).Type, context);
                break;
            case WithExpressionSyntax we:
                MarkTypeHeap(model.GetTypeInfo(we).Type, context);
                break;
        }
    }

    private static void MarkContainerElementHeap(ITypeSymbol? type, MarkedContext context)
    {
        if (type is IArrayTypeSymbol arr)
            MarkTypeHeap(arr.ElementType, context);
        else if (CudaMarkedMethodTranspiler.IsListType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } list)
            MarkTypeHeap(list.TypeArguments[0], context);
        else if (CudaMarkedMethodTranspiler.IsNullableType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } nul)
            MarkTypeHeap(nul.TypeArguments[0], context);
    }

    private static void MarkTypeHeap(ITypeSymbol? type, MarkedContext context)
    {
        if (type is INamedTypeSymbol named && context.ClassPlans.TryGetValue(named, out var plan) && !plan.IsValueType)
            plan.NeedsHeap = true;
    }

    private static bool MarkReferencedClassHeap(ITypeSymbol type, MarkedContext context)
    {
        if (type is INamedTypeSymbol named && context.ClassPlans.TryGetValue(named, out var plan) && !plan.IsValueType && !plan.NeedsHeap)
        {
            plan.NeedsHeap = true;
            return true;
        }
        return false;
    }

    private static bool IsSelfReferential(MarkedClassPlan start, MarkedContext context)
    {
        var visited = new HashSet<INamedTypeSymbol>(SymbolEqualityComparer.Default);
        var stack = new Stack<MarkedClassPlan>();
        stack.Push(start);
        while (stack.Count > 0)
        {
            var cur = stack.Pop();
            foreach (ref readonly var field in CollectionsMarshal.AsSpan(cur.DeclaredFields))
            {
                var ft = UnwrapElementType(field.Type);
                if (SymbolEqualityComparer.Default.Equals(ft, start.Symbol))
                    return true;
                if (ft is INamedTypeSymbol n && context.ClassPlans.TryGetValue(n, out var next) && visited.Add(n))
                    stack.Push(next);
            }
        }
        return false;
    }

    private static ITypeSymbol? UnwrapElementType(ITypeSymbol type)
    {
        if (type is IArrayTypeSymbol arr)
            return UnwrapElementType(arr.ElementType);
        if (CudaMarkedMethodTranspiler.IsListType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } list)
            return UnwrapElementType(list.TypeArguments[0]);
        if (CudaMarkedMethodTranspiler.IsNullableType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } nul)
            return UnwrapElementType(nul.TypeArguments[0]);
        return type;
    }

    private static void DiscoverConcreteOverrides(MarkedContext context, Queue<MarkedMethodPlan> queue)
    {
        var methods = context.Methods.Values.Where(static m => m.IsInstanceMember && (m.Symbol.IsVirtual || m.Symbol.IsAbstract || m.Symbol.IsOverride)).ToList();
        foreach (ref readonly var method in CollectionsMarshal.AsSpan(methods))
            DiscoverMethodOverrides(method, context, queue);
        var props = context.PropertyPlans.Values.Where(static p => p.Symbol.IsVirtual || p.Symbol.IsAbstract || p.Symbol.IsOverride).ToList();
        foreach (ref readonly var prop in CollectionsMarshal.AsSpan(props))
            DiscoverPropertyOverrides(prop, context);
    }

    private static void DiscoverMethodOverrides(MarkedMethodPlan method, MarkedContext context, Queue<MarkedMethodPlan> queue)
    {
        var root = GetHierarchyRoot(method.OwnerClass!);
        foreach (ref readonly var concrete in CollectionsMarshal.AsSpan(GetConcreteTypes(root)))
        {
            var impl = FindOverrideOnType(concrete.Symbol, method.Symbol);
            if (impl is null || context.Methods.ContainsKey(impl))
                continue;
            if (impl.DeclaringSyntaxReferences.Length > 0 &&
                impl.DeclaringSyntaxReferences[0].GetSyntax() is MethodDeclarationSyntax syntax &&
                context.Compilation.ContainsSyntaxTree(syntax.SyntaxTree))
            {
                var model = context.Compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
                var plan = CudaMarkedMethodTranspiler.CreateInstanceMethodPlan(impl, syntax, model, concrete, context);
                context.Methods[impl] = plan;
                queue.Enqueue(plan);
            }
        }
    }

    private static void DiscoverPropertyOverrides(MarkedPropertyPlan prop, MarkedContext context)
    {
        var root = GetHierarchyRoot(prop.Owner);
        foreach (ref readonly var concrete in CollectionsMarshal.AsSpan(GetConcreteTypes(root)))
        {
            var over = FindPropertyOverrideOnType(concrete.Symbol, prop.Symbol);
            if (over is null || context.PropertyPlans.ContainsKey(over))
                continue;
            if (over.DeclaringSyntaxReferences.Length > 0 &&
                over.DeclaringSyntaxReferences[0].GetSyntax() is PropertyDeclarationSyntax syntax &&
                context.Compilation.ContainsSyntaxTree(syntax.SyntaxTree))
            {
                var model = context.Compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
                context.PropertyPlans[over] = new MarkedPropertyPlan(over, syntax, model, concrete);
            }
        }
    }

    public static IPropertySymbol? FindPropertyOverrideOnType(INamedTypeSymbol type, IPropertySymbol baseProp)
    {
        var target = GetVirtualRootProperty(baseProp);
        for (var cur = type; cur is not null && IsUserClassOrRecord(cur); cur = cur.BaseType)
        {
            foreach (var member in cur.GetMembers(target.Name))
            {
                if (member is IPropertySymbol p && !p.IsAbstract &&
                    (SymbolEqualityComparer.Default.Equals(p, target) ||
                     SymbolEqualityComparer.Default.Equals(GetVirtualRootProperty(p), target)))
                {
                    return p;
                }
            }
        }
        return null;
    }

    public static IPropertySymbol GetVirtualRootProperty(IPropertySymbol prop)
    {
        var cur = prop;
        while (cur.OverriddenProperty is not null)
            cur = cur.OverriddenProperty;
        return cur;
    }

    public static MarkedClassPlan GetHierarchyRoot(MarkedClassPlan plan)
    {
        var cur = plan;
        while (cur.BasePlan is not null)
            cur = cur.BasePlan;
        return cur;
    }

    public static List<MarkedClassPlan> GetConcreteTypes(MarkedClassPlan root)
    {
        var list = new List<MarkedClassPlan>();
        var stack = new Stack<MarkedClassPlan>();
        stack.Push(root);
        while (stack.Count > 0)
        {
            var cur = stack.Pop();
            if (!cur.IsAbstract)
                list.Add(cur);
            foreach (ref readonly var d in CollectionsMarshal.AsSpan(cur.DerivedPlans))
                stack.Push(d);
        }
        list.Sort(static (a, b) => string.Compare(a.Symbol.ToDisplayString(), b.Symbol.ToDisplayString(), StringComparison.Ordinal));
        return list;
    }

    public static IMethodSymbol? FindOverrideOnType(INamedTypeSymbol type, IMethodSymbol virtualMethod)
    {
        var target = GetVirtualRootMethod(virtualMethod);
        for (var cur = type; cur is not null && IsUserClassOrRecord(cur); cur = cur.BaseType)
        {
            foreach (var member in cur.GetMembers(target.Name))
            {
                if (member is IMethodSymbol m && !m.IsAbstract &&
                    (SymbolEqualityComparer.Default.Equals(m, target) || SymbolEqualityComparer.Default.Equals(GetVirtualRootMethod(m), target)))
                {
                    return m;
                }
            }
        }
        return null;
    }

    public static IMethodSymbol GetVirtualRootMethod(IMethodSymbol method)
    {
        var cur = method;
        while (cur.OverriddenMethod is not null)
            cur = cur.OverriddenMethod;
        return cur;
    }

    private static void AssignTypeTags(MarkedContext context)
    {
        var roots = context.ClassList.Where(static c => c.IsPolymorphic && c.BasePlan is null).ToList();
        foreach (ref readonly var root in CollectionsMarshal.AsSpan(roots))
        {
            var concretes = GetConcreteTypes(root);
            for (var i = 0; i < concretes.Count; i++)
                concretes[i].TypeTag = i + 1;
        }
    }

    public static void SpecializeCollectionHelpers(MarkedContext context)
    {
        var templates = context.Methods.Values
            .Where(static m => !m.IsEntryPoint && !m.IsInstanceMember && HasSpecializableSequenceParam(m.Symbol))
            .ToList();
        if (templates.Count == 0)
            return;

        var usedNames = new HashSet<string>(
            context.Methods.Values.Select(static m => m.EmittedName), StringComparer.Ordinal);
        var hasUnspecializedCaller = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        var hasSpecializedClone = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        var scannedSpecializations = 0;
        var changed = true;
        while (changed)
        {
            changed = false;
            foreach (ref readonly var caller in CollectionsMarshal.AsSpan(context.Methods.Values.ToList()))
            {
                if (caller.IsUnspecializedTemplate)
                    continue;
                var body = (SyntaxNode?)caller.Syntax.Body ?? caller.Syntax.ExpressionBody?.Expression;
                if (body is not null && SpecializeCallsInBody(caller, body, caller.Model, templates, usedNames, hasUnspecializedCaller, hasSpecializedClone, context))
                    changed = true;
            }
            while (scannedSpecializations < context.EmittedSpecializations.Count)
            {
                var spec = context.EmittedSpecializations[scannedSpecializations++];
                var body = (SyntaxNode?)spec.Syntax.Body ?? spec.Syntax.ExpressionBody?.Expression;
                if (body is not null && SpecializeCallsInBody(spec, body, spec.Model, templates, usedNames, hasUnspecializedCaller, hasSpecializedClone, context))
                    changed = true;
            }
            ScanCtorAndPropSpecializations(templates, usedNames, hasUnspecializedCaller, hasSpecializedClone, context);
        }
        foreach (ref readonly var template in CollectionsMarshal.AsSpan(templates))
            template.IsUnspecializedTemplate = hasSpecializedClone.Contains(template.Symbol) && !hasUnspecializedCaller.Contains(template.Symbol);
    }

    private static void ScanCtorAndPropSpecializations(
        List<MarkedMethodPlan> templates,
        HashSet<string> usedNames,
        HashSet<IMethodSymbol> hasUnspecializedCaller,
        HashSet<IMethodSymbol> hasSpecializedClone,
        MarkedContext context)
    {
        foreach (var ctor in context.ConstructorPlans.Values)
        {
            var body = (SyntaxNode?)ctor.Syntax.Body ?? ctor.Syntax.ExpressionBody?.Expression;
            if (body is null)
                continue;
            var synthetic = CreateOwnerDummy(ctor.Symbol, ctor.Model, ctor.Owner);
            SpecializeCallsInBody(synthetic, body, ctor.Model, templates, usedNames, hasUnspecializedCaller, hasSpecializedClone, context);
        }
        foreach (var prop in context.PropertyPlans.Values)
            ScanPropSpecializations(prop, templates, usedNames, hasUnspecializedCaller, hasSpecializedClone, context);
    }

    private static void ScanPropSpecializations(
        MarkedPropertyPlan prop,
        List<MarkedMethodPlan> templates,
        HashSet<string> usedNames,
        HashSet<IMethodSymbol> hasUnspecializedCaller,
        HashSet<IMethodSymbol> hasSpecializedClone,
        MarkedContext context)
    {
        if (prop.Syntax.ExpressionBody?.Expression is { } exprBody && prop.Symbol.GetMethod is { } exprGetter)
        {
            SpecializeCallsInBody(CreateOwnerDummy(exprGetter, prop.Model, prop.Owner), exprBody, prop.Model, templates, usedNames, hasUnspecializedCaller, hasSpecializedClone, context);
            return;
        }
        if (prop.Syntax.AccessorList is not { } accessors)
            return;
        for (var i = 0; i < accessors.Accessors.Count; i++)
        {
            var accessor = accessors.Accessors[i];
            var sym = accessor.Kind() switch
            {
                SyntaxKind.GetAccessorDeclaration => prop.Symbol.GetMethod,
                SyntaxKind.SetAccessorDeclaration or SyntaxKind.InitAccessorDeclaration => prop.Symbol.SetMethod,
                _ => null
            };
            if (sym is not null)
                SpecializeCallsInBody(CreateOwnerDummy(sym, prop.Model, prop.Owner), accessor, prop.Model, templates, usedNames, hasUnspecializedCaller, hasSpecializedClone, context);
        }
    }

    private static MarkedMethodPlan CreateOwnerDummy(IMethodSymbol sym, SemanticModel model, MarkedClassPlan owner) =>
        new(sym, SyntaxFactory.MethodDeclaration(SyntaxFactory.PredefinedType(SyntaxFactory.Token(SyntaxKind.VoidKeyword)), sym.Name), model, sym.Name, false, [], MarkedReturnKind.Void, null, [])
        {
            IsInstanceMember = true,
            OwnerClass = owner
        };

    private static bool HasSpecializableSequenceParam(IMethodSymbol method)
    {
        for (var i = 0; i < method.Parameters.Length; i++)
        {
            var pt = method.Parameters[i].Type;
            if (IsCollectionInterface(pt, out _) || CudaMarkedMethodTranspiler.IsListType(pt))
                return true;
        }
        return false;
    }

    private static bool SpecializeCallsInBody(
        MarkedMethodPlan caller,
        SyntaxNode body,
        SemanticModel model,
        List<MarkedMethodPlan> templates,
        HashSet<string> usedNames,
        HashSet<IMethodSymbol> hasUnspecializedCaller,
        HashSet<IMethodSymbol> hasSpecializedClone,
        MarkedContext context)
    {
        var added = false;
        foreach (var inv in body.DescendantNodesAndSelf().OfType<InvocationExpressionSyntax>())
        {
            if (model.GetSymbolInfo(inv).Symbol is not IMethodSymbol targetSym)
                continue;
            var template = templates.Find(t => SymbolEqualityComparer.Default.Equals(t.Symbol, targetSym));
            if (template is null)
                continue;
            var (key, kinds, needsSpecialize) = BuildSpecializationKey(inv, caller, model, template);
            if (!needsSpecialize && !HasCollectionInterfaceOnly(template.Symbol))
            {
                hasUnspecializedCaller.Add(template.Symbol);
                continue;
            }
            var mapKey = (template.Symbol, key);
            if (!context.SpecializedMethods.TryGetValue(mapKey, out var specialized))
            {
                specialized = CloneSpecializedMethod(template, key, kinds, usedNames);
                context.SpecializedMethods[mapKey] = specialized;
                context.EmittedSpecializations.Add(specialized);
                added = true;
            }
            hasSpecializedClone.Add(template.Symbol);
            context.CallTargets[(caller.Symbol, caller.SpecializationKey, inv)] = specialized;
        }
        return added;
    }

    private static bool HasCollectionInterfaceOnly(IMethodSymbol method)
    {
        for (var i = 0; i < method.Parameters.Length; i++)
        {
            if (IsCollectionInterface(method.Parameters[i].Type, out _))
                return true;
        }
        return false;
    }

    private static (string Key, MarkedParamKind[] Kinds, bool NeedsSpecialize) BuildSpecializationKey(
        InvocationExpressionSyntax inv,
        MarkedMethodPlan caller,
        SemanticModel model,
        MarkedMethodPlan template)
    {
        var kinds = new MarkedParamKind[template.Parameters.Length];
        var tags = new string[template.Parameters.Length];
        var needsSpecialize = false;
        for (var i = 0; i < template.Parameters.Length; i++)
        {
            var p = template.Parameters[i];
            if (!IsCollectionInterface(p.Symbol.Type, out _) && !CudaMarkedMethodTranspiler.IsListType(p.Symbol.Type))
            {
                kinds[i] = p.Kind;
                tags[i] = "s";
                continue;
            }
            var argExpr = i < inv.ArgumentList.Arguments.Count ? inv.ArgumentList.Arguments[i].Expression : null;
            var argSym = argExpr is null ? null : model.GetSymbolInfo(argExpr).Symbol;
            if ((argSym is ILocalSymbol local && CudaMarkedMethodTranspiler.IsListType(local.Type)) ||
                (argSym is IParameterSymbol ps && IsCallerParamKind(caller, ps, MarkedParamKind.LocalListRef)))
            {
                kinds[i] = MarkedParamKind.LocalListRef;
                tags[i] = "list";
                needsSpecialize = true;
            }
            else if (argSym is IParameterSymbol ps2 && IsCallerParamKind(caller, ps2, MarkedParamKind.WritableList))
            {
                kinds[i] = MarkedParamKind.WritableList;
                tags[i] = "wlist";
                needsSpecialize |= HasCollectionInterfaceOnly(template.Symbol);
            }
            else
            {
                kinds[i] = MarkedParamKind.ReadOnlySequence;
                tags[i] = "ro";
            }
        }
        return (string.Join("_", tags), kinds, needsSpecialize);
    }

    private static bool IsCallerParamKind(MarkedMethodPlan caller, IParameterSymbol ps, MarkedParamKind kind)
    {
        for (var i = 0; i < caller.Parameters.Length; i++)
        {
            if (SymbolEqualityComparer.Default.Equals(caller.Parameters[i].Symbol, ps))
                return caller.Parameters[i].Kind == kind;
        }
        return false;
    }

    private static MarkedMethodPlan CloneSpecializedMethod(
        MarkedMethodPlan template,
        string key,
        MarkedParamKind[] kinds,
        HashSet<string> usedNames)
    {
        var paramBuilder = ImmutableArray.CreateBuilder<MarkedParam>(template.Parameters.Length);
        var usesListRef = false;
        for (var i = 0; i < template.Parameters.Length; i++)
        {
            var p = template.Parameters[i];
            if (kinds[i] == MarkedParamKind.LocalListRef)
                usesListRef = true;
            paramBuilder.Add(p with { Kind = kinds[i], IsInterfaceSequence = IsCollectionInterface(p.Symbol.Type, out _) });
        }
        var baseName = $"{template.EmittedName}_{key}";
        var emitted = baseName;
        var suffix = 2;
        while (!usedNames.Add(emitted))
            emitted = $"{baseName}_{suffix++}";
        var clone = new MarkedMethodPlan(
            template.Symbol, template.Syntax, template.Model, emitted, isEntryPoint: false,
            paramBuilder.MoveToImmutable(), template.ReturnKind, template.ReturnElementType,
            template.TupleFields)
        {
            SpecializationKey = key,
            UsesError = template.UsesError,
            UsesMemoryArena = template.UsesMemoryArena,
            UsesListHelper = template.UsesListHelper || usesListRef,
            UsesNullable = template.UsesNullable,
            WritesAnyStatic = template.WritesAnyStatic,
            ForceSingleThread = usesListRef
        };
        foreach (var loop in template.AnyOrderLoops)
            clone.AnyOrderLoops.Add(loop);
        foreach (var (loop, count) in template.UnrollPragmas)
            clone.UnrollPragmas[loop] = count;
        foreach (var dir in template.DirectiveStatements)
            clone.DirectiveStatements.Add(dir);
        foreach (var c in template.Callees)
            clone.Callees.Add(c);
        foreach (var s in template.UsedStaticSymbols)
            clone.UsedStaticSymbols.Add(s);
        return clone;
    }

    public static List<MarkedClassPlan> SortTypesForEmission(MarkedContext context)
    {
        var result = new List<MarkedClassPlan>(context.ClassList.Count);
        var state = new Dictionary<MarkedClassPlan, int>();
        foreach (ref readonly var plan in CollectionsMarshal.AsSpan(context.ClassList))
        {
            if (state.GetValueOrDefault(plan) == 0)
                VisitTypeForEmitOrder(plan, context, state, result);
        }
        return result;
    }

    private static void VisitTypeForEmitOrder(
        MarkedClassPlan plan,
        MarkedContext context,
        Dictionary<MarkedClassPlan, int> state,
        List<MarkedClassPlan> result)
    {
        state[plan] = 1;
        if (plan.BasePlan is { } bp && state.GetValueOrDefault(bp) == 0)
            VisitTypeForEmitOrder(bp, context, state, result);
        foreach (ref readonly var field in CollectionsMarshal.AsSpan(plan.DeclaredFields))
        {
            if (field.Type is INamedTypeSymbol fn &&
                context.ClassPlans.TryGetValue(fn, out var fp) &&
                !fp.NeedsHeap &&
                state.GetValueOrDefault(fp) == 0)
            {
                VisitTypeForEmitOrder(fp, context, state, result);
            }
        }
        state[plan] = 2;
        result.Add(plan);
    }
}
