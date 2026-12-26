using System.Collections.Immutable;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedObjectLayout;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal sealed partial class CudaMarkedMethodEmitter
{
    private void EmitAllUserTypes()
    {
        var ordered = SortTypesForEmission(context);
        if (ordered.Count == 0 && context.Structs.Count == 0)
            return;

        var emitted = new HashSet<INamedTypeSymbol>(SymbolEqualityComparer.Default);
        foreach (ref readonly var plan in CollectionsMarshal.AsSpan(ordered))
            builder.Append("struct ").Append(plan.CudaName).Append(';').Append(nl);
        foreach (ref readonly var s in CollectionsMarshal.AsSpan(context.Structs))
        {
            if (!context.ClassPlans.ContainsKey(s))
                builder.Append("struct ").Append(context.GetStructName(s)).Append(';').Append(nl);
        }
        builder.Append(nl);

        foreach (ref readonly var plan in CollectionsMarshal.AsSpan(ordered))
        {
            emitted.Add(plan.Symbol);
            EmitClassStruct(plan);
        }
        foreach (ref readonly var s in CollectionsMarshal.AsSpan(context.Structs))
        {
            if (emitted.Add(s))
                EmitPlainStruct(s);
        }
    }

    private void EmitClassStruct(MarkedClassPlan plan)
    {
        builder.Append("struct ").Append(plan.CudaName);
        if (plan.BasePlan is { } bp)
            builder.Append(" : ").Append(bp.CudaName);
        builder.Append(nl).Append('{').Append(nl);
        if (plan.IsPolymorphic && plan.BasePlan is null)
            builder.Append("    int type;").Append(nl);
        foreach (ref readonly var field in CollectionsMarshal.AsSpan(plan.DeclaredFields))
            builder.Append("    ").Append(FormatType(field.Type)).Append(' ').Append(field.Name).Append(';').Append(nl);
        builder.Append("};").Append(nl).Append(nl);
    }

    private void EmitPlainStruct(INamedTypeSymbol structure)
    {
        builder.Append("struct ").Append(context.GetStructName(structure)).Append(nl).Append('{').Append(nl);
        var members = structure.GetMembers();
        for (var i = 0; i < members.Length; i++)
        {
            if (members[i] is IFieldSymbol { IsStatic: false } field && field.AssociatedSymbol is null)
                builder.Append("    ").Append(FormatType(field.Type)).Append(' ').Append(field.Name).Append(';').Append(nl);
            else if (members[i] is IPropertySymbol { IsStatic: false, GetMethod: not null } prop && HasAutoBackingField(structure, prop))
                builder.Append("    ").Append(FormatType(prop.Type)).Append(' ').Append(prop.Name).Append(';').Append(nl);
        }
        builder.Append("};").Append(nl).Append(nl);
    }

    private static bool HasAutoBackingField(INamedTypeSymbol owner, IPropertySymbol prop)
    {
        var members = owner.GetMembers();
        for (var i = 0; i < members.Length; i++)
        {
            if (members[i] is IFieldSymbol f && SymbolEqualityComparer.Default.Equals(f.AssociatedSymbol, prop))
                return true;
        }
        return false;
    }

    private string BuildRecordEqualityHelpers()
    {
        if (context.RecordEqualityTypes.Count == 0)
            return string.Empty;
        var sb = new StringBuilder();
        var emitted = new HashSet<INamedTypeSymbol>(SymbolEqualityComparer.Default);
        var pending = new Queue<INamedTypeSymbol>(context.RecordEqualityTypes.OrderBy(static t => t.ToDisplayString(), StringComparer.Ordinal));
        while (pending.Count > 0)
        {
            var type = pending.Dequeue();
            if (!emitted.Add(type) || !context.ClassPlans.TryGetValue(type, out var plan))
                continue;
            var pType = plan.NeedsHeap ? $"{plan.CudaName}*" : plan.CudaName;
            var op = plan.NeedsHeap ? "->" : ".";
            sb.Append("static __device__ __forceinline__ bool csharp2cuda_eq_").Append(plan.CudaName)
                .Append('(').Append(pType).Append(" a, ").Append(pType).Append(" b)").Append(nl)
                .Append('{').Append(nl);
            if (plan.NeedsHeap)
            {
                sb.Append("    if (a == b) return true;").Append(nl);
                sb.Append("    if (a == nullptr || b == nullptr) return false;").Append(nl);
            }
            if (plan.IsPolymorphic)
                sb.Append("    if (a->type != b->type) return false;").Append(nl);
            EmitFieldEqualityChecks(sb, plan, op, pending);
            sb.Append("    return true;").Append(nl).Append('}').Append(nl).Append(nl);
        }
        return sb.ToString();
    }

    private void EmitFieldEqualityChecks(StringBuilder sb, MarkedClassPlan plan, string op, Queue<INamedTypeSymbol> pending)
    {
        foreach (ref readonly var field in CollectionsMarshal.AsSpan(plan.AllFields))
        {
            var cmp = BuildFieldEqualityExpr(field.Type, $"a{op}{field.Name}", $"b{op}{field.Name}", pending);
            sb.Append("    if (!(").Append(cmp).Append(")) return false;").Append(nl);
        }
    }

    private string BuildFieldEqualityExpr(ITypeSymbol type, string left, string right, Queue<INamedTypeSymbol> pending)
    {
        if (type.SpecialType == SpecialType.System_Double)
        {
            context.UsesFloatCompareHelpers = true;
            return $"csharp2cuda_f64_equals({left}, {right})";
        }
        if (type.SpecialType == SpecialType.System_Single)
        {
            context.UsesFloatCompareHelpers = true;
            return $"csharp2cuda_f32_equals({left}, {right})";
        }
        if (type is INamedTypeSymbol named && context.ClassPlans.TryGetValue(named, out var fp) && fp.IsRecord)
        {
            context.RecordEqualityTypes.Add(named);
            pending.Enqueue(named);
            return $"csharp2cuda_eq_{fp.CudaName}({left}, {right})";
        }
        return $"({left}) == ({right})";
    }

    private void EmitObjectMemberPrototypes()
    {
        foreach (var ctor in context.ConstructorPlans.Values)
            builder.Append("__device__ void ").Append(ctor.CudaName).Append('(').Append(FormatCtorParams(ctor)).Append(");").Append(nl);
        foreach (var prop in context.PropertyPlans.Values)
            EmitPropertyPrototypes(prop);
    }

    private void EmitPropertyPrototypes(MarkedPropertyPlan prop)
    {
        var selfType = $"{prop.Owner.CudaName}* c2c_this";
        var extra = FormatObjectExtraParams(prop.UsesMemoryArena, prop.UsesError, leadingComma: true);
        var valType = FormatType(prop.Symbol.Type);
        if (prop.GetterName is { } gn)
            builder.Append("__device__ ").Append(valType).Append(' ').Append(gn).Append('(').Append(selfType).Append(extra).Append(");").Append(nl);
        if (prop.SetterName is { } sn)
            builder.Append("__device__ void ").Append(sn).Append('(').Append(selfType).Append(", ").Append(valType).Append(" value").Append(extra).Append(");").Append(nl);
    }

    private string BuildObjectMemberDefinitions()
    {
        if (context.ConstructorPlans.Count == 0 && context.PropertyPlans.Count == 0)
            return string.Empty;
        var sb = new StringBuilder();
        foreach (var ctor in context.ConstructorPlans.Values)
            EmitConstructorDefinition(sb, ctor);
        foreach (var prop in context.PropertyPlans.Values)
            EmitPropertyDefinitions(sb, prop);
        return sb.ToString();
    }

    private string FormatCtorParams(MarkedConstructorPlan ctor)
    {
        var parts = new List<string> { $"{ctor.Owner.CudaName}* c2c_this" };
        for (var i = 0; i < ctor.Symbol.Parameters.Length; i++)
        {
            var p = ctor.Symbol.Parameters[i];
            parts.Add($"{FormatType(p.Type)} {p.Name}");
        }
        AppendObjectExtraParams(parts, ctor.UsesMemoryArena, ctor.UsesError);
        return string.Join(", ", parts);
    }

    private static string FormatObjectExtraParams(bool usesArena, bool usesError, bool leadingComma)
    {
        var parts = new List<string>();
        AppendObjectExtraParams(parts, usesArena, usesError);
        if (parts.Count == 0)
            return string.Empty;
        var text = string.Join(", ", parts);
        return leadingComma ? ", " + text : text;
    }

    private static void AppendObjectExtraParams(List<string> parts, bool usesArena, bool usesError)
    {
        if (usesArena)
        {
            parts.Add("char* memory");
            parts.Add("long long memory_length");
            parts.Add("unsigned long long* memory_used");
        }
        if (usesError)
            parts.Add("csharp2cuda_error* error");
    }

    private void EmitConstructorDefinition(StringBuilder target, MarkedConstructorPlan ctor)
    {
        var plan = CreateSyntheticMethodPlan(ctor.Symbol, ctor.Model, ctor.Owner, ctor.UsesMemoryArena, ctor.UsesError);
        var state = new EmitState(plan, new StringBuilder(), BuildReservedNames(plan));
        if (ctor.Syntax.Initializer is { } init)
            EmitConstructorChaining(ctor, init, state);
        else
            EmitDefaultFieldInitializers(ctor.Owner, ctor.Model, state);

        if (ctor.Syntax.Body is { } body)
            EmitStatements(body.Statements, state, "    ");
        else if (ctor.Syntax.ExpressionBody?.Expression is { } expr)
        {
            var pre = new List<string>();
            var text = LowerExpression(expr, state, pre);
            EmitPre(pre, state, "    ");
            if (!string.IsNullOrEmpty(text))
                state.Body.Append("    ").Append(text).Append(';').Append(nl);
        }
        target.Append("__device__ void ").Append(ctor.CudaName).Append('(').Append(FormatCtorParams(ctor)).Append(')').Append(nl)
            .Append('{').Append(nl).Append(state.Body).Append('}').Append(nl).Append(nl);
    }

    private void EmitConstructorChaining(MarkedConstructorPlan ctor, ConstructorInitializerSyntax init, EmitState state)
    {
        var pre = new List<string>();
        if (ctor.Model.GetSymbolInfo(init).Symbol is not IMethodSymbol targetCtor ||
            !context.ConstructorPlans.TryGetValue(targetCtor, out var targetPlan))
        {
            if (init.IsKind(SyntaxKind.BaseConstructorInitializer))
                EmitDefaultFieldInitializers(ctor.Owner, ctor.Model, state);
            return;
        }
        var args = new List<string> { targetPlan.Owner == ctor.Owner ? "c2c_this" : $"({targetPlan.Owner.CudaName}*)c2c_this" };
        for (var i = 0; i < init.ArgumentList.Arguments.Count; i++)
            args.Add(LowerExpression(init.ArgumentList.Arguments[i].Expression, state, pre));
        AppendObjectExtraArgs(args, targetPlan.UsesMemoryArena, targetPlan.UsesError, state);
        EmitPre(pre, state, "    ");
        state.Body.Append("    ").Append(targetPlan.CudaName).Append('(').Append(string.Join(", ", args)).Append(");").Append(nl);
        if (init.IsKind(SyntaxKind.BaseConstructorInitializer))
            EmitDefaultFieldInitializers(ctor.Owner, ctor.Model, state);
    }

    private void EmitDefaultFieldInitializers(MarkedClassPlan owner, SemanticModel fallbackModel, EmitState state)
    {
        foreach (ref readonly var field in CollectionsMarshal.AsSpan(owner.DeclaredFields))
        {
            if (field.Initializer is null)
                continue;
            var pre = new List<string>();
            var val = LowerExpression(field.Initializer, state, pre);
            EmitPre(pre, state, "    ");
            state.Body.Append("    c2c_this->").Append(field.Name).Append(" = ").Append(val).Append(';').Append(nl);
        }
        _ = fallbackModel;
    }

    private void EmitPropertyDefinitions(StringBuilder target, MarkedPropertyPlan prop)
    {
        var selfType = $"{prop.Owner.CudaName}* c2c_this";
        var extra = FormatObjectExtraParams(prop.UsesMemoryArena, prop.UsesError, leadingComma: true);
        var valType = FormatType(prop.Symbol.Type);
        if (prop.GetterName is { } gn)
        {
            var plan = CreateSyntheticMethodPlan(prop.Symbol.GetMethod!, prop.Model, prop.Owner, prop.UsesMemoryArena, prop.UsesError);
            var state = new EmitState(plan, new StringBuilder(), BuildReservedNames(plan));
            EmitPropertyGetterBody(prop, state);
            target.Append("__device__ ").Append(valType).Append(' ').Append(gn).Append('(').Append(selfType).Append(extra).Append(')').Append(nl)
                .Append('{').Append(nl).Append(state.Body).Append('}').Append(nl).Append(nl);
        }
        if (prop.SetterName is { } sn)
        {
            var plan = CreateSyntheticMethodPlan(prop.Symbol.SetMethod!, prop.Model, prop.Owner, prop.UsesMemoryArena, prop.UsesError);
            var state = new EmitState(plan, new StringBuilder(), BuildReservedNames(plan));
            EmitPropertySetterBody(prop, state);
            target.Append("__device__ void ").Append(sn).Append('(').Append(selfType).Append(", ").Append(valType).Append(" value").Append(extra).Append(')').Append(nl)
                .Append('{').Append(nl).Append(state.Body).Append('}').Append(nl).Append(nl);
        }
    }

    private void EmitPropertyGetterBody(MarkedPropertyPlan prop, EmitState state)
    {
        if (prop.Syntax.ExpressionBody?.Expression is { } expr)
        {
            var pre = new List<string>();
            var val = LowerExpression(expr, state, pre);
            EmitPre(pre, state, "    ");
            state.Body.Append("    return ").Append(val).Append(';').Append(nl);
            return;
        }
        var getter = FindAccessor(prop.Syntax.AccessorList, SyntaxKind.GetAccessorDeclaration);
        if (getter?.Body is { } body)
            EmitStatements(body.Statements, state, "    ");
        else if (getter?.ExpressionBody?.Expression is { } getExpr)
        {
            var pre = new List<string>();
            var val = LowerExpression(getExpr, state, pre);
            EmitPre(pre, state, "    ");
            state.Body.Append("    return ").Append(val).Append(';').Append(nl);
        }
    }

    private void EmitPropertySetterBody(MarkedPropertyPlan prop, EmitState state)
    {
        var setter = FindAccessor(prop.Syntax.AccessorList, SyntaxKind.SetAccessorDeclaration);
        if (setter?.Body is { } body)
            EmitStatements(body.Statements, state, "    ");
        else if (setter?.ExpressionBody?.Expression is { } setExpr)
        {
            var pre = new List<string>();
            var text = LowerExpression(setExpr, state, pre);
            EmitPre(pre, state, "    ");
            if (!string.IsNullOrEmpty(text))
                state.Body.Append("    ").Append(text).Append(';').Append(nl);
        }
    }

    private static AccessorDeclarationSyntax? FindAccessor(AccessorListSyntax? list, SyntaxKind kind)
    {
        if (list is null)
            return null;
        for (var i = 0; i < list.Accessors.Count; i++)
        {
            if (list.Accessors[i].IsKind(kind))
                return list.Accessors[i];
        }
        return null;
    }

    private static MarkedMethodPlan CreateSyntheticMethodPlan(
        IMethodSymbol sym,
        SemanticModel model,
        MarkedClassPlan owner,
        bool usesArena,
        bool usesError)
    {
        var syntax = SyntaxFactory.MethodDeclaration(SyntaxFactory.PredefinedType(SyntaxFactory.Token(SyntaxKind.VoidKeyword)), sym.Name);
        var (retKind, retElem, tupleFields) = CudaMarkedMethodTranspiler.ClassifyReturnType(sym.ReturnType);
        var paramBuilder = ImmutableArray.CreateBuilder<MarkedParam>(sym.Parameters.Length);
        for (var i = 0; i < sym.Parameters.Length; i++)
            paramBuilder.Add(CudaMarkedMethodTranspiler.CreateParam(sym.Parameters[i]));
        return new MarkedMethodPlan(sym, syntax, model, sym.Name, false, paramBuilder.MoveToImmutable(), retKind, retElem, tupleFields, ImmutableDictionary<string, CudaLoopOrder>.Empty)
        {
            IsInstanceMember = true,
            OwnerClass = owner,
            UsesMemoryArena = usesArena,
            UsesError = usesError
        };
    }

    private static void AppendObjectExtraArgs(List<string> args, bool usesArena, bool usesError, EmitState state)
    {
        if (usesArena)
        {
            args.Add("memory");
            args.Add("memory_length");
            args.Add(state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used");
        }
        if (usesError)
            args.Add("error");
    }

    private void EmitDynamicArray2DLocal(
        LocalDeclarationStatementSyntax localDecl,
        ILocalSymbol local,
        ArrayCreationExpressionSyntax dynArr,
        IArrayTypeSymbol dynArrType,
        EmitState state,
        string indent,
        List<string> pre)
    {
        var arrName = state.RegisterLocal(local);
        var rows = LowerExpression(dynArr.Type.RankSpecifiers[0].Sizes[0], state, pre);
        var cols = LowerExpression(dynArr.Type.RankSpecifiers[0].Sizes[1], state, pre);
        EmitPre(pre, state, indent);
        state.LocalArrays.Add(local);
        state.Method.UsesMemoryArena = true;
        state.Method.UsesError = true;
        context.UsesMemoryArena = true;
        var line = localDecl.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var ovCode = context.RegisterError("OverflowException", line, "Arithmetic operation resulted in an overflow.");
        var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for array allocation.");
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var elemType = FormatType(dynArrType.ElementType);
        var totalVar = state.NextTemp("c2c_total");
        state.Body.Append(indent).Append("int ").Append(arrName).Append("_rows = ").Append(rows).Append(';').Append(nl);
        state.Body.Append(indent).Append("int ").Append(arrName).Append("_columns = ").Append(cols).Append(';').Append(nl);
        state.Body.Append(indent).Append("if (").Append(arrName).Append("_rows < 0 || ").Append(arrName).Append("_columns < 0 || (").Append(arrName).Append("_rows > 0 && ").Append(arrName).Append("_columns > 9223372036854775807LL / ").Append(arrName).Append("_rows)) ").Append(BuildErrorActionStatement(state, ovCode)).Append(nl);
        state.Body.Append(indent).Append("long long ").Append(totalVar).Append(" = (long long)").Append(arrName).Append("_rows * (long long)").Append(arrName).Append("_columns;").Append(nl);
        state.Body.Append(indent).Append(elemType).Append("* ").Append(arrName).Append(" = csharp2cuda_new<").Append(elemType).Append(">(memory, memory_length, ").Append(memUsed).Append(", ").Append(totalVar).Append(", error, ").Append(oomCode).Append(");").Append(nl);
        state.Body.Append(indent).Append("if (").Append(arrName).Append(" == nullptr) ").Append(BuildErrorActionStatement(state, oomCode)).Append(nl);
    }

    private void EmitLocalListInit(
        LocalDeclarationStatementSyntax localDecl,
        ILocalSymbol local,
        BaseObjectCreationExpressionSyntax creation,
        EmitState state,
        string indent,
        List<string> pre)
    {
        var listName = state.RegisterLocal(local);
        state.LocalLists.Add(local);
        state.Method.UsesListHelper = true;
        state.Method.UsesMemoryArena = true;
        state.Method.UsesError = true;
        context.UsesListHelper = true;
        context.UsesMemoryArena = true;
        var listType = FormatType(local.Type);
        var elemType = FormatType(((INamedTypeSymbol)local.Type).TypeArguments[0]);
        if (creation.ArgumentList is { Arguments.Count: 1 } argList)
        {
            var cap = LowerExpression(argList.Arguments[0].Expression, state, pre);
            EmitPre(pre, state, indent);
            var line = localDecl.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            var negCode = context.RegisterError("ArgumentOutOfRangeException", line, "capacity was less than zero.");
            var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for list allocation.");
            var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
            state.Body.Append(indent).Append(listType).Append(' ').Append(listName).Append(" = csharp2cuda_list_with_capacity<").Append(elemType).Append(">(").Append(cap).Append(", memory, memory_length, ").Append(memUsed).Append(", error, ").Append(negCode).Append(", ").Append(oomCode).Append(");").Append(nl);
            state.Body.Append(indent).Append("if (error != nullptr && error->code != 0) ").Append(ErrorReturnStatement(state)).Append(nl);
            return;
        }
        state.Body.Append(indent).Append(listType).Append(' ').Append(listName).Append(" = {};").Append(nl);
    }

    private bool TryEmitEntryListReturn(ReturnStatementSyntax returnStmt, EmitState state, string indent, List<string> pre)
    {
        var retExpr = returnStmt.Expression;
        if (retExpr is null)
            return false;
        var isToArray = retExpr is InvocationExpressionSyntax inv &&
                        inv.Expression is MemberAccessExpressionSyntax ma &&
                        string.Equals(ma.Name.Identifier.ValueText, "ToArray", StringComparison.Ordinal) &&
                        inv.ArgumentList.Arguments.Count == 0 &&
                        state.Method.Model.GetSymbolInfo(ma.Expression).Symbol is ILocalSymbol arrSrc &&
                        state.LocalLists.Contains(arrSrc);
        var listSym = isToArray
            ? state.Method.Model.GetSymbolInfo(((MemberAccessExpressionSyntax)((InvocationExpressionSyntax)retExpr).Expression).Expression).Symbol
            : state.Method.Model.GetSymbolInfo(retExpr).Symbol;
        if (listSym is null || !state.LocalLists.Contains(listSym))
            return false;

        var listName = state.LocalNames[listSym];
        var line = returnStmt.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        state.Method.UsesError = true;
        var code = context.RegisterError("ArgumentException", line, "Result buffer is too small.");
        var idx = state.NextTemp("c2c_i");
        EmitPre(pre, state, indent);
        state.Body.Append(indent).Append("if (result_length < ").Append(listName).Append(".count) ").Append(BuildErrorActionStatement(state, code)).Append(nl);
        state.Body.Append(indent).Append("*result_count = ").Append(listName).Append(".count;").Append(nl);
        state.Body.Append(indent).Append("for (int ").Append(idx).Append(" = 0; ").Append(idx).Append(" < ").Append(listName).Append(".count; ").Append(idx).Append("++) result[").Append(idx).Append("] = ").Append(listName).Append(".data[").Append(idx).Append("];").Append(nl);
        EmitReturnJump(state, indent);
        return true;
    }

    private string LowerListCallExtended(IMethodSymbol method, InvocationExpressionSyntax invocation, MemberAccessExpressionSyntax ma, EmitState state, List<string> pre)
    {
        var receiverSym = state.Method.Model.GetSymbolInfo(ma.Expression).Symbol;
        var listExpr = LowerExpression(ma.Expression, state, pre);
        var isLocal = receiverSym is not null && state.LocalLists.Contains(receiverSym);
        var isListRef = IsLocalListRefParam(receiverSym, state.Method);
        var dataExpr = isLocal ? $"{listExpr}.data" : isListRef ? $"{listExpr}->data" : listExpr;
        var countExpr = isLocal ? $"{listExpr}.count" : isListRef ? $"{listExpr}->count" : IsWritableListParam(receiverSym, state.Method) ? $"(*{listExpr}_count)" : $"{listExpr}_length";
        var elemType = ((INamedTypeSymbol)method.ContainingType!).TypeArguments[0];
        if (method.Name is "Contains" or "IndexOf")
        {
            context.UsesListSearchHelpers = true;
            var val = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
            var pfx = elemType.SpecialType == SpecialType.System_Double ? "f64" : elemType.SpecialType == SpecialType.System_Single ? "f32" : "ro";
            var fn = string.Equals(method.Name, "Contains", StringComparison.Ordinal) ? "contains" : "index_of";
            return $"csharp2cuda_{pfx}_{fn}({dataExpr}, {countExpr}, {val})";
        }
        if (string.Equals(method.Name, "ToArray", StringComparison.Ordinal))
            return LowerListToArray(invocation, elemType, dataExpr, countExpr, state, pre);
        context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "unsupported List<T> member", "Use Add, Clear, Contains, IndexOf, ToArray, Count, or indexer");
        return "0";
    }

    private string LowerListToArray(InvocationExpressionSyntax invocation, ITypeSymbol elemType, string dataExpr, string countExpr, EmitState state, List<string> pre)
    {
        state.Method.UsesMemoryArena = true;
        state.Method.UsesError = true;
        context.UsesMemoryArena = true;
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for array copy.");
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var cType = FormatType(elemType);
        var arrTemp = state.NextTemp("c2c_arr");
        var idx = state.NextTemp("c2c_k");
        pre.Add($"int {arrTemp}_length = {countExpr};");
        pre.Add($"{cType}* {arrTemp} = csharp2cuda_new<{cType}>(memory, memory_length, {memUsed}, {arrTemp}_length, error, {oomCode});");
        pre.Add($"if ({arrTemp} == nullptr) {BuildErrorActionStatement(state, oomCode)}");
        pre.Add($"for (int {idx} = 0; {idx} < {arrTemp}_length; {idx}++) {arrTemp}[{idx}] = {dataExpr}[{idx}];");
        return arrTemp;
    }

    private static bool IsLocalListRefParam(ISymbol? symbol, MarkedMethodPlan method) =>
        symbol is IParameterSymbol ps &&
        method.Parameters.Any(p => SymbolEqualityComparer.Default.Equals(p.Symbol, ps) && p.Kind == MarkedParamKind.LocalListRef);

    private static bool IsWritableListParam(ISymbol? symbol, MarkedMethodPlan method) =>
        symbol is IParameterSymbol ps &&
        method.Parameters.Any(p => SymbolEqualityComparer.Default.Equals(p.Symbol, ps) && p.Kind == MarkedParamKind.WritableList);

    private static bool IsInterfaceSequenceParam(ISymbol? symbol, MarkedMethodPlan method) =>
        symbol is IParameterSymbol ps &&
        method.Parameters.Any(p => SymbolEqualityComparer.Default.Equals(p.Symbol, ps) && p.IsInterfaceSequence);

    private void EmitInterfaceNullGuard(string expr, Location loc, EmitState state, List<string> pre)
    {
        state.Method.UsesError = true;
        var line = loc.GetLineSpan().StartLinePosition.Line + 1;
        var code = context.RegisterError("NullReferenceException", line, "Object reference not set to an instance of an object.");
        pre.Add($"if ({expr} == nullptr) {BuildErrorActionStatement(state, code)}");
    }

    private string LowerUserObjectCreation(BaseObjectCreationExpressionSyntax creation, EmitState state, List<string> pre)
    {
        var type = state.Method.Model.GetTypeInfo(creation).Type;
        if (type is not INamedTypeSymbol named || !context.ClassPlans.TryGetValue(named, out var plan))
            return LowerFallbackObjectCreation(creation, type, state, pre);

        var ctorSym = state.Method.Model.GetSymbolInfo(creation).Symbol as IMethodSymbol;
        var args = creation.ArgumentList?.Arguments.Select(a => LowerExpression(a.Expression, state, pre)).ToList() ?? [];
        if (plan.NeedsHeap)
            return LowerHeapObjectCreation(creation, plan, ctorSym, args, state, pre);
        return LowerValueObjectCreation(creation, plan, ctorSym, args, state, pre);
    }

    private string LowerFallbackObjectCreation(BaseObjectCreationExpressionSyntax creation, ITypeSymbol? type, EmitState state, List<string> pre)
    {
        if (CudaMarkedMethodTranspiler.IsNullableType(type))
        {
            state.Method.UsesNullable = true;
            context.UsesNullable = true;
            if (creation.ArgumentList is { Arguments.Count: 1 })
                return $"{FormatType(type!)}{{ true, {LowerExpression(creation.ArgumentList.Arguments[0].Expression, state, pre)} }}";
            return $"{FormatType(type!)}{{}}";
        }
        var args = creation.ArgumentList?.Arguments.Select(a => LowerExpression(a.Expression, state, pre)) ?? [];
        return $"{FormatType(type!)}{{ {string.Join(", ", args)} }}";
    }

    private string LowerHeapObjectCreation(BaseObjectCreationExpressionSyntax creation, MarkedClassPlan plan, IMethodSymbol? ctorSym, List<string> args, EmitState state, List<string> pre)
    {
        state.Method.UsesMemoryArena = true;
        state.Method.UsesError = true;
        context.UsesMemoryArena = true;
        var line = creation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for object allocation.");
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var ptr = state.NextTemp("c2c_obj");
        pre.Add($"{plan.CudaName}* {ptr} = csharp2cuda_new<{plan.CudaName}>(memory, memory_length, {memUsed}, 1, error, {oomCode});");
        pre.Add($"if ({ptr} == nullptr) {BuildErrorActionStatement(state, oomCode)}");
        if (plan.IsPolymorphic && plan.TypeTag > 0)
            pre.Add($"{ptr}->type = {plan.TypeTag};");
        EmitObjectCtorAndInit(ptr, plan, ctorSym, args, creation.Initializer, state, pre);
        return ptr;
    }

    private string LowerValueObjectCreation(BaseObjectCreationExpressionSyntax creation, MarkedClassPlan plan, IMethodSymbol? ctorSym, List<string> args, EmitState state, List<string> pre)
    {
        if (ctorSym is not null && context.ConstructorPlans.ContainsKey(ctorSym) || creation.Initializer is not null)
        {
            var tmp = state.NextTemp("c2c_obj");
            pre.Add($"{plan.CudaName} {tmp} = {{}};");
            EmitObjectCtorAndInit($"(&{tmp})", plan, ctorSym, args, creation.Initializer, state, pre);
            return tmp;
        }
        if (args.Count > 0 && plan.AllFields.Count > 0)
            return $"{plan.CudaName}{{ {string.Join(", ", args)} }}";
        return $"{plan.CudaName}{{}}";
    }

    private void EmitObjectCtorAndInit(string ptrExpr, MarkedClassPlan plan, IMethodSymbol? ctorSym, List<string> args, InitializerExpressionSyntax? init, EmitState state, List<string> pre)
    {
        var arrow = ptrExpr.StartsWith("(&", StringComparison.Ordinal) ? $"{ptrExpr[2..^1]}." : $"{ptrExpr}->";
        if (ctorSym is not null && context.ConstructorPlans.TryGetValue(ctorSym, out var ctorPlan))
        {
            var callArgs = new List<string> { ptrExpr };
            callArgs.AddRange(args);
            AppendObjectExtraArgs(callArgs, ctorPlan.UsesMemoryArena, ctorPlan.UsesError, state);
            pre.Add($"{ctorPlan.CudaName}({string.Join(", ", callArgs)});");
        }
        else
        {
            for (var i = 0; i < plan.DeclaredFields.Count; i++)
            {
                if (plan.DeclaredFields[i].Initializer is { } fInit)
                    pre.Add($"{arrow}{plan.DeclaredFields[i].Name} = {LowerExpression(fInit, state, pre)};");
            }
            for (var i = 0; i < args.Count && i < plan.AllFields.Count; i++)
                pre.Add($"{arrow}{plan.AllFields[i].Name} = {args[i]};");
        }
        if (init is null)
            return;
        for (var i = 0; i < init.Expressions.Count; i++)
        {
            if (init.Expressions[i] is AssignmentExpressionSyntax assign && assign.Left is IdentifierNameSyntax id)
                pre.Add($"{arrow}{id.Identifier.ValueText} = {LowerExpression(assign.Right, state, pre)};");
        }
    }

    private string LowerWithExpression(WithExpressionSyntax withExpr, EmitState state, List<string> pre)
    {
        var type = state.Method.Model.GetTypeInfo(withExpr).Type;
        var src = LowerExpression(withExpr.Expression, state, pre);
        if (type is not INamedTypeSymbol named || !context.ClassPlans.TryGetValue(named, out var plan))
            return src;
        var tmp = state.NextTemp("c2c_with");
        string acc;
        if (plan.NeedsHeap)
        {
            EmitInterfaceNullGuard(src, withExpr.GetLocation(), state, pre);
            state.Method.UsesMemoryArena = true;
            context.UsesMemoryArena = true;
            var line = withExpr.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for record copy.");
            var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
            pre.Add($"{plan.CudaName}* {tmp} = csharp2cuda_new<{plan.CudaName}>(memory, memory_length, {memUsed}, 1, error, {oomCode});");
            pre.Add($"if ({tmp} == nullptr) {BuildErrorActionStatement(state, oomCode)}");
            pre.Add($"*{tmp} = *{src};");
            acc = $"{tmp}->";
        }
        else
        {
            pre.Add($"{plan.CudaName} {tmp} = {src};");
            acc = $"{tmp}.";
        }
        for (var i = 0; i < withExpr.Initializer.Expressions.Count; i++)
        {
            if (withExpr.Initializer.Expressions[i] is AssignmentExpressionSyntax assign && assign.Left is IdentifierNameSyntax id)
                pre.Add($"{acc}{id.Identifier.ValueText} = {LowerExpression(assign.Right, state, pre)};");
        }
        return tmp;
    }

    private string LowerInstanceMember(MemberAccessExpressionSyntax member, ISymbol? symbol, EmitState state, List<string> pre)
    {
        var targetType = state.Method.Model.GetTypeInfo(member.Expression).Type;
        var target = LowerExpression(member.Expression, state, pre);
        var isHeap = IsHeapClass(targetType, context);
        var op = isHeap ? "->" : ".";
        var isSelf = member.Expression is ThisExpressionSyntax || member.Expression is BaseExpressionSyntax;
        if (isHeap && !isSelf)
            EmitInterfaceNullGuard(target, member.GetLocation(), state, pre);
        if (symbol is IPropertySymbol prop && context.PropertyPlans.TryGetValue(prop, out var propPlan) && propPlan.GetterName is { } gn)
        {
            var ptr = isHeap || isSelf ? target : $"&({target})";
            if (propPlan.Owner.IsPolymorphic && member.Expression is not BaseExpressionSyntax && (prop.IsVirtual || prop.IsAbstract || prop.IsOverride))
                return LowerVirtualPropertyGet(prop, propPlan, ptr, member.GetLocation(), state, pre);
            var args = new List<string> { ptr };
            AppendObjectExtraArgs(args, propPlan.UsesMemoryArena, propPlan.UsesError, state);
            return $"{gn}({string.Join(", ", args)})";
        }
        return $"{target}{op}{member.Name.Identifier.ValueText}";
    }

    private string LowerVirtualPropertyGet(IPropertySymbol prop, MarkedPropertyPlan basePlan, string objExpr, Location loc, EmitState state, List<string> pre)
    {
        var tmp = state.NextTemp("c2c_vprop");
        pre.Add($"{FormatType(prop.Type)} {tmp} = {{}};");
        pre.Add($"switch ({objExpr}->type)");
        pre.Add("{");
        var root = GetHierarchyRoot(basePlan.Owner);
        foreach (var concrete in GetConcreteTypes(root))
        {
            var over = FindPropertyOverride(concrete.Symbol, prop);
            if (over is null || !context.PropertyPlans.TryGetValue(over, out var overPlan) || overPlan.GetterName is not { } gn)
                continue;
            var args = new List<string> { $"({concrete.CudaName}*)({objExpr})" };
            AppendObjectExtraArgs(args, overPlan.UsesMemoryArena, overPlan.UsesError, state);
            pre.Add($"    case {concrete.TypeTag}: {tmp} = {gn}({string.Join(", ", args)}); break;");
        }
        pre.Add("}");
        _ = loc;
        return tmp;
    }

    private static IPropertySymbol? FindPropertyOverride(INamedTypeSymbol type, IPropertySymbol baseProp)
    {
        for (var cur = type; cur is not null && IsUserClassOrRecord(cur); cur = cur.BaseType)
        {
            var members = cur.GetMembers(baseProp.Name);
            for (var i = 0; i < members.Length; i++)
            {
                if (members[i] is IPropertySymbol p && !p.IsAbstract)
                    return p;
            }
        }
        return null;
    }

    private string LowerInstanceCall(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var isMember = invocation.Expression is MemberAccessExpressionSyntax;
        var receiverExpr = isMember ? ((MemberAccessExpressionSyntax)invocation.Expression).Expression : null;
        var isBase = receiverExpr is BaseExpressionSyntax;
        var targetType = receiverExpr is null ? state.Method.OwnerClass?.Symbol : state.Method.Model.GetTypeInfo(receiverExpr).Type;
        var isHeap = IsHeapClass(targetType, context);
        var receiver = receiverExpr is null ? "c2c_this" : LowerExpression(receiverExpr, state, pre);
        var ptr = receiverExpr is null || isHeap || receiverExpr is ThisExpressionSyntax || isBase ? receiver : $"&({receiver})";
        if (isHeap && receiverExpr is not null && receiverExpr is not ThisExpressionSyntax && !isBase)
            EmitInterfaceNullGuard(receiver, invocation.GetLocation(), state, pre);
        var rawArgs = invocation.ArgumentList.Arguments.Select(a => LowerExpression(a.Expression, state, pre)).ToList();
        if (!isBase && (method.IsVirtual || method.IsAbstract || method.IsOverride) &&
            targetType is INamedTypeSymbol nt && context.ClassPlans.TryGetValue(nt, out var ownerPlan) && ownerPlan.IsPolymorphic)
        {
            return LowerVirtualMethodCall(method, ownerPlan, ptr, rawArgs, state, pre);
        }
        if (!context.Methods.TryGetValue(method, out var targetPlan))
            return "0";
        var callArgs = new List<string> { ptr };
        callArgs.AddRange(rawArgs);
        AppendObjectExtraArgs(callArgs, targetPlan.UsesMemoryArena, targetPlan.UsesError, state);
        return $"{targetPlan.EmittedName}({string.Join(", ", callArgs)})";
    }

    private string LowerVirtualMethodCall(IMethodSymbol method, MarkedClassPlan ownerPlan, string objExpr, List<string> rawArgs, EmitState state, List<string> pre)
    {
        var isVoid = method.ReturnsVoid;
        var tmp = isVoid ? string.Empty : state.NextTemp("c2c_virt");
        if (!isVoid)
            pre.Add($"{FormatType(method.ReturnType)} {tmp} = {{}};");
        pre.Add($"switch ({objExpr}->type)");
        pre.Add("{");
        var root = GetHierarchyRoot(ownerPlan);
        foreach (var concrete in GetConcreteTypes(root))
        {
            var impl = FindOverrideOnType(concrete.Symbol, method);
            if (impl is null || !context.Methods.TryGetValue(impl, out var implPlan))
                continue;
            var callArgs = new List<string> { $"({concrete.CudaName}*)({objExpr})" };
            callArgs.AddRange(rawArgs);
            AppendObjectExtraArgs(callArgs, implPlan.UsesMemoryArena, implPlan.UsesError, state);
            var call = $"{implPlan.EmittedName}({string.Join(", ", callArgs)})";
            pre.Add(isVoid ? $"    case {concrete.TypeTag}: {call}; break;" : $"    case {concrete.TypeTag}: {tmp} = {call}; break;");
        }
        pre.Add("}");
        return tmp;
    }

    private string LowerHierarchyTypeCheck(ExpressionSyntax expr, ITypeSymbol targetType, string? boundName, EmitState state, List<string> pre)
    {
        var obj = LowerExpression(expr, state, pre);
        if (targetType is not INamedTypeSymbol nt || !context.ClassPlans.TryGetValue(nt, out var targetPlan) || !targetPlan.IsPolymorphic)
            return "false";
        var tags = GetConcreteTypes(targetPlan).Select(static c => c.TypeTag).ToList();
        var check = tags.Count == 0
            ? "false"
            : $"({obj} != nullptr && ({string.Join(" || ", tags.Select(t => $"{obj}->type == {t}"))}))";
        if (boundName is not null)
        {
            var tmp = state.NextTemp("c2c_is");
            pre.Add($"bool {tmp} = {check};");
            pre.Add($"{targetPlan.CudaName}* {boundName} = {tmp} ? ({targetPlan.CudaName}*)({obj}) : nullptr;");
            return tmp;
        }
        return check;
    }

    private bool TryLowerPropertySetter(AssignmentExpressionSyntax assign, EmitState state, List<string> pre, out string rendered)
    {
        rendered = string.Empty;
        if (state.Method.Model.GetSymbolInfo(assign.Left).Symbol is not IPropertySymbol setProp ||
            setProp.IsStatic ||
            !context.PropertyPlans.TryGetValue(setProp, out var setPlan) ||
            setPlan.SetterName is not { } sn)
        {
            return false;
        }
        var recv = assign.Left is MemberAccessExpressionSyntax ma
            ? (IsHeapClass(state.Method.Model.GetTypeInfo(ma.Expression).Type, context) || ma.Expression is ThisExpressionSyntax
                ? LowerExpression(ma.Expression, state, pre)
                : $"&({LowerExpression(ma.Expression, state, pre)})")
            : "c2c_this";
        var setVal = LowerExpression(assign.Right, state, pre);
        var setArgs = new List<string> { recv, setVal };
        AppendObjectExtraArgs(setArgs, setPlan.UsesMemoryArena, setPlan.UsesError, state);
        rendered = $"{sn}({string.Join(", ", setArgs)})";
        return true;
    }

    private static void AppendUserCallArg(MarkedParamKind kind, ExpressionSyntax argExpr, string lowered, EmitState state, List<string> args)
    {
        switch (kind)
        {
            case MarkedParamKind.ReadOnlySequence:
            case MarkedParamKind.WritableSequence:
                args.Add(lowered);
                args.Add($"{lowered}_length");
                break;
            case MarkedParamKind.WritableList:
                args.Add(lowered);
                args.Add($"{lowered}_length");
                args.Add($"{lowered}_count");
                break;
            case MarkedParamKind.Array2D:
                args.Add(lowered);
                args.Add($"{lowered}_rows");
                args.Add($"{lowered}_columns");
                break;
            case MarkedParamKind.RefOrOutScalar:
            case MarkedParamKind.ValueObjectRef:
                args.Add($"&({lowered})");
                break;
            case MarkedParamKind.LocalListRef:
                var argSym = state.Method.Model.GetSymbolInfo(argExpr).Symbol;
                args.Add(IsLocalListRefParam(argSym, state.Method) ? lowered : $"&({lowered})");
                break;
            default:
                args.Add(lowered);
                break;
        }
    }

    private string LowerHierarchyAsOrCast(ExpressionSyntax expr, ITypeSymbol targetType, bool throwOnFail, Location loc, EmitState state, List<string> pre)
    {
        var obj = LowerExpression(expr, state, pre);
        if (targetType is not INamedTypeSymbol nt || !context.ClassPlans.TryGetValue(nt, out var targetPlan) || !targetPlan.IsPolymorphic)
            return $"(({FormatType(targetType)})({obj}))";
        var tags = GetConcreteTypes(targetPlan).Select(static c => c.TypeTag).ToList();
        var cond = tags.Count == 0 ? "false" : string.Join(" || ", tags.Select(t => $"{obj}->type == {t}"));
        if (!throwOnFail)
            return $"(({obj} != nullptr && ({cond})) ? ({targetPlan.CudaName}*)({obj}) : nullptr)";
        state.Method.UsesError = true;
        var line = loc.GetLineSpan().StartLinePosition.Line + 1;
        var code = context.RegisterError("InvalidCastException", line, "Specified cast is not valid.");
        pre.Add($"if ({obj} != nullptr && !({cond})) {BuildErrorActionStatement(state, code)}");
        return $"(({targetPlan.CudaName}*)({obj}))";
    }
}
