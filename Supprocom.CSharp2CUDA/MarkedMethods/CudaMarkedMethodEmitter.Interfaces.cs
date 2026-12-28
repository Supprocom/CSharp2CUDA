using System.Collections.Immutable;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedGenericMathSpecializer;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedObjectLayout;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal sealed partial class CudaMarkedMethodEmitter
{
    internal string EmitGenericMathAndInterfacesBundle()
    {
        var catalog = GetCatalog(context);
        var rendered = RenderAllMonomorphizedMethods(catalog);

        var sb = new StringBuilder();
        EmitInterfaceDeclarations(sb);
        EmitMonomorphizedPrototypes(sb);
        foreach (ref readonly var item in CollectionsMarshal.AsSpan(rendered))
            sb.Append(item.Definition);
        return sb.ToString().TrimEnd('\r', '\n');
    }

    private List<(GenericSpecializationPlan Plan, string Definition)> RenderAllMonomorphizedMethods(GenericMathCatalog catalog)
    {
        var beforeFlags = SnapshotSpecializationFlags(catalog);
        var rendered = new List<(GenericSpecializationPlan Plan, string Definition)>(catalog.OrderedSpecializations.Count);
        foreach (ref readonly var spec in CollectionsMarshal.AsSpan(catalog.OrderedSpecializations))
            rendered.Add((spec, EmitMonomorphizedMethod(spec)));

        PropagateGenericSpecializationFlags(catalog);
        if (context.HasErrors())
            return rendered;

        var dirty = CollectDirtySpecializations(catalog, beforeFlags);
        if (dirty.Count == 0)
            return rendered;

        for (var i = 0; i < rendered.Count; i++)
        {
            var spec = rendered[i].Plan;
            if (dirty.Contains(spec))
                rendered[i] = (spec, EmitMonomorphizedMethod(spec));
        }
        return rendered;
    }

    private static Dictionary<GenericSpecializationPlan, (bool Error, bool Arena, bool Nullable)> SnapshotSpecializationFlags(GenericMathCatalog catalog)
    {
        var snapshot = new Dictionary<GenericSpecializationPlan, (bool, bool, bool)>(catalog.OrderedSpecializations.Count);
        foreach (ref readonly var spec in CollectionsMarshal.AsSpan(catalog.OrderedSpecializations))
            snapshot[spec] = (spec.UsesError, spec.UsesMemoryArena, spec.UsesNullable);
        return snapshot;
    }

    internal static void PropagateGenericSpecializationFlags(GenericMathCatalog catalog)
    {
        var changed = true;
        while (changed)
        {
            changed = false;
            foreach (var entry in catalog.GenericCallTargets)
            {
                if (entry.Key.CallerSpecKey is null ||
                    !catalog.Specializations.TryGetValue((entry.Key.Caller, entry.Key.CallerSpecKey), out var caller))
                {
                    continue;
                }
                var callee = entry.Value;
                if (callee.UsesError && !caller.UsesError)
                {
                    caller.UsesError = true;
                    changed = true;
                }
                if (callee.UsesMemoryArena && !caller.UsesMemoryArena)
                {
                    caller.UsesMemoryArena = true;
                    changed = true;
                }
                if (callee.UsesNullable && !caller.UsesNullable)
                {
                    caller.UsesNullable = true;
                    changed = true;
                }
            }
        }
    }

    private static HashSet<GenericSpecializationPlan> CollectDirtySpecializations(
        GenericMathCatalog catalog,
        Dictionary<GenericSpecializationPlan, (bool Error, bool Arena, bool Nullable)> beforeFlags)
    {
        var changedFlags = new HashSet<GenericSpecializationPlan>();
        foreach (ref readonly var spec in CollectionsMarshal.AsSpan(catalog.OrderedSpecializations))
        {
            var prev = beforeFlags[spec];
            if (prev != (spec.UsesError, spec.UsesMemoryArena, spec.UsesNullable))
                changedFlags.Add(spec);
        }
        var dirty = new HashSet<GenericSpecializationPlan>();
        foreach (var entry in catalog.GenericCallTargets)
        {
            if (entry.Key.CallerSpecKey is not null &&
                changedFlags.Contains(entry.Value) &&
                catalog.Specializations.TryGetValue((entry.Key.Caller, entry.Key.CallerSpecKey), out var caller))
            {
                dirty.Add(caller);
            }
        }
        return dirty;
    }

    internal void EmitInterfaceDeclarations(StringBuilder target)
    {
        var catalog = GetCatalog(context);
        if (catalog.OrderedInterfaces.Count == 0)
            return;
        var emittedBoxes = new HashSet<string>(StringComparer.Ordinal);
        foreach (ref readonly var ifacePlan in CollectionsMarshal.AsSpan(catalog.OrderedInterfaces))
        {
            target.Append("struct ").Append(ifacePlan.CudaHandleName).Append(nl)
                .Append('{').Append(nl)
                .Append("    int type;").Append(nl)
                .Append("};").Append(nl).Append(nl);
            EmitInterfaceBoxStructs(target, ifacePlan, emittedBoxes);
        }
    }

    private void EmitInterfaceBoxStructs(StringBuilder target, InterfaceDispatchPlan ifacePlan, HashSet<string> emittedBoxes)
    {
        foreach (var impl in ifacePlan.Implementers)
        {
            if (!impl.NeedsHeapBox || !emittedBoxes.Add(impl.BoxStructName))
                continue;
            target.Append("struct ").Append(impl.BoxStructName).Append(nl)
                .Append('{').Append(nl)
                .Append("    int type;").Append(nl)
                .Append("    ").Append(impl.CudaName).Append(" value;").Append(nl)
                .Append("};").Append(nl).Append(nl);
        }
    }

    internal void EmitMonomorphizedPrototypes(StringBuilder target)
    {
        var catalog = GetCatalog(context);
        if (catalog.OrderedSpecializations.Count == 0)
            return;
        foreach (ref readonly var spec in CollectionsMarshal.AsSpan(catalog.OrderedSpecializations))
            target.Append("__device__ ").Append(FormatGenericReturnType(spec)).Append(' ').Append(spec.EmittedName)
                .Append('(').Append(FormatGenericParams(spec)).Append(");").Append(nl);
        target.Append(nl);
    }

    internal string EmitMonomorphizedMethod(GenericSpecializationPlan spec)
    {
        var plan = spec.ToMarkedMethodPlan();
        var body = new StringBuilder();
        var state = new EmitState(plan, body, BuildReservedNames(plan));
        if (spec.Syntax.Body is { } block)
        {
            EmitGenericStatements(block.Statements, spec, state, "    ");
        }
        else if (spec.Syntax.ExpressionBody?.Expression is { } expr)
        {
            var pre = new List<string>();
            var val = LowerGenericExpression(expr, spec, state, pre);
            EmitPre(pre, state, "    ");
            if (spec.ReturnKind == MarkedReturnKind.Void)
            {
                if (!string.IsNullOrEmpty(val))
                    state.Body.Append("    ").Append(val).Append(';').Append(nl);
            }
            else
            {
                state.Body.Append("    return ").Append(val).Append(';').Append(nl);
            }
        }
        spec.UsesError |= plan.UsesError;
        spec.UsesMemoryArena |= plan.UsesMemoryArena;
        spec.UsesNullable |= plan.UsesNullable;
        spec.RenderedBody = body.ToString();

        var def = new StringBuilder();
        def.Append("__device__ ").Append(FormatGenericReturnType(spec)).Append(' ').Append(spec.EmittedName)
            .Append('(').Append(FormatGenericParams(spec)).Append(')').Append(nl)
            .Append('{').Append(nl)
            .Append(spec.RenderedBody)
            .Append('}').Append(nl).Append(nl);
        return def.ToString();
    }

    internal string FormatGenericType(ITypeSymbol type, ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> typeMap)
    {
        var concrete = SubstituteType(type, typeMap, context.Compilation);
        if (IsUserInterface(concrete) && concrete is INamedTypeSymbol iface)
            return $"{FormatInterfaceHandleName(iface)}*";
        return FormatType(concrete);
    }

    private string FormatGenericReturnType(GenericSpecializationPlan spec) =>
        FormatGenericType(spec.ReturnType, spec.TypeMap);

    private string FormatGenericParams(GenericSpecializationPlan spec)
    {
        var list = new List<string>();
        foreach (var param in spec.Parameters)
            AppendGenericParamSignature(param, spec.TypeMap, list);
        if (spec.UsesMemoryArena)
        {
            list.Add("char* memory");
            list.Add("long long memory_length");
            list.Add("unsigned long long* memory_used");
        }
        if (spec.UsesError)
            list.Add("csharp2cuda_error* error");
        return string.Join(", ", list);
    }

    private void AppendGenericParamSignature(
        MarkedParam param,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> typeMap,
        List<string> list)
    {
        var elem = FormatGenericType(param.ElementType, typeMap);
        switch (param.Kind)
        {
            case MarkedParamKind.ReadOnlySequence:
                list.Add($"const {elem}* {param.Name}");
                list.Add($"int {param.Name}_length");
                break;
            case MarkedParamKind.WritableSequence:
                list.Add($"{elem}* {param.Name}");
                list.Add($"int {param.Name}_length");
                break;
            case MarkedParamKind.Array2D:
                list.Add($"const {elem}* {param.Name}");
                list.Add($"int {param.Name}_rows");
                list.Add($"int {param.Name}_columns");
                break;
            case MarkedParamKind.RefOrOutScalar:
                list.Add($"{elem}* {param.Name}");
                break;
            default:
                list.Add($"{elem} {param.Name}");
                break;
        }
    }

    private void EmitGenericStatements(
        SyntaxList<StatementSyntax> statements,
        GenericSpecializationPlan spec,
        EmitState state,
        string indent)
    {
        foreach (var stmt in statements)
            EmitGenericStatement(stmt, spec, state, indent);
    }

    private void EmitGenericStatement(
        StatementSyntax stmt,
        GenericSpecializationPlan spec,
        EmitState state,
        string indent)
    {
        var pre = new List<string>();
        switch (stmt)
        {
            case BlockSyntax block:
                state.Body.Append(indent).Append('{').Append(nl);
                EmitGenericStatements(block.Statements, spec, state, indent + "    ");
                state.Body.Append(indent).Append('}').Append(nl);
                break;
            case LocalDeclarationStatementSyntax localDecl:
                EmitGenericLocalDeclaration(localDecl, spec, state, indent, pre);
                break;
            case ExpressionStatementSyntax exprStmt:
                EmitGenericExpressionStatement(exprStmt.Expression, spec, state, indent, pre);
                break;
            case IfStatementSyntax ifStmt:
                EmitGenericIfStatement(ifStmt, spec, state, indent, pre);
                break;
            case ForStatementSyntax forStmt:
                EmitGenericForStatement(forStmt, spec, state, indent);
                break;
            case ForEachStatementSyntax forEachStmt:
                EmitGenericForEachStatement(forEachStmt, spec, state, indent);
                break;
            case WhileStatementSyntax whileStmt:
                EmitGenericWhileStatement(whileStmt, spec, state, indent, pre);
                break;
            case ReturnStatementSyntax returnStmt:
                EmitGenericReturnStatement(returnStmt, spec, state, indent, pre);
                break;
            case BreakStatementSyntax:
                state.Body.Append(indent).Append("break;").Append(nl);
                break;
            case ContinueStatementSyntax:
                state.Body.Append(indent).Append("continue;").Append(nl);
                break;
            case EmptyStatementSyntax:
                break;
            default:
                EmitStatement(stmt, state, indent);
                break;
        }
    }

    private void EmitGenericLocalDeclaration(
        LocalDeclarationStatementSyntax localDecl,
        GenericSpecializationPlan spec,
        EmitState state,
        string indent,
        List<string> pre)
    {
        foreach (var variable in localDecl.Declaration.Variables)
        {
            if (spec.Model.GetDeclaredSymbol(variable) is not ILocalSymbol local)
                continue;
            var cudaName = state.RegisterLocal(local);
            var concreteType = SubstituteType(local.Type, spec.TypeMap, context.Compilation);
            var typeName = FormatGenericType(concreteType, spec.TypeMap);
            if (variable.Initializer is null)
            {
                state.Body.Append(indent).Append(typeName).Append(' ').Append(cudaName).Append(" = {};").Append(nl);
                continue;
            }
            var val = LowerGenericConvertedExpression(variable.Initializer.Value, concreteType, spec, state, pre);
            EmitPre(pre, state, indent);
            state.Body.Append(indent).Append(typeName).Append(' ').Append(cudaName).Append(" = ").Append(val).Append(';').Append(nl);
        }
    }

    private void EmitGenericExpressionStatement(
        ExpressionSyntax expr,
        GenericSpecializationPlan spec,
        EmitState state,
        string indent,
        List<string> pre)
    {
        var text = LowerGenericExpression(expr, spec, state, pre);
        EmitPre(pre, state, indent);
        if (!string.IsNullOrEmpty(text))
            state.Body.Append(indent).Append(text).Append(';').Append(nl);
    }

    private void EmitGenericIfStatement(
        IfStatementSyntax ifStmt,
        GenericSpecializationPlan spec,
        EmitState state,
        string indent,
        List<string> pre)
    {
        var cond = LowerGenericExpression(ifStmt.Condition, spec, state, pre);
        EmitPre(pre, state, indent);
        state.Body.Append(indent).Append("if (").Append(cond).Append(')').Append(nl);
        EmitGenericStatement(ifStmt.Statement, spec, state, ifStmt.Statement is BlockSyntax ? indent : indent + "    ");
        if (ifStmt.Else is not null)
        {
            state.Body.Append(indent).Append("else").Append(nl);
            EmitGenericStatement(ifStmt.Else.Statement, spec, state, ifStmt.Else.Statement is BlockSyntax ? indent : indent + "    ");
        }
    }

    private void EmitGenericForStatement(
        ForStatementSyntax forStmt,
        GenericSpecializationPlan spec,
        EmitState state,
        string indent)
    {
        var initPre = new List<string>();
        var condPre = new List<string>();
        var incPre = new List<string>();
        var init = BuildGenericForInitializer(forStmt, spec, state, initPre);
        var cond = forStmt.Condition is null ? string.Empty : LowerGenericExpression(forStmt.Condition, spec, state, condPre);
        var incParts = new List<string>(forStmt.Incrementors.Count);
        foreach (var incExpr in forStmt.Incrementors)
            incParts.Add(LowerGenericExpression(incExpr, spec, state, incPre));
        var inc = string.Join(", ", incParts);
        EmitPre(initPre, state, indent);
        if (condPre.Count == 0 && incPre.Count == 0)
        {
            state.Body.Append(indent).Append("for (").Append(init).Append("; ").Append(cond).Append("; ").Append(inc).Append(')').Append(nl);
            EmitGenericStatement(forStmt.Statement, spec, state, forStmt.Statement is BlockSyntax ? indent : indent + "    ");
            return;
        }
        state.Body.Append(indent).Append('{').Append(nl);
        if (!string.IsNullOrEmpty(init))
            state.Body.Append(indent).Append("    ").Append(init).Append(';').Append(nl);
        state.Body.Append(indent).Append("    for (; ;)").Append(nl).Append(indent).Append("    {").Append(nl);
        EmitPre(condPre, state, indent + "        ");
        if (!string.IsNullOrEmpty(cond))
            state.Body.Append(indent).Append("        if (!(").Append(cond).Append(")) break;").Append(nl);
        EmitGenericStatement(forStmt.Statement, spec, state, indent + "        ");
        EmitPre(incPre, state, indent + "        ");
        if (!string.IsNullOrEmpty(inc))
            state.Body.Append(indent).Append("        ").Append(inc).Append(';').Append(nl);
        state.Body.Append(indent).Append("    }").Append(nl).Append(indent).Append('}').Append(nl);
    }

    private string BuildGenericForInitializer(
        ForStatementSyntax forStmt,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        if (forStmt.Declaration is { Variables.Count: > 0 } decl)
        {
            var declType = SubstituteType(spec.Model.GetTypeInfo(decl.Type).Type!, spec.TypeMap, context.Compilation);
            var parts = new List<string>(decl.Variables.Count);
            foreach (var v in decl.Variables)
            {
                var local = spec.Model.GetDeclaredSymbol(v) as ILocalSymbol;
                var name = local is not null ? state.RegisterLocal(local) : v.Identifier.ValueText;
                var val = v.Initializer is null ? "{}" : LowerGenericExpression(v.Initializer.Value, spec, state, pre);
                parts.Add($"{name} = {val}");
            }
            return $"{FormatGenericType(declType, spec.TypeMap)} {string.Join(", ", parts)}";
        }
        var inits = new List<string>(forStmt.Initializers.Count);
        foreach (var initExpr in forStmt.Initializers)
            inits.Add(LowerGenericExpression(initExpr, spec, state, pre));
        return string.Join(", ", inits);
    }

    private void EmitGenericForEachStatement(
        ForEachStatementSyntax forEachStmt,
        GenericSpecializationPlan spec,
        EmitState state,
        string indent)
    {
        var pre = new List<string>();
        var src = LowerGenericExpression(forEachStmt.Expression, spec, state, pre);
        EmitPre(pre, state, indent);
        var idx = state.NextTemp("c2c_i");
        var elemType = SubstituteType(spec.Model.GetTypeInfo(forEachStmt.Type).Type!, spec.TypeMap, context.Compilation);
        var itemSym = spec.Model.GetDeclaredSymbol(forEachStmt);
        var itemName = itemSym is not null ? state.RegisterLocal(itemSym) : forEachStmt.Identifier.ValueText;
        state.Body.Append(indent).Append("for (int ").Append(idx).Append(" = 0; ").Append(idx).Append(" < ").Append(src).Append("_length; ").Append(idx).Append("++)").Append(nl)
            .Append(indent).Append('{').Append(nl)
            .Append(indent).Append("    ").Append(FormatGenericType(elemType, spec.TypeMap)).Append(' ').Append(itemName).Append(" = ").Append(src).Append('[').Append(idx).Append("];").Append(nl);
        EmitGenericStatement(forEachStmt.Statement, spec, state, indent + "    ");
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitGenericWhileStatement(
        WhileStatementSyntax whileStmt,
        GenericSpecializationPlan spec,
        EmitState state,
        string indent,
        List<string> pre)
    {
        var condPre = new List<string>();
        var cond = LowerGenericExpression(whileStmt.Condition, spec, state, condPre);
        EmitPre(pre, state, indent);
        if (condPre.Count == 0)
        {
            state.Body.Append(indent).Append("while (").Append(cond).Append(')').Append(nl);
            EmitGenericStatement(whileStmt.Statement, spec, state, whileStmt.Statement is BlockSyntax ? indent : indent + "    ");
            return;
        }
        state.Body.Append(indent).Append("while (true)").Append(nl).Append(indent).Append('{').Append(nl);
        EmitPre(condPre, state, indent + "    ");
        state.Body.Append(indent).Append("    if (!(").Append(cond).Append(")) break;").Append(nl);
        EmitGenericStatement(whileStmt.Statement, spec, state, indent + "    ");
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitGenericReturnStatement(
        ReturnStatementSyntax returnStmt,
        GenericSpecializationPlan spec,
        EmitState state,
        string indent,
        List<string> pre)
    {
        if (returnStmt.Expression is null)
        {
            state.Body.Append(indent).Append("return;").Append(nl);
            return;
        }
        var val = LowerGenericConvertedExpression(returnStmt.Expression, spec.ReturnType, spec, state, pre);
        EmitPre(pre, state, indent);
        state.Body.Append(indent).Append("return ").Append(val).Append(';').Append(nl);
    }

    private string LowerGenericConvertedExpression(
        ExpressionSyntax expr,
        ITypeSymbol targetType,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var raw = LowerGenericExpression(expr, spec, state, pre);
        var rawSrcType = spec.Model.GetTypeInfo(expr).Type;
        var srcType = rawSrcType is null ? null : SubstituteType(rawSrcType, spec.TypeMap, context.Compilation);
        if (IsUserInterface(targetType) && targetType is INamedTypeSymbol iface &&
            srcType is INamedTypeSymbol srcNamed && !IsUserInterface(srcNamed))
        {
            return EmitInterfaceConversion(iface, srcNamed, raw, expr.GetLocation(), state, pre);
        }
        return raw;
    }

    private string LowerGenericExpression(
        ExpressionSyntax expr,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        return expr switch
        {
            ParenthesizedExpressionSyntax paren => $"({LowerGenericExpression(paren.Expression, spec, state, pre)})",
            LiteralExpressionSyntax lit => LowerLiteral(lit, state),
            IdentifierNameSyntax id => LowerIdentifier(id, state),
            DefaultExpressionSyntax => "{}",
            BinaryExpressionSyntax binary => LowerGenericBinary(binary, spec, state, pre),
            PrefixUnaryExpressionSyntax prefix => LowerGenericPrefix(prefix, spec, state, pre),
            PostfixUnaryExpressionSyntax postfix => LowerGenericPostfix(postfix, spec, state, pre),
            AssignmentExpressionSyntax assign => LowerGenericAssignment(assign, spec, state, pre),
            ConditionalExpressionSyntax cond => LowerGenericConditional(cond, spec, state, pre),
            CastExpressionSyntax cast => LowerGenericCast(cast, spec, state, pre),
            ElementAccessExpressionSyntax elem => LowerGenericElementAccess(elem, spec, state, pre),
            MemberAccessExpressionSyntax member => LowerGenericMemberAccess(member, spec, state, pre),
            InvocationExpressionSyntax inv => LowerGenericInvocation(inv, spec, state, pre),
            ObjectCreationExpressionSyntax obj => LowerUserObjectCreation(obj, state, pre),
            ImplicitObjectCreationExpressionSyntax imp => LowerUserObjectCreation(imp, state, pre),
            _ => LowerExpression(expr, state, pre)
        };
    }

    private string LowerGenericBinary(
        BinaryExpressionSyntax binary,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        if (binary.IsKind(SyntaxKind.LogicalAndExpression) || binary.IsKind(SyntaxKind.LogicalOrExpression))
            return LowerGenericShortCircuit(binary, spec, state, pre);
        var leftType = ResolveExprType(binary.Left, spec);
        var rightType = ResolveExprType(binary.Right, spec);
        var resultType = ResolveExprType(binary, spec) ?? leftType;
        var left = LowerGenericExpression(binary.Left, spec, state, pre);
        var right = LowerGenericExpression(binary.Right, spec, state, pre);
        return LowerConcreteBinaryOp(binary.Kind(), binary.OperatorToken.Text, binary.GetLocation(), resultType, leftType, rightType, left, right, state, pre);
    }

    private string LowerGenericShortCircuit(
        BinaryExpressionSyntax binary,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var lhs = LowerGenericExpression(binary.Left, spec, state, pre);
        var rhsPre = new List<string>();
        var rhs = LowerGenericExpression(binary.Right, spec, state, rhsPre);
        if (rhsPre.Count == 0)
            return $"({lhs} {binary.OperatorToken.Text} {rhs})";
        var condTemp = state.NextTemp("c2c_cond");
        pre.Add($"bool {condTemp} = {lhs};");
        var guard = binary.IsKind(SyntaxKind.LogicalAndExpression) ? condTemp : $"!{condTemp}";
        pre.Add($"if ({guard}) {{ {string.Join(" ", rhsPre)} {condTemp} = ({rhs}); }}");
        return condTemp;
    }

    private string LowerConcreteBinaryOp(
        SyntaxKind kind,
        string opText,
        Location location,
        ITypeSymbol? resultType,
        ITypeSymbol? leftType,
        ITypeSymbol? rightType,
        string left,
        string right,
        EmitState state,
        List<string> pre)
    {
        var opType = IsFloatingType(resultType) ? resultType : IsFloatingType(leftType) ? leftType : IsFloatingType(rightType) ? rightType : resultType ?? leftType;
        if (IsFloatingType(opType))
            return LowerFloatingBinary(kind, left, right, opType!.SpecialType == SpecialType.System_Double, opText);
        if (opType is not null && CudaMarkedMethodTranspiler.IsIntegralType(opType))
            return LowerConcreteIntegerBinary(kind, opText, location, opType, left, right, state, pre);
        return $"({left} {opText} {right})";
    }

    private string LowerConcreteIntegerBinary(
        SyntaxKind kind,
        string opText,
        Location location,
        ITypeSymbol intType,
        string left,
        string right,
        EmitState state,
        List<string> pre)
    {
        var is64 = intType.SpecialType is SpecialType.System_Int64 or SpecialType.System_UInt64;
        var isSigned = IsSignedNumericType(intType);
        if (kind is SyntaxKind.DivideExpression or SyntaxKind.ModuloExpression)
        {
            var needsSignedMinCheck = intType.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64;
            var divExpr = EmitGuardedDivRem(location, kind == SyntaxKind.DivideExpression, intType, is64, needsSignedMinCheck, left, right, state, pre);
            if (intType.SpecialType == SpecialType.System_SByte)
            {
                context.UsesIntHelpers = true;
                return $"csharp2cuda_i8_from_bits((unsigned int){divExpr})";
            }
            if (intType.SpecialType == SpecialType.System_Int16)
            {
                context.UsesIntHelpers = true;
                return $"csharp2cuda_i16_from_bits((unsigned int){divExpr})";
            }
            return divExpr;
        }
        if (kind is SyntaxKind.AddExpression or SyntaxKind.SubtractExpression or SyntaxKind.MultiplyExpression)
            return LowerConcreteIntegerAddSubMul(kind, opText, intType, isSigned, is64, left, right);
        var p = isSigned ? (is64 ? "i64" : "i32") : (is64 ? "u64" : "u32");
        if (kind is SyntaxKind.LeftShiftExpression or SyntaxKind.RightShiftExpression or SyntaxKind.UnsignedRightShiftExpression)
        {
            context.UsesIntHelpers = true;
            var shiftFn = kind == SyntaxKind.LeftShiftExpression
                ? "shl"
                : kind == SyntaxKind.RightShiftExpression ? "shr" : (isSigned ? "ushr" : "shr");
            return $"csharp2cuda_{p}_{shiftFn}({left}, {right})";
        }
        return $"({left} {opText} {right})";
    }

    private string LowerConcreteIntegerAddSubMul(
        SyntaxKind kind,
        string opText,
        ITypeSymbol intType,
        bool isSigned,
        bool is64,
        string left,
        string right)
    {
        if (!isSigned)
        {
            if (intType.SpecialType is SpecialType.System_Byte or SpecialType.System_UInt16)
                return $"(({FormatSpecialCudaType(intType)})((unsigned int)({left}) {opText} (unsigned int)({right})))";
            return $"({left} {opText} {right})";
        }
        context.UsesIntHelpers = true;
        var arith = kind == SyntaxKind.AddExpression ? "add" : kind == SyntaxKind.SubtractExpression ? "sub" : "mul";
        if (intType.SpecialType == SpecialType.System_SByte)
            return $"csharp2cuda_i8_from_bits((unsigned int)csharp2cuda_i32_{arith}((int)({left}), (int)({right})))";
        if (intType.SpecialType == SpecialType.System_Int16)
            return $"csharp2cuda_i16_from_bits((unsigned int)csharp2cuda_i32_{arith}((int)({left}), (int)({right})))";
        return $"csharp2cuda_{(is64 ? "i64" : "i32")}_{arith}({left}, {right})";
    }

    private string LowerGenericPrefix(
        PrefixUnaryExpressionSyntax prefix,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var operand = LowerGenericExpression(prefix.Operand, spec, state, pre);
        var type = ResolveExprType(prefix.Operand, spec);
        if (prefix.IsKind(SyntaxKind.UnaryMinusExpression) && type is not null && IsSignedNumericType(type) && !IsFloatingType(type))
        {
            context.UsesIntHelpers = true;
            return type.SpecialType switch
            {
                SpecialType.System_SByte => $"csharp2cuda_i8_from_bits(0u - (unsigned int)({operand}))",
                SpecialType.System_Int16 => $"csharp2cuda_i16_from_bits(0u - (unsigned int)({operand}))",
                SpecialType.System_Int64 => $"csharp2cuda_i64_neg({operand})",
                _ => $"csharp2cuda_i32_neg({operand})"
            };
        }
        if ((prefix.IsKind(SyntaxKind.PreIncrementExpression) || prefix.IsKind(SyntaxKind.PreDecrementExpression)) &&
            type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            context.UsesIntHelpers = true;
            var p = type.SpecialType == SpecialType.System_Int64 ? "i64" : "i32";
            var op = prefix.IsKind(SyntaxKind.PreIncrementExpression) ? "pre_inc" : "pre_dec";
            return $"csharp2cuda_{p}_{op}({operand})";
        }
        return $"({prefix.OperatorToken.Text}{operand})";
    }

    private string LowerGenericPostfix(
        PostfixUnaryExpressionSyntax postfix,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var operand = LowerGenericExpression(postfix.Operand, spec, state, pre);
        var type = ResolveExprType(postfix.Operand, spec);
        if ((postfix.IsKind(SyntaxKind.PostIncrementExpression) || postfix.IsKind(SyntaxKind.PostDecrementExpression)) &&
            type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            context.UsesIntHelpers = true;
            var p = type.SpecialType == SpecialType.System_Int64 ? "i64" : "i32";
            var op = postfix.IsKind(SyntaxKind.PostIncrementExpression) ? "post_inc" : "post_dec";
            return $"csharp2cuda_{p}_{op}({operand})";
        }
        return $"({operand}{postfix.OperatorToken.Text})";
    }

    private string LowerGenericAssignment(
        AssignmentExpressionSyntax assign,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var leftType = ResolveExprType(assign.Left, spec)!;
        if (assign.IsKind(SyntaxKind.SimpleAssignmentExpression))
        {
            var lhs = LowerGenericExpression(assign.Left, spec, state, pre);
            var rhs = LowerGenericConvertedExpression(assign.Right, leftType, spec, state, pre);
            return $"{lhs} = {rhs}";
        }
        var rightType = ResolveExprType(assign.Right, spec) ?? leftType;
        var rawLeft = LowerGenericExpression(assign.Left, spec, state, pre);
        var rawRight = LowerGenericExpression(assign.Right, spec, state, pre);
        var (binKind, opText) = MapCompoundAssignKind(assign.Kind());
        var computed = LowerConcreteBinaryOp(binKind, opText, assign.GetLocation(), leftType, leftType, rightType, rawLeft, rawRight, state, pre);
        return $"{rawLeft} = {computed}";
    }

    private static (SyntaxKind BinKind, string OpText) MapCompoundAssignKind(SyntaxKind assignKind) =>
        assignKind switch
        {
            SyntaxKind.AddAssignmentExpression => (SyntaxKind.AddExpression, "+"),
            SyntaxKind.SubtractAssignmentExpression => (SyntaxKind.SubtractExpression, "-"),
            SyntaxKind.MultiplyAssignmentExpression => (SyntaxKind.MultiplyExpression, "*"),
            SyntaxKind.DivideAssignmentExpression => (SyntaxKind.DivideExpression, "/"),
            SyntaxKind.ModuloAssignmentExpression => (SyntaxKind.ModuloExpression, "%"),
            SyntaxKind.AndAssignmentExpression => (SyntaxKind.BitwiseAndExpression, "&"),
            SyntaxKind.OrAssignmentExpression => (SyntaxKind.BitwiseOrExpression, "|"),
            SyntaxKind.ExclusiveOrAssignmentExpression => (SyntaxKind.ExclusiveOrExpression, "^"),
            SyntaxKind.LeftShiftAssignmentExpression => (SyntaxKind.LeftShiftExpression, "<<"),
            SyntaxKind.RightShiftAssignmentExpression => (SyntaxKind.RightShiftExpression, ">>"),
            SyntaxKind.UnsignedRightShiftAssignmentExpression => (SyntaxKind.UnsignedRightShiftExpression, ">>>"),
            _ => (SyntaxKind.None, "=")
        };

    private string LowerGenericConditional(
        ConditionalExpressionSyntax cond,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var condition = LowerGenericExpression(cond.Condition, spec, state, pre);
        var truePre = new List<string>();
        var falsePre = new List<string>();
        var resultType = ResolveExprType(cond, spec)!;
        var whenTrue = LowerGenericConvertedExpression(cond.WhenTrue, resultType, spec, state, truePre);
        var whenFalse = LowerGenericConvertedExpression(cond.WhenFalse, resultType, spec, state, falsePre);
        if (truePre.Count == 0 && falsePre.Count == 0)
            return $"(({condition}) ? ({whenTrue}) : ({whenFalse}))";
        var tmp = state.NextTemp("c2c_sel");
        pre.Add($"{FormatGenericType(resultType, spec.TypeMap)} {tmp} = {{}};");
        pre.Add($"if ({condition}) {{ {string.Join(" ", truePre)} {tmp} = {whenTrue}; }} else {{ {string.Join(" ", falsePre)} {tmp} = {whenFalse}; }}");
        return tmp;
    }

    private string LowerGenericCast(
        CastExpressionSyntax cast,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var target = SubstituteType(spec.Model.GetTypeInfo(cast.Type).Type!, spec.TypeMap, context.Compilation);
        var operand = LowerGenericExpression(cast.Expression, spec, state, pre);
        var source = ResolveExprType(cast.Expression, spec);
        if (source is not null && target.SpecialType != SpecialType.None && source.SpecialType != SpecialType.None)
            return ConvertValueToType(operand, source, target);
        return $"(({FormatGenericType(target, spec.TypeMap)})({operand}))";
    }

    private string LowerGenericElementAccess(
        ElementAccessExpressionSyntax elem,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var baseExpr = LowerGenericExpression(elem.Expression, spec, state, pre);
        var baseType = ResolveExprType(elem.Expression, spec);
        if (baseType is IArrayTypeSymbol { Rank: 2 } && elem.ArgumentList.Arguments.Count == 2)
        {
            var y = LowerGenericExpression(elem.ArgumentList.Arguments[0].Expression, spec, state, pre);
            var x = LowerGenericExpression(elem.ArgumentList.Arguments[1].Expression, spec, state, pre);
            return $"{baseExpr}[(long long)({y}) * {baseExpr}_columns + ({x})]";
        }
        var idx = LowerGenericExpression(elem.ArgumentList.Arguments[0].Expression, spec, state, pre);
        return $"{baseExpr}[{idx}]";
    }

    private string LowerGenericMemberAccess(
        MemberAccessExpressionSyntax member,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var memberName = member.Name.Identifier.ValueText;
        if (IsStaticAbstractTypeParameterMember(member, spec.Model, spec.TypeMap, out _, out var concreteType))
        {
            if (TryResolveStaticAbstractProperty(memberName, concreteType, out var staticExpr))
                return staticExpr;
            return LowerUserStaticAbstractProperty(member, concreteType, spec, state);
        }
        var targetType = ResolveExprType(member.Expression, spec);
        var target = LowerGenericExpression(member.Expression, spec, state, pre);
        if (string.Equals(memberName, "Length", StringComparison.Ordinal) &&
            (targetType is IArrayTypeSymbol || CudaMarkedMethodTranspiler.IsSequenceType(targetType, out _)))
        {
            return $"{target}_length";
        }
        if (IsUserInterface(targetType) && targetType is INamedTypeSymbol iface &&
            spec.Model.GetSymbolInfo(member).Symbol is IPropertySymbol ifaceProp)
        {
            return LowerInterfacePropertyGet(iface, ifaceProp, target, member.Expression, member.GetLocation(), spec.TypeMap, state, pre);
        }
        if (IsUserObjectType(targetType))
        {
            var op = IsHeapClass(targetType, context) ? "->" : ".";
            return $"{target}{op}{memberName}";
        }
        return $"{target}.{memberName}";
    }

    private string LowerUserStaticAbstractProperty(
        MemberAccessExpressionSyntax member,
        ITypeSymbol concreteType,
        GenericSpecializationPlan spec,
        EmitState state)
    {
        if (concreteType is INamedTypeSymbol concreteNamed &&
            spec.Model.GetSymbolInfo(member).Symbol is IPropertySymbol ifaceProp &&
            FindInterfacePropertyImplementation(concreteNamed, ifaceProp) is { } implProp &&
            implProp.GetMethod is { } getter &&
            context.Methods.TryGetValue(getter, out var getterPlan))
        {
            var args = new List<string>();
            AppendObjectExtraArgs(args, getterPlan.UsesMemoryArena, getterPlan.UsesError, state);
            return $"{getterPlan.EmittedName}({string.Join(", ", args)})";
        }
        context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            member.GetLocation(),
            $"{concreteType.Name}.{member.Name.Identifier.ValueText}",
            "unsupported static abstract property",
            "Use a supported numeric or concrete static property"));
        return "0";
    }

    private string LowerGenericInvocation(
        InvocationExpressionSyntax inv,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        if (IsStaticAbstractTypeParameterCall(inv, spec.Model, spec.TypeMap, out _, out var concreteType, out var staticMethod))
            return LowerGenericStaticAbstractCall(inv, staticMethod, concreteType, spec, state, pre);
        if (spec.Model.GetSymbolInfo(inv).Symbol is not IMethodSymbol method)
            return "0";
        if (inv.Expression is MemberAccessExpressionSyntax ma &&
            !method.IsStatic &&
            ResolveExprType(ma.Expression, spec) is { } recvType)
        {
            if (TryLowerNumericInstanceCall(method, recvType, ma.Expression, inv, spec, state, pre, out var numCall))
                return numCall;
            if (IsUserInterface(recvType) && recvType is INamedTypeSymbol iface)
                return LowerInterfaceMethodCallFromSyntax(iface, method, ma.Expression, inv, spec, state, pre);
            if (IsUserObjectType(recvType) && recvType is INamedTypeSymbol concreteRecv)
                return LowerMonomorphizedObjectCall(concreteRecv, method, ma.Expression, inv, spec, state, pre);
        }
        var catalog = GetCatalog(context);
        if (catalog.GenericCallTargets.TryGetValue((spec.OriginalDefinition, spec.SpecializationKey, inv), out var nestedSpec))
            return LowerMonomorphizedCall(nestedSpec, inv, spec, state, pre);
        return LowerInvocation(inv, state, pre);
    }

    private string LowerGenericStaticAbstractCall(
        InvocationExpressionSyntax inv,
        IMethodSymbol staticMethod,
        ITypeSymbol concreteType,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var args = new List<string>(inv.ArgumentList.Arguments.Count);
        var argTypes = new List<ITypeSymbol>(inv.ArgumentList.Arguments.Count);
        foreach (var arg in inv.ArgumentList.Arguments)
        {
            args.Add(LowerGenericExpression(arg.Expression, spec, state, pre));
            argTypes.Add(ResolveExprType(arg.Expression, spec) ?? concreteType);
        }
        if (TryResolveStaticAbstractCall(
            staticMethod,
            concreteType,
            args,
            argTypes,
            inv.GetLocation(),
            spec.ConstructedMethod,
            context,
            state.NextTemp,
            code => BuildErrorActionStatement(state, code),
            out var lowering))
        {
            ApplyStaticAbstractFlags(lowering, state);
            foreach (var line in lowering.Preamble)
                pre.Add(line);
            return lowering.Expression;
        }
        if (concreteType is INamedTypeSymbol concreteNamed &&
            FindInterfaceMethodImplementation(concreteNamed, staticMethod) is { } implMethod)
        {
            if (context.Methods.TryGetValue(implMethod, out var implPlan))
            {
                AppendObjectExtraArgs(args, implPlan.UsesMemoryArena, implPlan.UsesError, state);
                return $"{implPlan.EmittedName}({string.Join(", ", args)})";
            }
            var fallback = $"{SanitizeIdentifier(concreteNamed.Name)}_{SanitizeIdentifier(implMethod.Name)}";
            return $"{fallback}({string.Join(", ", args)})";
        }
        context.RefuseMethod(staticMethod, spec.ConstructedMethod, inv.GetLocation(), "unsupported static abstract generic math method", "Use a supported exact numeric operation");
        return "0";
    }

    private void ApplyStaticAbstractFlags(StaticAbstractLowering lowering, EmitState state)
    {
        if (lowering.UsesError)
            state.Method.UsesError = true;
        if (lowering.UsesIntHelpers)
            context.UsesIntHelpers = true;
        if (lowering.UsesFloatCompareHelpers)
            context.UsesFloatCompareHelpers = true;
        if (lowering.UsesFloatMinMaxHelpers)
            context.UsesFloatMinMaxHelpers = true;
        if (lowering.UsesFloatToIntHelpers)
            context.UsesFloatToIntHelpers = true;
    }

    private bool TryLowerNumericInstanceCall(
        IMethodSymbol method,
        ITypeSymbol recvType,
        ExpressionSyntax recvExpr,
        InvocationExpressionSyntax inv,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        rendered = string.Empty;
        if (!IsSupportedNumericType(recvType) || inv.ArgumentList.Arguments.Count != 1)
            return false;
        if (string.Equals(method.Name, "Equals", StringComparison.Ordinal))
        {
            var a = LowerGenericExpression(recvExpr, spec, state, pre);
            var b = LowerGenericExpression(inv.ArgumentList.Arguments[0].Expression, spec, state, pre);
            if (IsFloatingType(recvType))
            {
                context.UsesFloatCompareHelpers = true;
                var p = recvType.SpecialType == SpecialType.System_Double ? "f64" : "f32";
                rendered = $"csharp2cuda_{p}_equals({a}, {b})";
                return true;
            }
            rendered = $"(({a}) == ({b}))";
            return true;
        }
        if (string.Equals(method.Name, "CompareTo", StringComparison.Ordinal))
        {
            var a = LowerGenericExpression(recvExpr, spec, state, pre);
            var b = LowerGenericExpression(inv.ArgumentList.Arguments[0].Expression, spec, state, pre);
            if (IsFloatingType(recvType))
            {
                context.UsesFloatCompareHelpers = true;
                var p = recvType.SpecialType == SpecialType.System_Double ? "f64" : "f32";
                rendered = $"csharp2cuda_{p}_compare_to({a}, {b})";
                return true;
            }
            var cType = FormatSpecialCudaType(recvType);
            var ta = state.NextTemp("c2c_cmp_a");
            var tb = state.NextTemp("c2c_cmp_b");
            pre.Add($"{cType} {ta} = {a};");
            pre.Add($"{cType} {tb} = {b};");
            rendered = $"(({ta} < {tb}) ? -1 : (({ta} > {tb}) ? 1 : 0))";
            return true;
        }
        return false;
    }

    private string LowerMonomorphizedObjectCall(
        INamedTypeSymbol concreteRecv,
        IMethodSymbol method,
        ExpressionSyntax recvExpr,
        InvocationExpressionSyntax inv,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var impl = method.ContainingType?.TypeKind == TypeKind.Interface
            ? FindInterfaceMethodImplementation(concreteRecv, method)
            : method;
        var rawRecv = LowerGenericExpression(recvExpr, spec, state, pre);
        var ptr = BindMonomorphizedReceiverPtr(concreteRecv, rawRecv, recvExpr, inv.GetLocation(), spec, state, pre);
        var callArgs = new List<string> { ptr };
        foreach (var arg in inv.ArgumentList.Arguments)
            callArgs.Add(LowerGenericExpression(arg.Expression, spec, state, pre));
        if (impl is not null && context.Methods.TryGetValue(impl, out var targetPlan))
        {
            AppendObjectExtraArgs(callArgs, targetPlan.UsesMemoryArena, targetPlan.UsesError, state);
            return $"{targetPlan.EmittedName}({string.Join(", ", callArgs)})";
        }
        var fallbackName = $"{SanitizeIdentifier(concreteRecv.Name)}_{SanitizeIdentifier(impl?.Name ?? method.Name)}";
        return $"{fallbackName}({string.Join(", ", callArgs)})";
    }

    private string BindMonomorphizedReceiverPtr(
        INamedTypeSymbol concreteRecv,
        string rawRecv,
        ExpressionSyntax recvExpr,
        Location location,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        if (IsHeapClass(concreteRecv, context))
        {
            var bound = BindReceiverTemp(rawRecv, FormatType(concreteRecv), recvExpr, state, pre);
            EmitInterfaceNullGuard(bound, location, state, pre);
            return bound;
        }
        if (IsAddressableStructExpr(recvExpr))
            return $"&({rawRecv})";
        var tmp = state.NextTemp("c2c_recv");
        pre.Add($"{FormatGenericType(concreteRecv, spec.TypeMap)} {tmp} = {rawRecv};");
        return $"&({tmp})";
    }

    private static bool IsAddressableStructExpr(ExpressionSyntax expr)
    {
        while (expr is ParenthesizedExpressionSyntax paren)
            expr = paren.Expression;
        return expr is IdentifierNameSyntax or ElementAccessExpressionSyntax or ThisExpressionSyntax;
    }

    private string LowerMonomorphizedCall(
        GenericSpecializationPlan target,
        InvocationExpressionSyntax inv,
        GenericSpecializationPlan callerSpec,
        EmitState state,
        List<string> pre)
    {
        var args = new List<string>();
        var idx = 0;
        foreach (var arg in inv.ArgumentList.Arguments)
        {
            if (idx >= target.Parameters.Length)
                break;
            var param = target.Parameters[idx++];
            var lowered = LowerGenericConvertedExpression(arg.Expression, param.ElementType, callerSpec, state, pre);
            AppendUserCallArg(param.Kind, arg.Expression, lowered, state, args);
        }
        if (target.UsesError)
            state.Method.UsesError = true;
        if (target.UsesMemoryArena)
            state.Method.UsesMemoryArena = true;
        if (target.UsesNullable)
            state.Method.UsesNullable = true;
        AppendObjectExtraArgs(args, target.UsesMemoryArena, target.UsesError, state);
        return $"{target.EmittedName}({string.Join(", ", args)})";
    }

    internal string EmitInterfaceMethodDispatch(
        INamedTypeSymbol iface,
        IMethodSymbol ifaceMethod,
        string objExpr,
        IReadOnlyList<string> rawArgs,
        Location location,
        MarkedMethodPlan caller,
        out bool usesError)
    {
        var body = new StringBuilder();
        var state = new EmitState(caller, body, BuildReservedNames(caller));
        var pre = new List<string>();
        var resultExpr = LowerInterfaceMethodCallCore(
            iface, ifaceMethod, objExpr, null, rawArgs, location,
            ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol>.Empty, state, pre);
        EmitPre(pre, state, string.Empty);
        if (!string.IsNullOrEmpty(resultExpr))
            body.Append(resultExpr);
        usesError = state.Method.UsesError;
        return body.ToString();
    }

    private string LowerInterfaceMethodCallFromSyntax(
        INamedTypeSymbol iface,
        IMethodSymbol ifaceMethod,
        ExpressionSyntax recvExpr,
        InvocationExpressionSyntax inv,
        GenericSpecializationPlan spec,
        EmitState state,
        List<string> pre)
    {
        var rawRecv = LowerGenericExpression(recvExpr, spec, state, pre);
        var rawArgs = new List<string>(inv.ArgumentList.Arguments.Count);
        foreach (var arg in inv.ArgumentList.Arguments)
            rawArgs.Add(LowerGenericExpression(arg.Expression, spec, state, pre));
        return LowerInterfaceMethodCallCore(iface, ifaceMethod, rawRecv, recvExpr, rawArgs, inv.GetLocation(), spec.TypeMap, state, pre);
    }

    private string LowerInterfaceMethodCallCore(
        INamedTypeSymbol iface,
        IMethodSymbol ifaceMethod,
        string rawObjExpr,
        ExpressionSyntax? recvSyntax,
        IReadOnlyList<string> rawArgs,
        Location location,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> typeMap,
        EmitState state,
        List<string> pre)
    {
        var dispatchPlan = RegisterUserInterface(iface, context);
        var obj = BindReceiverTemp(rawObjExpr, $"{dispatchPlan.CudaHandleName}*", recvSyntax, state, pre);
        EmitInterfaceNullGuard(obj, location, state, pre);
        var isVoid = ifaceMethod.ReturnsVoid;
        var tmp = isVoid ? string.Empty : state.NextTemp("c2c_iface");
        if (!isVoid)
            pre.Add($"{FormatGenericType(ifaceMethod.ReturnType, typeMap)} {tmp} = {{}};");
        pre.Add($"switch ({obj}->type)");
        pre.Add("{");
        foreach (var implInfo in dispatchPlan.Implementers)
            AppendInterfaceMethodCase(implInfo, ifaceMethod, obj, rawArgs, isVoid, tmp, state, pre);
        pre.Add("}");
        return tmp;
    }

    private void AppendInterfaceMethodCase(
        InterfaceImplementerPlan implInfo,
        IMethodSymbol ifaceMethod,
        string obj,
        IReadOnlyList<string> rawArgs,
        bool isVoid,
        string tmp,
        EmitState state,
        List<string> pre)
    {
        var impl = FindInterfaceMethodImplementation(implInfo.ConcreteType, ifaceMethod);
        if (impl is null)
            return;
        var selfArg = implInfo.IsValueType
            ? $"&((({implInfo.BoxStructName}*)({obj}))->value)"
            : $"({implInfo.CudaName}*)({obj})";
        var callArgs = new List<string>(rawArgs.Count + 4) { selfArg };
        for (var i = 0; i < rawArgs.Count; i++)
            callArgs.Add(rawArgs[i]);
        string emittedName;
        if (context.Methods.TryGetValue(impl, out var implPlan))
        {
            emittedName = implPlan.EmittedName;
            AppendObjectExtraArgs(callArgs, implPlan.UsesMemoryArena, implPlan.UsesError, state);
        }
        else
        {
            emittedName = $"{implInfo.CudaName}_{SanitizeIdentifier(impl.Name)}";
        }
        var call = $"{emittedName}({string.Join(", ", callArgs)})";
        pre.Add(isVoid ? $"    case {implInfo.DispatchTag}: {call}; break;" : $"    case {implInfo.DispatchTag}: {tmp} = {call}; break;");
    }

    private string LowerInterfacePropertyGet(
        INamedTypeSymbol iface,
        IPropertySymbol ifaceProp,
        string rawObjExpr,
        ExpressionSyntax? recvSyntax,
        Location location,
        ImmutableDictionary<ITypeParameterSymbol, ITypeSymbol> typeMap,
        EmitState state,
        List<string> pre)
    {
        var dispatchPlan = RegisterUserInterface(iface, context);
        var obj = BindReceiverTemp(rawObjExpr, $"{dispatchPlan.CudaHandleName}*", recvSyntax, state, pre);
        EmitInterfaceNullGuard(obj, location, state, pre);
        var tmp = state.NextTemp("c2c_iprop");
        pre.Add($"{FormatGenericType(ifaceProp.Type, typeMap)} {tmp} = {{}};");
        pre.Add($"switch ({obj}->type)");
        pre.Add("{");
        foreach (var implInfo in dispatchPlan.Implementers)
            AppendInterfacePropertyCase(implInfo, ifaceProp, obj, tmp, state, pre);
        pre.Add("}");
        return tmp;
    }

    private void AppendInterfacePropertyCase(
        InterfaceImplementerPlan implInfo,
        IPropertySymbol ifaceProp,
        string obj,
        string tmp,
        EmitState state,
        List<string> pre)
    {
        var implProp = FindInterfacePropertyImplementation(implInfo.ConcreteType, ifaceProp);
        if (implProp is null)
            return;
        var selfArg = implInfo.IsValueType
            ? $"&((({implInfo.BoxStructName}*)({obj}))->value)"
            : $"({implInfo.CudaName}*)({obj})";
        string expr;
        if (context.PropertyPlans.TryGetValue(implProp, out var propPlan) && propPlan.GetterName is { } gn)
        {
            var args = new List<string> { selfArg };
            AppendObjectExtraArgs(args, propPlan.UsesMemoryArena, propPlan.UsesError, state);
            expr = $"{gn}({string.Join(", ", args)})";
        }
        else
        {
            expr = implInfo.IsValueType
                ? $"((({implInfo.BoxStructName}*)({obj}))->value.{implProp.Name})"
                : $"(({implInfo.CudaName}*)({obj}))->{implProp.Name}";
        }
        pre.Add($"    case {implInfo.DispatchTag}: {tmp} = {expr}; break;");
    }

    internal string EmitBoxStructToInterface(
        INamedTypeSymbol iface,
        INamedTypeSymbol structType,
        string valueExpr,
        Location location,
        MarkedMethodPlan caller)
    {
        var body = new StringBuilder();
        var state = new EmitState(caller, body, BuildReservedNames(caller));
        var pre = new List<string>();
        var handle = EmitInterfaceConversion(iface, structType, valueExpr, location, state, pre);
        EmitPre(pre, state, string.Empty);
        body.Append(handle);
        return body.ToString();
    }

    private string EmitInterfaceConversion(
        INamedTypeSymbol iface,
        INamedTypeSymbol concreteType,
        string valueExpr,
        Location location,
        EmitState state,
        List<string> pre)
    {
        var dispatchPlan = RegisterUserInterface(iface, context);
        if (!dispatchPlan.ImplementersByType.TryGetValue(concreteType, out var implInfo))
            return $"(({dispatchPlan.CudaHandleName}*)({valueExpr}))";
        if (!implInfo.IsValueType)
            return $"(({dispatchPlan.CudaHandleName}*)({valueExpr}))";

        state.Method.UsesMemoryArena = true;
        state.Method.UsesError = true;
        context.UsesMemoryArena = true;
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for interface boxing.");
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var boxPtr = state.NextTemp("c2c_box");
        pre.Add($"{implInfo.BoxStructName}* {boxPtr} = csharp2cuda_new<{implInfo.BoxStructName}>(memory, memory_length, {memUsed}, 1, error, {oomCode});");
        pre.Add($"if ({boxPtr} == nullptr) {BuildErrorActionStatement(state, oomCode)}");
        pre.Add($"{boxPtr}->type = {implInfo.DispatchTag};");
        pre.Add($"{boxPtr}->value = {valueExpr};");
        return $"(({dispatchPlan.CudaHandleName}*)({boxPtr}))";
    }

    private ITypeSymbol? ResolveExprType(ExpressionSyntax expr, GenericSpecializationPlan spec)
    {
        var raw = spec.Model.GetTypeInfo(expr).Type;
        return raw is null ? null : SubstituteType(raw, spec.TypeMap, context.Compilation);
    }
}
