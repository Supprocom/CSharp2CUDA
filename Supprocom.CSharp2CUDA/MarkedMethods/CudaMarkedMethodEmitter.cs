using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal sealed class CudaMarkedMethodEmitter(MarkedContext context)
{
    private readonly StringBuilder builder = new();
    private readonly string nl = context.Options.NewLine;

    public (string Source, ImmutableArray<CudaSourceMapEntry> SourceMap) Emit()
    {
        // First pass: render method bodies so all error codes and helper flags are discovered.
        foreach (var method in context.Methods.Values)
            RenderMethod(method);

        EmitHelpers();
        EmitStructs();
        EmitLiteralStatics();
        EmitPrototypes();
        EmitDefinitions();
        return (builder.ToString().TrimEnd('\r', '\n'), []);
    }

    public ImmutableArray<CudaManifestParameter> BuildKernelManifestParameters(MarkedMethodPlan method) =>
        BuildParameterList(method)
            .Select(static p => new CudaManifestParameter(p.Type, p.Name))
            .ToImmutableArray();

    private void EmitHelpers()
    {
        builder.Append("static __device__ __forceinline__ long long csharp2cuda_thread() { return (long long)blockIdx.x * blockDim.x + threadIdx.x; }").Append(nl);
        builder.Append("static __device__ __forceinline__ long long csharp2cuda_threads() { return (long long)gridDim.x * blockDim.x; }").Append(nl).Append(nl);
        if (context.UsesError)
        {
            builder.Append("struct csharp2cuda_error { int code; long long step; long long value0; long long value1; };").Append(nl);
            builder.Append("static __device__ __forceinline__ void csharp2cuda_throw(csharp2cuda_error* error, int code, long long step = 0, long long value0 = 0, long long value1 = 0) { if (error != nullptr && error->code == 0) { error->code = code; error->step = step; error->value0 = value0; error->value1 = value1; } }").Append(nl).Append(nl);
        }
        if (context.UsesNullable)
        {
            builder.Append("template <typename T> struct csharp2cuda_nullable { bool has_value; T value; };").Append(nl).Append(nl);
        }
    }

    private void EmitStructs()
    {
        foreach (ref readonly var structure in CollectionsMarshal.AsSpan(context.Structs))
        {
            builder.Append("struct ").Append(structure.Name).Append(nl).Append('{').Append(nl);
            foreach (var field in structure.GetMembers().OfType<IFieldSymbol>().Where(static f => !f.IsStatic))
                builder.Append("    ").Append(FormatType(field.Type)).Append(' ').Append(field.Name).Append(';').Append(nl);
            foreach (var prop in structure.GetMembers().OfType<IPropertySymbol>().Where(static p => !p.IsStatic && p.GetMethod is not null))
            {
                var hasBacking = structure.GetMembers().OfType<IFieldSymbol>()
                    .Any(f => SymbolEqualityComparer.Default.Equals(f.AssociatedSymbol, prop));
                if (hasBacking)
                    builder.Append("    ").Append(FormatType(prop.Type)).Append(' ').Append(prop.Name).Append(';').Append(nl);
            }
            builder.Append("};").Append(nl).Append(nl);
        }
    }

    private void EmitLiteralStatics()
    {
        foreach (var entry in context.Statics.Values.Where(static s => s.Kind == MarkedStaticKind.LiteralDeviceConst))
        {
            builder.Append("__device__ const ")
                .Append(FormatType(entry.ElementType))
                .Append(' ')
                .Append(entry.CudaName)
                .Append('[')
                .Append(entry.Length)
                .Append("] = { ")
                .Append(string.Join(", ", entry.LiteralValues))
                .Append(" };")
                .Append(nl)
                .Append(nl);
        }
    }

    private void EmitPrototypes()
    {
        foreach (var method in context.Methods.Values.Where(static m => !m.IsEntryPoint))
            builder.Append("__device__ ").Append(FormatReturnType(method)).Append(' ').Append(method.EmittedName).Append('(').Append(FormatParams(method)).Append(");").Append(nl);
        if (context.Methods.Values.Any(static m => !m.IsEntryPoint))
            builder.Append(nl);
    }

    private void EmitDefinitions()
    {
        foreach (var method in context.Methods.Values.Where(static m => !m.IsEntryPoint))
        {
            builder.Append("__device__ ").Append(FormatReturnType(method)).Append(' ').Append(method.EmittedName).Append('(').Append(FormatParams(method)).Append(')').Append(nl);
            builder.Append('{').Append(nl).Append(method.RenderedBody).Append('}').Append(nl).Append(nl);
        }
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(context.EntryPoints))
        {
            builder.Append(BuildKernelHeader(entry));
            builder.Append("extern \"C\" __global__ void ").Append(entry.EmittedName).Append('(').Append(FormatParams(entry)).Append(')').Append(nl);
            builder.Append('{').Append(nl);
            builder.Append("    if (csharp2cuda_thread() != 0) return;").Append(nl);
            builder.Append(entry.RenderedBody);
            builder.Append('}').Append(nl).Append(nl);
        }
    }

    private string BuildKernelHeader(MarkedMethodPlan method)
    {
        var sb = new StringBuilder();
        var span = method.Syntax.GetLocation().GetLineSpan();
        var file = Path.GetFileName(span.Path);
        if (string.IsNullOrEmpty(file))
            file = "input.cs";
        var line = span.StartLinePosition.Line + 1;
        sb.Append("// ").Append(method.Symbol.Name).Append(", ").Append(file).Append(" line ").Append(line).Append(nl);
        sb.Append("//   execution: single-thread (Slice 2A); loop verdicts reported via CS2CUDA052-CS2CUDA054").Append(nl);
        foreach (var s in method.UsedStatics.Where(static x => x.Kind != MarkedStaticKind.LiteralDeviceConst))
            sb.Append("//   ").Append(s.CudaName).Append(": contents of ").Append(s.SourceDisplay).Append(nl);
        if (method.ReturnKind == MarkedReturnKind.Sequence)
        {
            sb.Append("//   result: room for returned elements, valid if error stays zero").Append(nl);
            sb.Append("//   result_count: the length of C#'s array or list").Append(nl);
        }
        else if (method.ReturnKind == MarkedReturnKind.Scalar)
        {
            sb.Append("//   result: returned value, valid if error stays zero").Append(nl);
        }
        else if (method.ReturnKind == MarkedReturnKind.Tuple)
        {
            sb.Append("//   result: tuple fields ").Append(string.Join(", ", method.TupleFields.Select(static f => "result_" + f.Name))).Append(nl);
        }
        if (context.UsesError && method.UsesError)
        {
            sb.Append("//   error: starts at zero");
            foreach (var err in context.Errors)
                sb.Append(". ").Append(err.Code).Append(" = ").Append(err.ExceptionName).Append(", line ").Append(err.Line);
            sb.Append(nl);
        }
        return sb.ToString();
    }

    private string FormatReturnType(MarkedMethodPlan method) =>
        method.IsEntryPoint ? "void" : FormatType(method.Symbol.ReturnType);

    private string FormatParams(MarkedMethodPlan method) =>
        string.Join(", ", BuildParameterList(method).Select(static p => $"{p.Type} {p.Name}"));

    private List<(string Type, string Name)> BuildParameterList(MarkedMethodPlan method)
    {
        var list = new List<(string, string)>();
        foreach (var param in method.Parameters)
            AddParamSignature(param, list);
        foreach (ref readonly var s in CollectionsMarshal.AsSpan(method.UsedStatics))
        {
            if (s.Kind == MarkedStaticKind.ComputedParameter)
            {
                list.Add(($"const {FormatType(s.ElementType)}*", s.CudaName));
                list.Add(("int", s.CudaName + "_length"));
            }
            else if (s.Kind == MarkedStaticKind.WrittenParameter)
            {
                list.Add(($"{FormatType(s.ElementType)}*", s.CudaName));
                if (s.IsArray)
                    list.Add(("int", s.CudaName + "_length"));
            }
        }
        if (method.IsEntryPoint)
        {
            switch (method.ReturnKind)
            {
                case MarkedReturnKind.Scalar:
                    list.Add(($"{FormatType(method.ReturnElementType!)}*", "result"));
                    break;
                case MarkedReturnKind.Sequence:
                    list.Add(($"{FormatType(method.ReturnElementType!)}*", "result"));
                    list.Add(("int", "result_length"));
                    list.Add(("int*", "result_count"));
                    break;
                case MarkedReturnKind.Tuple:
                    foreach (var field in method.TupleFields)
                        list.Add(($"{FormatType(field.Type)}*", "result_" + field.Name));
                    break;
            }
        }
        if (context.UsesError && (method.UsesError || method.IsEntryPoint))
            list.Add(("csharp2cuda_error*", "error"));
        return list;
    }

    private void AddParamSignature(MarkedParam param, List<(string, string)> list)
    {
        var elem = FormatType(param.ElementType);
        switch (param.Kind)
        {
            case MarkedParamKind.ReadOnlySequence:
                list.Add(($"const {elem}*", param.Name));
                list.Add(("int", param.Name + "_length"));
                break;
            case MarkedParamKind.WritableSequence:
                list.Add(($"{elem}*", param.Name));
                list.Add(("int", param.Name + "_length"));
                break;
            case MarkedParamKind.WritableList:
                list.Add(($"{elem}*", param.Name));
                list.Add(("int", param.Name + "_length"));
                list.Add(("int*", param.Name + "_count"));
                break;
            case MarkedParamKind.Array2D:
                var prefix = param.IsReadOnly ? "const " : string.Empty;
                list.Add(($"{prefix}{elem}*", param.Name));
                list.Add(("int", param.Name + "_rows"));
                list.Add(("int", param.Name + "_columns"));
                break;
            case MarkedParamKind.RefOrOutScalar:
                list.Add(($"{elem}*", param.Name));
                break;
            default:
                list.Add((elem, param.Name));
                break;
        }
    }

    internal string FormatType(ITypeSymbol type)
    {
        if (CudaMarkedMethodTranspiler.IsNullableType(type) &&
            type is INamedTypeSymbol { TypeArguments.Length: 1 } nullable)
        {
            context.UsesNullable = true;
            return $"csharp2cuda_nullable<{FormatType(nullable.TypeArguments[0])}>";
        }
        return type.SpecialType switch
        {
            SpecialType.System_Void => "void",
            SpecialType.System_Boolean => "bool",
            SpecialType.System_SByte => "signed char",
            SpecialType.System_Byte => "unsigned char",
            SpecialType.System_Int16 => "short",
            SpecialType.System_UInt16 => "unsigned short",
            SpecialType.System_Char => "unsigned short",
            SpecialType.System_Int32 => "int",
            SpecialType.System_UInt32 => "unsigned int",
            SpecialType.System_Int64 => "long long",
            SpecialType.System_UInt64 => "unsigned long long",
            SpecialType.System_Single => "float",
            SpecialType.System_Double => "double",
            _ => type.Name
        };
    }

    private void RenderMethod(MarkedMethodPlan method)
    {
        var body = new StringBuilder();
        var state = new EmitState(method, body);
        if (method.Syntax.Body is { } block)
        {
            EmitStatements(block.Statements, state, "    ");
        }
        else if (method.Syntax.ExpressionBody?.Expression is { } expr)
        {
            var pre = new List<string>();
            var rendered = LowerExpression(expr, state, pre);
            foreach (ref readonly var p in CollectionsMarshal.AsSpan(pre))
                body.Append("    ").Append(p).Append(nl);
            EmitReturnValue(rendered, method, state, "    ");
        }
        method.RenderedBody = body.ToString();
    }

    private void EmitStatements(SyntaxList<StatementSyntax> statements, EmitState state, string indent)
    {
        foreach (var statement in statements)
            EmitStatement(statement, state, indent);
    }

    private void EmitStatement(StatementSyntax statement, EmitState state, string indent)
    {
        var pre = new List<string>();
        switch (statement)
        {
            case BlockSyntax block:
                state.Body.Append(indent).Append('{').Append(nl);
                EmitStatements(block.Statements, state, indent + "    ");
                state.Body.Append(indent).Append('}').Append(nl);
                break;
            case LockStatementSyntax lockStmt:
                state.Body.Append(indent).Append("/* lock elided: single-thread marked method */").Append(nl);
                EmitStatement(lockStmt.Statement, state, indent);
                break;
            case LocalDeclarationStatementSyntax localDecl:
                EmitLocalDeclaration(localDecl, state, indent, pre);
                break;
            case ExpressionStatementSyntax exprStmt:
                EmitExpressionStatement(exprStmt.Expression, state, indent, pre);
                break;
            case IfStatementSyntax ifStmt:
                EmitIfStatement(ifStmt, state, indent, pre);
                break;
            case ForStatementSyntax forStmt:
                EmitForStatement(forStmt, state, indent);
                break;
            case WhileStatementSyntax whileStmt:
                EmitWhileStatement(whileStmt, state, indent, pre);
                break;
            case ForEachStatementSyntax forEachStmt:
                EmitForEachStatement(forEachStmt, state, indent);
                break;
            case ReturnStatementSyntax returnStmt:
                EmitReturnStatement(returnStmt, state, indent, pre);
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
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedSyntax,
                    statement.GetLocation(),
                    statement.Kind().ToString()));
                break;
        }
    }

    private void EmitPre(List<string> pre, EmitState state, string indent)
    {
        foreach (ref readonly var line in CollectionsMarshal.AsSpan(pre))
            state.Body.Append(indent).Append(line).Append(nl);
        pre.Clear();
    }

    private void EmitLocalDeclaration(LocalDeclarationStatementSyntax localDecl, EmitState state, string indent, List<string> pre)
    {
        foreach (var variable in localDecl.Declaration.Variables)
        {
            if (state.Method.Model.GetDeclaredSymbol(variable) is not ILocalSymbol local)
                continue;
            if (variable.Initializer?.Value is ArrayCreationExpressionSyntax { Type.RankSpecifiers.Count: 1 } arrCreate &&
                arrCreate.Type.RankSpecifiers[0].Sizes.Count == 1 &&
                state.Method.ReturnKind == MarkedReturnKind.Sequence &&
                state.Method.ReturnedArrayLocal is null)
            {
                state.Method.ReturnedArrayLocal = local;
                state.Method.ReturnedArrayLengthExpr = arrCreate.Type.RankSpecifiers[0].Sizes[0];
                var len = LowerExpression(arrCreate.Type.RankSpecifiers[0].Sizes[0], state, pre);
                EmitPre(pre, state, indent);
                state.Method.UsesError = true;
                var code = context.RegisterError("ArgumentException", localDecl.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Result buffer is too small.");
                state.Body.Append(indent).Append("int ").Append(local.Name).Append("_length = ").Append(len).Append(';').Append(nl);
                state.Body.Append(indent).Append("if (result_length < ").Append(local.Name).Append("_length) { csharp2cuda_throw(error, ").Append(code).Append("); return; }").Append(nl);
                state.Body.Append(indent).Append("*result_count = ").Append(local.Name).Append("_length;").Append(nl);
                state.Body.Append(indent).Append("for (int ").Append(local.Name).Append("_i = 0; ").Append(local.Name).Append("_i < ").Append(local.Name).Append("_length; ").Append(local.Name).Append("_i++) result[").Append(local.Name).Append("_i] = {};").Append(nl);
                state.Aliases[local.Name] = "result";
                continue;
            }
            var typeName = FormatType(local.Type);
            if (variable.Initializer is null)
            {
                state.Body.Append(indent).Append(typeName).Append(' ').Append(local.Name).Append(" = {};").Append(nl);
                continue;
            }
            var value = LowerExpression(variable.Initializer.Value, state, pre);
            EmitPre(pre, state, indent);
            state.Body.Append(indent).Append(typeName).Append(' ').Append(local.Name).Append(" = ").Append(value).Append(';').Append(nl);
        }
    }

    private void EmitExpressionStatement(ExpressionSyntax expr, EmitState state, string indent, List<string> pre)
    {
        var text = LowerExpression(expr, state, pre);
        EmitPre(pre, state, indent);
        if (!string.IsNullOrEmpty(text))
            state.Body.Append(indent).Append(text).Append(';').Append(nl);
    }

    private void EmitIfStatement(IfStatementSyntax ifStmt, EmitState state, string indent, List<string> pre)
    {
        var cond = LowerExpression(ifStmt.Condition, state, pre);
        EmitPre(pre, state, indent);
        state.Body.Append(indent).Append("if (").Append(cond).Append(')').Append(nl);
        EmitStatement(ifStmt.Statement, state, ifStmt.Statement is BlockSyntax ? indent : indent + "    ");
        if (ifStmt.Else is not null)
        {
            state.Body.Append(indent).Append("else").Append(nl);
            EmitStatement(ifStmt.Else.Statement, state, ifStmt.Else.Statement is BlockSyntax ? indent : indent + "    ");
        }
    }

    private void EmitForStatement(ForStatementSyntax forStmt, EmitState state, string indent)
    {
        var pre = new List<string>();
        string init = string.Empty;
        if (forStmt.Declaration is { } decl && decl.Variables.Count == 1)
        {
            var v = decl.Variables[0];
            var type = state.Method.Model.GetTypeInfo(decl.Type).Type;
            var val = v.Initializer is null ? "0" : LowerExpression(v.Initializer.Value, state, pre);
            init = $"{FormatType(type!)} {v.Identifier.ValueText} = {val}";
        }
        else if (forStmt.Initializers.Count > 0)
        {
            init = string.Join(", ", forStmt.Initializers.Select(i => LowerExpression(i, state, pre)));
        }
        var cond = forStmt.Condition is null ? string.Empty : LowerExpression(forStmt.Condition, state, pre);
        var inc = string.Join(", ", forStmt.Incrementors.Select(i => LowerExpression(i, state, pre)));
        EmitPre(pre, state, indent);
        state.Body.Append(indent).Append("for (").Append(init).Append("; ").Append(cond).Append("; ").Append(inc).Append(')').Append(nl);
        EmitStatement(forStmt.Statement, state, forStmt.Statement is BlockSyntax ? indent : indent + "    ");
    }

    private void EmitWhileStatement(WhileStatementSyntax whileStmt, EmitState state, string indent, List<string> pre)
    {
        var cond = LowerExpression(whileStmt.Condition, state, pre);
        EmitPre(pre, state, indent);
        state.Body.Append(indent).Append("while (").Append(cond).Append(')').Append(nl);
        EmitStatement(whileStmt.Statement, state, whileStmt.Statement is BlockSyntax ? indent : indent + "    ");
    }

    private void EmitForEachStatement(ForEachStatementSyntax forEachStmt, EmitState state, string indent)
    {
        var pre = new List<string>();
        var src = LowerExpression(forEachStmt.Expression, state, pre);
        EmitPre(pre, state, indent);
        var indexName = $"{forEachStmt.Identifier.ValueText}_i";
        var elemType = state.Method.Model.GetTypeInfo(forEachStmt.Type).Type!;
        state.Body.Append(indent).Append("for (int ").Append(indexName).Append(" = 0; ").Append(indexName).Append(" < ").Append(src).Append("_length; ").Append(indexName).Append("++)").Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        state.Body.Append(indent).Append("    ").Append(FormatType(elemType)).Append(' ').Append(forEachStmt.Identifier.ValueText).Append(" = ").Append(src).Append('[').Append(indexName).Append("];").Append(nl);
        EmitStatement(forEachStmt.Statement, state, indent + "    ");
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitReturnStatement(ReturnStatementSyntax returnStmt, EmitState state, string indent, List<string> pre)
    {
        if (returnStmt.Expression is null)
        {
            state.Body.Append(indent).Append("return;").Append(nl);
            return;
        }
        if (state.Method.ReturnedArrayLocal is { } arrLocal &&
            returnStmt.Expression is IdentifierNameSyntax id &&
            string.Equals(id.Identifier.ValueText, arrLocal.Name, StringComparison.Ordinal))
        {
            state.Body.Append(indent).Append("return;").Append(nl);
            return;
        }
        if (state.Method.IsEntryPoint && state.Method.ReturnKind == MarkedReturnKind.Tuple &&
            returnStmt.Expression is TupleExpressionSyntax tuple)
        {
            for (var i = 0; i < tuple.Arguments.Count && i < state.Method.TupleFields.Length; i++)
            {
                var field = state.Method.TupleFields[i];
                var val = LowerExpression(tuple.Arguments[i].Expression, state, pre);
                EmitPre(pre, state, indent);
                state.Body.Append(indent).Append("*result_").Append(field.Name).Append(" = ").Append(val).Append(';').Append(nl);
            }
            state.Body.Append(indent).Append("return;").Append(nl);
            return;
        }
        var lowered = LowerExpression(returnStmt.Expression, state, pre);
        EmitPre(pre, state, indent);
        EmitReturnValue(lowered, state.Method, state, indent);
    }

    private void EmitReturnValue(string lowered, MarkedMethodPlan method, EmitState state, string indent)
    {
        if (!method.IsEntryPoint)
        {
            state.Body.Append(indent).Append("return ").Append(lowered).Append(';').Append(nl);
            return;
        }
        if (method.ReturnKind == MarkedReturnKind.Scalar)
            state.Body.Append(indent).Append("*result = ").Append(lowered).Append(';').Append(nl);
        state.Body.Append(indent).Append("return;").Append(nl);
    }

    private string LowerExpression(ExpressionSyntax expr, EmitState state, List<string> pre)
    {
        switch (expr)
        {
            case ParenthesizedExpressionSyntax paren:
                return $"({LowerExpression(paren.Expression, state, pre)})";
            case LiteralExpressionSyntax lit:
                return LowerLiteral(lit, state);
            case IdentifierNameSyntax id:
                return LowerIdentifier(id, state);
            case DefaultExpressionSyntax:
                return "{}";
            case DeclarationExpressionSyntax { Designation: SingleVariableDesignationSyntax v } decl:
                var localSym = state.Method.Model.GetDeclaredSymbol(v) as ILocalSymbol;
                var declType = localSym?.Type ?? state.Method.Model.GetTypeInfo(decl.Type).Type!;
                pre.Add($"{FormatType(declType)} {v.Identifier.ValueText} = {{}};");
                return v.Identifier.ValueText;
            case BinaryExpressionSyntax binary:
                return LowerBinary(binary, state, pre);
            case PrefixUnaryExpressionSyntax prefix:
                return LowerPrefix(prefix, state, pre);
            case PostfixUnaryExpressionSyntax postfix:
                return $"({LowerExpression(postfix.Operand, state, pre)}{postfix.OperatorToken.Text})";
            case AssignmentExpressionSyntax assign:
                return $"{LowerExpression(assign.Left, state, pre)} {assign.OperatorToken.Text} {LowerExpression(assign.Right, state, pre)}";
            case ConditionalExpressionSyntax cond:
                return $"(({LowerExpression(cond.Condition, state, pre)}) ? ({LowerExpression(cond.WhenTrue, state, pre)}) : ({LowerExpression(cond.WhenFalse, state, pre)}))";
            case CastExpressionSyntax cast:
                var target = state.Method.Model.GetTypeInfo(cast.Type).Type!;
                return $"(({FormatType(target)})({LowerExpression(cast.Expression, state, pre)}))";
            case ElementAccessExpressionSyntax element:
                return LowerElementAccess(element, state, pre);
            case MemberAccessExpressionSyntax member:
                return LowerMemberAccess(member, state, pre);
            case InvocationExpressionSyntax invocation:
                return LowerInvocation(invocation, state, pre);
            case IsPatternExpressionSyntax isPattern:
                return LowerIsPattern(isPattern, state, pre);
            case ObjectCreationExpressionSyntax creation:
                return LowerObjectCreation(creation, state, pre);
            default:
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedSyntax,
                    expr.GetLocation(),
                    expr.Kind().ToString()));
                return "0";
        }
    }

    private string LowerLiteral(LiteralExpressionSyntax lit, EmitState state)
    {
        if (lit.IsKind(SyntaxKind.NullLiteralExpression))
        {
            var converted = state.Method.Model.GetTypeInfo(lit).ConvertedType;
            if (CudaMarkedMethodTranspiler.IsNullableType(converted))
            {
                state.Method.UsesNullable = true;
                context.UsesNullable = true;
                return $"{FormatType(converted!)}{{}}";
            }
            return "nullptr";
        }
        return lit.Token.Text;
    }

    private string LowerIdentifier(IdentifierNameSyntax id, EmitState state)
    {
        var name = id.Identifier.ValueText;
        if (state.Aliases.TryGetValue(name, out var alias))
            return alias;
        var symbol = state.Method.Model.GetSymbolInfo(id).Symbol;
        if (symbol is IParameterSymbol param &&
            param.RefKind is RefKind.Ref or RefKind.Out &&
            state.Method.Parameters.Any(p => SymbolEqualityComparer.Default.Equals(p.Symbol, param) && p.Kind == MarkedParamKind.RefOrOutScalar))
        {
            return $"(*{param.Name})";
        }
        if (symbol is IFieldSymbol { IsStatic: true } field &&
            context.Statics.TryGetValue(field, out var staticEntry) &&
            staticEntry.Kind == MarkedStaticKind.WrittenParameter &&
            !staticEntry.IsArray)
        {
            return $"(*{staticEntry.CudaName})";
        }
        return name;
    }

    private string LowerBinary(BinaryExpressionSyntax binary, EmitState state, List<string> pre)
    {
        var leftType = state.Method.Model.GetTypeInfo(binary.Left).Type;
        var rightType = state.Method.Model.GetTypeInfo(binary.Right).Type;
        if (binary.IsKind(SyntaxKind.CoalesceExpression))
        {
            var l = LowerExpression(binary.Left, state, pre);
            var r = LowerExpression(binary.Right, state, pre);
            state.Method.UsesNullable = true;
            context.UsesNullable = true;
            return $"(({l}).has_value ? ({l}).value : ({r}))";
        }
        if (binary.IsKind(SyntaxKind.EqualsExpression) || binary.IsKind(SyntaxKind.NotEqualsExpression))
        {
            var isEq = binary.IsKind(SyntaxKind.EqualsExpression);
            if (CudaMarkedMethodTranspiler.IsNullableType(leftType) && binary.Right.IsKind(SyntaxKind.NullLiteralExpression))
            {
                var l = LowerExpression(binary.Left, state, pre);
                return isEq ? $"(!({l}).has_value)" : $"(({l}).has_value)";
            }
            if (CudaMarkedMethodTranspiler.IsNullableType(rightType) && binary.Left.IsKind(SyntaxKind.NullLiteralExpression))
            {
                var r = LowerExpression(binary.Right, state, pre);
                return isEq ? $"(!({r}).has_value)" : $"(({r}).has_value)";
            }
        }
        var left = LowerExpression(binary.Left, state, pre);
        var right = LowerExpression(binary.Right, state, pre);
        var isDouble = leftType?.SpecialType == SpecialType.System_Double || rightType?.SpecialType == SpecialType.System_Double;
        var isFloat = !isDouble && (leftType?.SpecialType == SpecialType.System_Single || rightType?.SpecialType == SpecialType.System_Single);
        if (isDouble)
        {
            switch (binary.Kind())
            {
                case SyntaxKind.AddExpression: return $"__dadd_rn({left}, {right})";
                case SyntaxKind.SubtractExpression: return $"__dsub_rn({left}, {right})";
                case SyntaxKind.MultiplyExpression: return $"__dmul_rn({left}, {right})";
                case SyntaxKind.DivideExpression: return $"__ddiv_rn({left}, {right})";
            }
        }
        else if (isFloat)
        {
            switch (binary.Kind())
            {
                case SyntaxKind.AddExpression: return $"__fadd_rn({left}, {right})";
                case SyntaxKind.SubtractExpression: return $"__fsub_rn({left}, {right})";
                case SyntaxKind.MultiplyExpression: return $"__fmul_rn({left}, {right})";
                case SyntaxKind.DivideExpression: return $"__fdiv_rn({left}, {right})";
            }
        }
        return $"({left} {binary.OperatorToken.Text} {right})";
    }

    private string LowerPrefix(PrefixUnaryExpressionSyntax prefix, EmitState state, List<string> pre) =>
        $"({prefix.OperatorToken.Text}{LowerExpression(prefix.Operand, state, pre)})";

    private string LowerElementAccess(ElementAccessExpressionSyntax element, EmitState state, List<string> pre)
    {
        var baseExpr = LowerExpression(element.Expression, state, pre);
        var baseType = state.Method.Model.GetTypeInfo(element.Expression).Type;
        if (baseType is IArrayTypeSymbol { Rank: 2 } && element.ArgumentList.Arguments.Count == 2)
        {
            var y = LowerExpression(element.ArgumentList.Arguments[0].Expression, state, pre);
            var x = LowerExpression(element.ArgumentList.Arguments[1].Expression, state, pre);
            state.Method.UsesError = true;
            var code = context.RegisterError("IndexOutOfRangeException", element.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Index was outside the bounds of the array.");
            pre.Add($"if ((unsigned long long)({y}) >= (unsigned long long){baseExpr}_rows || (unsigned long long)({x}) >= (unsigned long long){baseExpr}_columns) {{ csharp2cuda_throw(error, {code}); return; }}");
            return $"{baseExpr}[(long long)({y}) * {baseExpr}_columns + ({x})]";
        }
        var idx = LowerExpression(element.ArgumentList.Arguments[0].Expression, state, pre);
        return $"{baseExpr}[{idx}]";
    }

    private string LowerMemberAccess(MemberAccessExpressionSyntax member, EmitState state, List<string> pre)
    {
        var symbol = state.Method.Model.GetSymbolInfo(member).Symbol;
        var memberName = member.Name.Identifier.ValueText;
        if (symbol is IFieldSymbol { IsStatic: true } staticField)
        {
            if (staticField.HasConstantValue)
                return Convert.ToString(staticField.ConstantValue, CultureInfo.InvariantCulture) ?? "0";
            if (context.Statics.TryGetValue(staticField, out var entry))
                return entry.Kind == MarkedStaticKind.WrittenParameter && !entry.IsArray ? $"(*{entry.CudaName})" : entry.CudaName;
        }
        if (symbol is IPropertySymbol { IsStatic: true } staticProp &&
            context.Statics.TryGetValue(staticProp, out var propEntry))
        {
            return propEntry.CudaName;
        }
        var target = LowerExpression(member.Expression, state, pre);
        var targetType = state.Method.Model.GetTypeInfo(member.Expression).Type;
        if (CudaMarkedMethodTranspiler.IsNullableType(targetType))
        {
            state.Method.UsesNullable = true;
            context.UsesNullable = true;
            if (string.Equals(memberName, "HasValue", StringComparison.Ordinal))
                return $"({target}).has_value";
            if (string.Equals(memberName, "Value", StringComparison.Ordinal))
            {
                state.Method.UsesError = true;
                var code = context.RegisterError("InvalidOperationException", member.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Nullable object must have a value.");
                pre.Add($"if (!({target}).has_value) {{ csharp2cuda_throw(error, {code}); return; }}");
                return $"({target}).value";
            }
        }
        if (string.Equals(memberName, "Length", StringComparison.Ordinal))
        {
            if (targetType is IArrayTypeSymbol { Rank: 2 })
                return $"((int)((long long){target}_rows * {target}_columns))";
            if (state.Aliases.TryGetValue(member.Expression.ToString(), out var aliased) && string.Equals(aliased, "result", StringComparison.Ordinal))
                return $"{member.Expression}_length";
            return $"{target}_length";
        }
        if (string.Equals(memberName, "Count", StringComparison.Ordinal))
            return $"{target}_length";
        return $"{target}.{memberName}";
    }

    private string LowerInvocation(InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        if (state.Method.Model.GetSymbolInfo(invocation).Symbol is not IMethodSymbol method)
            return "0";

        var typeName = method.ContainingType?.ToDisplayString();
        if (typeName is "System.Math" or "System.MathF")
            return LowerExactMath(method, invocation, state, pre);
        if (method.ContainingType?.SpecialType is SpecialType.System_Double or SpecialType.System_Single)
            return LowerFloatPredicate(method, invocation, state, pre, method.ContainingType.SpecialType == SpecialType.System_Double);
        if (string.Equals(typeName, "System.ArgumentNullException", StringComparison.Ordinal))
            return LowerThrowIfNull(invocation, state, pre);
        if (string.Equals(typeName, "System.ArgumentOutOfRangeException", StringComparison.Ordinal))
            return LowerThrowIfRange(method, invocation, state, pre);
        if (method.ContainingType?.SpecialType == SpecialType.System_Array &&
            string.Equals(method.Name, "GetLength", StringComparison.Ordinal) &&
            invocation.Expression is MemberAccessExpressionSyntax ma)
        {
            var arr = LowerExpression(ma.Expression, state, pre);
            var dim = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
            return string.Equals(dim, "0", StringComparison.Ordinal) ? $"{arr}_rows" : $"{arr}_columns";
        }
        if (string.Equals(typeName, "System.Array", StringComparison.Ordinal))
            return LowerArrayHelper(method, invocation, state, pre);
        if (string.Equals(typeName, "System.Threading.Interlocked", StringComparison.Ordinal))
            return LowerInterlocked(method, invocation, state, pre);
        if (CudaMarkedMethodTranspiler.IsNullableType(method.ContainingType) &&
            string.Equals(method.Name, "GetValueOrDefault", StringComparison.Ordinal) &&
            invocation.Expression is MemberAccessExpressionSyntax nma)
        {
            var target = LowerExpression(nma.Expression, state, pre);
            state.Method.UsesNullable = true;
            context.UsesNullable = true;
            var fallback = invocation.ArgumentList.Arguments.Count == 1
                ? LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre)
                : "{}";
            return $"(({target}).has_value ? ({target}).value : ({fallback}))";
        }
        if (context.Methods.TryGetValue(method, out var targetPlan))
            return LowerUserCall(targetPlan, invocation, state, pre);
        return "0";
    }

    private string LowerExactMath(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var isDouble = string.Equals(method.ContainingType?.ToDisplayString(), "System.Math", StringComparison.Ordinal);
        var args = invocation.ArgumentList.Arguments.Select(a => LowerExpression(a.Expression, state, pre)).ToArray();
        return method.Name switch
        {
            "Sqrt" => $"{(isDouble ? "__dsqrt_rn" : "__fsqrt_rn")}({args[0]})",
            "Floor" => $"{(isDouble ? "floor" : "floorf")}({args[0]})",
            "Ceiling" => $"{(isDouble ? "ceil" : "ceilf")}({args[0]})",
            "FusedMultiplyAdd" => $"{(isDouble ? "fma" : "fmaf")}({args[0]}, {args[1]}, {args[2]})",
            _ => "0"
        };
    }

    private string LowerFloatPredicate(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre, bool isDouble)
    {
        var x = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
        return (isDouble, method.Name) switch
        {
            (_, "IsNaN") => $"isnan({x})",
            (_, "IsInfinity") => $"isinf({x})",
            (_, "IsFinite") => $"isfinite({x})",
            (true, "IsPositiveInfinity") => $"(((unsigned long long)__double_as_longlong({x})) == 0x7FF0000000000000ull)",
            (false, "IsPositiveInfinity") => $"(((unsigned int)__float_as_int({x})) == 0x7F800000u)",
            (true, "IsNegativeInfinity") => $"(((unsigned long long)__double_as_longlong({x})) == 0xFFF0000000000000ull)",
            (false, "IsNegativeInfinity") => $"(((unsigned int)__float_as_int({x})) == 0xFF800000u)",
            (true, "IsNegative") => $"((__double_as_longlong({x})) < 0ll)",
            (false, "IsNegative") => $"((__float_as_int({x})) < 0)",
            (true, "IsNormal") => $"(((((unsigned long long)__double_as_longlong({x}) & 0x7FFFFFFFFFFFFFFFull) - 0x0010000000000000ull) < (0x7FF0000000000000ull - 0x0010000000000000ull)))",
            (false, "IsNormal") => $"(((((unsigned int)__float_as_int({x}) & 0x7FFFFFFFu) - 0x00800000u) < (0x7F800000u - 0x00800000u)))",
            (true, "IsSubnormal") => $"(((((unsigned long long)__double_as_longlong({x}) & 0x7FFFFFFFFFFFFFFFull) - 1ull) < (0x0010000000000000ull - 1ull)))",
            (false, "IsSubnormal") => $"(((((unsigned int)__float_as_int({x}) & 0x7FFFFFFFu) - 1u) < (0x00800000u - 1u)))",
            _ => "false"
        };
    }

    private string LowerThrowIfNull(InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var arg = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        state.Method.UsesError = true;
        var code = context.RegisterError("ArgumentNullException", line, "Value cannot be null.");
        pre.Add($"if ({arg} == nullptr) {{ csharp2cuda_throw(error, {code}); return; }}");
        return string.Empty;
    }

    private string LowerThrowIfRange(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var a = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
        var b = invocation.ArgumentList.Arguments.Count >= 2
            ? LowerExpression(invocation.ArgumentList.Arguments[1].Expression, state, pre)
            : "0";
        var cond = method.Name switch
        {
            "ThrowIfNegative" => $"({a}) < 0",
            "ThrowIfNegativeOrZero" => $"({a}) <= 0",
            "ThrowIfZero" => $"({a}) == 0",
            "ThrowIfEqual" => $"({a}) == ({b})",
            "ThrowIfNotEqual" => $"({a}) != ({b})",
            "ThrowIfGreaterThan" => $"({a}) > ({b})",
            "ThrowIfGreaterThanOrEqual" => $"({a}) >= ({b})",
            "ThrowIfLessThan" => $"({a}) < ({b})",
            "ThrowIfLessThanOrEqual" => $"({a}) <= ({b})",
            _ => "false"
        };
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        state.Method.UsesError = true;
        var code = context.RegisterError("ArgumentOutOfRangeException", line, method.Name);
        pre.Add($"if ({cond}) {{ csharp2cuda_throw(error, {code}); return; }}");
        return string.Empty;
    }

    private string LowerArrayHelper(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var arr = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
        if (string.Equals(method.Name, "Clear", StringComparison.Ordinal))
        {
            if (invocation.ArgumentList.Arguments.Count == 1)
            {
                pre.Add($"for (int c2c_i = 0; c2c_i < {arr}_length; c2c_i++) {arr}[c2c_i] = {{}};");
                return string.Empty;
            }
            var start = LowerExpression(invocation.ArgumentList.Arguments[1].Expression, state, pre);
            var count = LowerExpression(invocation.ArgumentList.Arguments[2].Expression, state, pre);
            state.Method.UsesError = true;
            var code = context.RegisterError("ArgumentOutOfRangeException", invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Array.Clear range is out of bounds.");
            pre.Add($"if (({start}) < 0 || ({count}) < 0 || (long long)({start}) + ({count}) > {arr}_length) {{ csharp2cuda_throw(error, {code}); return; }}");
            pre.Add($"for (int c2c_i = 0; c2c_i < ({count}); c2c_i++) {arr}[({start}) + c2c_i] = {{}};");
            return string.Empty;
        }
        var value = LowerExpression(invocation.ArgumentList.Arguments[1].Expression, state, pre);
        if (invocation.ArgumentList.Arguments.Count == 2)
        {
            pre.Add($"for (int c2c_i = 0; c2c_i < {arr}_length; c2c_i++) {arr}[c2c_i] = {value};");
            return string.Empty;
        }
        var fStart = LowerExpression(invocation.ArgumentList.Arguments[2].Expression, state, pre);
        var fCount = LowerExpression(invocation.ArgumentList.Arguments[3].Expression, state, pre);
        state.Method.UsesError = true;
        var fCode = context.RegisterError("ArgumentOutOfRangeException", invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Array.Fill range is out of bounds.");
        pre.Add($"if (({fStart}) < 0 || ({fCount}) < 0 || (long long)({fStart}) + ({fCount}) > {arr}_length) {{ csharp2cuda_throw(error, {fCode}); return; }}");
        pre.Add($"for (int c2c_i = 0; c2c_i < ({fCount}); c2c_i++) {arr}[({fStart}) + c2c_i] = {value};");
        return string.Empty;
    }

    private string LowerInterlocked(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var target = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
        return method.Name switch
        {
            "Increment" => $"(++({target}))",
            "Decrement" => $"(--({target}))",
            "Add" => $"(({target}) += ({LowerExpression(invocation.ArgumentList.Arguments[1].Expression, state, pre)}))",
            _ => "0"
        };
    }

    private string LowerUserCall(MarkedMethodPlan target, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var args = new List<string>();
        for (var i = 0; i < invocation.ArgumentList.Arguments.Count && i < target.Parameters.Length; i++)
        {
            var argExpr = invocation.ArgumentList.Arguments[i].Expression;
            var param = target.Parameters[i];
            var lowered = LowerExpression(argExpr, state, pre);
            switch (param.Kind)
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
                    args.Add($"&({lowered})");
                    break;
                default:
                    args.Add(lowered);
                    break;
            }
        }
        foreach (var s in target.UsedStatics.Where(static x => x.Kind != MarkedStaticKind.LiteralDeviceConst))
        {
            args.Add(s.CudaName);
            if (s.IsArray)
                args.Add($"{s.CudaName}_length");
        }
        if (context.UsesError && target.UsesError)
            args.Add("error");
        return $"{target.EmittedName}({string.Join(", ", args)})";
    }

    private string LowerIsPattern(IsPatternExpressionSyntax isPattern, EmitState state, List<string> pre)
    {
        var target = LowerExpression(isPattern.Expression, state, pre);
        var targetType = state.Method.Model.GetTypeInfo(isPattern.Expression).Type;
        return LowerPattern(isPattern.Pattern, target, targetType, state, pre);
    }

    private string LowerPattern(PatternSyntax pattern, string target, ITypeSymbol? targetType, EmitState state, List<string> pre)
    {
        switch (pattern)
        {
            case ConstantPatternSyntax constant:
                if (constant.Expression.IsKind(SyntaxKind.NullLiteralExpression) &&
                    CudaMarkedMethodTranspiler.IsNullableType(targetType))
                {
                    return $"(!({target}).has_value)";
                }
                return $"(({target}) == ({LowerExpression(constant.Expression, state, pre)}))";
            case RelationalPatternSyntax rel:
                return $"(({target}) {rel.OperatorToken.Text} ({LowerExpression(rel.Expression, state, pre)}))";
            case UnaryPatternSyntax { Pattern: var inner } unary when unary.OperatorToken.IsKind(SyntaxKind.NotKeyword):
                return $"(!({LowerPattern(inner, target, targetType, state, pre)}))";
            case BinaryPatternSyntax binary:
                var op = binary.OperatorToken.IsKind(SyntaxKind.AndKeyword) ? "&&" : "||";
                return $"(({LowerPattern(binary.Left, target, targetType, state, pre)}) {op} ({LowerPattern(binary.Right, target, targetType, state, pre)}))";
            case RecursivePatternSyntax { PropertyPatternClause: { } clause }:
                var checks = clause.Subpatterns.Select(sub =>
                {
                    var propName = sub.ExpressionColon?.Expression.ToString() ??
                        sub.NameColon?.Name.Identifier.ValueText ??
                        string.Empty;
                    var access = CudaMarkedMethodTranspiler.IsNullableType(targetType) &&
                        string.Equals(propName, "HasValue", StringComparison.Ordinal)
                        ? $"({target}).has_value"
                        : $"({target}).{propName}";
                    var propType = targetType?.GetMembers(propName)
                        .Select(static m => m is IPropertySymbol p ? p.Type : m is IFieldSymbol f ? f.Type : null)
                        .FirstOrDefault(static t => t is not null);
                    return LowerPattern(sub.Pattern, access, propType, state, pre);
                });
                return $"({string.Join(" && ", checks)})";
            default:
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedPattern,
                    pattern.GetLocation(),
                    pattern.Kind().ToString()));
                return "false";
        }
    }

    private string LowerObjectCreation(ObjectCreationExpressionSyntax creation, EmitState state, List<string> pre)
    {
        var type = state.Method.Model.GetTypeInfo(creation).Type;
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

    private sealed class EmitState(MarkedMethodPlan method, StringBuilder body)
    {
        public MarkedMethodPlan Method { get; } = method;
        public StringBuilder Body { get; } = body;
        public Dictionary<string, string> Aliases { get; } = new(StringComparer.Ordinal);
    }
}
