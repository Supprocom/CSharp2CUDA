using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedObjectLayout;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal sealed partial class CudaMarkedMethodEmitter(MarkedContext context)
{
    private const string FloatingPointConfigurationGuard = """
        #if defined(__CUDACC_RTC__) || defined(__CUDACC__)
        #if __USE_FAST_MATH__ || !__CUDA_PREC_DIV || !__CUDA_PREC_SQRT || __CUDA_FTZ
        #error "CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false"
        #endif
        #endif
        """;

    private readonly StringBuilder builder = new();
    private readonly string nl = context.Options.NewLine;

    public (string Source, ImmutableArray<CudaSourceMapEntry> SourceMap) Emit()
    {
        foreach (var method in context.Methods.Values)
        {
            if (!method.IsUnspecializedTemplate)
                RenderMethod(method);
        }
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
            RenderMethod(context.EmittedSpecializations[i]);
        ResolveCatchPlaceholders();
        var recordEqHelpers = BuildRecordEqualityHelpers();
        var objectDefs = BuildObjectMemberDefinitions();

        EmitHelpers();
        EmitAllUserTypes();
        if (recordEqHelpers.Length > 0)
            builder.Append(recordEqHelpers);
        EmitLiteralStatics();
        EmitObjectMemberPrototypes();
        EmitPrototypes();
        if (objectDefs.Length > 0)
            builder.Append(objectDefs);
        EmitDefinitions();
        return (builder.ToString().TrimEnd('\r', '\n'), []);
    }

    private void EmitHelpers()
    {
        if (context.UsesWait)
            builder.Append("#include <cooperative_groups.h>").Append(nl).Append(nl);
        EmitFunctionsHeaders();
        if (context.Options.RequireExactMathOptions)
            builder.Append(NormalizeNewLines(FloatingPointConfigurationGuard)).Append(nl).Append(nl);
        builder.Append("static __device__ __forceinline__ long long csharp2cuda_thread() { return (long long)blockIdx.x * blockDim.x + threadIdx.x; }").Append(nl);
        builder.Append("static __device__ __forceinline__ long long csharp2cuda_threads() { return (long long)gridDim.x * blockDim.x; }").Append(nl).Append(nl);
        if (context.UsesWait)
            builder.Append(NormalizeNewLines(MarkedHelpers.WaitHelper)).Append(nl).Append(nl);
        if (context.UsesError)
        {
            builder.Append(context.UsesMinError
                ? "struct csharp2cuda_error { int code; long long step; long long value0; long long value1; unsigned long long min_step_key; int has_min_step; };"
                : "struct csharp2cuda_error { int code; long long step; long long value0; long long value1; };")
                .Append(nl);
            builder.Append("static __device__ __forceinline__ void csharp2cuda_throw(csharp2cuda_error* error, int code, long long step = 0, long long value0 = 0, long long value1 = 0) { if (error != nullptr && error->code == 0) { error->code = code; error->step = step; error->value0 = value0; error->value1 = value1; } }").Append(nl).Append(nl);
        }
        if (context.UsesMinError)
            builder.Append(NormalizeNewLines(MarkedHelpers.MinErrorHelper)).Append(nl).Append(nl);
        if (context.UsesMemoryArena)
            builder.Append(NormalizeNewLines(MarkedHelpers.MemoryArenaHelpers)).Append(nl).Append(nl);
        if (context.UsesListHelper)
            builder.Append(NormalizeNewLines(MarkedHelpers.ListHelpers)).Append(nl).Append(nl);
        if (context.UsesListSearchHelpers)
            builder.Append(NormalizeNewLines(MarkedHelpers.ListSearchHelpers)).Append(nl).Append(nl);
        if (context.UsesNullable)
            builder.Append("template <typename T> struct csharp2cuda_nullable { bool has_value; T value; };").Append(nl).Append(nl);
        if (context.UsesNullableEqualsHelper)
            builder.Append(NormalizeNewLines(MarkedHelpers.NullableEqualsHelper)).Append(nl).Append(nl);
        if (context.UsesIntHelpers || context.UsesFloatToIntHelpers || context.UsesInt128Helper)
            builder.Append(NormalizeNewLines(MarkedHelpers.IntHelpers)).Append(nl).Append(nl);
        EmitExactSumAndFloatHelpers();
    }

    private void EmitExactSumAndFloatHelpers()
    {
        if (context.UsesInt128Helper)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.Int128Helper)).Append(nl).Append(nl);
        if (context.UsesScratchAllocHelper)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.ScratchAllocHelper)).Append(nl).Append(nl);
        if (context.UsesExactDoubleSum)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.ExactDoubleSumHelper)).Append(nl).Append(nl);
        if (context.UsesExactFloatSum)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.ExactFloatSumHelper)).Append(nl).Append(nl);
        if (context.UsesCheckedInt32Sum)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.CheckedInt32SumHelper)).Append(nl).Append(nl);
        if (context.UsesCheckedInt64Sum)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.CheckedInt64SumHelper)).Append(nl).Append(nl);
        if (context.UsesFloatMinMaxHelpers)
            builder.Append(NormalizeNewLines(MarkedExactSumHelpers.FloatMinMaxHelpers)).Append(nl).Append(nl);
        if (context.UsesFloatToIntHelpers)
            builder.Append(NormalizeNewLines(MarkedHelpers.FloatToIntHelpers)).Append(nl).Append(nl);
        if (context.UsesFloatCompareHelpers)
            builder.Append(NormalizeNewLines(MarkedHelpers.FloatCompareHelpers)).Append(nl).Append(nl);
    }

    private string NormalizeNewLines(string text) => text.Replace("\r\n", "\n", StringComparison.Ordinal).Replace("\n", nl, StringComparison.Ordinal);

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
        foreach (var method in context.Methods.Values.Where(static m => !m.IsEntryPoint && !m.IsUnspecializedTemplate))
            builder.Append("__device__ ").Append(FormatReturnType(method)).Append(' ').Append(method.EmittedName).Append('(').Append(FormatParams(method)).Append(");").Append(nl);
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
        {
            var spec = context.EmittedSpecializations[i];
            builder.Append("__device__ ").Append(FormatReturnType(spec)).Append(' ').Append(spec.EmittedName).Append('(').Append(FormatParams(spec)).Append(");").Append(nl);
        }
        if (context.Methods.Values.Any(static m => !m.IsEntryPoint && !m.IsUnspecializedTemplate) || context.EmittedSpecializations.Count > 0)
            builder.Append(nl);
    }

    private void EmitDefinitions()
    {
        foreach (var method in context.Methods.Values.Where(static m => !m.IsEntryPoint && !m.IsUnspecializedTemplate))
        {
            builder.Append("__device__ ").Append(FormatReturnType(method)).Append(' ').Append(method.EmittedName).Append('(').Append(FormatParams(method)).Append(')').Append(nl);
            builder.Append('{').Append(nl).Append(method.RenderedBody).Append('}').Append(nl).Append(nl);
        }
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
        {
            var spec = context.EmittedSpecializations[i];
            builder.Append("__device__ ").Append(FormatReturnType(spec)).Append(' ').Append(spec.EmittedName).Append('(').Append(FormatParams(spec)).Append(')').Append(nl);
            builder.Append('{').Append(nl).Append(spec.RenderedBody).Append('}').Append(nl).Append(nl);
        }
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(context.EntryPoints))
        {
            builder.Append(BuildKernelHeader(entry));
            builder.Append("extern \"C\" __global__ void ").Append(entry.EmittedName).Append('(').Append(FormatParams(entry)).Append(')').Append(nl);
            builder.Append('{').Append(nl);
            if (!entry.HasParallelLoops && !entry.NeedsCooperativeKernel)
                builder.Append("    if (csharp2cuda_thread() != 0) return;").Append(nl);
            if (entry.UsesMemoryArena)
            {
                builder.Append("    unsigned long long* c2c_mem_used = (memory != nullptr && memory_length >= 16) ? (unsigned long long*)memory : nullptr;").Append(nl);
                builder.Append("    if (csharp2cuda_thread() == 0 && c2c_mem_used != nullptr) *c2c_mem_used = 16ull;").Append(nl);
                if (entry.NeedsCooperativeKernel)
                    builder.Append("    csharp2cuda_wait();").Append(nl);
            }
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
        var execMode = method.NeedsCooperativeKernel
            ? "runs on all threads; needs a cooperative launch"
            : method.HasParallelLoops
                ? "runs on all threads"
                : "runs on one thread";
        sb.Append("//   execution: ").Append(execMode).Append(nl);
        if (method.UsesMemoryArena)
            sb.Append("//   memory: device memory for arrays, lists and sums; the first 16 bytes are used by the kernel").Append(nl);
        foreach (var s in context.GetUsedStatics(method).Where(static x => x.Kind != MarkedStaticKind.LiteralDeviceConst))
            sb.Append("//   ").Append(s.CudaName).Append(": contents of ").Append(s.SourceDisplay).Append(nl);
        var errorClause = method.UsesError ? ", valid if error stays zero" : string.Empty;
        if (method.ReturnKind == MarkedReturnKind.Sequence)
        {
            sb.Append("//   result: room for returned elements").Append(errorClause).Append(nl);
            sb.Append("//   result_count: the length of C#'s array or list").Append(nl);
        }
        else if (method.ReturnKind == MarkedReturnKind.Scalar)
        {
            sb.Append("//   result: returned value").Append(errorClause).Append(nl);
        }
        else if (method.ReturnKind == MarkedReturnKind.Tuple)
        {
            sb.Append("//   result: tuple fields ").Append(string.Join(", ", method.TupleFields.Select(static f => "result_" + f.Name))).Append(errorClause).Append(nl);
        }
        if (method.UsesError)
        {
            sb.Append(method.UsesMinError
                ? "//   error: starts at zero (including min_step_key and has_min_step)"
                : "//   error: starts at zero");
            foreach (var err in context.Errors)
            {
                sb.Append(". ").Append(err.Code).Append(" = ").Append(err.ExceptionName).Append(", line ").Append(err.Line);
                if (err.MessageTemplate is not null)
                    sb.Append(", \"").Append(err.MessageTemplate).Append('"');
            }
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
        if (method.IsInstanceMember && method.OwnerClass is { } owner)
            list.Add(($"{owner.CudaName}*", "c2c_this"));
        foreach (var param in method.Parameters)
            AddParamSignature(param, list);
        foreach (var s in context.GetUsedStatics(method))
        {
            if (s.Kind == MarkedStaticKind.ComputedParameter)
            {
                list.Add((s.IsArray ? $"const {FormatType(s.ElementType)}*" : $"const {FormatType(s.ElementType)}", s.CudaName));
                if (s.IsArray)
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
            AddReturnParameters(method, list);
        if (method.UsesMemoryArena)
        {
            list.Add(("char*", "memory"));
            list.Add(("long long", "memory_length"));
            if (!method.IsEntryPoint)
                list.Add(("unsigned long long*", "memory_used"));
        }
        if (method.UsesError)
            list.Add(("csharp2cuda_error*", "error"));
        return list;
    }

    private void AddReturnParameters(MarkedMethodPlan method, List<(string, string)> list)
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
            case MarkedParamKind.LocalListRef:
                list.Add(($"csharp2cuda_list<{FormatType(((INamedTypeSymbol)param.Symbol.Type).TypeArguments[0])}>*", param.Name));
                break;
            case MarkedParamKind.HeapObject:
            case MarkedParamKind.ValueObjectRef:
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
        if (CudaMarkedMethodTranspiler.IsListType(type) &&
            type is INamedTypeSymbol { TypeArguments.Length: 1 } listType)
        {
            context.UsesListHelper = true;
            return $"csharp2cuda_list<{FormatType(listType.TypeArguments[0])}>";
        }
        if (type is IArrayTypeSymbol { Rank: 1 } arrType)
            return $"{FormatType(arrType.ElementType)}*";
        if (type is IArrayTypeSymbol { Rank: 2 } arr2DType)
            return $"{FormatType(arr2DType.ElementType)}*";
        if (TryFormatFunctionsType(type, out var funcType))
            return funcType;
        if (type is INamedTypeSymbol clsNamed && context.ClassPlans.TryGetValue(clsNamed, out var clsPlan))
            return clsPlan.NeedsHeap ? $"{clsPlan.CudaName}*" : clsPlan.CudaName;
        if (type is INamedTypeSymbol named && context.StructNames.TryGetValue(named, out var structName))
            return structName;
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
        var state = new EmitState(method, body, BuildReservedNames(method));
        if (method.Syntax.Body is { } block)
        {
            EmitStatements(block.Statements, state, "    ");
        }
        else if (method.Syntax.ExpressionBody?.Expression is { } expr)
        {
            if (method.IsEntryPoint && method.ReturnKind == MarkedReturnKind.Sequence)
            {
                var retSym = method.Model.GetSymbolInfo(expr).Symbol;
                if (method.ReturnedArrayLocal is { } arrLocal && SymbolEqualityComparer.Default.Equals(retSym, arrLocal))
                {
                    EmitReturnJump(state, "    ");
                }
                else
                {
                    context.Diagnostics.Add(Diagnostic.Create(
                        CudaDiagnostics.NoTranslation,
                        expr.GetLocation(),
                        method.Symbol.Name,
                        "only the array created for 'result' can be returned",
                        "Allocate the returned array with 'var output = new T[n];' and return 'output'"));
                }
            }
            else
            {
                var pre = new List<string>();
                var rendered = LowerExpression(expr, state, pre);
                EmitPre(pre, state, "    ");
                EmitReturnValue(rendered, method, state, "    ");
            }
        }
        method.RenderedBody = body.ToString();
    }

    private HashSet<string> BuildReservedNames(MarkedMethodPlan method)
    {
        var reserved = new HashSet<string>(StringComparer.Ordinal)
        {
            "result", "result_length", "result_count", "error"
        };
        foreach (var field in method.TupleFields)
            reserved.Add("result_" + field.Name);
        foreach (var p in method.Parameters)
        {
            reserved.Add(p.Name);
            reserved.Add(p.Name + "_length");
            reserved.Add(p.Name + "_count");
            reserved.Add(p.Name + "_rows");
            reserved.Add(p.Name + "_columns");
        }
        foreach (var s in context.GetUsedStatics(method))
        {
            reserved.Add(s.CudaName);
            reserved.Add(s.CudaName + "_length");
        }
        return reserved;
    }

    private void EmitStatements(SyntaxList<StatementSyntax> statements, EmitState state, string indent)
    {
        foreach (var statement in statements)
            EmitStatement(statement, state, indent);
    }

    private void EmitBlock(BlockSyntax block, EmitState state, string indent)
    {
        var oomSlot = new BlockOomSlot();
        state.BlockOomFrames.Push(oomSlot);
        state.Body.Append(indent).Append('{').Append(nl);
        EmitStatements(block.Statements, state, indent + "    ");
        state.BlockOomFrames.Pop();
        for (var k = 0; k < oomSlot.OpenElseBraces; k++)
            state.Body.Append(indent).Append("    ").Append('}').Append(nl);
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitStatement(StatementSyntax statement, EmitState state, string indent)
    {
        if (state.Method.DirectiveStatements.Contains(statement))
            return;
        var pre = new List<string>();
        switch (statement)
        {
            case BlockSyntax block:
                EmitBlock(block, state, indent);
                break;
            case LockStatementSyntax lockStmt:
                state.Body.Append(indent).Append("/* lock elided: single-thread marked method */").Append(nl);
                EmitStatement(lockStmt.Statement, state, indent);
                break;
            case CheckedStatementSyntax checkedStmt when checkedStmt.IsKind(SyntaxKind.UncheckedStatement) || IsAllowedCheckedSumStatement(checkedStmt, state.Method.Model):
                EmitStatement(checkedStmt.Block, state, indent);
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
                EmitForDispatch(forStmt, state, indent);
                break;
            case ThrowStatementSyntax throwStmt:
                EmitThrowStatement(throwStmt, state, indent, pre);
                break;
            case TryStatementSyntax tryStmt:
                EmitTryStatement(tryStmt, state, indent);
                break;
            case WhileStatementSyntax whileStmt:
                EmitWhileStatement(whileStmt, state, indent, pre);
                break;
            case DoStatementSyntax doStmt:
                EmitDoStatement(doStmt, state, indent);
                break;
            case ForEachStatementSyntax forEachStmt:
                EmitForEachStatement(forEachStmt, state, indent);
                break;
            case ReturnStatementSyntax returnStmt:
                EmitReturnStatement(returnStmt, state, indent, pre);
                break;
            case BreakStatementSyntax or ContinueStatementSyntax:
                state.Body.Append(indent).Append(statement is BreakStatementSyntax ? "break;" : "continue;").Append(nl);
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

    private static string ErrorReturnStatement(EmitState state) =>
        state.Method.IsEntryPoint || state.Method.ReturnKind == MarkedReturnKind.Void
            ? "return;"
            : "return {};";

    private void EmitLocalDeclaration(LocalDeclarationStatementSyntax localDecl, EmitState state, string indent, List<string> pre)
    {
        foreach (var variable in localDecl.Declaration.Variables)
        {
            if (state.Method.Model.GetDeclaredSymbol(variable) is not ILocalSymbol local)
                continue;
            if (context.LockOnlyObjects.Contains(local))
                continue;
            if (state.Method.IsEntryPoint &&
                state.Method.ReturnKind == MarkedReturnKind.Sequence &&
                state.Method.ReturnedArrayLocal is null &&
                variable.Initializer?.Value is ArrayCreationExpressionSyntax { Type.RankSpecifiers.Count: 1 } arrCreate &&
                arrCreate.Type.RankSpecifiers[0].Sizes.Count == 1)
            {
                EmitReturnedArrayLocal(localDecl, local, arrCreate, state, indent, pre);
                continue;
            }
            if (CudaMarkedMethodTranspiler.IsListType(local.Type) &&
                variable.Initializer?.Value is BaseObjectCreationExpressionSyntax listCreate)
            {
                EmitLocalListInit(localDecl, local, listCreate, state, indent, pre);
                continue;
            }
            if (variable.Initializer?.Value is ArrayCreationExpressionSyntax { Type.RankSpecifiers.Count: 1 } dynArr &&
                dynArr.Type.RankSpecifiers[0].Sizes.Count == 1 &&
                local.Type is IArrayTypeSymbol { Rank: 1 } dynArrType)
            {
                EmitDynamicArrayLocal(localDecl, local, dynArr, dynArrType, state, indent, pre);
                continue;
            }
            if (variable.Initializer?.Value is ArrayCreationExpressionSyntax { Type.RankSpecifiers.Count: 1 } dynArr2D &&
                dynArr2D.Type.RankSpecifiers[0].Sizes.Count == 2 &&
                local.Type is IArrayTypeSymbol { Rank: 2 } dynArr2DType)
            {
                EmitDynamicArray2DLocal(localDecl, local, dynArr2D, dynArr2DType, state, indent, pre);
                continue;
            }
            var cudaName = state.RegisterLocal(local);
            var typeName = FormatType(local.Type);
            if (variable.Initializer is null)
            {
                state.Body.Append(indent).Append(typeName).Append(' ').Append(cudaName).Append(" = {};").Append(nl);
                continue;
            }
            var value = LowerExpression(variable.Initializer.Value, state, pre);
            EmitPre(pre, state, indent);
            if (variable.Initializer.Value is InvocationExpressionSyntax initInv &&
                initInv.Expression is MemberAccessExpressionSyntax initMa &&
                string.Equals(initMa.Name.Identifier.ValueText, "ToArray", StringComparison.Ordinal) &&
                CudaMarkedMethodTranspiler.IsListType(state.Method.Model.GetTypeInfo(initMa.Expression).Type))
            {
                state.LengthNames[local] = $"{value}_length";
            }
            state.Body.Append(indent).Append(typeName).Append(' ').Append(cudaName).Append(" = ").Append(value).Append(';').Append(nl);
        }
    }

    private void EmitForDispatch(ForStatementSyntax forStmt, EmitState state, string indent)
    {
        var savedHas = state.HasPendingUnroll;
        var savedCount = state.PendingUnrollCount;
        if (state.Method.UnrollPragmas.TryGetValue(forStmt, out var count))
        {
            state.HasPendingUnroll = true;
            state.PendingUnrollCount = count;
        }
        try
        {
            if (state.Method.LoopsBySyntax.TryGetValue(forStmt, out var loopInfo))
                EmitParallelOrStructuredFor(forStmt, loopInfo, state, indent);
            else
                EmitPlainForStatement(forStmt, state, indent);
        }
        finally
        {
            state.HasPendingUnroll = savedHas;
            state.PendingUnrollCount = savedCount;
        }
    }

    private void EmitUnrollPragma(StatementSyntax loopStmt, EmitState state, string indent)
    {
        if (!state.Method.UnrollPragmas.TryGetValue(loopStmt, out var count))
            return;
        if (count is { } factor)
            state.Body.Append(indent).Append("#pragma unroll ").Append(factor.ToString(CultureInfo.InvariantCulture)).Append(nl);
        else
            state.Body.Append(indent).Append("#pragma unroll").Append(nl);
    }

    private void EmitPendingUnrollPragma(EmitState state, string indent)
    {
        if (!state.HasPendingUnroll)
            return;
        if (state.PendingUnrollCount is { } factor)
            state.Body.Append(indent).Append("#pragma unroll ").Append(factor.ToString(CultureInfo.InvariantCulture)).Append(nl);
        else
            state.Body.Append(indent).Append("#pragma unroll").Append(nl);
        state.HasPendingUnroll = false;
        state.PendingUnrollCount = null;
    }

    private void EmitDynamicArrayLocal(
        LocalDeclarationStatementSyntax localDecl,
        ILocalSymbol local,
        ArrayCreationExpressionSyntax dynArr,
        IArrayTypeSymbol dynArrType,
        EmitState state,
        string indent,
        List<string> pre)
    {
        var arrName = state.RegisterLocal(local);
        var lenVar = state.RegisterLocalLengthName(local);
        var len = LowerExpression(dynArr.Type.RankSpecifiers[0].Sizes[0], state, pre);
        EmitPre(pre, state, indent);
        state.LocalArrays.Add(local);
        state.Method.UsesMemoryArena = true;
        state.Method.UsesError = true;
        context.UsesMemoryArena = true;
        var oomCode = context.RegisterError("OutOfMemoryException", localDecl.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Not enough memory for array allocation.");
        var ovCode = context.RegisterError("OverflowException", localDecl.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Arithmetic operation resulted in an overflow.");
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var elemType = FormatType(dynArrType.ElementType);
        state.Body.Append(indent).Append("int ").Append(lenVar).Append(" = ").Append(len).Append(';').Append(nl);
        state.Body.Append(indent).Append("if (").Append(lenVar).Append(" < 0) ").Append(BuildErrorActionStatement(state, ovCode)).Append(nl);
        state.Body.Append(indent).Append(elemType).Append("* ").Append(arrName).Append(" = csharp2cuda_new<").Append(elemType).Append(">(memory, memory_length, ").Append(memUsed).Append(", ").Append(lenVar).Append(", error, ").Append(oomCode).Append(");").Append(nl);
        if (state.Method.NeedsCooperativeKernel &&
            state.TryFrames.Count == 0 &&
            !state.SkipNonLocalWrites &&
            !state.InOneRoundMinError &&
            !state.InPhaseTwoWrite &&
            state.ThreadZeroExitLabel is null)
        {
            if (state.ControlDepth == 0)
            {
                state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
                state.Body.Append(indent).Append("if (error != nullptr && error->code != 0) return;").Append(nl);
            }
            else if (state.InParallelBody)
            {
                state.Body.Append(indent).Append("if (").Append(arrName).Append(" == nullptr) ").Append(BuildErrorActionStatement(state, oomCode)).Append(nl);
            }
            else
            {
                if (state.BlockOomFrames.Count > 0)
                {
                    state.BlockOomFrames.Peek().OpenElseBraces++;
                    state.Body.Append(indent).Append("if (").Append(arrName).Append(" == nullptr) { csharp2cuda_throw(error, ").Append(oomCode).Append("); }").Append(nl);
                    state.Body.Append(indent).Append("else").Append(nl);
                    state.Body.Append(indent).Append('{').Append(nl);
                }
                else
                {
                    state.Body.Append(indent).Append("if (").Append(arrName).Append(" == nullptr) csharp2cuda_throw(error, ").Append(oomCode).Append(");").Append(nl);
                }
            }
        }
        else
        {
            state.Body.Append(indent).Append("if (").Append(arrName).Append(" == nullptr) ").Append(BuildErrorActionStatement(state, oomCode)).Append(nl);
        }
    }

    private void EmitReturnedArrayLocal(
        LocalDeclarationStatementSyntax localDecl,
        ILocalSymbol local,
        ArrayCreationExpressionSyntax arrCreate,
        EmitState state,
        string indent,
        List<string> pre)
    {
        state.Method.ReturnedArrayLocal = local;
        state.Method.ReturnedArrayLengthExpr = arrCreate.Type.RankSpecifiers[0].Sizes[0];
        var len = LowerExpression(arrCreate.Type.RankSpecifiers[0].Sizes[0], state, pre);
        EmitPre(pre, state, indent);
        state.Method.UsesError = true;
        var lenVar = state.RegisterLocalLengthName(local);
        var idxVar = state.NextTemp("c2c_i");
        var code = context.RegisterError("ArgumentException", localDecl.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Result buffer is too small or length is negative.");
        state.Body.Append(indent).Append("int ").Append(lenVar).Append(" = ").Append(len).Append(';').Append(nl);
        state.Body.Append(indent).Append("if (").Append(lenVar).Append(" < 0 || result_length < ").Append(lenVar).Append(") ").Append(BuildErrorActionStatement(state, code)).Append(nl);
        if (state.Method.HasParallelLoops)
        {
            state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0) *result_count = ").Append(lenVar).Append(';').Append(nl);
            state.Body.Append(indent).Append("for (long long ").Append(idxVar).Append(" = csharp2cuda_thread(); ").Append(idxVar).Append(" < ").Append(lenVar).Append("; ").Append(idxVar).Append(" += csharp2cuda_threads()) result[").Append(idxVar).Append("] = {};").Append(nl);
        }
        else
        {
            state.Body.Append(indent).Append("*result_count = ").Append(lenVar).Append(';').Append(nl);
            state.Body.Append(indent).Append("for (int ").Append(idxVar).Append(" = 0; ").Append(idxVar).Append(" < ").Append(lenVar).Append("; ").Append(idxVar).Append("++) result[").Append(idxVar).Append("] = {};").Append(nl);
        }
        state.Aliases[local] = "result";
    }

    private void EmitExpressionStatement(ExpressionSyntax expr, EmitState state, string indent, List<string> pre)
    {
        if (expr is AssignmentExpressionSyntax assign &&
            TryMatchConditionalWriteRewrite(assign, state.Method.Model, out var condExpr, out var valExpr, out var negate))
        {
            var cond = LowerExpression(condExpr, state, pre);
            var lhs = LowerExpression(assign.Left, state, pre);
            var val = LowerExpression(valExpr, state, pre);
            EmitPre(pre, state, indent);
            if (!state.SkipNonLocalWrites || !IsNonLocalWriteTarget(assign.Left, state))
            {
                var test = negate ? $"!({cond})" : cond;
                state.Body.Append(indent).Append("if (").Append(test).Append(") ").Append(lhs).Append(" = ").Append(val).Append(';').Append(nl);
            }
            return;
        }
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
        state.ControlDepth++;
        state.BranchDepth++;
        EmitStatement(ifStmt.Statement, state, ifStmt.Statement is BlockSyntax ? indent : indent + "    ");
        if (ifStmt.Else is not null)
        {
            state.Body.Append(indent).Append("else").Append(nl);
            EmitStatement(ifStmt.Else.Statement, state, ifStmt.Else.Statement is BlockSyntax ? indent : indent + "    ");
        }
        state.BranchDepth--;
        state.ControlDepth--;
    }

    private void EmitPlainForStatement(ForStatementSyntax forStmt, EmitState state, string indent)
    {
        var initPre = new List<string>();
        var condPre = new List<string>();
        var incPre = new List<string>();
        var init = BuildForInitializer(forStmt, state, initPre);
        var cond = forStmt.Condition is null ? string.Empty : LowerExpression(forStmt.Condition, state, condPre);
        var inc = string.Join(", ", forStmt.Incrementors.Select(i => LowerExpression(i, state, incPre)));
        EmitPre(initPre, state, indent);
        if (condPre.Count == 0 && incPre.Count == 0)
        {
            EmitPendingUnrollPragma(state, indent);
            state.Body.Append(indent).Append("for (").Append(init).Append("; ").Append(cond).Append("; ").Append(inc).Append(')').Append(nl);
            state.ControlDepth++;
            EmitStatement(forStmt.Statement, state, forStmt.Statement is BlockSyntax ? indent : indent + "    ");
            state.ControlDepth--;
            return;
        }
        state.Body.Append(indent).Append('{').Append(nl);
        var innerIndent = indent + "    ";
        if (!string.IsNullOrEmpty(init))
            state.Body.Append(innerIndent).Append(init).Append(';').Append(nl);
        if (incPre.Count == 0)
        {
            EmitPendingUnrollPragma(state, innerIndent);
            state.Body.Append(innerIndent).Append("for (; ; ").Append(inc).Append(')').Append(nl);
            state.Body.Append(innerIndent).Append('{').Append(nl);
        }
        else
        {
            EmitDeferredIncrementForHeader(state, innerIndent, incPre, inc);
        }
        EmitPre(condPre, state, innerIndent + "    ");
        if (!string.IsNullOrEmpty(cond))
            state.Body.Append(innerIndent).Append("    if (!(").Append(cond).Append(")) break;").Append(nl);
        state.ControlDepth++;
        EmitStatement(forStmt.Statement, state, innerIndent + "    ");
        state.ControlDepth--;
        state.Body.Append(innerIndent).Append('}').Append(nl);
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitDeferredIncrementForHeader(EmitState state, string innerIndent, List<string> incPre, string inc)
    {
        var firstFlag = state.NextTemp("c2c_first");
        state.Body.Append(innerIndent).Append("bool ").Append(firstFlag).Append(" = true;").Append(nl);
        EmitPendingUnrollPragma(state, innerIndent);
        state.Body.Append(innerIndent).Append("for (; ;)").Append(nl);
        state.Body.Append(innerIndent).Append('{').Append(nl);
        state.Body.Append(innerIndent).Append("    if (!").Append(firstFlag).Append(") { ");
        foreach (ref readonly var p in CollectionsMarshal.AsSpan(incPre))
            state.Body.Append(p).Append(' ');
        if (!string.IsNullOrEmpty(inc))
            state.Body.Append(inc).Append("; ");
        state.Body.Append('}').Append(nl);
        state.Body.Append(innerIndent).Append("    ").Append(firstFlag).Append(" = false;").Append(nl);
    }

    private string BuildForInitializer(ForStatementSyntax forStmt, EmitState state, List<string> pre)
    {
        if (forStmt.Declaration is { Variables.Count: > 0 } decl)
        {
            var type = state.Method.Model.GetTypeInfo(decl.Type).Type!;
            var parts = new List<string>();
            foreach (var v in decl.Variables)
            {
                var local = state.Method.Model.GetDeclaredSymbol(v) as ILocalSymbol;
                var name = local is not null ? state.RegisterLocal(local) : v.Identifier.ValueText;
                var val = v.Initializer is null ? "{}" : LowerExpression(v.Initializer.Value, state, pre);
                parts.Add($"{name} = {val}");
            }
            return $"{FormatType(type)} {string.Join(", ", parts)}";
        }
        return forStmt.Initializers.Count > 0
            ? string.Join(", ", forStmt.Initializers.Select(i => LowerExpression(i, state, pre)))
            : string.Empty;
    }

    private void EmitWhileStatement(WhileStatementSyntax whileStmt, EmitState state, string indent, List<string> pre)
    {
        var condPre = new List<string>();
        var cond = LowerExpression(whileStmt.Condition, state, condPre);
        EmitPre(pre, state, indent);
        if (condPre.Count == 0)
        {
            EmitUnrollPragma(whileStmt, state, indent);
            state.Body.Append(indent).Append("while (").Append(cond).Append(')').Append(nl);
            state.ControlDepth++;
            state.BranchDepth++;
            EmitStatement(whileStmt.Statement, state, whileStmt.Statement is BlockSyntax ? indent : indent + "    ");
            state.BranchDepth--;
            state.ControlDepth--;
            return;
        }
        EmitUnrollPragma(whileStmt, state, indent);
        state.Body.Append(indent).Append("while (true)").Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        EmitPre(condPre, state, indent + "    ");
        state.Body.Append(indent).Append("    if (!(").Append(cond).Append(")) break;").Append(nl);
        state.ControlDepth++;
        state.BranchDepth++;
        EmitStatement(whileStmt.Statement, state, indent + "    ");
        state.BranchDepth--;
        state.ControlDepth--;
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitDoStatement(DoStatementSyntax doStmt, EmitState state, string indent)
    {
        var condPre = new List<string>();
        var cond = LowerExpression(doStmt.Condition, state, condPre);
        EmitUnrollPragma(doStmt, state, indent);
        if (condPre.Count == 0)
        {
            state.Body.Append(indent).Append("do").Append(nl);
            state.ControlDepth++;
            state.BranchDepth++;
            EmitStatement(doStmt.Statement, state, doStmt.Statement is BlockSyntax ? indent : indent + "    ");
            state.BranchDepth--;
            state.ControlDepth--;
            state.Body.Append(indent).Append("while (").Append(cond).Append(");").Append(nl);
            return;
        }
        state.Body.Append(indent).Append("while (true)").Append(nl).Append(indent).Append('{').Append(nl);
        state.ControlDepth++;
        state.BranchDepth++;
        EmitStatement(doStmt.Statement, state, indent + "    ");
        state.BranchDepth--;
        state.ControlDepth--;
        EmitPre(condPre, state, indent + "    ");
        state.Body.Append(indent).Append("    if (!(").Append(cond).Append(")) break;").Append(nl);
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitForEachStatement(ForEachStatementSyntax forEachStmt, EmitState state, string indent)
    {
        var pre = new List<string>();
        var srcSym = state.Method.Model.GetSymbolInfo(forEachStmt.Expression).Symbol;
        var src = LowerExpression(forEachStmt.Expression, state, pre);
        if (IsInterfaceSequenceParam(srcSym, state.Method))
            EmitInterfaceNullGuard(src, forEachStmt.Expression.GetLocation(), state, pre);
        EmitPre(pre, state, indent);
        var isLocalList = srcSym is not null && state.LocalLists.Contains(srcSym);
        var isListRef = IsLocalListRefParam(srcSym, state.Method);
        var isWritableList = IsWritableListParam(srcSym, state.Method);
        var bound = isLocalList ? $"{src}.count" : isListRef ? $"{src}->count" : isWritableList ? $"(*{src}_count)" : $"{src}_length";
        var elemAccess = isLocalList ? $"{src}.data" : isListRef ? $"{src}->data" : src;
        var indexName = state.NextTemp("c2c_i");
        var elemType = state.Method.Model.GetTypeInfo(forEachStmt.Type).Type!;
        var itemSym = state.Method.Model.GetDeclaredSymbol(forEachStmt);
        var itemName = itemSym is not null ? state.RegisterLocal(itemSym) : forEachStmt.Identifier.ValueText;
        EmitUnrollPragma(forEachStmt, state, indent);
        state.Body.Append(indent).Append("for (int ").Append(indexName).Append(" = 0; ").Append(indexName).Append(" < ").Append(bound).Append("; ").Append(indexName).Append("++)").Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        state.Body.Append(indent).Append("    ").Append(FormatType(elemType)).Append(' ').Append(itemName).Append(" = ").Append(elemAccess).Append('[').Append(indexName).Append("];").Append(nl);
        state.ControlDepth++;
        EmitStatement(forEachStmt.Statement, state, indent + "    ");
        state.ControlDepth--;
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitReturnStatement(ReturnStatementSyntax returnStmt, EmitState state, string indent, List<string> pre)
    {
        if (returnStmt.Expression is null)
        {
            EmitReturnJump(state, indent);
            return;
        }
        if (state.Method.IsEntryPoint && state.Method.ReturnKind == MarkedReturnKind.Sequence)
        {
            var retSym = state.Method.Model.GetSymbolInfo(returnStmt.Expression).Symbol;
            if (state.Method.ReturnedArrayLocal is { } arrLocal && SymbolEqualityComparer.Default.Equals(retSym, arrLocal))
            {
                EmitReturnJump(state, indent);
                return;
            }
            if (TryEmitEntryListReturn(returnStmt, state, indent, pre))
                return;
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                returnStmt.GetLocation(),
                state.Method.Symbol.Name,
                "only the array created for 'result' can be returned",
                "Allocate the returned array with 'var output = new T[n];' and return 'output'"));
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
            EmitReturnJump(state, indent);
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
            if (state.TryFrames.Count > 0)
            {
                var frame = state.TryFrames.Peek();
                state.Body.Append(indent).Append(frame.ReturnValueVar).Append(" = ").Append(lowered).Append(';').Append(nl);
                state.Body.Append(indent).Append(frame.HasReturnVar).Append(" = true;").Append(nl);
                state.Body.Append(indent).Append("goto ").Append(frame.FinallyLabel).Append(';').Append(nl);
                return;
            }
            state.Body.Append(indent).Append("return ").Append(lowered).Append(';').Append(nl);
            return;
        }
        if (method.ReturnKind == MarkedReturnKind.Scalar)
            state.Body.Append(indent).Append("*result = ").Append(lowered).Append(';').Append(nl);
        EmitReturnJump(state, indent);
    }

    private void EmitReturnJump(EmitState state, string indent)
    {
        if (state.TryFrames.Count > 0)
        {
            var frame = state.TryFrames.Peek();
            state.Body.Append(indent).Append(frame.HasReturnVar).Append(" = true;").Append(nl);
            state.Body.Append(indent).Append("goto ").Append(frame.FinallyLabel).Append(';').Append(nl);
            return;
        }
        state.Body.Append(indent).Append("return;").Append(nl);
    }

    private string LowerExpression(ExpressionSyntax expr, EmitState state, List<string> pre)
    {
        switch (expr)
        {
            case ParenthesizedExpressionSyntax paren:
                return $"({LowerExpression(paren.Expression, state, pre)})";
            case CheckedExpressionSyntax checkedExpr when checkedExpr.IsKind(SyntaxKind.UncheckedExpression):
                return LowerExpression(checkedExpr.Expression, state, pre);
            case LiteralExpressionSyntax lit:
                return LowerLiteral(lit, state);
            case IdentifierNameSyntax id:
                return LowerIdentifier(id, state);
            case DefaultExpressionSyntax:
                return "{}";
            case DeclarationExpressionSyntax { Designation: SingleVariableDesignationSyntax v } decl:
                var localSym = state.Method.Model.GetDeclaredSymbol(v) as ILocalSymbol;
                var declType = localSym?.Type ?? state.Method.Model.GetTypeInfo(decl.Type).Type!;
                var name = localSym is not null ? state.RegisterLocal(localSym) : v.Identifier.ValueText;
                pre.Add($"{FormatType(declType)} {name} = {{}};");
                return name;
            case BinaryExpressionSyntax binary:
                return LowerBinary(binary, state, pre);
            case PrefixUnaryExpressionSyntax prefix:
                return LowerPrefix(prefix, state, pre);
            case PostfixUnaryExpressionSyntax postfix:
                return LowerPostfix(postfix, state, pre);
            case AssignmentExpressionSyntax assign:
                return LowerAssignment(assign, state, pre);
            case ConditionalExpressionSyntax cond:
                return LowerConditional(cond, state, pre);
            case CastExpressionSyntax cast:
                return LowerCast(cast, state, pre);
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
            case ImplicitObjectCreationExpressionSyntax impCreation:
                return LowerObjectCreation(impCreation, state, pre);
            case WithExpressionSyntax withExpr:
                return LowerWithExpression(withExpr, state, pre);
            case ThisExpressionSyntax:
                return state.Method.OwnerClass is { NeedsHeap: false } ? "(*c2c_this)" : "c2c_this";
            case BaseExpressionSyntax:
                return state.Method.OwnerClass?.BasePlan is { } basePlan ? $"(({basePlan.CudaName}*)c2c_this)" : "c2c_this";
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
        var constant = state.Method.Model.GetConstantValue(lit);
        var type = ResolveExpressionType(lit, state);
        if (constant.HasValue)
            return MarkedLiteralFormatter.Format(constant.Value, type);
        return lit.Token.Text.Replace("_", string.Empty, StringComparison.Ordinal);
    }

    private string LowerIdentifier(IdentifierNameSyntax id, EmitState state)
    {
        var symbol = state.Method.Model.GetSymbolInfo(id).Symbol;
        if (symbol is not null && state.Aliases.TryGetValue(symbol, out var alias))
            return alias;
        if (symbol is not null && state.LocalNames.TryGetValue(symbol, out var localName))
            return localName;
        if (symbol is IParameterSymbol param)
        {
            var mapped = state.Method.Parameters.FirstOrDefault(p => SymbolEqualityComparer.Default.Equals(p.Symbol, param));
            var paramName = mapped?.Name ?? param.Name;
            return mapped?.Kind == MarkedParamKind.RefOrOutScalar ? $"(*{paramName})" : paramName;
        }
        if (TryLowerFunctionsIdentifier(symbol, out var funcId))
            return funcId;
        if (symbol is IFieldSymbol { IsStatic: true } field)
        {
            if (field.HasConstantValue)
                return MarkedLiteralFormatter.Format(field.ConstantValue, field.Type);
            if (context.Statics.TryGetValue(field, out var staticEntry))
            {
                return staticEntry.Kind == MarkedStaticKind.WrittenParameter && !staticEntry.IsArray
                    ? $"(*{staticEntry.CudaName})"
                    : staticEntry.CudaName;
            }
        }
        if (symbol is IFieldSymbol { IsStatic: false } instField && state.Method.IsInstanceMember)
            return $"c2c_this->{instField.Name}";
        if (symbol is IPropertySymbol { IsStatic: false } instProp && state.Method.IsInstanceMember)
        {
            if (context.PropertyPlans.TryGetValue(instProp, out var pp) && pp.GetterName is { } gn)
            {
                var pArgs = new List<string> { "c2c_this" };
                AppendObjectExtraArgs(pArgs, pp.UsesMemoryArena, pp.UsesError, state);
                return $"{gn}({string.Join(", ", pArgs)})";
            }
            return $"c2c_this->{instProp.Name}";
        }
        return id.Identifier.ValueText;
    }

    private string LowerCast(CastExpressionSyntax cast, EmitState state, List<string> pre)
    {
        var target = state.Method.Model.GetTypeInfo(cast.Type).Type!;
        if (target is INamedTypeSymbol targetNamed && context.ClassPlans.TryGetValue(targetNamed, out var tp) && tp.IsPolymorphic)
            return LowerHierarchyAsOrCast(cast.Expression, target, throwOnFail: true, cast.GetLocation(), state, pre);
        var source = state.Method.Model.GetTypeInfo(cast.Expression).Type;
        var operand = LowerExpression(cast.Expression, state, pre);
        if (source?.SpecialType is SpecialType.System_Double or SpecialType.System_Single &&
            CudaMarkedMethodTranspiler.IsIntegralType(target))
        {
            context.UsesFloatToIntHelpers = true;
            var prefix = source.SpecialType == SpecialType.System_Double ? "f64" : "f32";
            var suffix = target.SpecialType switch
            {
                SpecialType.System_SByte => "i8",
                SpecialType.System_Byte => "u8",
                SpecialType.System_Int16 => "i16",
                SpecialType.System_UInt16 or SpecialType.System_Char => "u16",
                SpecialType.System_Int32 => "i32",
                SpecialType.System_UInt32 => "u32",
                SpecialType.System_Int64 => "i64",
                SpecialType.System_UInt64 => "u64",
                _ => "i32"
            };
            return $"csharp2cuda_{prefix}_to_{suffix}({operand})";
        }
        if (CudaMarkedMethodTranspiler.IsIntegralType(source) && target.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            context.UsesIntHelpers = true;
            return target.SpecialType switch
            {
                SpecialType.System_SByte => $"csharp2cuda_i8_from_bits((unsigned int)({operand}))",
                SpecialType.System_Int16 => $"csharp2cuda_i16_from_bits((unsigned int)({operand}))",
                SpecialType.System_Int32 => $"csharp2cuda_i32_from_bits((unsigned int)({operand}))",
                SpecialType.System_Int64 => $"csharp2cuda_i64_from_bits((unsigned long long)({operand}))",
                _ => $"(({FormatType(target)})({operand}))"
            };
        }
        return $"(({FormatType(target)})({operand}))";
    }

    private string LowerConditional(ConditionalExpressionSyntax cond, EmitState state, List<string> pre)
    {
        var condition = LowerExpression(cond.Condition, state, pre);
        var truePre = new List<string>();
        var falsePre = new List<string>();
        var whenTrue = LowerExpression(cond.WhenTrue, state, truePre);
        var whenFalse = LowerExpression(cond.WhenFalse, state, falsePre);
        if (truePre.Count == 0 && falsePre.Count == 0)
            return $"(({condition}) ? ({whenTrue}) : ({whenFalse}))";
        var resultType = ResolveExpressionType(cond, state);
        if (resultType is null)
        {
            ReportUnresolvedExpressionType(
                cond,
                "conditional expression has no resolved result type",
                "Add an explicit target type or cast one branch to the common type",
                state);
            return "0";
        }
        var temp = state.NextTemp("c2c_sel");
        pre.Add($"{FormatType(resultType)} {temp} = {{}};");
        pre.Add($"if ({condition}) {{ {string.Join(" ", truePre)} {temp} = {whenTrue}; }} else {{ {string.Join(" ", falsePre)} {temp} = {whenFalse}; }}");
        return temp;
    }

    private static ITypeSymbol? ResolveExpressionType(ExpressionSyntax expr, EmitState state)
    {
        var typeInfo = state.Method.Model.GetTypeInfo(expr);
        return typeInfo.Type ?? typeInfo.ConvertedType;
    }

    private void ReportUnresolvedExpressionType(SyntaxNode node, string reason, string fix, EmitState state) =>
        context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            node.GetLocation(),
            state.Method.Symbol.Name,
            reason,
            fix));

    private string LowerBinary(BinaryExpressionSyntax binary, EmitState state, List<string> pre)
    {
        if (binary.IsKind(SyntaxKind.IsExpression) && state.Method.Model.GetTypeInfo(binary.Right).Type is { } isTarget)
            return LowerHierarchyTypeCheck(binary.Left, isTarget, null, state, pre);
        if (binary.IsKind(SyntaxKind.AsExpression) && state.Method.Model.GetTypeInfo(binary.Right).Type is { } asTarget)
            return LowerHierarchyAsOrCast(binary.Left, asTarget, throwOnFail: false, binary.GetLocation(), state, pre);
        if (binary.IsKind(SyntaxKind.LogicalAndExpression) || binary.IsKind(SyntaxKind.LogicalOrExpression))
        {
            var lhs = LowerExpression(binary.Left, state, pre);
            var rhsPre = new List<string>();
            var rhs = LowerExpression(binary.Right, state, rhsPre);
            if (rhsPre.Count == 0)
                return $"({lhs} {binary.OperatorToken.Text} {rhs})";
            var condTemp = state.NextTemp("c2c_cond");
            pre.Add($"bool {condTemp} = {lhs};");
            var guard = binary.IsKind(SyntaxKind.LogicalAndExpression) ? condTemp : $"!{condTemp}";
            pre.Add($"if ({guard}) {{ {string.Join(" ", rhsPre)} {condTemp} = ({rhs}); }}");
            return condTemp;
        }
        var leftType = state.Method.Model.GetTypeInfo(binary.Left).Type;
        var rightType = state.Method.Model.GetTypeInfo(binary.Right).Type;
        var resultType = state.Method.Model.GetTypeInfo(binary).Type;
        if (TryLowerNullableBinary(binary, leftType, rightType, state, pre, out var nullableResult))
            return nullableResult;
        if ((binary.IsKind(SyntaxKind.EqualsExpression) || binary.IsKind(SyntaxKind.NotEqualsExpression)) &&
            leftType is INamedTypeSymbol recL && recL.IsRecord && context.ClassPlans.TryGetValue(recL, out var recPlan))
        {
            context.RecordEqualityTypes.Add(recL);
            var lRec = LowerExpression(binary.Left, state, pre);
            var rRec = LowerExpression(binary.Right, state, pre);
            var eqCall = $"csharp2cuda_eq_{recPlan.CudaName}({lRec}, {rRec})";
            return binary.IsKind(SyntaxKind.EqualsExpression) ? eqCall : $"(!{eqCall})";
        }

        var left = LowerExpression(binary.Left, state, pre);
        var right = LowerExpression(binary.Right, state, pre);
        var isDouble = resultType?.SpecialType == SpecialType.System_Double || leftType?.SpecialType == SpecialType.System_Double || rightType?.SpecialType == SpecialType.System_Double;
        var isFloat = !isDouble && (resultType?.SpecialType == SpecialType.System_Single || leftType?.SpecialType == SpecialType.System_Single || rightType?.SpecialType == SpecialType.System_Single);
        if (isDouble || isFloat)
            return LowerFloatingBinary(binary.Kind(), left, right, isDouble, binary.OperatorToken.Text);
        if (TryLowerIntegerBinary(binary, resultType ?? leftType, left, right, state, pre, out var intResult))
            return intResult;
        return $"({left} {binary.OperatorToken.Text} {right})";
    }

    private bool TryLowerNullableBinary(
        BinaryExpressionSyntax binary,
        ITypeSymbol? leftType,
        ITypeSymbol? rightType,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        var leftNullable = CudaMarkedMethodTranspiler.IsNullableType(leftType);
        var rightNullable = CudaMarkedMethodTranspiler.IsNullableType(rightType);
        if (binary.IsKind(SyntaxKind.CoalesceExpression))
        {
            var l = LowerExpression(binary.Left, state, pre);
            var r = LowerExpression(binary.Right, state, pre);
            state.Method.UsesNullable = true;
            context.UsesNullable = true;
            rendered = $"(({l}).has_value ? ({l}).value : ({r}))";
            return true;
        }
        if ((binary.IsKind(SyntaxKind.EqualsExpression) || binary.IsKind(SyntaxKind.NotEqualsExpression)) &&
            (leftNullable || rightNullable))
        {
            var isEq = binary.IsKind(SyntaxKind.EqualsExpression);
            state.Method.UsesNullable = true;
            context.UsesNullable = true;
            if (leftNullable && binary.Right.IsKind(SyntaxKind.NullLiteralExpression))
            {
                var l = LowerExpression(binary.Left, state, pre);
                rendered = isEq ? $"(!({l}).has_value)" : $"(({l}).has_value)";
                return true;
            }
            if (rightNullable && binary.Left.IsKind(SyntaxKind.NullLiteralExpression))
            {
                var r = LowerExpression(binary.Right, state, pre);
                rendered = isEq ? $"(!({r}).has_value)" : $"(({r}).has_value)";
                return true;
            }
            if (leftNullable && rightNullable)
            {
                context.UsesNullableEqualsHelper = true;
                var l = LowerExpression(binary.Left, state, pre);
                var r = LowerExpression(binary.Right, state, pre);
                rendered = isEq ? $"csharp2cuda_nullable_equals({l}, {r})" : $"(!csharp2cuda_nullable_equals({l}, {r}))";
                return true;
            }
            var n = LowerExpression(leftNullable ? binary.Left : binary.Right, state, pre);
            var v = LowerExpression(leftNullable ? binary.Right : binary.Left, state, pre);
            var eq = $"(({n}).has_value && (({n}).value == ({v})))";
            rendered = isEq ? eq : $"(!{eq})";
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private static string LowerFloatingBinary(SyntaxKind kind, string left, string right, bool isDouble, string op) =>
        kind switch
        {
            SyntaxKind.AddExpression => $"{(isDouble ? "__dadd_rn" : "__fadd_rn")}({left}, {right})",
            SyntaxKind.SubtractExpression => $"{(isDouble ? "__dsub_rn" : "__fsub_rn")}({left}, {right})",
            SyntaxKind.MultiplyExpression => $"{(isDouble ? "__dmul_rn" : "__fmul_rn")}({left}, {right})",
            SyntaxKind.DivideExpression => $"{(isDouble ? "__ddiv_rn" : "__fdiv_rn")}({left}, {right})",
            SyntaxKind.ModuloExpression => $"{(isDouble ? "fmod" : "fmodf")}({left}, {right})",
            _ => $"({left} {op} {right})"
        };

    private bool TryLowerIntegerBinary(
        BinaryExpressionSyntax binary,
        ITypeSymbol? resultType,
        string left,
        string right,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        if (resultType is null || !CudaMarkedMethodTranspiler.IsIntegralType(resultType))
        {
            rendered = string.Empty;
            return false;
        }
        var is64 = resultType.SpecialType is SpecialType.System_Int64 or SpecialType.System_UInt64;
        var isSigned = resultType.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64;
        if (binary.Kind() is SyntaxKind.DivideExpression or SyntaxKind.ModuloExpression)
        {
            rendered = EmitGuardedDivRem(binary.GetLocation(), binary.IsKind(SyntaxKind.DivideExpression), resultType, is64, isSigned, left, right, state, pre);
            return true;
        }
        var p = isSigned ? (is64 ? "i64" : "i32") : (is64 ? "u64" : "u32");
        switch (binary.Kind())
        {
            case SyntaxKind.AddExpression when isSigned:
            case SyntaxKind.SubtractExpression when isSigned:
            case SyntaxKind.MultiplyExpression when isSigned:
                context.UsesIntHelpers = true;
                var arith = binary.Kind() switch
                {
                    SyntaxKind.AddExpression => "add",
                    SyntaxKind.SubtractExpression => "sub",
                    _ => "mul"
                };
                rendered = $"csharp2cuda_{p}_{arith}({left}, {right})";
                return true;
            case SyntaxKind.LeftShiftExpression:
                context.UsesIntHelpers = true;
                rendered = $"csharp2cuda_{p}_shl({left}, {right})";
                return true;
            case SyntaxKind.RightShiftExpression:
                context.UsesIntHelpers = true;
                rendered = $"csharp2cuda_{p}_shr({left}, {right})";
                return true;
            case SyntaxKind.UnsignedRightShiftExpression:
                context.UsesIntHelpers = true;
                rendered = $"csharp2cuda_{p}_{(isSigned ? "ushr" : "shr")}({left}, {right})";
                return true;
            default:
                rendered = string.Empty;
                return false;
        }
    }

    private string EmitGuardedDivRem(
        Location location,
        bool isDivide,
        ITypeSymbol type,
        bool is64,
        bool isSigned,
        string left,
        string right,
        EmitState state,
        List<string> pre)
    {
        state.Method.UsesError = true;
        var lTemp = state.NextTemp("c2c_l");
        var rTemp = state.NextTemp("c2c_r");
        var cType = FormatType(type);
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var divCode = context.RegisterError("DivideByZeroException", line, "Attempted to divide by zero.");
        pre.Add($"{cType} {lTemp} = {left};");
        pre.Add($"{cType} {rTemp} = {right};");
        pre.Add($"if ({rTemp} == 0) {BuildErrorActionStatement(state, divCode)}");
        if (isSigned)
        {
            var ovCode = context.RegisterError("OverflowException", line, "Arithmetic operation resulted in an overflow.");
            var minLit = is64 ? "(-9223372036854775807LL - 1LL)" : "(-2147483647 - 1)";
            var negOne = is64 ? "-1LL" : "-1";
            pre.Add($"if ({lTemp} == {minLit} && {rTemp} == {negOne}) {BuildErrorActionStatement(state, ovCode)}");
        }
        return $"({lTemp} {(isDivide ? "/" : "%")} {rTemp})";
    }

    private string LowerPrefix(PrefixUnaryExpressionSyntax prefix, EmitState state, List<string> pre)
    {
        var constant = state.Method.Model.GetConstantValue(prefix);
        if (constant.HasValue)
            return MarkedLiteralFormatter.Format(constant.Value, state.Method.Model.GetTypeInfo(prefix).Type);
        var operand = LowerExpression(prefix.Operand, state, pre);
        var type = state.Method.Model.GetTypeInfo(prefix.Operand).Type;
        if (prefix.IsKind(SyntaxKind.UnaryMinusExpression) &&
            type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            context.UsesIntHelpers = true;
            return $"csharp2cuda_{(type.SpecialType == SpecialType.System_Int64 ? "i64" : "i32")}_neg({operand})";
        }
        if (prefix.IsKind(SyntaxKind.PreIncrementExpression) || prefix.IsKind(SyntaxKind.PreDecrementExpression))
        {
            var isInc = prefix.IsKind(SyntaxKind.PreIncrementExpression);
            if (state.SkipNonLocalWrites && IsNonLocalWriteTarget(prefix.Operand, state))
                return EmitDryRunIncDec(operand, type, isInc, isPrefix: true, state, pre);
            if (type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
            {
                context.UsesIntHelpers = true;
                var p = type.SpecialType == SpecialType.System_Int64 ? "i64" : "i32";
                return $"csharp2cuda_{p}_{(isInc ? "pre_inc" : "pre_dec")}({operand})";
            }
        }
        return $"({prefix.OperatorToken.Text}{operand})";
    }

    private string LowerPostfix(PostfixUnaryExpressionSyntax postfix, EmitState state, List<string> pre)
    {
        var operand = LowerExpression(postfix.Operand, state, pre);
        var type = state.Method.Model.GetTypeInfo(postfix.Operand).Type;
        if (postfix.IsKind(SyntaxKind.PostIncrementExpression) || postfix.IsKind(SyntaxKind.PostDecrementExpression))
        {
            var isInc = postfix.IsKind(SyntaxKind.PostIncrementExpression);
            if (state.SkipNonLocalWrites && IsNonLocalWriteTarget(postfix.Operand, state))
                return EmitDryRunIncDec(operand, type, isInc, isPrefix: false, state, pre);
            if (type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
            {
                context.UsesIntHelpers = true;
                var p = type.SpecialType == SpecialType.System_Int64 ? "i64" : "i32";
                return $"csharp2cuda_{p}_{(isInc ? "post_inc" : "post_dec")}({operand})";
            }
        }
        return $"({operand}{postfix.OperatorToken.Text})";
    }

    private string EmitDryRunIncDec(string operand, ITypeSymbol? type, bool isInc, bool isPrefix, EmitState state, List<string> pre)
    {
        var cType = type is not null ? FormatType(type) : "int";
        var oldTemp = state.NextTemp("c2c_old");
        pre.Add($"{cType} {oldTemp} = {operand};");
        if (!isPrefix)
            return oldTemp;
        var newTemp = state.NextTemp("c2c_new");
        if (type?.SpecialType == SpecialType.System_Double)
            pre.Add($"{cType} {newTemp} = {(isInc ? "__dadd_rn" : "__dsub_rn")}({oldTemp}, 1.0);");
        else if (type?.SpecialType == SpecialType.System_Single)
            pre.Add($"{cType} {newTemp} = {(isInc ? "__fadd_rn" : "__fsub_rn")}({oldTemp}, 1.0f);");
        else if (type?.SpecialType == SpecialType.System_Int64)
        {
            context.UsesIntHelpers = true;
            pre.Add($"{cType} {newTemp} = csharp2cuda_i64_{(isInc ? "add" : "sub")}({oldTemp}, 1LL);");
        }
        else if (type?.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32)
        {
            context.UsesIntHelpers = true;
            var helper = type.SpecialType switch
            {
                SpecialType.System_SByte => "i8_from_bits((unsigned int)",
                SpecialType.System_Int16 => "i16_from_bits((unsigned int)",
                _ => "i32_from_bits((unsigned int)"
            };
            pre.Add($"{cType} {newTemp} = csharp2cuda_{helper}csharp2cuda_i32_{(isInc ? "add" : "sub")}((int){oldTemp}, 1));");
        }
        else
        {
            pre.Add($"{cType} {newTemp} = ({cType})({oldTemp} {(isInc ? "+" : "-")} 1);");
        }
        return newTemp;
    }

    private string LowerAssignment(AssignmentExpressionSyntax assign, EmitState state, List<string> pre)
    {
        if (assign.IsKind(SyntaxKind.SimpleAssignmentExpression))
            return LowerSimpleAssignment(assign, state, pre);
        if (TryLowerPropertyCompoundAssign(assign, state, pre, out var propCompound))
            return propCompound;
        var leftType = ResolveExpressionType(assign.Left, state);
        var rightType = ResolveExpressionType(assign.Right, state);
        if (leftType is null || rightType is null)
        {
            ReportUnresolvedExpressionType(
                assign,
                "compound assignment operand has no resolved type",
                "Add an explicit type to the compound assignment operand",
                state);
            return "0";
        }
        var rawLeft = LowerExpression(assign.Left, state, pre);
        var isDryRunSkip = state.SkipNonLocalWrites && IsNonLocalWriteTarget(assign.Left, state);
        var lhsTarget = rawLeft;
        if (assign.Left is not IdentifierNameSyntax)
        {
            if (isDryRunSkip)
            {
                var valTemp = state.NextTemp("c2c_lhs_val");
                pre.Add($"{FormatType(leftType)} {valTemp} = {rawLeft};");
                lhsTarget = valTemp;
            }
            else
            {
                var ptr = state.NextTemp("c2c_lhs");
                pre.Add($"{FormatType(leftType)}* {ptr} = &({rawLeft});");
                lhsTarget = $"(*{ptr})";
            }
        }
        var rawRight = LowerExpression(assign.Right, state, pre);
        var opType = ResolveCompoundOperationType(assign.Kind(), leftType, rightType, state.Method.Model.Compilation);
        var opLeft = ConvertValueToType(lhsTarget, leftType, opType);
        var opRight = assign.Kind() is SyntaxKind.LeftShiftAssignmentExpression or SyntaxKind.RightShiftAssignmentExpression or SyntaxKind.UnsignedRightShiftAssignmentExpression
            ? rawRight
            : ConvertValueToType(rawRight, rightType, opType);
        var computed = ComputeCompoundValue(assign.GetLocation(), assign.Kind(), opType, opLeft, opRight, state, pre);
        var convertedBack = ConvertValueToType(computed, opType, leftType);
        if (isDryRunSkip)
        {
            var valTemp = state.NextTemp("c2c_val");
            pre.Add($"{FormatType(leftType)} {valTemp} = {convertedBack};");
            return valTemp;
        }
        return $"{lhsTarget} = {convertedBack}";
    }

    private string LowerSimpleAssignment(AssignmentExpressionSyntax assign, EmitState state, List<string> pre)
    {
        if (assign.Left is TupleExpressionSyntax lhsTuple && assign.Right is TupleExpressionSyntax rhsTuple)
            return LowerTupleSwap(lhsTuple, rhsTuple, state, pre);
        if (TryLowerPropertySetter(assign, state, pre, out var propSet))
            return propSet;
        var lhs = LowerExpression(assign.Left, state, pre);
        var rhs = LowerExpression(assign.Right, state, pre);
        if (state.SkipNonLocalWrites && IsNonLocalWriteTarget(assign.Left, state))
        {
            var valType = ResolveExpressionType(assign, state) ?? ResolveExpressionType(assign.Right, state);
            var valTemp = state.NextTemp("c2c_val");
            pre.Add($"{(valType is not null ? FormatType(valType) : "int")} {valTemp} = {rhs};");
            return valTemp;
        }
        return $"{lhs} = {rhs}";
    }

    private static ITypeSymbol ResolveCompoundOperationType(SyntaxKind kind, ITypeSymbol leftType, ITypeSymbol rightType, Microsoft.CodeAnalysis.Compilation compilation)
    {
        if (kind is SyntaxKind.LeftShiftAssignmentExpression or SyntaxKind.RightShiftAssignmentExpression or SyntaxKind.UnsignedRightShiftAssignmentExpression)
        {
            return leftType.SpecialType is SpecialType.System_SByte or SpecialType.System_Byte or SpecialType.System_Int16 or SpecialType.System_UInt16 or SpecialType.System_Char
                ? compilation.GetSpecialType(SpecialType.System_Int32)
                : leftType;
        }
        if (leftType.SpecialType == SpecialType.System_Double || rightType.SpecialType == SpecialType.System_Double)
            return leftType.SpecialType == SpecialType.System_Double ? leftType : rightType;
        if (leftType.SpecialType == SpecialType.System_Single || rightType.SpecialType == SpecialType.System_Single)
            return leftType.SpecialType == SpecialType.System_Single ? leftType : rightType;
        if (leftType.SpecialType == SpecialType.System_UInt64 || rightType.SpecialType == SpecialType.System_UInt64)
            return leftType.SpecialType == SpecialType.System_UInt64 ? leftType : rightType;
        if (leftType.SpecialType == SpecialType.System_Int64 || rightType.SpecialType == SpecialType.System_Int64)
            return leftType.SpecialType == SpecialType.System_Int64 ? leftType : rightType;
        if (leftType.SpecialType == SpecialType.System_UInt32 || rightType.SpecialType == SpecialType.System_UInt32)
            return leftType.SpecialType == SpecialType.System_UInt32 ? leftType : rightType;
        return compilation.GetSpecialType(SpecialType.System_Int32);
    }

    private string ComputeCompoundValue(
        Location location,
        SyntaxKind kind,
        ITypeSymbol opType,
        string left,
        string right,
        EmitState state,
        List<string> pre)
    {
        if (opType.SpecialType is SpecialType.System_Double or SpecialType.System_Single)
        {
            var isDouble = opType.SpecialType == SpecialType.System_Double;
            var binKind = kind switch
            {
                SyntaxKind.AddAssignmentExpression => SyntaxKind.AddExpression,
                SyntaxKind.SubtractAssignmentExpression => SyntaxKind.SubtractExpression,
                SyntaxKind.MultiplyAssignmentExpression => SyntaxKind.MultiplyExpression,
                SyntaxKind.DivideAssignmentExpression => SyntaxKind.DivideExpression,
                SyntaxKind.ModuloAssignmentExpression => SyntaxKind.ModuloExpression,
                _ => SyntaxKind.None
            };
            return LowerFloatingBinary(binKind, left, right, isDouble, "=");
        }
        var is64 = opType.SpecialType is SpecialType.System_Int64 or SpecialType.System_UInt64;
        var isSigned = opType.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64;
        if (kind is SyntaxKind.DivideAssignmentExpression or SyntaxKind.ModuloAssignmentExpression)
            return EmitGuardedDivRem(location, kind == SyntaxKind.DivideAssignmentExpression, opType, is64, isSigned, left, right, state, pre);
        var p = isSigned ? (is64 ? "i64" : "i32") : (is64 ? "u64" : "u32");
        context.UsesIntHelpers = true;
        return kind switch
        {
            SyntaxKind.AddAssignmentExpression when isSigned => $"csharp2cuda_{p}_add({left}, {right})",
            SyntaxKind.AddAssignmentExpression => $"({left} + {right})",
            SyntaxKind.SubtractAssignmentExpression when isSigned => $"csharp2cuda_{p}_sub({left}, {right})",
            SyntaxKind.SubtractAssignmentExpression => $"({left} - {right})",
            SyntaxKind.MultiplyAssignmentExpression when isSigned => $"csharp2cuda_{p}_mul({left}, {right})",
            SyntaxKind.MultiplyAssignmentExpression => $"({left} * {right})",
            SyntaxKind.LeftShiftAssignmentExpression => $"csharp2cuda_{p}_shl({left}, {right})",
            SyntaxKind.RightShiftAssignmentExpression => $"csharp2cuda_{p}_shr({left}, {right})",
            SyntaxKind.UnsignedRightShiftAssignmentExpression => $"csharp2cuda_{p}_{(isSigned ? "ushr" : "shr")}({left}, {right})",
            SyntaxKind.AndAssignmentExpression => $"({left} & {right})",
            SyntaxKind.OrAssignmentExpression => $"({left} | {right})",
            SyntaxKind.ExclusiveOrAssignmentExpression => $"({left} ^ {right})",
            _ => right
        };
    }

    private string ConvertValueToType(string value, ITypeSymbol source, ITypeSymbol target)
    {
        if (source.SpecialType == target.SpecialType)
            return value;
        if (source.SpecialType is SpecialType.System_Double or SpecialType.System_Single &&
            CudaMarkedMethodTranspiler.IsIntegralType(target))
        {
            context.UsesFloatToIntHelpers = true;
            var prefix = source.SpecialType == SpecialType.System_Double ? "f64" : "f32";
            var suffix = target.SpecialType switch
            {
                SpecialType.System_SByte => "i8",
                SpecialType.System_Byte => "u8",
                SpecialType.System_Int16 => "i16",
                SpecialType.System_UInt16 or SpecialType.System_Char => "u16",
                SpecialType.System_Int32 => "i32",
                SpecialType.System_UInt32 => "u32",
                SpecialType.System_Int64 => "i64",
                SpecialType.System_UInt64 => "u64",
                _ => "i32"
            };
            return $"csharp2cuda_{prefix}_to_{suffix}({value})";
        }
        if (CudaMarkedMethodTranspiler.IsIntegralType(source) &&
            target.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            context.UsesIntHelpers = true;
            return target.SpecialType switch
            {
                SpecialType.System_SByte => $"csharp2cuda_i8_from_bits((unsigned int)({value}))",
                SpecialType.System_Int16 => $"csharp2cuda_i16_from_bits((unsigned int)({value}))",
                SpecialType.System_Int32 => $"csharp2cuda_i32_from_bits((unsigned int)({value}))",
                SpecialType.System_Int64 => $"csharp2cuda_i64_from_bits((unsigned long long)({value}))",
                _ => $"({FormatType(target)})({value})"
            };
        }
        return $"({FormatType(target)})({value})";
    }

    private static bool IsNonLocalWriteTarget(ExpressionSyntax target, EmitState state)
    {
        while (target is ParenthesizedExpressionSyntax paren)
            target = paren.Expression;
        if (target is ElementAccessExpressionSyntax elem)
        {
            var baseSym = state.Method.Model.GetSymbolInfo(elem.Expression).Symbol;
            return baseSym is null || !state.LocalArrays.Contains(baseSym);
        }
        if (target is MemberAccessExpressionSyntax member)
        {
            var baseSym = state.Method.Model.GetSymbolInfo(member.Expression).Symbol;
            if (baseSym is ILocalSymbol localSym &&
                state.LocalNames.ContainsKey(localSym) &&
                !state.LocalLists.Contains(localSym) &&
                localSym.Type.IsValueType)
            {
                return false;
            }
            return true;
        }
        var sym = state.Method.Model.GetSymbolInfo(target).Symbol;
        return sym is IFieldSymbol { IsStatic: true } || sym is IParameterSymbol;
    }

    private string LowerElementAccess(ElementAccessExpressionSyntax element, EmitState state, List<string> pre)
    {
        var baseExpr = LowerExpression(element.Expression, state, pre);
        var baseType = state.Method.Model.GetTypeInfo(element.Expression).Type;
        var exprSym = state.Method.Model.GetSymbolInfo(element.Expression).Symbol;
        var line = element.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        if (baseType is IArrayTypeSymbol { Rank: 2 } && element.ArgumentList.Arguments.Count == 2)
        {
            var y = LowerExpression(element.ArgumentList.Arguments[0].Expression, state, pre);
            var x = LowerExpression(element.ArgumentList.Arguments[1].Expression, state, pre);
            state.Method.UsesError = true;
            var code = context.RegisterError("IndexOutOfRangeException", line, "Index was outside the bounds of the array.");
            pre.Add($"if ((unsigned long long)({y}) >= (unsigned long long){baseExpr}_rows || (unsigned long long)({x}) >= (unsigned long long){baseExpr}_columns) {BuildErrorActionStatement(state, code)}");
            return $"{baseExpr}[(long long)({y}) * {baseExpr}_columns + ({x})]";
        }
        var idx = LowerExpression(element.ArgumentList.Arguments[0].Expression, state, pre);
        if (exprSym is not null && state.LocalLists.Contains(exprSym))
        {
            state.Method.UsesError = true;
            var code = context.RegisterError("ArgumentOutOfRangeException", line, "Index was out of range.");
            pre.Add($"if ((unsigned int)({idx}) >= (unsigned int){baseExpr}.count) {BuildErrorActionStatement(state, code)}");
            return $"{baseExpr}.data[{idx}]";
        }
        if (IsLocalListRefParam(exprSym, state.Method))
        {
            state.Method.UsesError = true;
            var code = context.RegisterError("ArgumentOutOfRangeException", line, "Index was out of range.");
            pre.Add($"if ((unsigned int)({idx}) >= (unsigned int){baseExpr}->count) {BuildErrorActionStatement(state, code)}");
            return $"{baseExpr}->data[{idx}]";
        }
        if (IsInterfaceSequenceParam(exprSym, state.Method))
            EmitInterfaceNullGuard(baseExpr, element.GetLocation(), state, pre);
        if (exprSym is IParameterSymbol paramSym &&
            state.Method.Parameters.Any(p => SymbolEqualityComparer.Default.Equals(p.Symbol, paramSym) && p.Kind == MarkedParamKind.WritableList))
        {
            state.Method.UsesError = true;
            var code = context.RegisterError("ArgumentOutOfRangeException", line, "Index was out of range.");
            pre.Add($"if ((unsigned int)({idx}) >= (unsigned int)(*{baseExpr}_count)) {BuildErrorActionStatement(state, code)}");
            return $"{baseExpr}[{idx}]";
        }
        return $"{baseExpr}[{idx}]";
    }

    private string LowerMemberAccess(MemberAccessExpressionSyntax member, EmitState state, List<string> pre)
    {
        var symbol = state.Method.Model.GetSymbolInfo(member).Symbol;
        if (TryLowerFunctionsMemberAccess(member, symbol, state, pre, out var funcMember))
            return funcMember;
        var memberName = member.Name.Identifier.ValueText;
        if (symbol is IFieldSymbol { IsStatic: true } staticField)
        {
            if (staticField.HasConstantValue)
                return MarkedLiteralFormatter.Format(staticField.ConstantValue, staticField.Type);
            if (context.Statics.TryGetValue(staticField, out var entry))
            {
                return entry.Kind is MarkedStaticKind.WrittenParameter or MarkedStaticKind.ComputedParameter && !entry.IsArray
                    ? (entry.Kind == MarkedStaticKind.WrittenParameter ? $"(*{entry.CudaName})" : entry.CudaName)
                    : entry.CudaName;
            }
        }
        if (symbol is IPropertySymbol { IsStatic: true } staticProp &&
            context.Statics.TryGetValue(staticProp, out var propEntry))
        {
            return propEntry.CudaName;
        }
        var targetType = state.Method.Model.GetTypeInfo(member.Expression).Type;
        if (IsUserObjectType(targetType))
            return LowerInstanceMember(member, symbol, state, pre);
        var target = LowerExpression(member.Expression, state, pre);
        if (CudaMarkedMethodTranspiler.IsNullableType(targetType))
            return LowerNullableMember(member, target, memberName, state, pre);
        if (string.Equals(memberName, "Length", StringComparison.Ordinal) && IsLengthOwner(targetType))
        {
            if (targetType is IArrayTypeSymbol { Rank: 2 })
                return $"((int)((long long){target}_rows * {target}_columns))";
            var exprSym = state.Method.Model.GetSymbolInfo(member.Expression).Symbol;
            if (exprSym is not null && state.LengthNames.TryGetValue(exprSym, out var lenName))
                return lenName;
            return $"{target}_length";
        }
        if (string.Equals(memberName, "Count", StringComparison.Ordinal) && IsCountOwner(targetType))
        {
            var exprSym = state.Method.Model.GetSymbolInfo(member.Expression).Symbol;
            if (exprSym is not null && state.LocalLists.Contains(exprSym))
                return $"{target}.count";
            if (IsLocalListRefParam(exprSym, state.Method))
                return $"{target}->count";
            if (IsInterfaceSequenceParam(exprSym, state.Method))
            {
                EmitInterfaceNullGuard(target, member.GetLocation(), state, pre);
                return $"{target}_length";
            }
            if (exprSym is IParameterSymbol paramSym &&
                state.Method.Parameters.Any(p => SymbolEqualityComparer.Default.Equals(p.Symbol, paramSym) && p.Kind == MarkedParamKind.WritableList))
            {
                return $"(*{target}_count)";
            }
            return $"{target}_length";
        }
        return $"{target}.{memberName}";
    }

    private string LowerNullableMember(MemberAccessExpressionSyntax member, string target, string memberName, EmitState state, List<string> pre)
    {
        state.Method.UsesNullable = true;
        context.UsesNullable = true;
        if (string.Equals(memberName, "HasValue", StringComparison.Ordinal))
            return $"({target}).has_value";
        if (string.Equals(memberName, "Value", StringComparison.Ordinal))
        {
            state.Method.UsesError = true;
            var code = context.RegisterError("InvalidOperationException", member.GetLocation().GetLineSpan().StartLinePosition.Line + 1, "Nullable object must have a value.");
            pre.Add($"if (!({target}).has_value) {BuildErrorActionStatement(state, code)}");
            return $"({target}).value";
        }
        return $"{target}.{memberName}";
    }

    private static bool IsLengthOwner(ITypeSymbol? type) =>
        type is IArrayTypeSymbol ||
        type?.SpecialType == SpecialType.System_String ||
        CudaMarkedMethodTranspiler.IsSequenceType(type, out _);

    private static bool IsCountOwner(ITypeSymbol? type) =>
        type is INamedTypeSymbol { TypeArguments.Length: 1 } named &&
        string.Equals(named.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal) &&
        named.Name is "List" or "IReadOnlyList" or "IList";

    private string LowerInvocation(InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        if (state.Method.Model.GetSymbolInfo(invocation).Symbol is not IMethodSymbol method)
        {
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedCall,
                invocation.GetLocation(),
                invocation.Expression.ToString()));
            return "0";
        }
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
        if (method.ContainingType?.SpecialType == SpecialType.System_Array)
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
        if (CudaMarkedMethodTranspiler.IsListType(method.ContainingType))
            return LowerListCall(method, invocation, state, pre);
        if (context.CallTargets.TryGetValue((state.Method.Symbol, state.Method.SpecializationKey, invocation), out var specializedPlan))
            return LowerUserCall(specializedPlan, invocation, state, pre);
        if (!method.IsStatic && IsUserObjectType(method.ContainingType))
            return LowerInstanceCall(method, invocation, state, pre);
        if (context.Methods.TryGetValue(method, out var targetPlan))
            return LowerUserCall(targetPlan, invocation, state, pre);
        if (TryLowerFunctionsInvocation(invocation, method, state, pre, out var funcCall))
            return funcCall;

        context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "no emitter lowering exists for this call", "Call it outside the marked method");
        return "0";
    }

    private string LowerExactMath(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var isDouble = string.Equals(method.ContainingType?.ToDisplayString(), "System.Math", StringComparison.Ordinal);
        var args = invocation.ArgumentList.Arguments.Select(a => LowerExpression(a.Expression, state, pre)).ToArray();
        switch (method.Name)
        {
            case "Sqrt": return $"{(isDouble ? "__dsqrt_rn" : "__fsqrt_rn")}({args[0]})";
            case "Floor": return $"{(isDouble ? "floor" : "floorf")}({args[0]})";
            case "Ceiling": return $"{(isDouble ? "ceil" : "ceilf")}({args[0]})";
            case "FusedMultiplyAdd": return $"{(isDouble ? "fma" : "fmaf")}({args[0]}, {args[1]}, {args[2]})";
            case "Min":
            case "Max":
                if (MarkedContext.IsExactMinMaxMethod(method))
                {
                    context.UsesFloatMinMaxHelpers = true;
                    return $"{BuildMinMaxHelperName(method.Parameters[0].Type.SpecialType, string.Equals(method.Name, "Min", StringComparison.Ordinal))}({args[0]}, {args[1]})";
                }
                context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "unsupported exact math intrinsic", "Use Cuda.<Function> if CUDA rounding is intended");
                return "0";
            default:
                context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "unsupported exact math intrinsic", "Use Cuda.<Function> if CUDA rounding is intended");
                return "0";
        }
    }

    private string LowerFloatPredicate(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre, bool isDouble)
    {
        var x = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
        switch (isDouble, method.Name)
        {
            case (_, "IsNaN"): return $"isnan({x})";
            case (_, "IsInfinity"): return $"isinf({x})";
            case (_, "IsFinite"): return $"isfinite({x})";
            case (true, "IsPositiveInfinity"): return $"(((unsigned long long)__double_as_longlong({x})) == 0x7FF0000000000000ull)";
            case (false, "IsPositiveInfinity"): return $"(((unsigned int)__float_as_int({x})) == 0x7F800000u)";
            case (true, "IsNegativeInfinity"): return $"(((unsigned long long)__double_as_longlong({x})) == 0xFFF0000000000000ull)";
            case (false, "IsNegativeInfinity"): return $"(((unsigned int)__float_as_int({x})) == 0xFF800000u)";
            case (true, "IsNegative"): return $"((__double_as_longlong({x})) < 0ll)";
            case (false, "IsNegative"): return $"((__float_as_int({x})) < 0)";
            case (true, "IsNormal"): return $"(((((unsigned long long)__double_as_longlong({x}) & 0x7FFFFFFFFFFFFFFFull) - 0x0010000000000000ull) < (0x7FF0000000000000ull - 0x0010000000000000ull)))";
            case (false, "IsNormal"): return $"(((((unsigned int)__float_as_int({x}) & 0x7FFFFFFFu) - 0x00800000u) < (0x7F800000u - 0x00800000u)))";
            case (true, "IsSubnormal"): return $"(((((unsigned long long)__double_as_longlong({x}) & 0x7FFFFFFFFFFFFFFFull) - 1ull) < (0x0010000000000000ull - 1ull)))";
            case (false, "IsSubnormal"): return $"(((((unsigned int)__float_as_int({x}) & 0x7FFFFFFFu) - 1u) < (0x00800000u - 1u)))";
            default:
                context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "unsupported floating-point predicate", "Use a supported IEEE 754 predicate");
                return "false";
        }
    }

    private string LowerThrowIfNull(InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var arg = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        state.Method.UsesError = true;
        var code = context.RegisterError("ArgumentNullException", line, "Value cannot be null.");
        pre.Add($"if ({arg} == nullptr) {BuildErrorActionStatement(state, code)}");
        return string.Empty;
    }

    private string LowerThrowIfRange(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var aExpr = invocation.ArgumentList.Arguments[0].Expression;
        var aType = ResolveExpressionType(aExpr, state);
        if (aType is null)
        {
            ReportUnresolvedExpressionType(aExpr, "guard argument has no resolved type", "Add an explicit type to the guard argument", state);
            return string.Empty;
        }
        var isDouble = aType.SpecialType == SpecialType.System_Double;
        var isFloat = aType.SpecialType == SpecialType.System_Single;
        var aRaw = LowerExpression(aExpr, state, pre);
        var aTemp = state.NextTemp("c2c_a");
        pre.Add($"{FormatType(aType)} {aTemp} = {aRaw};");
        var b = "0";
        if (invocation.ArgumentList.Arguments.Count >= 2)
        {
            var bExpr = invocation.ArgumentList.Arguments[1].Expression;
            var bType = ResolveExpressionType(bExpr, state);
            if (bType is null)
            {
                ReportUnresolvedExpressionType(bExpr, "guard argument has no resolved type", "Add an explicit type to the guard argument", state);
                return string.Empty;
            }
            var bRaw = LowerExpression(bExpr, state, pre);
            var bTemp = state.NextTemp("c2c_b");
            pre.Add($"{FormatType(bType)} {bTemp} = {bRaw};");
            b = bTemp;
        }
        var cond = isDouble || isFloat
            ? BuildFloatingThrowIfCondition(method, invocation.GetLocation(), aTemp, b, isDouble, state)
            : BuildIntegerThrowIfCondition(method, invocation.GetLocation(), aTemp, b, state);
        if (cond is null)
            return string.Empty;
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        state.Method.UsesError = true;
        var code = context.RegisterError("ArgumentOutOfRangeException", line, method.Name);
        pre.Add($"if ({cond}) {BuildErrorActionStatement(state, code)}");
        return string.Empty;
    }

    private string? BuildFloatingThrowIfCondition(IMethodSymbol method, Location location, string a, string b, bool isDouble, EmitState state)
    {
        context.UsesFloatCompareHelpers = true;
        var p = isDouble ? "f64" : "f32";
        var zero = isDouble ? "0.0" : "0.0f";
        switch (method.Name)
        {
            case "ThrowIfNegative": return $"csharp2cuda_{p}_is_negative({a})";
            case "ThrowIfNegativeOrZero": return $"(csharp2cuda_{p}_is_negative({a}) || ({a}) == {zero})";
            case "ThrowIfZero": return $"(({a}) == {zero})";
            case "ThrowIfEqual": return $"csharp2cuda_{p}_equals({a}, {b})";
            case "ThrowIfNotEqual": return $"(!csharp2cuda_{p}_equals({a}, {b}))";
            case "ThrowIfGreaterThan": return $"(csharp2cuda_{p}_compare_to({a}, {b}) > 0)";
            case "ThrowIfGreaterThanOrEqual": return $"(csharp2cuda_{p}_compare_to({a}, {b}) >= 0)";
            case "ThrowIfLessThan": return $"(csharp2cuda_{p}_compare_to({a}, {b}) < 0)";
            case "ThrowIfLessThanOrEqual": return $"(csharp2cuda_{p}_compare_to({a}, {b}) <= 0)";
            default:
                context.RefuseMethod(method, state.Method.Symbol, location, "unsupported ArgumentOutOfRangeException guard", "Use a supported ThrowIf helper");
                return null;
        }
    }

    private string? BuildIntegerThrowIfCondition(IMethodSymbol method, Location location, string a, string b, EmitState state)
    {
        switch (method.Name)
        {
            case "ThrowIfNegative": return $"({a}) < 0";
            case "ThrowIfNegativeOrZero": return $"({a}) <= 0";
            case "ThrowIfZero": return $"({a}) == 0";
            case "ThrowIfEqual": return $"({a}) == ({b})";
            case "ThrowIfNotEqual": return $"({a}) != ({b})";
            case "ThrowIfGreaterThan": return $"({a}) > ({b})";
            case "ThrowIfGreaterThanOrEqual": return $"({a}) >= ({b})";
            case "ThrowIfLessThan": return $"({a}) < ({b})";
            case "ThrowIfLessThanOrEqual": return $"({a}) <= ({b})";
            default:
                context.RefuseMethod(method, state.Method.Symbol, location, "unsupported ArgumentOutOfRangeException guard", "Use a supported ThrowIf helper");
                return null;
        }
    }

    private string LowerArrayHelper(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var arrExpr = UnwrapParens(invocation.ArgumentList.Arguments[0].Expression);
        var arr = LowerExpression(arrExpr, state, pre);
        var arrSym = state.Method.Model.GetSymbolInfo(arrExpr).Symbol;
        var skipWrite = state.SkipNonLocalWrites && (arrSym is null || !state.LocalArrays.Contains(arrSym));
        var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        state.Method.UsesError = true;
        var nullCode = context.RegisterError("ArgumentNullException", line, "Value cannot be null.");
        pre.Add($"if ({arr} == nullptr) {BuildErrorActionStatement(state, nullCode)}");
        var idx = state.NextTemp("c2c_i");
        if (string.Equals(method.Name, "Clear", StringComparison.Ordinal))
        {
            if (invocation.ArgumentList.Arguments.Count == 1)
            {
                if (!skipWrite)
                    pre.Add($"for (int {idx} = 0; {idx} < {arr}_length; {idx}++) {arr}[{idx}] = {{}};");
                return string.Empty;
            }
            var start = LowerExpression(invocation.ArgumentList.Arguments[1].Expression, state, pre);
            var count = LowerExpression(invocation.ArgumentList.Arguments[2].Expression, state, pre);
            var code = context.RegisterError("ArgumentOutOfRangeException", line, "Array.Clear range is out of bounds.");
            pre.Add($"if (({start}) < 0 || ({count}) < 0 || (long long)({start}) + ({count}) > {arr}_length) {BuildErrorActionStatement(state, code)}");
            if (!skipWrite)
                pre.Add($"for (int {idx} = 0; {idx} < ({count}); {idx}++) {arr}[({start}) + {idx}] = {{}};");
            return string.Empty;
        }
        var value = LowerExpression(invocation.ArgumentList.Arguments[1].Expression, state, pre);
        if (invocation.ArgumentList.Arguments.Count == 2)
        {
            if (!skipWrite)
                pre.Add($"for (int {idx} = 0; {idx} < {arr}_length; {idx}++) {arr}[{idx}] = {value};");
            return string.Empty;
        }
        var fStart = LowerExpression(invocation.ArgumentList.Arguments[2].Expression, state, pre);
        var fCount = LowerExpression(invocation.ArgumentList.Arguments[3].Expression, state, pre);
        var fCode = context.RegisterError("ArgumentOutOfRangeException", line, "Array.Fill range is out of bounds.");
        pre.Add($"if (({fStart}) < 0 || ({fCount}) < 0 || (long long)({fStart}) + ({fCount}) > {arr}_length) {BuildErrorActionStatement(state, fCode)}");
        if (!skipWrite)
            pre.Add($"for (int {idx} = 0; {idx} < ({fCount}); {idx}++) {arr}[({fStart}) + {idx}] = {value};");
        return string.Empty;
    }

    private string LowerInterlocked(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var targetExpr = invocation.ArgumentList.Arguments[0].Expression;
        var targetType = state.Method.Model.GetTypeInfo(targetExpr).Type;
        if (targetType?.SpecialType is not (SpecialType.System_Int32 or SpecialType.System_Int64))
        {
            context.RefuseMethod(
                method,
                state.Method.Symbol,
                invocation.GetLocation(),
                $"Interlocked on '{targetType?.ToDisplayString()}' has no CUDA translation",
                "Use int or long with Interlocked");
            return "0";
        }
        var target = LowerExpression(targetExpr, state, pre);
        var is64 = targetType.SpecialType == SpecialType.System_Int64;
        var p = is64 ? "i64" : "i32";
        context.UsesIntHelpers = true;
        switch (method.Name)
        {
            case "Increment": return $"csharp2cuda_{p}_pre_inc({target})";
            case "Decrement": return $"csharp2cuda_{p}_pre_dec({target})";
            case "Add": return $"csharp2cuda_{p}_add_assign({target}, {LowerExpression(invocation.ArgumentList.Arguments[1].Expression, state, pre)})";
            default:
                context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "unsupported Interlocked operation", "Use Increment, Decrement, or Add");
                return "0";
        }
    }

    private string LowerUserCall(MarkedMethodPlan target, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var args = new List<string>();
        for (var i = 0; i < invocation.ArgumentList.Arguments.Count && i < target.Parameters.Length; i++)
        {
            var argExpr = invocation.ArgumentList.Arguments[i].Expression;
            var lowered = LowerExpression(argExpr, state, pre);
            AppendUserCallArg(target.Parameters[i].Kind, argExpr, lowered, state, args);
        }
        foreach (var s in context.GetUsedStatics(target).Where(static x => x.Kind != MarkedStaticKind.LiteralDeviceConst))
        {
            args.Add(s.CudaName);
            if (s.IsArray)
                args.Add($"{s.CudaName}_length");
        }
        if (target.UsesMemoryArena)
        {
            args.Add("memory");
            args.Add("memory_length");
            args.Add(state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used");
        }
        if (target.UsesError)
            args.Add("error");
        var call = $"{target.EmittedName}({string.Join(", ", args)})";
        if (target.UsesError && state.TryFrames.Count > 0)
        {
            var frame = state.TryFrames.Peek();
            var isVoid = target.Symbol.ReturnsVoid;
            var callTemp = isVoid ? string.Empty : state.NextTemp("c2c_call");
            pre.Add(isVoid ? $"{call};" : $"{FormatType(target.Symbol.ReturnType)} {callTemp} = {call};");
            pre.Add($"if (error != nullptr && error->code != 0) {{ {frame.ErrorVar} = error->code; goto {frame.CatchLabel}; }}");
            return callTemp;
        }
        return call;
    }

    private string LowerIsPattern(IsPatternExpressionSyntax isPattern, EmitState state, List<string> pre)
    {
        if (isPattern.Pattern is DeclarationPatternSyntax declPat &&
            state.Method.Model.GetTypeInfo(declPat.Type).Type is { } declType &&
            declType is INamedTypeSymbol dnt && context.ClassPlans.TryGetValue(dnt, out var dp) && dp.IsPolymorphic)
        {
            string? bound = null;
            if (declPat.Designation is SingleVariableDesignationSyntax sv &&
                state.Method.Model.GetDeclaredSymbol(sv) is ILocalSymbol local)
            {
                bound = state.RegisterLocal(local);
            }
            return LowerHierarchyTypeCheck(isPattern.Expression, declType, bound, state, pre);
        }
        if (isPattern.Pattern is TypePatternSyntax typePat &&
            state.Method.Model.GetTypeInfo(typePat.Type).Type is { } patType &&
            patType is INamedTypeSymbol pnt && context.ClassPlans.TryGetValue(pnt, out var pp) && pp.IsPolymorphic)
        {
            return LowerHierarchyTypeCheck(isPattern.Expression, patType, null, state, pre);
        }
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
                if (clause.Subpatterns.Count == 0)
                    return "true";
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

    private sealed class EmitState(MarkedMethodPlan method, StringBuilder body, HashSet<string> reservedNames)
    {
        private readonly HashSet<string> usedNames = new(reservedNames, StringComparer.Ordinal);
        private int tempCounter;

        public MarkedMethodPlan Method { get; } = method;
        public StringBuilder Body { get; } = body;
        public Dictionary<ISymbol, string> Aliases { get; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ISymbol, string> LocalNames { get; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ISymbol, string> LengthNames { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<ISymbol> LocalLists { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<ISymbol> LocalArrays { get; } = new(SymbolEqualityComparer.Default);
        public Stack<TryFrame> TryFrames { get; } = new();
        public Stack<BlockOomSlot> BlockOomFrames { get; } = new();
        public bool InDryRun { get; set; }
        public bool InCaptureWinningError { get; set; }
        public bool SkipNonLocalWrites => InDryRun || InCaptureWinningError;
        public bool InOneRoundMinError { get; set; }
        public bool InPhaseTwoWrite { get; set; }
        public bool HasPendingUnroll { get; set; }
        public int? PendingUnrollCount { get; set; }
        public bool InParallelBody { get; set; }
        public bool InsideThreadZeroFallback { get; set; }
        public int ControlDepth { get; set; }
        public int BranchDepth { get; set; }
        public string? ThreadZeroExitLabel { get; set; }
        public string? CaptureExitLabel { get; set; }
        public string StepExpr { get; set; } = "0";

        public string RegisterLocal(ISymbol local)
        {
            if (LocalNames.TryGetValue(local, out var existing))
                return existing;
            var candidate = usedNames.Contains(local.Name) || local.Name.StartsWith("c2c_", StringComparison.Ordinal) || local.Name.StartsWith("csharp2cuda_", StringComparison.Ordinal)
                ? $"local_{local.Name}"
                : local.Name;
            var name = candidate;
            var suffix = 2;
            while (!usedNames.Add(name))
                name = $"{candidate}_{suffix++}";
            LocalNames[local] = name;
            return name;
        }

        public string RegisterLocalLengthName(ISymbol local)
        {
            var name = NextTemp($"{local.Name}_length");
            LengthNames[local] = name;
            return name;
        }

        public string NextTemp(string prefix)
        {
            string name;
            do
            {
                name = $"{prefix}_{tempCounter++}";
            }
            while (!usedNames.Add(name));
            return name;
        }
    }
}
