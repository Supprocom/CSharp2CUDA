using System.Collections.Immutable;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class MarkedRecursionLowerer
{
    internal enum RecursionKind
    {
        None,
        DirectTailRecursive,
        DirectGeneralRecursive,
        MutualRecursive
    }

    internal sealed record RecursionComponent(
        int Id,
        ImmutableArray<IMethodSymbol> Members,
        bool IsMutual,
        bool IsSelfRecursive);

    internal sealed record MethodRecursionInfo(
        IMethodSymbol Method,
        RecursionKind Kind,
        int ComponentId,
        ImmutableArray<IMethodSymbol> ComponentMembers);

    internal sealed record RecursionAnalysisResult(
        ImmutableArray<RecursionComponent> RecursiveComponents,
        ImmutableDictionary<IMethodSymbol, MethodRecursionInfo> Methods)
    {
        public RecursionKind GetKind(IMethodSymbol method) =>
            Methods.TryGetValue(method, out var info) ? info.Kind : RecursionKind.None;

        public bool IsRecursive(IMethodSymbol method) =>
            GetKind(method) != RecursionKind.None;
    }

    internal sealed record RecursionLowerResult(
        RecursionKind Kind,
        string FrameStructDefinition,
        string DispatcherDefinition,
        string LoweredBody,
        bool UsesStackHelper,
        bool UsesMemoryArena,
        bool UsesError,
        bool UsesIntHelpers,
        bool UsesDivHelpers = false);

    public const string StackHelper = """
        template <typename T>
        struct csharp2cuda_stack
        {
            T* data;
            int count;
            int capacity;
        };
        template <typename T>
        static __device__ __forceinline__ bool csharp2cuda_push(csharp2cuda_stack<T>* stack, T frame, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            if (stack->count >= stack->capacity)
            {
                long long next_cap = stack->capacity == 0 ? 16 : (long long)stack->capacity * 2;
                if (next_cap > 2147483647LL)
                {
                    csharp2cuda_throw(error, oom_code);
                    return false;
                }
                T* next = csharp2cuda_new<T>(memory, memory_length, memory_used, next_cap, error, oom_code);
                if (next == nullptr) return false;
                for (int c2c_k = 0; c2c_k < stack->count; c2c_k++) next[c2c_k] = stack->data[c2c_k];
                stack->data = next;
                stack->capacity = (int)next_cap;
            }
            stack->data[stack->count++] = frame;
            return true;
        }
        template <typename T>
        static __device__ __forceinline__ T* csharp2cuda_top(csharp2cuda_stack<T>* stack)
        {
            return &stack->data[stack->count - 1];
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_pop(csharp2cuda_stack<T>* stack)
        {
            if (stack->count > 0) stack->count--;
        }
        """;

    public const string DivHelpers = """
        static __device__ __forceinline__ int csharp2cuda_i32_div(int a, int b, csharp2cuda_error* error, int div0_code, int ovf_code)
        {
            if (b == 0) { csharp2cuda_throw(error, div0_code); return 0; }
            if (a == (-2147483647 - 1) && b == -1) { csharp2cuda_throw(error, ovf_code); return 0; }
            return a / b;
        }
        static __device__ __forceinline__ int csharp2cuda_i32_rem(int a, int b, csharp2cuda_error* error, int div0_code, int ovf_code)
        {
            if (b == 0) { csharp2cuda_throw(error, div0_code); return 0; }
            if (a == (-2147483647 - 1) && b == -1) { csharp2cuda_throw(error, ovf_code); return 0; }
            return a % b;
        }
        static __device__ __forceinline__ long long csharp2cuda_i64_div(long long a, long long b, csharp2cuda_error* error, int div0_code, int ovf_code)
        {
            if (b == 0LL) { csharp2cuda_throw(error, div0_code); return 0LL; }
            if (a == (-9223372036854775807LL - 1LL) && b == -1LL) { csharp2cuda_throw(error, ovf_code); return 0LL; }
            return a / b;
        }
        static __device__ __forceinline__ long long csharp2cuda_i64_rem(long long a, long long b, csharp2cuda_error* error, int div0_code, int ovf_code)
        {
            if (b == 0LL) { csharp2cuda_throw(error, div0_code); return 0LL; }
            if (a == (-9223372036854775807LL - 1LL) && b == -1LL) { csharp2cuda_throw(error, ovf_code); return 0LL; }
            return a % b;
        }
        static __device__ __forceinline__ unsigned int csharp2cuda_u32_div(unsigned int a, unsigned int b, csharp2cuda_error* error, int div0_code)
        {
            if (b == 0u) { csharp2cuda_throw(error, div0_code); return 0u; }
            return a / b;
        }
        static __device__ __forceinline__ unsigned int csharp2cuda_u32_rem(unsigned int a, unsigned int b, csharp2cuda_error* error, int div0_code)
        {
            if (b == 0u) { csharp2cuda_throw(error, div0_code); return 0u; }
            return a % b;
        }
        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_div(unsigned long long a, unsigned long long b, csharp2cuda_error* error, int div0_code)
        {
            if (b == 0ull) { csharp2cuda_throw(error, div0_code); return 0ull; }
            return a / b;
        }
        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_rem(unsigned long long a, unsigned long long b, csharp2cuda_error* error, int div0_code)
        {
            if (b == 0ull) { csharp2cuda_throw(error, div0_code); return 0ull; }
            return a % b;
        }
        """;

    public static RecursionAnalysisResult Analyze(MarkedContext context) =>
        Analyze(context.Methods);

    public static RecursionAnalysisResult Analyze(IReadOnlyDictionary<IMethodSymbol, MarkedMethodPlan> methods)
    {
        var ordered = OrderMethods(methods);
        var tarjan = new TarjanState(methods);
        for (var i = 0; i < ordered.Count; i++)
        {
            var sym = ordered[i].Symbol;
            if (!tarjan.IsVisited(sym))
                tarjan.Visit(sym);
        }

        return BuildAnalysisResult(tarjan.Components, methods);
    }

    public static bool IsDirectTailRecursive(MarkedMethodPlan method)
    {
        var body = (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression;
        if (body is null)
            return false;

        foreach (var param in method.Symbol.Parameters)
        {
            if (param.RefKind is RefKind.Ref or RefKind.Out)
                return false;
        }

        var selfCalls = FindSelfCalls(body, method.Model, method.Symbol);
        if (selfCalls.Count == 0)
            return false;

        for (var i = 0; i < selfCalls.Count; i++)
        {
            if (!IsStrictTailCall(selfCalls[i], method))
                return false;
        }
        return true;
    }

    public static RecursionLowerResult LowerMethod(
        MarkedMethodPlan method,
        RecursionAnalysisResult analysis,
        MarkedContext context,
        Func<ITypeSymbol, string>? formatType = null)
    {
        var typeFormatter = formatType ?? DefaultFormatType;
        var kind = analysis.GetKind(method.Symbol);
        if (kind == RecursionKind.DirectTailRecursive)
        {
            var tail = new TailLowerer(method, context, typeFormatter);
            return tail.Lower();
        }

        if (kind == RecursionKind.DirectGeneralRecursive)
        {
            var general = new GeneralStateMachineLowerer([method], context, typeFormatter);
            return general.LowerSingle();
        }

        if (kind == RecursionKind.MutualRecursive && analysis.Methods.TryGetValue(method.Symbol, out var info))
        {
            var members = ResolveComponentPlans(info.ComponentMembers, context.Methods);
            var general = new GeneralStateMachineLowerer(members, context, typeFormatter);
            return general.LowerMutualMember(method);
        }

        return new RecursionLowerResult(
            RecursionKind.None,
            string.Empty,
            string.Empty,
            string.Empty,
            UsesStackHelper: false,
            UsesMemoryArena: false,
            UsesError: false,
            UsesIntHelpers: false);
    }

    public static RecursionLowerResult LowerMutualComponent(
        RecursionComponent component,
        MarkedContext context,
        Func<ITypeSymbol, string>? formatType = null)
    {
        var typeFormatter = formatType ?? DefaultFormatType;
        var members = ResolveComponentPlans(component.Members, context.Methods);
        var general = new GeneralStateMachineLowerer(members, context, typeFormatter);
        return general.LowerMutualDispatcher();
    }

    public static string DefaultFormatType(ITypeSymbol type) => type.SpecialType switch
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
        SpecialType.System_String => "csharp2cuda_string",
        _ => type.Name
    };

    private static List<MarkedMethodPlan> OrderMethods(IReadOnlyDictionary<IMethodSymbol, MarkedMethodPlan> methods)
    {
        var list = new List<MarkedMethodPlan>(methods.Count);
        foreach (var pair in methods)
        {
            if (!pair.Value.IsUnspecializedTemplate)
                list.Add(pair.Value);
        }
        list.Sort(static (a, b) =>
        {
            var cmp = string.Compare(a.EmittedName, b.EmittedName, StringComparison.Ordinal);
            return cmp != 0
                ? cmp
                : string.Compare(a.Symbol.ToDisplayString(), b.Symbol.ToDisplayString(), StringComparison.Ordinal);
        });
        return list;
    }

    private static RecursionAnalysisResult BuildAnalysisResult(
        List<List<IMethodSymbol>> rawComponents,
        IReadOnlyDictionary<IMethodSymbol, MarkedMethodPlan> methods)
    {
        var recursiveBuilder = ImmutableArray.CreateBuilder<RecursionComponent>();
        var mapBuilder = ImmutableDictionary.CreateBuilder<IMethodSymbol, MethodRecursionInfo>(SymbolEqualityComparer.Default);
        var componentId = 0;

        for (var i = 0; i < rawComponents.Count; i++)
        {
            var scc = rawComponents[i];
            SortSymbolsDeterministically(scc, methods);
            var members = scc.ToImmutableArray();
            if (scc.Count > 1)
                AddMutualComponent(componentId++, members, recursiveBuilder, mapBuilder);
            else if (scc.Count == 1)
                AddSingleComponent(scc[0], methods, ref componentId, recursiveBuilder, mapBuilder);
        }

        return new RecursionAnalysisResult(recursiveBuilder.ToImmutable(), mapBuilder.ToImmutable());
    }

    private static void AddMutualComponent(
        int componentId,
        ImmutableArray<IMethodSymbol> members,
        ImmutableArray<RecursionComponent>.Builder recursiveBuilder,
        ImmutableDictionary<IMethodSymbol, MethodRecursionInfo>.Builder mapBuilder)
    {
        recursiveBuilder.Add(new RecursionComponent(componentId, members, IsMutual: true, IsSelfRecursive: false));
        foreach (var member in members)
            mapBuilder[member] = new MethodRecursionInfo(member, RecursionKind.MutualRecursive, componentId, members);
    }

    private static void AddSingleComponent(
        IMethodSymbol sym,
        IReadOnlyDictionary<IMethodSymbol, MarkedMethodPlan> methods,
        ref int componentId,
        ImmutableArray<RecursionComponent>.Builder recursiveBuilder,
        ImmutableDictionary<IMethodSymbol, MethodRecursionInfo>.Builder mapBuilder)
    {
        var plan = methods[sym];
        var members = ImmutableArray.Create(sym);
        if (!plan.Callees.Contains(sym))
        {
            mapBuilder[sym] = new MethodRecursionInfo(sym, RecursionKind.None, -1, members);
            return;
        }

        var kind = IsDirectTailRecursive(plan)
            ? RecursionKind.DirectTailRecursive
            : RecursionKind.DirectGeneralRecursive;
        var id = componentId++;
        recursiveBuilder.Add(new RecursionComponent(id, members, IsMutual: false, IsSelfRecursive: true));
        mapBuilder[sym] = new MethodRecursionInfo(sym, kind, id, members);
    }

    private static void SortSymbolsDeterministically(
        List<IMethodSymbol> symbols,
        IReadOnlyDictionary<IMethodSymbol, MarkedMethodPlan> methods)
    {
        symbols.Sort((a, b) =>
        {
            var nameA = methods.TryGetValue(a, out var pa) ? pa.EmittedName : a.Name;
            var nameB = methods.TryGetValue(b, out var pb) ? pb.EmittedName : b.Name;
            var cmp = string.Compare(nameA, nameB, StringComparison.Ordinal);
            return cmp != 0
                ? cmp
                : string.Compare(a.ToDisplayString(), b.ToDisplayString(), StringComparison.Ordinal);
        });
    }

    private static List<MarkedMethodPlan> ResolveComponentPlans(
        ImmutableArray<IMethodSymbol> members,
        IReadOnlyDictionary<IMethodSymbol, MarkedMethodPlan> methods)
    {
        var list = new List<MarkedMethodPlan>(members.Length);
        foreach (var sym in members)
        {
            if (methods.TryGetValue(sym, out var plan))
                list.Add(plan);
        }
        return list;
    }

    private static List<InvocationExpressionSyntax> FindSelfCalls(
        SyntaxNode body,
        SemanticModel model,
        IMethodSymbol target)
    {
        var calls = new List<InvocationExpressionSyntax>();
        foreach (var inv in body.DescendantNodesAndSelf().OfType<InvocationExpressionSyntax>())
        {
            if (model.GetSymbolInfo(inv).Symbol is IMethodSymbol sym &&
                SymbolEqualityComparer.Default.Equals(sym, target))
            {
                calls.Add(inv);
            }
        }
        return calls;
    }

    private static bool IsStrictTailCall(InvocationExpressionSyntax call, MarkedMethodPlan method)
    {
        if (IsInsideBlockedEnclosingNode(call, method.Syntax))
            return false;

        return method.Symbol.ReturnsVoid
            ? IsVoidTailCall(call, method.Syntax)
            : IsValueTailCall(call, method.Syntax);
    }

    private static bool IsInsideBlockedEnclosingNode(SyntaxNode node, MethodDeclarationSyntax owner)
    {
        for (var cur = node.Parent; cur is not null && !ReferenceEquals(cur, owner); cur = cur.Parent)
        {
            if (cur is TryStatementSyntax or UsingStatementSyntax or
                AnonymousFunctionExpressionSyntax or LocalFunctionStatementSyntax)
            {
                return true;
            }
        }
        return false;
    }

    private static bool IsValueTailCall(InvocationExpressionSyntax call, MethodDeclarationSyntax owner)
    {
        SyntaxNode current = call;
        while (current.Parent is not null)
        {
            var parent = current.Parent;
            if (parent is AnonymousFunctionExpressionSyntax or LocalFunctionStatementSyntax)
                return false;
            if (parent is ParenthesizedExpressionSyntax)
            {
                current = parent;
                continue;
            }
            if (parent is ConditionalExpressionSyntax cond &&
                (ReferenceEquals(cond.WhenTrue, current) || ReferenceEquals(cond.WhenFalse, current)))
            {
                current = parent;
                continue;
            }
            if (parent is ArrowExpressionClauseSyntax arrow)
                return ReferenceEquals(arrow.Parent, owner);
            return parent is ReturnStatementSyntax;
        }
        return false;
    }

    private static bool IsVoidTailCall(InvocationExpressionSyntax call, MethodDeclarationSyntax owner)
    {
        SyntaxNode current = call;
        while (current.Parent is ParenthesizedExpressionSyntax paren)
            current = paren;

        if (current.Parent is ArrowExpressionClauseSyntax arrow)
            return ReferenceEquals(arrow.Parent, owner);
        if (current.Parent is not ExpressionStatementSyntax exprStmt || owner.Body is null)
            return false;
        return IsTailStatement(exprStmt, owner.Body);
    }

    private static bool IsTailStatement(StatementSyntax stmt, BlockSyntax methodBody)
    {
        StatementSyntax current = stmt;
        while (true)
        {
            var parent = current.Parent;
            if (parent is BlockSyntax block)
            {
                var idx = block.Statements.IndexOf(current);
                if (idx < 0)
                    return false;
                if (idx < block.Statements.Count - 1)
                    return block.Statements[idx + 1] is ReturnStatementSyntax;
                if (ReferenceEquals(block, methodBody))
                    return true;
                current = block;
                continue;
            }
            if (parent is IfStatementSyntax ifStmt)
            {
                current = ifStmt;
                continue;
            }
            if (parent is ElseClauseSyntax { Parent: IfStatementSyntax parentIf })
            {
                current = parentIf;
                continue;
            }
            return false;
        }
    }

    private static void RefuseUnsupportedNode(SyntaxNode node, IMethodSymbol caller, MarkedContext context, string kindName)
    {
        context.RefuseMethod(
            caller,
            caller,
            node.GetLocation(),
            $"recursive lowering does not support syntax '{kindName}'",
            "Rewrite the recursive method using supported expressions and control flow");
    }

    private sealed class TarjanState(IReadOnlyDictionary<IMethodSymbol, MarkedMethodPlan> methods)
    {
        private readonly Dictionary<IMethodSymbol, int> indices = new(SymbolEqualityComparer.Default);
        private readonly Dictionary<IMethodSymbol, int> lowlinks = new(SymbolEqualityComparer.Default);
        private readonly HashSet<IMethodSymbol> onStack = new(SymbolEqualityComparer.Default);
        private readonly Stack<IMethodSymbol> stack = new();
        private int nextIndex;

        public List<List<IMethodSymbol>> Components { get; } = [];

        public bool IsVisited(IMethodSymbol symbol) => indices.ContainsKey(symbol);

        public void Visit(IMethodSymbol v)
        {
            indices[v] = nextIndex;
            lowlinks[v] = nextIndex;
            nextIndex++;
            stack.Push(v);
            onStack.Add(v);

            var callees = GetOrderedCallees(v);
            for (var i = 0; i < callees.Count; i++)
                ProcessEdge(v, callees[i]);

            if (lowlinks[v] == indices[v])
                PopComponent(v);
        }

        private List<IMethodSymbol> GetOrderedCallees(IMethodSymbol v)
        {
            var result = new List<IMethodSymbol>();
            if (!methods.TryGetValue(v, out var plan))
                return result;
            foreach (var callee in plan.Callees)
            {
                if (methods.TryGetValue(callee, out var calleePlan) && !calleePlan.IsUnspecializedTemplate)
                    result.Add(callee);
            }
            SortSymbolsDeterministically(result, methods);
            return result;
        }

        private void ProcessEdge(IMethodSymbol v, IMethodSymbol w)
        {
            if (!indices.ContainsKey(w))
            {
                Visit(w);
                if (lowlinks[w] < lowlinks[v])
                    lowlinks[v] = lowlinks[w];
            }
            else if (onStack.Contains(w) && indices[w] < lowlinks[v])
            {
                lowlinks[v] = indices[w];
            }
        }

        private void PopComponent(IMethodSymbol root)
        {
            var component = new List<IMethodSymbol>();
            while (true)
            {
                var w = stack.Pop();
                onStack.Remove(w);
                component.Add(w);
                if (SymbolEqualityComparer.Default.Equals(w, root))
                    break;
            }
            Components.Add(component);
        }
    }

    private sealed class ExprFormatter(
        MarkedMethodPlan owner,
        MarkedContext context,
        Func<ITypeSymbol, string> formatType,
        Dictionary<ISymbol, string> symbolMap)
    {
        private readonly SemanticModel model = owner.Model;

        public bool UsesIntHelpers { get; private set; }
        public bool UsesDivHelpers { get; private set; }
        public bool UsesError { get; private set; }

        public string Format(ExpressionSyntax expr) => expr switch
        {
            ParenthesizedExpressionSyntax p => $"({Format(p.Expression)})",
            LiteralExpressionSyntax lit => FormatLiteral(lit),
            IdentifierNameSyntax id => FormatIdentifier(id),
            BinaryExpressionSyntax bin => FormatBinaryOperands(bin, Format(bin.Left), Format(bin.Right)),
            PrefixUnaryExpressionSyntax pre => FormatPrefixUnaryOperand(pre, Format(pre.Operand)),
            PostfixUnaryExpressionSyntax post => FormatPostfixUnary(post),
            ConditionalExpressionSyntax cond => $"({Format(cond.Condition)} ? {Format(cond.WhenTrue)} : {Format(cond.WhenFalse)})",
            CastExpressionSyntax cast => FormatCastOperand(cast, Format(cast.Expression)),
            ElementAccessExpressionSyntax elem => FormatElementAccess(elem),
            MemberAccessExpressionSyntax mem => FormatMemberAccess(mem),
            InvocationExpressionSyntax inv => FormatInvocation(inv),
            AssignmentExpressionSyntax assign => FormatAssignment(assign),
            _ => RefuseExpression(expr)
        };

        public string FormatBinaryOperands(BinaryExpressionSyntax bin, string left, string right)
        {
            var type = model.GetTypeInfo(bin).Type?.SpecialType ?? SpecialType.None;
            if (TryFormatTypedBinary(bin, type, left, right, out var helperCall))
                return helperCall;
            if (IsDirectBinaryKind(bin.Kind()))
                return $"({left} {bin.OperatorToken.ValueText} {right})";
            return RefuseExpression(bin);
        }

        public string FormatPrefixUnaryOperand(PrefixUnaryExpressionSyntax pre, string operand)
        {
            var type = model.GetTypeInfo(pre).Type?.SpecialType ?? SpecialType.None;
            if (pre.IsKind(SyntaxKind.UnaryMinusExpression))
                return FormatUnaryMinus(type, operand);
            if (pre.IsKind(SyntaxKind.PreIncrementExpression) || pre.IsKind(SyntaxKind.PreDecrementExpression))
                return FormatIncDec(pre.Kind(), type, operand, pre);
            if (pre.IsKind(SyntaxKind.LogicalNotExpression) || pre.IsKind(SyntaxKind.BitwiseNotExpression) || pre.IsKind(SyntaxKind.UnaryPlusExpression))
                return $"({pre.OperatorToken.ValueText}{operand})";
            return RefuseExpression(pre);
        }

        public string FormatCastOperand(CastExpressionSyntax cast, string inner)
        {
            var target = model.GetTypeInfo(cast).Type is { } t ? formatType(t) : cast.Type.ToString();
            return $"({target})({inner})";
        }

        public string FormatCompoundAssignment(AssignmentExpressionSyntax assign, string left, string right)
        {
            if (assign.IsKind(SyntaxKind.SimpleAssignmentExpression))
                return $"{left} = {right}";
            var opKind = MapCompoundToBinaryKind(assign.Kind());
            if (opKind == SyntaxKind.None)
                return RefuseExpression(assign);
            var type = model.GetTypeInfo(assign.Left).Type?.SpecialType ?? SpecialType.None;
            if (TryFormatTypedBinaryKind(opKind, type, left, right, assign, out var rhs))
                return $"{left} = {rhs}";
            return $"{left} {assign.OperatorToken.ValueText} {right}";
        }

        private string FormatLiteral(LiteralExpressionSyntax lit)
        {
            var type = model.GetTypeInfo(lit).ConvertedType ?? model.GetTypeInfo(lit).Type;
            var constant = model.GetConstantValue(lit);
            return constant.HasValue
                ? MarkedLiteralFormatter.Format(constant.Value, type)
                : RefuseExpression(lit);
        }

        private string FormatIdentifier(IdentifierNameSyntax id)
        {
            var sym = model.GetSymbolInfo(id).Symbol;
            if (sym is not null && symbolMap.TryGetValue(sym, out var mapped))
                return mapped;
            return id.Identifier.ValueText;
        }

        private bool TryFormatTypedBinary(BinaryExpressionSyntax bin, SpecialType type, string left, string right, out string text) =>
            TryFormatTypedBinaryKind(bin.Kind(), type, left, right, bin, out text);

        private bool TryFormatTypedBinaryKind(SyntaxKind kind, SpecialType type, string left, string right, SyntaxNode node, out string text)
        {
            text = string.Empty;
            if (kind is SyntaxKind.DivideExpression or SyntaxKind.ModuloExpression &&
                TryFormatCheckedIntDivRem(kind, type, left, right, node, out text))
            {
                return true;
            }
            if (TryFormatIntOrShiftBinary(kind, type, left, right, out text))
                return true;
            if (type == SpecialType.System_Double && TryMapFloatBinary(kind, isDouble: true, out var f64))
            {
                text = $"{f64}({left}, {right})";
                return true;
            }
            if (type == SpecialType.System_Single && TryMapFloatBinary(kind, isDouble: false, out var f32))
            {
                text = $"{f32}({left}, {right})";
                return true;
            }
            return false;
        }

        private bool TryFormatIntOrShiftBinary(SyntaxKind kind, SpecialType type, string left, string right, out string text)
        {
            var fn = type switch
            {
                SpecialType.System_Int32 when TryMapInt32Binary(kind, out var i32) => i32,
                SpecialType.System_Int64 when TryMapInt64Binary(kind, out var i64) => i64,
                SpecialType.System_UInt32 when TryMapUInt32Shift(kind, out var u32) => u32,
                SpecialType.System_UInt64 when TryMapUInt64Shift(kind, out var u64) => u64,
                _ => string.Empty
            };
            if (fn.Length == 0)
            {
                text = string.Empty;
                return false;
            }
            UsesIntHelpers = true;
            text = $"{fn}({left}, {right})";
            return true;
        }

        private bool TryFormatCheckedIntDivRem(SyntaxKind kind, SpecialType type, string left, string right, SyntaxNode node, out string text)
        {
            text = string.Empty;
            var isDiv = kind == SyntaxKind.DivideExpression;
            var line = node.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            if (type is SpecialType.System_Int32 or SpecialType.System_Int64)
            {
                var div0 = context.RegisterError("DivideByZeroException", line, "integer division by zero");
                var ovf = context.RegisterError("OverflowException", line, "signed integer division overflow");
                var fn = type == SpecialType.System_Int32
                    ? (isDiv ? "csharp2cuda_i32_div" : "csharp2cuda_i32_rem")
                    : (isDiv ? "csharp2cuda_i64_div" : "csharp2cuda_i64_rem");
                UsesDivHelpers = true;
                UsesError = true;
                text = string.Create(CultureInfo.InvariantCulture, $"{fn}({left}, {right}, error, {div0}, {ovf})");
                return true;
            }
            if (type is SpecialType.System_UInt32 or SpecialType.System_UInt64)
            {
                var div0 = context.RegisterError("DivideByZeroException", line, "unsigned integer division by zero");
                var fn = type == SpecialType.System_UInt32
                    ? (isDiv ? "csharp2cuda_u32_div" : "csharp2cuda_u32_rem")
                    : (isDiv ? "csharp2cuda_u64_div" : "csharp2cuda_u64_rem");
                UsesDivHelpers = true;
                UsesError = true;
                text = string.Create(CultureInfo.InvariantCulture, $"{fn}({left}, {right}, error, {div0})");
                return true;
            }
            return false;
        }

        private string FormatUnaryMinus(SpecialType type, string operand)
        {
            if (type == SpecialType.System_Int32)
            {
                UsesIntHelpers = true;
                return $"csharp2cuda_i32_neg({operand})";
            }
            if (type == SpecialType.System_Int64)
            {
                UsesIntHelpers = true;
                return $"csharp2cuda_i64_neg({operand})";
            }
            return $"(-{operand})";
        }

        private string FormatPostfixUnary(PostfixUnaryExpressionSyntax post)
        {
            var operand = Format(post.Operand);
            var type = model.GetTypeInfo(post).Type?.SpecialType ?? SpecialType.None;
            return FormatIncDec(post.Kind(), type, operand, post);
        }

        private string FormatIncDec(SyntaxKind kind, SpecialType type, string operand, ExpressionSyntax node)
        {
            var fn = (type, kind) switch
            {
                (SpecialType.System_Int32, SyntaxKind.PreIncrementExpression) => "csharp2cuda_i32_pre_inc",
                (SpecialType.System_Int32, SyntaxKind.PostIncrementExpression) => "csharp2cuda_i32_post_inc",
                (SpecialType.System_Int32, SyntaxKind.PreDecrementExpression) => "csharp2cuda_i32_pre_dec",
                (SpecialType.System_Int32, SyntaxKind.PostDecrementExpression) => "csharp2cuda_i32_post_dec",
                (SpecialType.System_Int64, SyntaxKind.PreIncrementExpression) => "csharp2cuda_i64_pre_inc",
                (SpecialType.System_Int64, SyntaxKind.PostIncrementExpression) => "csharp2cuda_i64_post_inc",
                (SpecialType.System_Int64, SyntaxKind.PreDecrementExpression) => "csharp2cuda_i64_pre_dec",
                (SpecialType.System_Int64, SyntaxKind.PostDecrementExpression) => "csharp2cuda_i64_post_dec",
                _ => string.Empty
            };
            if (fn.Length > 0)
            {
                UsesIntHelpers = true;
                return $"{fn}({operand})";
            }
            if (type is SpecialType.System_UInt32 or SpecialType.System_UInt64)
            {
                return kind switch
                {
                    SyntaxKind.PreIncrementExpression => $"(++{operand})",
                    SyntaxKind.PostIncrementExpression => $"({operand}++)",
                    SyntaxKind.PreDecrementExpression => $"(--{operand})",
                    SyntaxKind.PostDecrementExpression => $"({operand}--)",
                    _ => RefuseExpression(node)
                };
            }
            return RefuseExpression(node);
        }

        private static bool TryMapInt32Binary(SyntaxKind kind, out string fn)
        {
            fn = kind switch
            {
                SyntaxKind.AddExpression => "csharp2cuda_i32_add",
                SyntaxKind.SubtractExpression => "csharp2cuda_i32_sub",
                SyntaxKind.MultiplyExpression => "csharp2cuda_i32_mul",
                SyntaxKind.LeftShiftExpression => "csharp2cuda_i32_shl",
                SyntaxKind.RightShiftExpression => "csharp2cuda_i32_shr",
                SyntaxKind.UnsignedRightShiftExpression => "csharp2cuda_i32_ushr",
                _ => string.Empty
            };
            return fn.Length > 0;
        }

        private static bool TryMapInt64Binary(SyntaxKind kind, out string fn)
        {
            fn = kind switch
            {
                SyntaxKind.AddExpression => "csharp2cuda_i64_add",
                SyntaxKind.SubtractExpression => "csharp2cuda_i64_sub",
                SyntaxKind.MultiplyExpression => "csharp2cuda_i64_mul",
                SyntaxKind.LeftShiftExpression => "csharp2cuda_i64_shl",
                SyntaxKind.RightShiftExpression => "csharp2cuda_i64_shr",
                SyntaxKind.UnsignedRightShiftExpression => "csharp2cuda_i64_ushr",
                _ => string.Empty
            };
            return fn.Length > 0;
        }

        private static bool TryMapUInt32Shift(SyntaxKind kind, out string fn)
        {
            fn = kind switch
            {
                SyntaxKind.LeftShiftExpression => "csharp2cuda_u32_shl",
                SyntaxKind.RightShiftExpression or SyntaxKind.UnsignedRightShiftExpression => "csharp2cuda_u32_shr",
                _ => string.Empty
            };
            return fn.Length > 0;
        }

        private static bool TryMapUInt64Shift(SyntaxKind kind, out string fn)
        {
            fn = kind switch
            {
                SyntaxKind.LeftShiftExpression => "csharp2cuda_u64_shl",
                SyntaxKind.RightShiftExpression or SyntaxKind.UnsignedRightShiftExpression => "csharp2cuda_u64_shr",
                _ => string.Empty
            };
            return fn.Length > 0;
        }

        private static bool TryMapFloatBinary(SyntaxKind kind, bool isDouble, out string fn)
        {
            var p = isDouble ? "__d" : "__f";
            fn = kind switch
            {
                SyntaxKind.AddExpression => p + "add_rn",
                SyntaxKind.SubtractExpression => p + "sub_rn",
                SyntaxKind.MultiplyExpression => p + "mul_rn",
                SyntaxKind.DivideExpression => p + "div_rn",
                _ => string.Empty
            };
            return fn.Length > 0;
        }

        private static bool IsDirectBinaryKind(SyntaxKind kind) => kind is
            SyntaxKind.EqualsExpression or SyntaxKind.NotEqualsExpression or
            SyntaxKind.LessThanExpression or SyntaxKind.LessThanOrEqualExpression or
            SyntaxKind.GreaterThanExpression or SyntaxKind.GreaterThanOrEqualExpression or
            SyntaxKind.LogicalAndExpression or SyntaxKind.LogicalOrExpression or
            SyntaxKind.BitwiseAndExpression or SyntaxKind.BitwiseOrExpression or
            SyntaxKind.ExclusiveOrExpression or SyntaxKind.AddExpression or
            SyntaxKind.SubtractExpression or SyntaxKind.MultiplyExpression;

        private static SyntaxKind MapCompoundToBinaryKind(SyntaxKind kind) => kind switch
        {
            SyntaxKind.AddAssignmentExpression => SyntaxKind.AddExpression,
            SyntaxKind.SubtractAssignmentExpression => SyntaxKind.SubtractExpression,
            SyntaxKind.MultiplyAssignmentExpression => SyntaxKind.MultiplyExpression,
            SyntaxKind.DivideAssignmentExpression => SyntaxKind.DivideExpression,
            SyntaxKind.ModuloAssignmentExpression => SyntaxKind.ModuloExpression,
            SyntaxKind.AndAssignmentExpression => SyntaxKind.BitwiseAndExpression,
            SyntaxKind.OrAssignmentExpression => SyntaxKind.BitwiseOrExpression,
            SyntaxKind.ExclusiveOrAssignmentExpression => SyntaxKind.ExclusiveOrExpression,
            SyntaxKind.LeftShiftAssignmentExpression => SyntaxKind.LeftShiftExpression,
            SyntaxKind.RightShiftAssignmentExpression => SyntaxKind.RightShiftExpression,
            SyntaxKind.UnsignedRightShiftAssignmentExpression => SyntaxKind.UnsignedRightShiftExpression,
            _ => SyntaxKind.None
        };

        private string FormatElementAccess(ElementAccessExpressionSyntax elem)
        {
            var target = Format(elem.Expression);
            var sb = new StringBuilder();
            for (var i = 0; i < elem.ArgumentList.Arguments.Count; i++)
            {
                if (i > 0)
                    sb.Append(", ");
                sb.Append(Format(elem.ArgumentList.Arguments[i].Expression));
            }
            return $"{target}[{sb}]";
        }

        private string FormatMemberAccess(MemberAccessExpressionSyntax mem)
        {
            var target = Format(mem.Expression);
            if (string.Equals(mem.Name.Identifier.ValueText, "Length", StringComparison.Ordinal))
                return $"{target}_length";
            return $"{target}.{mem.Name.Identifier.ValueText}";
        }

        private string FormatInvocation(InvocationExpressionSyntax inv)
        {
            var name = model.GetSymbolInfo(inv).Symbol is IMethodSymbol ms
                ? (ms.ContainingType is not null ? $"{ms.ContainingType.Name}_{ms.Name}" : ms.Name)
                : Format(inv.Expression);
            var sb = new StringBuilder();
            for (var i = 0; i < inv.ArgumentList.Arguments.Count; i++)
            {
                if (i > 0)
                    sb.Append(", ");
                sb.Append(Format(inv.ArgumentList.Arguments[i].Expression));
            }
            return $"{name}({sb})";
        }

        private string FormatAssignment(AssignmentExpressionSyntax assign) =>
            FormatCompoundAssignment(assign, Format(assign.Left), Format(assign.Right));

        private string RefuseExpression(ExpressionSyntax expr)
        {
            RefuseUnsupportedNode(expr, owner.Symbol, context, expr.Kind().ToString());
            return "0";
        }
    }

    private sealed class TailLowerer(
        MarkedMethodPlan method,
        MarkedContext context,
        Func<ITypeSymbol, string> formatType)
    {
        private readonly string newLine = context.Options.NewLine;
        private readonly ExprFormatter expr = new(method, context, formatType, BuildIdentityParamMap(method));
        private readonly StringBuilder sb = new();
        private int tempCounter;

        public RecursionLowerResult Lower()
        {
            sb.Append("    while (true)").Append(newLine);
            sb.Append("    {").Append(newLine);
            sb.Append("    c2c_tail_start:").Append(newLine);
            if (method.Syntax.ExpressionBody is { } arrow)
                EmitTailReturnExpression(arrow.Expression, 2);
            else if (method.Syntax.Body is { } block)
                EmitStatements(block.Statements, 2);
            if (method.Symbol.ReturnsVoid)
                AppendLine(2, "return;");
            sb.Append("    }").Append(newLine);

            return new RecursionLowerResult(
                RecursionKind.DirectTailRecursive,
                FrameStructDefinition: string.Empty,
                DispatcherDefinition: string.Empty,
                LoweredBody: sb.ToString(),
                UsesStackHelper: false,
                UsesMemoryArena: false,
                UsesError: expr.UsesError,
                UsesIntHelpers: expr.UsesIntHelpers,
                UsesDivHelpers: expr.UsesDivHelpers);
        }

        private static Dictionary<ISymbol, string> BuildIdentityParamMap(MarkedMethodPlan plan)
        {
            var map = new Dictionary<ISymbol, string>(SymbolEqualityComparer.Default);
            foreach (var p in plan.Parameters)
                map[p.Symbol] = p.Name;
            return map;
        }

        private void EmitStatements(SyntaxList<StatementSyntax> statements, int indent)
        {
            for (var i = 0; i < statements.Count; i++)
                EmitStatement(statements[i], indent);
        }

        private void EmitStatement(StatementSyntax stmt, int indent)
        {
            switch (stmt)
            {
                case BlockSyntax block:
                    EmitStatements(block.Statements, indent);
                    break;
                case ReturnStatementSyntax ret:
                    EmitReturnStatement(ret, indent);
                    break;
                case IfStatementSyntax ifStmt:
                    EmitIfStatement(ifStmt, indent);
                    break;
                case LocalDeclarationStatementSyntax local:
                    EmitLocalDeclaration(local, indent);
                    break;
                case ExpressionStatementSyntax exprStmt:
                    EmitExpressionStatement(exprStmt, indent);
                    break;
                default:
                    EmitLoopOrControlStatement(stmt, indent);
                    break;
            }
        }

        private void EmitLoopOrControlStatement(StatementSyntax stmt, int indent)
        {
            switch (stmt)
            {
                case WhileStatementSyntax whileStmt:
                    EmitWhileStatement(whileStmt, indent);
                    break;
                case DoStatementSyntax doStmt:
                    EmitDoStatement(doStmt, indent);
                    break;
                case ForStatementSyntax forStmt:
                    EmitForStatement(forStmt, indent);
                    break;
                case BreakStatementSyntax:
                    AppendLine(indent, "break;");
                    break;
                case ContinueStatementSyntax:
                    AppendLine(indent, "continue;");
                    break;
                case EmptyStatementSyntax:
                    break;
                default:
                    RefuseUnsupportedNode(stmt, method.Symbol, context, stmt.Kind().ToString());
                    break;
            }
        }

        private void EmitReturnStatement(ReturnStatementSyntax ret, int indent)
        {
            if (ret.Expression is null)
            {
                AppendLine(indent, "return;");
                return;
            }
            EmitTailReturnExpression(ret.Expression, indent);
        }

        private void EmitTailReturnExpression(ExpressionSyntax expression, int indent)
        {
            expression = UnwrapParens(expression);
            if (expression is ConditionalExpressionSyntax cond && ContainsSelfCall(cond))
            {
                AppendLine(indent, $"if ({expr.Format(cond.Condition)})");
                AppendLine(indent, "{");
                EmitTailReturnExpression(cond.WhenTrue, indent + 1);
                AppendLine(indent, "}");
                AppendLine(indent, "else");
                AppendLine(indent, "{");
                EmitTailReturnExpression(cond.WhenFalse, indent + 1);
                AppendLine(indent, "}");
                return;
            }

            if (expression is InvocationExpressionSyntax inv && IsSelfCall(inv))
            {
                EmitTailJump(inv, indent);
                return;
            }

            if (method.Symbol.ReturnsVoid)
            {
                AppendLine(indent, expr.Format(expression) + ";");
                AppendLine(indent, "return;");
            }
            else
            {
                AppendLine(indent, $"return {expr.Format(expression)};");
            }
        }

        private void EmitExpressionStatement(ExpressionStatementSyntax exprStmt, int indent)
        {
            var inner = UnwrapParens(exprStmt.Expression);
            if (method.Symbol.ReturnsVoid && inner is InvocationExpressionSyntax inv && IsSelfCall(inv))
            {
                EmitTailJump(inv, indent);
                return;
            }
            AppendLine(indent, expr.Format(inner) + ";");
        }

        private void EmitTailJump(InvocationExpressionSyntax call, int indent)
        {
            var args = call.ArgumentList.Arguments;
            var temps = new List<string>(method.Parameters.Length);
            for (var i = 0; i < method.Parameters.Length && i < args.Count; i++)
            {
                var param = method.Parameters[i];
                var tempName = string.Create(CultureInfo.InvariantCulture, $"c2c_tail_{tempCounter++}");
                var cType = formatType(param.Symbol.Type);
                AppendLine(indent, $"{cType} {tempName} = {expr.Format(args[i].Expression)};");
                temps.Add(tempName);
            }
            for (var i = 0; i < temps.Count; i++)
                AppendLine(indent, $"{method.Parameters[i].Name} = {temps[i]};");
            AppendLine(indent, "goto c2c_tail_start;");
        }

        private void EmitIfStatement(IfStatementSyntax ifStmt, int indent)
        {
            AppendLine(indent, $"if ({expr.Format(ifStmt.Condition)})");
            AppendLine(indent, "{");
            EmitStatement(ifStmt.Statement, indent + 1);
            AppendLine(indent, "}");
            if (ifStmt.Else is not null)
            {
                AppendLine(indent, "else");
                AppendLine(indent, "{");
                EmitStatement(ifStmt.Else.Statement, indent + 1);
                AppendLine(indent, "}");
            }
        }

        private void EmitLocalDeclaration(LocalDeclarationStatementSyntax local, int indent)
        {
            foreach (var v in local.Declaration.Variables)
            {
                var sym = method.Model.GetDeclaredSymbol(v) as ILocalSymbol;
                var cType = sym is not null ? formatType(sym.Type) : "int";
                var init = v.Initializer is not null ? $" = {expr.Format(v.Initializer.Value)}" : " = {}";
                AppendLine(indent, $"{cType} {v.Identifier.ValueText}{init};");
            }
        }

        private void EmitWhileStatement(WhileStatementSyntax whileStmt, int indent)
        {
            AppendLine(indent, $"while ({expr.Format(whileStmt.Condition)})");
            AppendLine(indent, "{");
            EmitStatement(whileStmt.Statement, indent + 1);
            AppendLine(indent, "}");
        }

        private void EmitDoStatement(DoStatementSyntax doStmt, int indent)
        {
            AppendLine(indent, "do");
            AppendLine(indent, "{");
            EmitStatement(doStmt.Statement, indent + 1);
            AppendLine(indent, $"}} while ({expr.Format(doStmt.Condition)});");
        }

        private void EmitForStatement(ForStatementSyntax forStmt, int indent)
        {
            var init = FormatForInitializer(forStmt);
            var cond = forStmt.Condition is not null ? expr.Format(forStmt.Condition) : string.Empty;
            var inc = FormatExpressionList(forStmt.Incrementors);
            AppendLine(indent, $"for ({init}; {cond}; {inc})");
            AppendLine(indent, "{");
            EmitStatement(forStmt.Statement, indent + 1);
            AppendLine(indent, "}");
        }

        private string FormatForInitializer(ForStatementSyntax forStmt)
        {
            if (forStmt.Declaration is { Variables.Count: > 0 } decl)
            {
                var first = decl.Variables[0];
                var sym = method.Model.GetDeclaredSymbol(first) as ILocalSymbol;
                var cType = sym is not null ? formatType(sym.Type) : "int";
                var init = first.Initializer is not null ? $" = {expr.Format(first.Initializer.Value)}" : " = {}";
                return $"{cType} {first.Identifier.ValueText}{init}";
            }
            return FormatExpressionList(forStmt.Initializers);
        }

        private string FormatExpressionList(SeparatedSyntaxList<ExpressionSyntax> list)
        {
            var part = new StringBuilder();
            for (var i = 0; i < list.Count; i++)
            {
                if (i > 0)
                    part.Append(", ");
                part.Append(expr.Format(list[i]));
            }
            return part.ToString();
        }

        private bool IsSelfCall(InvocationExpressionSyntax inv) =>
            method.Model.GetSymbolInfo(inv).Symbol is IMethodSymbol sym &&
            SymbolEqualityComparer.Default.Equals(sym, method.Symbol);

        private bool ContainsSelfCall(SyntaxNode node)
        {
            foreach (var inv in node.DescendantNodesAndSelf().OfType<InvocationExpressionSyntax>())
            {
                if (IsSelfCall(inv))
                    return true;
            }
            return false;
        }

        private void AppendLine(int indent, string line)
        {
            for (var i = 0; i < indent; i++)
                sb.Append("    ");
            sb.Append(line).Append(newLine);
        }
    }

    private sealed class GeneralStateMachineLowerer
    {
        private enum ReturnStorageKind
        {
            Void,
            Single,
            Heterogeneous
        }

        private sealed record FrameField(string CType, string Name);
        private sealed record CaseArm(int Place, List<string> Lines);
        private readonly record struct LoopTargets(int BreakPlace, int ContinuePlace);

        private readonly List<MarkedMethodPlan> members;
        private readonly MarkedContext context;
        private readonly Func<ITypeSymbol, string> formatType;
        private readonly string newLine;
        private readonly Dictionary<IMethodSymbol, int> memberIndexMap = new(SymbolEqualityComparer.Default);
        private readonly Dictionary<IMethodSymbol, int> entryPlaces = new(SymbolEqualityComparer.Default);
        private readonly Dictionary<IMethodSymbol, List<string>> memberParamFields = new(SymbolEqualityComparer.Default);
        private readonly Dictionary<IMethodSymbol, string> memberReturnSlots = new(SymbolEqualityComparer.Default);
        private readonly Dictionary<ISymbol, string> frameSymbolMap = new(SymbolEqualityComparer.Default);
        private readonly List<FrameField> frameFields = [];
        private readonly List<FrameField> returnFields = [];
        private readonly HashSet<string> usedFieldNames = new(StringComparer.Ordinal) { "place" };
        private readonly List<CaseArm> cases = [];
        private readonly Stack<LoopTargets> loopStack = new();
        private readonly string frameStructName;
        private readonly string returnStructName;
        private readonly string dispatcherName;
        private readonly ReturnStorageKind returnStorageKind;
        private readonly string dispatcherReturnType;
        private readonly int oomErrorCode;
        private int nextPlace;
        private int nextTempId;
        private int nextCallId;
        private bool usesIntHelpers;
        private bool usesDivHelpers;
        private bool usesNextStepLabel;

        public GeneralStateMachineLowerer(
            List<MarkedMethodPlan> members,
            MarkedContext context,
            Func<ITypeSymbol, string> formatType)
        {
            this.members = members;
            this.context = context;
            this.formatType = formatType;
            newLine = context.Options.NewLine;
            var baseName = BuildComponentBaseName(members);
            frameStructName = baseName + "_call";
            returnStructName = baseName + "_ret";
            dispatcherName = baseName + "_dispatch";
            (returnStorageKind, dispatcherReturnType) = ClassifyReturnStorage();
            var line = members[0].Syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            oomErrorCode = context.RegisterError("OutOfMemoryException", line, "recursion stack exhausted memory arena");
            InitializeMembers();
        }

        public RecursionLowerResult LowerSingle()
        {
            BuildAllCases();
            var structDef = EmitFrameAndReturnStructs();
            var body = EmitSingleMethodBody(members[0]);
            return new RecursionLowerResult(
                RecursionKind.DirectGeneralRecursive,
                structDef,
                DispatcherDefinition: string.Empty,
                body,
                UsesStackHelper: true,
                UsesMemoryArena: true,
                UsesError: true,
                UsesIntHelpers: usesIntHelpers,
                UsesDivHelpers: usesDivHelpers);
        }

        public RecursionLowerResult LowerMutualDispatcher()
        {
            BuildAllCases();
            var structDef = EmitFrameAndReturnStructs();
            var dispatchDef = EmitDispatcherDefinition();
            return new RecursionLowerResult(
                RecursionKind.MutualRecursive,
                structDef,
                dispatchDef,
                LoweredBody: string.Empty,
                UsesStackHelper: true,
                UsesMemoryArena: true,
                UsesError: true,
                UsesIntHelpers: usesIntHelpers,
                UsesDivHelpers: usesDivHelpers);
        }

        public RecursionLowerResult LowerMutualMember(MarkedMethodPlan member)
        {
            BuildAllCases();
            var sb = new StringBuilder();
            var entry = entryPlaces[member.Symbol];
            var paramFields = memberParamFields[member.Symbol];
            sb.Append("    ").Append(frameStructName).Append(" init_call = {};").Append(newLine);
            sb.Append("    init_call.place = ").Append(entry.ToString(CultureInfo.InvariantCulture)).Append(';').Append(newLine);
            for (var i = 0; i < member.Parameters.Length; i++)
                sb.Append("    init_call.").Append(paramFields[i]).Append(" = ").Append(member.Parameters[i].Name).Append(';').Append(newLine);

            var dispatchCall = $"{dispatcherName}(init_call, memory, memory_length, memory_used, error)";
            if (member.Symbol.ReturnsVoid)
                sb.Append("    ").Append(dispatchCall).Append(';').Append(newLine);
            else if (returnStorageKind == ReturnStorageKind.Heterogeneous)
                sb.Append("    return ").Append(dispatchCall).Append('.').Append(memberReturnSlots[member.Symbol]).Append(';').Append(newLine);
            else
                sb.Append("    return ").Append(dispatchCall).Append(';').Append(newLine);

            return new RecursionLowerResult(
                RecursionKind.MutualRecursive,
                FrameStructDefinition: string.Empty,
                DispatcherDefinition: string.Empty,
                LoweredBody: sb.ToString(),
                UsesStackHelper: true,
                UsesMemoryArena: true,
                UsesError: true,
                UsesIntHelpers: usesIntHelpers,
                UsesDivHelpers: usesDivHelpers);
        }

        private (ReturnStorageKind Kind, string DispatcherType) ClassifyReturnStorage()
        {
            string? singleType = null;
            var heterogeneous = false;
            for (var i = 0; i < members.Count; i++)
            {
                if (members[i].Symbol.ReturnsVoid)
                    continue;
                var formatted = formatType(members[i].Symbol.ReturnType);
                if (singleType is null)
                    singleType = formatted;
                else if (!string.Equals(singleType, formatted, StringComparison.Ordinal))
                    heterogeneous = true;
            }
            if (singleType is null)
                return (ReturnStorageKind.Void, "void");
            if (!heterogeneous)
                return (ReturnStorageKind.Single, singleType);
            for (var i = 0; i < members.Count; i++)
            {
                if (members[i].Symbol.ReturnsVoid)
                    continue;
                var slot = string.Create(CultureInfo.InvariantCulture, $"ret_{i}");
                returnFields.Add(new FrameField(formatType(members[i].Symbol.ReturnType), slot));
                memberReturnSlots[members[i].Symbol] = slot;
            }
            return (ReturnStorageKind.Heterogeneous, returnStructName);
        }

        private string GetReturnValueExpr(IMethodSymbol callee) =>
            returnStorageKind == ReturnStorageKind.Heterogeneous
                ? $"value.{memberReturnSlots[callee]}"
                : "value";

        private string FormatReturnAssignment(MarkedMethodPlan plan, string valueExpr) =>
            returnStorageKind == ReturnStorageKind.Heterogeneous
                ? $"value.{memberReturnSlots[plan.Symbol]} = {valueExpr};"
                : $"value = {valueExpr};";

        private static string BuildComponentBaseName(List<MarkedMethodPlan> plans)
        {
            if (plans.Count == 1)
                return plans[0].EmittedName;
            var sb = new StringBuilder();
            for (var i = 0; i < plans.Count; i++)
            {
                if (i > 0)
                    sb.Append('_');
                sb.Append(plans[i].EmittedName);
            }
            return sb.ToString();
        }

        private void InitializeMembers()
        {
            var prefixNeeded = members.Count > 1;
            for (var i = 0; i < members.Count; i++)
            {
                var plan = members[i];
                memberIndexMap[plan.Symbol] = i;
                entryPlaces[plan.Symbol] = nextPlace++;
                var prefix = prefixNeeded ? string.Create(CultureInfo.InvariantCulture, $"m{i}_") : string.Empty;
                var pFields = new List<string>(plan.Parameters.Length);
                foreach (var param in plan.Parameters)
                {
                    var fieldName = AllocateField(formatType(param.Symbol.Type), prefix + param.Name);
                    frameSymbolMap[param.Symbol] = "call->" + fieldName;
                    pFields.Add(fieldName);
                }
                memberParamFields[plan.Symbol] = pFields;
                RegisterMethodLocals(plan, prefix);
            }
        }

        private void RegisterMethodLocals(MarkedMethodPlan plan, string prefix)
        {
            var body = (SyntaxNode?)plan.Syntax.Body ?? plan.Syntax.ExpressionBody?.Expression;
            if (body is null)
                return;
            foreach (var decl in body.DescendantNodes().OfType<VariableDeclaratorSyntax>())
            {
                if (plan.Model.GetDeclaredSymbol(decl) is not ILocalSymbol local)
                    continue;
                var fieldName = AllocateField(formatType(local.Type), prefix + local.Name);
                frameSymbolMap[local] = "call->" + fieldName;
            }
        }

        private string AllocateField(string cType, string preferredName)
        {
            var name = preferredName;
            var suffix = 2;
            while (!usedFieldNames.Add(name))
                name = string.Create(CultureInfo.InvariantCulture, $"{preferredName}_{suffix++}");
            frameFields.Add(new FrameField(cType, name));
            return name;
        }

        private string AllocateTempField(string cType)
        {
            var name = string.Create(CultureInfo.InvariantCulture, $"c2c_r{nextTempId++}");
            usedFieldNames.Add(name);
            frameFields.Add(new FrameField(cType, name));
            return name;
        }

        private void BuildAllCases()
        {
            for (var i = 0; i < members.Count; i++)
            {
                var plan = members[i];
                var formatter = new ExprFormatter(plan, context, formatType, frameSymbolMap);
                var currentCase = AddCase(entryPlaces[plan.Symbol]);
                if (plan.Syntax.ExpressionBody is { } arrow)
                {
                    LowerReturnExpression(arrow.Expression, plan, formatter, ref currentCase);
                }
                else if (plan.Syntax.Body is { } block)
                {
                    LowerStatementSequence(block.Statements, plan, formatter, ref currentCase, hasOuterFollowing: false, exitPlace: null);
                    if (plan.Symbol.ReturnsVoid && !EndsWithControlTransfer(currentCase.Lines))
                        EmitPopAndBreak(currentCase.Lines, 0);
                }
                usesIntHelpers |= formatter.UsesIntHelpers;
                usesDivHelpers |= formatter.UsesDivHelpers;
            }
            cases.Sort(static (a, b) => a.Place.CompareTo(b.Place));
        }

        private CaseArm AddCase(int place)
        {
            var arm = new CaseArm(place, []);
            cases.Add(arm);
            return arm;
        }

        private int AllocatePlace() => nextPlace++;

        private void LowerStatementSequence(
            SyntaxList<StatementSyntax> statements,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase,
            bool hasOuterFollowing,
            int? exitPlace)
        {
            for (var i = 0; i < statements.Count; i++)
            {
                var hasFollowing = (i + 1 < statements.Count) || hasOuterFollowing;
                LowerStatement(statements[i], hasFollowing, plan, formatter, ref currentCase, exitPlace);
            }
        }

        private void LowerStatement(
            StatementSyntax stmt,
            bool hasFollowing,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase,
            int? exitPlace)
        {
            switch (stmt)
            {
                case BlockSyntax block:
                    LowerStatementSequence(block.Statements, plan, formatter, ref currentCase, hasFollowing, exitPlace);
                    break;
                case ReturnStatementSyntax ret:
                    LowerReturnStatement(ret, plan, formatter, ref currentCase);
                    break;
                case LocalDeclarationStatementSyntax local:
                    LowerLocalDeclaration(local, plan, formatter, ref currentCase);
                    break;
                case ExpressionStatementSyntax exprStmt:
                    LowerExpressionStatement(exprStmt, plan, formatter, ref currentCase);
                    break;
                case IfStatementSyntax ifStmt:
                    LowerIfStatement(ifStmt, hasFollowing, plan, formatter, ref currentCase, exitPlace);
                    break;
                default:
                    LowerLoopOrControlStatement(stmt, plan, formatter, ref currentCase);
                    break;
            }
        }

        private void LowerLoopOrControlStatement(
            StatementSyntax stmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            switch (stmt)
            {
                case WhileStatementSyntax whileStmt:
                    LowerWhileStatement(whileStmt, plan, formatter, ref currentCase);
                    break;
                case DoStatementSyntax doStmt:
                    LowerDoStatement(doStmt, plan, formatter, ref currentCase);
                    break;
                case ForStatementSyntax forStmt:
                    LowerForStatement(forStmt, plan, formatter, ref currentCase);
                    break;
                case BreakStatementSyntax or ContinueStatementSyntax:
                    LowerLoopJump(stmt, plan, currentCase.Lines);
                    break;
                case EmptyStatementSyntax:
                    break;
                default:
                    RefuseUnsupportedNode(stmt, plan.Symbol, context, stmt.Kind().ToString());
                    break;
            }
        }

        private void LowerLoopJump(StatementSyntax stmt, MarkedMethodPlan plan, List<string> lines)
        {
            if (loopStack.Count == 0)
            {
                RefuseUnsupportedNode(stmt, plan.Symbol, context, stmt.Kind().ToString());
                return;
            }
            var target = stmt is BreakStatementSyntax ? loopStack.Peek().BreakPlace : loopStack.Peek().ContinuePlace;
            lines.Add($"call->place = {target.ToString(CultureInfo.InvariantCulture)}; break;");
        }

        private void LowerReturnStatement(
            ReturnStatementSyntax ret,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            if (ret.Expression is null)
            {
                EmitPopAndBreak(currentCase.Lines, 0);
                return;
            }
            LowerReturnExpression(ret.Expression, plan, formatter, ref currentCase);
        }

        private void LowerReturnExpression(
            ExpressionSyntax expression,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            expression = UnwrapParens(expression);
            if (expression is ConditionalExpressionSyntax cond && ContainsComponentCall(cond, plan.Model))
            {
                LowerConditionalReturn(cond, plan, formatter, ref currentCase);
                return;
            }

            if (expression is InvocationExpressionSyntax inv && TryGetComponentCallee(inv, plan.Model, out var callee))
            {
                EmitPushAndResume(inv, callee, plan, formatter, ref currentCase);
                if (!plan.Symbol.ReturnsVoid && returnStorageKind == ReturnStorageKind.Heterogeneous)
                    currentCase.Lines.Add(FormatReturnAssignment(plan, GetReturnValueExpr(callee)));
                EmitPopAndBreak(currentCase.Lines, 0);
                return;
            }

            var valueExpr = LowerValueExpression(expression, plan, formatter, ref currentCase);
            if (!plan.Symbol.ReturnsVoid)
                currentCase.Lines.Add(FormatReturnAssignment(plan, valueExpr));
            EmitPopAndBreak(currentCase.Lines, 0);
        }

        private void LowerConditionalReturn(
            ConditionalExpressionSyntax cond,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            var condExpr = LowerValueExpression(cond.Condition, plan, formatter, ref currentCase);
            var trueDirect = !ContainsComponentCall(cond.WhenTrue, plan.Model);
            var falseDirect = !ContainsComponentCall(cond.WhenFalse, plan.Model);

            if (trueDirect && !falseDirect)
            {
                currentCase.Lines.Add($"if ({condExpr})");
                currentCase.Lines.Add("{");
                if (!plan.Symbol.ReturnsVoid)
                    currentCase.Lines.Add($"    {FormatReturnAssignment(plan, formatter.Format(cond.WhenTrue))}");
                EmitPopAndBreak(currentCase.Lines, 1);
                currentCase.Lines.Add("}");
                LowerReturnExpression(cond.WhenFalse, plan, formatter, ref currentCase);
                return;
            }

            var truePlace = AllocatePlace();
            var falsePlace = AllocatePlace();
            currentCase.Lines.Add($"if ({condExpr}) {{ call->place = {truePlace.ToString(CultureInfo.InvariantCulture)}; break; }}");
            currentCase.Lines.Add($"else {{ call->place = {falsePlace.ToString(CultureInfo.InvariantCulture)}; break; }}");

            var trueCase = AddCase(truePlace);
            LowerReturnExpression(cond.WhenTrue, plan, formatter, ref trueCase);

            var falseCase = AddCase(falsePlace);
            LowerReturnExpression(cond.WhenFalse, plan, formatter, ref falseCase);
            currentCase = falseCase;
        }

        private void LowerLocalDeclaration(
            LocalDeclarationStatementSyntax local,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            foreach (var v in local.Declaration.Variables)
            {
                if (plan.Model.GetDeclaredSymbol(v) is not ILocalSymbol sym)
                    continue;
                var target = frameSymbolMap[sym];
                var rhs = v.Initializer is not null
                    ? LowerValueExpression(v.Initializer.Value, plan, formatter, ref currentCase)
                    : "{}";
                currentCase.Lines.Add($"{target} = {rhs};");
            }
        }

        private void LowerExpressionStatement(
            ExpressionStatementSyntax exprStmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            var inner = UnwrapParens(exprStmt.Expression);
            if (inner is AssignmentExpressionSyntax assign && ContainsComponentCall(assign.Right, plan.Model))
            {
                var left = formatter.Format(assign.Left);
                var rhs = LowerValueExpression(assign.Right, plan, formatter, ref currentCase);
                currentCase.Lines.Add(formatter.FormatCompoundAssignment(assign, left, rhs) + ";");
                return;
            }
            if (inner is InvocationExpressionSyntax inv && TryGetComponentCallee(inv, plan.Model, out var callee))
            {
                EmitPushAndResume(inv, callee, plan, formatter, ref currentCase);
                return;
            }
            var formatted = LowerValueExpression(inner, plan, formatter, ref currentCase);
            currentCase.Lines.Add(formatted + ";");
        }

        private void LowerIfStatement(
            IfStatementSyntax ifStmt,
            bool hasFollowing,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase,
            int? exitPlace)
        {
            var condExpr = LowerValueExpression(ifStmt.Condition, plan, formatter, ref currentCase);
            var bodyHasRec = ContainsComponentCall(ifStmt.Statement, plan.Model);
            var elseHasRec = ifStmt.Else is not null && ContainsComponentCall(ifStmt.Else.Statement, plan.Model);

            if (!bodyHasRec && !elseHasRec)
            {
                EmitInlineIf(condExpr, ifStmt, plan, formatter, currentCase.Lines, inNativeLoop: false, indent: 0);
                return;
            }

            var truePlace = AllocatePlace();
            var joinPlace = hasFollowing ? AllocatePlace() : exitPlace;
            var falsePlace = ifStmt.Else is not null ? AllocatePlace() : joinPlace;

            EmitBranchDispatch(condExpr, truePlace, falsePlace, currentCase.Lines);
            var trueCase = AddCase(truePlace);
            LowerStatement(ifStmt.Statement, hasFollowing: false, plan, formatter, ref trueCase, joinPlace);
            TerminateBranch(trueCase.Lines, joinPlace);

            if (ifStmt.Else is not null && falsePlace.HasValue)
            {
                var falseCase = AddCase(falsePlace.Value);
                LowerStatement(ifStmt.Else.Statement, hasFollowing: false, plan, formatter, ref falseCase, joinPlace);
                TerminateBranch(falseCase.Lines, joinPlace);
            }

            if (hasFollowing && joinPlace.HasValue)
                currentCase = AddCase(joinPlace.Value);
        }

        private void EmitInlineIf(
            string condExpr,
            IfStatementSyntax ifStmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            List<string> lines,
            bool inNativeLoop,
            int indent)
        {
            var pad = new string(' ', indent * 4);
            lines.Add($"{pad}if ({condExpr})");
            lines.Add($"{pad}{{");
            EmitNonRecursiveStatement(ifStmt.Statement, plan, formatter, lines, inNativeLoop, indent + 1);
            lines.Add($"{pad}}}");
            if (ifStmt.Else is not null)
            {
                lines.Add($"{pad}else");
                lines.Add($"{pad}{{");
                EmitNonRecursiveStatement(ifStmt.Else.Statement, plan, formatter, lines, inNativeLoop, indent + 1);
                lines.Add($"{pad}}}");
            }
        }

        private void EmitNonRecursiveStatement(
            StatementSyntax stmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            List<string> lines,
            bool inNativeLoop,
            int indent)
        {
            switch (stmt)
            {
                case BlockSyntax block:
                    for (var i = 0; i < block.Statements.Count; i++)
                        EmitNonRecursiveStatement(block.Statements[i], plan, formatter, lines, inNativeLoop, indent);
                    break;
                case ReturnStatementSyntax ret:
                    EmitNonRecursiveReturn(ret, plan, formatter, lines, inNativeLoop, indent);
                    break;
                case IfStatementSyntax nestedIf:
                    EmitInlineIf(formatter.Format(nestedIf.Condition), nestedIf, plan, formatter, lines, inNativeLoop, indent);
                    break;
                case WhileStatementSyntax whileStmt:
                    EmitNonRecursiveWhile(whileStmt, plan, formatter, lines, indent);
                    break;
                case DoStatementSyntax doStmt:
                    EmitNonRecursiveDo(doStmt, plan, formatter, lines, indent);
                    break;
                case ForStatementSyntax forStmt:
                    EmitNonRecursiveFor(forStmt, plan, formatter, lines, indent);
                    break;
                default:
                    EmitNonRecursiveLeafStatement(stmt, plan, formatter, lines, inNativeLoop, indent);
                    break;
            }
        }

        private void EmitNonRecursiveLeafStatement(
            StatementSyntax stmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            List<string> lines,
            bool inNativeLoop,
            int indent)
        {
            var pad = new string(' ', indent * 4);
            switch (stmt)
            {
                case LocalDeclarationStatementSyntax local:
                    EmitNonRecursiveLocal(local, plan, formatter, lines, pad);
                    break;
                case ExpressionStatementSyntax exprStmt:
                    lines.Add($"{pad}{formatter.Format(exprStmt.Expression)};");
                    break;
                case BreakStatementSyntax or ContinueStatementSyntax:
                    EmitNonRecursiveLoopJump(stmt, plan, lines, inNativeLoop, pad);
                    break;
                case EmptyStatementSyntax:
                    break;
                default:
                    RefuseUnsupportedNode(stmt, plan.Symbol, context, stmt.Kind().ToString());
                    break;
            }
        }

        private void EmitNonRecursiveLoopJump(
            StatementSyntax stmt,
            MarkedMethodPlan plan,
            List<string> lines,
            bool inNativeLoop,
            string pad)
        {
            if (inNativeLoop)
            {
                lines.Add(stmt is BreakStatementSyntax ? $"{pad}break;" : $"{pad}continue;");
                return;
            }
            if (loopStack.Count == 0)
            {
                RefuseUnsupportedNode(stmt, plan.Symbol, context, stmt.Kind().ToString());
                return;
            }
            var target = stmt is BreakStatementSyntax ? loopStack.Peek().BreakPlace : loopStack.Peek().ContinuePlace;
            lines.Add($"{pad}call->place = {target.ToString(CultureInfo.InvariantCulture)}; break;");
        }

        private void EmitNonRecursiveReturn(
            ReturnStatementSyntax ret,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            List<string> lines,
            bool inNativeLoop,
            int indent)
        {
            var pad = new string(' ', indent * 4);
            if (ret.Expression is not null && !plan.Symbol.ReturnsVoid)
                lines.Add($"{pad}{FormatReturnAssignment(plan, formatter.Format(ret.Expression))}");
            lines.Add($"{pad}csharp2cuda_pop(calls);");
            if (inNativeLoop)
            {
                usesNextStepLabel = true;
                lines.Add($"{pad}goto c2c_next_step;");
            }
            else
            {
                lines.Add($"{pad}break;");
            }
        }

        private void EmitNonRecursiveWhile(
            WhileStatementSyntax whileStmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            List<string> lines,
            int indent)
        {
            var pad = new string(' ', indent * 4);
            lines.Add($"{pad}while ({formatter.Format(whileStmt.Condition)})");
            lines.Add($"{pad}{{");
            EmitNonRecursiveStatement(whileStmt.Statement, plan, formatter, lines, inNativeLoop: true, indent + 1);
            lines.Add($"{pad}}}");
        }

        private void EmitNonRecursiveDo(
            DoStatementSyntax doStmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            List<string> lines,
            int indent)
        {
            var pad = new string(' ', indent * 4);
            lines.Add($"{pad}do");
            lines.Add($"{pad}{{");
            EmitNonRecursiveStatement(doStmt.Statement, plan, formatter, lines, inNativeLoop: true, indent + 1);
            lines.Add($"{pad}}} while ({formatter.Format(doStmt.Condition)});");
        }

        private void EmitNonRecursiveFor(
            ForStatementSyntax forStmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            List<string> lines,
            int indent)
        {
            var pad = new string(' ', indent * 4);
            var init = FormatNonRecursiveForInit(forStmt, plan, formatter);
            var cond = forStmt.Condition is not null ? formatter.Format(forStmt.Condition) : string.Empty;
            var inc = FormatExprCommaList(forStmt.Incrementors, formatter);
            lines.Add($"{pad}for ({init}; {cond}; {inc})");
            lines.Add($"{pad}{{");
            EmitNonRecursiveStatement(forStmt.Statement, plan, formatter, lines, inNativeLoop: true, indent + 1);
            lines.Add($"{pad}}}");
        }

        private string FormatNonRecursiveForInit(ForStatementSyntax forStmt, MarkedMethodPlan plan, ExprFormatter formatter)
        {
            if (forStmt.Declaration is { Variables.Count: > 0 } decl)
            {
                var sb = new StringBuilder();
                for (var i = 0; i < decl.Variables.Count; i++)
                {
                    if (plan.Model.GetDeclaredSymbol(decl.Variables[i]) is not ILocalSymbol sym)
                        continue;
                    if (sb.Length > 0)
                        sb.Append(", ");
                    var rhs = decl.Variables[i].Initializer is { } init
                        ? formatter.Format(init.Value)
                        : "{}";
                    sb.Append(frameSymbolMap[sym]).Append(" = ").Append(rhs);
                }
                return sb.ToString();
            }
            return FormatExprCommaList(forStmt.Initializers, formatter);
        }

        private static string FormatExprCommaList(SeparatedSyntaxList<ExpressionSyntax> list, ExprFormatter formatter)
        {
            var sb = new StringBuilder();
            for (var i = 0; i < list.Count; i++)
            {
                if (i > 0)
                    sb.Append(", ");
                sb.Append(formatter.Format(list[i]));
            }
            return sb.ToString();
        }

        private void EmitNonRecursiveLocal(
            LocalDeclarationStatementSyntax local,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            List<string> lines,
            string pad)
        {
            foreach (var v in local.Declaration.Variables)
            {
                if (plan.Model.GetDeclaredSymbol(v) is not ILocalSymbol sym)
                    continue;
                var rhs = v.Initializer is not null ? formatter.Format(v.Initializer.Value) : "{}";
                lines.Add($"{pad}{frameSymbolMap[sym]} = {rhs};");
            }
        }

        private void LowerWhileStatement(
            WhileStatementSyntax whileStmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            var headPlace = AllocatePlace();
            var exitPlace = AllocatePlace();
            currentCase.Lines.Add($"call->place = {headPlace.ToString(CultureInfo.InvariantCulture)}; break;");

            var headCase = AddCase(headPlace);
            var condExpr = LowerValueExpression(whileStmt.Condition, plan, formatter, ref headCase);
            headCase.Lines.Add($"if (!({condExpr})) {{ call->place = {exitPlace.ToString(CultureInfo.InvariantCulture)}; break; }}");

            loopStack.Push(new LoopTargets(exitPlace, headPlace));
            LowerStatement(whileStmt.Statement, hasFollowing: false, plan, formatter, ref headCase, headPlace);
            loopStack.Pop();
            TerminateBranch(headCase.Lines, headPlace);

            currentCase = AddCase(exitPlace);
        }

        private void LowerDoStatement(
            DoStatementSyntax doStmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            var bodyPlace = AllocatePlace();
            var condPlace = AllocatePlace();
            var exitPlace = AllocatePlace();
            currentCase.Lines.Add($"call->place = {bodyPlace.ToString(CultureInfo.InvariantCulture)}; break;");

            var bodyCase = AddCase(bodyPlace);
            loopStack.Push(new LoopTargets(exitPlace, condPlace));
            LowerStatement(doStmt.Statement, hasFollowing: false, plan, formatter, ref bodyCase, condPlace);
            loopStack.Pop();
            TerminateBranch(bodyCase.Lines, condPlace);

            var condCase = AddCase(condPlace);
            var condExpr = LowerValueExpression(doStmt.Condition, plan, formatter, ref condCase);
            condCase.Lines.Add($"if ({condExpr}) {{ call->place = {bodyPlace.ToString(CultureInfo.InvariantCulture)}; break; }}");
            condCase.Lines.Add($"else {{ call->place = {exitPlace.ToString(CultureInfo.InvariantCulture)}; break; }}");

            currentCase = AddCase(exitPlace);
        }

        private void LowerForStatement(
            ForStatementSyntax forStmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            EmitForInitIntoCase(forStmt, plan, formatter, ref currentCase);
            var headPlace = AllocatePlace();
            var incrementPlace = AllocatePlace();
            var exitPlace = AllocatePlace();
            currentCase.Lines.Add($"call->place = {headPlace.ToString(CultureInfo.InvariantCulture)}; break;");

            var headCase = AddCase(headPlace);
            if (forStmt.Condition is not null)
            {
                var condExpr = LowerValueExpression(forStmt.Condition, plan, formatter, ref headCase);
                headCase.Lines.Add($"if (!({condExpr})) {{ call->place = {exitPlace.ToString(CultureInfo.InvariantCulture)}; break; }}");
            }
            loopStack.Push(new LoopTargets(exitPlace, incrementPlace));
            LowerStatement(forStmt.Statement, hasFollowing: false, plan, formatter, ref headCase, incrementPlace);
            loopStack.Pop();
            TerminateBranch(headCase.Lines, incrementPlace);

            var incCase = AddCase(incrementPlace);
            for (var i = 0; i < forStmt.Incrementors.Count; i++)
            {
                var incExpr = LowerValueExpression(forStmt.Incrementors[i], plan, formatter, ref incCase);
                incCase.Lines.Add(incExpr + ";");
            }
            incCase.Lines.Add($"call->place = {headPlace.ToString(CultureInfo.InvariantCulture)}; break;");

            currentCase = AddCase(exitPlace);
        }

        private void EmitForInitIntoCase(
            ForStatementSyntax forStmt,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            if (forStmt.Declaration is not null)
            {
                foreach (var v in forStmt.Declaration.Variables)
                {
                    if (plan.Model.GetDeclaredSymbol(v) is not ILocalSymbol sym)
                        continue;
                    var rhs = v.Initializer is not null
                        ? LowerValueExpression(v.Initializer.Value, plan, formatter, ref currentCase)
                        : "{}";
                    currentCase.Lines.Add($"{frameSymbolMap[sym]} = {rhs};");
                }
            }
            for (var i = 0; i < forStmt.Initializers.Count; i++)
            {
                var initExpr = LowerValueExpression(forStmt.Initializers[i], plan, formatter, ref currentCase);
                currentCase.Lines.Add(initExpr + ";");
            }
        }

        private string LowerValueExpression(
            ExpressionSyntax expression,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            if (!ContainsComponentCall(expression, plan.Model))
                return formatter.Format(expression);

            return expression switch
            {
                ParenthesizedExpressionSyntax p => $"({LowerValueExpression(p.Expression, plan, formatter, ref currentCase)})",
                InvocationExpressionSyntax inv => LowerInvocationValue(inv, plan, formatter, ref currentCase),
                BinaryExpressionSyntax bin => LowerBinaryValue(bin, plan, formatter, ref currentCase),
                ConditionalExpressionSyntax cond => LowerConditionalValue(cond, plan, formatter, ref currentCase),
                PrefixUnaryExpressionSyntax pre => formatter.FormatPrefixUnaryOperand(pre, LowerValueExpression(pre.Operand, plan, formatter, ref currentCase)),
                CastExpressionSyntax cast => formatter.FormatCastOperand(cast, LowerValueExpression(cast.Expression, plan, formatter, ref currentCase)),
                _ => formatter.Format(expression)
            };
        }

        private string LowerConditionalValue(
            ConditionalExpressionSyntax cond,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            var condExpr = LowerValueExpression(cond.Condition, plan, formatter, ref currentCase);
            var resType = plan.Model.GetTypeInfo(cond).Type is { } ct ? formatType(ct) : "int";
            var resField = AllocateTempField(resType);
            var truePlace = AllocatePlace();
            var falsePlace = AllocatePlace();
            var joinPlace = AllocatePlace();

            currentCase.Lines.Add($"if ({condExpr}) {{ call->place = {truePlace.ToString(CultureInfo.InvariantCulture)}; break; }}");
            currentCase.Lines.Add($"else {{ call->place = {falsePlace.ToString(CultureInfo.InvariantCulture)}; break; }}");

            var trueCase = AddCase(truePlace);
            var trueVal = LowerValueExpression(cond.WhenTrue, plan, formatter, ref trueCase);
            trueCase.Lines.Add($"call->{resField} = {trueVal};");
            trueCase.Lines.Add($"call->place = {joinPlace.ToString(CultureInfo.InvariantCulture)}; break;");

            var falseCase = AddCase(falsePlace);
            var falseVal = LowerValueExpression(cond.WhenFalse, plan, formatter, ref falseCase);
            falseCase.Lines.Add($"call->{resField} = {falseVal};");
            falseCase.Lines.Add($"call->place = {joinPlace.ToString(CultureInfo.InvariantCulture)}; break;");

            currentCase = AddCase(joinPlace);
            return $"call->{resField}";
        }

        private string LowerInvocationValue(
            InvocationExpressionSyntax inv,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            if (TryGetComponentCallee(inv, plan.Model, out var callee))
            {
                EmitPushAndResume(inv, callee, plan, formatter, ref currentCase);
                return GetReturnValueExpr(callee);
            }

            var loweredArgs = LowerArgumentList(inv.ArgumentList.Arguments, plan, formatter, ref currentCase);
            var name = plan.Model.GetSymbolInfo(inv).Symbol is IMethodSymbol ms
                ? (ms.ContainingType is not null ? $"{ms.ContainingType.Name}_{ms.Name}" : ms.Name)
                : formatter.Format(inv.Expression);
            return $"{name}({string.Join(", ", loweredArgs)})";
        }

        private string LowerBinaryValue(
            BinaryExpressionSyntax bin,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            var rightHasRec = ContainsComponentCall(bin.Right, plan.Model);
            if (rightHasRec && (bin.IsKind(SyntaxKind.LogicalAndExpression) || bin.IsKind(SyntaxKind.LogicalOrExpression)))
                return LowerShortCircuitBinary(bin, plan, formatter, ref currentCase);

            var leftText = LowerValueExpression(bin.Left, plan, formatter, ref currentCase);
            if (rightHasRec && NeedsPreservationAcrossCall(bin.Left, leftText))
            {
                var leftType = plan.Model.GetTypeInfo(bin.Left).Type is { } lt ? formatType(lt) : "int";
                var tempField = AllocateTempField(leftType);
                currentCase.Lines.Add($"call->{tempField} = {leftText};");
                leftText = $"call->{tempField}";
            }

            var rightText = LowerValueExpression(bin.Right, plan, formatter, ref currentCase);
            return formatter.FormatBinaryOperands(bin, leftText, rightText);
        }

        private string LowerShortCircuitBinary(
            BinaryExpressionSyntax bin,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            var isAnd = bin.IsKind(SyntaxKind.LogicalAndExpression);
            var leftText = LowerValueExpression(bin.Left, plan, formatter, ref currentCase);
            var resField = AllocateTempField("bool");
            var rhsPlace = AllocatePlace();
            var joinPlace = AllocatePlace();

            var shortCond = isAnd ? $"!({leftText})" : leftText;
            var shortVal = isAnd ? "false" : "true";
            currentCase.Lines.Add($"if ({shortCond}) {{ call->{resField} = {shortVal}; call->place = {joinPlace.ToString(CultureInfo.InvariantCulture)}; break; }}");
            currentCase.Lines.Add($"else {{ call->place = {rhsPlace.ToString(CultureInfo.InvariantCulture)}; break; }}");

            var rhsCase = AddCase(rhsPlace);
            var rightText = LowerValueExpression(bin.Right, plan, formatter, ref rhsCase);
            rhsCase.Lines.Add($"call->{resField} = ({rightText});");
            rhsCase.Lines.Add($"call->place = {joinPlace.ToString(CultureInfo.InvariantCulture)}; break;");

            currentCase = AddCase(joinPlace);
            return $"call->{resField}";
        }

        private List<string> LowerArgumentList(
            SeparatedSyntaxList<ArgumentSyntax> args,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            var lowered = new List<string>(args.Count);
            for (var i = 0; i < args.Count; i++)
            {
                var argExpr = LowerValueExpression(args[i].Expression, plan, formatter, ref currentCase);
                var laterHasRec = HasLaterComponentCall(args, i + 1, plan.Model);
                if (laterHasRec && NeedsPreservationAcrossCall(args[i].Expression, argExpr))
                {
                    var argType = plan.Model.GetTypeInfo(args[i].Expression).Type is { } at ? formatType(at) : "int";
                    var tempField = AllocateTempField(argType);
                    currentCase.Lines.Add($"call->{tempField} = {argExpr};");
                    argExpr = $"call->{tempField}";
                }
                lowered.Add(argExpr);
            }
            return lowered;
        }

        private void EmitPushAndResume(
            InvocationExpressionSyntax inv,
            IMethodSymbol callee,
            MarkedMethodPlan plan,
            ExprFormatter formatter,
            ref CaseArm currentCase)
        {
            var loweredArgs = LowerArgumentList(inv.ArgumentList.Arguments, plan, formatter, ref currentCase);
            var resumePlace = AllocatePlace();
            var nextVar = string.Create(CultureInfo.InvariantCulture, $"next_{nextCallId++}");
            var calleeEntry = entryPlaces[callee];
            var calleeFields = memberParamFields[callee];

            currentCase.Lines.Add($"{frameStructName} {nextVar} = {{}};");
            currentCase.Lines.Add($"{nextVar}.place = {calleeEntry.ToString(CultureInfo.InvariantCulture)};");
            for (var i = 0; i < calleeFields.Count && i < loweredArgs.Count; i++)
                currentCase.Lines.Add($"{nextVar}.{calleeFields[i]} = {loweredArgs[i]};");
            currentCase.Lines.Add($"call->place = {resumePlace.ToString(CultureInfo.InvariantCulture)};");
            EmitPushGuard(currentCase.Lines, nextVar);
            currentCase.Lines.Add("break;");

            currentCase = AddCase(resumePlace);
        }

        private void EmitPushGuard(List<string> lines, string frameVar)
        {
            var retText = returnStorageKind == ReturnStorageKind.Void ? "return;" : "return value;";
            var oomText = oomErrorCode.ToString(CultureInfo.InvariantCulture);
            lines.Add($"if (!csharp2cuda_push(calls, {frameVar}, memory, memory_length, memory_used, error, {oomText})) {retText}");
        }

        private static void EmitBranchDispatch(string condExpr, int truePlace, int? falsePlace, List<string> lines)
        {
            lines.Add($"if ({condExpr}) {{ call->place = {truePlace.ToString(CultureInfo.InvariantCulture)}; break; }}");
            if (falsePlace.HasValue)
                lines.Add($"else {{ call->place = {falsePlace.Value.ToString(CultureInfo.InvariantCulture)}; break; }}");
            else
                lines.Add("else { csharp2cuda_pop(calls); break; }");
        }

        private static void TerminateBranch(List<string> lines, int? targetPlace)
        {
            if (EndsWithControlTransfer(lines))
                return;
            if (targetPlace.HasValue)
                lines.Add($"call->place = {targetPlace.Value.ToString(CultureInfo.InvariantCulture)}; break;");
            else
                EmitPopAndBreak(lines, 0);
        }

        private static void EmitPopAndBreak(List<string> lines, int indent)
        {
            var pad = new string(' ', indent * 4);
            lines.Add($"{pad}csharp2cuda_pop(calls);");
            lines.Add($"{pad}break;");
        }

        private static bool EndsWithControlTransfer(List<string> lines) =>
            lines.Count > 0 &&
            (lines[^1].EndsWith("break;", StringComparison.Ordinal) ||
             lines[^1].EndsWith("goto c2c_next_step;", StringComparison.Ordinal));

        private static bool NeedsPreservationAcrossCall(ExpressionSyntax syntax, string loweredText) =>
            loweredText.StartsWith("value", StringComparison.Ordinal) ||
            syntax is not (LiteralExpressionSyntax or IdentifierNameSyntax);

        private bool HasLaterComponentCall(SeparatedSyntaxList<ArgumentSyntax> args, int fromIndex, SemanticModel model)
        {
            for (var i = fromIndex; i < args.Count; i++)
            {
                if (ContainsComponentCall(args[i].Expression, model))
                    return true;
            }
            return false;
        }

        private bool ContainsComponentCall(SyntaxNode node, SemanticModel model)
        {
            foreach (var inv in node.DescendantNodesAndSelf().OfType<InvocationExpressionSyntax>())
            {
                if (TryGetComponentCallee(inv, model, out _))
                    return true;
            }
            return false;
        }

        private bool TryGetComponentCallee(
            InvocationExpressionSyntax inv,
            SemanticModel model,
            [NotNullWhen(true)] out IMethodSymbol? callee)
        {
            if (model.GetSymbolInfo(inv).Symbol is IMethodSymbol sym && memberIndexMap.ContainsKey(sym))
            {
                callee = sym;
                return true;
            }
            callee = null;
            return false;
        }

        private string EmitFrameAndReturnStructs()
        {
            var sb = new StringBuilder();
            sb.Append("struct ").Append(frameStructName).Append(newLine);
            sb.Append('{').Append(newLine);
            sb.Append("    int place;").Append(newLine);
            for (var i = 0; i < frameFields.Count; i++)
                sb.Append("    ").Append(frameFields[i].CType).Append(' ').Append(frameFields[i].Name).Append(';').Append(newLine);
            sb.Append("};").Append(newLine);

            if (returnStorageKind == ReturnStorageKind.Heterogeneous)
            {
                sb.Append("struct ").Append(returnStructName).Append(newLine);
                sb.Append('{').Append(newLine);
                for (var i = 0; i < returnFields.Count; i++)
                    sb.Append("    ").Append(returnFields[i].CType).Append(' ').Append(returnFields[i].Name).Append(';').Append(newLine);
                sb.Append("};").Append(newLine);
            }
            return sb.ToString();
        }

        private string EmitSingleMethodBody(MarkedMethodPlan plan)
        {
            var sb = new StringBuilder();
            sb.Append("    ").Append(frameStructName).Append(" init_call = {};").Append(newLine);
            sb.Append("    init_call.place = 0;").Append(newLine);
            var paramFields = memberParamFields[plan.Symbol];
            for (var i = 0; i < plan.Parameters.Length; i++)
                sb.Append("    init_call.").Append(paramFields[i]).Append(" = ").Append(plan.Parameters[i].Name).Append(';').Append(newLine);
            EmitStateMachineLoop(sb);
            return sb.ToString();
        }

        private string EmitDispatcherDefinition()
        {
            var sb = new StringBuilder();
            sb.Append("__device__ ")
                .Append(dispatcherReturnType)
                .Append(' ')
                .Append(dispatcherName)
                .Append('(')
                .Append(frameStructName)
                .Append(" init_call, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error)")
                .Append(newLine);
            sb.Append('{').Append(newLine);
            EmitStateMachineLoop(sb);
            sb.Append('}').Append(newLine);
            return sb.ToString();
        }

        private void EmitStateMachineLoop(StringBuilder sb)
        {
            var isVoid = returnStorageKind == ReturnStorageKind.Void;
            var retText = isVoid ? "return;" : "return value;";
            sb.Append("    csharp2cuda_stack<").Append(frameStructName).Append("> calls_storage = {};").Append(newLine);
            sb.Append("    csharp2cuda_stack<").Append(frameStructName).Append(">* calls = &calls_storage;").Append(newLine);
            if (!isVoid)
                sb.Append("    ").Append(dispatcherReturnType).Append(" value = {};").Append(newLine);
            sb.Append("    if (!csharp2cuda_push(calls, init_call, memory, memory_length, memory_used, error, ")
                .Append(oomErrorCode.ToString(CultureInfo.InvariantCulture))
                .Append(")) ")
                .Append(retText)
                .Append(newLine);
            sb.Append("    while (calls->count > 0)").Append(newLine);
            sb.Append("    {").Append(newLine);
            sb.Append("        if (error != nullptr && error->code != 0) ").Append(retText).Append(newLine);
            sb.Append("        ").Append(frameStructName).Append("* call = csharp2cuda_top(calls);").Append(newLine);
            sb.Append("        switch (call->place)").Append(newLine);
            sb.Append("        {").Append(newLine);
            EmitCaseArms(sb);
            sb.Append("        }").Append(newLine);
            if (usesNextStepLabel)
                sb.Append("    c2c_next_step:;").Append(newLine);
            sb.Append("    }").Append(newLine);
            if (!isVoid)
                sb.Append("    return value;").Append(newLine);
        }

        private void EmitCaseArms(StringBuilder sb)
        {
            for (var i = 0; i < cases.Count; i++)
            {
                var arm = cases[i];
                sb.Append("            case ").Append(arm.Place.ToString(CultureInfo.InvariantCulture)).Append(':').Append(newLine);
                sb.Append("            {").Append(newLine);
                for (var j = 0; j < arm.Lines.Count; j++)
                    sb.Append("                ").Append(arm.Lines[j]).Append(newLine);
                sb.Append("            }").Append(newLine);
            }
        }
    }

    private static ExpressionSyntax UnwrapParens(ExpressionSyntax expr)
    {
        while (expr is ParenthesizedExpressionSyntax paren)
            expr = paren.Expression;
        return expr;
    }
}
