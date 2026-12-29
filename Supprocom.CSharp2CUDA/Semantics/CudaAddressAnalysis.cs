using System.Collections.Immutable;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.FlowAnalysis;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Compilation;

namespace Supprocom.CSharp2CUDA.Semantics;

/// <summary>
/// Follows addresses through the control flow of the module: every variable, buffer and temporary of a thread is an
/// object, everything else is <see cref="Elsewhere"/>, and each value carries the objects it may point to. A call is
/// followed into its body with the state at the call. A variable assigned directly forgets what it held before.
/// </summary>
internal sealed partial class CudaAddressAnalysis(CudaEmissionPlan plan, ImmutableArray<Diagnostic>.Builder diagnostics)
{
    // Global, shared and constant memory, and whatever the caller of the module passes in.
    private const int Elsewhere = 0;

    // A mark beside the targets of a value: what it points to must not be written through it.
    private const int ReadOnlyMemory = 1;

    // The mark of an inline array of which the struct value is not known.
    private const int UnknownArray = 2;

    // A mark representing a null pointer value.
    private const int NullPointer = 3;

    private const int FirstDynamicObject = 4;

    private static readonly Target Outside = new(Elsewhere, string.Empty, false);
    private static readonly Entry OutsideEntry = new(string.Empty, Outside);
    private static readonly EntrySet Nothing = EntrySet.Empty;
    private static readonly Entry ReadOnlyMark = new(string.Empty, new Target(ReadOnlyMemory, string.Empty, false));
    private static readonly EntrySet ReadOnlyOnly = EntrySet.Singleton(ReadOnlyMark);
    private static readonly Entry NullMark = new(string.Empty, new Target(NullPointer, string.Empty, false));
    private static readonly EntrySet NullOnly = EntrySet.Singleton(NullMark);
    private static readonly EntrySet Unknown = EntrySet.Singleton(OutsideEntry);
    private static readonly EntrySet UnknownReadOnly = EntrySet.FromSortedPair(OutsideEntry, ReadOnlyMark);
    private static readonly List<Operand> EmptyOperands = [];

    private readonly Dictionary<(object Key, ObjectKind Kind), int> objects = [];
    private readonly Dictionary<ISymbol, int> variableObjects = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ISymbol, int> instanceObjects = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ISymbol, int> returnedObjects = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ISymbol, int> functionObjects = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<SyntaxNode, int> bufferObjects = new(SyntaxNodeReferenceComparer.Instance);
    private readonly Dictionary<(IMethodSymbol, CaptureId), int> capturedValueObjects = [];
    private readonly Dictionary<(IMethodSymbol, CaptureId), int> capturedPlaceObjects = [];
    private readonly List<(object Key, ObjectKind Kind)> keys =
        [
            (string.Empty, ObjectKind.Elsewhere),
            (string.Empty, ObjectKind.ReadOnly),
            (string.Empty, ObjectKind.UnknownArray),
            (string.Empty, ObjectKind.NullPointer)
        ];
    private readonly List<EntrySet?> pointerSets = [];
    private readonly List<int> canonicalVariables = [];
    private readonly List<int> canonicalBuffers = [];
    private readonly List<int> canonicalTemporaries = [];
    private readonly List<int> canonicalOthers = [];
    private readonly List<ArrayPut> arrayPuts = [];
    private readonly Dictionary<IMethodSymbol, ControlFlowGraph> graphs = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IMethodSymbol, IBlockOperation?> structuredBodies = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<SyntaxNode, ControlFlowGraph> initializerGraphs = new(SyntaxNodeReferenceComparer.Instance);
    private readonly Dictionary<CallStateKey, CallResult> calls = [];
    private readonly HashSet<IMethodSymbol> entered = new(SymbolEqualityComparer.Default);
    private readonly HashSet<IMethodSymbol> running = new(SymbolEqualityComparer.Default);
    private readonly HashSet<Location> reported = [];
    private readonly List<Diagnostic> unfollowed = [];
    private readonly Dictionary<int, CudaLocalArrayUse> arrays = [];
    private readonly Dictionary<SyntaxNode, CudaLocalArrayUse> uses = new(SyntaxNodeReferenceComparer.Instance);
    private readonly Dictionary<INamedTypeSymbol, bool> explicitLayoutCache = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ITypeSymbol, bool> canHoldCache = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ITypeSymbol, bool> canHoldPointerOrArrayCache = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IMethodSymbol, bool> pureScalarCalleeCache = new(SymbolEqualityComparer.Default);

    /// <summary>What holds each array that a function makes, by the expression that makes it.</summary>
    public IReadOnlyDictionary<SyntaxNode, CudaLocalArrayUse> LocalArrays => uses;

    /// <summary>Diagnostics for bodies that had no control flow graph and could not be analyzed.</summary>
    public ImmutableArray<Diagnostic> UnfollowedDiagnostics => [.. unfollowed];

    private State state = new();
    private CudaFunctionPlan frame = null!;

    public void Analyze()
    {
        PrebuildGraphs();
        AnalyzeFunctions(true);
        AnalyzeFunctions(false);
    }

    private void PrebuildGraphs()
    {
        var functions = plan.Functions;
        if (functions.Length < 2)
            return;
        var work = new List<(CudaFunctionPlan Function, SyntaxNode Member)>(functions.Length);
        var seenMembers = new HashSet<SyntaxNode>(SyntaxNodeReferenceComparer.Instance);
        foreach (var function in functions)
        {
            if (function.IsExternal || function.HasAsmAttribute || function.Syntax.IsRecordConstructor)
                continue;
            if (IsPureScalarCallee(function))
                continue;
            if (GetStructuredBody(function) is not null)
                continue;
            if (FindEnclosingMember(function.Syntax.Node) is { } member && seenMembers.Add(member))
                work.Add((function, member));
        }
        if (work.Count < 2)
            return;
        var built = new (IMethodSymbol? Declared, ControlFlowGraph? Graph)[work.Count];
        Parallel.For(0, work.Count, index =>
            built[index] = BuildRootGraph(work[index].Function, work[index].Member));
        foreach (var (declared, root) in built)
        {
            if (root is null)
                continue;
            if (declared is not null)
                graphs[declared] = root;
            AddNestedGraphs(root);
        }
    }

    private void AnalyzeFunctions(bool globals)
    {
        foreach (var function in plan.Functions)
        {
            if (function.IsExternal || function.HasAsmAttribute ||
                (function.Kind == CudaFunctionKind.Global) != globals ||
                entered.Contains(function.Symbol))
            {
                continue;
            }
            if (IsPureScalarCallee(function))
            {
                entered.Add(function.Symbol);
                continue;
            }
            state = new State();
            var parameters = function.Symbol.Parameters;
            var parameterCount = parameters.Length;
            EntrySet[] arguments = parameterCount == 0 ? [] : new EntrySet[parameterCount];
            for (var index = 0; index < parameterCount; index++)
            {
                var parameter = parameters[index];
                arguments[index] = !moduleHasInlineArrays &&
                    parameter.RefKind == RefKind.None &&
                    IsNonAddressHoldingSpecialType(parameter.Type.SpecialType) &&
                    !plan.HasAttribute(parameter, CudaEmissionPlan.ReadOnlyAttributeName)
                    ? Nothing
                    : Unknown;
            }
            var instance = function.Symbol.IsStatic && !function.IsConstructor && !function.IsClosureFunction
                ? Nothing
                : Unknown;
            Run(function, instance, arguments);
        }
    }

    private static bool AllEmpty(IReadOnlyList<EntrySet> values)
    {
        for (var index = 0; index < values.Count; index++)
        {
            if (!values[index].IsEmpty)
                return false;
        }
        return true;
    }

    private EntrySet Run(
        CudaFunctionPlan function,
        EntrySet instance,
        IReadOnlyList<EntrySet> arguments)
    {
        var symbol = function.Symbol;
        // Recursion is refused before; the guard only keeps the analysis finite.
        if (running.Contains(symbol))
            return Unknown;
        if (instance.IsEmpty && AllEmpty(arguments) && IsPureScalarCallee(function))
        {
            entered.Add(symbol);
            return Nothing;
        }
        entered.Add(symbol);
        state.RemoveVariablesOf(this, symbol);
        var roots = BindCallArguments(symbol, instance, arguments);
        // A method sees only what it can reach from what it is given, so calls that agree there are followed once.
        // A local function or lambda also sees the variables that it captures, so it gets everything.
        var captures = symbol.MethodKind is MethodKind.LocalFunction or MethodKind.AnonymousFunction;
        return !captures && !moduleHasInlineArrays
            ? RunCanonical(function, roots)
            : RunDirect(function, roots, captures);
    }

    private List<int> BindCallArguments(
        IMethodSymbol symbol,
        EntrySet instance,
        IReadOnlyList<EntrySet> arguments)
    {
        var parameters = symbol.OriginalDefinition.Parameters;
        var instanceObj = InstanceObject(symbol.OriginalDefinition);
        var roots = new List<int>(parameters.Length + 3)
        {
            Elsewhere,
            ReadOnlyMemory,
            instanceObj
        };
        state.SetInPlace(instanceObj, instance);
        Wrote(instanceObj, string.Empty);
        for (var index = 0; index < parameters.Length && index < arguments.Count; index++)
        {
            var paramObj = Variable(parameters[index]);
            roots.Add(paramObj);
            Wrote(paramObj, string.Empty);
            // A ref parameter holds an address of the caller's; the mark belongs to what a by value parameter points to.
            var readOnly = parameters[index].RefKind == RefKind.None &&
                plan.HasAttribute(parameters[index], CudaEmissionPlan.ReadOnlyAttributeName);
            state.SetInPlace(paramObj, readOnly ? arguments[index].Add(ReadOnlyMark) : arguments[index]);
        }
        return roots;
    }

    private EntrySet RunCanonical(CudaFunctionPlan function, List<int> roots)
    {
        var caller = state;
        state = BuildCanonicalCallState(caller, roots, function.Symbol, out var seen, out var canonToCaller);
        var result = Follow(function);
        if (result.ArrayPuts.Length > 0)
            ReplayArrayPuts(result.ArrayPuts, canonToCaller);
        caller.RemoveAll(seen);
        JoinUnmappedState(caller, result.State, canonToCaller);
        state = caller;
        return MapEntrySet(result.Returned, canonToCaller);
    }

    private EntrySet RunDirect(CudaFunctionPlan function, List<int> roots, bool captures)
    {
        var seen = captures ? null : state.Reach(roots);
        var caller = seen is null ? null : state;
        if (seen is not null)
            state = caller!.ExtractOnly(seen);
        var since = replaced.Count;
        var result = Follow(function);
        if (result.ArrayPuts.Length > 0)
            ReplayArrayPuts(result.ArrayPuts, null);
        // What the call replaced (including against caller marks added since the cached call) is also replaced in
        // caller, result.State, and result.Returned.
        if (seen is null)
        {
            state = result.State.Clone();
        }
        else
        {
            caller!.RemoveAll(seen);
            caller.JoinInPlace(result.State);
            state = caller;
        }
        if (moduleHasInlineArrays && since < replaced.Count)
            state.ReplaceAllInPlace(this, since);
        return Current(result.Returned, since);
    }

    private CallResult Follow(CudaFunctionPlan function)
    {
        var symbol = function.Symbol;
        var key = state.CreateKey(FunctionObject(symbol));
        if (calls.TryGetValue(key, out var result))
        {
            ReplayCachedInlineArrayEffects(result);
            return result;
        }

        var since = replaced.Count;
        var writtenSince = writtenPlaces.Count;
        var memorySince = memoryWriteCount;
        var arrayPutsSince = arrayPuts.Count;
        var caller = frame;
        frame = function;
        running.Add(symbol);
        var exit = Body(function);
        running.Remove(symbol);
        frame = caller;
        var returned = exit.Get(ReturnedObject(symbol));
        exit.RemoveVariablesOf(this, symbol);
        FindPassedOut(symbol.OriginalDefinition, exit, returned);
        var puts = SliceDistinct(arrayPuts, arrayPutsSince);
        if (arrayPuts.Count > arrayPutsSince)
            arrayPuts.RemoveRange(arrayPutsSince, arrayPuts.Count - arrayPutsSince);
        result = new CallResult(
            exit,
            returned,
            moduleHasInlineArrays ? SliceDistinct(replaced, since) : [],
            moduleHasInlineArrays ? SliceDistinct(writtenPlaces, writtenSince) : [],
            moduleHasInlineArrays && memoryWriteCount > memorySince,
            puts);
        calls.Add(key, result);
        return result;
    }

    private State BuildCanonicalCallState(
        State caller,
        List<int> roots,
        IMethodSymbol symbol,
        out HashSet<int> seen,
        out Dictionary<int, int>? canonToCaller)
    {
        seen = new HashSet<int>(roots.Count * 2);
        var queue = new Queue<int>(roots.Count * 2);
        var rootSet = new HashSet<int>(roots.Count);
        Dictionary<int, int>? callerToCanon = null;
        canonToCaller = null;
        var nextVar = 0;
        var nextBuf = 0;
        var nextTemp = 0;
        var nextOther = 0;

        foreach (ref readonly var root in CollectionsMarshal.AsSpan(roots))
        {
            rootSet.Add(root);
            if (seen.Add(root))
                queue.Enqueue(root);
        }

        while (queue.TryDequeue(out var obj))
        {
            var entries = caller.Get(obj);
            if (entries.IsEmpty)
                continue;
            foreach (var item in entries)
            {
                var targetObj = item.To.Object;
                if (!seen.Add(targetObj))
                    continue;
                queue.Enqueue(targetObj);
                if (targetObj < FirstDynamicObject || rootSet.Contains(targetObj) || IsOwnedByCallee(targetObj, symbol))
                    continue;
                var canon = AllocateCanonical(
                    keys[targetObj].Kind,
                    ref nextVar,
                    ref nextBuf,
                    ref nextTemp,
                    ref nextOther);
                callerToCanon ??= [];
                canonToCaller ??= [];
                callerToCanon.Add(targetObj, canon);
                canonToCaller.Add(canon, targetObj);
            }
        }

        return BuildMappedState(caller, seen, callerToCanon);
    }

    private static State BuildMappedState(State caller, HashSet<int> seen, Dictionary<int, int>? callerToCanon)
    {
        var calleeState = new State(seen.Count);
        foreach (var obj in seen)
        {
            var entries = caller.Get(obj);
            if (entries.IsEmpty)
                continue;
            var mappedKey = callerToCanon is not null && callerToCanon.TryGetValue(obj, out var mapped)
                ? mapped
                : obj;
            calleeState.SetInPlace(mappedKey, MapEntrySet(entries, callerToCanon));
        }
        return calleeState;
    }

    private int AllocateCanonical(
        ObjectKind kind,
        ref int nextVar,
        ref int nextBuf,
        ref int nextTemp,
        ref int nextOther) => kind switch
        {
            ObjectKind.Variable or ObjectKind.CanonicalVariable =>
                GetCanonical(canonicalVariables, nextVar++, ObjectKind.CanonicalVariable),
            ObjectKind.Buffer or ObjectKind.CanonicalBuffer =>
                GetCanonical(canonicalBuffers, nextBuf++, ObjectKind.CanonicalBuffer),
            ObjectKind.Temporary or ObjectKind.CanonicalTemporary =>
                GetCanonical(canonicalTemporaries, nextTemp++, ObjectKind.CanonicalTemporary),
            _ => GetCanonical(canonicalOthers, nextOther++, ObjectKind.CanonicalOther)
        };

    private int GetCanonical(List<int> pool, int ordinal, ObjectKind kind)
    {
        while (pool.Count <= ordinal)
        {
            var index = keys.Count;
            keys.Add((string.Empty, kind));
            pool.Add(index);
        }
        return pool[ordinal];
    }

    private bool IsOwnedByCallee(int obj, IMethodSymbol symbol)
    {
        var (key, kind) = keys[obj];
        return kind switch
        {
            ObjectKind.Buffer => arrays.TryGetValue(obj, out var use) &&
                SymbolEqualityComparer.Default.Equals(use.Owner, symbol.OriginalDefinition),
            ObjectKind.Temporary => key switch
            {
                (IMethodSymbol owner, SyntaxNode _, OperationKind _) =>
                    SymbolEqualityComparer.Default.Equals(owner, symbol),
                (IMethodSymbol owner, SyntaxNode _) =>
                    SymbolEqualityComparer.Default.Equals(owner, symbol),
                _ => false
            },
            ObjectKind.Variable => SymbolEqualityComparer.Default.Equals(
                ((ISymbol)key).ContainingSymbol,
                symbol.OriginalDefinition),
            ObjectKind.Returned => SymbolEqualityComparer.Default.Equals((ISymbol)key, symbol),
            ObjectKind.Instance => SymbolEqualityComparer.Default.Equals((ISymbol)key, symbol.OriginalDefinition),
            ObjectKind.CapturedValue or ObjectKind.CapturedPlace => SymbolEqualityComparer.Default.Equals(
                (((IMethodSymbol, CaptureId))key).Item1,
                symbol),
            _ => false
        };
    }

    private static EntrySet MapEntrySet(EntrySet entries, Dictionary<int, int>? map)
    {
        if (map is null || entries.IsEmpty)
            return entries;
        if (entries.Count == 1)
        {
            var single = entries[0];
            return map.TryGetValue(single.To.Object, out var mapped) && mapped != single.To.Object
                ? EntrySet.Singleton(single with { To = single.To with { Object = mapped } })
                : entries;
        }
        List<Entry>? updated = null;
        for (var i = 0; i < entries.Count; i++)
        {
            var item = entries[i];
            if (map.TryGetValue(item.To.Object, out var mapped) && mapped != item.To.Object)
            {
                if (updated is null)
                {
                    updated = new List<Entry>(entries.Count);
                    for (var j = 0; j < i; j++)
                        updated.Add(entries[j]);
                }
                updated.Add(item with { To = item.To with { Object = mapped } });
            }
            else
            {
                updated?.Add(item);
            }
        }
        return updated is null ? entries : EntrySet.FromList(updated);
    }

    private static int UnmapObject(int obj, Dictionary<int, int>? canonToCaller) =>
        canonToCaller is not null && canonToCaller.TryGetValue(obj, out var original) ? original : obj;

    private static void JoinUnmappedState(State caller, State exit, Dictionary<int, int>? canonToCaller)
    {
        if (canonToCaller is null)
        {
            caller.JoinInPlace(exit);
            return;
        }
        foreach (var (key, value) in exit)
        {
            var unmappedKey = UnmapObject(key, canonToCaller);
            caller.JoinEntryInPlace(unmappedKey, MapEntrySet(value, canonToCaller));
        }
    }

    private void ReplayArrayPuts(ArrayPut[] puts, Dictionary<int, int>? canonToCaller)
    {
        foreach (var put in puts)
        {
            var dst = UnmapObject(put.Destination, canonToCaller);
            var target = UnmapObject(put.Target, canonToCaller);
            RecordArrayPut(dst, target, put.At, put.Moved);
        }
    }

    private bool IsPureScalarCallee(CudaFunctionPlan function)
    {
        var symbol = function.Symbol;
        if (pureScalarCalleeCache.TryGetValue(symbol, out var cached))
            return cached;
        var visiting = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        var hitCycle = false;
        return CheckPureScalarCallee(function, visiting, ref hitCycle);
    }

    private bool CheckPureScalarCallee(
        CudaFunctionPlan function,
        HashSet<IMethodSymbol> visiting,
        ref bool hitCycle)
    {
        var symbol = function.Symbol;
        if (pureScalarCalleeCache.TryGetValue(symbol, out var cached))
            return cached;
        if (!HasPureScalarSignature(function))
        {
            pureScalarCalleeCache[symbol] = false;
            return false;
        }
        if (!visiting.Add(symbol))
        {
            hitCycle = true;
            return false;
        }
        var localCycle = false;
        var result = CheckPureScalarBody(function, visiting, ref localCycle);
        visiting.Remove(symbol);
        if (localCycle)
            hitCycle = true;
        else
            pureScalarCalleeCache[symbol] = result;
        return result;
    }

    private bool CheckPureScalarBody(
        CudaFunctionPlan function,
        HashSet<IMethodSymbol> visiting,
        ref bool hitCycle)
    {
        if (FindEnclosingMember(function.Syntax.Node) is not { } member)
            return false;
        var root = ResolveRootOperation(function, member, function.Model);
        if (root is not (IMethodBodyOperation or IConstructorBodyOperation or IBlockOperation))
            return false;
        return IsPureScalarRawTree(root, function, visiting, ref hitCycle);
    }

    private bool HasPureScalarSignature(CudaFunctionPlan function)
    {
        var symbol = function.Symbol;
        if (function.IsExternal || function.HasAsmAttribute || !symbol.IsStatic ||
            function.IsClosureFunction || function.IsConstructor ||
            function.Syntax.IsRecordConstructor || function.Syntax.InitializedRecord is not null ||
            symbol.ReturnsByRef || symbol.ReturnsByRefReadonly ||
            CanHoldPointerOrArray(symbol.ReturnType) || HoldsInlineArray(symbol.ReturnType))
        {
            return false;
        }
        foreach (var parameter in symbol.Parameters)
        {
            if (parameter.RefKind != RefKind.None ||
                CanHoldPointerOrArray(parameter.Type) ||
                HoldsInlineArray(parameter.Type) ||
                plan.HasAttribute(parameter, CudaEmissionPlan.ReadOnlyAttributeName))
            {
                return false;
            }
        }
        return true;
    }

    private bool IsPureScalarRawTree(
        IOperation root,
        CudaFunctionPlan function,
        HashSet<IMethodSymbol> visiting,
        ref bool hitCycle)
    {
        var pending = new Stack<IOperation>();
        pending.Push(root);
        while (pending.TryPop(out var operation))
        {
            if (operation.Type is not null &&
                (CanHoldPointerOrArray(operation.Type) || HoldsInlineArray(operation.Type)))
            {
                return false;
            }
            if (!IsPureScalarRawOperationNode(operation, function, visiting, ref hitCycle))
                return false;
            foreach (var child in operation.ChildOperations)
                pending.Push(child);
        }
        return true;
    }

    private bool IsPureScalarRawOperationNode(
        IOperation operation,
        CudaFunctionPlan function,
        HashSet<IMethodSymbol> visiting,
        ref bool hitCycle) => operation switch
        {
            IMethodBodyOperation or IBlockOperation or IExpressionStatementOperation or
                IReturnOperation or IBranchOperation or ILabeledOperation or
                IVariableDeclarationGroupOperation or IVariableDeclarationOperation or
                IVariableInitializerOperation or IConditionalOperation or IForLoopOperation or
                IWhileLoopOperation or ISwitchOperation or ISwitchCaseOperation or
                ISingleValueCaseClauseOperation or IDefaultCaseClauseOperation or
                ILiteralOperation or IDefaultValueOperation or IDiscardOperation or
                IParenthesizedOperation or ISizeOfOperation or ISimpleAssignmentOperation => true,
            { Kind: OperationKind.Empty } => true,
            IVariableDeclaratorOperation declarator =>
                declarator.Symbol.RefKind == RefKind.None &&
                !CanHoldPointerOrArray(declarator.Symbol.Type) &&
                !HoldsInlineArray(declarator.Symbol.Type),
            ILocalReferenceOperation { Local.RefKind: RefKind.None } => true,
            IParameterReferenceOperation { Parameter.RefKind: RefKind.None } => true,
            IFieldReferenceOperation { Field: var field } => (!field.IsStatic || field.IsConst) && !IsElements(field),
            IPropertyReferenceOperation property =>
                property.Instance is not null && plan.TryGetProperty(property.Property, out _),
            IConversionOperation conversion =>
                conversion.OperatorMethod is null &&
                (!CudaEmissionPlan.IsTupleType(conversion.Operand.Type) || !HasImplicitCall(conversion, function.Model)),
            IBinaryOperation binary => binary.OperatorMethod is null,
            IUnaryOperation unary => unary.OperatorMethod is null,
            ICompoundAssignmentOperation compound => compound.OperatorMethod is null &&
                compound.InConversion.MethodSymbol is null &&
                compound.OutConversion.MethodSymbol is null,
            IIncrementOrDecrementOperation increment => increment.OperatorMethod is null,
            IArgumentOperation argument => argument.Parameter is null or { RefKind: RefKind.None },
            IInvocationOperation invocation => IsPureScalarInvocation(invocation, function, visiting, ref hitCycle),
            _ => false
        };

    private bool IsPureScalarInvocation(
        IInvocationOperation invocation,
        CudaFunctionPlan function,
        HashSet<IMethodSymbol> visiting,
        ref bool hitCycle)
    {
        if (invocation.Instance is not null)
            return false;
        var method = invocation.TargetMethod;
        if (method.ReturnsByRef || method.ReturnsByRefReadonly)
            return false;
        foreach (var argument in invocation.Arguments)
        {
            if (argument.Parameter is { RefKind: not RefKind.None })
                return false;
        }
        var resolved = plan.ResolveMethod(method, function);
        var call = plan.GetCallPlan(resolved);
        if (call is not null)
        {
            if (call.Kind is CudaCallKind.CompareTo or CudaCallKind.SizeOf)
                return true;
            if (call.Kind is not (CudaCallKind.PlannedFunction or CudaCallKind.Direct or
                CudaCallKind.Unroll or CudaCallKind.AnyOrder or
                CudaCallKind.FunctionsCall or CudaCallKind.FunctionsFloatFtz))
            {
                return false;
            }
            if (call.Kind == CudaCallKind.FunctionsCall &&
                (CudaFunctionsMetadata.IsMutatingAtomicTargetCall(call.Name) ||
                 CudaFunctionsMetadata.IsAtomicLoad(call.Name) ||
                 CudaFunctionsMetadata.IsReadOnlyLoad(call.Name)))
            {
                return false;
            }
        }
        if (plan.TryGetFunction(resolved, out var target) && !target.IsExternal && !target.HasAsmAttribute)
            return CheckPureScalarCallee(target, visiting, ref hitCycle);
        return !CanHold(invocation.Type);
    }

    private bool HasImplicitCall(IOperation operation, SemanticModel model)
    {
        using var enumerator = plan.GetCalledImplicitly(operation, model).GetEnumerator();
        return enumerator.MoveNext();
    }

    private static bool IsPureScalarSpecialType(SpecialType specialType) => specialType is
        SpecialType.System_Boolean or SpecialType.System_Char or SpecialType.System_SByte or
        SpecialType.System_Byte or SpecialType.System_Int16 or SpecialType.System_UInt16 or
        SpecialType.System_Int32 or SpecialType.System_UInt32 or SpecialType.System_Int64 or
        SpecialType.System_UInt64 or SpecialType.System_Single or SpecialType.System_Double or
        SpecialType.System_Decimal or SpecialType.System_Void;

    private bool CanHoldPointerOrArray(ITypeSymbol? type)
    {
        if (type is null)
            return true;
        if (IsPureScalarSpecialType(type.SpecialType))
            return false;
        if (type is INamedTypeSymbol { EnumUnderlyingType: not null })
            return false;
        if (type is not INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } ||
            type.IsRefLikeType || IsSpanType(type, out _))
        {
            return true;
        }
        if (canHoldPointerOrArrayCache.TryGetValue(type, out var cached))
            return cached;
        var seen = new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
        var hitCycle = false;
        var result = CanHoldPointerOrArrayUncached(type, seen, ref hitCycle);
        if (!hitCycle)
            canHoldPointerOrArrayCache[type] = result;
        return result;
    }

    private bool CanHoldPointerOrArrayUncached(ITypeSymbol? type, HashSet<ITypeSymbol> seen, ref bool hitCycle)
    {
        if (type is null)
            return true;
        if (IsPureScalarSpecialType(type.SpecialType))
            return false;
        if (type is INamedTypeSymbol { EnumUnderlyingType: not null })
            return false;
        if (type is not INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } structure ||
            structure.IsRefLikeType || IsSpanType(type, out _))
        {
            return true;
        }
        if (canHoldPointerOrArrayCache.TryGetValue(structure, out var cached))
            return cached;
        if (!seen.Add(structure))
        {
            hitCycle = true;
            return false;
        }
        foreach (var member in structure.GetMembers())
        {
            if (member is IFieldSymbol { IsStatic: false } field &&
                (IsElements(field) || CanHoldPointerOrArrayUncached(field.Type, seen, ref hitCycle)))
            {
                return true;
            }
        }
        return false;
    }

    private static T[] SliceDistinct<T>(List<T> source, int since)
    {
        var count = source.Count - since;
        if (count <= 0)
            return [];
        if (count == 1)
            return [source[since]];
        var seen = new HashSet<T>();
        var result = new List<T>(count);
        for (var index = since; index < source.Count; index++)
        {
            var item = source[index];
            if (seen.Add(item))
                result.Add(item);
        }
        return [.. result];
    }

    // The constructor that C# generates for a record keeps each parameter in the property of the same name before
    // the initializers run, and has no body. A declared constructor runs the initializers before its body.
    private State Body(CudaFunctionPlan function)
    {
        if (function.Syntax.IsRecordConstructor)
        {
            var instance = state.Get(InstanceObject(function.Symbol.OriginalDefinition));
            foreach (var parameter in function.Symbol.OriginalDefinition.Parameters)
                Store(Member(instance, parameter), state.Get(Variable(parameter)));
        }
        if (function.Syntax.InitializedRecord is { } record)
        {
            foreach (var (_, clause) in CudaFunctionSource.GetInstanceInitializers(record))
                state = GetInitializerGraph(function, clause) is { } initializer ? Solve(initializer) : Unfollowed(function);
        }
        if (function.Syntax.IsRecordConstructor)
            return state;
        if (GetStructuredBody(function) is { } block)
            return SolveStructured(block);
        return GetGraph(function) is { } graph ? Solve(graph) : Unfollowed(function);
    }

    // A body that is emitted and not followed could hide an address, so it has no translation.
    private State Unfollowed(CudaFunctionPlan function)
    {
        var location = function.Syntax.Node.GetLocation();
        if (reported.Add(location))
            unfollowed.Add(Diagnostic.Create(CudaDiagnostics.UnsupportedSyntax, location, function.Syntax.Node.Kind().ToString()));
        return state;
    }

    private ControlFlowGraph? GetInitializerGraph(CudaFunctionPlan function, EqualsValueClauseSyntax clause)
    {
        if (initializerGraphs.TryGetValue(clause, out var graph))
            return graph;
        IOperation? operation = null;
        if (plan.CompilationAnalysis is { } analysis && analysis.TryGetRootOperation(clause, out var prebound))
            operation = prebound;
        operation ??= function.Model.GetOperation(clause);
        graph = operation switch
        {
            IFieldInitializerOperation field => ControlFlowGraph.Create(field),
            IPropertyInitializerOperation property => ControlFlowGraph.Create(property),
            _ => null
        };
        if (graph is null)
            return null;
        initializerGraphs.Add(clause, graph);
        AddNestedGraphs(graph);
        return graph;
    }

    private static int FindMinBackEdgeTarget(ImmutableArray<BasicBlock> blocks)
    {
        var minTarget = int.MaxValue;
        for (var index = 0; index < blocks.Length; index++)
        {
            var block = blocks[index];
            if (block.FallThroughSuccessor?.Destination is { } fall &&
                fall.Ordinal <= index &&
                fall.Ordinal < minTarget)
            {
                minTarget = fall.Ordinal;
            }
            if (block.ConditionalSuccessor?.Destination is { } cond &&
                cond.Ordinal <= index &&
                cond.Ordinal < minTarget)
            {
                minTarget = cond.Ordinal;
            }
        }
        return minTarget;
    }

    private State Solve(ControlFlowGraph graph)
    {
        var blocks = graph.Blocks;
        var exitOrdinal = blocks.Length - 1;
        var minBackEdgeTarget = FindMinBackEdgeTarget(blocks);
        var entries = new State?[blocks.Length];
        entries[0] = state;
        var pending = new BlockWorklist(blocks.Length);
        while (pending.TryPopMin(out var ordinal))
        {
            var block = blocks[ordinal];
            var isEmpty = block.Operations.Length == 0 && block.BranchValue is null;
            if (isEmpty && ordinal == exitOrdinal &&
                block.FallThroughSuccessor?.Destination is null &&
                block.ConditionalSuccessor?.Destination is null)
            {
                continue;
            }
            var canTakeEntry = ordinal < minBackEdgeTarget && ordinal != exitOrdinal;
            if (isEmpty)
            {
                var borrowed = entries[ordinal]!;
                if (canTakeEntry)
                    entries[ordinal] = null;
                state = borrowed;
                FlowSuccessors(block, borrowed, entries, ref pending, canTakeEntry);
                continue;
            }
            if (canTakeEntry)
            {
                state = entries[ordinal]!;
                entries[ordinal] = null;
            }
            else
            {
                state = entries[ordinal]!.Clone();
            }
            foreach (var operation in block.Operations)
                Evaluate(operation);
            if (block.BranchValue is { } branch)
            {
                if (block.FallThroughSuccessor?.Semantics == ControlFlowBranchSemantics.Return)
                    Return(branch);
                else
                    Evaluate(branch);
            }
            FlowSuccessors(block, state, entries, ref pending, true);
        }
        return entries[^1] ?? state;
    }

    private static void FlowSuccessors(
        BasicBlock block,
        State outgoing,
        State?[] entries,
        ref BlockWorklist pending,
        bool canMove)
    {
        var fall = block.FallThroughSuccessor?.Destination;
        var cond = block.ConditionalSuccessor?.Destination;
        if (fall is null)
        {
            if (cond is not null)
                Flow(cond, outgoing, entries, ref pending, canMove);
            return;
        }
        if (cond is null || fall.Ordinal == cond.Ordinal)
        {
            Flow(fall, outgoing, entries, ref pending, canMove);
            return;
        }
        Flow(fall, outgoing, entries, ref pending, false);
        Flow(cond, outgoing, entries, ref pending, canMove);
    }

    private static void Flow(
        BasicBlock destination,
        State outgoing,
        State?[] entries,
        ref BlockWorklist pending,
        bool canMove)
    {
        var ordinal = destination.Ordinal;
        var known = entries[ordinal];
        if (known is null)
        {
            entries[ordinal] = canMove ? outgoing : outgoing.Clone();
            pending.Add(ordinal);
        }
        else if (known.JoinInPlace(outgoing))
        {
            pending.Add(ordinal);
        }
    }

    private void Return(IOperation value)
    {
        var byReference = frame.Symbol.ReturnsByRef || frame.Symbol.ReturnsByRefReadonly;
        var result = byReference ? Address(value) : Evaluate(value);
        var returned = ReturnedObject(frame.Symbol);
        Put(returned, state.Get(returned).Union(result));
    }

    private IBlockOperation? GetStructuredBody(CudaFunctionPlan function)
    {
        if (moduleHasInlineArrays ||
            function.IsExternal ||
            function.HasAsmAttribute ||
            function.IsConstructor ||
            function.IsClosureFunction ||
            function.Syntax.IsRecordConstructor ||
            function.Syntax.InitializedRecord is not null)
        {
            return null;
        }
        var symbol = function.Symbol.OriginalDefinition;
        if (structuredBodies.TryGetValue(symbol, out var cached))
            return cached;
        var features = function.Syntax.GetFeatures(function.Model);
        if (features.HasClosureOrDelegate || features.HasUserGoto)
        {
            structuredBodies[symbol] = null;
            return null;
        }
        var body = ResolveStructuredBody(function);
        var supported = body is not null && CanSolveStructured(body) ? body : null;
        structuredBodies[symbol] = supported;
        return supported;
    }

    private IBlockOperation? ResolveStructuredBody(CudaFunctionPlan function)
    {
        if (FindEnclosingMember(function.Syntax.Node) is not { } member ||
            !ReferenceEquals(member, function.Syntax.Node))
        {
            return null;
        }
        return ResolveRootOperation(function, member, function.Model) switch
        {
            IMethodBodyOperation methodBody => methodBody.BlockBody ?? methodBody.ExpressionBody,
            IBlockOperation block => block,
            _ => null
        };
    }

    private bool CanSolveStructured(IBlockOperation body)
    {
        var pending = new Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)>();
        pending.Push((body, 0, 0));
        while (pending.TryPop(out var item))
        {
            var (operation, loopDepth, switchDepth) = item;
            if (!IsSupportedStructuredNode(operation, loopDepth, switchDepth))
                return false;
            var nextLoopDepth = operation is IForLoopOperation or IWhileLoopOperation ? loopDepth + 1 : loopDepth;
            var nextSwitchDepth = operation is ISwitchOperation ? switchDepth + 1 : switchDepth;
            foreach (var child in operation.ChildOperations)
                pending.Push((child, nextLoopDepth, nextSwitchDepth));
        }
        return true;
    }

    private bool IsSupportedStructuredNode(IOperation operation, int loopDepth, int switchDepth) => operation switch
    {
        IBlockOperation or IExpressionStatementOperation or
            IVariableDeclarationGroupOperation or IVariableDeclaratorOperation or
            IVariableInitializerOperation or IForLoopOperation or
            ISwitchOperation or ISwitchCaseOperation or
            ISingleValueCaseClauseOperation or IDefaultCaseClauseOperation or
            ILiteralOperation or IDefaultValueOperation or IDiscardOperation or
            ISizeOfOperation or IParenthesizedOperation or
            ILocalReferenceOperation or IParameterReferenceOperation or
            IFieldReferenceOperation or IPropertyReferenceOperation or
            IAddressOfOperation or IDeclarationExpressionOperation or
            ISimpleAssignmentOperation or IInvocationOperation or
            ITupleOperation or ITupleBinaryOperation => true,
        { Kind: OperationKind.Empty } => true,
        IVariableDeclarationOperation declaration => declaration.Initializer is null,
        IReturnOperation returnOp => returnOp.Kind == OperationKind.Return,
        IBranchOperation branch => branch.BranchKind switch
        {
            BranchKind.Break => loopDepth > 0 || switchDepth > 0,
            BranchKind.Continue => loopDepth > 0,
            _ => false
        },
        IConditionalOperation conditional => conditional.Type is null || conditional.WhenFalse is not null,
        IWhileLoopOperation whileLoop => !whileLoop.ConditionIsUntil && whileLoop.IgnoredCondition is null,
        IInstanceReferenceOperation instance => instance.ReferenceKind == InstanceReferenceKind.ContainingTypeInstance,
        IArrayElementReferenceOperation element => element.Indices is not [IRangeOperation],
        IImplicitIndexerReferenceOperation indexer => indexer.Argument is not IRangeOperation,
        IConversionOperation conversion => !conversion.IsTryCast && !IsNullableType(conversion.Type),
        IBinaryOperation binary => IsSupportedStructuredBinary(binary),
        IUnaryOperation unary => !unary.IsLifted && !IsNullableType(unary.Type),
        ICompoundAssignmentOperation compound =>
            !compound.IsLifted && !IsNullableType(compound.Type) &&
            WithSetter(UnwrapParentheses(compound.Target)) is null,
        IIncrementOrDecrementOperation increment =>
            !increment.IsLifted && !IsNullableType(increment.Type) &&
            WithSetter(UnwrapParentheses(increment.Target)) is null,
        IArgumentOperation argument => argument.ArgumentKind is ArgumentKind.Explicit or ArgumentKind.DefaultValue,
        IObjectCreationOperation creation => creation.Initializer is null,
        IArrayInitializerOperation => loopDepth == 0,
        { Kind: OperationKind.None } =>
            IsDereference(operation, out _) || loopDepth == 0 && IsStackAllocation(operation),
        _ => false
    };

    private static bool IsSupportedStructuredBinary(IBinaryOperation binary) =>
        !binary.IsLifted &&
        !IsNullableType(binary.Type) &&
        (binary.OperatorKind is not (BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.ConditionalOr) ||
            binary.OperatorMethod is null && binary.Type is { SpecialType: SpecialType.System_Boolean });

    private static bool IsNullableType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { OriginalDefinition.SpecialType: SpecialType.System_Nullable_T };

    private State SolveStructured(IBlockOperation body)
    {
        StructuredFlow flow = default;
        if (ExecuteStatements(body.Operations, ref flow))
            JoinStateMove(ref flow.ExitState, state);
        return flow.ExitState ?? state;
    }

    private bool ExecuteStatements(ImmutableArray<IOperation> operations, ref StructuredFlow flow)
    {
        foreach (var operation in operations)
        {
            if (!ExecuteStatement(operation, ref flow))
                return false;
        }
        return true;
    }

    private bool ExecuteStatement(IOperation operation, ref StructuredFlow flow)
    {
        switch (operation)
        {
            case IBlockOperation block:
                return ExecuteStatements(block.Operations, ref flow);
            case IExpressionStatementOperation expressionStatement:
                Evaluate(expressionStatement.Operation);
                return true;
            case { Kind: OperationKind.Empty }:
                return true;
            case IVariableDeclarationGroupOperation group:
                foreach (var declaration in group.Declarations)
                    ExecuteVariableDeclaration(declaration);
                return true;
            case IVariableDeclarationOperation declaration:
                ExecuteVariableDeclaration(declaration);
                return true;
            case IReturnOperation returnOperation:
                ExecuteReturn(returnOperation, ref flow);
                return false;
            case IBranchOperation branch:
                ExecuteBranch(branch, ref flow);
                return false;
            case IConditionalOperation conditional:
                return ExecuteConditional(conditional, ref flow);
            case IForLoopOperation forLoop:
                return ExecuteForLoop(forLoop, ref flow);
            case IWhileLoopOperation whileLoop:
                return ExecuteWhileLoop(whileLoop, ref flow);
            case ISwitchOperation switchOperation:
                return ExecuteSwitch(switchOperation, ref flow);
            default:
                Evaluate(operation);
                return true;
        }
    }

    private void ExecuteVariableDeclaration(IVariableDeclarationOperation declaration)
    {
        foreach (var declarator in declaration.Declarators)
        {
            if (declarator.Initializer is not { Value: var initValue })
                continue;
            var local = declarator.Symbol;
            if (local.RefKind != RefKind.None)
            {
                var bound = Address(initValue);
                Put(Variable(local), bound);
                continue;
            }
            if (!moduleHasInlineArrays && IsNonAddressHoldingSpecialType(local.Type.SpecialType))
            {
                var scalarValue = Evaluate(initValue);
                if (!scalarValue.IsEmpty && arrays.Count > 0)
                    Store(PointerTo(Variable(local)), scalarValue, local.Type);
                continue;
            }
            var value = Evaluate(initValue);
            Put(Variable(local), value);
        }
    }

    private void ExecuteReturn(IReturnOperation returnOperation, ref StructuredFlow flow)
    {
        if (returnOperation.ReturnedValue is { } returned)
            Return(returned);
        JoinStateMove(ref flow.ExitState, state);
    }

    private void ExecuteBranch(IBranchOperation branch, ref StructuredFlow flow)
    {
        if (branch.BranchKind == BranchKind.Break)
            JoinStateMove(ref flow.BreakState, state);
        else
            JoinStateMove(ref flow.ContinueState, state);
    }

    private bool ExecuteConditional(IConditionalOperation conditional, ref StructuredFlow flow)
    {
        Evaluate(conditional.Condition);
        if (IsAlwaysTrueCondition(conditional.Condition))
            return ExecuteStatement(conditional.WhenTrue, ref flow);
        if (IsAlwaysFalseCondition(conditional.Condition))
            return conditional.WhenFalse is null || ExecuteStatement(conditional.WhenFalse, ref flow);
        if (conditional.WhenFalse is null && conditional.WhenTrue is IReturnOperation { ReturnedValue: null })
        {
            JoinState(ref flow.ExitState, state);
            return true;
        }

        var falseState = state.Clone();
        var trueFallsThrough = ExecuteStatement(conditional.WhenTrue, ref flow);
        var trueState = trueFallsThrough ? state : null;
        state = falseState;
        var falseFallsThrough = conditional.WhenFalse is null || ExecuteStatement(conditional.WhenFalse, ref flow);
        if (trueState is not null && falseFallsThrough)
        {
            state.JoinInPlace(trueState);
            return true;
        }
        if (trueState is not null)
        {
            state = trueState;
            return true;
        }
        return falseFallsThrough;
    }

    private bool ExecuteForLoop(IForLoopOperation loop, ref StructuredFlow flow)
    {
        if (!loop.Before.IsDefaultOrEmpty && !ExecuteStatements(loop.Before, ref flow))
            return false;
        return ExecuteTopTestedLoop(loop.Condition, loop.Body, loop.AtLoopBottom, ref flow);
    }

    private bool ExecuteWhileLoop(IWhileLoopOperation loop, ref StructuredFlow flow) => loop.ConditionIsTop
        ? ExecuteTopTestedLoop(loop.Condition, loop.Body, [], ref flow)
        : ExecuteDoWhileLoop(loop, ref flow);

    private bool ExecuteTopTestedLoop(
        IOperation? condition,
        IOperation body,
        ImmutableArray<IOperation> atLoopBottom,
        ref StructuredFlow flow)
    {
        if (IsAlwaysFalseCondition(condition))
        {
            Evaluate(condition);
            return true;
        }
        var alwaysTrue = IsAlwaysTrueCondition(condition);
        var savedBreak = flow.BreakState;
        var savedContinue = flow.ContinueState;
        flow.BreakState = null;
        flow.ContinueState = null;
        var headerState = state;
        State? condFalseState = null;

        while (true)
        {
            state = headerState.Clone();
            if (condition is not null)
                Evaluate(condition);
            if (!alwaysTrue)
                JoinState(ref condFalseState, state);

            flow.ContinueState = null;
            if (ExecuteStatement(body, ref flow))
                JoinStateMove(ref flow.ContinueState, state);

            var changed = false;
            if (flow.ContinueState is { } continueState)
            {
                state = continueState;
                flow.ContinueState = null;
                if (atLoopBottom.IsDefaultOrEmpty || ExecuteStatements(atLoopBottom, ref flow))
                    changed = headerState.JoinInPlace(state);
            }
            if (!changed)
                break;
        }

        return FinishLoop(condFalseState, flow.BreakState, ref flow, savedBreak, savedContinue);
    }

    private bool ExecuteDoWhileLoop(IWhileLoopOperation loop, ref StructuredFlow flow)
    {
        var condition = loop.Condition;
        var alwaysTrue = IsAlwaysTrueCondition(condition);
        var alwaysFalse = IsAlwaysFalseCondition(condition);
        var savedBreak = flow.BreakState;
        var savedContinue = flow.ContinueState;
        flow.BreakState = null;
        flow.ContinueState = null;
        var headerState = state;
        State? condFalseState = null;

        while (true)
        {
            state = headerState.Clone();
            flow.ContinueState = null;
            if (ExecuteStatement(loop.Body, ref flow))
                JoinStateMove(ref flow.ContinueState, state);

            var changed = false;
            if (flow.ContinueState is { } continueState)
            {
                state = continueState;
                flow.ContinueState = null;
                if (condition is not null)
                    Evaluate(condition);
                if (!alwaysTrue)
                    JoinState(ref condFalseState, state);
                if (!alwaysFalse)
                    changed = headerState.JoinInPlace(state);
            }
            if (!changed)
                break;
        }

        return FinishLoop(condFalseState, flow.BreakState, ref flow, savedBreak, savedContinue);
    }

    private bool FinishLoop(
        State? condFalseState,
        State? breakState,
        ref StructuredFlow flow,
        State? savedBreak,
        State? savedContinue)
    {
        flow.BreakState = savedBreak;
        flow.ContinueState = savedContinue;
        if (condFalseState is not null && breakState is not null)
        {
            condFalseState.JoinInPlace(breakState);
            state = condFalseState;
            return true;
        }
        if (condFalseState is not null)
        {
            state = condFalseState;
            return true;
        }
        if (breakState is not null)
        {
            state = breakState;
            return true;
        }
        return false;
    }

    private bool ExecuteSwitch(ISwitchOperation switchOperation, ref StructuredFlow flow)
    {
        Evaluate(switchOperation.Value);
        var entryState = state;
        var savedBreak = flow.BreakState;
        flow.BreakState = null;
        var hasDefault = false;
        foreach (var section in switchOperation.Cases)
        {
            if (!hasDefault && HasDefaultClause(section))
                hasDefault = true;
            state = entryState.Clone();
            if (ExecuteStatements(section.Body, ref flow))
                JoinStateMove(ref flow.BreakState, state);
        }
        if (!hasDefault)
            JoinStateMove(ref flow.BreakState, entryState);
        var switchExit = flow.BreakState;
        flow.BreakState = savedBreak;
        if (switchExit is null)
            return false;
        state = switchExit;
        return true;
    }

    private static bool HasDefaultClause(ISwitchCaseOperation section)
    {
        foreach (var clause in section.Clauses)
        {
            if (clause is IDefaultCaseClauseOperation)
                return true;
        }
        return false;
    }

    private static void JoinState(ref State? target, State source)
    {
        if (target is null)
            target = source.Clone();
        else
            target.JoinInPlace(source);
    }

    private static void JoinStateMove(ref State? target, State source)
    {
        if (target is null)
            target = source;
        else
            target.JoinInPlace(source);
    }

    private static bool IsAlwaysTrueCondition(IOperation? condition) =>
        condition is null || condition.ConstantValue is { HasValue: true, Value: true };

    private static bool IsAlwaysFalseCondition(IOperation? condition) =>
        condition is { ConstantValue: { HasValue: true, Value: false } };

    private static bool CanMutateState(IOperation operation) => operation switch
    {
        ILiteralOperation or IDefaultValueOperation or IDiscardOperation or ISizeOfOperation or
            ILocalReferenceOperation or IParameterReferenceOperation or IInstanceReferenceOperation => false,
        IParenthesizedOperation parenthesized => CanMutateState(parenthesized.Operand),
        IUnaryOperation { OperatorMethod: null } unary => CanMutateState(unary.Operand),
        IConversionOperation { OperatorMethod: null } conversion =>
            CudaEmissionPlan.IsTupleType(conversion.Operand.Type) || CanMutateState(conversion.Operand),
        IBinaryOperation { OperatorMethod: null } binary =>
            CanMutateState(binary.LeftOperand) || CanMutateState(binary.RightOperand),
        IAddressOfOperation address => CanAddressMutateState(address.Reference),
        IFieldReferenceOperation field => field.Instance is not null && CanAddressMutateState(field.Instance),
        IArrayElementReferenceOperation element =>
            element.Indices is [IRangeOperation] || AnyChildCanMutateState(element),
        IConditionalOperation { IsRef: false, WhenFalse: { } whenFalse } conditional =>
            CanMutateState(conditional.Condition) ||
            CanMutateState(conditional.WhenTrue) ||
            CanMutateState(whenFalse),
        { Kind: OperationKind.None } when IsDereference(operation, out _) => AnyChildCanMutateState(operation),
        _ => true
    };

    private static bool CanAddressMutateState(IOperation operation) => operation switch
    {
        ILocalReferenceOperation or IParameterReferenceOperation or IInstanceReferenceOperation => false,
        IParenthesizedOperation parenthesized => CanAddressMutateState(parenthesized.Operand),
        IConversionOperation { Conversion.IsIdentity: true } conversion => CanAddressMutateState(conversion.Operand),
        IFieldReferenceOperation field => field.Instance is not null && CanAddressMutateState(field.Instance),
        IArrayElementReferenceOperation element =>
            element.Indices is [IRangeOperation] || AnyChildCanMutateState(element),
        { Kind: OperationKind.None } when IsDereference(operation, out _) => AnyChildCanMutateState(operation),
        _ => true
    };

    private static bool AnyChildCanMutateState(IOperation operation)
    {
        foreach (var child in operation.ChildOperations)
        {
            if (CanMutateState(child))
                return true;
        }
        return false;
    }

    private ControlFlowGraph? GetGraph(CudaFunctionPlan function)
    {
        var symbol = function.Symbol.OriginalDefinition;
        if (graphs.TryGetValue(symbol, out var graph))
            return graph;
        if (FindEnclosingMember(function.Syntax.Node) is not { } member)
            return null;
        var (declared, root) = BuildRootGraph(function, member);
        if (root is null)
            return null;
        if (declared is not null)
            graphs[declared] = root;
        AddNestedGraphs(root);
        return graphs.GetValueOrDefault(symbol);
    }

    private static SyntaxNode? FindEnclosingMember(SyntaxNode start)
    {
        // Local functions and lambdas are parts of the graph of the member that declares them.
        for (var node = start; node is not null; node = node.Parent)
        {
            if (node is BaseMethodDeclarationSyntax or AccessorDeclarationSyntax or BasePropertyDeclarationSyntax)
                return node;
        }
        return null;
    }

    private IOperation? ResolveRootOperation(CudaFunctionPlan function, SyntaxNode member, SemanticModel model)
    {
        IOperation? operation = null;
        if (ReferenceEquals(member, function.Syntax.Node))
            operation = function.Syntax.GetRootMemberOperation(model);
        if (operation is null && plan.CompilationAnalysis is { } analysis)
        {
            if (analysis.TryGetRootOperation(member, out var prebound))
            {
                operation = prebound;
            }
            else if (member is PropertyDeclarationSyntax { ExpressionBody: { } propArrow } &&
                analysis.TryGetRootOperation(propArrow, out var propOp))
            {
                operation = propOp;
            }
            else if (member is IndexerDeclarationSyntax { ExpressionBody: { } indexerArrow } &&
                analysis.TryGetRootOperation(indexerArrow, out var indexerOp))
            {
                operation = indexerOp;
            }
        }
        if (operation is null && !ReferenceEquals(member, function.Syntax.Node))
            operation = function.Syntax.GetRootMemberOperation(model);
        operation ??= model.GetOperation(member) ??
            (member switch
            {
                PropertyDeclarationSyntax { ExpressionBody: { } arrow } => model.GetOperation(arrow),
                IndexerDeclarationSyntax { ExpressionBody: { } arrow } => model.GetOperation(arrow),
                _ => null
            });
        while (operation?.Parent is { } parent)
            operation = parent;
        return operation;
    }

    private (IMethodSymbol? Declared, ControlFlowGraph? Graph) BuildRootGraph(
        CudaFunctionPlan function,
        SyntaxNode member)
    {
        var operation = ResolveRootOperation(function, member, function.Model);
        var root = operation switch
        {
            IMethodBodyOperation body => ControlFlowGraph.Create(body),
            IConstructorBodyOperation body => ControlFlowGraph.Create(body),
            IBlockOperation body => ControlFlowGraph.Create(body),
            _ => null
        };
        if (root is null)
            return (null, null);
        var declared = ReferenceEquals(member, function.Syntax.Node)
            ? function.Symbol.OriginalDefinition
            : function.Model.GetDeclaredSymbol(member) switch
            {
                IMethodSymbol method => method,
                IPropertySymbol { GetMethod: { } getter } => getter,
                _ => null
            };
        return (declared, root);
    }

    private void AddNestedGraphs(ControlFlowGraph graph)
    {
        foreach (var local in graph.LocalFunctions)
        {
            var nested = graph.GetLocalFunctionControlFlowGraph(local);
            graphs[local] = nested;
            AddNestedGraphs(nested);
        }
        foreach (var block in graph.Blocks)
        {
            foreach (var operation in block.Operations)
                AddAnonymousFunctionGraphs(graph, operation);
            if (block.BranchValue is { } branch)
                AddAnonymousFunctionGraphs(graph, branch);
        }
    }

    private void AddAnonymousFunctionGraphs(ControlFlowGraph graph, IOperation operation)
    {
        if (operation is IFlowAnonymousFunctionOperation lambda)
        {
            var nested = graph.GetAnonymousFunctionControlFlowGraph(lambda);
            graphs[lambda.Symbol] = nested;
            AddNestedGraphs(nested);
        }
        foreach (var child in operation.ChildOperations)
            AddAnonymousFunctionGraphs(graph, child);
    }

    private int Get(object key, ObjectKind kind)
    {
        ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(objects, (key, kind), out var exists);
        if (!exists)
        {
            slot = keys.Count;
            keys.Add((key, kind));
        }
        return slot;
    }

    private int GetSymbolObject(Dictionary<ISymbol, int> map, ISymbol symbol, ObjectKind kind)
    {
        ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(map, symbol, out var exists);
        if (!exists)
        {
            slot = keys.Count;
            keys.Add((symbol, kind));
        }
        return slot;
    }

    private int Variable(ISymbol symbol) => GetSymbolObject(variableObjects, symbol, ObjectKind.Variable);

    private int InstanceObject(ISymbol symbol) => GetSymbolObject(instanceObjects, symbol, ObjectKind.Instance);

    private int ReturnedObject(IMethodSymbol symbol) => GetSymbolObject(returnedObjects, symbol, ObjectKind.Returned);

    private int FunctionObject(IMethodSymbol symbol) => GetSymbolObject(functionObjects, symbol, ObjectKind.Function);

    private int BufferObject(SyntaxNode syntax)
    {
        ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(bufferObjects, syntax, out var exists);
        if (!exists)
        {
            slot = keys.Count;
            keys.Add((syntax, ObjectKind.Buffer));
        }
        return slot;
    }

    private int CapturedValueObject(IMethodSymbol method, CaptureId id)
    {
        var key = (method, id);
        ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(capturedValueObjects, key, out var exists);
        if (!exists)
        {
            slot = keys.Count;
            keys.Add((key, ObjectKind.CapturedValue));
        }
        return slot;
    }

    private int CapturedPlaceObject(IMethodSymbol method, CaptureId id)
    {
        var key = (method, id);
        ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(capturedPlaceObjects, key, out var exists);
        if (!exists)
        {
            slot = keys.Count;
            keys.Add((key, ObjectKind.CapturedPlace));
        }
        return slot;
    }

    private static bool IsVariableKind(ObjectKind kind) =>
        kind is ObjectKind.Variable or ObjectKind.CanonicalVariable;

    private bool IsVariableOf(int index, IMethodSymbol method)
    {
        var (key, kind) = keys[index];
        return kind switch
        {
            ObjectKind.Variable => SymbolEqualityComparer.Default.Equals(
                ((ISymbol)key).ContainingSymbol,
                method.OriginalDefinition),
            ObjectKind.Returned => SymbolEqualityComparer.Default.Equals((ISymbol)key, method),
            ObjectKind.CapturedValue or ObjectKind.CapturedPlace => SymbolEqualityComparer.Default.Equals(
                (((IMethodSymbol, CaptureId))key).Item1,
                method),
            _ => false
        };
    }

    private void Put(int index, EntrySet value)
    {
        state.SetInPlace(index, value);
        if (value.IsEmpty || arrays.Count == 0)
            return;
        foreach (var item in value)
        {
            if (!item.To.Distance)
                RecordArrayPut(index, item.To.Object, item.At, item.To.Moved);
        }
    }

    private void RecordArrayPut(int destination, int target, string at, bool moved)
    {
        if (arrays.TryGetValue(target, out var array))
        {
            Holds(destination, at, array);
            if (moved)
            {
                var dstKind = keys[destination].Kind;
                if (dstKind == ObjectKind.Variable)
                    array.Moved.Add((ISymbol)keys[destination].Key);
                else if (dstKind == ObjectKind.CanonicalVariable)
                    arrayPuts.Add(new ArrayPut(destination, target, at, true));
            }
            return;
        }
        if (keys[target].Kind == ObjectKind.CanonicalBuffer &&
            keys[destination].Kind is ObjectKind.Elsewhere or ObjectKind.Buffer or ObjectKind.CanonicalBuffer or
                ObjectKind.Variable or ObjectKind.CanonicalVariable)
        {
            arrayPuts.Add(new ArrayPut(destination, target, at, moved));
        }
    }

    // Temporaries and captured values end with their expression, and an instance is the address of a receiver.
    private void Holds(int index, string at, CudaLocalArrayUse array)
    {
        var (key, kind) = keys[index];
        if (kind is ObjectKind.Elsewhere or ObjectKind.Buffer or ObjectKind.CanonicalBuffer)
        {
            array.Uncounted = true;
            return;
        }
        if (kind != ObjectKind.Variable ||
            !SymbolEqualityComparer.Default.Equals(((ISymbol)key).ContainingSymbol, array.Owner))
        {
            return;
        }
        var variable = (ISymbol)key;
        var counted = at.Length == 0 && variable switch
        {
            ILocalSymbol local => local.RefKind != RefKind.None || IsReference(local.Type),
            IParameterSymbol parameter => parameter.RefKind == RefKind.None && IsReference(parameter.Type),
            _ => false
        };
        if (counted)
            array.Holders.Add(variable);
        else
            array.Uncounted = true;
    }

    // What still holds an array of a function after its end: the variables of others, memory from elsewhere and the
    // returned value, and whatever the arrays they reach hold in turn. An array of the function that only its own
    // arrays hold ends with them.
    private void FindPassedOut(IMethodSymbol function, State exit, EntrySet returned)
    {
        if (arrays.Count == 0)
            return;
        var pending = new Stack<Entry>();
        exit.PushPassedOutRoots(keys, pending);
        foreach (var item in returned)
            pending.Push(item);
        var seen = new HashSet<int>();
        while (pending.TryPop(out var item))
        {
            if (!seen.Add(item.To.Object))
                continue;
            if (arrays.TryGetValue(item.To.Object, out var array) &&
                SymbolEqualityComparer.Default.Equals(array.Owner, function))
            {
                array.PassedOut = true;
            }
            if (keys[item.To.Object].Kind is not (ObjectKind.Buffer or ObjectKind.CanonicalBuffer or
                ObjectKind.Temporary or ObjectKind.CanonicalTemporary))
            {
                continue;
            }
            foreach (var held in exit.Get(item.To.Object))
                pending.Push(held);
        }
    }

    private EntrySet PointerTo(int index)
    {
        while (pointerSets.Count <= index)
            pointerSets.Add(null);
        return pointerSets[index] ??= EntrySet.Singleton(new Entry(string.Empty, new Target(index, string.Empty, true)));
    }

    // Every object that a value can point to, wherever in the value the address is.
    private static EntrySet Spread(EntrySet value)
    {
        if (value.IsEmpty)
            return Nothing;
        if (value.Count == 1)
        {
            var single = value[0];
            if (single.At.Length == 0 && single.To.Path.Length == 0 && !single.To.Exact)
                return value;
            return EntrySet.Singleton(new Entry(string.Empty, single.To with { Path = string.Empty, Exact = false }));
        }
        var items = new List<Entry>(value.Count);
        foreach (var item in value)
            items.Add(new Entry(string.Empty, item.To with { Path = string.Empty, Exact = false }));
        return EntrySet.FromList(items);
    }

    private static bool Starts(string path, string prefix) =>
        prefix.Length == 0 ||
        path.StartsWith(prefix, StringComparison.Ordinal) && (path.Length == prefix.Length || path[prefix.Length] == '.');

    private EntrySet Load(EntrySet address)
    {
        if (address.IsEmpty)
            return Nothing;
        if (ReferenceEquals(address, UnknownReadOnly) ||
            address.Count == 2 && address[0] == OutsideEntry && address[1] == ReadOnlyMark)
        {
            var held = state.Get(Elsewhere);
            return held.IsEmpty ? UnknownReadOnly : held.Add(OutsideEntry).Add(ReadOnlyMark);
        }
        if (address.Count == 1)
        {
            var target = address[0].To;
            if (target.Object == Elsewhere)
            {
                var held = state.Get(Elsewhere);
                return held.IsEmpty ? Unknown : held.Add(OutsideEntry);
            }
            if (target.Object == ReadOnlyMemory)
            {
                var held = state.Get(ReadOnlyMemory);
                return held.IsEmpty ? ReadOnlyOnly : held.Add(ReadOnlyMark);
            }
            if (target.Path.Length == 0)
                return state.Get(target.Object);
        }
        return LoadGeneral(address);
    }

    private EntrySet LoadGeneral(EntrySet address)
    {
        var result = new List<Entry>();
        foreach (var (_, target) in address)
        {
            if (target.Object == ReadOnlyMemory)
                result.Add(ReadOnlyMark);
            if (target.Object == Elsewhere)
                result.Add(OutsideEntry);
            foreach (var item in state.Get(target.Object))
            {
                if (target.Object == Elsewhere)
                    result.Add(item);
                else if (Starts(item.At, target.Path))
                    result.Add(item with { At = item.At[target.Path.Length..] });
                else if (Starts(target.Path, item.At))
                    result.Add(item with { At = string.Empty });
            }
        }
        return EntrySet.FromList(result);
    }

    private void Store(EntrySet address, EntrySet value, ITypeSymbol? type = null)
    {
        if (address.IsEmpty)
            return;
        var invalidate = moduleHasInlineArrays && ShouldInvalidateMarks(address, type);
        if (address.Count == 1)
        {
            var single = address[0].To;
            if (!IsMark(single.Object) && single.Object != Elsewhere &&
                single.Exact && single.Path.Length == 0 && IsVariableKind(keys[single.Object].Kind))
            {
                Put(single.Object, value);
                if (invalidate)
                    Wrote(single.Object, string.Empty);
                return;
            }
        }
        foreach (var (_, target) in address)
        {
            if (IsMark(target.Object))
                continue;
            var held = state.Get(target.Object);
            if (target.Object == Elsewhere)
            {
                Put(Elsewhere, UnionWithoutGlobalMarks(held, value));
                continue;
            }
            // Only one variable can be meant, so what it held is gone.
            if (address.Count == 1 && target.Exact && IsVariableKind(keys[target.Object].Kind))
                held = RemoveStartingAt(held, target.Path);
            Put(target.Object, UnionWithPrefix(held, value, target.Path));
            // A plain element write into a non-struct inline array keeps the arrays where they are.
            if (invalidate)
                Wrote(target.Object, target.Path);
        }
    }

    private static EntrySet UnionWithoutGlobalMarks(EntrySet held, EntrySet value)
    {
        if (value.IsEmpty)
            return held;
        List<Entry>? added = null;
        foreach (var item in value)
        {
            if (item.To.Object is Elsewhere or ReadOnlyMemory or NullPointer)
                continue;
            if (held.Contains(item))
                continue;
            added ??= [];
            added.Add(item);
        }
        if (added is null)
            return held;
        if (held.IsEmpty)
            return EntrySet.FromList(added);
        var merged = new List<Entry>(held.Count + added.Count);
        foreach (var item in held)
            merged.Add(item);
        merged.AddRange(added);
        return EntrySet.FromList(merged);
    }

    private static EntrySet RemoveStartingAt(EntrySet held, string prefix)
    {
        if (held.IsEmpty || prefix.Length == 0)
            return Nothing;
        List<Entry>? kept = null;
        for (var i = 0; i < held.Count; i++)
        {
            var item = held[i];
            if (Starts(item.At, prefix))
            {
                if (kept is null)
                {
                    kept = new List<Entry>(held.Count - 1);
                    for (var j = 0; j < i; j++)
                        kept.Add(held[j]);
                }
            }
            else
            {
                kept?.Add(item);
            }
        }
        return kept is null ? held : EntrySet.FromList(kept);
    }

    private static EntrySet UnionWithPrefix(EntrySet held, EntrySet value, string prefix)
    {
        if (value.IsEmpty)
            return held;
        if (prefix.Length == 0)
            return held.IsEmpty ? value : held.Union(value);
        List<Entry>? added = null;
        foreach (var item in value)
        {
            var prefixed = item with { At = prefix + item.At };
            if (held.Contains(prefixed))
                continue;
            added ??= [];
            added.Add(prefixed);
        }
        if (added is null)
            return held;
        if (held.IsEmpty)
            return EntrySet.FromList(added);
        var merged = new List<Entry>(held.Count + added.Count);
        foreach (var item in held)
            merged.Add(item);
        merged.AddRange(added);
        return EntrySet.FromList(merged);
    }

    private EntrySet Temporary(IOperation operation, EntrySet value)
    {
        var index = Get((frame.Symbol, operation.Syntax, operation.Kind), ObjectKind.Temporary);
        Put(index, state.Get(index).Union(value));
        return PointerTo(index);
    }

    private EntrySet Buffer(IOperation operation)
    {
        var index = NewArray(operation);
        var held = state.Get(index);
        foreach (var child in operation.ChildOperations)
            held = held.Union(Spread(Evaluate(child)));
        Put(index, held);
        return EntrySet.Singleton(new Entry(string.Empty, new Target(index, string.Empty, false)));
    }

    // A copy of a part of an array holds what the elements hold, not the array they come from.
    private EntrySet Copy(IOperation operation, EntrySet source)
    {
        var index = NewArray(operation);
        Put(index, state.Get(index).Union(Spread(Load(source))));
        return EntrySet.Singleton(new Entry(string.Empty, new Target(index, string.Empty, false)));
    }

    private int NewArray(IOperation operation)
    {
        var index = BufferObject(operation.Syntax);
        if (arrays.ContainsKey(index))
            return index;
        var use = new CudaLocalArrayUse(frame.Symbol.OriginalDefinition)
        {
            ElementType = ElementTypeOf(operation.Type),
            ReusesMemory = !IsStackAllocation(operation) && operation.Type is INamedTypeSymbol
        };
        arrays.Add(index, use);
        uses[operation.Syntax] = use;
        return index;
    }

    private ITypeSymbol? ElementTypeOf(ITypeSymbol? type) => plan.GetElementType(type);

    private bool IsElements(IFieldSymbol field) =>
        field.IsFixedSizeBuffer ||
        moduleHasInlineArrays && plan.TryGetField(field, out var member) && member.InlineArrayLength > 0;

    private static IOperation? FirstChildOrNull(IOperation operation)
    {
        foreach (var child in operation.ChildOperations)
            return child;
        return null;
    }

    private static IOperation FirstChild(IOperation operation) => FirstChildOrNull(operation)!;

    private static bool IsDereference(IOperation operation, out IOperation pointer)
    {
        pointer = FirstChildOrNull(operation)!;
        return operation.Kind == OperationKind.None &&
            pointer?.Type is IPointerTypeSymbol type &&
            SymbolEqualityComparer.Default.Equals(type.PointedAtType, operation.Type);
    }

    private static bool IsStackAllocation(IOperation operation) =>
        operation.Kind == OperationKind.None &&
        operation.Syntax is StackAllocArrayCreationExpressionSyntax or ImplicitStackAllocArrayCreationExpressionSyntax;

    private bool HasExplicitLayout(INamedTypeSymbol type)
    {
        if (explicitLayoutCache.TryGetValue(type, out var cached))
            return cached;
        var explicitLayout = false;
        foreach (var attribute in type.GetAttributes())
        {
            if (!string.Equals(attribute.AttributeClass?.Name, "StructLayoutAttribute", StringComparison.Ordinal))
                continue;
            foreach (var argument in attribute.ConstructorArguments)
            {
                if (argument.Value is (int)LayoutKind.Explicit or (short)LayoutKind.Explicit)
                {
                    explicitLayout = true;
                    break;
                }
            }
            if (explicitLayout)
                break;
        }
        explicitLayoutCache[type] = explicitLayout;
        return explicitLayout;
    }

    private EntrySet Member(EntrySet address, ISymbol member)
    {
        if (address.IsEmpty)
            return Nothing;
        // Members of an explicit layout share bytes.
        var shared = HasExplicitLayout(member.ContainingType);
        var name = (member as IFieldSymbol)?.CorrespondingTupleField?.Name ?? member.Name;
        if (address.Count == 1)
        {
            var single = address[0];
            var target = MemberTarget(single.To, shared, name);
            return single.At.Length == 0 && target == single.To
                ? address
                : EntrySet.Singleton(new Entry(string.Empty, target));
        }
        var items = new List<Entry>(address.Count);
        foreach (var item in address)
            items.Add(new Entry(string.Empty, MemberTarget(item.To, shared, name)));
        return EntrySet.FromList(items);
    }

    private Target MemberTarget(Target current, bool shared, string name) =>
        !IsOwn(current.Object)
            ? current
            : shared || !current.Exact
                ? current with { Path = string.Empty, Exact = false }
                : current with { Path = current.Path + "." + name };

    /// <summary>The address of a place; a value that is no place is held in a temporary.</summary>
    private EntrySet Address(IOperation operation)
    {
        switch (operation)
        {
            case ILocalReferenceOperation { Local: var local }:
                return local.RefKind != RefKind.None
                    ? state.Get(Variable(local))
                    : PointerTo(Variable(local));
            case IParameterReferenceOperation { Parameter: var parameter }:
                return parameter.RefKind != RefKind.None
                    ? state.Get(Variable(parameter))
                    : PointerTo(Variable(parameter));
            case IInstanceReferenceOperation:
                return state.Get(InstanceObject(InstanceOwner()));
            case IFieldReferenceOperation { Field.IsStatic: true }:
                return Unknown;
            case IFieldReferenceOperation { Instance: { } instance, Field: var field }:
                return Member(Address(instance), field);
            case IPropertyReferenceOperation property:
                return PropertyAddress(property);
            case IArrayElementReferenceOperation or IImplicitIndexerReferenceOperation or IInlineArrayAccessOperation:
                return ElementAddress(operation);
            case IFlowCaptureReferenceOperation capture:
                var place = state.Get(CapturedPlaceObject(frame.Symbol, capture.Id));
                return place.IsEmpty
                    ? PointerTo(CapturedValueObject(frame.Symbol, capture.Id))
                    : place;
            case IConversionOperation { Conversion.IsIdentity: true } conversion:
                return Address(conversion.Operand);
            case IParenthesizedOperation parenthesized:
                return Address(parenthesized.Operand);
            case IDeclarationExpressionOperation declaration:
                return Address(declaration.Expression);
            case IConditionalOperation { IsRef: true, WhenFalse: { } whenFalse } conditional:
                return AddressConditional(conditional, whenFalse);
            case IInvocationOperation invocation
                when invocation.TargetMethod.ReturnsByRef || invocation.TargetMethod.ReturnsByRefReadonly:
                return Invoke(invocation);
            case ISimpleAssignmentOperation assignment:
                Evaluate(assignment);
                return Address(assignment.Target);
        }

        return OtherAddress(operation);
    }

    private EntrySet ElementAddress(IOperation operation)
    {
        var whole = operation switch
        {
            IArrayElementReferenceOperation element => Evaluate(element.ArrayReference),
            IImplicitIndexerReferenceOperation indexer => Evaluate(indexer.Instance),
            _ => Address(((IInlineArrayAccessOperation)operation).Instance)
        };
        var skippedFirst = false;
        foreach (var child in operation.ChildOperations)
        {
            if (!skippedFirst)
            {
                skippedFirst = true;
                continue;
            }
            Evaluate(child);
        }
        return Spread(whole);
    }

    // A pointer indirection or element, which has no public operation type, and what only wraps a place.
    private EntrySet OtherAddress(IOperation operation)
    {
        if (operation.Kind != OperationKind.None || IsStackAllocation(operation))
            return Temporary(operation, Evaluate(operation));
        if (IsDereference(operation, out var pointer))
        {
            var address = Evaluate(pointer);
            var hasIndex = false;
            var skippedFirst = false;
            foreach (var child in operation.ChildOperations)
            {
                if (!skippedFirst)
                {
                    skippedFirst = true;
                    continue;
                }
                hasIndex = true;
                Evaluate(child);
            }
            return hasIndex ? Outward(Spread(address)) : address;
        }
        return operation.ChildOperations.Count == 1
            ? Address(FirstChild(operation))
            : Temporary(operation, Evaluate(operation));
    }

    private ISymbol InstanceOwner()
    {
        ISymbol owner = frame.Symbol.OriginalDefinition;
        while (owner is IMethodSymbol { MethodKind: MethodKind.LocalFunction or MethodKind.AnonymousFunction })
            owner = owner.ContainingSymbol;
        return owner;
    }

    private EntrySet PropertyAddress(IPropertyReferenceOperation reference)
    {
        var property = reference.Property;
        if (plan.TryGetProperty(property, out _))
            return reference.Instance is { } instance ? Member(Address(instance), property) : Unknown;

        var getter = property.GetMethod;
        var value = Accessor(reference, getter, null);
        return getter is { ReturnsByRef: true } or { ReturnsByRefReadonly: true }
            ? value
            : Temporary(reference, value);
    }

    private void ApplyCurrentMarks(List<Operand> operands, List<int>? after)
    {
        if (after is null)
            return;
        for (var index = 0; index < operands.Count; index++)
            operands[index] = operands[index] with { Value = Current(operands[index].Value, after[index]) };
    }

    // A property or indexer with a body is called; one without, such as a span's indexer, reaches what it is given.
    private EntrySet Accessor(
        IPropertyReferenceOperation reference,
        IMethodSymbol? accessor,
        EntrySet? assigned)
    {
        var operandCount = reference.Arguments.Length + (reference.Instance is null ? 0 : 1);
        var operands = operandCount == 0 ? EmptyOperands : new List<Operand>(operandCount);
        var after = moduleHasInlineArrays && operandCount > 0 ? new List<int>(operandCount) : null;
        if (reference.Instance is { } instance)
        {
            operands.Add(InstanceOperand(instance));
            after?.Add(replaced.Count);
        }
        foreach (var argument in reference.Arguments)
        {
            operands.Add(ArgumentOperand(argument));
            after?.Add(replaced.Count);
        }
        ApplyCurrentMarks(operands, after);
        if (accessor is not null && TryGetBody(accessor, out var target))
        {
            var firstArg = reference.Instance is null ? 0 : 1;
            var argCount = operands.Count - firstArg + (assigned is null ? 0 : 1);
            var arguments = new List<EntrySet>(argCount);
            for (var index = firstArg; index < operands.Count; index++)
                arguments.Add(operands[index].Value);
            if (assigned is not null)
                arguments.Add(assigned);
            return Run(target, reference.Instance is null ? Nothing : operands[0].Value, arguments);
        }
        var byReference = accessor is { ReturnsByRef: true } or { ReturnsByRefReadonly: true };
        return External(operands, reference.Type, byReference);
    }

    private bool TryGetBody(IMethodSymbol method, out CudaFunctionPlan target) =>
        plan.TryGetFunction(plan.ResolveMethod(method, frame), out target!) && !target.IsExternal && !target.HasAsmAttribute;

    // A span and its enumerator are passed by what they hold, any other struct by its address.
    private Operand InstanceOperand(IOperation instance) =>
        instance.Type is { IsValueType: true, IsRefLikeType: false }
            ? new Operand(Address(instance), instance.Type, true)
            : new Operand(Evaluate(instance), instance.Type, false);

    private Operand ArgumentOperand(IArgumentOperation argument) =>
        argument.Parameter is { RefKind: not RefKind.None }
            ? new Operand(Address(argument.Value), argument.Value.Type, true)
            : new Operand(Evaluate(argument.Value), argument.Value.Type, false);

    // What a method without source, such as AsSpan or a volatile store, can give back or write.
    private EntrySet External(List<Operand> operands, ITypeSymbol? result, bool byReference)
    {
        if (HasWritableExternalDestination(operands))
            WriteExternalDestinations(operands);

        if (!byReference && !CanHold(result))
            return Nothing;
        var returned = Nothing;
        for (var index = 0; index < operands.Count; index++)
        {
            returned = returned.Union(byReference || !operands[index].IsAddress || IsReference(result)
                ? operands[index].Value
                : Load(operands[index].Value));
        }
        return returned.IsEmpty ? Unknown : Spread(returned);
    }

    private bool HasWritableExternalDestination(List<Operand> operands)
    {
        for (var index = 0; index < operands.Count; index++)
        {
            var operand = operands[index];
            if (operand.IsAddress || IsReference(operand.Type))
                return true;
        }
        return false;
    }

    private void WriteExternalDestinations(List<Operand> operands)
    {
        var values = new EntrySet[operands.Count];
        for (var index = 0; index < operands.Count; index++)
        {
            var operand = operands[index];
            values[index] = CanHold(Content(operand))
                ? operand.Value.Union(Load(operand.Value))
                : operand.IsAddress ? Nothing : operand.Value;
        }
        for (var index = 0; index < operands.Count; index++)
        {
            var destination = operands[index];
            if (!destination.IsAddress && !IsReference(destination.Type))
                continue;
            var contentType = Content(destination);
            var canHold = CanHold(contentType);
            if (!canHold && !HoldsInlineArray(contentType))
                continue;
            WroteStruct(destination.Value, contentType);
            WroteTargets(destination.Value, contentType);
            if (!canHold)
                continue;
            var writtenValues = Nothing;
            for (var source = 0; source < operands.Count; source++)
            {
                if (source != index)
                    writtenValues = writtenValues.Union(values[source]);
            }
            if (!writtenValues.IsEmpty)
                Store(destination.Value, Spread(writtenValues), contentType);
        }
    }

    private bool IsSpanType(ITypeSymbol? type, out bool readOnly)
    {
        if (type is INamedTypeSymbol { IsRefLikeType: true, Arity: 1, SpecialType: SpecialType.None })
            return plan.IsSpanType(type, out readOnly);
        readOnly = false;
        return false;
    }

    private bool IsReference(ITypeSymbol? type) =>
        type is IPointerTypeSymbol or IArrayTypeSymbol || IsSpanType(type, out _);

    private ITypeSymbol? Content(Operand operand) => operand.Type switch
    {
        IPointerTypeSymbol pointer => pointer.PointedAtType,
        IArrayTypeSymbol array => array.ElementType,
        INamedTypeSymbol named when IsSpanType(named, out _) => named.TypeArguments[0],
        var type => type
    };

    // False for the types that cannot carry an address.
    private bool CanHold(ITypeSymbol? type)
    {
        if (type is null)
            return true;
        if (IsNonAddressHoldingSpecialType(type.SpecialType))
            return false;
        if (type is INamedTypeSymbol { EnumUnderlyingType: not null })
            return false;
        if (type is not INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } ||
            IsSpanType(type, out _))
        {
            return true;
        }
        if (canHoldCache.TryGetValue(type, out var cached))
            return cached;
        var seen = new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
        var hitCycle = false;
        var result = CanHoldUncached(type, seen, ref hitCycle);
        if (!hitCycle)
            canHoldCache[type] = result;
        return result;
    }

    private static bool IsNonAddressHoldingSpecialType(SpecialType specialType) => specialType is
        SpecialType.System_Boolean or SpecialType.System_Char or SpecialType.System_SByte or
        SpecialType.System_Byte or SpecialType.System_Int16 or SpecialType.System_UInt16 or
        SpecialType.System_Int32 or SpecialType.System_UInt32 or SpecialType.System_Single or
        SpecialType.System_Double or SpecialType.System_Decimal or SpecialType.System_Void;

    private bool CanHoldUncached(ITypeSymbol? type, HashSet<ITypeSymbol> seen, ref bool hitCycle)
    {
        if (type is null)
            return true;
        if (IsNonAddressHoldingSpecialType(type.SpecialType))
            return false;
        if (type is INamedTypeSymbol { EnumUnderlyingType: not null })
            return false;
        if (type is not INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } structure ||
            IsSpanType(type, out _))
        {
            return true;
        }
        if (canHoldCache.TryGetValue(structure, out var cached))
            return cached;
        if (!seen.Add(structure))
        {
            hitCycle = true;
            return false;
        }
        foreach (var member in structure.GetMembers())
        {
            if (member is IFieldSymbol { IsStatic: false } field &&
                CanHoldUncached(
                    IsElements(field) && field.Type is IPointerTypeSymbol elements ? elements.PointedAtType : field.Type,
                    seen,
                    ref hitCycle))
            {
                return true;
            }
        }
        return false;
    }

    // What a read-only span gives is marked, a number drops the mark, and a writable span must not have it.
    private EntrySet Evaluate(IOperation? operation)
    {
        if (operation is IExpressionStatementOperation statement)
            operation = statement.Operation;
        if (operation is null)
            return NullOnly;
        if (operation is ILiteralOperation or IFlowAnonymousFunctionOperation)
            return Nothing;
        if (!moduleHasInlineArrays)
        {
            if (operation is ILocalReferenceOperation { Local: { RefKind: RefKind.None } local } &&
                IsNonAddressHoldingSpecialType(local.Type.SpecialType))
            {
                return Nothing;
            }
            if (operation is IParameterReferenceOperation { Parameter: { RefKind: RefKind.None } parameter } &&
                IsNonAddressHoldingSpecialType(parameter.Type.SpecialType))
            {
                return Nothing;
            }
        }
        var value = Read(operation);
        if (operation.Type is not { } type)
            return value;
        if (IsNonAddressHoldingSpecialType(type.SpecialType))
            return value.IsEmpty ? value : value.RemoveReadOnlyMark();
        if (IsSpanType(type, out var readOnly))
        {
            if (readOnly)
                return value.Add(ReadOnlyMark);
            CheckWrite(value, operation.Syntax);
            return value;
        }

        return !value.IsEmpty && value.ContainsReadOnlyMark() && !CanHold(type) ? value.RemoveReadOnlyMark() : value;
    }

    private EntrySet ReadLocal(ILocalSymbol local)
    {
        if (local.RefKind != RefKind.None)
            return Load(state.Get(Variable(local)));
        if (!moduleHasInlineArrays && IsNonAddressHoldingSpecialType(local.Type.SpecialType))
            return Nothing;
        return state.Get(Variable(local));
    }

    private EntrySet ReadParameter(IParameterSymbol parameter)
    {
        if (parameter.RefKind != RefKind.None)
            return Load(state.Get(Variable(parameter)));
        if (!moduleHasInlineArrays && IsNonAddressHoldingSpecialType(parameter.Type.SpecialType))
            return Nothing;
        return state.Get(Variable(parameter));
    }

    private EntrySet ReadInvocation(IInvocationOperation invocation)
    {
        var returned = Invoke(invocation);
        return invocation.TargetMethod.ReturnsByRef || invocation.TargetMethod.ReturnsByRefReadonly
            ? Load(returned)
            : returned;
    }

    private EntrySet Read(IOperation? operation)
    {
        switch (operation)
        {
            case null:
            case IDefaultValueOperation { Type: IPointerTypeSymbol }:
                return NullOnly;
            case ILiteralOperation or IDefaultValueOperation or IDiscardOperation or ISizeOfOperation or IFlowAnonymousFunctionOperation:
                return Nothing;
            case ILocalReferenceOperation { Local: var local }:
                return ReadLocal(local);
            case IParameterReferenceOperation { Parameter: var parameter }:
                return ReadParameter(parameter);
            case IBinaryOperation binary:
                return Combine(binary);
            case ISimpleAssignmentOperation assignment:
                return Assign(assignment);
            case IConversionOperation conversion:
                return Convert(conversion);
            case IInvocationOperation invocation:
                return ReadInvocation(invocation);
            case IParenthesizedOperation parenthesized:
                return Evaluate(parenthesized.Operand);
            case IUnaryOperation { OperatorMethod: null } unary:
                return Evaluate(unary.Operand);
            case ICompoundAssignmentOperation or IIncrementOrDecrementOperation or IUnaryOperation:
                return Arithmetic(operation);
            case IFieldReferenceOperation { Field: var field } when IsElements(field):
                return Elements(operation, field);
            case IArrayElementReferenceOperation { Indices: [IRangeOperation] } copy:
                return ElementCopy(copy);
            case IInstanceReferenceOperation:
                return Load(state.Get(InstanceObject(InstanceOwner())));
            case IFieldReferenceOperation or IArrayElementReferenceOperation or IInlineArrayAccessOperation:
                return Load(Address(operation));
            case IImplicitIndexerReferenceOperation indexer:
                return Indexed(indexer);
            case IPropertyReferenceOperation property:
                return Property(property);
            case IFlowCaptureReferenceOperation capture:
                return state.Get(CapturedValueObject(frame.Symbol, capture.Id));
            case IFlowCaptureOperation capture:
                return Capture(capture);
            case IAddressOfOperation address:
                return Address(address.Reference);
            case ITupleBinaryOperation comparison:
                return CompareTuples(comparison);
            case IDeconstructionAssignmentOperation deconstruction:
                return Deconstruct(deconstruction);
            case ITupleOperation tuple:
                return Tuple(tuple);
            case IObjectCreationOperation creation:
                return Create(creation);
            case ICollectionExpressionOperation or IArrayCreationOperation:
                return Buffer(operation);
        }

        return ReadOther(operation);
    }

    private EntrySet ReadOther(IOperation operation)
    {
        if (operation is IConditionalOperation { WhenFalse: { } whenFalse } conditional)
            return ReadConditional(conditional, whenFalse);
        if (operation is IDeclarationExpressionOperation declaration)
            return Read(declaration.Expression);
        if (IsStackAllocation(operation))
            return Buffer(operation);
        if (IsDereference(operation, out _))
            return Load(Address(operation));
        var all = Nothing;
        foreach (var child in operation.ChildOperations)
            all = all.Union(Evaluate(child));
        Implicit(operation, all);
        return all;
    }

    private EntrySet ReadConditional(IConditionalOperation conditional, IOperation whenFalse)
    {
        Evaluate(conditional.Condition);
        if (IsAlwaysTrueCondition(conditional.Condition))
            return conditional.IsRef ? Load(Address(conditional.WhenTrue)) : Evaluate(conditional.WhenTrue);
        if (IsAlwaysFalseCondition(conditional.Condition))
            return conditional.IsRef ? Load(Address(whenFalse)) : Evaluate(whenFalse);
        if (!moduleHasInlineArrays &&
            !conditional.IsRef &&
            !CanMutateState(conditional.WhenTrue) &&
            !CanMutateState(whenFalse))
        {
            return Evaluate(conditional.WhenTrue).Union(Evaluate(whenFalse));
        }
        if (!moduleHasInlineArrays &&
            conditional.IsRef &&
            !CanAddressMutateState(conditional.WhenTrue) &&
            !CanAddressMutateState(whenFalse))
        {
            return Load(Address(conditional.WhenTrue)).Union(Load(Address(whenFalse)));
        }
        var falseState = state.Clone();
        var left = conditional.IsRef ? Load(Address(conditional.WhenTrue)) : Evaluate(conditional.WhenTrue);
        var trueState = state;
        state = falseState;
        var right = conditional.IsRef ? Load(Address(whenFalse)) : Evaluate(whenFalse);
        state.JoinInPlace(trueState);
        return left.Union(right);
    }

    private EntrySet AddressConditional(IConditionalOperation conditional, IOperation whenFalse)
    {
        Evaluate(conditional.Condition);
        if (IsAlwaysTrueCondition(conditional.Condition))
            return Address(conditional.WhenTrue);
        if (IsAlwaysFalseCondition(conditional.Condition))
            return Address(whenFalse);
        if (!moduleHasInlineArrays &&
            !CanAddressMutateState(conditional.WhenTrue) &&
            !CanAddressMutateState(whenFalse))
        {
            return Address(conditional.WhenTrue).Union(Address(whenFalse));
        }
        var falseState = state.Clone();
        var left = Address(conditional.WhenTrue);
        var trueState = state;
        state = falseState;
        var right = Address(whenFalse);
        state.JoinInPlace(trueState);
        return left.Union(right);
    }

    // A range of an array is a new array.
    private EntrySet ElementCopy(IArrayElementReferenceOperation copy)
    {
        var source = Evaluate(copy.ArrayReference);
        foreach (var index in copy.Indices)
            Evaluate(index);
        return Copy(copy, source);
    }

    private EntrySet Arithmetic(IOperation operation)
    {
        switch (operation)
        {
            case IBinaryOperation binary:
                return Combine(binary);
            case ICompoundAssignmentOperation compound:
                return Update(
                    compound.Target,
                    compound.Value,
                    compound.OperatorMethod,
                    compound.InConversion.MethodSymbol,
                    compound.OutConversion.MethodSymbol);
            case IIncrementOrDecrementOperation increment:
                return Update(increment.Target, null, increment.OperatorMethod);
        }

        var unary = (IUnaryOperation)operation;
        var value = Evaluate(unary.Operand);
        return TryGetBody(unary.OperatorMethod!, out var target) ? Run(target, Nothing, [value]) : value;
    }

    // A range makes a slice of the same memory; an index reads an element of it.
    private EntrySet Indexed(IImplicitIndexerReferenceOperation indexer)
    {
        var whole = Evaluate(indexer.Instance);
        Evaluate(indexer.Argument);
        if (indexer is { Instance.Type: IArrayTypeSymbol, Argument: IRangeOperation })
            return Copy(indexer, whole);
        return SymbolEqualityComparer.Default.Equals(indexer.Type, indexer.Instance.Type) ? whole : Load(Spread(whole));
    }

    private EntrySet Property(IPropertyReferenceOperation reference)
    {
        var property = reference.Property;
        if (plan.TryGetProperty(property, out _))
            return Load(PropertyAddress(reference));
        var read = Accessor(reference, property.GetMethod, null);
        return property.ReturnsByRef || property.ReturnsByRefReadonly ? Load(read) : read;
    }

    private EntrySet Tuple(ITupleOperation tuple)
    {
        var count = tuple.Elements.Length;
        var elements = new (EntrySet Value, int After)[count];
        for (var index = 0; index < count; index++)
            elements[index] = (Evaluate(tuple.Elements[index]), replaced.Count);
        List<Entry>? items = null;
        for (var index = 0; index < count; index++)
        {
            var current = Current(elements[index].Value, elements[index].After);
            if (current.IsEmpty)
                continue;
            items ??= [];
            var prefix = ".Item" + (index + 1).ToString(CultureInfo.InvariantCulture);
            foreach (var item in current)
                items.Add(item with { At = prefix + item.At });
        }
        return items is null ? Nothing : EntrySet.FromList(items);
    }

    // A captured place can be read, as it was when captured, and written.
    private EntrySet Capture(IFlowCaptureOperation capture)
    {
        var value = CapturedValueObject(frame.Symbol, capture.Id);
        var place = CapturedPlaceObject(frame.Symbol, capture.Id);
        var captured = capture.Value;
        var isArray = captured is IFieldReferenceOperation { Field: var array } && IsElements(array);
        var isPlace = !isArray && captured is ILocalReferenceOperation or IParameterReferenceOperation or
            IFieldReferenceOperation or IArrayElementReferenceOperation or IImplicitIndexerReferenceOperation or
            IPropertyReferenceOperation or IFlowCaptureReferenceOperation or IInlineArrayAccessOperation ||
            IsDereference(captured, out _) ||
            captured is IInvocationOperation { TargetMethod: { } method } && (method.ReturnsByRef || method.ReturnsByRefReadonly);
        if (isPlace)
        {
            var address = Address(captured);
            Put(place, address);
            Put(value, Load(address));
        }
        else
        {
            var result = Evaluate(captured);
            Put(place, Nothing);
            Put(value, result);
        }
        return Nothing;
    }

    private static bool IsNullPointerConstant(IOperation operand) =>
        operand.ConstantValue is { HasValue: true, Value: var value } && value switch
        {
            null => true,
            char character => character == '\0',
            sbyte number => number == 0,
            byte number => number == 0,
            short number => number == 0,
            ushort number => number == 0,
            int number => number == 0,
            uint number => number == 0,
            long number => number == 0,
            ulong number => number == 0,
            nint number => number == 0,
            nuint number => number == 0,
            _ => false
        };

    private EntrySet Convert(IConversionOperation conversion)
    {
        if (conversion.Type is IPointerTypeSymbol && IsNullPointerConstant(conversion.Operand))
            return NullOnly;
        var value = Evaluate(conversion.Operand);
        if (conversion.OperatorMethod is { } method)
        {
            var operands = new List<Operand> { new(value, conversion.Operand.Type, false) };
            return TryGetBody(method, out var target)
                ? Run(target, Nothing, [value])
                : External(operands, conversion.Type, false);
        }
        if (CudaEmissionPlan.IsTupleType(conversion.Operand.Type))
            Implicit(conversion, value);
        if (value.IsEmpty)
            return Nothing;
        if (conversion.Type is IPointerTypeSymbol to && conversion.Operand.Type is IPointerTypeSymbol from &&
            !SymbolEqualityComparer.Default.Equals(to, from))
        {
            return Spread(value);
        }
        return conversion.Type is { IsValueType: true, SpecialType: not SpecialType.None } && !CanHold(conversion.Type)
            ? ArrayMarks(value)
            : value;
    }

    private EntrySet Combine(IBinaryOperation binary)
    {
        if (binary.OperatorKind is BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.ConditionalOr &&
            binary.OperatorMethod is null)
        {
            return CombineShortCircuit(binary);
        }
        var (left, right) = Pair(binary.LeftOperand, binary.RightOperand);
        if (binary.OperatorMethod is null && left.IsEmpty && right.IsEmpty)
            return Nothing;
        if (binary.OperatorMethod is { } method)
        {
            if (TryGetBody(method, out var target))
                return Run(target, Nothing, [left, right]);
            if (Compares(binary.OperatorKind))
                CheckComparedValues(binary.LeftOperand, left, binary.RightOperand, right, binary.Syntax);
            // == of a record calls the Equals that the record or a member of it declares.
            Implicit(binary, left.Union(right));
            return CanHold(binary.Type) ? Spread(left.Union(right)) : Nothing;
        }
        // A pointer moved by a number still points into the same object, whatever the number was computed from.
        // The distance of two pointers is a number, which holds no array; inside one array it does not depend on the mark.
        if (binary.LeftOperand.Type is IPointerTypeSymbol && binary.RightOperand.Type is IPointerTypeSymbol &&
            CanHold(binary.Type))
        {
            return CombinePointerDistance(binary, left, right);
        }
        if (binary.Type is IPointerTypeSymbol)
            return CombinePointerOffset(binary, left, right);
        if (Compares(binary.OperatorKind))
        {
            CheckSameArray(left, right, binary.Syntax);
            if (IsOrdering(binary.OperatorKind) &&
                binary.LeftOperand.Type is IPointerTypeSymbol &&
                binary.RightOperand.Type is IPointerTypeSymbol)
            {
                CheckPointerOrdering(left, right, binary.Syntax);
            }
            return Nothing;
        }

        var both = left.Union(right);
        // Combining addresses of two different inline arrays depends on their layout; subtraction inside one does not.
        if (HasArrayMark(left) && HasArrayMark(right))
        {
            CheckSameArray(left, right, binary.Syntax);
            if (binary.OperatorKind == BinaryOperatorKind.Subtract)
                return WithoutArrayMarks(both);
        }

        return CanHold(binary.Type) ? both : ArrayMarks(both);
    }

    private EntrySet CombineShortCircuit(IBinaryOperation binary)
    {
        Evaluate(binary.LeftOperand);
        if (binary.LeftOperand.ConstantValue is { HasValue: true, Value: bool leftValue })
        {
            var skipRight = binary.OperatorKind == BinaryOperatorKind.ConditionalAnd
                ? !leftValue
                : leftValue;
            if (!skipRight)
                Evaluate(binary.RightOperand);
            return Nothing;
        }
        if (!moduleHasInlineArrays && !CanMutateState(binary.RightOperand))
        {
            Evaluate(binary.RightOperand);
            return Nothing;
        }
        var shortCircuitState = state.Clone();
        Evaluate(binary.RightOperand);
        state.JoinInPlace(shortCircuitState);
        return Nothing;
    }

    private EntrySet CombinePointerDistance(IBinaryOperation binary, EntrySet left, EntrySet right)
    {
        var distance = left.Union(right);
        if (binary.OperatorKind == BinaryOperatorKind.Subtract &&
            HasArrayMark(left) && HasArrayMark(right))
        {
            CheckSameArray(left, right, binary.Syntax);
            distance = WithoutArrayMarks(distance);
        }
        return MarkDistance(distance);
    }

    private EntrySet CombinePointerOffset(IBinaryOperation binary, EntrySet left, EntrySet right)
    {
        var leftIsPointer = binary.LeftOperand.Type is IPointerTypeSymbol;
        var pointerMarks = leftIsPointer ? ArrayMarks(left) : ArrayMarks(right);
        var offsetMarks = leftIsPointer ? ArrayMarks(right) : ArrayMarks(left);
        if (!pointerMarks.IsEmpty && !offsetMarks.IsEmpty)
            CheckSameArray(pointerMarks, offsetMarks, binary.Syntax);
        var moved = Spread(leftIsPointer ? left : right).Union(offsetMarks);
        return StaysInside(binary) ? moved : Outward(moved);
    }

    // Pointer arithmetic is known to stay in an array, or just after it, only from the variable that the array was
    // declared with, by a constant.
    private bool StaysInside(IBinaryOperation binary) =>
        binary is
        {
            OperatorKind: BinaryOperatorKind.Add,
            LeftOperand: ILocalReferenceOperation { Local: var local },
            RightOperand.ConstantValue: { HasValue: true, Value: int offset }
        } &&
        plan.TryGetArrayLength(local, out var length) &&
        offset >= 0 && offset <= length;

    private EntrySet MarkDistance(EntrySet value)
    {
        if (value.IsEmpty)
            return value;
        if (value.Count == 1)
        {
            var single = value[0];
            return IsOwn(single.To.Object) && !single.To.Distance
                ? EntrySet.Singleton(single with { To = single.To with { Distance = true } })
                : value;
        }
        List<Entry>? updated = null;
        for (var i = 0; i < value.Count; i++)
        {
            var item = value[i];
            if (IsOwn(item.To.Object) && !item.To.Distance)
            {
                if (updated is null)
                {
                    updated = new List<Entry>(value.Count);
                    for (var j = 0; j < i; j++)
                        updated.Add(value[j]);
                }
                updated.Add(item with { To = item.To with { Distance = true } });
            }
            else
            {
                updated?.Add(item);
            }
        }
        return updated is null ? value : EntrySet.FromList(updated);
    }

    private EntrySet Outward(EntrySet value)
    {
        if (value.IsEmpty)
            return value;
        if (value.Count == 1)
        {
            var single = value[0];
            return IsOwn(single.To.Object) && !single.To.Moved
                ? EntrySet.Singleton(single with { To = single.To with { Moved = true } })
                : value;
        }
        List<Entry>? updated = null;
        for (var i = 0; i < value.Count; i++)
        {
            var item = value[i];
            if (IsOwn(item.To.Object) && !item.To.Moved)
            {
                if (updated is null)
                {
                    updated = new List<Entry>(value.Count);
                    for (var j = 0; j < i; j++)
                        updated.Add(value[j]);
                }
                updated.Add(item with { To = item.To with { Moved = true } });
            }
            else
            {
                updated?.Add(item);
            }
        }
        return updated is null ? value : EntrySet.FromList(updated);
    }

    private static bool TryGetPlainScalarTarget(IOperation target, out ISymbol symbol)
    {
        if (target is ILocalReferenceOperation { Local: { RefKind: RefKind.None } local } &&
            IsNonAddressHoldingSpecialType(local.Type.SpecialType))
        {
            symbol = local;
            return true;
        }
        if (target is IParameterReferenceOperation { Parameter: { RefKind: RefKind.None } parameter } &&
            IsNonAddressHoldingSpecialType(parameter.Type.SpecialType))
        {
            symbol = parameter;
            return true;
        }
        symbol = null!;
        return false;
    }

    private EntrySet Assign(ISimpleAssignmentOperation assignment)
    {
        var target = UnwrapParentheses(assignment.Target);
        // A ref local is bound where it is declared and by = ref; any other assignment writes through it.
        if (target is ILocalReferenceOperation { Local: { RefKind: not RefKind.None } local } &&
            (assignment.IsRef || assignment.Syntax is not AssignmentExpressionSyntax { Right: not RefExpressionSyntax }))
        {
            var bound = Address(assignment.Value);
            Wrote(Variable(local), string.Empty);
            Put(Variable(local), bound);
            return Load(bound);
        }
        if (!moduleHasInlineArrays && TryGetPlainScalarTarget(target, out var scalarSymbol))
        {
            var scalarValue = Evaluate(assignment.Value);
            if (!scalarValue.IsEmpty && arrays.Count > 0)
                Store(PointerTo(Variable(scalarSymbol)), scalarValue, target.Type);
            return scalarValue;
        }
        if (WithSetter(target) is { } reference)
        {
            var assigned = Evaluate(assignment.Value);
            Accessor(reference, reference.Property.SetMethod, assigned);
            return assigned;
        }
        if (target is IDiscardOperation)
            return Evaluate(assignment.Value);
        var address = Address(target);
        CheckWrite(address, target.Syntax);
        var value = Evaluate(assignment.Value);
        WroteStruct(address, target.Type);
        Store(address, value, target.Type);
        return value;
    }

    private EntrySet Update(
        IOperation target,
        IOperation? operand,
        IMethodSymbol? method,
        IMethodSymbol? before = null,
        IMethodSymbol? after = null)
    {
        target = UnwrapParentheses(target);
        if (!moduleHasInlineArrays && method is null && before is null && after is null &&
            TryGetPlainScalarTarget(target, out _))
        {
            if (operand is not null)
                Evaluate(operand);
            return Nothing;
        }
        // A property with a setter is read and written by calls; anything else has an address.
        var property = WithSetter(target);
        var address = property is null ? Address(target) : Nothing;
        CheckWrite(address, target.Syntax);
        var old = property is null ? Load(address) : Evaluate(target);
        var since = replaced.Count;
        var value = Evaluate(operand);
        old = Converted(before, Current(old, since));
        if (operand is not null && HasArrayMark(old) && HasArrayMark(value))
            CheckSameArray(old, value, operand.Parent!.Syntax);
        var result = method is not null && TryGetBody(method, out var body)
            ? Run(body, Nothing, operand is null ? [old] : [old, value])
            : target.Type is IPointerTypeSymbol
                ? Outward(Spread(old)).Union(ArrayMarks(value))
                : CanHold(target.Type) ? old.Union(value) : ArrayMarks(old.Union(value));
        result = Converted(after, result);
        if (property is null)
            Store(address, result, target.Type);
        else
            Accessor(property, property.Property.SetMethod, result);
        return result;
    }

    // The conversion that a compound assignment runs on its way in or out.
    private EntrySet Converted(IMethodSymbol? conversion, EntrySet value) =>
        conversion is not null && TryGetBody(conversion, out var target) ? Run(target, Nothing, [value]) : value;

    private IPropertyReferenceOperation? WithSetter(IOperation target) =>
        target is IPropertyReferenceOperation { Property.SetMethod: not null } reference &&
        !plan.TryGetProperty(reference.Property, out _)
            ? reference
            : null;

    private EntrySet Deconstruct(IDeconstructionAssignmentOperation deconstruction)
    {
        var value = Evaluate(deconstruction.Value);
        Implicit(deconstruction, value);
        Deconstruct(deconstruction.Target, value);
        return Nothing;
    }

    private void Deconstruct(IOperation target, EntrySet value)
    {
        if (target is IDeclarationExpressionOperation declaration)
            target = declaration.Expression;
        if (target is IDiscardOperation)
            return;
        if (target is not ITupleOperation tuple)
        {
            var address = Address(target);
            CheckWrite(address, target.Syntax);
            WroteStruct(address, target.Type);
            Store(address, value, target.Type);
            return;
        }
        var allNamed = AllStartWithItem(value);
        var spread = allNamed ? Nothing : Spread(value);
        for (var index = 0; index < tuple.Elements.Length; index++)
        {
            EntrySet part;
            if (allNamed)
            {
                var path = ".Item" + (index + 1).ToString(CultureInfo.InvariantCulture);
                part = ExtractItemPath(value, path);
            }
            else
            {
                // A value that is no tuple can give any of its addresses to any target.
                part = spread;
            }
            Deconstruct(tuple.Elements[index], part);
        }
    }

    private static bool AllStartWithItem(EntrySet value)
    {
        foreach (var item in value)
        {
            if (!item.At.StartsWith(".Item", StringComparison.Ordinal))
                return false;
        }
        return true;
    }

    private static EntrySet ExtractItemPath(EntrySet value, string path)
    {
        List<Entry>? items = null;
        foreach (var item in value)
        {
            if (!Starts(item.At, path))
                continue;
            items ??= [];
            items.Add(item with { At = item.At[path.Length..] });
        }
        return items is null ? Nothing : EntrySet.FromList(items);
    }

    // Equals, Deconstruct and conversions that run without a node of their own.
    private void Implicit(IOperation operation, EntrySet operands)
    {
        foreach (var method in plan.GetCalledImplicitly(operation, frame.Model))
        {
            if (!TryGetBody(method, out var target))
                continue;
            var any = Spread(operands);
            var held = Temporary(operation, any);
            var parameters = target.Symbol.Parameters;
            EntrySet[] arguments = parameters.Length == 0 ? [] : new EntrySet[parameters.Length];
            for (var index = 0; index < parameters.Length; index++)
                arguments[index] = parameters[index].RefKind == RefKind.None ? any : held;
            Run(target, held, arguments);
        }
    }

    private EntrySet Invoke(IInvocationOperation invocation)
    {
        var instance = invocation.Instance;
        while (instance is IConversionOperation conversion)
            instance = conversion.Operand;
        var method = instance is IDelegateCreationOperation { Target: IFlowAnonymousFunctionOperation lambda }
            ? lambda.Symbol
            : invocation.TargetMethod;
        if (method.MethodKind == MethodKind.AnonymousFunction)
            instance = null;
        else
            instance = invocation.Instance;
        var resolved = plan.ResolveMethod(method, frame);
        var call = plan.GetCallPlan(resolved);
        var kind = call?.Kind;

        var operandCount = invocation.Arguments.Length + (instance is null ? 0 : 1);
        var operands = operandCount == 0 ? EmptyOperands : new List<Operand>(operandCount);
        var after = moduleHasInlineArrays && operandCount > 0 ? new List<int>(operandCount) : null;
        if (instance is not null)
        {
            operands.Add(InstanceOperand(instance));
            after?.Add(replaced.Count);
        }
        var first = operands.Count;
        foreach (var argument in invocation.Arguments)
        {
            operands.Add(ArgumentOperand(argument));
            after?.Add(replaced.Count);
        }
        ApplyCurrentMarks(operands, after);

        if (call is not null && CudaFunctionsMetadata.IsFunctionsCallKind(call.Kind))
            return AnalyzeFunctionsCall(invocation, resolved, call, operands);
        if (TryAnalyzeLanguageCall(invocation, kind, operands, out var languageResult))
            return languageResult;
        CheckIntrinsicWrite(invocation, kind, operands);
        if (TryGetBody(method, out var target))
        {
            EntrySet[] arguments = invocation.Arguments.Length == 0 ? [] : new EntrySet[invocation.Arguments.Length];
            for (var index = 0; index < arguments.Length; index++)
            {
                var ordinal = invocation.Arguments[index].Parameter?.Ordinal ?? index;
                arguments[ordinal] = operands[first + index].Value;
            }
            return Run(target, instance is null ? Nothing : operands[0].Value, arguments);
        }
        CheckComparingCall(invocation.TargetMethod, operands, invocation.Syntax);
        return External(
            operands,
            invocation.Type,
            invocation.TargetMethod.ReturnsByRef || invocation.TargetMethod.ReturnsByRefReadonly);
    }

    private bool TryAnalyzeLanguageCall(
        IInvocationOperation invocation,
        CudaCallKind? kind,
        List<Operand> operands,
        out EntrySet result)
    {
        if (kind == CudaCallKind.UnsafeAdd && operands.Count >= 2)
        {
            var pointerMarks = ArrayMarks(operands[0].Value);
            var offsetMarks = ArrayMarks(operands[1].Value);
            if (!pointerMarks.IsEmpty && !offsetMarks.IsEmpty)
                CheckSameArray(pointerMarks, offsetMarks, invocation.Syntax);
            result = Outward(Spread(operands[0].Value).Union(offsetMarks));
            return true;
        }
        if (kind == CudaCallKind.UnsafeAreSame && operands.Count >= 2)
        {
            CheckSameArray(operands[0].Value, operands[1].Value, invocation.Syntax);
            result = Nothing;
            return true;
        }
        if (kind == CudaCallKind.UnsafeIsAddressLessThan && operands.Count >= 2)
        {
            CheckSameArray(operands[0].Value, operands[1].Value, invocation.Syntax);
            CheckPointerOrdering(operands[0].Value, operands[1].Value, invocation.Syntax);
            result = Nothing;
            return true;
        }
        if (kind == CudaCallKind.UnsafeByteOffset && operands.Count >= 2)
        {
            CheckSameArray(operands[0].Value, operands[1].Value, invocation.Syntax);
            CheckPointerOrdering(operands[0].Value, operands[1].Value, invocation.Syntax);
            if (!HasProvenSameByteOffsetOrigin(invocation, operands[0].Value, operands[1].Value))
                Report(invocation.Syntax);
            var distance = operands[0].Value.Union(operands[1].Value);
            if (HasArrayMark(operands[0].Value) && HasArrayMark(operands[1].Value))
                distance = WithoutArrayMarks(distance);
            result = MarkDistance(distance);
            return true;
        }
        if (kind is CudaCallKind.CompareTo or CudaCallKind.SizeOf)
        {
            result = Nothing;
            return true;
        }
        result = Nothing;
        return false;
    }

    private bool TryGetSingleNonMark(EntrySet value, out int single)
    {
        single = 0;
        var found = false;
        foreach (var item in value)
        {
            var obj = item.To.Object;
            if (IsMark(obj))
                continue;
            if (!found)
            {
                single = obj;
                found = true;
            }
            else if (obj != single)
            {
                return false;
            }
        }
        return found;
    }

    private bool HasProvenSameByteOffsetOrigin(
        IInvocationOperation invocation,
        EntrySet origin,
        EntrySet target)
    {
        if (TryGetSingleNonMark(origin, out var leftObj) &&
            leftObj != Elsewhere &&
            TryGetSingleNonMark(target, out var rightObj) &&
            leftObj == rightObj)
        {
            return true;
        }
        return invocation.Arguments.Length == 2 &&
            IsSameSimpleBase(invocation.Arguments[0].Value, invocation.Arguments[1].Value);
    }

    private bool IsSameSimpleBase(IOperation origin, IOperation target)
    {
        origin = UnwrapParentheses(origin);
        target = UnwrapParentheses(target);
        if (origin is IParameterReferenceOperation leftParam &&
            target is IParameterReferenceOperation rightParam)
        {
            return SymbolEqualityComparer.Default.Equals(leftParam.Parameter, rightParam.Parameter);
        }
        if (origin is ILocalReferenceOperation leftLocal &&
            target is ILocalReferenceOperation rightLocal)
        {
            return SymbolEqualityComparer.Default.Equals(leftLocal.Local, rightLocal.Local);
        }
        return TryGetIndexedBase(origin, out var leftBase, out var leftIndex) &&
            TryGetIndexedBase(target, out var rightBase, out var rightIndex) &&
            SymbolEqualityComparer.Default.Equals(leftBase, rightBase) &&
            IsSideEffectFreeIndex(leftIndex) &&
            IsSideEffectFreeIndex(rightIndex);
    }

    private bool TryGetIndexedBase(
        IOperation operation,
        out IParameterSymbol parameter,
        out IOperation index)
    {
        parameter = null!;
        index = null!;
        IOperation? instance;
        switch (operation)
        {
            case IPropertyReferenceOperation { Property.IsIndexer: true, Arguments: [var arg] } property
                when IsSpanType(property.Instance?.Type, out _):
                instance = property.Instance;
                index = arg.Value;
                break;
            case IArrayElementReferenceOperation { Indices: [var elementIndex] } element:
                instance = element.ArrayReference;
                index = elementIndex;
                break;
            case IInlineArrayAccessOperation inlineArray:
                instance = inlineArray.Instance;
                index = inlineArray.Argument;
                break;
            default:
                return false;
        }
        if (instance is null)
            return false;
        instance = UnwrapParentheses(instance);
        if (instance is not IParameterReferenceOperation { Parameter.RefKind: RefKind.None } paramRef)
            return false;
        parameter = paramRef.Parameter;
        return true;
    }

    private static bool IsSideEffectFreeIndex(IOperation index)
    {
        while (index is IParenthesizedOperation or IConversionOperation { OperatorMethod: null })
        {
            index = index is IParenthesizedOperation parenthesized
                ? parenthesized.Operand
                : ((IConversionOperation)index).Operand;
        }
        return index is ILiteralOperation or ILocalReferenceOperation or IParameterReferenceOperation;
    }

    private static IOperation UnwrapParentheses(IOperation operation)
    {
        while (operation is IParenthesizedOperation parenthesized)
            operation = parenthesized.Operand;
        return operation;
    }

    // Copying, filling and clearing a view.
    private void CheckIntrinsicWrite(IInvocationOperation invocation, CudaCallKind? kind, List<Operand> operands)
    {
        var written = kind switch
        {
            CudaCallKind.CopyView or CudaCallKind.TryCopyView => operands.Count - 1,
            CudaCallKind.FillView or CudaCallKind.ClearView => 0,
            _ => -1
        };
        if (written < 0 || written >= operands.Count)
            return;
        CheckWrite(operands[written].Value, invocation.Syntax);
        var contentType = Content(operands[written]);
        WroteStruct(operands[written].Value, contentType);
        WroteTargets(operands[written].Value, contentType);
    }

    private static IArgumentOperation? FindArgument(ImmutableArray<IArgumentOperation> arguments, int ordinal)
    {
        foreach (var argument in arguments)
        {
            if (argument.Parameter?.Ordinal == ordinal)
                return argument;
        }
        return null;
    }

    private bool ContainsOwn(EntrySet value)
    {
        foreach (var item in value)
        {
            if (IsOwn(item.To.Object))
                return true;
        }
        return false;
    }

    private EntrySet Create(IObjectCreationOperation creation)
    {
        var argCount = creation.Arguments.Length;
        var operands = argCount == 0 ? EmptyOperands : new List<Operand>(argCount);
        var after = moduleHasInlineArrays && argCount > 0 ? new List<int>(argCount) : null;
        foreach (var argument in creation.Arguments)
        {
            operands.Add(ArgumentOperand(argument));
            after?.Add(replaced.Count);
        }
        ApplyCurrentMarks(operands, after);
        if (creation.Constructor is { } atomicRefCtor && CudaFunctionsMetadata.IsAtomicRefCtor(atomicRefCtor))
            return AnalyzeAtomicRefCreation(creation, operands);
        if (creation.Constructor is { } constructor && TryGetBody(constructor, out var target))
        {
            var created = Get((frame.Symbol, creation.Syntax), ObjectKind.Temporary);
            EntrySet[] arguments = operands.Count == 0 ? [] : new EntrySet[operands.Count];
            for (var index = 0; index < operands.Count; index++)
                arguments[creation.Arguments[index].Parameter?.Ordinal ?? index] = operands[index].Value;
            Put(created, Nothing);
            Run(target, PointerTo(created), arguments);
            return state.Get(created);
        }
        // A record's positional parameter is the property of the same name.
        if (creation.Type is { IsRecord: true })
        {
            List<Entry>? items = null;
            for (var index = 0; index < creation.Arguments.Length; index++)
            {
                var argValue = operands[index].Value;
                if (argValue.IsEmpty)
                    continue;
                items ??= [];
                var prefix = "." + creation.Arguments[index].Parameter?.Name;
                foreach (var item in argValue)
                    items.Add(item with { At = prefix + item.At });
            }
            return items is null ? Nothing : EntrySet.FromList(items);
        }
        return External(operands, creation.Type, false);
    }

    private EntrySet AnalyzeAtomicRefCreation(IObjectCreationOperation creation, List<Operand> operands)
    {
        for (var index = 0; index < operands.Count; index++)
        {
            if (creation.Arguments[index].Parameter?.Ordinal != 0)
                continue;
            var target = operands[index].Value;
            if (ContainsOwn(target))
                Report(creation.Arguments[index].Value.Syntax);
            CheckWrite(target, creation.Arguments[index].Value.Syntax);
            return target;
        }
        return Nothing;
    }

    private EntrySet AnalyzeFunctionsCall(
        IInvocationOperation invocation,
        IMethodSymbol method,
        CudaCallPlan call,
        List<Operand> operands) => call.Kind switch
        {
            CudaCallKind.FunctionsLaunch => Nothing,
            CudaCallKind.FunctionsShared or CudaCallKind.FunctionsSharedArray or CudaCallKind.FunctionsSharedDynamic =>
                Unknown,
            CudaCallKind.FunctionsVolatileLoad => operands.Count > 0 ? Load(operands[0].Value) : Nothing,
            CudaCallKind.FunctionsVolatileStore => AnalyzeVolatileStore(invocation, operands),
            CudaCallKind.FunctionsAtomicRefMethod => AnalyzeAtomicRefMethod(invocation, call.Name, operands),
            CudaCallKind.FunctionsNewArray => Unknown,
            CudaCallKind.FunctionsDeleteArray => Nothing,
            _ => AnalyzeFunctionsPlainCall(invocation, method, call.Name, operands)
        };

    private EntrySet AnalyzeVolatileStore(IInvocationOperation invocation, List<Operand> operands)
    {
        var target = FindOperand(invocation, operands, 0, out var targetOperand);
        var value = FindOperand(invocation, operands, 1, out _);
        CheckWrite(target, invocation.Syntax);
        var contentType = targetOperand is { } targetOp ? Content(targetOp) : null;
        WroteStruct(target, contentType);
        WroteTargets(target, contentType);
        Store(target, value);
        return Nothing;
    }

    private EntrySet AnalyzeAtomicRefMethod(
        IInvocationOperation invocation,
        string methodName,
        List<Operand> operands)
    {
        if (operands.Count == 0)
            return Nothing;
        var target = operands[0].Value;
        if (CudaFunctionsMetadata.IsAtomicRefReadOnlyMethod(methodName))
            return Load(target);
        if (ContainsOwn(target))
            Report(invocation.Syntax);
        CheckWrite(target, invocation.Syntax);
        var contentType = Content(operands[0]);
        WroteStruct(target, contentType);
        WroteTargets(target, contentType);
        var values = Nothing;
        for (var index = 1; index < operands.Count; index++)
        {
            var parameter = invocation.Arguments[index - 1].Parameter;
            if (parameter?.RefKind is RefKind.Ref or RefKind.Out)
            {
                CheckWrite(operands[index].Value, invocation.Arguments[index - 1].Value.Syntax);
                var expectedType = Content(operands[index]);
                WroteStruct(operands[index].Value, expectedType);
                WroteTargets(operands[index].Value, expectedType);
                Store(operands[index].Value, Unknown);
            }
            else
            {
                values = values.Union(operands[index].Value);
            }
        }
        Store(target, values);
        return CanHold(invocation.Type) ? Load(target) : Nothing;
    }

    private EntrySet AnalyzeFunctionsPlainCall(
        IInvocationOperation invocation,
        IMethodSymbol method,
        string callName,
        List<Operand> operands)
    {
        if (string.Equals(callName, "__builtin_assume_aligned", StringComparison.Ordinal) && method.ReturnsByRef)
            return operands.Count > 0 ? operands[0].Value : Nothing;
        if (CudaFunctionsMetadata.IsReadOnlyLoad(callName))
            return operands.Count > 0 ? Load(operands[0].Value) : Nothing;
        if (CudaFunctionsMetadata.IsAddressSpacePredicate(callName))
            return Nothing;
        if (CudaFunctionsMetadata.IsAtomicLoad(callName))
            return AnalyzeFunctionsAtomicLoad(invocation, callName, operands);

        var isMutatingAtomic = CudaFunctionsMetadata.IsMutatingAtomicTargetCall(callName);
        var first = invocation.Instance is null ? 0 : 1;
        for (var index = 0; index < invocation.Arguments.Length; index++)
        {
            var argument = invocation.Arguments[index];
            var operand = operands[first + index];
            if (argument.Parameter is not { } parameter)
                continue;
            if (isMutatingAtomic && parameter.Ordinal == 0 && ContainsOwn(operand.Value))
                Report(argument.Value.Syntax);
            if (CudaFunctionsMetadata.IsWrittenRefParameter(callName, parameter))
            {
                CheckWrite(operand.Value, argument.Value.Syntax);
                var contentType = Content(operand);
                WroteStruct(operand.Value, contentType);
                WroteTargets(operand.Value, contentType);
                Store(operand.Value, Unknown);
            }
        }
        CheckComparingCall(invocation.TargetMethod, operands, invocation.Syntax);
        return External(operands, invocation.Type, method.ReturnsByRef || method.ReturnsByRefReadonly);
    }

    private EntrySet AnalyzeFunctionsAtomicLoad(
        IInvocationOperation invocation,
        string callName,
        List<Operand> operands)
    {
        var address = FindOperand(invocation, operands, 0, out _);
        if (ContainsOwn(address))
        {
            var addressArg = FindArgument(invocation.Arguments, 0);
            Report(addressArg?.Value.Syntax ?? invocation.Syntax);
        }
        var loaded = Load(address);
        if (string.Equals(callName, "__nv_atomic_load", StringComparison.Ordinal))
        {
            var ret = FindOperand(invocation, operands, 1, out var retOperand);
            var retArg = FindArgument(invocation.Arguments, 1);
            CheckWrite(ret, retArg?.Value.Syntax ?? invocation.Syntax);
            var retType = retOperand is { } retOp ? Content(retOp) : null;
            WroteStruct(ret, retType);
            WroteTargets(ret, retType);
            Store(ret, loaded);
            return Nothing;
        }
        return loaded;
    }

    private static EntrySet FindOperand(
        IInvocationOperation invocation,
        List<Operand> operands,
        int ordinal,
        out Operand? matched)
    {
        var first = invocation.Instance is null ? 0 : 1;
        for (var index = 0; index < invocation.Arguments.Length; index++)
        {
            if (invocation.Arguments[index].Parameter?.Ordinal == ordinal)
            {
                var found = operands[first + index];
                matched = found;
                return found.Value;
            }
        }
        matched = null;
        return Nothing;
    }

    private void CheckWrite(EntrySet address, SyntaxNode syntax)
    {
        if (address.IsEmpty || !address.ContainsReadOnlyMark())
            return;
        var location = syntax.GetLocation();
        if (reported.Add(location))
            diagnostics.Add(Diagnostic.Create(CudaDiagnostics.ViewEscape, location, syntax.ToString()));
    }

    private void Report(SyntaxNode syntax)
    {
        var location = syntax.GetLocation();
        if (reported.Add(location))
            diagnostics.Add(Diagnostic.Create(CudaDiagnostics.UnsupportedSyntax, location, syntax.Kind().ToString()));
    }

    private static int CompareEntries(in Entry left, in Entry right)
    {
        if (!ReferenceEquals(left.At, right.At))
        {
            var atCmp = string.CompareOrdinal(left.At, right.At);
            if (atCmp != 0)
                return atCmp;
        }
        if (!ReferenceEquals(left.To.Path, right.To.Path))
        {
            var pathCmp = string.CompareOrdinal(left.To.Path, right.To.Path);
            if (pathCmp != 0)
                return pathCmp;
        }
        var leftFlags = (left.To.Exact ? 1 : 0) | (left.To.Moved ? 2 : 0) | (left.To.Distance ? 4 : 0);
        var rightFlags = (right.To.Exact ? 1 : 0) | (right.To.Moved ? 2 : 0) | (right.To.Distance ? 4 : 0);
        var flagCmp = leftFlags.CompareTo(rightFlags);
        return flagCmp != 0 ? flagCmp : left.To.Object.CompareTo(right.To.Object);
    }

    private enum ObjectKind
    {
        Elsewhere,
        ReadOnly,
        UnknownArray,
        NullPointer,
        ArrayInPlace,
        ArrayAtSite,
        Function,
        Variable,
        Instance,
        Returned,
        Buffer,
        Temporary,
        CapturedValue,
        CapturedPlace,
        CanonicalVariable,
        CanonicalBuffer,
        CanonicalTemporary,
        CanonicalOther
    }

    /// <summary>An address: an object, the member path in it, and whether it is exactly that member.</summary>
    private readonly record struct Target(int Object, string Path, bool Exact)
    {
        public bool Moved { get; init; }

        public bool Distance { get; init; }
    }

    /// <summary>An address held at a member path of a value.</summary>
    private readonly record struct Entry(string At, Target To);

    private readonly record struct Operand(EntrySet Value, ITypeSymbol? Type, bool IsAddress);

    private readonly record struct ArrayPut(int Destination, int Target, string At, bool Moved);

    private readonly record struct CallResult(
        State State,
        EntrySet Returned,
        int[] Replaced,
        (int Variable, string Path)[] Written,
        bool WroteMemory,
        ArrayPut[] ArrayPuts);

    private sealed class EntryComparer : IComparer<Entry>
    {
        public static EntryComparer Instance { get; } = new();

        public int Compare(Entry x, Entry y) => CompareEntries(x, y);
    }

    /// <summary>A compact, canonically sorted immutable set of <see cref="Entry"/> values.</summary>
    private sealed class EntrySet : IEquatable<EntrySet>
    {
        public static EntrySet Empty { get; } = new([]);

        private readonly Entry[] entries;
        private readonly int hashCode;

        private EntrySet(Entry[] entries)
        {
            this.entries = entries;
            if (entries.Length == 0)
            {
                hashCode = 0;
                return;
            }
            var hash = new HashCode();
            foreach (var entry in entries)
                hash.Add(entry);
            hashCode = hash.ToHashCode();
        }

        public int Count => entries.Length;

        public bool IsEmpty => entries.Length == 0;

        public Entry this[int index] => entries[index];

        public Enumerator GetEnumerator() => new(entries);

        public static EntrySet Singleton(Entry entry) => new([entry]);

        public static EntrySet FromSortedPair(Entry first, Entry second) => new([first, second]);

        private static EntrySet SingletonOrCached(Entry entry)
        {
            if (entry == OutsideEntry)
                return Unknown;
            if (entry == ReadOnlyMark)
                return ReadOnlyOnly;
            if (entry == NullMark)
                return NullOnly;
            return new([entry]);
        }

        public static EntrySet FromList(List<Entry> items)
        {
            var count = items.Count;
            if (count == 0)
                return Empty;
            if (count == 1)
                return SingletonOrCached(items[0]);
            if (count == 2)
            {
                var cmp = CompareEntries(items[0], items[1]);
                if (cmp == 0)
                    return SingletonOrCached(items[0]);
                var first = cmp < 0 ? items[0] : items[1];
                var second = cmp < 0 ? items[1] : items[0];
                return first == OutsideEntry && second == ReadOnlyMark
                    ? UnknownReadOnly
                    : new([first, second]);
            }
            items.Sort(EntryComparer.Instance);
            var unique = 1;
            for (var i = 1; i < count; i++)
            {
                if (CompareEntries(items[i], items[unique - 1]) != 0)
                    items[unique++] = items[i];
            }
            var result = new Entry[unique];
            for (var i = 0; i < unique; i++)
                result[i] = items[i];
            return new(result);
        }

        public bool Contains(Entry entry)
        {
            if (entries.Length == 0)
                return false;
            if (entries.Length == 1)
                return entries[0] == entry;
            _ = FindInsertPosition(entry, out var found);
            return found;
        }

        public bool ContainsReadOnlyMark() =>
            entries.Length > 0 &&
            (entries[0] == ReadOnlyMark || entries.Length > 1 && entries[1] == ReadOnlyMark);

        public EntrySet Add(Entry entry)
        {
            var length = entries.Length;
            if (length == 0)
                return SingletonOrCached(entry);
            if (length == 1)
            {
                var cmp = CompareEntries(entries[0], entry);
                if (cmp == 0)
                    return this;
                var first = cmp < 0 ? entries[0] : entry;
                var second = cmp < 0 ? entry : entries[0];
                return first == OutsideEntry && second == ReadOnlyMark
                    ? UnknownReadOnly
                    : new([first, second]);
            }
            var pos = FindInsertPosition(entry, out var found);
            if (found)
                return this;
            var next = new Entry[length + 1];
            if (pos > 0)
                Array.Copy(entries, 0, next, 0, pos);
            next[pos] = entry;
            if (pos < length)
                Array.Copy(entries, pos, next, pos + 1, length - pos);
            return new(next);
        }

        public EntrySet RemoveReadOnlyMark()
        {
            var length = entries.Length;
            if (length == 0)
                return this;
            int idx;
            if (entries[0] == ReadOnlyMark)
                idx = 0;
            else if (length > 1 && entries[1] == ReadOnlyMark)
                idx = 1;
            else
                return this;
            if (length == 1)
                return Empty;
            if (length == 2)
            {
                var remaining = entries[1 - idx];
                return remaining == OutsideEntry ? Unknown : new([remaining]);
            }
            var next = new Entry[length - 1];
            if (idx == 1)
                next[0] = entries[0];
            Array.Copy(entries, idx + 1, next, idx, length - idx - 1);
            return new(next);
        }

        public EntrySet Union(EntrySet other)
        {
            if (ReferenceEquals(this, other) || other.entries.Length == 0)
                return this;
            if (entries.Length == 0)
                return other;
            if (other.entries.Length == 1)
            {
                return entries.Length == 1 && entries[0] == other.entries[0]
                    ? this
                    : Add(other.entries[0]);
            }
            if (entries.Length == 1)
                return other.Add(entries[0]);
            if (IsSupersetOf(other))
                return this;
            if (other.IsSupersetOf(this))
                return other;
            return Merge(entries, other.entries);
        }

        private bool IsSupersetOf(EntrySet other)
        {
            var a = entries;
            var b = other.entries;
            if (b.Length > a.Length)
                return false;
            var i = 0;
            var j = 0;
            while (i < a.Length && j < b.Length)
            {
                var cmp = CompareEntries(a[i], b[j]);
                if (cmp < 0)
                    i++;
                else if (cmp == 0)
                {
                    i++;
                    j++;
                }
                else
                    return false;
            }
            return j == b.Length;
        }

        private static EntrySet Merge(Entry[] a, Entry[] b)
        {
            var buffer = new Entry[a.Length + b.Length];
            var i = 0;
            var j = 0;
            var k = 0;
            while (i < a.Length && j < b.Length)
            {
                var cmp = CompareEntries(a[i], b[j]);
                if (cmp < 0)
                    buffer[k++] = a[i++];
                else if (cmp > 0)
                    buffer[k++] = b[j++];
                else
                {
                    buffer[k++] = a[i++];
                    j++;
                }
            }
            while (i < a.Length)
                buffer[k++] = a[i++];
            while (j < b.Length)
                buffer[k++] = b[j++];
            if (k == buffer.Length)
                return new(buffer);
            var trimmed = new Entry[k];
            Array.Copy(buffer, 0, trimmed, 0, k);
            return new(trimmed);
        }

        private int FindInsertPosition(Entry entry, out bool found)
        {
            var lo = 0;
            var hi = entries.Length - 1;
            while (lo <= hi)
            {
                var mid = lo + ((hi - lo) >> 1);
                var cmp = CompareEntries(entries[mid], entry);
                if (cmp == 0)
                {
                    found = true;
                    return mid;
                }
                if (cmp < 0)
                    lo = mid + 1;
                else
                    hi = mid - 1;
            }
            found = false;
            return lo;
        }

        public bool Equals(EntrySet? other)
        {
            if (ReferenceEquals(this, other))
                return true;
            if (other is null || hashCode != other.hashCode || entries.Length != other.entries.Length)
                return false;
            for (var i = 0; i < entries.Length; i++)
            {
                if (entries[i] != other.entries[i])
                    return false;
            }
            return true;
        }

        public override bool Equals(object? obj) => obj is EntrySet other && Equals(other);

        public override int GetHashCode() => hashCode;

        public struct Enumerator(Entry[] entries)
        {
            private int index = -1;

            public readonly Entry Current => entries[index];

            public bool MoveNext() => ++index < entries.Length;
        }
    }

    /// <summary>Compact structural key for memoizing <see cref="Follow"/> calls without string allocation.</summary>
    private sealed class CallStateKey : IEquatable<CallStateKey>
    {
        private readonly int functionId;
        private readonly int[] objectIds;
        private readonly EntrySet[] values;
        private readonly int hashCode;

        public CallStateKey(int functionId, int[] objectIds, EntrySet[] values)
        {
            this.functionId = functionId;
            this.objectIds = objectIds;
            this.values = values;
            var hash = new HashCode();
            hash.Add(functionId);
            for (var i = 0; i < objectIds.Length; i++)
            {
                hash.Add(objectIds[i]);
                hash.Add(values[i].GetHashCode());
            }
            hashCode = hash.ToHashCode();
        }

        public bool Equals(CallStateKey? other)
        {
            if (ReferenceEquals(this, other))
                return true;
            if (other is null ||
                hashCode != other.hashCode ||
                functionId != other.functionId ||
                objectIds.Length != other.objectIds.Length)
            {
                return false;
            }
            for (var i = 0; i < objectIds.Length; i++)
            {
                if (objectIds[i] != other.objectIds[i] || !values[i].Equals(other.values[i]))
                    return false;
            }
            return true;
        }

        public override bool Equals(object? obj) => obj is CallStateKey other && Equals(other);

        public override int GetHashCode() => hashCode;
    }

    /// <summary>Tracks exit, break, and continue states during direct structured block evaluation.</summary>
    private struct StructuredFlow
    {
        public State? ExitState;
        public State? BreakState;
        public State? ContinueState;
    }

    /// <summary>Compact bitset worklist popping the lowest pending CFG block ordinal in O(1).</summary>
    private struct BlockWorklist
    {
        private readonly ulong[]? words;
        private ulong single;
        private int minWord;

        public BlockWorklist(int count)
        {
            if (count <= 64)
            {
                single = 1UL;
                words = null;
                minWord = 0;
            }
            else
            {
                single = 0UL;
                words = new ulong[(count + 63) >> 6];
                words[0] = 1UL;
                minWord = 0;
            }
        }

        public void Add(int ordinal)
        {
            if (words is null)
            {
                single |= 1UL << ordinal;
                return;
            }
            var word = ordinal >> 6;
            words[word] |= 1UL << (ordinal & 63);
            if (word < minWord)
                minWord = word;
        }

        public bool TryPopMin(out int ordinal)
        {
            if (words is null)
            {
                if (single == 0UL)
                {
                    ordinal = 0;
                    return false;
                }
                ordinal = BitOperations.TrailingZeroCount(single);
                single &= single - 1UL;
                return true;
            }
            for (var word = minWord; word < words.Length; word++)
            {
                var bits = words[word];
                if (bits == 0UL)
                    continue;
                var bit = BitOperations.TrailingZeroCount(bits);
                words[word] = bits & (bits - 1UL);
                minWord = word;
                ordinal = (word << 6) + bit;
                return true;
            }
            minWord = words.Length;
            ordinal = 0;
            return false;
        }
    }

    /// <summary>What every object holds. Mutated in place within a basic block and cloned at block boundaries.</summary>
    private sealed class State
    {
        private readonly Dictionary<int, EntrySet> contents;

        public State() => contents = [];

        public State(int capacity) => contents = new Dictionary<int, EntrySet>(capacity);

        private State(Dictionary<int, EntrySet> contents) => this.contents = contents;

        public Dictionary<int, EntrySet>.Enumerator GetEnumerator() => contents.GetEnumerator();

        public EntrySet Get(int index) =>
            contents.Count == 0 ? Nothing : contents.GetValueOrDefault(index, Nothing);

        public State Clone() => contents.Count == 0
            ? new State()
            : new State(new Dictionary<int, EntrySet>(contents));

        public void SetInPlace(int index, EntrySet value)
        {
            if (value.IsEmpty)
            {
                if (contents.Count != 0)
                    contents.Remove(index);
            }
            else
            {
                contents[index] = value;
            }
        }

        public void PushPassedOutRoots(List<(object Key, ObjectKind Kind)> objectKeys, Stack<Entry> pending)
        {
            foreach (var (index, value) in contents)
            {
                if (objectKeys[index].Kind is not (ObjectKind.Variable or ObjectKind.CanonicalVariable or ObjectKind.Elsewhere))
                    continue;
                foreach (var item in value)
                    pending.Push(item);
            }
        }

        public void RemoveVariablesOf(CudaAddressAnalysis analysis, IMethodSymbol method)
        {
            if (contents.Count == 0)
                return;
            List<int>? toRemove = null;
            foreach (var key in contents.Keys)
            {
                if (analysis.IsVariableOf(key, method))
                {
                    toRemove ??= [];
                    toRemove.Add(key);
                }
            }
            if (toRemove is null)
                return;
            foreach (ref readonly var key in CollectionsMarshal.AsSpan(toRemove))
                contents.Remove(key);
        }

        public void RemoveAll(HashSet<int> excluded)
        {
            if (contents.Count == 0 || excluded.Count == 0)
                return;
            if (excluded.Count <= contents.Count)
            {
                foreach (var index in excluded)
                    contents.Remove(index);
                return;
            }
            List<int>? toRemove = null;
            foreach (var key in contents.Keys)
            {
                if (excluded.Contains(key))
                {
                    toRemove ??= [];
                    toRemove.Add(key);
                }
            }
            if (toRemove is null)
                return;
            foreach (ref readonly var key in CollectionsMarshal.AsSpan(toRemove))
                contents.Remove(key);
        }

        public State ExtractOnly(HashSet<int> kept)
        {
            var extracted = new State(Math.Min(contents.Count, kept.Count));
            if (kept.Count <= contents.Count)
            {
                foreach (var key in kept)
                {
                    if (contents.TryGetValue(key, out var value))
                        extracted.contents.Add(key, value);
                }
                return extracted;
            }
            foreach (var (key, value) in contents)
            {
                if (kept.Contains(key))
                    extracted.contents.Add(key, value);
            }
            return extracted;
        }

        public void ReplaceAllInPlace(CudaAddressAnalysis analysis, int since)
        {
            if (contents.Count == 0 || since >= analysis.replaced.Count)
                return;
            List<(int Key, EntrySet Value)>? updates = null;
            foreach (var (index, value) in contents)
            {
                var updated = analysis.Current(value, since);
                if (ReferenceEquals(updated, value))
                    continue;
                updates ??= [];
                updates.Add((index, updated));
            }
            if (updates is null)
                return;
            foreach (ref readonly var update in CollectionsMarshal.AsSpan(updates))
                contents[update.Key] = update.Value;
        }

        /// <summary>The objects that can be reached from these.</summary>
        public HashSet<int> Reach(List<int> roots)
        {
            var found = new HashSet<int>(roots.Count);
            var pending = new Stack<int>(roots.Count);
            foreach (ref readonly var root in CollectionsMarshal.AsSpan(roots))
            {
                if (found.Add(root))
                    pending.Push(root);
            }
            while (pending.TryPop(out var index))
            {
                foreach (var item in Get(index))
                {
                    if (found.Add(item.To.Object))
                        pending.Push(item.To.Object);
                }
            }

            return found;
        }

        public void JoinEntryInPlace(int index, EntrySet value)
        {
            if (value.IsEmpty)
                return;
            ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(contents, index, out var exists);
            if (!exists)
            {
                slot = value;
                return;
            }
            if (ReferenceEquals(slot, value))
                return;
            var union = slot!.Union(value);
            if (!ReferenceEquals(union, slot))
                slot = union;
        }

        /// <summary>Merges <paramref name="other"/> into this state; returns true if any entry changed.</summary>
        public bool JoinInPlace(State other)
        {
            if (ReferenceEquals(this, other) || other.contents.Count == 0)
                return false;
            if (contents.Count == 0)
            {
                contents.EnsureCapacity(other.contents.Count);
                foreach (var (index, value) in other.contents)
                    contents.Add(index, value);
                return true;
            }
            var changed = false;
            foreach (var (index, value) in other.contents)
            {
                ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(contents, index, out var exists);
                if (!exists)
                {
                    slot = value;
                    changed = true;
                    continue;
                }
                if (ReferenceEquals(slot, value))
                    continue;
                var union = slot!.Union(value);
                if (!ReferenceEquals(union, slot))
                {
                    slot = union;
                    changed = true;
                }
            }
            return changed;
        }

        public CallStateKey CreateKey(int functionId)
        {
            var count = contents.Count;
            if (count == 0)
                return new CallStateKey(functionId, [], []);
            var objectIds = new int[count];
            var values = new EntrySet[count];
            var pos = 0;
            foreach (var (key, value) in contents)
            {
                objectIds[pos] = key;
                values[pos] = value;
                pos++;
            }
            if (count == 2)
            {
                if (objectIds[0] > objectIds[1])
                {
                    (objectIds[0], objectIds[1]) = (objectIds[1], objectIds[0]);
                    (values[0], values[1]) = (values[1], values[0]);
                }
            }
            else if (count > 2)
            {
                Array.Sort(objectIds, values);
            }
            return new CallStateKey(functionId, objectIds, values);
        }
    }
}
