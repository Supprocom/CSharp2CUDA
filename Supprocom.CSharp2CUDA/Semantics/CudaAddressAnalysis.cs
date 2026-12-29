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

    private const int ParallelStructuredBodyMinFunctions = 12;
    private const int ParallelStructuredBodyMinOps = 2048;
    private const int ParallelControlFlowGraphMinCount = 4;
    private const int ParallelGlobalMinCount = 4;
    private const int ParallelGlobalMinOps = 1024;

    private static readonly int InnerParallelDegree = Math.Max(1, Environment.ProcessorCount / 2);
    private static class ParallelConfig
    {
        public static readonly ParallelOptions Inner = new()
        {
            MaxDegreeOfParallelism = InnerParallelDegree
        };
    }
    private static readonly Target Outside = new(Elsewhere, string.Empty, false);
    private static readonly Entry OutsideEntry = new(string.Empty, Outside);
    private static readonly EntrySet Nothing = EntrySet.Empty;
    private static readonly Entry ReadOnlyMark = new(string.Empty, new Target(ReadOnlyMemory, string.Empty, false));
    private static readonly EntrySet ReadOnlyOnly = EntrySet.Singleton(ReadOnlyMark);
    private static readonly Entry NullMark = new(string.Empty, new Target(NullPointer, string.Empty, false));
    private static readonly EntrySet NullOnly = EntrySet.Singleton(NullMark);
    private static readonly EntrySet Unknown = EntrySet.Singleton(OutsideEntry);
    private static readonly EntrySet UnknownReadOnly = EntrySet.FromSortedPair(OutsideEntry, ReadOnlyMark);
    private static readonly EntrySet UnknownNull = EntrySet.FromSortedPair(OutsideEntry, NullMark);
    private static readonly EntrySet UnknownReadOnlyNull = EntrySet.FromSortedTriple(OutsideEntry, ReadOnlyMark, NullMark);
    private static readonly List<Operand> EmptyOperands = [];
    private static readonly Dictionary<SyntaxNode, CudaLocalArrayUse> EmptyLocalArrays = new(SyntaxNodeReferenceComparer.Instance);

    private readonly List<ObjectKey> keys =
        [
            new(string.Empty, ObjectKind.Elsewhere, -1),
            new(string.Empty, ObjectKind.ReadOnly, -1),
            new(string.Empty, ObjectKind.UnknownArray, -1),
            new(string.Empty, ObjectKind.NullPointer, -1)
        ];
    private readonly SharedAnalysisCaches? sharedCaches;

    private Dictionary<(object Key, ObjectKind Kind), int>? objects;
    private Dictionary<ISymbol, int>? variableObjects;
    private Dictionary<ISymbol, int>? variableObjectsByRef;
    private Dictionary<ISymbol, int>? instanceObjects;
    private Dictionary<ISymbol, int>? returnedObjects;
    private Dictionary<IMethodSymbol, int>? functionObjects;
    private Dictionary<IMethodSymbol, int>? functionObjectsByRef;
    private Dictionary<SyntaxNode, int>? bufferObjects;
    private Dictionary<(IMethodSymbol, CaptureId), int>? capturedValueObjects;
    private Dictionary<(IMethodSymbol, CaptureId), int>? capturedPlaceObjects;
    private List<EntrySet?>? pointerSets;
    private List<int>? canonicalVariables;
    private List<int>? canonicalBuffers;
    private List<int>? canonicalTemporaries;
    private List<int>? canonicalOthers;
    private List<ArrayPut>? arrayPuts;
    private Dictionary<IMethodSymbol, ControlFlowGraph>? graphs;
    private Dictionary<IMethodSymbol, StructuredBodyInfo?>? structuredBodies;
    private Dictionary<IMethodSymbol, StructuredBodyInfo?>? structuredBodiesByRef;
    private Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)>? structuredStack;
    private Dictionary<SyntaxNode, ControlFlowGraph>? initializerGraphs;
    private Dictionary<CallStateKey, CallResult>? calls;
    private HashSet<IMethodSymbol>? entered;
    private HashSet<IMethodSymbol>? enteredByRef;
    private HashSet<IMethodSymbol>? running;
    private HashSet<Location>? reported;
    private List<Diagnostic>? unfollowed;
    private Dictionary<int, CudaLocalArrayUse>? arrays;
    private Dictionary<SyntaxNode, CudaLocalArrayUse>? uses;
    private Dictionary<INamedTypeSymbol, bool>? explicitLayoutCache;
    private Dictionary<INamedTypeSymbol, bool>? explicitLayoutByRef;
    private Dictionary<ITypeSymbol, bool>? canHoldCache;
    private Dictionary<ITypeSymbol, bool>? canHoldByRef;
    private Dictionary<ITypeSymbol, bool>? canHoldPointerOrArrayCache;
    private Dictionary<ITypeSymbol, bool>? canHoldPointerOrArrayByRef;
    private Dictionary<IMethodSymbol, bool>? pureScalarCalleeCache;
    private Dictionary<IMethodSymbol, bool>? pureScalarCalleeByRef;
    private Dictionary<IMethodSymbol, PureScalarCallInfo>? pureScalarCallsByRef;
    private Dictionary<IMethodSymbol, ResolvedCallInfo>? resolvedCallsByRef;
    private Dictionary<IMethodSymbol, ResolvedCallInfo>? resolvedCallsBySymbol;
    private Dictionary<CudaFunctionPlan, FunctionParamInfo>? functionParamInfos;
    private List<(Diagnostic Diagnostic, bool IsUnfollowed)>? orderedDiagnostics;

    private CudaAddressAnalysis(
        CudaEmissionPlan plan,
        ImmutableArray<Diagnostic>.Builder diagnostics,
        SharedAnalysisCaches sharedCaches)
        : this(plan, diagnostics)
    {
        this.sharedCaches = sharedCaches;
    }

    /// <summary>What holds each array that a function makes, by the expression that makes it.</summary>
    public IReadOnlyDictionary<SyntaxNode, CudaLocalArrayUse> LocalArrays => uses ?? EmptyLocalArrays;

    /// <summary>Diagnostics for bodies that had no control flow graph and could not be analyzed.</summary>
    public ImmutableArray<Diagnostic> UnfollowedDiagnostics => unfollowed is null ? [] : [.. unfollowed];

    private State state = new();
    private CudaFunctionPlan frame = null!;
    private int currentOriginalMethodId = -1;
    private HashSet<ILocalSymbol>? currentEscapedLocals;
    private Stack<IOperation>? pureScalarStack;
    private HashSet<IMethodSymbol>? pureScalarVisiting;
    private HashSet<ITypeSymbol>? typeWalkSeen;

    public void Analyze()
    {
        PrebuildGraphs();
        if (!TryAnalyzeGlobalsInParallel())
            AnalyzeFunctions(true);
        AnalyzeFunctions(false);
    }

    private void PrebuildGraphs()
    {
        var functions = plan.Functions;
        if (functions.Length < ParallelControlFlowGraphMinCount || InnerParallelDegree <= 1)
            return;
        List<CudaFunctionPlan>? structuredWork = null;
        HashSet<IMethodSymbol>? structuredSeen = null;
        List<(CudaFunctionPlan Function, SyntaxNode Member)>? cfgWork = null;
        HashSet<SyntaxNode>? seenMembers = null;

        CollectPrebuildWork(functions, ref structuredWork, ref structuredSeen, ref cfgWork, ref seenMembers);
        if (structuredWork is not null)
            PrebuildStructuredBodies(structuredWork, ref cfgWork, ref seenMembers);
        if (cfgWork is not null)
            PrebuildControlFlowGraphs(cfgWork);
    }

    private void CollectPrebuildWork(
        ImmutableArray<CudaFunctionPlan> functions,
        ref List<CudaFunctionPlan>? structuredWork,
        ref HashSet<IMethodSymbol>? structuredSeen,
        ref List<(CudaFunctionPlan Function, SyntaxNode Member)>? cfgWork,
        ref HashSet<SyntaxNode>? seenMembers)
    {
        foreach (var function in functions)
        {
            if (function.IsExternal || function.HasAsmAttribute || function.Syntax.IsRecordConstructor)
                continue;
            if (IsPureScalarCallee(function))
                continue;
            if (TryQueueStructuredBody(function, ref structuredWork, ref structuredSeen))
                continue;
            if (FindEnclosingMember(function.Syntax.Node) is { } member && AddSeenMember(ref seenMembers, member))
            {
                cfgWork ??= [];
                cfgWork.Add((function, member));
            }
        }
    }

    private static bool AddSeenMember(ref HashSet<SyntaxNode>? seenMembers, SyntaxNode member)
    {
        seenMembers ??= new HashSet<SyntaxNode>(SyntaxNodeReferenceComparer.Instance);
        return seenMembers.Add(member);
    }

    private bool TryQueueStructuredBody(
        CudaFunctionPlan function,
        ref List<CudaFunctionPlan>? structuredWork,
        ref HashSet<IMethodSymbol>? structuredSeen)
    {
        if (moduleHasInlineArrays ||
            function.IsConstructor ||
            function.IsClosureFunction ||
            function.Syntax.InitializedRecord is not null)
        {
            return false;
        }
        var symbol = function.Symbol.OriginalDefinition;
        if (TryGetCachedStructuredBody(symbol, out var cached))
            return cached is not null;
        structuredSeen ??= new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        if (!structuredSeen.Add(symbol))
            return true;
        var features = function.Syntax.GetFeatures(function.Model);
        if (features.HasClosureOrDelegate || features.HasUserGoto)
        {
            SetCachedStructuredBody(symbol, null);
            return false;
        }
        structuredWork ??= [];
        structuredWork.Add(function);
        return true;
    }

    private static bool ShouldParallelizeStructuredBodies(List<CudaFunctionPlan> structuredWork)
    {
        if (structuredWork.Count < ParallelStructuredBodyMinFunctions)
            return false;
        var structuredOps = 0;
        foreach (ref readonly var function in CollectionsMarshal.AsSpan(structuredWork))
        {
            structuredOps += function.Syntax.GetBodyOperations(function.Model).Length;
            if (structuredOps >= ParallelStructuredBodyMinOps)
                return true;
        }
        return false;
    }

    private void PrebuildStructuredBodies(
        List<CudaFunctionPlan> structuredWork,
        ref List<(CudaFunctionPlan Function, SyntaxNode Member)>? cfgWork,
        ref HashSet<SyntaxNode>? seenMembers)
    {
        if (structuredWork.Count == 0)
            return;
        if (ShouldParallelizeStructuredBodies(structuredWork))
        {
            var built = new StructuredBodyInfo?[structuredWork.Count];
            Parallel.For(
                0,
                structuredWork.Count,
                ParallelConfig.Inner,
                static () => new Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)>(64),
                (index, _, stack) =>
                {
                    built[index] = ComputeStructuredBody(structuredWork[index], stack);
                    return stack;
                },
                static stack => stack.Clear());
            for (var index = 0; index < structuredWork.Count; index++)
                RecordPrebuiltStructuredBody(structuredWork[index], built[index], ref cfgWork, ref seenMembers);
            return;
        }
        var sequentialStack = structuredStack ??= new Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)>();
        foreach (ref readonly var function in CollectionsMarshal.AsSpan(structuredWork))
        {
            var info = ComputeStructuredBody(function, sequentialStack);
            RecordPrebuiltStructuredBody(function, info, ref cfgWork, ref seenMembers);
        }
    }

    private void RecordPrebuiltStructuredBody(
        CudaFunctionPlan function,
        StructuredBodyInfo? info,
        ref List<(CudaFunctionPlan Function, SyntaxNode Member)>? cfgWork,
        ref HashSet<SyntaxNode>? seenMembers)
    {
        SetCachedStructuredBody(function.Symbol.OriginalDefinition, info);
        if (info is null &&
            FindEnclosingMember(function.Syntax.Node) is { } member &&
            AddSeenMember(ref seenMembers, member))
        {
            cfgWork ??= [];
            cfgWork.Add((function, member));
        }
    }

    private void PrebuildControlFlowGraphs(List<(CudaFunctionPlan Function, SyntaxNode Member)> work)
    {
        if (work.Count == 0)
            return;
        if (work.Count < ParallelControlFlowGraphMinCount)
        {
            foreach (ref readonly var item in CollectionsMarshal.AsSpan(work))
            {
                var (declared, root) = BuildRootGraph(item.Function, item.Member);
                RecordBuiltGraph(declared, root);
            }
            return;
        }
        var built = new (IMethodSymbol? Declared, ControlFlowGraph? Graph)[work.Count];
        Parallel.For(0, work.Count, ParallelConfig.Inner, index =>
            built[index] = BuildRootGraph(work[index].Function, work[index].Member));
        foreach (var (declared, root) in built)
            RecordBuiltGraph(declared, root);
    }

    private void RecordBuiltGraph(IMethodSymbol? declared, ControlFlowGraph? root)
    {
        if (root is null)
            return;
        if (declared is not null)
        {
            graphs ??= new Dictionary<IMethodSymbol, ControlFlowGraph>(SymbolEqualityComparer.Default);
            graphs[declared] = root;
        }
        AddNestedGraphs(root);
    }

    private bool TryAnalyzeGlobalsInParallel()
    {
        if (moduleHasInlineArrays || InnerParallelDegree <= 1 || CountGlobalCandidates() < ParallelGlobalMinCount)
            return false;
        var globals = CollectParallelGlobalCandidates(out var pureGlobals, out var hasBlockingFeature);
        if (hasBlockingFeature || globals.Count < ParallelGlobalMinCount || !ShouldParallelizeGlobals(globals))
            return false;

        if (pureGlobals is not null)
        {
            foreach (ref readonly var pureGlobal in CollectionsMarshal.AsSpan(pureGlobals))
                MarkEntered(pureGlobal);
        }
        var shared = new SharedAnalysisCaches(
            graphs,
            structuredBodies,
            structuredBodiesByRef,
            pureScalarCalleeCache,
            pureScalarCalleeByRef);
        var workers = new CudaAddressAnalysis[globals.Count];
        Parallel.For(0, globals.Count, ParallelConfig.Inner, index =>
        {
            var worker = new CudaAddressAnalysis(plan, diagnostics, shared);
            worker.AnalyzeEntryFunction(globals[index]);
            workers[index] = worker;
        });
        MergeParallelGlobalWorkers(globals, workers);
        return true;
    }

    private int CountGlobalCandidates()
    {
        if (plan.Functions.Length < ParallelGlobalMinCount)
            return 0;
        var count = 0;
        foreach (var function in plan.Functions)
        {
            if (function.IsExternal || function.HasAsmAttribute ||
                function.Kind != CudaFunctionKind.Global || IsEntered(function.Symbol))
            {
                continue;
            }
            count++;
            if (count >= ParallelGlobalMinCount)
                return count;
        }
        return count;
    }

    private List<CudaFunctionPlan> CollectParallelGlobalCandidates(
        out List<IMethodSymbol>? pureGlobals,
        out bool hasBlockingFeature)
    {
        pureGlobals = null;
        hasBlockingFeature = false;
        var globals = new List<CudaFunctionPlan>();
        foreach (var function in plan.Functions)
        {
            if (function.IsExternal || function.HasAsmAttribute)
                continue;
            if (function.Syntax.InitializedRecord is not null ||
                function.Syntax.GetFeatures(function.Model).HasLocalArrayCreation)
            {
                hasBlockingFeature = true;
                return globals;
            }
            if (function.Kind != CudaFunctionKind.Global || IsEntered(function.Symbol))
                continue;
            if (IsPureScalarCallee(function))
            {
                pureGlobals ??= [];
                pureGlobals.Add(function.Symbol);
                continue;
            }
            globals.Add(function);
        }
        return globals;
    }

    private bool ShouldParallelizeGlobals(List<CudaFunctionPlan> globals)
    {
        var uniqueFunctions = new HashSet<CudaFunctionPlan>(ReferenceEqualityComparer.Instance);
        var uniqueOps = 0;
        var totalWorkerOps = 0;
        var maxWorkerOps = 0;
        var queue = new Queue<CudaFunctionPlan>();
        var visited = new HashSet<CudaFunctionPlan>(ReferenceEqualityComparer.Instance);

        foreach (ref readonly var global in CollectionsMarshal.AsSpan(globals))
        {
            var workerOps = MeasureReachableOps(global, uniqueFunctions, ref uniqueOps, visited, queue);
            totalWorkerOps += workerOps;
            if (workerOps > maxWorkerOps)
                maxWorkerOps = workerOps;
        }

        return uniqueOps >= ParallelGlobalMinOps &&
            (long)maxWorkerOps * 5 <= (long)uniqueOps * 4 &&
            totalWorkerOps <= uniqueOps * 2;
    }

    private int MeasureReachableOps(
        CudaFunctionPlan root,
        HashSet<CudaFunctionPlan> uniqueFunctions,
        ref int uniqueOps,
        HashSet<CudaFunctionPlan> visited,
        Queue<CudaFunctionPlan> queue)
    {
        visited.Clear();
        queue.Clear();
        var workerOps = 0;
        if (visited.Add(root))
            queue.Enqueue(root);
        while (queue.TryDequeue(out var current))
        {
            var ops = current.Syntax.GetBodyOperations(current.Model).Length;
            workerOps += ops;
            if (uniqueFunctions.Add(current))
                uniqueOps += ops;
            foreach (var site in current.Syntax.GetCallSites(current.Model))
            {
                var resolved = plan.ResolveMethod(site.TargetMethod, current);
                if (!TryGetBodyResolved(resolved, out var callee) || IsPureScalarCallee(callee))
                    continue;
                if (visited.Add(callee))
                    queue.Enqueue(callee);
            }
        }
        return workerOps;
    }

    private void MergeParallelGlobalWorkers(List<CudaFunctionPlan> globals, CudaAddressAnalysis[] workers)
    {
        for (var index = 0; index < globals.Count; index++)
        {
            if (IsEntered(globals[index].Symbol))
                continue;
            var worker = workers[index];
            if (worker.orderedDiagnostics is { Count: > 0 } emitted)
            {
                foreach (ref readonly var item in CollectionsMarshal.AsSpan(emitted))
                {
                    if (!TryMarkReported(item.Diagnostic.Location))
                        continue;
                    if (item.IsUnfollowed)
                    {
                        unfollowed ??= [];
                        unfollowed.Add(item.Diagnostic);
                    }
                    else
                    {
                        diagnostics.Add(item.Diagnostic);
                    }
                }
            }
            if (worker.entered is not null)
            {
                foreach (var symbol in worker.entered)
                    MarkEntered(symbol);
            }
        }
    }

    private void AnalyzeFunctions(bool globals)
    {
        foreach (var function in plan.Functions)
        {
            if (function.IsExternal || function.HasAsmAttribute ||
                (function.Kind == CudaFunctionKind.Global) != globals ||
                IsEntered(function.Symbol))
            {
                continue;
            }
            if (IsPureScalarCallee(function))
            {
                MarkEntered(function.Symbol);
                continue;
            }
            AnalyzeEntryFunction(function);
        }
    }

    private void AnalyzeEntryFunction(CudaFunctionPlan function)
    {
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

    private bool IsEntered(IMethodSymbol symbol) =>
        enteredByRef is not null && enteredByRef.Contains(symbol) ||
        entered is not null && entered.Contains(symbol);

    private void MarkEntered(IMethodSymbol symbol)
    {
        enteredByRef ??= new HashSet<IMethodSymbol>(ReferenceEqualityComparer.Instance);
        if (enteredByRef.Add(symbol))
        {
            entered ??= new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
            entered.Add(symbol);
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
        if (running is { Count: > 0 } && running.Contains(symbol))
            return Unknown;
        if (IsPureScalarCallee(function) &&
            ((!moduleHasInlineArrays && !CanHold(symbol.ReturnType)) ||
             (instance.IsEmpty && AllEmpty(arguments))))
        {
            MarkEntered(symbol);
            return Nothing;
        }
        MarkEntered(symbol);
        // A method sees only what it can reach from what it is given, so calls that agree there are followed once.
        // A local function or lambda also sees the variables that it captures, so it gets everything.
        var captures = symbol.MethodKind is MethodKind.LocalFunction or MethodKind.AnonymousFunction;
        if (!captures &&
            !moduleHasInlineArrays &&
            instance.IsEmpty &&
            !state.HasElsewhere &&
            (frame is null ||
             !ReferenceEquals(frame.Symbol.OriginalDefinition, symbol.OriginalDefinition) &&
             !SymbolEqualityComparer.Default.Equals(frame.Symbol.OriginalDefinition, symbol.OriginalDefinition)) &&
            AllGlobalOrMarkOnly(arguments))
        {
            return RunGlobalOnly(function, arguments);
        }
        state.RemoveVariablesOf(this, symbol);
        var roots = BindCallArguments(symbol, instance, arguments);
        return !captures && !moduleHasInlineArrays
            ? RunCanonical(function, roots)
            : RunDirect(function, roots, captures);
    }

    private EntrySet RunGlobalOnly(CudaFunctionPlan function, IReadOnlyList<EntrySet> arguments)
    {
        var info = GetFunctionParamInfo(function);
        var key = BuildGlobalOnlyCallKey(info, arguments, out var nonEmptyCount);
        if (calls is not null && calls.TryGetValue(key, out var cached))
        {
            ReplayCachedInlineArrayEffects(cached);
            if (cached.ArrayPuts.Length > 0)
                ReplayArrayPuts(cached.ArrayPuts, null);
            state.JoinInPlace(cached.State);
            return cached.Returned;
        }

        var calleeState = new State(nonEmptyCount);
        key.PopulateState(calleeState);
        var caller = state;
        state = calleeState;
        var result = FollowMiss(function, info.OriginalMethodId, key);
        if (result.ArrayPuts.Length > 0)
            ReplayArrayPuts(result.ArrayPuts, null);
        caller.JoinInPlace(result.State);
        state = caller;
        return result.Returned;
    }

    private FunctionParamInfo GetFunctionParamInfo(CudaFunctionPlan function)
    {
        if (functionParamInfos is not null && functionParamInfos.TryGetValue(function, out var info))
            return info;
        var symbol = function.Symbol;
        var original = symbol.OriginalDefinition;
        var parameters = original.Parameters;
        var count = parameters.Length;
        int[] varIds = count == 0 ? [] : new int[count];
        bool[] readOnly = count == 0 ? [] : new bool[count];
        var ascending = true;
        var prevId = -1;
        for (var index = 0; index < count; index++)
        {
            var parameter = parameters[index];
            var varId = Variable(parameter);
            varIds[index] = varId;
            if (varId <= prevId)
                ascending = false;
            prevId = varId;
            readOnly[index] = parameter.RefKind == RefKind.None &&
                plan.HasAttribute(parameter, CudaEmissionPlan.ReadOnlyAttributeName);
        }
        info = new FunctionParamInfo(
            FunctionObject(symbol),
            FunctionObject(original),
            varIds,
            readOnly,
            ascending);
        functionParamInfos ??= new Dictionary<CudaFunctionPlan, FunctionParamInfo>(ReferenceEqualityComparer.Instance);
        functionParamInfos.Add(function, info);
        return info;
    }

    private static CallStateKey BuildGlobalOnlyCallKey(
        FunctionParamInfo info,
        IReadOnlyList<EntrySet> arguments,
        out int nonEmptyCount)
    {
        var varIds = info.ParameterVarIds;
        var readOnly = info.ParameterReadOnly;
        var limit = Math.Min(varIds.Length, arguments.Count);
        var count = 0;
        for (var index = 0; index < limit; index++)
        {
            if (readOnly[index] || !arguments[index].IsEmpty)
                count++;
        }
        nonEmptyCount = count;
        if (count == 0)
            return new CallStateKey(info.FunctionId, [], []);
        var objectIds = new int[count];
        var values = new EntrySet[count];
        var pos = 0;
        for (var index = 0; index < limit; index++)
        {
            var value = readOnly[index] ? arguments[index].Add(ReadOnlyMark) : arguments[index];
            if (value.IsEmpty)
                continue;
            objectIds[pos] = varIds[index];
            values[pos] = value;
            pos++;
        }
        if (!info.IdsStrictlyAscending)
            SortKeyArrays(objectIds, values);
        return new CallStateKey(info.FunctionId, objectIds, values);
    }

    private static void SortKeyArrays(int[] objectIds, EntrySet[] values)
    {
        if (objectIds.Length == 2)
        {
            if (objectIds[0] > objectIds[1])
            {
                (objectIds[0], objectIds[1]) = (objectIds[1], objectIds[0]);
                (values[0], values[1]) = (values[1], values[0]);
            }
        }
        else if (objectIds.Length > 2)
        {
            Array.Sort(objectIds, values);
        }
    }

    private static bool IsGlobalOrMarkOnly(EntrySet value) => !value.HasDynamicObject;

    private static bool AllGlobalOrMarkOnly(IReadOnlyList<EntrySet> values)
    {
        for (var index = 0; index < values.Count; index++)
        {
            if (!IsGlobalOrMarkOnly(values[index]))
                return false;
        }
        return true;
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
        if (calls is not null && calls.TryGetValue(key, out var result))
        {
            ReplayCachedInlineArrayEffects(result);
            return result;
        }

        return FollowMiss(function, FunctionObject(symbol.OriginalDefinition), key);
    }

    private CallResult FollowMiss(CudaFunctionPlan function, int originalMethodId, CallStateKey key)
    {
        var symbol = function.Symbol;
        var since = replaced.Count;
        var writtenSince = writtenPlaces.Count;
        var memorySince = memoryWriteCount;
        var arrayPutsSince = arrayPuts?.Count ?? 0;
        var caller = frame;
        var callerOriginalId = currentOriginalMethodId;
        frame = function;
        currentOriginalMethodId = originalMethodId;
        running ??= new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        running.Add(symbol);
        var exit = Body(function);
        running.Remove(symbol);
        frame = caller;
        currentOriginalMethodId = callerOriginalId;
        var returned = !exit.IsEmpty && TryGetReturnedObject(symbol, out var returnedId)
            ? exit.Get(returnedId)
            : Nothing;
        exit.RemoveVariablesOf(this, symbol);
        FindPassedOut(symbol.OriginalDefinition, exit, returned);
        ArrayPut[] puts = [];
        if (arrayPuts is not null && arrayPuts.Count > arrayPutsSince)
        {
            puts = SliceDistinct(arrayPuts, arrayPutsSince);
            arrayPuts.RemoveRange(arrayPutsSince, arrayPuts.Count - arrayPutsSince);
        }
        var result = new CallResult(
            exit,
            returned,
            moduleHasInlineArrays ? SliceDistinct(replaced, since) : [],
            moduleHasInlineArrays ? SliceDistinct(writtenPlaces, writtenSince) : [],
            moduleHasInlineArrays && memoryWriteCount > memorySince,
            puts);
        calls ??= [];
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

        var methodId = FunctionObject(symbol);
        var originalMethodId = FunctionObject(symbol.OriginalDefinition);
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
                if (targetObj < FirstDynamicObject || rootSet.Contains(targetObj) ||
                    IsOwnedByCallee(targetObj, methodId, originalMethodId, symbol))
                {
                    continue;
                }
                var canon = AllocateCanonical(
                    keys[targetObj].Kind, ref nextVar, ref nextBuf, ref nextTemp, ref nextOther);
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
                GetCanonical(ref canonicalVariables, nextVar++, ObjectKind.CanonicalVariable),
            ObjectKind.Buffer or ObjectKind.CanonicalBuffer =>
                GetCanonical(ref canonicalBuffers, nextBuf++, ObjectKind.CanonicalBuffer),
            ObjectKind.Temporary or ObjectKind.CanonicalTemporary =>
                GetCanonical(ref canonicalTemporaries, nextTemp++, ObjectKind.CanonicalTemporary),
            _ => GetCanonical(ref canonicalOthers, nextOther++, ObjectKind.CanonicalOther)
        };

    private int GetCanonical(ref List<int>? pool, int ordinal, ObjectKind kind)
    {
        pool ??= [];
        while (pool.Count <= ordinal)
        {
            var index = keys.Count;
            keys.Add(new ObjectKey(string.Empty, kind, -1));
            pool.Add(index);
        }
        return pool[ordinal];
    }

    private bool IsOwnedByCallee(int obj, int methodId, int originalMethodId, IMethodSymbol symbol)
    {
        var entry = keys[obj];
        return entry.Kind switch
        {
            ObjectKind.Buffer => arrays is not null && arrays.TryGetValue(obj, out var use) &&
                (ReferenceEquals(use.Owner, symbol.OriginalDefinition) ||
                 SymbolEqualityComparer.Default.Equals(use.Owner, symbol.OriginalDefinition)),
            ObjectKind.Variable or ObjectKind.Instance => entry.OwnerId == originalMethodId,
            ObjectKind.Temporary or ObjectKind.Returned or ObjectKind.CapturedValue or ObjectKind.CapturedPlace =>
                entry.OwnerId == methodId,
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

    private bool TryGetCachedPureScalar(IMethodSymbol symbol, out bool cached)
    {
        if (sharedCaches is not null)
        {
            if (sharedCaches.PureScalarCalleesByRef is { } sharedByRef &&
                sharedByRef.TryGetValue(symbol, out cached))
            {
                return true;
            }
            if (sharedCaches.PureScalarCallees is { } sharedBySymbol &&
                sharedBySymbol.TryGetValue(symbol, out cached))
            {
                return true;
            }
        }
        if (pureScalarCalleeByRef is not null && pureScalarCalleeByRef.TryGetValue(symbol, out cached))
            return true;
        if (pureScalarCalleeCache is not null && pureScalarCalleeCache.TryGetValue(symbol, out cached))
        {
            pureScalarCalleeByRef ??= new Dictionary<IMethodSymbol, bool>(ReferenceEqualityComparer.Instance);
            pureScalarCalleeByRef[symbol] = cached;
            return true;
        }
        cached = false;
        return false;
    }

    private void SetCachedPureScalar(IMethodSymbol symbol, bool value)
    {
        pureScalarCalleeCache ??= new Dictionary<IMethodSymbol, bool>(SymbolEqualityComparer.Default);
        pureScalarCalleeCache[symbol] = value;
        pureScalarCalleeByRef ??= new Dictionary<IMethodSymbol, bool>(ReferenceEqualityComparer.Instance);
        pureScalarCalleeByRef[symbol] = value;
    }

    private bool IsPureScalarCallee(CudaFunctionPlan function)
    {
        var symbol = function.Symbol;
        if (TryGetCachedPureScalar(symbol, out var cached))
            return cached;
        if (!HasPureScalarSignature(function))
        {
            SetCachedPureScalar(symbol, false);
            return false;
        }
        var visiting = pureScalarVisiting ??= new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        visiting.Clear();
        var hitCycle = false;
        return CheckPureScalarCallee(function, visiting, ref hitCycle);
    }

    private bool CheckPureScalarCallee(
        CudaFunctionPlan function,
        HashSet<IMethodSymbol> visiting,
        ref bool hitCycle)
    {
        var symbol = function.Symbol;
        if (TryGetCachedPureScalar(symbol, out var cached))
            return cached;
        if (!HasPureScalarSignature(function))
        {
            SetCachedPureScalar(symbol, false);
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
            SetCachedPureScalar(symbol, result);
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
            (!IsPureScalarSpecialType(symbol.ReturnType.SpecialType) &&
             (CanHoldPointerOrArray(symbol.ReturnType) || HoldsInlineArray(symbol.ReturnType))))
        {
            return false;
        }
        foreach (var parameter in symbol.Parameters)
        {
            if (parameter.RefKind != RefKind.None ||
                (!IsPureScalarSpecialType(parameter.Type.SpecialType) &&
                 (CanHoldPointerOrArray(parameter.Type) || HoldsInlineArray(parameter.Type))) ||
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
        var pending = pureScalarStack ??= new Stack<IOperation>();
        var stackBase = pending.Count;
        pending.Push(root);
        while (pending.Count > stackBase)
        {
            var operation = pending.Pop();
            if (operation.Type is { } operationType &&
                !IsPureScalarSpecialType(operationType.SpecialType) &&
                (CanHoldPointerOrArray(operationType) || HoldsInlineArray(operationType)))
            {
                TrimStack(pending, stackBase);
                return false;
            }
            if (!TryVisitPureScalarNode(operation, pending, function, visiting, ref hitCycle))
            {
                TrimStack(pending, stackBase);
                return false;
            }
        }
        return true;
    }

    private static void TrimStack(Stack<IOperation> stack, int targetCount)
    {
        while (stack.Count > targetCount)
            _ = stack.Pop();
    }

    private bool TryVisitPureScalarNode(
        IOperation operation,
        Stack<IOperation> pending,
        CudaFunctionPlan function,
        HashSet<IMethodSymbol> visiting,
        ref bool hitCycle)
    {
        switch (operation.Kind)
        {
            case OperationKind.Literal:
            case OperationKind.DefaultValue:
            case OperationKind.Discard:
            case OperationKind.SizeOf:
            case OperationKind.Empty:
            case OperationKind.Branch:
                return true;
            case OperationKind.LocalReference:
                return ((ILocalReferenceOperation)operation).Local.RefKind == RefKind.None;
            case OperationKind.ParameterReference:
                return ((IParameterReferenceOperation)operation).Parameter.RefKind == RefKind.None;
            case OperationKind.ExpressionStatement:
                pending.Push(((IExpressionStatementOperation)operation).Operation);
                return true;
            case OperationKind.Parenthesized:
                pending.Push(((IParenthesizedOperation)operation).Operand);
                return true;
            case OperationKind.Argument:
                var argument = (IArgumentOperation)operation;
                if (argument.Parameter is { RefKind: not RefKind.None })
                    return false;
                pending.Push(argument.Value);
                return true;
            default:
                return TryVisitPureScalarOperator(operation, pending, function, visiting, ref hitCycle);
        }
    }

    private bool TryVisitPureScalarOperator(
        IOperation operation,
        Stack<IOperation> pending,
        CudaFunctionPlan function,
        HashSet<IMethodSymbol> visiting,
        ref bool hitCycle)
    {
        switch (operation.Kind)
        {
            case OperationKind.Binary:
                var binary = (IBinaryOperation)operation;
                if (binary.OperatorMethod is not null)
                    return false;
                pending.Push(binary.RightOperand);
                pending.Push(binary.LeftOperand);
                return true;
            case OperationKind.Unary:
                var unary = (IUnaryOperation)operation;
                if (unary.OperatorMethod is not null)
                    return false;
                pending.Push(unary.Operand);
                return true;
            case OperationKind.Conversion:
                var conversion = (IConversionOperation)operation;
                if (conversion.OperatorMethod is not null ||
                    (CudaEmissionPlan.IsTupleType(conversion.Operand.Type) && HasImplicitCall(conversion, function.Model)))
                {
                    return false;
                }
                pending.Push(conversion.Operand);
                return true;
            case OperationKind.SimpleAssignment:
                var assignment = (ISimpleAssignmentOperation)operation;
                pending.Push(assignment.Value);
                pending.Push(assignment.Target);
                return true;
            case OperationKind.CompoundAssignment:
                return TryVisitPureScalarCompound((ICompoundAssignmentOperation)operation, pending);
            case OperationKind.Increment:
            case OperationKind.Decrement:
                var increment = (IIncrementOrDecrementOperation)operation;
                if (increment.OperatorMethod is not null)
                    return false;
                pending.Push(increment.Target);
                return true;
            default:
                return TryVisitPureScalarMemberOrCall(operation, pending, function, visiting, ref hitCycle);
        }
    }

    private static bool TryVisitPureScalarCompound(ICompoundAssignmentOperation compound, Stack<IOperation> pending)
    {
        if (compound.OperatorMethod is not null ||
            compound.InConversion.MethodSymbol is not null ||
            compound.OutConversion.MethodSymbol is not null)
        {
            return false;
        }
        pending.Push(compound.Value);
        pending.Push(compound.Target);
        return true;
    }

    private bool TryVisitPureScalarMemberOrCall(
        IOperation operation,
        Stack<IOperation> pending,
        CudaFunctionPlan function,
        HashSet<IMethodSymbol> visiting,
        ref bool hitCycle)
    {
        switch (operation.Kind)
        {
            case OperationKind.FieldReference:
                var fieldRef = (IFieldReferenceOperation)operation;
                if ((fieldRef.Field.IsStatic && !fieldRef.Field.IsConst) || IsElements(fieldRef.Field))
                    return false;
                if (fieldRef.Instance is { } fieldInstance)
                    pending.Push(fieldInstance);
                return true;
            case OperationKind.PropertyReference:
                var property = (IPropertyReferenceOperation)operation;
                if (property.Instance is null || !plan.TryGetProperty(property.Property, out _))
                    return false;
                pending.Push(property.Instance);
                PushOperations(pending, property.Arguments);
                return true;
            case OperationKind.Invocation:
                var invocation = (IInvocationOperation)operation;
                if (!IsPureScalarInvocation(invocation, function, visiting, ref hitCycle))
                    return false;
                PushOperations(pending, invocation.Arguments);
                return true;
            case OperationKind.VariableDeclarator:
                var declarator = (IVariableDeclaratorOperation)operation;
                if (declarator.Symbol.RefKind != RefKind.None ||
                    (!IsPureScalarSpecialType(declarator.Symbol.Type.SpecialType) &&
                     (CanHoldPointerOrArray(declarator.Symbol.Type) || HoldsInlineArray(declarator.Symbol.Type))))
                {
                    return false;
                }
                if (declarator.Initializer is { } init)
                    pending.Push(init);
                PushOperations(pending, declarator.IgnoredArguments);
                return true;
            default:
                return TryVisitPureScalarStatement(operation, pending);
        }
    }

    private static bool TryVisitPureScalarStatement(IOperation operation, Stack<IOperation> pending)
    {
        switch (operation.Kind)
        {
            case OperationKind.Return:
                if (((IReturnOperation)operation).ReturnedValue is { } returned)
                    pending.Push(returned);
                return true;
            case OperationKind.Block:
                PushOperations(pending, ((IBlockOperation)operation).Operations);
                return true;
            case OperationKind.MethodBody:
                var methodBody = (IMethodBodyOperation)operation;
                if (methodBody.BlockBody is { } blockBody)
                    pending.Push(blockBody);
                if (methodBody.ExpressionBody is { } exprBody)
                    pending.Push(exprBody);
                return true;
            case OperationKind.VariableDeclarationGroup:
                PushOperations(pending, ((IVariableDeclarationGroupOperation)operation).Declarations);
                return true;
            case OperationKind.VariableDeclaration:
                var decl = (IVariableDeclarationOperation)operation;
                if (decl.Initializer is { } declInit)
                    pending.Push(declInit);
                PushOperations(pending, decl.Declarators);
                PushOperations(pending, decl.IgnoredDimensions);
                return true;
            case OperationKind.VariableInitializer:
                if (((IVariableInitializerOperation)operation).Value is { } initVal)
                    pending.Push(initVal);
                return true;
            default:
                return TryVisitPureScalarControlFlow(operation, pending);
        }
    }

    private static bool TryVisitPureScalarControlFlow(IOperation operation, Stack<IOperation> pending)
    {
        switch (operation.Kind)
        {
            case OperationKind.Conditional:
                var conditional = (IConditionalOperation)operation;
                pending.Push(conditional.Condition);
                pending.Push(conditional.WhenTrue);
                if (conditional.WhenFalse is { } whenFalse)
                    pending.Push(whenFalse);
                return true;
            case OperationKind.Loop:
                return TryPushPureScalarLoop(operation, pending);
            case OperationKind.Switch:
                var switchOp = (ISwitchOperation)operation;
                pending.Push(switchOp.Value);
                PushOperations(pending, switchOp.Cases);
                return true;
            case OperationKind.SwitchCase:
                var switchCase = (ISwitchCaseOperation)operation;
                PushOperations(pending, switchCase.Clauses);
                PushOperations(pending, switchCase.Body);
                return true;
            case OperationKind.CaseClause:
                if (operation is IDefaultCaseClauseOperation)
                    return true;
                if (operation is ISingleValueCaseClauseOperation singleCase)
                {
                    pending.Push(singleCase.Value);
                    return true;
                }
                return false;
            case OperationKind.Labeled:
                if (((ILabeledOperation)operation).Operation is { } labeled)
                    pending.Push(labeled);
                return true;
            default:
                return false;
        }
    }

    private static bool TryPushPureScalarLoop(IOperation operation, Stack<IOperation> pending)
    {
        if (operation is IForLoopOperation forLoop)
        {
            PushOperations(pending, forLoop.Before);
            if (forLoop.Condition is { } cond)
                pending.Push(cond);
            pending.Push(forLoop.Body);
            PushOperations(pending, forLoop.AtLoopBottom);
            return true;
        }
        if (operation is IWhileLoopOperation whileLoop)
        {
            if (whileLoop.Condition is { } cond)
                pending.Push(cond);
            if (whileLoop.IgnoredCondition is { } ignored)
                pending.Push(ignored);
            pending.Push(whileLoop.Body);
            return true;
        }
        return false;
    }

    private static void PushOperations<TOperation>(Stack<IOperation> pending, ImmutableArray<TOperation> operations)
        where TOperation : IOperation
    {
        if (operations.IsDefaultOrEmpty)
            return;
        foreach (var operation in operations)
            pending.Push(operation);
    }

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
        var callInfo = ResolvePureScalarCallInfo(method, function);
        if (callInfo.IsDirectlyPure)
            return true;
        if (callInfo.IsDisallowedCallKind)
            return false;
        if (callInfo.BodyTarget is { } target)
            return CheckPureScalarCallee(target, visiting, ref hitCycle);
        return !CanHold(invocation.Type) ||
            (!moduleHasInlineArrays &&
             !CanHold(function.Symbol.ReturnType) &&
             !CanHoldPointerOrArray(invocation.Type));
    }

    private PureScalarCallInfo ResolvePureScalarCallInfo(IMethodSymbol method, CudaFunctionPlan function)
    {
        if (!method.IsGenericMethod && method.ContainingType is { IsGenericType: false })
        {
            if (pureScalarCallsByRef is not null && pureScalarCallsByRef.TryGetValue(method, out var cached))
                return cached;
            var computed = ComputePureScalarCallInfo(plan.ResolveMethod(method, function));
            pureScalarCallsByRef ??= new Dictionary<IMethodSymbol, PureScalarCallInfo>(ReferenceEqualityComparer.Instance);
            pureScalarCallsByRef.Add(method, computed);
            return computed;
        }
        return ComputePureScalarCallInfo(plan.ResolveMethod(method, function));
    }

    private PureScalarCallInfo ComputePureScalarCallInfo(IMethodSymbol resolved)
    {
        var call = plan.GetCallPlan(resolved);
        if (call is not null)
        {
            if (call.Kind is CudaCallKind.CompareTo or CudaCallKind.SizeOf)
                return new(null, false, true);
            if (call.Kind is not (CudaCallKind.PlannedFunction or CudaCallKind.Direct or
                CudaCallKind.Unroll or CudaCallKind.AnyOrder or
                CudaCallKind.FunctionsCall or CudaCallKind.FunctionsFloatFtz))
            {
                return new(null, true, false);
            }
            if (call.Kind == CudaCallKind.FunctionsCall &&
                (CudaFunctionsMetadata.IsMutatingAtomicTargetCall(call.Name) ||
                 CudaFunctionsMetadata.IsAtomicLoad(call.Name) ||
                 CudaFunctionsMetadata.IsReadOnlyLoad(call.Name)))
            {
                return new(null, true, false);
            }
        }
        var target = plan.TryGetFunction(resolved, out var planned) &&
            !planned.IsExternal &&
            !planned.HasAsmAttribute
            ? planned
            : null;
        return new(target, false, false);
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

    private bool TryGetCanHoldPointerOrArray(ITypeSymbol type, out bool cached)
    {
        if (canHoldPointerOrArrayByRef is not null && canHoldPointerOrArrayByRef.TryGetValue(type, out cached))
            return true;
        if (canHoldPointerOrArrayCache is not null && canHoldPointerOrArrayCache.TryGetValue(type, out cached))
        {
            canHoldPointerOrArrayByRef ??= new Dictionary<ITypeSymbol, bool>(ReferenceEqualityComparer.Instance);
            canHoldPointerOrArrayByRef[type] = cached;
            return true;
        }
        cached = false;
        return false;
    }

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
        if (TryGetCanHoldPointerOrArray(type, out var cached))
            return cached;
        var seen = typeWalkSeen ??= new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
        seen.Clear();
        var hitCycle = false;
        var result = CanHoldPointerOrArrayUncached(type, seen, ref hitCycle);
        if (!hitCycle)
        {
            canHoldPointerOrArrayCache ??= new Dictionary<ITypeSymbol, bool>(SymbolEqualityComparer.Default);
            canHoldPointerOrArrayCache[type] = result;
            canHoldPointerOrArrayByRef ??= new Dictionary<ITypeSymbol, bool>(ReferenceEqualityComparer.Instance);
            canHoldPointerOrArrayByRef[type] = result;
        }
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
        if (TryGetCanHoldPointerOrArray(structure, out var cached))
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
        if (GetStructuredBody(function) is { } bodyInfo)
            return SolveStructured(bodyInfo);
        return GetGraph(function) is { } graph ? Solve(graph) : Unfollowed(function);
    }

    // A body that is emitted and not followed could hide an address, so it has no translation.
    private State Unfollowed(CudaFunctionPlan function)
    {
        var location = function.Syntax.Node.GetLocation();
        if (TryMarkReported(location))
        {
            EmitDiagnostic(
                Diagnostic.Create(CudaDiagnostics.UnsupportedSyntax, location, function.Syntax.Node.Kind().ToString()),
                true);
        }
        return state;
    }

    private ControlFlowGraph? GetInitializerGraph(CudaFunctionPlan function, EqualsValueClauseSyntax clause)
    {
        if (initializerGraphs is not null && initializerGraphs.TryGetValue(clause, out var graph))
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
        initializerGraphs ??= new Dictionary<SyntaxNode, ControlFlowGraph>(SyntaxNodeReferenceComparer.Instance);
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

    private bool TryGetCachedStructuredBody(IMethodSymbol symbol, out StructuredBodyInfo? cached)
    {
        if (sharedCaches is not null)
        {
            if (sharedCaches.StructuredBodiesByRef is { } sharedByRef &&
                sharedByRef.TryGetValue(symbol, out cached))
            {
                return true;
            }
            if (sharedCaches.StructuredBodies is { } sharedBySymbol &&
                sharedBySymbol.TryGetValue(symbol, out cached))
            {
                return true;
            }
        }
        if (structuredBodiesByRef is not null && structuredBodiesByRef.TryGetValue(symbol, out cached))
            return true;
        if (structuredBodies is not null && structuredBodies.TryGetValue(symbol, out cached))
        {
            structuredBodiesByRef ??= new Dictionary<IMethodSymbol, StructuredBodyInfo?>(ReferenceEqualityComparer.Instance);
            structuredBodiesByRef[symbol] = cached;
            return true;
        }
        cached = null;
        return false;
    }

    private void SetCachedStructuredBody(IMethodSymbol symbol, StructuredBodyInfo? info)
    {
        structuredBodies ??= new Dictionary<IMethodSymbol, StructuredBodyInfo?>(SymbolEqualityComparer.Default);
        structuredBodies[symbol] = info;
        structuredBodiesByRef ??= new Dictionary<IMethodSymbol, StructuredBodyInfo?>(ReferenceEqualityComparer.Instance);
        structuredBodiesByRef[symbol] = info;
    }

    private StructuredBodyInfo? GetStructuredBody(CudaFunctionPlan function)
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
        if (TryGetCachedStructuredBody(symbol, out var cached))
            return cached;
        var features = function.Syntax.GetFeatures(function.Model);
        if (features.HasClosureOrDelegate || features.HasUserGoto)
        {
            SetCachedStructuredBody(symbol, null);
            return null;
        }
        var stack = structuredStack ??= new Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)>();
        var supported = ComputeStructuredBody(function, stack);
        SetCachedStructuredBody(symbol, supported);
        return supported;
    }

    private StructuredBodyInfo? ComputeStructuredBody(
        CudaFunctionPlan function,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack)
    {
        var body = ResolveStructuredBody(function);
        if (body is null)
            return null;
        var symbol = function.Symbol.OriginalDefinition;
        return AnalyzeStructuredBody(body, symbol.ReturnsByRef || symbol.ReturnsByRefReadonly, stack);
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

    private StructuredBodyInfo? AnalyzeStructuredBody(
        IBlockOperation body,
        bool returnsByRef,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack)
    {
        HashSet<ILocalSymbol>? escapedLocals = null;
        stack.Clear();
        stack.Push((body, 0, 0));
        while (stack.TryPop(out var item))
        {
            if (!TryProcessStructuredNode(
                item.Operation,
                item.LoopDepth,
                item.SwitchDepth,
                returnsByRef,
                stack,
                ref escapedLocals))
            {
                stack.Clear();
                return null;
            }
        }
        return new StructuredBodyInfo(body, escapedLocals);
    }

    private bool TryProcessStructuredNode(
        IOperation operation,
        int loopDepth,
        int switchDepth,
        bool returnsByRef,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack,
        ref HashSet<ILocalSymbol>? escapedLocals)
    {
        switch (operation.Kind)
        {
            case OperationKind.Literal:
            case OperationKind.LocalReference:
            case OperationKind.ParameterReference:
            case OperationKind.DefaultValue:
            case OperationKind.Discard:
            case OperationKind.SizeOf:
            case OperationKind.Empty:
                return true;
            case OperationKind.Branch:
                return ((IBranchOperation)operation).BranchKind switch
                {
                    BranchKind.Break => loopDepth > 0 || switchDepth > 0,
                    BranchKind.Continue => loopDepth > 0,
                    _ => false
                };
            case OperationKind.InstanceReference:
                return ((IInstanceReferenceOperation)operation).ReferenceKind ==
                    InstanceReferenceKind.ContainingTypeInstance;
            case OperationKind.ExpressionStatement:
                stack.Push((((IExpressionStatementOperation)operation).Operation, loopDepth, switchDepth));
                return true;
            case OperationKind.Parenthesized:
                stack.Push((((IParenthesizedOperation)operation).Operand, loopDepth, switchDepth));
                return true;
            case OperationKind.DeclarationExpression:
                stack.Push((((IDeclarationExpressionOperation)operation).Expression, loopDepth, switchDepth));
                return true;
            case OperationKind.AddressOf:
                var addressOf = (IAddressOfOperation)operation;
                MarkEscapedLocals(addressOf.Reference, ref escapedLocals);
                stack.Push((addressOf.Reference, loopDepth, switchDepth));
                return true;
            case OperationKind.Argument:
                return TryProcessStructuredArgument((IArgumentOperation)operation, loopDepth, switchDepth, stack, ref escapedLocals);
            default:
                return TryProcessStructuredExpression(operation, loopDepth, switchDepth, returnsByRef, stack, ref escapedLocals);
        }
    }

    private static bool TryProcessStructuredArgument(
        IArgumentOperation argument,
        int loopDepth,
        int switchDepth,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack,
        ref HashSet<ILocalSymbol>? escapedLocals)
    {
        if (argument.ArgumentKind is not (ArgumentKind.Explicit or ArgumentKind.DefaultValue))
            return false;
        if (argument.Parameter is { RefKind: not RefKind.None })
            MarkEscapedLocals(argument.Value, ref escapedLocals);
        stack.Push((argument.Value, loopDepth, switchDepth));
        return true;
    }

    private bool TryProcessStructuredExpression(
        IOperation operation,
        int loopDepth,
        int switchDepth,
        bool returnsByRef,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack,
        ref HashSet<ILocalSymbol>? escapedLocals)
    {
        switch (operation.Kind)
        {
            case OperationKind.Binary:
                var binary = (IBinaryOperation)operation;
                if (!IsSupportedStructuredBinary(binary))
                    return false;
                stack.Push((binary.RightOperand, loopDepth, switchDepth));
                stack.Push((binary.LeftOperand, loopDepth, switchDepth));
                return true;
            case OperationKind.Unary:
                var unary = (IUnaryOperation)operation;
                if (unary.IsLifted || IsNullableType(unary.Type))
                    return false;
                stack.Push((unary.Operand, loopDepth, switchDepth));
                return true;
            case OperationKind.Conversion:
                var conversion = (IConversionOperation)operation;
                if (conversion.IsTryCast || IsNullableType(conversion.Type))
                    return false;
                stack.Push((conversion.Operand, loopDepth, switchDepth));
                return true;
            case OperationKind.SimpleAssignment:
                return TryProcessStructuredAssignment(
                    (ISimpleAssignmentOperation)operation, loopDepth, switchDepth, stack, ref escapedLocals);
            case OperationKind.CompoundAssignment:
                return TryProcessStructuredCompound((ICompoundAssignmentOperation)operation, loopDepth, switchDepth, stack);
            case OperationKind.Increment:
            case OperationKind.Decrement:
                var increment = (IIncrementOrDecrementOperation)operation;
                if (increment.IsLifted || IsNullableType(increment.Type) ||
                    WithSetter(UnwrapParentheses(increment.Target)) is not null)
                {
                    return false;
                }
                stack.Push((increment.Target, loopDepth, switchDepth));
                return true;
            default:
                return TryProcessStructuredMemberOrDecl(operation, loopDepth, switchDepth, returnsByRef, stack, ref escapedLocals);
        }
    }

    private bool TryProcessStructuredCompound(
        ICompoundAssignmentOperation compound,
        int loopDepth,
        int switchDepth,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack)
    {
        if (compound.IsLifted || IsNullableType(compound.Type) ||
            WithSetter(UnwrapParentheses(compound.Target)) is not null)
        {
            return false;
        }
        stack.Push((compound.Value, loopDepth, switchDepth));
        stack.Push((compound.Target, loopDepth, switchDepth));
        return true;
    }

    private static bool TryProcessStructuredAssignment(
        ISimpleAssignmentOperation assignment,
        int loopDepth,
        int switchDepth,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack,
        ref HashSet<ILocalSymbol>? escapedLocals)
    {
        if (assignment.IsRef ||
            (UnwrapParentheses(assignment.Target) is ILocalReferenceOperation { Local.RefKind: not RefKind.None } &&
             assignment.Syntax is not AssignmentExpressionSyntax { Right: not RefExpressionSyntax }))
        {
            MarkEscapedLocals(assignment.Value, ref escapedLocals);
        }
        stack.Push((assignment.Value, loopDepth, switchDepth));
        stack.Push((assignment.Target, loopDepth, switchDepth));
        return true;
    }

    private bool TryProcessStructuredMemberOrDecl(
        IOperation operation,
        int loopDepth,
        int switchDepth,
        bool returnsByRef,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack,
        ref HashSet<ILocalSymbol>? escapedLocals)
    {
        switch (operation.Kind)
        {
            case OperationKind.FieldReference:
                var fieldRef = (IFieldReferenceOperation)operation;
                if (fieldRef.Instance is { } fieldInstance)
                {
                    if (IsElements(fieldRef.Field))
                        MarkEscapedLocals(fieldInstance, ref escapedLocals);
                    stack.Push((fieldInstance, loopDepth, switchDepth));
                }
                return true;
            case OperationKind.PropertyReference:
                return TryProcessStructuredProperty(
                    (IPropertyReferenceOperation)operation, loopDepth, switchDepth, stack, ref escapedLocals);
            case OperationKind.Invocation:
                return TryProcessStructuredInvocation(
                    (IInvocationOperation)operation, loopDepth, switchDepth, stack, ref escapedLocals);
            case OperationKind.Block:
                PushStructuredOperations(stack, ((IBlockOperation)operation).Operations, loopDepth, switchDepth);
                return true;
            case OperationKind.VariableDeclarationGroup:
                PushStructuredOperations(stack, ((IVariableDeclarationGroupOperation)operation).Declarations, loopDepth, switchDepth);
                return true;
            case OperationKind.VariableDeclaration:
                return TryProcessStructuredDeclaration((IVariableDeclarationOperation)operation, loopDepth, switchDepth, stack);
            case OperationKind.VariableDeclarator:
                return TryProcessStructuredDeclarator(
                    (IVariableDeclaratorOperation)operation, loopDepth, switchDepth, stack, ref escapedLocals);
            case OperationKind.VariableInitializer:
                if (((IVariableInitializerOperation)operation).Value is { } initVal)
                    stack.Push((initVal, loopDepth, switchDepth));
                return true;
            case OperationKind.Return:
                if (((IReturnOperation)operation).ReturnedValue is { } returnedValue)
                {
                    if (returnsByRef)
                        MarkEscapedLocals(returnedValue, ref escapedLocals);
                    stack.Push((returnedValue, loopDepth, switchDepth));
                }
                return true;
            default:
                return TryProcessStructuredControlFlow(operation, loopDepth, switchDepth, stack, ref escapedLocals);
        }
    }

    private bool TryProcessStructuredProperty(
        IPropertyReferenceOperation property,
        int loopDepth,
        int switchDepth,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack,
        ref HashSet<ILocalSymbol>? escapedLocals)
    {
        if (property.Instance is { } propInstance)
        {
            if (!plan.TryGetProperty(property.Property, out _) &&
                propInstance.Type is { IsValueType: true, IsRefLikeType: false })
            {
                MarkEscapedLocals(propInstance, ref escapedLocals);
            }
            stack.Push((propInstance, loopDepth, switchDepth));
        }
        PushStructuredOperations(stack, property.Arguments, loopDepth, switchDepth);
        return true;
    }

    private static bool TryProcessStructuredInvocation(
        IInvocationOperation invocation,
        int loopDepth,
        int switchDepth,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack,
        ref HashSet<ILocalSymbol>? escapedLocals)
    {
        if (invocation.Instance is { } invInstance)
        {
            if (invInstance.Type is { IsValueType: true, IsRefLikeType: false })
                MarkEscapedLocals(invInstance, ref escapedLocals);
            stack.Push((invInstance, loopDepth, switchDepth));
        }
        PushStructuredOperations(stack, invocation.Arguments, loopDepth, switchDepth);
        return true;
    }

    private static bool TryProcessStructuredDeclaration(
        IVariableDeclarationOperation declaration,
        int loopDepth,
        int switchDepth,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack)
    {
        if (declaration.Initializer is not null)
            return false;
        PushStructuredOperations(stack, declaration.Declarators, loopDepth, switchDepth);
        PushStructuredOperations(stack, declaration.IgnoredDimensions, loopDepth, switchDepth);
        return true;
    }

    private static bool TryProcessStructuredDeclarator(
        IVariableDeclaratorOperation declarator,
        int loopDepth,
        int switchDepth,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack,
        ref HashSet<ILocalSymbol>? escapedLocals)
    {
        if (declarator.Initializer is { Value: { } initValue })
        {
            if (declarator.Symbol.RefKind != RefKind.None)
                MarkEscapedLocals(initValue, ref escapedLocals);
            stack.Push((initValue, loopDepth, switchDepth));
        }
        PushStructuredOperations(stack, declarator.IgnoredArguments, loopDepth, switchDepth);
        return true;
    }

    private static bool TryProcessStructuredControlFlow(
        IOperation operation,
        int loopDepth,
        int switchDepth,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack,
        ref HashSet<ILocalSymbol>? escapedLocals)
    {
        switch (operation.Kind)
        {
            case OperationKind.Conditional:
                return TryProcessStructuredConditional(
                    (IConditionalOperation)operation, loopDepth, switchDepth, stack, ref escapedLocals);
            case OperationKind.Loop:
                return TryProcessStructuredLoop(operation, loopDepth, switchDepth, stack);
            case OperationKind.Switch:
                var switchOp = (ISwitchOperation)operation;
                stack.Push((switchOp.Value, loopDepth, switchDepth + 1));
                PushStructuredOperations(stack, switchOp.Cases, loopDepth, switchDepth + 1);
                return true;
            case OperationKind.SwitchCase:
                var switchCase = (ISwitchCaseOperation)operation;
                PushStructuredOperations(stack, switchCase.Clauses, loopDepth, switchDepth);
                PushStructuredOperations(stack, switchCase.Body, loopDepth, switchDepth);
                return true;
            case OperationKind.CaseClause:
                if (operation is IDefaultCaseClauseOperation)
                    return true;
                if (operation is ISingleValueCaseClauseOperation singleCase)
                {
                    stack.Push((singleCase.Value, loopDepth, switchDepth));
                    return true;
                }
                return false;
            default:
                return TryProcessStructuredAggregate(operation, loopDepth, switchDepth, stack);
        }
    }

    private static bool TryProcessStructuredAggregate(
        IOperation operation,
        int loopDepth,
        int switchDepth,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack)
    {
        switch (operation.Kind)
        {
            case OperationKind.ArrayElementReference:
                var element = (IArrayElementReferenceOperation)operation;
                if (element.Indices is [IRangeOperation])
                    return false;
                stack.Push((element.ArrayReference, loopDepth, switchDepth));
                PushStructuredOperations(stack, element.Indices, loopDepth, switchDepth);
                return true;
            case OperationKind.ImplicitIndexerReference:
                var indexer = (IImplicitIndexerReferenceOperation)operation;
                if (indexer.Argument is IRangeOperation)
                    return false;
                stack.Push((indexer.Instance, loopDepth, switchDepth));
                stack.Push((indexer.Argument, loopDepth, switchDepth));
                return true;
            case OperationKind.Tuple:
                PushStructuredOperations(stack, ((ITupleOperation)operation).Elements, loopDepth, switchDepth);
                return true;
            case OperationKind.TupleBinary:
                var tupleBinary = (ITupleBinaryOperation)operation;
                stack.Push((tupleBinary.RightOperand, loopDepth, switchDepth));
                stack.Push((tupleBinary.LeftOperand, loopDepth, switchDepth));
                return true;
            case OperationKind.ObjectCreation:
                var creation = (IObjectCreationOperation)operation;
                if (creation.Initializer is not null)
                    return false;
                PushStructuredOperations(stack, creation.Arguments, loopDepth, switchDepth);
                return true;
            case OperationKind.ArrayInitializer:
                if (loopDepth != 0)
                    return false;
                PushStructuredOperations(stack, ((IArrayInitializerOperation)operation).ElementValues, loopDepth, switchDepth);
                return true;
            case OperationKind.None:
                if (!IsDereference(operation, out _) && (loopDepth != 0 || !IsStackAllocation(operation)))
                    return false;
                foreach (var child in operation.ChildOperations)
                    stack.Push((child, loopDepth, switchDepth));
                return true;
            default:
                return false;
        }
    }

    private static bool TryProcessStructuredConditional(
        IConditionalOperation conditional,
        int loopDepth,
        int switchDepth,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack,
        ref HashSet<ILocalSymbol>? escapedLocals)
    {
        if (conditional.Type is not null && conditional.WhenFalse is null)
            return false;
        if (conditional.IsRef)
        {
            MarkEscapedLocals(conditional.WhenTrue, ref escapedLocals);
            if (conditional.WhenFalse is { } refFalse)
                MarkEscapedLocals(refFalse, ref escapedLocals);
        }
        stack.Push((conditional.Condition, loopDepth, switchDepth));
        stack.Push((conditional.WhenTrue, loopDepth, switchDepth));
        if (conditional.WhenFalse is { } whenFalse)
            stack.Push((whenFalse, loopDepth, switchDepth));
        return true;
    }

    private static bool TryProcessStructuredLoop(
        IOperation operation,
        int loopDepth,
        int switchDepth,
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack)
    {
        var nextLoop = loopDepth + 1;
        if (operation is IForLoopOperation forLoop)
        {
            PushStructuredOperations(stack, forLoop.Before, nextLoop, switchDepth);
            if (forLoop.Condition is { } cond)
                stack.Push((cond, nextLoop, switchDepth));
            stack.Push((forLoop.Body, nextLoop, switchDepth));
            PushStructuredOperations(stack, forLoop.AtLoopBottom, nextLoop, switchDepth);
            return true;
        }
        if (operation is IWhileLoopOperation whileLoop &&
            !whileLoop.ConditionIsUntil &&
            whileLoop.IgnoredCondition is null)
        {
            if (whileLoop.Condition is { } cond)
                stack.Push((cond, nextLoop, switchDepth));
            stack.Push((whileLoop.Body, nextLoop, switchDepth));
            return true;
        }
        return false;
    }

    private static void PushStructuredOperations<TOperation>(
        Stack<(IOperation Operation, int LoopDepth, int SwitchDepth)> stack,
        ImmutableArray<TOperation> operations,
        int loopDepth,
        int switchDepth)
        where TOperation : IOperation
    {
        if (operations.IsDefaultOrEmpty)
            return;
        foreach (var operation in operations)
            stack.Push((operation, loopDepth, switchDepth));
    }

    private static void MarkEscapedLocals(IOperation? operation, ref HashSet<ILocalSymbol>? escapedLocals)
    {
        while (operation is not null)
        {
            switch (operation.Kind)
            {
                case OperationKind.LocalReference:
                    escapedLocals ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
                    escapedLocals.Add(((ILocalReferenceOperation)operation).Local);
                    return;
                case OperationKind.Parenthesized:
                    operation = ((IParenthesizedOperation)operation).Operand;
                    break;
                case OperationKind.Conversion:
                    operation = ((IConversionOperation)operation).Operand;
                    break;
                case OperationKind.DeclarationExpression:
                    operation = ((IDeclarationExpressionOperation)operation).Expression;
                    break;
                case OperationKind.FieldReference:
                    operation = ((IFieldReferenceOperation)operation).Instance;
                    break;
                case OperationKind.PropertyReference:
                    operation = ((IPropertyReferenceOperation)operation).Instance;
                    break;
                case OperationKind.Conditional:
                    var conditional = (IConditionalOperation)operation;
                    MarkEscapedLocals(conditional.WhenTrue, ref escapedLocals);
                    operation = conditional.WhenFalse;
                    break;
                case OperationKind.SimpleAssignment:
                    operation = ((ISimpleAssignmentOperation)operation).Target;
                    break;
                case OperationKind.None:
                    operation = !IsDereference(operation, out _) && !IsStackAllocation(operation)
                        ? FirstChildOrNull(operation)
                        : null;
                    break;
                default:
                    return;
            }
        }
    }

    private static bool IsSupportedStructuredBinary(IBinaryOperation binary) =>
        !binary.IsLifted &&
        !IsNullableType(binary.Type) &&
        (binary.OperatorKind is not (BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.ConditionalOr) ||
            binary.OperatorMethod is null && binary.Type is { SpecialType: SpecialType.System_Boolean });

    private static bool IsNullableType(ITypeSymbol? type) =>
        type is INamedTypeSymbol
        {
            SpecialType: SpecialType.None,
            IsGenericType: true,
            OriginalDefinition.SpecialType: SpecialType.System_Nullable_T
        };

    private State SolveStructured(StructuredBodyInfo bodyInfo)
    {
        var savedEscaped = currentEscapedLocals;
        currentEscapedLocals = bodyInfo.EscapedLocals;
        try
        {
            StructuredFlow flow = default;
            if (ExecuteStatements(bodyInfo.Body.Operations, ref flow))
            {
                if (flow.ExitState is null)
                    return state;
                JoinExitState(ref flow.ExitState, state);
            }
            return flow.ExitState ?? state;
        }
        finally
        {
            currentEscapedLocals = savedEscaped;
        }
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
        switch (operation.Kind)
        {
            case OperationKind.ExpressionStatement:
                Evaluate(((IExpressionStatementOperation)operation).Operation);
                return true;
            case OperationKind.Block:
                return ExecuteBlock((IBlockOperation)operation, ref flow);
            case OperationKind.Empty:
                return true;
            case OperationKind.VariableDeclarationGroup:
                foreach (var declaration in ((IVariableDeclarationGroupOperation)operation).Declarations)
                    ExecuteVariableDeclaration(declaration);
                return true;
            case OperationKind.VariableDeclaration:
                ExecuteVariableDeclaration((IVariableDeclarationOperation)operation);
                return true;
            case OperationKind.Conditional:
                return ExecuteConditional((IConditionalOperation)operation, ref flow);
            case OperationKind.Loop:
                return operation is IForLoopOperation forLoop
                    ? ExecuteForLoop(forLoop, ref flow)
                    : ExecuteWhileLoop((IWhileLoopOperation)operation, ref flow);
            case OperationKind.Return:
                ExecuteReturn((IReturnOperation)operation, ref flow);
                return false;
            case OperationKind.Branch:
                ExecuteBranch((IBranchOperation)operation, ref flow);
                return false;
            case OperationKind.Switch:
                return ExecuteSwitch((ISwitchOperation)operation, ref flow);
            default:
                Evaluate(operation);
                return true;
        }
    }

    private bool ExecuteBlock(IBlockOperation block, ref StructuredFlow flow)
    {
        if (!ExecuteStatements(block.Operations, ref flow))
            return false;
        RemoveUnescapedLocals(block.Locals, state);
        return true;
    }

    private void RemoveUnescapedLocals(ImmutableArray<ILocalSymbol> locals, State? target)
    {
        if (target is null || target.IsEmpty || locals.IsDefaultOrEmpty || variableObjects is null)
            return;
        var skipPlainScalars = !moduleHasInlineArrays && arrays is null;
        foreach (var local in locals)
        {
            if (skipPlainScalars &&
                local.RefKind == RefKind.None &&
                IsNonAddressHoldingSpecialType(local.Type.SpecialType))
            {
                continue;
            }
            if (currentEscapedLocals is not null && currentEscapedLocals.Contains(local))
                continue;
            if (TryGetVariableObject(local, out var localId))
                target.SetInPlace(localId, Nothing);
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
                if (!scalarValue.IsEmpty && arrays is not null)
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
        JoinExitState(ref flow.ExitState, state);
    }

    private void JoinExitState(ref State? exitState, State source)
    {
        exitState ??= new State();
        if (source.IsEmpty)
            return;
        exitState.JoinNonLocalVariables(source, keys, currentOriginalMethodId);
    }

    private void ExecuteBranch(IBranchOperation branch, ref StructuredFlow flow)
    {
        if (branch.BranchKind == BranchKind.Break)
            JoinState(ref flow.BreakState, state);
        else
            JoinState(ref flow.ContinueState, state);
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
            JoinExitState(ref flow.ExitState, state);
            return true;
        }

        var entrySnap = state.SaveSnapshot();
        var trueFallsThrough = ExecuteStatement(conditional.WhenTrue, ref flow);
        if (!trueFallsThrough)
        {
            state.RestoreSnapshot(entrySnap);
            return conditional.WhenFalse is null || ExecuteStatement(conditional.WhenFalse, ref flow);
        }
        if (ReferenceEquals(state.Contents, entrySnap.Contents))
        {
            if (conditional.WhenFalse is null)
                return true;
            if (ExecuteStatement(conditional.WhenFalse, ref flow))
                state.JoinSnapshotInPlace(entrySnap);
            else
                state.RestoreSnapshot(entrySnap);
            return true;
        }
        if (conditional.WhenFalse is null)
        {
            state.JoinSnapshotInPlace(entrySnap);
            return true;
        }
        var trueState = state;
        state = State.FromSnapshot(entrySnap);
        if (ExecuteStatement(conditional.WhenFalse, ref flow))
        {
            state.JoinInPlace(trueState);
            return true;
        }
        state = trueState;
        return true;
    }

    private bool ExecuteForLoop(IForLoopOperation loop, ref StructuredFlow flow)
    {
        if (!loop.Before.IsDefaultOrEmpty && !ExecuteStatements(loop.Before, ref flow))
            return false;
        var fallsThrough = ExecuteTopTestedLoop(loop.Condition, loop.Body, loop.AtLoopBottom, ref flow);
        if (fallsThrough)
            RemoveUnescapedLocals(loop.Locals, state);
        return fallsThrough;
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
        var headerSnap = state.SaveSnapshot();
        var hasCondFalseSnap = false;
        State.Snapshot condFalseSnap = default;
        State? condFalseState = null;

        while (true)
        {
            state.RestoreSnapshot(headerSnap);
            if (condition is not null)
                Evaluate(condition);
            if (!alwaysTrue)
                RecordLoopSnapshot(ref hasCondFalseSnap, ref condFalseSnap, ref condFalseState, state);

            var changed = ExecuteLoopBodyTopTested(body, atLoopBottom, ref flow, ref headerSnap);
            if (!changed)
                break;
        }

        if (body is IBlockOperation bodyBlock)
            RemoveUnescapedLocals(bodyBlock.Locals, flow.BreakState);
        return FinishLoop(hasCondFalseSnap, condFalseSnap, condFalseState, flow.BreakState, ref flow, savedBreak, savedContinue);
    }

    private bool ExecuteLoopBodyTopTested(
        IOperation body,
        ImmutableArray<IOperation> atLoopBottom,
        ref StructuredFlow flow,
        ref State.Snapshot headerSnap)
    {
        flow.ContinueState = null;
        var bodyFallsThrough = ExecuteStatement(body, ref flow);
        if (body is IBlockOperation bodyBlock)
            RemoveUnescapedLocals(bodyBlock.Locals, flow.ContinueState);

        if (bodyFallsThrough && flow.ContinueState is null)
        {
            return (atLoopBottom.IsDefaultOrEmpty || ExecuteStatements(atLoopBottom, ref flow)) &&
                MergeLoopBackEdge(ref headerSnap, state);
        }
        if (bodyFallsThrough)
            JoinState(ref flow.ContinueState, state);
        if (flow.ContinueState is not { } continueState)
            return false;
        state = continueState;
        flow.ContinueState = null;
        return (atLoopBottom.IsDefaultOrEmpty || ExecuteStatements(atLoopBottom, ref flow)) &&
            MergeLoopBackEdge(ref headerSnap, state);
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
        var headerSnap = state.SaveSnapshot();
        var hasCondFalseSnap = false;
        State.Snapshot condFalseSnap = default;
        State? condFalseState = null;

        while (true)
        {
            state.RestoreSnapshot(headerSnap);
            var changed = ExecuteLoopBodyDoWhile(
                loop.Body,
                condition,
                alwaysTrue,
                alwaysFalse,
                ref flow,
                ref headerSnap,
                ref hasCondFalseSnap,
                ref condFalseSnap,
                ref condFalseState);
            if (!changed)
                break;
        }

        if (loop.Body is IBlockOperation bodyBlock)
            RemoveUnescapedLocals(bodyBlock.Locals, flow.BreakState);
        return FinishLoop(hasCondFalseSnap, condFalseSnap, condFalseState, flow.BreakState, ref flow, savedBreak, savedContinue);
    }

    private bool ExecuteLoopBodyDoWhile(
        IOperation body,
        IOperation? condition,
        bool alwaysTrue,
        bool alwaysFalse,
        ref StructuredFlow flow,
        ref State.Snapshot headerSnap,
        ref bool hasCondFalseSnap,
        ref State.Snapshot condFalseSnap,
        ref State? condFalseState)
    {
        flow.ContinueState = null;
        var bodyFallsThrough = ExecuteStatement(body, ref flow);
        if (body is IBlockOperation bodyBlock)
            RemoveUnescapedLocals(bodyBlock.Locals, flow.ContinueState);

        if (!bodyFallsThrough && flow.ContinueState is null)
            return false;
        if (flow.ContinueState is { } continueState)
        {
            if (bodyFallsThrough)
                continueState.JoinInPlace(state);
            state = continueState;
            flow.ContinueState = null;
        }
        if (condition is not null)
            Evaluate(condition);
        if (!alwaysTrue)
            RecordLoopSnapshot(ref hasCondFalseSnap, ref condFalseSnap, ref condFalseState, state);
        return !alwaysFalse && MergeLoopBackEdge(ref headerSnap, state);
    }

    private static void RecordLoopSnapshot(
        ref bool hasSnap,
        ref State.Snapshot snap,
        ref State? merged,
        State current)
    {
        if (merged is not null)
        {
            merged.JoinInPlace(current);
            return;
        }
        if (!hasSnap)
        {
            snap = current.SaveSnapshot();
            hasSnap = true;
            return;
        }
        if (ReferenceEquals(snap.Contents, current.Contents))
            return;
        merged = State.FromSnapshot(snap);
        merged.JoinInPlace(current);
    }

    private static bool MergeLoopBackEdge(ref State.Snapshot headerSnap, State backEdge)
    {
        if (ReferenceEquals(headerSnap.Contents, backEdge.Contents))
            return false;
        var merged = State.FromSnapshot(headerSnap);
        if (!merged.JoinInPlace(backEdge))
            return false;
        headerSnap = merged.SaveSnapshot();
        return true;
    }

    private bool FinishLoop(
        bool hasCondFalseSnap,
        State.Snapshot condFalseSnap,
        State? condFalseState,
        State? breakState,
        ref StructuredFlow flow,
        State? savedBreak,
        State? savedContinue)
    {
        flow.BreakState = savedBreak;
        flow.ContinueState = savedContinue;
        if (condFalseState is not null)
        {
            if (breakState is not null)
                condFalseState.JoinInPlace(breakState);
            state = condFalseState;
            return true;
        }
        if (hasCondFalseSnap)
        {
            if (breakState is not null)
            {
                breakState.JoinSnapshotInPlace(condFalseSnap);
                state = breakState;
            }
            else
            {
                state.RestoreSnapshot(condFalseSnap);
            }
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
        var entrySnap = state.SaveSnapshot();
        var savedBreak = flow.BreakState;
        flow.BreakState = null;
        var hasDefault = false;
        foreach (var section in switchOperation.Cases)
        {
            if (!hasDefault && HasDefaultClause(section))
                hasDefault = true;
            state.RestoreSnapshot(entrySnap);
            if (ExecuteStatements(section.Body, ref flow))
                JoinState(ref flow.BreakState, state);
        }
        if (!hasDefault)
            JoinSnapshot(ref flow.BreakState, entrySnap);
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

    private static void JoinSnapshot(ref State? target, State.Snapshot source)
    {
        if (target is null)
            target = State.FromSnapshot(source);
        else
            target.JoinSnapshotInPlace(source);
    }

    private static bool IsAlwaysTrueCondition(IOperation? condition) =>
        condition is null || condition.ConstantValue is { HasValue: true, Value: true };

    private static bool IsAlwaysFalseCondition(IOperation? condition) =>
        condition is { ConstantValue: { HasValue: true, Value: false } };

    private ControlFlowGraph? GetGraph(CudaFunctionPlan function)
    {
        var symbol = function.Symbol.OriginalDefinition;
        if (sharedCaches?.Graphs is { } sharedGraphs && sharedGraphs.TryGetValue(symbol, out var shared))
            return shared;
        if (graphs is not null && graphs.TryGetValue(symbol, out var graph))
            return graph;
        if (FindEnclosingMember(function.Syntax.Node) is not { } member)
            return null;
        var (declared, root) = BuildRootGraph(function, member);
        if (root is null)
            return null;
        RecordBuiltGraph(declared, root);
        return graphs?.GetValueOrDefault(symbol);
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
            graphs ??= new Dictionary<IMethodSymbol, ControlFlowGraph>(SymbolEqualityComparer.Default);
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
            graphs ??= new Dictionary<IMethodSymbol, ControlFlowGraph>(SymbolEqualityComparer.Default);
            graphs[lambda.Symbol] = nested;
            AddNestedGraphs(nested);
        }
        foreach (var child in operation.ChildOperations)
            AddAnonymousFunctionGraphs(graph, child);
    }

    private int Get(object key, ObjectKind kind)
    {
        var lookup = (key, kind);
        if (objects is not null && objects.TryGetValue(lookup, out var existing))
            return existing;
        var ownerId = kind == ObjectKind.Temporary
            ? key switch
            {
                (IMethodSymbol owner, SyntaxNode _, OperationKind _) => FunctionObject(owner),
                (IMethodSymbol owner, SyntaxNode _) => FunctionObject(owner),
                _ => -1
            }
            : -1;
        var index = keys.Count;
        keys.Add(new ObjectKey(key, kind, ownerId));
        objects ??= [];
        objects.Add(lookup, index);
        return index;
    }

    private bool TryGetVariableObject(ISymbol symbol, out int existing)
    {
        if (variableObjectsByRef is not null && variableObjectsByRef.TryGetValue(symbol, out existing))
            return true;
        if (variableObjects is not null && variableObjects.TryGetValue(symbol, out existing))
        {
            variableObjectsByRef ??= new Dictionary<ISymbol, int>(ReferenceEqualityComparer.Instance);
            variableObjectsByRef.Add(symbol, existing);
            return true;
        }
        existing = 0;
        return false;
    }

    private int Variable(ISymbol symbol)
    {
        if (variableObjectsByRef is not null && variableObjectsByRef.TryGetValue(symbol, out var existing))
            return existing;
        variableObjects ??= new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default);
        if (!variableObjects.TryGetValue(symbol, out existing))
        {
            var ownerId = symbol.ContainingSymbol is IMethodSymbol owner
                ? FunctionObject(owner.OriginalDefinition)
                : -1;
            existing = keys.Count;
            keys.Add(new ObjectKey(symbol, ObjectKind.Variable, ownerId));
            variableObjects.Add(symbol, existing);
        }
        variableObjectsByRef ??= new Dictionary<ISymbol, int>(ReferenceEqualityComparer.Instance);
        variableObjectsByRef.Add(symbol, existing);
        return existing;
    }

    private int InstanceObject(ISymbol symbol)
    {
        if (instanceObjects is not null && instanceObjects.TryGetValue(symbol, out var existing))
            return existing;
        var ownerId = symbol is IMethodSymbol owner ? FunctionObject(owner) : -1;
        var index = keys.Count;
        keys.Add(new ObjectKey(symbol, ObjectKind.Instance, ownerId));
        instanceObjects ??= new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default);
        instanceObjects.Add(symbol, index);
        return index;
    }

    private bool TryGetReturnedObject(IMethodSymbol symbol, out int existing)
    {
        if (returnedObjects is not null && returnedObjects.TryGetValue(symbol, out existing))
            return true;
        existing = 0;
        return false;
    }

    private int ReturnedObject(IMethodSymbol symbol)
    {
        if (returnedObjects is not null && returnedObjects.TryGetValue(symbol, out var existing))
            return existing;
        var ownerId = FunctionObject(symbol);
        var index = keys.Count;
        keys.Add(new ObjectKey(symbol, ObjectKind.Returned, ownerId));
        returnedObjects ??= new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default);
        returnedObjects.Add(symbol, index);
        return index;
    }

    private int FunctionObject(IMethodSymbol symbol)
    {
        if (functionObjectsByRef is not null && functionObjectsByRef.TryGetValue(symbol, out var existing))
            return existing;
        functionObjects ??= new Dictionary<IMethodSymbol, int>(SymbolEqualityComparer.Default);
        ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(functionObjects, symbol, out var exists);
        if (!exists)
        {
            slot = keys.Count;
            keys.Add(new ObjectKey(symbol, ObjectKind.Function, -1));
        }
        functionObjectsByRef ??= new Dictionary<IMethodSymbol, int>(ReferenceEqualityComparer.Instance);
        functionObjectsByRef.Add(symbol, slot);
        return slot;
    }

    private int BufferObject(SyntaxNode syntax)
    {
        bufferObjects ??= new Dictionary<SyntaxNode, int>(SyntaxNodeReferenceComparer.Instance);
        ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(bufferObjects, syntax, out var exists);
        if (!exists)
        {
            slot = keys.Count;
            keys.Add(new ObjectKey(syntax, ObjectKind.Buffer, -1));
        }
        return slot;
    }

    private int CapturedValueObject(IMethodSymbol method, CaptureId id)
    {
        var key = (method, id);
        if (capturedValueObjects is not null && capturedValueObjects.TryGetValue(key, out var existing))
            return existing;
        var ownerId = FunctionObject(method);
        var index = keys.Count;
        keys.Add(new ObjectKey(key, ObjectKind.CapturedValue, ownerId));
        capturedValueObjects ??= [];
        capturedValueObjects.Add(key, index);
        return index;
    }

    private int CapturedPlaceObject(IMethodSymbol method, CaptureId id)
    {
        var key = (method, id);
        if (capturedPlaceObjects is not null && capturedPlaceObjects.TryGetValue(key, out var existing))
            return existing;
        var ownerId = FunctionObject(method);
        var index = keys.Count;
        keys.Add(new ObjectKey(key, ObjectKind.CapturedPlace, ownerId));
        capturedPlaceObjects ??= [];
        capturedPlaceObjects.Add(key, index);
        return index;
    }

    private static bool IsVariableKind(ObjectKind kind) =>
        kind is ObjectKind.Variable or ObjectKind.CanonicalVariable;

    private bool IsVariableOf(int index, int methodId, int originalMethodId)
    {
        var entry = keys[index];
        return entry.Kind switch
        {
            ObjectKind.Variable => entry.OwnerId == originalMethodId,
            ObjectKind.Returned or ObjectKind.CapturedValue or ObjectKind.CapturedPlace => entry.OwnerId == methodId,
            _ => false
        };
    }

    private void Put(int index, EntrySet value)
    {
        state.SetInPlace(index, value);
        if (value.IsEmpty || arrays is null)
            return;
        foreach (var item in value)
        {
            if (!item.To.Distance)
                RecordArrayPut(index, item.To.Object, item.At, item.To.Moved);
        }
    }

    private void RecordArrayPut(int destination, int target, string at, bool moved)
    {
        if (arrays is not null && arrays.TryGetValue(target, out var array))
        {
            Holds(destination, at, array);
            if (moved)
            {
                var dstKind = keys[destination].Kind;
                if (dstKind == ObjectKind.Variable)
                    array.Moved.Add((ISymbol)keys[destination].Key);
                else if (dstKind == ObjectKind.CanonicalVariable)
                    AddArrayPut(new ArrayPut(destination, target, at, true));
            }
            return;
        }
        if (keys[target].Kind == ObjectKind.CanonicalBuffer &&
            keys[destination].Kind is ObjectKind.Elsewhere or ObjectKind.Buffer or ObjectKind.CanonicalBuffer or
                ObjectKind.Variable or ObjectKind.CanonicalVariable)
        {
            AddArrayPut(new ArrayPut(destination, target, at, moved));
        }
    }

    private void AddArrayPut(ArrayPut put)
    {
        arrayPuts ??= [];
        arrayPuts.Add(put);
    }

    // Temporaries and captured values end with their expression, and an instance is the address of a receiver.
    private void Holds(int index, string at, CudaLocalArrayUse array)
    {
        var entry = keys[index];
        var key = entry.Key;
        var kind = entry.Kind;
        if (kind is ObjectKind.Elsewhere or ObjectKind.Buffer or ObjectKind.CanonicalBuffer)
        {
            array.Uncounted = true;
            return;
        }
        if (kind != ObjectKind.Variable)
            return;
        var variable = (ISymbol)key;
        if (!ReferenceEquals(variable.ContainingSymbol, array.Owner) &&
            !SymbolEqualityComparer.Default.Equals(variable.ContainingSymbol, array.Owner))
        {
            return;
        }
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
        if (arrays is null)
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
                (ReferenceEquals(array.Owner, function) ||
                 SymbolEqualityComparer.Default.Equals(array.Owner, function)))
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
        pointerSets ??= [];
        while (pointerSets.Count <= index)
            pointerSets.Add(null);
        return pointerSets[index] ??= EntrySet.Singleton(new Entry(string.Empty, new Target(index, string.Empty, true)));
    }

    // Every object that a value can point to, wherever in the value the address is.
    private static EntrySet Spread(EntrySet value)
    {
        if (value.IsEmpty || !value.HasNonPlain)
            return value;
        if (value.Count == 1)
        {
            var single = value[0];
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
        if (!address.HasDynamicObject && !address.HasUnknownArray)
        {
            if (address.HasElsewhere)
            {
                var held = state.GetElsewhere();
                if (address.HasReadOnlyObject)
                    return held.IsEmpty ? UnknownReadOnly : held.Add(OutsideEntry).Add(ReadOnlyMark);
                return held.IsEmpty ? Unknown : held.Add(OutsideEntry);
            }
            return address.HasReadOnlyObject ? ReadOnlyOnly : Nothing;
        }
        if (address.Count == 1 && address[0].To.Path.Length == 0)
            return state.Get(address[0].To.Object);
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
        if (!address.HasDynamicObject && !address.HasUnknownArray)
        {
            if (address.HasElsewhere)
                StoreElsewhere(value);
            return;
        }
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
            if (target.Object == Elsewhere)
            {
                StoreElsewhere(value);
                continue;
            }
            var held = state.Get(target.Object);
            // Only one variable can be meant, so what it held is gone.
            if (address.Count == 1 && target.Exact && IsVariableKind(keys[target.Object].Kind))
                held = RemoveStartingAt(held, target.Path);
            Put(target.Object, UnionWithPrefix(held, value, target.Path));
            // A plain element write into a non-struct inline array keeps the arrays where they are.
            if (invalidate)
                Wrote(target.Object, target.Path);
        }
    }

    private void StoreElsewhere(EntrySet value)
    {
        if (value.IsEmpty || (!value.HasDynamicObject && !value.HasUnknownArray))
            return;
        var held = state.GetElsewhere();
        var updated = UnionWithoutGlobalMarks(held, value);
        if (!ReferenceEquals(updated, held))
            Put(Elsewhere, updated);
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
        if (arrays is not null && arrays.ContainsKey(index))
            return index;
        var use = new CudaLocalArrayUse(frame.Symbol.OriginalDefinition)
        {
            ElementType = ElementTypeOf(operation.Type),
            ReusesMemory = !IsStackAllocation(operation) && operation.Type is INamedTypeSymbol
        };
        arrays ??= [];
        arrays.Add(index, use);
        uses ??= new Dictionary<SyntaxNode, CudaLocalArrayUse>(SyntaxNodeReferenceComparer.Instance);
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
            (ReferenceEquals(type.PointedAtType, operation.Type) ||
             SymbolEqualityComparer.Default.Equals(type.PointedAtType, operation.Type));
    }

    private bool TryEvaluateDereferenceAddress(IOperation operation, out EntrySet result)
    {
        var children = operation.ChildOperations.GetEnumerator();
        if (!children.MoveNext())
        {
            result = Nothing;
            return false;
        }
        var pointer = children.Current;
        if (pointer.Type is not IPointerTypeSymbol type ||
            (!ReferenceEquals(type.PointedAtType, operation.Type) &&
             !SymbolEqualityComparer.Default.Equals(type.PointedAtType, operation.Type)))
        {
            result = Nothing;
            return false;
        }
        var address = Evaluate(pointer);
        var hasIndex = false;
        while (children.MoveNext())
        {
            hasIndex = true;
            Evaluate(children.Current);
        }
        result = hasIndex ? Outward(Spread(address)) : address;
        return true;
    }

    private static bool IsStackAllocation(IOperation operation) =>
        operation.Kind == OperationKind.None &&
        operation.Syntax is StackAllocArrayCreationExpressionSyntax or ImplicitStackAllocArrayCreationExpressionSyntax;

    private bool HasExplicitLayout(INamedTypeSymbol type)
    {
        if (explicitLayoutByRef is not null && explicitLayoutByRef.TryGetValue(type, out var cached))
            return cached;
        if (explicitLayoutCache is not null && explicitLayoutCache.TryGetValue(type, out cached))
        {
            explicitLayoutByRef ??= new Dictionary<INamedTypeSymbol, bool>(ReferenceEqualityComparer.Instance);
            explicitLayoutByRef[type] = cached;
            return cached;
        }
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
        explicitLayoutCache ??= new Dictionary<INamedTypeSymbol, bool>(SymbolEqualityComparer.Default);
        explicitLayoutCache[type] = explicitLayout;
        explicitLayoutByRef ??= new Dictionary<INamedTypeSymbol, bool>(ReferenceEqualityComparer.Instance);
        explicitLayoutByRef[type] = explicitLayout;
        return explicitLayout;
    }

    private EntrySet Member(EntrySet address, ISymbol member)
    {
        if (address.IsEmpty || (!address.HasDynamicObject && !address.HasUnknownArray && !address.HasNonEmptyAt))
            return address;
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
        switch (operation.Kind)
        {
            case OperationKind.LocalReference:
                var local = ((ILocalReferenceOperation)operation).Local;
                return local.RefKind != RefKind.None
                    ? state.Get(Variable(local))
                    : PointerTo(Variable(local));
            case OperationKind.ParameterReference:
                var parameter = ((IParameterReferenceOperation)operation).Parameter;
                return parameter.RefKind != RefKind.None
                    ? state.Get(Variable(parameter))
                    : PointerTo(Variable(parameter));
            case OperationKind.None:
                return OtherAddress(operation);
            case OperationKind.FieldReference:
                var fieldRef = (IFieldReferenceOperation)operation;
                if (fieldRef.Field.IsStatic)
                    return Unknown;
                return fieldRef.Instance is { } instance
                    ? Member(Address(instance), fieldRef.Field)
                    : OtherAddress(operation);
            case OperationKind.InstanceReference:
                return state.Get(InstanceObject(InstanceOwner()));
            case OperationKind.PropertyReference:
                return PropertyAddress((IPropertyReferenceOperation)operation);
            case OperationKind.ArrayElementReference:
            case OperationKind.ImplicitIndexerReference:
            case OperationKind.InlineArrayAccess:
                return ElementAddress(operation);
            case OperationKind.Parenthesized:
                return Address(((IParenthesizedOperation)operation).Operand);
            case OperationKind.DeclarationExpression:
                return Address(((IDeclarationExpressionOperation)operation).Expression);
            default:
                return AddressSpecial(operation);
        }
    }

    private EntrySet AddressSpecial(IOperation operation)
    {
        switch (operation.Kind)
        {
            case OperationKind.FlowCaptureReference:
                var capture = (IFlowCaptureReferenceOperation)operation;
                var place = state.Get(CapturedPlaceObject(frame.Symbol, capture.Id));
                return place.IsEmpty
                    ? PointerTo(CapturedValueObject(frame.Symbol, capture.Id))
                    : place;
            case OperationKind.Conversion:
                var conversion = (IConversionOperation)operation;
                return conversion.Conversion.IsIdentity
                    ? Address(conversion.Operand)
                    : OtherAddress(operation);
            case OperationKind.Conditional:
                return operation is IConditionalOperation { IsRef: true, WhenFalse: { } whenFalse } conditional
                    ? AddressConditional(conditional, whenFalse)
                    : OtherAddress(operation);
            case OperationKind.Invocation:
                var invocation = (IInvocationOperation)operation;
                return invocation.TargetMethod.ReturnsByRef || invocation.TargetMethod.ReturnsByRefReadonly
                    ? Invoke(invocation)
                    : OtherAddress(operation);
            case OperationKind.SimpleAssignment:
                var assignment = (ISimpleAssignmentOperation)operation;
                Evaluate(assignment);
                return Address(assignment.Target);
            default:
                return OtherAddress(operation);
        }
    }

    private EntrySet ElementAddress(IOperation operation) => operation.Kind switch
    {
        OperationKind.ArrayElementReference => ArrayElementAddress((IArrayElementReferenceOperation)operation),
        OperationKind.ImplicitIndexerReference => ImplicitIndexerAddress((IImplicitIndexerReferenceOperation)operation),
        _ => InlineArrayElementAddress((IInlineArrayAccessOperation)operation)
    };

    private EntrySet ArrayElementAddress(IArrayElementReferenceOperation element)
    {
        var whole = Evaluate(element.ArrayReference);
        foreach (var index in element.Indices)
            Evaluate(index);
        return Spread(whole);
    }

    private EntrySet ImplicitIndexerAddress(IImplicitIndexerReferenceOperation indexer)
    {
        var whole = Evaluate(indexer.Instance);
        Evaluate(indexer.Argument);
        return Spread(whole);
    }

    private EntrySet InlineArrayElementAddress(IInlineArrayAccessOperation inlineArray)
    {
        var whole = Address(inlineArray.Instance);
        Evaluate(inlineArray.Argument);
        return Spread(whole);
    }

    // A pointer indirection or element, which has no public operation type, and what only wraps a place.
    private EntrySet OtherAddress(IOperation operation)
    {
        if (operation.Kind != OperationKind.None || IsStackAllocation(operation))
            return Temporary(operation, Evaluate(operation));
        if (TryEvaluateDereferenceAddress(operation, out var deref))
            return deref;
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
        TryGetBodyResolved(plan.ResolveMethod(method, frame), out target);

    private bool TryGetBodyResolved(IMethodSymbol resolved, out CudaFunctionPlan target) =>
        plan.TryGetFunction(resolved, out target!) && !target.IsExternal && !target.HasAsmAttribute;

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

    private bool TryGetCanHold(ITypeSymbol type, out bool cached)
    {
        if (canHoldByRef is not null && canHoldByRef.TryGetValue(type, out cached))
            return true;
        if (canHoldCache is not null && canHoldCache.TryGetValue(type, out cached))
        {
            canHoldByRef ??= new Dictionary<ITypeSymbol, bool>(ReferenceEqualityComparer.Instance);
            canHoldByRef[type] = cached;
            return true;
        }
        cached = false;
        return false;
    }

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
        if (TryGetCanHold(type, out var cached))
            return cached;
        var seen = typeWalkSeen ??= new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
        seen.Clear();
        var hitCycle = false;
        var result = CanHoldUncached(type, seen, ref hitCycle);
        if (!hitCycle)
        {
            canHoldCache ??= new Dictionary<ITypeSymbol, bool>(SymbolEqualityComparer.Default);
            canHoldCache[type] = result;
            canHoldByRef ??= new Dictionary<ITypeSymbol, bool>(ReferenceEqualityComparer.Instance);
            canHoldByRef[type] = result;
        }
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
        if (TryGetCanHold(structure, out var cached))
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
        if (operation is null)
            return NullOnly;
        if (operation.Kind == OperationKind.ExpressionStatement)
            operation = ((IExpressionStatementOperation)operation).Operation;
        switch (operation.Kind)
        {
            case OperationKind.Literal:
            case OperationKind.FlowAnonymousFunction:
            case OperationKind.SizeOf:
                return Nothing;
            case OperationKind.LocalReference:
                return EvaluateLocalReference((ILocalReferenceOperation)operation);
            case OperationKind.ParameterReference:
                return EvaluateParameterReference((IParameterReferenceOperation)operation);
            case OperationKind.Parenthesized:
                var inner = Evaluate(((IParenthesizedOperation)operation).Operand);
                return inner.IsEmpty || ReferenceEquals(inner, Unknown) ? inner : FinalizeValue(operation, inner);
            case OperationKind.Binary:
                return EvaluateBinary((IBinaryOperation)operation);
            case OperationKind.Conversion:
                return EvaluateConversion((IConversionOperation)operation);
            case OperationKind.Unary:
                return EvaluateUnary((IUnaryOperation)operation);
            case OperationKind.SimpleAssignment:
                return FinalizeValue(operation, Assign((ISimpleAssignmentOperation)operation));
            case OperationKind.None:
                return EvaluateNone(operation);
            default:
                return FinalizeValue(operation, ReadByKind(operation));
        }
    }

    private EntrySet FinalizeValue(IOperation operation, EntrySet value)
    {
        if (operation.Type is not { } type)
            return value;
        if (IsNonAddressHoldingSpecialType(type.SpecialType))
            return value.IsEmpty || !value.ContainsReadOnlyMark() ? value : value.RemoveReadOnlyMark();
        if (type is IPointerTypeSymbol)
            return value;
        if (IsSpanType(type, out var readOnly))
        {
            if (readOnly)
                return value.Add(ReadOnlyMark);
            CheckWrite(value, operation.Syntax);
            return value;
        }
        return !value.IsEmpty && value.ContainsReadOnlyMark() && !CanHold(type) ? value.RemoveReadOnlyMark() : value;
    }

    private EntrySet EvaluateLocalReference(ILocalReferenceOperation operation)
    {
        var local = operation.Local;
        if (!moduleHasInlineArrays &&
            local.RefKind == RefKind.None &&
            IsNonAddressHoldingSpecialType(local.Type.SpecialType))
        {
            return Nothing;
        }
        return FinalizeValue(operation, ReadLocal(local));
    }

    private EntrySet EvaluateParameterReference(IParameterReferenceOperation operation)
    {
        var parameter = operation.Parameter;
        if (!moduleHasInlineArrays &&
            parameter.RefKind == RefKind.None &&
            IsNonAddressHoldingSpecialType(parameter.Type.SpecialType))
        {
            return Nothing;
        }
        return FinalizeValue(operation, ReadParameter(parameter));
    }

    private EntrySet EvaluateBinary(IBinaryOperation binary)
    {
        if (!moduleHasInlineArrays &&
            binary.OperatorMethod is null &&
            binary.OperatorKind is not (BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.ConditionalOr))
        {
            var left = Evaluate(binary.LeftOperand);
            var right = Evaluate(binary.RightOperand);
            if (left.IsEmpty && right.IsEmpty)
                return Nothing;
            if (binary.Type is { } binType && IsNonAddressHoldingSpecialType(binType.SpecialType))
            {
                if (IsOrdering(binary.OperatorKind) &&
                    binary.LeftOperand.Type is IPointerTypeSymbol &&
                    binary.RightOperand.Type is IPointerTypeSymbol)
                {
                    CheckPointerOrdering(left, right, binary.Syntax);
                }
                return Nothing;
            }
            return FinalizeValue(binary, CombinePreEvaluated(binary, left, right));
        }
        return FinalizeValue(binary, Combine(binary));
    }

    private EntrySet EvaluateConversion(IConversionOperation conversion)
    {
        if (!moduleHasInlineArrays &&
            conversion.OperatorMethod is null &&
            conversion.Type is not IPointerTypeSymbol &&
            !CudaEmissionPlan.IsTupleType(conversion.Operand.Type))
        {
            if (conversion.Type is { } convType && IsNonAddressHoldingSpecialType(convType.SpecialType))
            {
                Evaluate(conversion.Operand);
                return Nothing;
            }
            var value = Evaluate(conversion.Operand);
            if (value.IsEmpty)
                return IsSpanType(conversion.Type, out var readOnly) && readOnly ? ReadOnlyOnly : Nothing;
            return FinalizeValue(conversion, ConvertPreEvaluated(conversion, value));
        }
        return FinalizeValue(conversion, Convert(conversion));
    }

    private EntrySet EvaluateUnary(IUnaryOperation unary)
    {
        if (unary.OperatorMethod is null)
        {
            var value = Evaluate(unary.Operand);
            return value.IsEmpty || ReferenceEquals(value, Unknown) ? value : FinalizeValue(unary, value);
        }
        return FinalizeValue(unary, Arithmetic(unary));
    }

    private EntrySet EvaluateNone(IOperation operation)
    {
        if (IsStackAllocation(operation))
            return FinalizeValue(operation, Buffer(operation));
        if (TryEvaluateDereferenceAddress(operation, out var address))
            return FinalizeValue(operation, Load(address));
        return FinalizeValue(operation, ReadChildren(operation));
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
        if (operation is null)
            return NullOnly;
        switch (operation.Kind)
        {
            case OperationKind.Literal:
            case OperationKind.Discard:
            case OperationKind.SizeOf:
            case OperationKind.FlowAnonymousFunction:
                return Nothing;
            case OperationKind.LocalReference:
                return ReadLocal(((ILocalReferenceOperation)operation).Local);
            case OperationKind.ParameterReference:
                return ReadParameter(((IParameterReferenceOperation)operation).Parameter);
            case OperationKind.Binary:
                return Combine((IBinaryOperation)operation);
            case OperationKind.SimpleAssignment:
                return Assign((ISimpleAssignmentOperation)operation);
            case OperationKind.Conversion:
                return Convert((IConversionOperation)operation);
            case OperationKind.Parenthesized:
                return Evaluate(((IParenthesizedOperation)operation).Operand);
            case OperationKind.Unary:
                var unary = (IUnaryOperation)operation;
                return unary.OperatorMethod is null ? Evaluate(unary.Operand) : Arithmetic(unary);
            case OperationKind.None:
                if (IsStackAllocation(operation))
                    return Buffer(operation);
                return TryEvaluateDereferenceAddress(operation, out var deref)
                    ? Load(deref)
                    : ReadChildren(operation);
            default:
                return ReadByKind(operation);
        }
    }

    private EntrySet ReadByKind(IOperation operation)
    {
        switch (operation.Kind)
        {
            case OperationKind.Invocation:
                return ReadInvocation((IInvocationOperation)operation);
            case OperationKind.CompoundAssignment:
            case OperationKind.Increment:
            case OperationKind.Decrement:
                return Arithmetic(operation);
            case OperationKind.FieldReference:
                var fieldRef = (IFieldReferenceOperation)operation;
                return IsElements(fieldRef.Field)
                    ? Elements(operation, fieldRef.Field)
                    : Load(Address(operation));
            case OperationKind.ArrayElementReference:
                var arrayElement = (IArrayElementReferenceOperation)operation;
                return arrayElement.Indices is [IRangeOperation]
                    ? ElementCopy(arrayElement)
                    : Load(ArrayElementAddress(arrayElement));
            case OperationKind.InstanceReference:
                return Load(state.Get(InstanceObject(InstanceOwner())));
            case OperationKind.InlineArrayAccess:
                return Load(Address(operation));
            case OperationKind.ImplicitIndexerReference:
                return Indexed((IImplicitIndexerReferenceOperation)operation);
            case OperationKind.PropertyReference:
                return Property((IPropertyReferenceOperation)operation);
            case OperationKind.DefaultValue:
                return operation.Type is IPointerTypeSymbol ? NullOnly : Nothing;
            case OperationKind.Discard:
                return Nothing;
            case OperationKind.AddressOf:
                return Address(((IAddressOfOperation)operation).Reference);
            default:
                return ReadOtherKind(operation);
        }
    }

    private EntrySet ReadOtherKind(IOperation operation)
    {
        switch (operation.Kind)
        {
            case OperationKind.FlowCaptureReference:
                return state.Get(CapturedValueObject(frame.Symbol, ((IFlowCaptureReferenceOperation)operation).Id));
            case OperationKind.FlowCapture:
                return Capture((IFlowCaptureOperation)operation);
            case OperationKind.TupleBinary:
                return CompareTuples((ITupleBinaryOperation)operation);
            case OperationKind.DeconstructionAssignment:
                return Deconstruct((IDeconstructionAssignmentOperation)operation);
            case OperationKind.Tuple:
                return Tuple((ITupleOperation)operation);
            case OperationKind.ObjectCreation:
                return Create((IObjectCreationOperation)operation);
            case OperationKind.CollectionExpression:
            case OperationKind.ArrayCreation:
                return Buffer(operation);
            case OperationKind.Conditional:
                return operation is IConditionalOperation { WhenFalse: { } whenFalse } conditional
                    ? ReadConditional(conditional, whenFalse)
                    : ReadChildren(operation);
            case OperationKind.DeclarationExpression:
                return Read(((IDeclarationExpressionOperation)operation).Expression);
            default:
                return ReadChildren(operation);
        }
    }

    private EntrySet ReadChildren(IOperation operation)
    {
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

        var entrySnap = state.SaveSnapshot();
        var left = conditional.IsRef ? Load(Address(conditional.WhenTrue)) : Evaluate(conditional.WhenTrue);
        if (ReferenceEquals(state.Contents, entrySnap.Contents))
        {
            var rightUnchanged = conditional.IsRef ? Load(Address(whenFalse)) : Evaluate(whenFalse);
            state.JoinSnapshotInPlace(entrySnap);
            return left.Union(rightUnchanged);
        }
        var trueState = state;
        state = State.FromSnapshot(entrySnap);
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

        var entrySnap = state.SaveSnapshot();
        var left = Address(conditional.WhenTrue);
        if (ReferenceEquals(state.Contents, entrySnap.Contents))
        {
            var rightUnchanged = Address(whenFalse);
            state.JoinSnapshotInPlace(entrySnap);
            return left.Union(rightUnchanged);
        }
        var trueState = state;
        state = State.FromSnapshot(entrySnap);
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
        return ReferenceEquals(indexer.Type, indexer.Instance.Type) ||
            SymbolEqualityComparer.Default.Equals(indexer.Type, indexer.Instance.Type)
            ? whole
            : Load(Spread(whole));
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
        return value.IsEmpty ? Nothing : ConvertPreEvaluated(conversion, value);
    }

    private EntrySet ConvertPreEvaluated(IConversionOperation conversion, EntrySet value)
    {
        if (conversion.Type is IPointerTypeSymbol to && conversion.Operand.Type is IPointerTypeSymbol from &&
            !ReferenceEquals(to, from) &&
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
        return CombinePreEvaluated(binary, left, right);
    }

    private EntrySet CombinePreEvaluated(IBinaryOperation binary, EntrySet left, EntrySet right)
    {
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
        var entrySnap = state.SaveSnapshot();
        Evaluate(binary.RightOperand);
        state.JoinSnapshotInPlace(entrySnap);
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
        if (value.IsEmpty || !value.HasDynamicObject)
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
        if (value.IsEmpty || !value.HasDynamicObject)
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
            if (!scalarValue.IsEmpty && arrays is not null)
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
        instance = method.MethodKind == MethodKind.AnonymousFunction ? null : invocation.Instance;
        var info = ResolveCallInfo(method);

        if (!moduleHasInlineArrays &&
            instance is null &&
            !method.ReturnsByRef &&
            !method.ReturnsByRefReadonly &&
            TryInvokePureScalarFast(invocation, info, out var fastResult))
        {
            return fastResult;
        }
        if (!moduleHasInlineArrays &&
            info.Call?.Kind is null or CudaCallKind.PlannedFunction &&
            info.BodyTarget is { } plannedTarget)
        {
            return InvokePlannedBodyDirect(invocation, instance, plannedTarget);
        }

        return InvokeGeneral(invocation, instance, method, info);
    }

    private ResolvedCallInfo ResolveCallInfo(IMethodSymbol method)
    {
        if (!method.IsGenericMethod)
        {
            if (resolvedCallsByRef is not null && resolvedCallsByRef.TryGetValue(method, out var byRef))
                return byRef;
            var resolvedNonGeneric = plan.ResolveMethod(method, frame);
            var infoNonGeneric = GetOrBuildResolvedCallInfo(resolvedNonGeneric);
            resolvedCallsByRef ??= new Dictionary<IMethodSymbol, ResolvedCallInfo>(ReferenceEqualityComparer.Instance);
            resolvedCallsByRef.Add(method, infoNonGeneric);
            return infoNonGeneric;
        }
        var resolved = plan.ResolveMethod(method, frame);
        return GetOrBuildResolvedCallInfo(resolved);
    }

    private ResolvedCallInfo GetOrBuildResolvedCallInfo(IMethodSymbol resolved)
    {
        if (resolvedCallsBySymbol is not null && resolvedCallsBySymbol.TryGetValue(resolved, out var cached))
            return cached;
        var call = plan.GetCallPlan(resolved);
        var hasBody = TryGetBodyResolved(resolved, out var bodyTarget);
        var pureBodyNonHolding = hasBody &&
            IsPureScalarCallee(bodyTarget) &&
            !CanHold(bodyTarget.Symbol.ReturnType);
        var pureExternalKind = !hasBody &&
            call is null or
            {
                Kind: CudaCallKind.Direct or CudaCallKind.CompareTo or CudaCallKind.SizeOf or
                    CudaCallKind.Unroll or CudaCallKind.AnyOrder or CudaCallKind.FunctionsFloatFtz or
                    CudaCallKind.FunctionsCall
            };
        var info = new ResolvedCallInfo(resolved, call, hasBody ? bodyTarget : null, pureBodyNonHolding, pureExternalKind);
        resolvedCallsBySymbol ??= new Dictionary<IMethodSymbol, ResolvedCallInfo>(SymbolEqualityComparer.Default);
        resolvedCallsBySymbol.Add(resolved, info);
        return info;
    }

    private bool TryInvokePureScalarFast(
        IInvocationOperation invocation,
        in ResolvedCallInfo info,
        out EntrySet result)
    {
        if (info.BodyTarget is { } bodyTarget)
        {
            if (info.IsPureScalarBodyNonHolding)
            {
                foreach (var argument in invocation.Arguments)
                    Evaluate(argument.Value);
                MarkEntered(bodyTarget.Symbol);
                result = Nothing;
                return true;
            }
            result = Nothing;
            return false;
        }
        if (!info.IsPureScalarExternalKind ||
            invocation.Type is not { } returnType ||
            !IsNonAddressHoldingSpecialType(returnType.SpecialType))
        {
            result = Nothing;
            return false;
        }
        foreach (var argument in invocation.Arguments)
        {
            if (argument.Parameter is { RefKind: not RefKind.None } ||
                argument.Value.Type is not { } argType ||
                !IsNonAddressHoldingSpecialType(argType.SpecialType))
            {
                result = Nothing;
                return false;
            }
        }
        foreach (var argument in invocation.Arguments)
            Evaluate(argument.Value);
        result = Nothing;
        return true;
    }

    private EntrySet InvokePlannedBodyDirect(
        IInvocationOperation invocation,
        IOperation? instance,
        CudaFunctionPlan target)
    {
        var instanceValue = instance is null ? Nothing : InstanceOperand(instance).Value;
        var argCount = invocation.Arguments.Length;
        EntrySet[] arguments = argCount == 0 ? [] : new EntrySet[argCount];
        for (var index = 0; index < argCount; index++)
        {
            var argument = invocation.Arguments[index];
            var ordinal = argument.Parameter?.Ordinal ?? index;
            arguments[ordinal] = argument.Parameter is { RefKind: not RefKind.None }
                ? Address(argument.Value)
                : Evaluate(argument.Value);
        }
        return Run(target, instanceValue, arguments);
    }

    private EntrySet InvokeGeneral(
        IInvocationOperation invocation,
        IOperation? instance,
        IMethodSymbol method,
        in ResolvedCallInfo info)
    {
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

        if (info.Call is { } call && CudaFunctionsMetadata.IsFunctionsCallKind(call.Kind))
            return AnalyzeFunctionsCall(invocation, info.Resolved, call, operands);
        if (TryAnalyzeLanguageCall(invocation, info.Call?.Kind, operands, out var languageResult))
            return languageResult;
        CheckIntrinsicWrite(invocation, info.Call?.Kind, operands);
        if (info.BodyTarget is { } target)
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
            method.ReturnsByRef || method.ReturnsByRefReadonly);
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
            return ReferenceEquals(leftParam.Parameter, rightParam.Parameter) ||
                SymbolEqualityComparer.Default.Equals(leftParam.Parameter, rightParam.Parameter);
        }
        if (origin is ILocalReferenceOperation leftLocal &&
            target is ILocalReferenceOperation rightLocal)
        {
            return ReferenceEquals(leftLocal.Local, rightLocal.Local) ||
                SymbolEqualityComparer.Default.Equals(leftLocal.Local, rightLocal.Local);
        }
        return TryGetIndexedBase(origin, out var leftBase, out var leftIndex) &&
            TryGetIndexedBase(target, out var rightBase, out var rightIndex) &&
            (ReferenceEquals(leftBase, rightBase) || SymbolEqualityComparer.Default.Equals(leftBase, rightBase)) &&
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
        if (!value.HasDynamicObject)
            return false;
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
        if (TryMarkReported(location))
            EmitDiagnostic(Diagnostic.Create(CudaDiagnostics.ViewEscape, location, syntax.ToString()), false);
    }

    private void Report(SyntaxNode syntax)
    {
        var location = syntax.GetLocation();
        if (TryMarkReported(location))
            EmitDiagnostic(Diagnostic.Create(CudaDiagnostics.UnsupportedSyntax, location, syntax.Kind().ToString()), false);
    }

    private bool TryMarkReported(Location location)
    {
        reported ??= [];
        return reported.Add(location);
    }

    private void EmitDiagnostic(Diagnostic diagnostic, bool isUnfollowed)
    {
        if (sharedCaches is not null)
        {
            orderedDiagnostics ??= [];
            orderedDiagnostics.Add((diagnostic, isUnfollowed));
        }
        else if (isUnfollowed)
        {
            unfollowed ??= [];
            unfollowed.Add(diagnostic);
        }
        else
        {
            diagnostics.Add(diagnostic);
        }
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

    private readonly record struct ObjectKey(object Key, ObjectKind Kind, int OwnerId);

    private sealed class StructuredBodyInfo(IBlockOperation body, HashSet<ILocalSymbol>? escapedLocals)
    {
        public IBlockOperation Body { get; } = body;

        public HashSet<ILocalSymbol>? EscapedLocals { get; } = escapedLocals;
    }

    private sealed class SharedAnalysisCaches(
        Dictionary<IMethodSymbol, ControlFlowGraph>? graphs,
        Dictionary<IMethodSymbol, StructuredBodyInfo?>? structuredBodies,
        Dictionary<IMethodSymbol, StructuredBodyInfo?>? structuredBodiesByRef,
        Dictionary<IMethodSymbol, bool>? pureScalarCallees,
        Dictionary<IMethodSymbol, bool>? pureScalarCalleesByRef)
    {
        public Dictionary<IMethodSymbol, ControlFlowGraph>? Graphs { get; } = graphs;

        public Dictionary<IMethodSymbol, StructuredBodyInfo?>? StructuredBodies { get; } = structuredBodies;

        public Dictionary<IMethodSymbol, StructuredBodyInfo?>? StructuredBodiesByRef { get; } = structuredBodiesByRef;

        public Dictionary<IMethodSymbol, bool>? PureScalarCallees { get; } = pureScalarCallees;

        public Dictionary<IMethodSymbol, bool>? PureScalarCalleesByRef { get; } = pureScalarCalleesByRef;
    }

    private sealed class FunctionParamInfo(
        int functionId,
        int originalMethodId,
        int[] parameterVarIds,
        bool[] parameterReadOnly,
        bool idsStrictlyAscending)
    {
        public int FunctionId { get; } = functionId;

        public int OriginalMethodId { get; } = originalMethodId;

        public int[] ParameterVarIds { get; } = parameterVarIds;

        public bool[] ParameterReadOnly { get; } = parameterReadOnly;

        public bool IdsStrictlyAscending { get; } = idsStrictlyAscending;
    }

    private readonly record struct PureScalarCallInfo(
        CudaFunctionPlan? BodyTarget,
        bool IsDisallowedCallKind,
        bool IsDirectlyPure);

    private readonly record struct ResolvedCallInfo(
        IMethodSymbol Resolved,
        CudaCallPlan? Call,
        CudaFunctionPlan? BodyTarget,
        bool IsPureScalarBodyNonHolding,
        bool IsPureScalarExternalKind);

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
        private const byte FlagHasReadOnlyMark = 1 << 0;
        private const byte FlagHasReadOnlyObject = 1 << 1;
        private const byte FlagHasElsewhere = 1 << 2;
        private const byte FlagHasDynamicObject = 1 << 3;
        private const byte FlagHasUnknownArray = 1 << 4;
        private const byte FlagHasNonPlain = 1 << 5;
        private const byte FlagHasNonEmptyAt = 1 << 6;

        public static EntrySet Empty { get; } = new([]);

        private readonly Entry[] entries;
        private readonly int hashCode;
        private readonly byte flags;

        private EntrySet(Entry[] entries)
        {
            this.entries = entries;
            if (entries.Length == 0)
            {
                hashCode = 0;
                flags = 0;
                return;
            }
            var hash = new HashCode();
            byte computedFlags = 0;
            foreach (var entry in entries)
            {
                hash.Add(entry);
                computedFlags |= ComputeEntryFlags(entry);
            }
            hashCode = hash.ToHashCode();
            flags = computedFlags;
        }

        private static byte ComputeEntryFlags(in Entry entry)
        {
            byte computed = 0;
            var obj = entry.To.Object;
            if (obj == ReadOnlyMemory)
            {
                computed |= FlagHasReadOnlyObject;
                if (entry.At.Length == 0 && entry.To.Path.Length == 0 &&
                    !entry.To.Exact && !entry.To.Moved && !entry.To.Distance)
                {
                    computed |= FlagHasReadOnlyMark;
                }
            }
            else if (obj == Elsewhere)
            {
                computed |= FlagHasElsewhere;
            }
            else if (obj == UnknownArray)
            {
                computed |= FlagHasUnknownArray;
            }
            else if (obj >= FirstDynamicObject)
            {
                computed |= FlagHasDynamicObject;
            }
            if (entry.At.Length != 0)
                computed |= FlagHasNonEmptyAt | FlagHasNonPlain;
            else if (entry.To.Path.Length != 0 || entry.To.Exact)
                computed |= FlagHasNonPlain;
            return computed;
        }

        public int Count => entries.Length;

        public bool IsEmpty => entries.Length == 0;

        public bool HasReadOnlyObject => (flags & FlagHasReadOnlyObject) != 0;

        public bool HasElsewhere => (flags & FlagHasElsewhere) != 0;

        public bool HasDynamicObject => (flags & FlagHasDynamicObject) != 0;

        public bool HasUnknownArray => (flags & FlagHasUnknownArray) != 0;

        public bool HasNonPlain => (flags & FlagHasNonPlain) != 0;

        public bool HasNonEmptyAt => (flags & FlagHasNonEmptyAt) != 0;

        public Entry this[int index] => entries[index];

        public Enumerator GetEnumerator() => new(entries);

        public static EntrySet Singleton(Entry entry) => new([entry]);

        public static EntrySet FromSortedPair(Entry first, Entry second) => new([first, second]);

        public static EntrySet FromSortedTriple(Entry first, Entry second, Entry third) => new([first, second, third]);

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

        private static EntrySet PairOrCached(Entry first, Entry second)
        {
            if (first == OutsideEntry)
            {
                if (second == ReadOnlyMark)
                    return UnknownReadOnly;
                if (second == NullMark)
                    return UnknownNull;
            }
            return new([first, second]);
        }

        private static EntrySet TripleOrCached(Entry first, Entry second, Entry third) =>
            first == OutsideEntry && second == ReadOnlyMark && third == NullMark
                ? UnknownReadOnlyNull
                : new([first, second, third]);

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
                return cmp < 0
                    ? PairOrCached(items[0], items[1])
                    : PairOrCached(items[1], items[0]);
            }
            items.Sort(EntryComparer.Instance);
            var unique = 1;
            for (var i = 1; i < count; i++)
            {
                if (CompareEntries(items[i], items[unique - 1]) != 0)
                    items[unique++] = items[i];
            }
            if (unique == 1)
                return SingletonOrCached(items[0]);
            if (unique == 2)
                return PairOrCached(items[0], items[1]);
            if (unique == 3)
                return TripleOrCached(items[0], items[1], items[2]);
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

        public bool ContainsReadOnlyMark() => (flags & FlagHasReadOnlyMark) != 0;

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
                return cmp < 0
                    ? PairOrCached(entries[0], entry)
                    : PairOrCached(entry, entries[0]);
            }
            if (length == 2 &&
                (ReferenceEquals(this, UnknownReadOnly) && entry == NullMark ||
                 ReferenceEquals(this, UnknownNull) && entry == ReadOnlyMark))
            {
                return UnknownReadOnlyNull;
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
            if ((flags & FlagHasReadOnlyMark) == 0)
                return this;
            if (ReferenceEquals(this, UnknownReadOnly))
                return Unknown;
            if (ReferenceEquals(this, UnknownReadOnlyNull))
                return UnknownNull;
            var length = entries.Length;
            if (length == 1)
                return Empty;
            var idx = entries[0] == ReadOnlyMark ? 0 : 1;
            if (length == 2)
                return SingletonOrCached(entries[1 - idx]);
            if (length == 3)
                return PairOrCached(entries[idx == 0 ? 1 : 0], entries[2]);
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
            if (k == 2)
                return PairOrCached(buffer[0], buffer[1]);
            if (k == 3)
                return TripleOrCached(buffer[0], buffer[1], buffer[2]);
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

        public void PopulateState(State target)
        {
            for (var i = 0; i < objectIds.Length; i++)
                target.SetInPlace(objectIds[i], values[i]);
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

    /// <summary>What every object holds. Uses copy-on-write sharing across branches and loops.</summary>
    private sealed class State
    {
        private static readonly Dictionary<int, EntrySet> EmptyContents = [];

        private Dictionary<int, EntrySet> contents;
        private bool isShared;
        private bool hasElsewhere;

        public State()
        {
            contents = EmptyContents;
            isShared = true;
            hasElsewhere = false;
        }

        public State(int capacity)
        {
            if (capacity <= 0)
            {
                contents = EmptyContents;
                isShared = true;
            }
            else
            {
                contents = new Dictionary<int, EntrySet>(capacity);
                isShared = false;
            }
            hasElsewhere = false;
        }

        private State(Dictionary<int, EntrySet> contents, bool isShared, bool hasElsewhere)
        {
            this.contents = contents;
            this.isShared = isShared;
            this.hasElsewhere = hasElsewhere;
        }

        public bool IsEmpty => contents.Count == 0;

        public bool HasElsewhere => hasElsewhere;

        public Dictionary<int, EntrySet> Contents => contents;

        public Dictionary<int, EntrySet>.Enumerator GetEnumerator() => contents.GetEnumerator();

        public EntrySet Get(int index) =>
            contents.Count == 0 ? Nothing : contents.GetValueOrDefault(index, Nothing);

        public EntrySet GetElsewhere() =>
            hasElsewhere ? contents[Elsewhere] : Nothing;

        public State Clone()
        {
            if (contents.Count == 0)
                return new State();
            isShared = true;
            return new State(contents, true, hasElsewhere);
        }

        public Snapshot SaveSnapshot()
        {
            isShared = true;
            return new Snapshot(contents, hasElsewhere);
        }

        public void RestoreSnapshot(Snapshot snapshot)
        {
            contents = snapshot.Contents;
            hasElsewhere = snapshot.HasElsewhere;
            isShared = true;
        }

        public static State FromSnapshot(Snapshot snapshot) =>
            new(snapshot.Contents, true, snapshot.HasElsewhere);

        private void EnsureMutable()
        {
            if (!isShared)
                return;
            contents = contents.Count == 0
                ? []
                : new Dictionary<int, EntrySet>(contents);
            isShared = false;
        }

        public void SetInPlace(int index, EntrySet value)
        {
            if (value.IsEmpty)
            {
                if (contents.Count == 0 || !contents.ContainsKey(index))
                    return;
                EnsureMutable();
                contents.Remove(index);
                if (index == Elsewhere)
                    hasElsewhere = false;
                return;
            }
            if (contents.TryGetValue(index, out var existing) &&
                (ReferenceEquals(existing, value) || existing.Equals(value)))
            {
                return;
            }
            EnsureMutable();
            contents[index] = value;
            if (index == Elsewhere)
                hasElsewhere = true;
        }

        public void PushPassedOutRoots(List<ObjectKey> objectKeys, Stack<Entry> pending)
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
            var methodId = analysis.FunctionObject(method);
            var originalMethodId = analysis.FunctionObject(method.OriginalDefinition);
            List<int>? toRemove = null;
            foreach (var key in contents.Keys)
            {
                if (analysis.IsVariableOf(key, methodId, originalMethodId))
                {
                    toRemove ??= [];
                    toRemove.Add(key);
                }
            }
            if (toRemove is null)
                return;
            EnsureMutable();
            foreach (ref readonly var key in CollectionsMarshal.AsSpan(toRemove))
                contents.Remove(key);
        }

        public void RemoveAll(HashSet<int> excluded)
        {
            if (contents.Count == 0 || excluded.Count == 0)
                return;
            List<int>? toRemove = null;
            if (excluded.Count <= contents.Count)
            {
                foreach (var index in excluded)
                {
                    if (contents.ContainsKey(index))
                    {
                        toRemove ??= [];
                        toRemove.Add(index);
                    }
                }
            }
            else
            {
                foreach (var key in contents.Keys)
                {
                    if (excluded.Contains(key))
                    {
                        toRemove ??= [];
                        toRemove.Add(key);
                    }
                }
            }
            if (toRemove is null)
                return;
            EnsureMutable();
            foreach (ref readonly var key in CollectionsMarshal.AsSpan(toRemove))
            {
                contents.Remove(key);
                if (key == Elsewhere)
                    hasElsewhere = false;
            }
        }

        public State ExtractOnly(HashSet<int> kept)
        {
            var extracted = new State(Math.Min(contents.Count, kept.Count));
            if (kept.Count <= contents.Count)
            {
                foreach (var key in kept)
                {
                    if (contents.TryGetValue(key, out var value))
                    {
                        extracted.EnsureMutable();
                        extracted.contents.Add(key, value);
                        if (key == Elsewhere)
                            extracted.hasElsewhere = true;
                    }
                }
                return extracted;
            }
            foreach (var (key, value) in contents)
            {
                if (kept.Contains(key))
                {
                    extracted.EnsureMutable();
                    extracted.contents.Add(key, value);
                    if (key == Elsewhere)
                        extracted.hasElsewhere = true;
                }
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
            EnsureMutable();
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
            if (isShared)
            {
                if (contents.TryGetValue(index, out var existing))
                {
                    if (ReferenceEquals(existing, value) || existing.Equals(value))
                        return;
                    var union = existing.Union(value);
                    if (ReferenceEquals(union, existing))
                        return;
                    EnsureMutable();
                    contents[index] = union;
                }
                else
                {
                    EnsureMutable();
                    contents.Add(index, value);
                    if (index == Elsewhere)
                        hasElsewhere = true;
                }
                return;
            }
            ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(contents, index, out var exists);
            if (!exists)
            {
                slot = value;
                if (index == Elsewhere)
                    hasElsewhere = true;
                return;
            }
            if (ReferenceEquals(slot, value))
                return;
            var merged = slot!.Union(value);
            if (!ReferenceEquals(merged, slot))
                slot = merged;
        }

        public void JoinNonLocalVariables(State source, List<ObjectKey> objectKeys, int originalMethodId)
        {
            foreach (var (index, value) in source.contents)
            {
                var entry = objectKeys[index];
                if (entry.Kind == ObjectKind.Variable && entry.OwnerId == originalMethodId)
                    continue;
                JoinEntryInPlace(index, value);
            }
        }

        public bool JoinSnapshotInPlace(Snapshot other) =>
            JoinDictionaryInPlace(other.Contents, other.HasElsewhere);

        /// <summary>Merges <paramref name="other"/> into this state; returns true if any entry changed.</summary>
        public bool JoinInPlace(State other)
        {
            if (ReferenceEquals(this, other) ||
                ReferenceEquals(contents, other.contents) ||
                other.contents.Count == 0)
            {
                return false;
            }
            if (contents.Count == 0)
            {
                other.isShared = true;
                contents = other.contents;
                hasElsewhere = other.hasElsewhere;
                isShared = true;
                return true;
            }
            return JoinDictionaryInPlace(other.contents, other.hasElsewhere);
        }

        private bool JoinDictionaryInPlace(Dictionary<int, EntrySet> otherContents, bool otherHasElsewhere)
        {
            if (ReferenceEquals(contents, otherContents) || otherContents.Count == 0)
                return false;
            if (contents.Count == 0)
            {
                contents = otherContents;
                hasElsewhere = otherHasElsewhere;
                isShared = true;
                return true;
            }
            var changed = false;
            foreach (var (index, value) in otherContents)
            {
                if (isShared)
                {
                    if (JoinOneShared(index, value))
                        changed = true;
                    continue;
                }
                if (JoinOneMutable(index, value))
                    changed = true;
            }
            return changed;
        }

        private bool JoinOneShared(int index, EntrySet value)
        {
            if (contents.TryGetValue(index, out var existing))
            {
                if (ReferenceEquals(existing, value) || existing.Equals(value))
                    return false;
                var union = existing.Union(value);
                if (ReferenceEquals(union, existing))
                    return false;
                EnsureMutable();
                contents[index] = union;
                return true;
            }
            EnsureMutable();
            contents.Add(index, value);
            if (index == Elsewhere)
                hasElsewhere = true;
            return true;
        }

        private bool JoinOneMutable(int index, EntrySet value)
        {
            ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(contents, index, out var exists);
            if (!exists)
            {
                slot = value;
                if (index == Elsewhere)
                    hasElsewhere = true;
                return true;
            }
            if (ReferenceEquals(slot, value))
                return false;
            var union = slot!.Union(value);
            if (ReferenceEquals(union, slot))
                return false;
            slot = union;
            return true;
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
            SortKeyArrays(objectIds, values);
            return new CallStateKey(functionId, objectIds, values);
        }

        public readonly record struct Snapshot(Dictionary<int, EntrySet> Contents, bool HasElsewhere);
    }
}
