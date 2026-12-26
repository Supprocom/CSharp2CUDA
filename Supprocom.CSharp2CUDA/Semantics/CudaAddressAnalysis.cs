using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.FlowAnalysis;
using Microsoft.CodeAnalysis.Operations;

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

    private static readonly Target Outside = new(Elsewhere, string.Empty, false);
    private static readonly ImmutableHashSet<Entry> Nothing = ImmutableHashSet<Entry>.Empty;
    private static readonly Entry ReadOnlyMark = new(string.Empty, new Target(ReadOnlyMemory, string.Empty, false));
    private static readonly Entry NullMark = new(string.Empty, new Target(NullPointer, string.Empty, false));
    private static readonly ImmutableHashSet<Entry> Unknown = Nothing.Add(new Entry(string.Empty, Outside));

    private readonly Dictionary<(object Key, ObjectKind Kind), int> objects = [];
    private readonly List<(object Key, ObjectKind Kind)> keys =
        [
            (string.Empty, ObjectKind.Elsewhere),
            (string.Empty, ObjectKind.ReadOnly),
            (string.Empty, ObjectKind.UnknownArray),
            (string.Empty, ObjectKind.NullPointer)
        ];
    private readonly Dictionary<IMethodSymbol, ControlFlowGraph> graphs = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<SyntaxNode, ControlFlowGraph> initializerGraphs = [];
    private readonly Dictionary<string, (State State, ImmutableHashSet<Entry> Returned, int[] Replaced, (int Variable, string Path)[] Written, bool WroteMemory)> calls =
        new(StringComparer.Ordinal);
    private readonly HashSet<IMethodSymbol> entered = new(SymbolEqualityComparer.Default);
    private readonly HashSet<IMethodSymbol> running = new(SymbolEqualityComparer.Default);
    private readonly HashSet<Location> reported = [];
    private readonly List<Diagnostic> unfollowed = [];
    private readonly Dictionary<int, CudaLocalArrayUse> arrays = [];
    private readonly Dictionary<SyntaxNode, CudaLocalArrayUse> uses = [];
    private readonly Dictionary<INamedTypeSymbol, bool> explicitLayoutCache = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ITypeSymbol, bool> canHoldCache = new(SymbolEqualityComparer.Default);

    /// <summary>What holds each array that a function makes, by the expression that makes it.</summary>
    public IReadOnlyDictionary<SyntaxNode, CudaLocalArrayUse> LocalArrays => uses;

    /// <summary>Diagnostics for bodies that had no control flow graph and could not be analyzed.</summary>
    public ImmutableArray<Diagnostic> UnfollowedDiagnostics => [.. unfollowed];

    private State state = State.Empty;
    private CudaFunctionPlan frame = null!;

    public void Analyze()
    {
        AnalyzeFunctions(true);
        AnalyzeFunctions(false);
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
            state = State.Empty;
            var parameterCount = function.Symbol.Parameters.Length;
            ImmutableHashSet<Entry>[] arguments = parameterCount == 0 ? [] : new ImmutableHashSet<Entry>[parameterCount];
            for (var index = 0; index < arguments.Length; index++)
                arguments[index] = Unknown;
            Run(function, Unknown, arguments);
        }
    }

    private ImmutableHashSet<Entry> Run(
        CudaFunctionPlan function,
        ImmutableHashSet<Entry> instance,
        IReadOnlyList<ImmutableHashSet<Entry>> arguments)
    {
        var symbol = function.Symbol;
        // Recursion is refused before; the guard only keeps the analysis finite.
        if (running.Contains(symbol))
            return Unknown;
        entered.Add(symbol);
        state = state.Without(index => IsVariableOf(index, symbol));
        var parameters = symbol.OriginalDefinition.Parameters;
        var roots = new List<int>(parameters.Length + 3)
        {
            Elsewhere,
            ReadOnlyMemory,
            Get(symbol.OriginalDefinition, ObjectKind.Instance)
        };
        state = state.Set(roots[^1], instance);
        Wrote(roots[^1], string.Empty);
        for (var index = 0; index < parameters.Length && index < arguments.Count; index++)
        {
            roots.Add(Variable(parameters[index]));
            Wrote(roots[^1], string.Empty);
            // A ref parameter holds an address of the caller's; the mark belongs to what a by value parameter points to.
            var readOnly = parameters[index].RefKind == RefKind.None &&
                plan.HasAttribute(parameters[index], CudaEmissionPlan.ReadOnlyAttributeName);
            state = state.Set(roots[^1], readOnly ? arguments[index].Add(ReadOnlyMark) : arguments[index]);
        }

        // A method sees only what it can reach from what it is given, so calls that agree there are followed once.
        // A local function or lambda also sees the variables that it captures, so it gets everything.
        var captures = symbol.MethodKind is MethodKind.LocalFunction or MethodKind.AnonymousFunction;
        var seen = captures ? null : state.Reach(roots);
        var caller = state;
        if (seen is not null)
            state = state.KeepOnly(seen);
        var since = replaced.Count;
        var result = Follow(function);
        // What the call replaced (including against caller marks added since the cached call) is also replaced in
        // caller, result.State, and result.Returned.
        for (var index = since; index < replaced.Count; index++)
            caller = caller.Replace(replaced[index], UnknownArray);
        state = seen is null ? result.State : caller.Without(seen).Join(result.State);
        for (var index = since; index < replaced.Count; index++)
            state = state.Replace(replaced[index], UnknownArray);
        return Current(result.Returned, since);
    }

    private (State State, ImmutableHashSet<Entry> Returned, int[] Replaced, (int Variable, string Path)[] Written, bool WroteMemory) Follow(CudaFunctionPlan function)
    {
        var symbol = function.Symbol;
        var key = state.Describe(Get(symbol, ObjectKind.Function));
        if (calls.TryGetValue(key, out var result))
        {
            foreach (var (variable, path) in result.Written)
                Wrote(variable, path);
            if (result.WroteMemory)
                WroteAllInMemory();
            foreach (var mark in result.Replaced)
                Replace(mark);
            return result;
        }

        var since = replaced.Count;
        var writtenSince = writtenPlaces.Count;
        var memorySince = memoryWriteCount;
        var caller = frame;
        frame = function;
        running.Add(symbol);
        var exit = Body(function);
        running.Remove(symbol);
        frame = caller;
        var returned = exit.Get(Get(symbol, ObjectKind.Returned));
        exit = exit.Without(index => IsVariableOf(index, symbol));
        FindPassedOut(symbol.OriginalDefinition, exit, returned);
        result = (
            exit,
            returned,
            SliceDistinct(replaced, since),
            SliceDistinct(writtenPlaces, writtenSince),
            memoryWriteCount > memorySince);
        calls.Add(key, result);
        return result;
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
            var instance = Load(PointerTo(Get(function.Symbol.OriginalDefinition, ObjectKind.Instance)));
            foreach (var parameter in function.Symbol.OriginalDefinition.Parameters)
                Store(Member(instance, parameter), Load(PointerTo(Variable(parameter))));
        }
        if (function.Syntax.InitializedRecord is { } record)
        {
            foreach (var (_, clause) in CudaFunctionSource.GetInstanceInitializers(record))
                state = GetInitializerGraph(function, clause) is { } initializer ? Solve(initializer) : Unfollowed(function);
        }
        if (function.Syntax.IsRecordConstructor)
            return state;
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
        graph = function.Model.GetOperation(clause) switch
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

    private State Solve(ControlFlowGraph graph)
    {
        var entries = new State?[graph.Blocks.Length];
        entries[0] = state;
        var pending = new SortedSet<int> { 0 };
        while (pending.Count > 0)
        {
            var ordinal = pending.Min;
            pending.Remove(ordinal);
            var block = graph.Blocks[ordinal];
            state = entries[ordinal]!;
            foreach (var operation in block.Operations)
                Evaluate(operation);
            if (block.BranchValue is { } branch)
            {
                if (block.FallThroughSuccessor?.Semantics == ControlFlowBranchSemantics.Return)
                    Return(branch);
                else
                    Evaluate(branch);
            }
            Flow(block.FallThroughSuccessor, entries, pending);
            Flow(block.ConditionalSuccessor, entries, pending);
        }
        return entries[^1] ?? state;
    }

    private void Flow(ControlFlowBranch? branch, State?[] entries, SortedSet<int> pending)
    {
        if (branch?.Destination is not { } destination)
            return;
        var known = entries[destination.Ordinal];
        var joined = known is null ? state : known.Join(state);
        if (ReferenceEquals(joined, known))
            return;
        entries[destination.Ordinal] = joined;
        pending.Add(destination.Ordinal);
    }

    private void Return(IOperation value)
    {
        var byReference = frame.Symbol.ReturnsByRef || frame.Symbol.ReturnsByRefReadonly;
        var result = byReference ? Address(value) : Evaluate(value);
        var returned = Get(frame.Symbol, ObjectKind.Returned);
        Put(returned, state.Get(returned).Union(result));
    }

    private ControlFlowGraph? GetGraph(CudaFunctionPlan function)
    {
        var symbol = function.Symbol.OriginalDefinition;
        if (graphs.TryGetValue(symbol, out var graph))
            return graph;

        // Local functions and lambdas are parts of the graph of the member that declares them.
        SyntaxNode? member = null;
        for (var node = function.Syntax.Node; node is not null; node = node.Parent)
        {
            if (node is BaseMethodDeclarationSyntax or AccessorDeclarationSyntax or BasePropertyDeclarationSyntax)
            {
                member = node;
                break;
            }
        }
        if (member is null)
            return null;
        var model = function.Model;
        var operation = model.GetOperation(member) ??
            (member switch
            {
                PropertyDeclarationSyntax { ExpressionBody: { } arrow } => model.GetOperation(arrow),
                IndexerDeclarationSyntax { ExpressionBody: { } arrow } => model.GetOperation(arrow),
                _ => null
            });
        while (operation?.Parent is { } parent)
            operation = parent;
        var root = operation switch
        {
            IMethodBodyOperation body => ControlFlowGraph.Create(body),
            IConstructorBodyOperation body => ControlFlowGraph.Create(body),
            IBlockOperation body => ControlFlowGraph.Create(body),
            _ => null
        };
        if (root is null)
            return null;
        if (model.GetDeclaredSymbol(member) is IMethodSymbol declared)
            graphs[declared] = root;
        else if (model.GetDeclaredSymbol(member) is IPropertySymbol { GetMethod: { } getter })
            graphs[getter] = root;
        AddNestedGraphs(root);
        return graphs.GetValueOrDefault(symbol);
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
        if (objects.TryGetValue((key, kind), out var index))
            return index;
        index = keys.Count;
        keys.Add((key, kind));
        objects.Add((key, kind), index);
        return index;
    }

    private int Variable(ISymbol symbol) => Get(symbol, ObjectKind.Variable);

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

    private void Put(int index, ImmutableHashSet<Entry> value)
    {
        state = state.Set(index, value);
        foreach (var item in value)
        {
            if (item.To.Distance || !arrays.TryGetValue(item.To.Object, out var array))
                continue;
            Holds(index, item.At, array);
            if (item.To.Moved && keys[index].Kind == ObjectKind.Variable)
                array.Moved.Add((ISymbol)keys[index].Key);
        }
    }

    // Temporaries and captured values end with their expression, and an instance is the address of a receiver.
    private void Holds(int index, string at, CudaLocalArrayUse array)
    {
        var (key, kind) = keys[index];
        if (kind is ObjectKind.Elsewhere or ObjectKind.Buffer)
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
    private void FindPassedOut(IMethodSymbol function, State exit, ImmutableHashSet<Entry> returned)
    {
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
            if (keys[item.To.Object].Kind is not (ObjectKind.Buffer or ObjectKind.Temporary))
                continue;
            foreach (var held in exit.Get(item.To.Object))
                pending.Push(held);
        }
    }

    private static ImmutableHashSet<Entry> PointerTo(int index) =>
        Nothing.Add(new Entry(string.Empty, new Target(index, string.Empty, true)));

    // Every object that a value can point to, wherever in the value the address is.
    private static ImmutableHashSet<Entry> Spread(ImmutableHashSet<Entry> value)
    {
        if (value.IsEmpty)
            return Nothing;
        var builder = Nothing.ToBuilder();
        foreach (var item in value)
            builder.Add(new Entry(string.Empty, item.To with { Path = string.Empty, Exact = false }));
        return builder.ToImmutable();
    }

    private static bool Starts(string path, string prefix) =>
        prefix.Length == 0 ||
        path.StartsWith(prefix, StringComparison.Ordinal) && (path.Length == prefix.Length || path[prefix.Length] == '.');

    private ImmutableHashSet<Entry> Load(ImmutableHashSet<Entry> address)
    {
        var result = Nothing.ToBuilder();
        foreach (var (_, target) in address)
        {
            if (target.Object == ReadOnlyMemory)
                result.Add(ReadOnlyMark);
            if (target.Object == Elsewhere)
                result.Add(new Entry(string.Empty, Outside));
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
        return result.ToImmutable();
    }

    private void Store(ImmutableHashSet<Entry> address, ImmutableHashSet<Entry> value, ITypeSymbol? type = null)
    {
        var invalidate = ShouldInvalidateMarks(address, type);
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
            if (address.Count == 1 && target.Exact && keys[target.Object].Kind is ObjectKind.Variable)
                held = RemoveStartingAt(held, target.Path);
            Put(target.Object, UnionWithPrefix(held, value, target.Path));
            // A plain element write into a non-struct inline array keeps the arrays where they are.
            if (invalidate)
                Wrote(target.Object, target.Path);
        }
    }

    private static ImmutableHashSet<Entry> UnionWithoutGlobalMarks(
        ImmutableHashSet<Entry> held,
        ImmutableHashSet<Entry> value)
    {
        ImmutableHashSet<Entry>.Builder? builder = null;
        foreach (var item in value)
        {
            if (item.To.Object is Elsewhere or ReadOnlyMemory or NullPointer)
                continue;
            if (held.Contains(item))
                continue;
            builder ??= held.ToBuilder();
            builder.Add(item);
        }
        return builder is null ? held : builder.ToImmutable();
    }

    private static ImmutableHashSet<Entry> RemoveStartingAt(ImmutableHashSet<Entry> held, string prefix)
    {
        if (held.IsEmpty)
            return Nothing;
        if (prefix.Length == 0)
            return Nothing;
        ImmutableHashSet<Entry>.Builder? builder = null;
        foreach (var item in held)
        {
            if (!Starts(item.At, prefix))
                continue;
            builder ??= held.ToBuilder();
            builder.Remove(item);
        }
        return builder is null ? held : builder.ToImmutable();
    }

    private static ImmutableHashSet<Entry> UnionWithPrefix(
        ImmutableHashSet<Entry> held,
        ImmutableHashSet<Entry> value,
        string prefix)
    {
        if (value.IsEmpty)
            return held;
        if (prefix.Length == 0)
            return held.IsEmpty ? value : held.Union(value);
        ImmutableHashSet<Entry>.Builder? builder = null;
        foreach (var item in value)
        {
            var prefixed = item with { At = prefix + item.At };
            if (held.Contains(prefixed))
                continue;
            builder ??= held.ToBuilder();
            builder.Add(prefixed);
        }
        return builder is null ? held : builder.ToImmutable();
    }

    private ImmutableHashSet<Entry> Temporary(IOperation operation, ImmutableHashSet<Entry> value)
    {
        var index = Get((frame.Symbol, operation.Syntax, operation.Kind), ObjectKind.Temporary);
        Put(index, state.Get(index).Union(value));
        return PointerTo(index);
    }

    private ImmutableHashSet<Entry> Buffer(IOperation operation)
    {
        var index = NewArray(operation);
        var held = state.Get(index);
        foreach (var child in operation.ChildOperations)
            held = held.Union(Spread(Evaluate(child)));
        Put(index, held);
        return Nothing.Add(new Entry(string.Empty, new Target(index, string.Empty, false)));
    }

    // A copy of a part of an array holds what the elements hold, not the array they come from.
    private ImmutableHashSet<Entry> Copy(IOperation operation, ImmutableHashSet<Entry> source)
    {
        var index = NewArray(operation);
        Put(index, state.Get(index).Union(Spread(Load(source))));
        return Nothing.Add(new Entry(string.Empty, new Target(index, string.Empty, false)));
    }

    private int NewArray(IOperation operation)
    {
        var index = Get(operation.Syntax, ObjectKind.Buffer);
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

    private bool IsSharedVariable(ILocalSymbol local) =>
        local.DeclaringSyntaxReferences.Length == 1 &&
        local.DeclaringSyntaxReferences[0].GetSyntax() is VariableDeclaratorSyntax
        {
            Parent.Parent: LocalDeclarationStatementSyntax declaration
        } &&
        plan.TryGetStorageDeclaration(declaration, out var storage) &&
        storage.Kind == CudaStorageKind.SharedScalar;

    private bool IsElements(IFieldSymbol field) =>
        field.IsFixedSizeBuffer || plan.TryGetField(field, out var member) && member.InlineArrayLength > 0;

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

    private ImmutableHashSet<Entry> Member(ImmutableHashSet<Entry> address, ISymbol member)
    {
        if (address.IsEmpty)
            return Nothing;
        // Members of an explicit layout share bytes.
        var shared = HasExplicitLayout(member.ContainingType);
        var name = (member as IFieldSymbol)?.CorrespondingTupleField?.Name ?? member.Name;
        var builder = Nothing.ToBuilder();
        foreach (var item in address)
        {
            var target = !IsOwn(item.To.Object)
                ? item.To
                : shared || !item.To.Exact
                    ? item.To with { Path = string.Empty, Exact = false }
                    : item.To with { Path = item.To.Path + "." + name };
            builder.Add(new Entry(string.Empty, target));
        }
        return builder.ToImmutable();
    }

    /// <summary>The address of a place; a value that is no place is held in a temporary.</summary>
    private ImmutableHashSet<Entry> Address(IOperation operation)
    {
        switch (operation)
        {
            case ILocalReferenceOperation { Local: var local }:
                if (local.RefKind != RefKind.None)
                    return Load(PointerTo(Variable(local)));
                return IsSharedVariable(local) ? Unknown : PointerTo(Variable(local));
            case IParameterReferenceOperation { Parameter: var parameter }:
                return parameter.RefKind != RefKind.None
                    ? Load(PointerTo(Variable(parameter)))
                    : PointerTo(Variable(parameter));
            case IInstanceReferenceOperation:
                return Load(PointerTo(Get(InstanceOwner(), ObjectKind.Instance)));
            case IFieldReferenceOperation { Field.IsStatic: true }:
                return Unknown;
            case IFieldReferenceOperation { Instance: { } instance, Field: var field }:
                return Member(Address(instance), field);
            case IPropertyReferenceOperation property:
                return PropertyAddress(property);
            case IArrayElementReferenceOperation or IImplicitIndexerReferenceOperation or IInlineArrayAccessOperation:
                return ElementAddress(operation);
            case IFlowCaptureReferenceOperation capture:
                var place = state.Get(Get((frame.Symbol, capture.Id), ObjectKind.CapturedPlace));
                return place.IsEmpty
                    ? PointerTo(Get((frame.Symbol, capture.Id), ObjectKind.CapturedValue))
                    : place;
            case IConversionOperation { Conversion.IsIdentity: true } conversion:
                return Address(conversion.Operand);
            case IInvocationOperation invocation
                when invocation.TargetMethod.ReturnsByRef || invocation.TargetMethod.ReturnsByRefReadonly:
                return Invoke(invocation);
            case ISimpleAssignmentOperation assignment:
                Evaluate(assignment);
                return Address(assignment.Target);
        }

        return OtherAddress(operation);
    }

    private ImmutableHashSet<Entry> ElementAddress(IOperation operation)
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
    private ImmutableHashSet<Entry> OtherAddress(IOperation operation)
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

    private ImmutableHashSet<Entry> PropertyAddress(IPropertyReferenceOperation reference)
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

    // A property or indexer with a body is called; one without, such as a span's indexer, reaches what it is given.
    private ImmutableHashSet<Entry> Accessor(
        IPropertyReferenceOperation reference,
        IMethodSymbol? accessor,
        ImmutableHashSet<Entry>? assigned)
    {
        var operands = new List<Operand>();
        var after = new List<int>();
        if (reference.Instance is { } instance)
        {
            operands.Add(InstanceOperand(instance));
            after.Add(replaced.Count);
        }
        foreach (var argument in reference.Arguments)
        {
            operands.Add(ArgumentOperand(argument));
            after.Add(replaced.Count);
        }
        for (var index = 0; index < operands.Count; index++)
            operands[index] = operands[index] with { Value = Current(operands[index].Value, after[index]) };
        if (accessor is not null && TryGetBody(accessor, out var target))
        {
            var firstArg = reference.Instance is null ? 0 : 1;
            var argCount = operands.Count - firstArg + (assigned is null ? 0 : 1);
            var arguments = new List<ImmutableHashSet<Entry>>(argCount);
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
    private ImmutableHashSet<Entry> External(List<Operand> operands, ITypeSymbol? result, bool byReference)
    {
        var values = operands.ConvertAll(operand => CanHold(Content(operand))
            ? operand.Value.Union(Load(operand.Value))
            : operand.IsAddress ? Nothing : operand.Value);
        for (var index = 0; index < operands.Count; index++)
        {
            var destination = operands[index];
            var contentType = Content(destination);
            var canHold = CanHold(contentType);
            if ((!canHold && !HoldsInlineArray(contentType)) || !destination.IsAddress && !IsReference(destination.Type))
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

    private bool IsReference(ITypeSymbol? type) =>
        type is IPointerTypeSymbol or IArrayTypeSymbol || plan.IsSpanType(type, out _);

    private ITypeSymbol? Content(Operand operand) => operand.Type switch
    {
        IPointerTypeSymbol pointer => pointer.PointedAtType,
        IArrayTypeSymbol array => array.ElementType,
        INamedTypeSymbol named when plan.IsSpanType(named, out _) => named.TypeArguments[0],
        var type => type
    };

    // False for the types that cannot carry an address.
    private bool CanHold(ITypeSymbol? type)
    {
        if (type is null)
            return true;
        if (type is INamedTypeSymbol { EnumUnderlyingType: not null })
            return false;
        if (IsNonAddressHoldingSpecialType(type.SpecialType))
            return false;
        if (type is not INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } ||
            plan.IsSpanType(type, out _))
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
        if (type is INamedTypeSymbol { EnumUnderlyingType: not null } ||
            IsNonAddressHoldingSpecialType(type.SpecialType))
        {
            return false;
        }
        if (type is not INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } structure ||
            plan.IsSpanType(type, out _))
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
    private ImmutableHashSet<Entry> Evaluate(IOperation? operation)
    {
        var value = Read(operation);
        if (operation?.Type is not { } type)
            return value;
        if (plan.IsSpanType(type, out var readOnly))
        {
            if (readOnly)
                return value.Add(ReadOnlyMark);
            CheckWrite(value, operation.Syntax);
            return value;
        }

        return value.Contains(ReadOnlyMark) && !CanHold(type) ? value.Remove(ReadOnlyMark) : value;
    }

    private ImmutableHashSet<Entry> Read(IOperation? operation)
    {
        switch (operation)
        {
            case null:
            case IDefaultValueOperation { Type: IPointerTypeSymbol }:
                return Nothing.Add(NullMark);
            case ILiteralOperation or IDefaultValueOperation or IDiscardOperation or IFlowAnonymousFunctionOperation:
                return Nothing;
            case IFieldReferenceOperation { Field: var field } when IsElements(field):
                return Elements(operation, field);
            case IArrayElementReferenceOperation { Indices: [IRangeOperation] } copy:
                return ElementCopy(copy);
            case ILocalReferenceOperation or IParameterReferenceOperation or IInstanceReferenceOperation or
                IFieldReferenceOperation or IArrayElementReferenceOperation or IInlineArrayAccessOperation:
                return Load(Address(operation));
            case IImplicitIndexerReferenceOperation indexer:
                return Indexed(indexer);
            case IPropertyReferenceOperation property:
                return Property(property);
            case IFlowCaptureReferenceOperation capture:
                return Load(PointerTo(Get((frame.Symbol, capture.Id), ObjectKind.CapturedValue)));
            case IFlowCaptureOperation capture:
                Capture(capture);
                return Nothing;
            case IAddressOfOperation address:
                return Address(address.Reference);
            case IConversionOperation conversion:
                return Convert(conversion);
            case ISimpleAssignmentOperation assignment:
                return Assign(assignment);
            case ITupleBinaryOperation comparison:
                return CompareTuples(comparison);
            case IBinaryOperation or ICompoundAssignmentOperation or IIncrementOrDecrementOperation:
            case IUnaryOperation { OperatorMethod: not null }:
                return Arithmetic(operation);
            case IDeconstructionAssignmentOperation deconstruction:
                Deconstruct(deconstruction);
                return Nothing;
            case ITupleOperation tuple:
                return Tuple(tuple);
            case IInvocationOperation invocation:
                var returned = Invoke(invocation);
                return invocation.TargetMethod.ReturnsByRef || invocation.TargetMethod.ReturnsByRefReadonly
                    ? Load(returned)
                    : returned;
            case IObjectCreationOperation creation:
                return Create(creation);
            case ICollectionExpressionOperation or IArrayCreationOperation:
                return Buffer(operation);
        }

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

    // A range of an array is a new array.
    private ImmutableHashSet<Entry> ElementCopy(IArrayElementReferenceOperation copy)
    {
        var source = Evaluate(copy.ArrayReference);
        foreach (var index in copy.Indices)
            Evaluate(index);
        return Copy(copy, source);
    }

    private ImmutableHashSet<Entry> Arithmetic(IOperation operation)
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
    private ImmutableHashSet<Entry> Indexed(IImplicitIndexerReferenceOperation indexer)
    {
        var whole = Evaluate(indexer.Instance);
        Evaluate(indexer.Argument);
        if (indexer is { Instance.Type: IArrayTypeSymbol, Argument: IRangeOperation })
            return Copy(indexer, whole);
        return SymbolEqualityComparer.Default.Equals(indexer.Type, indexer.Instance.Type) ? whole : Load(Spread(whole));
    }

    private ImmutableHashSet<Entry> Property(IPropertyReferenceOperation reference)
    {
        var property = reference.Property;
        if (plan.TryGetProperty(property, out _))
            return Load(PropertyAddress(reference));
        var read = Accessor(reference, property.GetMethod, null);
        return property.ReturnsByRef || property.ReturnsByRefReadonly ? Load(read) : read;
    }

    private ImmutableHashSet<Entry> Tuple(ITupleOperation tuple)
    {
        var count = tuple.Elements.Length;
        var elements = new (ImmutableHashSet<Entry> Value, int After)[count];
        for (var index = 0; index < count; index++)
            elements[index] = (Evaluate(tuple.Elements[index]), replaced.Count);
        var builder = Nothing.ToBuilder();
        for (var index = 0; index < count; index++)
        {
            var prefix = ".Item" + (index + 1).ToString(CultureInfo.InvariantCulture);
            foreach (var item in Current(elements[index].Value, elements[index].After))
                builder.Add(item with { At = prefix + item.At });
        }
        return builder.ToImmutable();
    }

    // A captured place can be read, as it was when captured, and written.
    private void Capture(IFlowCaptureOperation capture)
    {
        var value = Get((frame.Symbol, capture.Id), ObjectKind.CapturedValue);
        var place = Get((frame.Symbol, capture.Id), ObjectKind.CapturedPlace);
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

    private ImmutableHashSet<Entry> Convert(IConversionOperation conversion)
    {
        if (conversion.Type is IPointerTypeSymbol && IsNullPointerConstant(conversion.Operand))
            return Nothing.Add(NullMark);
        var value = Evaluate(conversion.Operand);
        if (conversion.OperatorMethod is { } method)
        {
            var operands = new List<Operand> { new(value, conversion.Operand.Type, false) };
            return TryGetBody(method, out var target)
                ? Run(target, Nothing, [value])
                : External(operands, conversion.Type, false);
        }
        Implicit(conversion, value);
        if (conversion.Type is IPointerTypeSymbol to && conversion.Operand.Type is IPointerTypeSymbol from &&
            !SymbolEqualityComparer.Default.Equals(to, from))
        {
            return Spread(value);
        }
        return conversion.Type is { IsValueType: true, SpecialType: not SpecialType.None } && !CanHold(conversion.Type)
            ? ArrayMarks(value)
            : value;
    }

    private ImmutableHashSet<Entry> Combine(IBinaryOperation binary)
    {
        var (left, right) = Pair(binary.LeftOperand, binary.RightOperand);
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
            var distance = left.Union(right);
            if (binary.OperatorKind == BinaryOperatorKind.Subtract &&
                HasArrayMark(left) && HasArrayMark(right))
            {
                CheckSameArray(left, right, binary.Syntax);
                distance = WithoutArrayMarks(distance);
            }
            return MarkDistance(distance);
        }
        if (binary.Type is IPointerTypeSymbol)
        {
            var pointerMarks = binary.LeftOperand.Type is IPointerTypeSymbol ? ArrayMarks(left) : ArrayMarks(right);
            var offsetMarks = binary.LeftOperand.Type is IPointerTypeSymbol ? ArrayMarks(right) : ArrayMarks(left);
            if (!pointerMarks.IsEmpty && !offsetMarks.IsEmpty)
                CheckSameArray(pointerMarks, offsetMarks, binary.Syntax);
            var moved = Spread(binary.LeftOperand.Type is IPointerTypeSymbol ? left : right).Union(offsetMarks);
            return StaysInside(binary) ? moved : Outward(moved);
        }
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

    private ImmutableHashSet<Entry> MarkDistance(ImmutableHashSet<Entry> value)
    {
        ImmutableHashSet<Entry>.Builder? builder = null;
        foreach (var item in value)
        {
            if (!IsOwn(item.To.Object) || item.To.Distance)
                continue;
            builder ??= value.ToBuilder();
            builder.Remove(item);
            builder.Add(item with { To = item.To with { Distance = true } });
        }
        return builder is null ? value : builder.ToImmutable();
    }

    private ImmutableHashSet<Entry> Outward(ImmutableHashSet<Entry> value)
    {
        ImmutableHashSet<Entry>.Builder? builder = null;
        foreach (var item in value)
        {
            if (!IsOwn(item.To.Object) || item.To.Moved)
                continue;
            builder ??= value.ToBuilder();
            builder.Remove(item);
            builder.Add(item with { To = item.To with { Moved = true } });
        }
        return builder is null ? value : builder.ToImmutable();
    }

    private ImmutableHashSet<Entry> Assign(ISimpleAssignmentOperation assignment)
    {
        var target = assignment.Target;
        // A ref local is bound where it is declared and by = ref; any other assignment writes through it.
        if (target is ILocalReferenceOperation { Local: { RefKind: not RefKind.None } local } &&
            assignment.Syntax is not AssignmentExpressionSyntax { Right: not RefExpressionSyntax })
        {
            var bound = Address(assignment.Value);
            Wrote(Variable(local), string.Empty);
            Put(Variable(local), bound);
            return Load(bound);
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

    private ImmutableHashSet<Entry> Update(
        IOperation target,
        IOperation? operand,
        IMethodSymbol? method,
        IMethodSymbol? before = null,
        IMethodSymbol? after = null)
    {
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
    private ImmutableHashSet<Entry> Converted(IMethodSymbol? conversion, ImmutableHashSet<Entry> value) =>
        conversion is not null && TryGetBody(conversion, out var target) ? Run(target, Nothing, [value]) : value;

    private IPropertyReferenceOperation? WithSetter(IOperation target) =>
        target is IPropertyReferenceOperation { Property.SetMethod: not null } reference &&
        !plan.TryGetProperty(reference.Property, out _)
            ? reference
            : null;

    private void Deconstruct(IDeconstructionAssignmentOperation deconstruction)
    {
        var value = Evaluate(deconstruction.Value);
        Implicit(deconstruction, value);
        Deconstruct(deconstruction.Target, value);
    }

    private void Deconstruct(IOperation target, ImmutableHashSet<Entry> value)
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
            ImmutableHashSet<Entry> part;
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

    private static bool AllStartWithItem(ImmutableHashSet<Entry> value)
    {
        foreach (var item in value)
        {
            if (!item.At.StartsWith(".Item", StringComparison.Ordinal))
                return false;
        }
        return true;
    }

    private static ImmutableHashSet<Entry> ExtractItemPath(ImmutableHashSet<Entry> value, string path)
    {
        ImmutableHashSet<Entry>.Builder? builder = null;
        foreach (var item in value)
        {
            if (!Starts(item.At, path))
                continue;
            builder ??= Nothing.ToBuilder();
            builder.Add(item with { At = item.At[path.Length..] });
        }
        return builder is null ? Nothing : builder.ToImmutable();
    }

    // Equals, Deconstruct and conversions that run without a node of their own.
    private void Implicit(IOperation operation, ImmutableHashSet<Entry> operands)
    {
        foreach (var method in plan.GetCalledImplicitly(operation, frame.Model))
        {
            if (!TryGetBody(method, out var target))
                continue;
            var any = Spread(operands);
            var held = Temporary(operation, any);
            var parameters = target.Symbol.Parameters;
            ImmutableHashSet<Entry>[] arguments = parameters.Length == 0 ? [] : new ImmutableHashSet<Entry>[parameters.Length];
            for (var index = 0; index < parameters.Length; index++)
                arguments[index] = parameters[index].RefKind == RefKind.None ? any : held;
            Run(target, held, arguments);
        }
    }

    private ImmutableHashSet<Entry> Invoke(IInvocationOperation invocation)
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

        var operands = new List<Operand>(invocation.Arguments.Length + (instance is null ? 0 : 1));
        var after = new List<int>(invocation.Arguments.Length + (instance is null ? 0 : 1));
        if (instance is not null)
        {
            operands.Add(InstanceOperand(instance));
            after.Add(replaced.Count);
        }
        var first = operands.Count;
        foreach (var argument in invocation.Arguments)
        {
            operands.Add(ArgumentOperand(argument));
            after.Add(replaced.Count);
        }
        for (var index = 0; index < operands.Count; index++)
            operands[index] = operands[index] with { Value = Current(operands[index].Value, after[index]) };

        if (kind is CudaCallKind.Atomic or CudaCallKind.SignedInt64Atomic)
            return Atomic(invocation, operands);
        if (kind == CudaCallKind.Storage)
            return Unknown;
        if (call is not null && CudaFunctionsMetadata.IsFunctionsCallKind(call.Kind))
            return AnalyzeFunctionsCall(invocation, resolved, call, operands);
        if (TryAnalyzeLanguageCall(invocation, kind, operands, out var languageResult))
            return languageResult;
        CheckIntrinsicWrite(invocation, kind, operands);
        if (TryGetBody(method, out var target))
        {
            var arguments = new ImmutableHashSet<Entry>[invocation.Arguments.Length];
            for (var index = 0; index < arguments.Length; index++)
            {
                var ordinal = invocation.Arguments[index].Parameter?.Ordinal ?? index;
                arguments[ordinal] = operands[first + index].Value;
            }
            return Run(target, instance is null ? Nothing : operands[0].Value, arguments);
        }
        CheckComparingCall(invocation.TargetMethod, operands, invocation.Syntax);
        var result = External(
            operands,
            invocation.Type,
            invocation.TargetMethod.ReturnsByRef || invocation.TargetMethod.ReturnsByRefReadonly);
        return kind is CudaCallKind.Unwrap or CudaCallKind.ReadOnlyArrayView ? result.Add(ReadOnlyMark) : result;
    }

    private bool TryAnalyzeLanguageCall(
        IInvocationOperation invocation,
        CudaCallKind? kind,
        List<Operand> operands,
        out ImmutableHashSet<Entry> result)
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

    private bool TryGetSingleNonMark(ImmutableHashSet<Entry> value, out int single)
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
        ImmutableHashSet<Entry> origin,
        ImmutableHashSet<Entry> target)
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
                when plan.IsSpanType(property.Instance?.Type, out _):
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

    // Copying, filling and clearing a view, a volatile store, and a writable view over a pointer.
    private void CheckIntrinsicWrite(IInvocationOperation invocation, CudaCallKind? kind, List<Operand> operands)
    {
        var written = kind switch
        {
            CudaCallKind.CopyView or CudaCallKind.TryCopyView => operands.Count - 1,
            CudaCallKind.FillView or CudaCallKind.ClearView or CudaCallKind.ArrayView => 0,
            _ when invocation.TargetMethod.Name.StartsWith("VolatileStore", StringComparison.Ordinal) &&
                string.Equals(invocation.TargetMethod.ContainingType.Name, nameof(Cuda), StringComparison.Ordinal) =>
                FindArgumentIndex(invocation.Arguments, 0),
            _ => -1
        };
        if (written < 0 || written >= operands.Count)
            return;
        CheckWrite(operands[written].Value, invocation.Syntax);
        var contentType = Content(operands[written]);
        WroteStruct(operands[written].Value, contentType);
        WroteTargets(operands[written].Value, contentType);
    }

    private static int FindArgumentIndex(ImmutableArray<IArgumentOperation> arguments, int ordinal)
    {
        for (var index = 0; index < arguments.Length; index++)
        {
            if (arguments[index].Parameter?.Ordinal == ordinal)
                return index;
        }
        return arguments.Length;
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

    private bool ContainsOwn(ImmutableHashSet<Entry> value)
    {
        foreach (var item in value)
        {
            if (IsOwn(item.To.Object))
                return true;
        }
        return false;
    }

    private ImmutableHashSet<Entry> Atomic(IInvocationOperation invocation, List<Operand> operands)
    {
        var location = Nothing;
        var values = Nothing;
        for (var index = 0; index < operands.Count; index++)
        {
            if (invocation.Arguments[index].Parameter?.Ordinal != 0)
            {
                values = values.Union(operands[index].Value);
                continue;
            }
            location = operands[index].Value;
            // PTX has atomics for global and shared memory only.
            if (ContainsOwn(location))
                Report(invocation.Arguments[index].Value.Syntax);
            CheckWrite(location, invocation.Arguments[index].Value.Syntax);
        }
        if (!CanHold(invocation.Type))
            return Nothing;
        var old = Load(location);
        Store(location, values);
        return old;
    }

    private ImmutableHashSet<Entry> Create(IObjectCreationOperation creation)
    {
        var operands = new List<Operand>();
        var after = new List<int>();
        foreach (var argument in creation.Arguments)
        {
            operands.Add(ArgumentOperand(argument));
            after.Add(replaced.Count);
        }
        for (var index = 0; index < operands.Count; index++)
            operands[index] = operands[index] with { Value = Current(operands[index].Value, after[index]) };
        if (creation.Constructor is { } atomicRefCtor && CudaFunctionsMetadata.IsAtomicRefCtor(atomicRefCtor))
            return AnalyzeAtomicRefCreation(creation, operands);
        if (creation.Constructor is { } constructor && TryGetBody(constructor, out var target))
        {
            var created = Get((frame.Symbol, creation.Syntax), ObjectKind.Temporary);
            var arguments = new ImmutableHashSet<Entry>[operands.Count];
            for (var index = 0; index < operands.Count; index++)
                arguments[creation.Arguments[index].Parameter?.Ordinal ?? index] = operands[index].Value;
            Put(created, Nothing);
            Run(target, PointerTo(created), arguments);
            return state.Get(created);
        }
        // A record's positional parameter is the property of the same name.
        if (creation.Type is { IsRecord: true })
        {
            var builder = Nothing.ToBuilder();
            for (var index = 0; index < creation.Arguments.Length; index++)
            {
                var prefix = "." + creation.Arguments[index].Parameter?.Name;
                foreach (var item in operands[index].Value)
                    builder.Add(item with { At = prefix + item.At });
            }
            return builder.ToImmutable();
        }
        return External(operands, creation.Type, false);
    }

    private ImmutableHashSet<Entry> AnalyzeAtomicRefCreation(IObjectCreationOperation creation, List<Operand> operands)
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

    private ImmutableHashSet<Entry> AnalyzeFunctionsCall(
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

    private ImmutableHashSet<Entry> AnalyzeVolatileStore(IInvocationOperation invocation, List<Operand> operands)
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

    private ImmutableHashSet<Entry> AnalyzeAtomicRefMethod(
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

    private ImmutableHashSet<Entry> AnalyzeFunctionsPlainCall(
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

    private ImmutableHashSet<Entry> AnalyzeFunctionsAtomicLoad(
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

    private static ImmutableHashSet<Entry> FindOperand(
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

    private void CheckWrite(ImmutableHashSet<Entry> address, SyntaxNode syntax)
    {
        if (!address.Contains(ReadOnlyMark))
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
        CapturedPlace
    }

    /// <summary>An address: an object, the member path in it, and whether it is exactly that member.</summary>
    private readonly record struct Target(int Object, string Path, bool Exact)
    {
        public bool Moved { get; init; }

        public bool Distance { get; init; }
    }

    /// <summary>An address held at a member path of a value.</summary>
    private readonly record struct Entry(string At, Target To);

    private readonly record struct Operand(ImmutableHashSet<Entry> Value, ITypeSymbol? Type, bool IsAddress);

    /// <summary>What every object holds.</summary>
    private sealed class State(ImmutableDictionary<int, ImmutableHashSet<Entry>> contents)
    {
        public static State Empty { get; } = new(ImmutableDictionary<int, ImmutableHashSet<Entry>>.Empty);

        public ImmutableHashSet<Entry> Get(int index) => contents.GetValueOrDefault(index, Nothing);

        public State Set(int index, ImmutableHashSet<Entry> value)
        {
            if (value.IsEmpty)
                return contents.ContainsKey(index) ? new State(contents.Remove(index)) : this;
            if (contents.TryGetValue(index, out var existing) && ReferenceEquals(existing, value))
                return this;
            return new State(contents.SetItem(index, value));
        }

        public void PushPassedOutRoots(List<(object Key, ObjectKind Kind)> objectKeys, Stack<Entry> pending)
        {
            foreach (var (index, value) in contents)
            {
                if (objectKeys[index].Kind is not (ObjectKind.Variable or ObjectKind.Elsewhere))
                    continue;
                foreach (var item in value)
                    pending.Push(item);
            }
        }

        public State Without(Func<int, bool> remove)
        {
            ImmutableDictionary<int, ImmutableHashSet<Entry>>.Builder? builder = null;
            foreach (var pair in contents)
            {
                if (!remove(pair.Key))
                    continue;
                builder ??= contents.ToBuilder();
                builder.Remove(pair.Key);
            }
            return builder is null ? this : new State(builder.ToImmutable());
        }

        public State Without(HashSet<int> excluded)
        {
            ImmutableDictionary<int, ImmutableHashSet<Entry>>.Builder? builder = null;
            foreach (var pair in contents)
            {
                if (!excluded.Contains(pair.Key))
                    continue;
                builder ??= contents.ToBuilder();
                builder.Remove(pair.Key);
            }
            return builder is null ? this : new State(builder.ToImmutable());
        }

        public State KeepOnly(HashSet<int> kept)
        {
            ImmutableDictionary<int, ImmutableHashSet<Entry>>.Builder? builder = null;
            foreach (var pair in contents)
            {
                if (kept.Contains(pair.Key))
                    continue;
                builder ??= contents.ToBuilder();
                builder.Remove(pair.Key);
            }
            return builder is null ? this : new State(builder.ToImmutable());
        }

        /// <summary>This state with every address of one object turned into another.</summary>
        public State Replace(int from, int to)
        {
            if (from == to)
                return this;
            ImmutableDictionary<int, ImmutableHashSet<Entry>>.Builder? dictBuilder = null;
            foreach (var (index, value) in contents)
            {
                var updated = ReplaceEntry(value, from, to);
                if (ReferenceEquals(updated, value))
                    continue;
                dictBuilder ??= contents.ToBuilder();
                dictBuilder[index] = updated;
            }
            return dictBuilder is null ? this : new State(dictBuilder.ToImmutable());
        }

        private static ImmutableHashSet<Entry> ReplaceEntry(ImmutableHashSet<Entry> value, int from, int to)
        {
            ImmutableHashSet<Entry>.Builder? builder = null;
            foreach (var item in value)
            {
                if (item.To.Object != from)
                    continue;
                builder ??= value.ToBuilder();
                builder.Remove(item);
                builder.Add(item with { To = item.To with { Object = to } });
            }
            return builder is null ? value : builder.ToImmutable();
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

        /// <summary>This state and the other one; this instance when the other adds nothing.</summary>
        public State Join(State other)
        {
            if (ReferenceEquals(this, other) || other.Contents.Count == 0)
                return this;
            ImmutableDictionary<int, ImmutableHashSet<Entry>>.Builder? builder = null;
            foreach (var (index, value) in other.Contents)
            {
                var held = builder is null
                    ? Get(index)
                    : builder.TryGetValue(index, out var current)
                        ? current
                        : Nothing;
                if (ReferenceEquals(held, value))
                    continue;
                var union = held.IsEmpty ? value : held.Union(value);
                if (union.Count != held.Count)
                {
                    builder ??= contents.ToBuilder();
                    builder[index] = union;
                }
            }
            return builder is null ? this : new State(builder.ToImmutable());
        }

        public string Describe(int function)
        {
            var text = new StringBuilder().Append(function.ToString(CultureInfo.InvariantCulture));
            if (contents.Count == 0)
                return text.ToString();
            var sortedKeys = new List<int>(contents.Count);
            foreach (var key in contents.Keys)
                sortedKeys.Add(key);
            sortedKeys.Sort();
            var entries = new List<string>();
            foreach (ref readonly var index in CollectionsMarshal.AsSpan(sortedKeys))
            {
                text.Append(';');
                text.Append(index.ToString(CultureInfo.InvariantCulture));
                entries.Clear();
                foreach (var item in contents[index])
                    entries.Add(item.ToString());
                entries.Sort(StringComparer.Ordinal);
                foreach (ref readonly var entry in CollectionsMarshal.AsSpan(entries))
                    text.Append(entry);
            }
            return text.ToString();
        }

        private ImmutableDictionary<int, ImmutableHashSet<Entry>> Contents => contents;
    }
}
