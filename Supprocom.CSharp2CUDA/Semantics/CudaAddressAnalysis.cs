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

    /// <summary>What holds each array that a function makes, by the expression that makes it.</summary>
    public IReadOnlyDictionary<SyntaxNode, CudaLocalArrayUse> LocalArrays => uses;

    /// <summary>Diagnostics for bodies that had no control flow graph and could not be analyzed.</summary>
    public ImmutableArray<Diagnostic> UnfollowedDiagnostics => [.. unfollowed];

    private State state = State.Empty;
    private CudaFunctionPlan frame = null!;

    public void Analyze()
    {
        var functions = plan.Functions
            .Where(static function => !function.IsExternal && !function.HasAsmAttribute)
            .OrderBy(static function => function.Kind == CudaFunctionKind.Global ? 0 : 1);
        foreach (var function in functions)
        {
            if (entered.Contains(function.Symbol))
                continue;
            state = State.Empty;
            var arguments = function.Symbol.Parameters.Select(static _ => Unknown).ToArray();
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
        var roots = new List<int> { Elsewhere, ReadOnlyMemory, Get(symbol.OriginalDefinition, ObjectKind.Instance) };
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
            state = state.Without(index => !seen.Contains(index));
        var since = replaced.Count;
        var result = Follow(function);
        // What the call replaced (including against caller marks added since the cached call) is also replaced in
        // caller, result.State, and result.Returned.
        for (var index = since; index < replaced.Count; index++)
            caller = caller.Replace(replaced[index], UnknownArray);
        state = seen is null ? result.State : caller.Without(seen.Contains).Join(result.State);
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
            replaced.Skip(since).Distinct().ToArray(),
            writtenPlaces.Skip(writtenSince).Distinct().ToArray(),
            memoryWriteCount > memorySince);
        calls.Add(key, result);
        return result;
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
        var member = function.Syntax.Node.AncestorsAndSelf().FirstOrDefault(static node =>
            node is BaseMethodDeclarationSyntax or AccessorDeclarationSyntax or BasePropertyDeclarationSyntax);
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
        var lambdas = graph.Blocks
            .SelectMany(static block => block.BranchValue is { } branch ? block.Operations.Append(branch) : block.Operations)
            .SelectMany(static operation => operation.DescendantsAndSelf())
            .OfType<IFlowAnonymousFunctionOperation>();
        foreach (var lambda in lambdas)
        {
            var nested = graph.GetAnonymousFunctionControlFlowGraph(lambda);
            graphs[lambda.Symbol] = nested;
            AddNestedGraphs(nested);
        }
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
        var pending = new Stack<Entry>(exit.Objects
            .Where(index => keys[index].Kind is ObjectKind.Variable or ObjectKind.Elsewhere)
            .SelectMany(exit.Get)
            .Concat(returned));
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
    private static ImmutableHashSet<Entry> Spread(ImmutableHashSet<Entry> value) =>
        value.Select(static item => new Entry(string.Empty, item.To with { Path = string.Empty, Exact = false }))
            .ToImmutableHashSet();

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
                Put(Elsewhere, held.Union(value.Where(static item => item.To.Object is not (Elsewhere or ReadOnlyMemory or NullPointer))));
                continue;
            }
            // Only one variable can be meant, so what it held is gone.
            if (address.Count == 1 && target.Exact && keys[target.Object].Kind is ObjectKind.Variable)
                held = held.Where(item => !Starts(item.At, target.Path)).ToImmutableHashSet();
            Put(target.Object, held.Union(value.Select(item => item with { At = target.Path + item.At })));
            // A plain element write into a non-struct inline array keeps the arrays where they are.
            if (invalidate)
                Wrote(target.Object, target.Path);
        }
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

    private static bool IsDereference(IOperation operation, out IOperation pointer)
    {
        pointer = operation.ChildOperations.FirstOrDefault()!;
        return operation.Kind == OperationKind.None &&
            pointer?.Type is IPointerTypeSymbol type &&
            SymbolEqualityComparer.Default.Equals(type.PointedAtType, operation.Type);
    }

    private static bool IsStackAllocation(IOperation operation) =>
        operation.Kind == OperationKind.None &&
        operation.Syntax is StackAllocArrayCreationExpressionSyntax or ImplicitStackAllocArrayCreationExpressionSyntax;

    private ImmutableHashSet<Entry> Member(ImmutableHashSet<Entry> address, ISymbol member)
    {
        // Members of an explicit layout share bytes.
        var shared = member.ContainingType.GetAttributes().Any(static attribute =>
            string.Equals(attribute.AttributeClass?.Name, "StructLayoutAttribute", StringComparison.Ordinal) &&
            attribute.ConstructorArguments.Any(static argument => argument.Value is (int)LayoutKind.Explicit or (short)LayoutKind.Explicit));
        var name = (member as IFieldSymbol)?.CorrespondingTupleField?.Name ?? member.Name;
        return address
            .Select(item => new Entry(
                string.Empty,
                !IsOwn(item.To.Object)
                    ? item.To
                    : shared || !item.To.Exact
                        ? item.To with { Path = string.Empty, Exact = false }
                        : item.To with { Path = item.To.Path + "." + name }))
            .ToImmutableHashSet();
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
        foreach (var index in operation.ChildOperations.Skip(1))
            Evaluate(index);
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
            var indices = operation.ChildOperations.Skip(1).ToArray();
            foreach (var index in indices)
                Evaluate(index);
            return indices.Length > 0 ? Outward(Spread(address)) : address;
        }
        return operation.ChildOperations.Count == 1
            ? Address(operation.ChildOperations.First())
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
            var arguments = operands.Skip(reference.Instance is null ? 0 : 1).Select(static item => item.Value).ToList();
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
    private bool CanHold(ITypeSymbol? type) => CanHold(type, []);

    private bool CanHold(ITypeSymbol? type, HashSet<ITypeSymbol> seen)
    {
        if (type is null)
            return true;
        if (type is INamedTypeSymbol { EnumUnderlyingType: not null })
            return false;
        switch (type.SpecialType)
        {
            case SpecialType.System_Boolean or SpecialType.System_Char or SpecialType.System_SByte or
                SpecialType.System_Byte or SpecialType.System_Int16 or SpecialType.System_UInt16 or
                SpecialType.System_Int32 or SpecialType.System_UInt32 or SpecialType.System_Single or
                SpecialType.System_Double or SpecialType.System_Decimal or SpecialType.System_Void:
                return false;
        }
        if (type is not INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } structure ||
            plan.IsSpanType(type, out _))
        {
            return true;
        }
        return seen.Add(type) && structure.GetMembers().OfType<IFieldSymbol>().Any(field =>
            !field.IsStatic &&
            CanHold(IsElements(field) && field.Type is IPointerTypeSymbol elements ? elements.PointedAtType : field.Type, seen));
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
        var elements = tuple.Elements.Select(element => (Value: Evaluate(element), After: replaced.Count)).ToList();
        return elements
            .SelectMany((element, index) => Current(element.Value, element.After).Select(item => item with
            {
                At = ".Item" + (index + 1).ToString(CultureInfo.InvariantCulture) + item.At
            }))
            .ToImmutableHashSet();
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
                !ArrayMarks(left).IsEmpty && !ArrayMarks(right).IsEmpty)
            {
                CheckSameArray(left, right, binary.Syntax);
                distance = WithoutArrayMarks(distance);
            }
            return distance
                .Select(item => !IsOwn(item.To.Object) ? item : item with { To = item.To with { Distance = true } })
                .ToImmutableHashSet();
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
        if (!ArrayMarks(left).IsEmpty && !ArrayMarks(right).IsEmpty)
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

    private ImmutableHashSet<Entry> Outward(ImmutableHashSet<Entry> value) =>
        value.Select(item => !IsOwn(item.To.Object) ? item : item with { To = item.To with { Moved = true } }).ToImmutableHashSet();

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
        if (operand is not null && !ArrayMarks(old).IsEmpty && !ArrayMarks(value).IsEmpty)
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
        for (var index = 0; index < tuple.Elements.Length; index++)
        {
            var path = ".Item" + (index + 1).ToString(CultureInfo.InvariantCulture);
            var named = value.Where(item => item.At.StartsWith(".Item", StringComparison.Ordinal)).ToArray();
            // A value that is no tuple can give any of its addresses to any target.
            var part = named.Length == value.Count
                ? named.Where(item => Starts(item.At, path)).Select(item => item with { At = item.At[path.Length..] }).ToImmutableHashSet()
                : Spread(value);
            Deconstruct(tuple.Elements[index], part);
        }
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
            Run(
                target,
                held,
                target.Symbol.Parameters.Select(parameter => parameter.RefKind == RefKind.None ? any : held).ToArray());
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

        var operands = new List<Operand>();
        if (instance is not null)
            operands.Add(InstanceOperand(instance));
        var first = operands.Count;
        var after = new List<int>(operands.Select(_ => replaced.Count));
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
            if (!ArrayMarks(operands[0].Value).IsEmpty && !ArrayMarks(operands[1].Value).IsEmpty)
                distance = WithoutArrayMarks(distance);
            result = distance
                .Select(item => !IsOwn(item.To.Object) ? item : item with { To = item.To with { Distance = true } })
                .ToImmutableHashSet();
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

    private bool HasProvenSameByteOffsetOrigin(
        IInvocationOperation invocation,
        ImmutableHashSet<Entry> origin,
        ImmutableHashSet<Entry> target)
    {
        var leftObjects = origin
            .Where(item => !IsMark(item.To.Object))
            .Select(static item => item.To.Object)
            .ToHashSet();
        var rightObjects = target
            .Where(item => !IsMark(item.To.Object))
            .Select(static item => item.To.Object)
            .ToHashSet();
        if (leftObjects.Count == 1 &&
            rightObjects.Count == 1 &&
            leftObjects.SetEquals(rightObjects) &&
            !leftObjects.Contains(Elsewhere))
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
                invocation.Arguments.TakeWhile(static argument => argument.Parameter?.Ordinal != 0).Count(),
            _ => -1
        };
        if (written < 0 || written >= operands.Count)
            return;
        CheckWrite(operands[written].Value, invocation.Syntax);
        var contentType = Content(operands[written]);
        WroteStruct(operands[written].Value, contentType);
        WroteTargets(operands[written].Value, contentType);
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
            if (location.Any(item => IsOwn(item.To.Object)))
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
            return creation.Arguments
                .SelectMany((argument, index) => operands[index].Value.Select(item => item with
                {
                    At = "." + argument.Parameter?.Name + item.At
                }))
                .ToImmutableHashSet();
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
            if (target.Any(item => IsOwn(item.To.Object)))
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
        if (target.Any(item => IsOwn(item.To.Object)))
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
            if (isMutatingAtomic && parameter.Ordinal == 0 && operand.Value.Any(item => IsOwn(item.To.Object)))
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
        if (address.Any(item => IsOwn(item.To.Object)))
        {
            var addressArg = invocation.Arguments.FirstOrDefault(static item => item.Parameter?.Ordinal == 0);
            Report(addressArg?.Value.Syntax ?? invocation.Syntax);
        }
        var loaded = Load(address);
        if (string.Equals(callName, "__nv_atomic_load", StringComparison.Ordinal))
        {
            var ret = FindOperand(invocation, operands, 1, out var retOperand);
            var retArg = invocation.Arguments.FirstOrDefault(static item => item.Parameter?.Ordinal == 1);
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
            return new State(contents.SetItem(index, value));
        }

        public IEnumerable<int> Objects => contents.Keys;

        public State Without(Func<int, bool> remove) => new(contents.RemoveRange(contents.Keys.Where(remove)));

        /// <summary>This state with every address of one object turned into another.</summary>
        public State Replace(int from, int to)
        {
            var result = this;
            foreach (var (index, value) in contents)
            {
                if (value.Any(item => item.To.Object == from))
                {
                    result = result.Set(index, value
                        .Select(item => item.To.Object == from ? item with { To = item.To with { Object = to } } : item)
                        .ToImmutableHashSet());
                }
            }

            return result;
        }

        /// <summary>The objects that can be reached from these.</summary>
        public HashSet<int> Reach(IEnumerable<int> roots)
        {
            var found = roots.ToHashSet();
            var pending = new Stack<int>(found);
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
            var result = this;
            foreach (var (index, value) in other.Contents)
            {
                var held = result.Get(index);
                var union = held.Union(value);
                if (union.Count != held.Count)
                    result = result.Set(index, union);
            }
            return result;
        }

        public string Describe(int function)
        {
            var text = new StringBuilder().Append(CultureInfo.InvariantCulture, $"{function}");
            foreach (var (index, value) in contents.OrderBy(static item => item.Key))
            {
                text.Append(CultureInfo.InvariantCulture, $";{index}");
                foreach (var item in value.Select(static item => item.ToString()).Order(StringComparer.Ordinal))
                    text.Append(item);
            }
            return text.ToString();
        }

        private ImmutableDictionary<int, ImmutableHashSet<Entry>> Contents => contents;
    }
}
