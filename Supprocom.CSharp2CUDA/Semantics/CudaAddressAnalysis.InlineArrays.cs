using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

// An inline array is one stored pointer in C# and an array inside each struct in CUDA, so two struct values that hold
// the same pointer hold two arrays. The address of an inline array is marked with the struct value that it lies in,
// and two addresses are compared only when both surely carry the same mark.
internal sealed partial class CudaAddressAnalysis
{
    private readonly bool moduleHasInlineArrays = ComputeHasInlineArrays(plan);

    // Every mark that was replaced, in order: a value that was evaluated before is brought up to date from here.
    private readonly List<int> replaced = [];
    private readonly Dictionary<int, int> replacedAtVersion = [];

    // The variables, and the members in them, that the expression behind a mark is made of.
    private readonly Dictionary<int, HashSet<(int Variable, string Path)>> readBy = [];
    private readonly Dictionary<int, List<int>> marksByVariable = [];
    private readonly Dictionary<ITypeSymbol, bool> holdsInlineArrayCache = new(SymbolEqualityComparer.Default);

    // The marks of expressions that find their struct in memory, not only in a variable.
    private readonly HashSet<int> inMemory = [];

    // The marks of inline arrays whose elements can hold inline arrays.
    private readonly HashSet<int> structArrayMarks = [];

    // Raw variable writes and memory-write counter, replayed when a cached call summary is reused.
    private readonly List<(int Variable, string Path)> writtenPlaces = [];
    private int memoryWriteCount;

    private static bool ComputeHasInlineArrays(CudaEmissionPlan plan)
    {
        foreach (var structure in plan.Structs)
        {
            if (structure.InlineArrayLength > 0)
                return true;
            foreach (ref readonly var field in CollectionsMarshal.AsSpan(structure.Fields))
            {
                if (!field.Symbol.IsFixedSizeBuffer && field.InlineArrayLength > 0)
                    return true;
            }
        }
        return false;
    }

    private bool IsMark(int index) =>
        index is ReadOnlyMemory or NullPointer || moduleHasInlineArrays && IsArrayMark(index);

    private bool IsArrayMark(int index) =>
        moduleHasInlineArrays &&
        keys[index].Kind is ObjectKind.UnknownArray or ObjectKind.ArrayInPlace or ObjectKind.ArrayAtSite;

    // A thread's own memory: everything that is neither a mark nor the memory beside the threads.
    private bool IsOwn(int index) => index != Elsewhere && !IsMark(index);

    private bool IsInlineArray(IFieldSymbol field) =>
        moduleHasInlineArrays && !field.IsFixedSizeBuffer &&
        plan.TryGetField(field, out var member) && member.InlineArrayLength > 0;

    private bool HasArrayMark(EntrySet value)
    {
        if (!moduleHasInlineArrays || value.IsEmpty)
            return false;
        foreach (var item in value)
        {
            if (IsArrayMark(item.To.Object))
                return true;
        }
        return false;
    }

    private EntrySet ArrayMarks(EntrySet value)
    {
        if (!moduleHasInlineArrays || value.IsEmpty)
            return Nothing;
        List<Entry>? marks = null;
        foreach (var item in value)
        {
            if (!IsArrayMark(item.To.Object))
                continue;
            marks ??= [];
            marks.Add(item);
        }
        return marks is null ? Nothing : EntrySet.FromList(marks);
    }

    private EntrySet WithoutArrayMarks(EntrySet value)
    {
        if (!moduleHasInlineArrays || value.IsEmpty)
            return value;
        List<Entry>? kept = null;
        for (var i = 0; i < value.Count; i++)
        {
            var item = value[i];
            if (IsArrayMark(item.To.Object))
            {
                if (kept is null)
                {
                    kept = new List<Entry>(value.Count - 1);
                    for (var j = 0; j < i; j++)
                        kept.Add(value[j]);
                }
            }
            else
            {
                kept?.Add(item);
            }
        }
        return kept is null ? value : EntrySet.FromList(kept);
    }

    private EntrySet Elements(IOperation operation, IFieldSymbol field)
    {
        var place = Address(operation);
        return IsInlineArray(field) ? Spread(place).Add(ArrayMark(operation, place)) : Spread(place);
    }

    // The same expression over variables that are not written in between gives the same array. Any other expression
    // has a mark of its own, and what an earlier evaluation of it gave is no longer known to be the same array.
    private Entry ArrayMark(IOperation operation, EntrySet place)
    {
        var read = new HashSet<(int Variable, string Path)>();
        var memory = false;
        int index;
        if (Describe(operation, string.Empty, read, ref memory) is { } expression)
        {
            index = Get((frame.Symbol, expression), ObjectKind.ArrayInPlace);
            foreach (var (_, target) in place)
            {
                if (IsMark(target.Object))
                    continue;
                if (IsVariableKind(keys[target.Object].Kind))
                    read.Add((target.Object, target.Exact ? target.Path : string.Empty));
                else
                    memory = true;
            }
            RecordMarkReads(index, read, memory);
        }
        else
        {
            index = Get((frame.Symbol, operation.Syntax), ObjectKind.ArrayAtSite);
            Replace(index);
        }

        if (operation is IFieldReferenceOperation { Field.Type: IPointerTypeSymbol pointer } &&
            HoldsInlineArray(pointer.PointedAtType))
        {
            structArrayMarks.Add(index);
        }

        return new Entry(string.Empty, new Target(index, string.Empty, false));
    }

    private void RecordMarkReads(int index, HashSet<(int Variable, string Path)> read, bool memory)
    {
        if (!readBy.TryGetValue(index, out var known))
        {
            readBy.Add(index, read);
            foreach (var entry in read)
                IndexMarkVariable(entry.Variable, index);
        }
        else
        {
            foreach (var entry in read)
            {
                if (known.Add(entry))
                    IndexMarkVariable(entry.Variable, index);
            }
        }
        if (memory)
            inMemory.Add(index);
    }

    // A text that is the same for two expressions that find the same struct, or null. suffix is the path of the members
    // that are taken of the value of this expression.
    private string? Describe(IOperation operation, string suffix, HashSet<(int, string)> read, ref bool memory)
    {
        if (operation.ConstantValue is { HasValue: true, Value: var constant })
            return string.Create(CultureInfo.InvariantCulture, $"#{operation.Type?.ToDisplayString()}:{constant}");
        switch (operation)
        {
            case ILocalReferenceOperation { Local: var local }:
                return Named(operation, Variable(local), suffix, read);
            case IParameterReferenceOperation { Parameter: var parameter }:
                return Named(operation, Variable(parameter), suffix, read);
            case IInstanceReferenceOperation:
                return Named(operation, InstanceObject(InstanceOwner()), suffix, read);
            case IFieldReferenceOperation { Instance: { } instance, Field: var field }:
                var holder = Describe(instance, "." + field.Name + suffix, read, ref memory);
                return holder is null ? null : holder + "." + field.Name;
            case IConversionOperation { OperatorMethod: null } conversion:
                var converted = Describe(conversion.Operand, suffix, read, ref memory);
                return converted is null ? null : $"({conversion.Type?.ToDisplayString()}){converted}";
            case IBinaryOperation { OperatorMethod: null } binary:
                var left = Describe(binary.LeftOperand, suffix, read, ref memory);
                var right = Describe(binary.RightOperand, suffix, read, ref memory);
                return left is null || right is null ? null : $"({left} {binary.OperatorKind} {right})";
        }

        return IsDereference(operation, out _) ? DescribeElement(operation, read, ref memory) : null;
    }

    // A ref variable, an in parameter and this stand for a variable that can also be written under its own name.
    private string Named(IOperation reference, int variable, string suffix, HashSet<(int, string)> read)
    {
        read.Add((variable, suffix));
        foreach (var (_, target) in Address(reference))
        {
            if (!IsMark(target.Object) && IsVariableKind(keys[target.Object].Kind))
                read.Add((target.Object, target.Exact ? target.Path + suffix : string.Empty));
        }

        return variable.ToString(CultureInfo.InvariantCulture);
    }

    // *pointer and pointer[index]. The pointer must be had without reading memory that a variable does not name.
    private string? DescribeElement(IOperation operation, HashSet<(int, string)> read, ref bool memory)
    {
        var throughPointer = false;
        var parts = new List<string>();
        foreach (var child in operation.ChildOperations)
        {
            if (Describe(child, string.Empty, read, ref throughPointer) is not { } part)
                return null;
            parts.Add(part);
        }

        var pointer = FirstChild(operation);
        if (throughPointer && !(pointer is IFieldReferenceOperation { Field: var array } && IsInlineArray(array)))
            return null;
        memory = true;
        return "*[" + string.Join(',', parts) + "]";
    }

    private void IndexMarkVariable(int variable, int mark)
    {
        if (!marksByVariable.TryGetValue(variable, out var marks))
        {
            marks = [];
            marksByVariable.Add(variable, marks);
        }
        if (!marks.Contains(mark))
            marks.Add(mark);
    }

    private static bool ReadsOverlappingPath(HashSet<(int Variable, string Path)> read, int variable, string path)
    {
        foreach (var item in read)
        {
            if (item.Variable == variable && (Starts(item.Path, path) || Starts(path, item.Path)))
                return true;
        }
        return false;
    }

    private void Wrote(int variable, string path)
    {
        if (!moduleHasInlineArrays)
            return;
        writtenPlaces.Add((variable, path));
        if (!marksByVariable.TryGetValue(variable, out var marks))
            return;
        var batchSince = replaced.Count;
        foreach (ref readonly var mark in CollectionsMarshal.AsSpan(marks))
        {
            if (readBy.TryGetValue(mark, out var read) && ReadsOverlappingPath(read, variable, path))
                RecordReplaced(mark);
        }
        if (replaced.Count > batchSince)
            state.ReplaceAllInPlace(this, batchSince);
    }

    private void WroteAllInMemory()
    {
        if (!moduleHasInlineArrays)
            return;
        memoryWriteCount++;
        if (inMemory.Count == 0)
            return;
        var batchSince = replaced.Count;
        foreach (var mark in inMemory)
            RecordReplaced(mark);
        if (replaced.Count > batchSince)
            state.ReplaceAllInPlace(this, batchSince);
    }

    private bool ShouldInvalidateMarks(EntrySet address, ITypeSymbol? type)
    {
        if (!moduleHasInlineArrays)
            return false;
        if (HoldsInlineArray(type) || type is IPointerTypeSymbol)
            return true;
        var hasMark = false;
        foreach (var item in address)
        {
            if (!IsArrayMark(item.To.Object))
                continue;
            if (structArrayMarks.Contains(item.To.Object))
                return true;
            hasMark = true;
        }
        return !hasMark;
    }

    private void WroteTargets(EntrySet address, ITypeSymbol? type)
    {
        if (!moduleHasInlineArrays || !ShouldInvalidateMarks(address, type))
            return;
        foreach (var (_, target) in address)
        {
            if (!IsMark(target.Object) && target.Object != Elsewhere)
                Wrote(target.Object, target.Path);
        }
    }

    // A write of a whole struct through a pointer or inline array can put other pointers into any struct in memory.
    private void WroteStruct(EntrySet address, ITypeSymbol? type)
    {
        if (!moduleHasInlineArrays)
            return;
        if (!HoldsInlineArray(type) && type is not IPointerTypeSymbol)
            return;
        var allLocalOrReadOnly = true;
        foreach (var item in address)
        {
            var obj = item.To.Object;
            if (IsArrayMark(obj) || obj != ReadOnlyMemory && !IsVariableKind(keys[obj].Kind))
            {
                allLocalOrReadOnly = false;
                break;
            }
        }
        if (allLocalOrReadOnly)
            return;

        WroteAllInMemory();
    }

    private void RecordReplaced(int mark)
    {
        replacedAtVersion[mark] = replaced.Count;
        replaced.Add(mark);
    }

    private void Replace(int mark)
    {
        var batchSince = replaced.Count;
        RecordReplaced(mark);
        state.ReplaceAllInPlace(this, batchSince);
    }

    private void ReplayCachedInlineArrayEffects(CallResult result)
    {
        if (!moduleHasInlineArrays)
            return;
        foreach (var (variable, path) in result.Written)
            Wrote(variable, path);
        if (result.WroteMemory)
            WroteAllInMemory();
        foreach (var mark in result.Replaced)
            RecordReplaced(mark);
    }

    private bool IsReplacedSince(int mark, int since)
    {
        var count = replaced.Count;
        if (since >= count)
            return false;
        if (count - since == 1)
            return replaced[since] == mark;
        return replacedAtVersion.TryGetValue(mark, out var version) && version >= since;
    }

    private EntrySet Current(EntrySet value, int since)
    {
        if (!moduleHasInlineArrays || since >= replaced.Count || value.IsEmpty)
            return value;
        List<Entry>? updated = null;
        for (var i = 0; i < value.Count; i++)
        {
            var item = value[i];
            if (IsReplacedSince(item.To.Object, since))
            {
                if (updated is null)
                {
                    updated = new List<Entry>(value.Count);
                    for (var j = 0; j < i; j++)
                        updated.Add(value[j]);
                }
                updated.Add(item with { To = item.To with { Object = UnknownArray } });
            }
            else
            {
                updated?.Add(item);
            }
        }

        return updated is null ? value : EntrySet.FromList(updated);
    }

    // Values that are evaluated one after another: a later one can replace a mark that an earlier one holds.
    private (EntrySet Left, EntrySet Right) Pair(IOperation left, IOperation right)
    {
        if (!moduleHasInlineArrays)
            return (Evaluate(left), Evaluate(right));
        var first = Evaluate(left);
        var between = replaced.Count;
        var second = Evaluate(right);
        return (Current(first, between), second);
    }

    private void CheckSameArray(EntrySet left, EntrySet right, SyntaxNode syntax)
    {
        if (!moduleHasInlineArrays || !HasArrayMark(left) || !HasArrayMark(right))
            return;
        foreach (var one in left)
        {
            if (!IsArrayMark(one.To.Object))
                continue;
            foreach (var other in right)
            {
                if (!IsArrayMark(other.To.Object))
                    continue;
                if ((Starts(one.At, other.At) || Starts(other.At, one.At)) &&
                    (one.To.Object != other.To.Object || one.To.Object == UnknownArray))
                {
                    Report(syntax);
                    return;
                }
            }
        }
    }

    private static bool IsOrdering(BinaryOperatorKind kind) => kind is
        BinaryOperatorKind.LessThan or BinaryOperatorKind.LessThanOrEqual or
        BinaryOperatorKind.GreaterThan or BinaryOperatorKind.GreaterThanOrEqual;

    private void SummarizeOrdering(
        EntrySet value,
        out bool hasNull,
        out int nonMarkCount,
        out int singleNonMark)
    {
        hasNull = false;
        nonMarkCount = 0;
        singleNonMark = 0;
        foreach (var item in value)
        {
            var obj = item.To.Object;
            if (item == NullMark)
                hasNull = true;
            else if (!IsMark(obj) && (nonMarkCount == 0 || obj != singleNonMark))
            {
                if (nonMarkCount == 0)
                    singleNonMark = obj;
                nonMarkCount++;
            }
        }
    }

    private bool HasCommonNonMarkObject(
        EntrySet left,
        int leftCount,
        int leftSingle,
        EntrySet right,
        int rightCount,
        int rightSingle)
    {
        if (leftCount == 1 && rightCount == 1)
            return leftSingle == rightSingle;
        if (leftCount == 1)
            return ContainsObject(right, leftSingle);
        if (rightCount == 1)
            return ContainsObject(left, rightSingle);
        var leftObjects = new HashSet<int>();
        foreach (var item in left)
        {
            if (!IsMark(item.To.Object))
                leftObjects.Add(item.To.Object);
        }
        foreach (var item in right)
        {
            if (!IsMark(item.To.Object) && leftObjects.Contains(item.To.Object))
                return true;
        }
        return false;
    }

    private static bool ContainsObject(EntrySet value, int target)
    {
        foreach (var item in value)
        {
            if (item.To.Object == target)
                return true;
        }
        return false;
    }

    private void CheckPointerOrdering(EntrySet left, EntrySet right, SyntaxNode syntax)
    {
        SummarizeOrdering(left, out var leftHasNull, out var leftCount, out var leftSingle);
        SummarizeOrdering(right, out var rightHasNull, out var rightCount, out var rightSingle);
        if (leftHasNull && leftCount == 0 ||
            rightHasNull && rightCount == 0 ||
            leftCount > 0 && rightCount > 0 &&
            !HasCommonNonMarkObject(left, leftCount, leftSingle, right, rightCount, rightSingle))
        {
            Report(syntax);
        }
    }

    private static bool Compares(BinaryOperatorKind kind) => kind is BinaryOperatorKind.Equals or
        BinaryOperatorKind.NotEquals or BinaryOperatorKind.LessThan or BinaryOperatorKind.LessThanOrEqual or
        BinaryOperatorKind.GreaterThan or BinaryOperatorKind.GreaterThanOrEqual;

    private EntrySet CompareTuples(ITupleBinaryOperation comparison)
    {
        var (left, right) = Pair(comparison.LeftOperand, comparison.RightOperand);
        CheckComparedValues(comparison.LeftOperand, left, comparison.RightOperand, right, comparison.Syntax);
        Implicit(comparison, left.Union(right));
        return Nothing;
    }

    // A comparison of whole structs compares their inline arrays; only one variable is surely the same value twice.
    private void CheckComparedValues(
        IOperation leftOperand,
        EntrySet left,
        IOperation rightOperand,
        EntrySet right,
        SyntaxNode syntax)
    {
        if (!moduleHasInlineArrays)
            return;
        if ((HoldsInlineArray(leftOperand.Type) || HoldsInlineArray(rightOperand.Type)) &&
            !SameVariable(leftOperand, rightOperand))
        {
            Report(syntax);
            return;
        }

        CheckSameArray(left, right, syntax);
    }

    // The fields of a struct that is held by value; a pointer field other than an inline array holds no array.
    private bool HoldsInlineArray(ITypeSymbol? type)
    {
        if (!moduleHasInlineArrays || type is not INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None })
            return false;
        if (holdsInlineArrayCache.TryGetValue(type, out var cached))
            return cached;
        var seen = new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
        var hitCycle = false;
        var result = HoldsInlineArrayUncached(type, seen, ref hitCycle);
        if (!hitCycle)
            holdsInlineArrayCache[type] = result;
        return result;
    }

    private bool HoldsInlineArrayUncached(ITypeSymbol? type, HashSet<ITypeSymbol> seen, ref bool hitCycle)
    {
        if (type is not INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } structure)
            return false;
        if (holdsInlineArrayCache.TryGetValue(structure, out var cached))
            return cached;
        if (!seen.Add(structure))
        {
            hitCycle = true;
            return false;
        }
        foreach (var member in structure.GetMembers())
        {
            if (member is IFieldSymbol { IsStatic: false } field &&
                (IsInlineArray(field) || HoldsInlineArrayUncached(field.Type, seen, ref hitCycle)))
            {
                return true;
            }
        }
        return false;
    }

    private static bool SameVariable(IOperation left, IOperation right) => (left, right) switch
    {
        (ILocalReferenceOperation one, ILocalReferenceOperation other) =>
            SymbolEqualityComparer.Default.Equals(one.Local, other.Local),
        (IParameterReferenceOperation one, IParameterReferenceOperation other) =>
            SymbolEqualityComparer.Default.Equals(one.Parameter, other.Parameter),
        _ => false
    };

    // Equals and CompareTo of a type without a body compare the two values that they are given.
    private void CheckComparingCall(IMethodSymbol method, List<Operand> operands, SyntaxNode syntax)
    {
        if (!moduleHasInlineArrays || operands.Count < 2 || method.Name is not (nameof(Equals) or nameof(IComparable.CompareTo)))
            return;
        foreach (ref readonly var operand in CollectionsMarshal.AsSpan(operands))
        {
            if (HoldsInlineArray(operand.Type))
            {
                Report(syntax);
                return;
            }
        }

        for (var first = 0; first < operands.Count; first++)
        {
            var left = Given(operands[first]);
            for (var second = first + 1; second < operands.Count; second++)
                CheckSameArray(left, Given(operands[second]), syntax);
        }
    }

    private EntrySet Given(Operand operand) =>
        operand.IsAddress ? Load(operand.Value) : operand.Value;
}
