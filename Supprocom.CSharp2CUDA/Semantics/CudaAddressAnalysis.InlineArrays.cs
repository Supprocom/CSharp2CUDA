using System.Collections.Immutable;
using System.Globalization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

// An inline array is one stored pointer in C# and an array inside each struct in CUDA, so two struct values that hold
// the same pointer hold two arrays. The address of an inline array is marked with the struct value that it lies in,
// and two addresses are compared only when both surely carry the same mark.
internal sealed partial class CudaAddressAnalysis
{
    // Every mark that was replaced, in order: a value that was evaluated before is brought up to date from here.
    private readonly List<int> replaced = [];

    // The variables, and the members in them, that the expression behind a mark is made of.
    private readonly Dictionary<int, HashSet<(int Variable, string Path)>> readBy = [];

    // The marks of expressions that find their struct in memory, not only in a variable.
    private readonly HashSet<int> inMemory = [];

    // The marks of inline arrays whose elements can hold inline arrays.
    private readonly HashSet<int> structArrayMarks = [];

    // Raw variable writes and memory-write counter, replayed when a cached call summary is reused.
    private readonly List<(int Variable, string Path)> writtenPlaces = [];
    private int memoryWriteCount;

    private bool IsMark(int index) => index is ReadOnlyMemory or NullPointer || IsArrayMark(index);

    private bool IsArrayMark(int index) =>
        keys[index].Kind is ObjectKind.UnknownArray or ObjectKind.ArrayInPlace or ObjectKind.ArrayAtSite;

    // A thread's own memory: everything that is neither a mark nor the memory beside the threads.
    private bool IsOwn(int index) => index != Elsewhere && !IsMark(index);

    private bool IsInlineArray(IFieldSymbol field) =>
        !field.IsFixedSizeBuffer && plan.TryGetField(field, out var member) && member.InlineArrayLength > 0;

    private ImmutableHashSet<Entry> ArrayMarks(ImmutableHashSet<Entry> value) =>
        value.Where(item => IsArrayMark(item.To.Object)).ToImmutableHashSet();

    private ImmutableHashSet<Entry> WithoutArrayMarks(ImmutableHashSet<Entry> value) =>
        value.Where(item => !IsArrayMark(item.To.Object)).ToImmutableHashSet();

    private ImmutableHashSet<Entry> Elements(IOperation operation, IFieldSymbol field)
    {
        var place = Address(operation);
        return IsInlineArray(field) ? Spread(place).Add(ArrayMark(operation, place)) : Spread(place);
    }

    // The same expression over variables that are not written in between gives the same array. Any other expression
    // has a mark of its own, and what an earlier evaluation of it gave is no longer known to be the same array.
    private Entry ArrayMark(IOperation operation, ImmutableHashSet<Entry> place)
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
                if (keys[target.Object].Kind is ObjectKind.Variable)
                    read.Add((target.Object, target.Exact ? target.Path : string.Empty));
                else
                    memory = true;
            }

            if (!readBy.TryGetValue(index, out var known))
                readBy.Add(index, read);
            else
                known.UnionWith(read);
            if (memory)
                inMemory.Add(index);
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
                return Named(operation, Get(InstanceOwner(), ObjectKind.Instance), suffix, read);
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
            if (!IsMark(target.Object) && keys[target.Object].Kind is ObjectKind.Variable)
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

        var pointer = operation.ChildOperations.First();
        if (throughPointer && !(pointer is IFieldReferenceOperation { Field: var array } && IsInlineArray(array)))
            return null;
        memory = true;
        return "*[" + string.Join(',', parts) + "]";
    }

    private void Wrote(int variable, string path)
    {
        writtenPlaces.Add((variable, path));
        foreach (var (mark, read) in readBy)
        {
            if (read.Any(item => item.Variable == variable && (Starts(item.Path, path) || Starts(path, item.Path))))
                Replace(mark);
        }
    }

    private void WroteAllInMemory()
    {
        memoryWriteCount++;
        foreach (var mark in inMemory)
            Replace(mark);
    }

    private bool ShouldInvalidateMarks(ImmutableHashSet<Entry> address, ITypeSymbol? type)
    {
        var marks = ArrayMarks(address);
        return marks.IsEmpty || HoldsInlineArray(type) || type is IPointerTypeSymbol ||
            marks.Any(item => structArrayMarks.Contains(item.To.Object));
    }

    private void WroteTargets(ImmutableHashSet<Entry> address, ITypeSymbol? type)
    {
        if (!ShouldInvalidateMarks(address, type))
            return;
        foreach (var (_, target) in address)
        {
            if (!IsMark(target.Object) && target.Object != Elsewhere)
                Wrote(target.Object, target.Path);
        }
    }

    // A write of a whole struct through a pointer or inline array can put other pointers into any struct in memory.
    private void WroteStruct(ImmutableHashSet<Entry> address, ITypeSymbol? type)
    {
        if ((!HoldsInlineArray(type) && type is not IPointerTypeSymbol) ||
            (ArrayMarks(address).IsEmpty &&
                address.All(item => item.To.Object == ReadOnlyMemory || keys[item.To.Object].Kind is ObjectKind.Variable)))
        {
            return;
        }

        WroteAllInMemory();
    }

    private void Replace(int mark)
    {
        replaced.Add(mark);
        state = state.Replace(mark, UnknownArray);
    }

    private ImmutableHashSet<Entry> Current(ImmutableHashSet<Entry> value, int since)
    {
        for (var index = since; index < replaced.Count; index++)
        {
            foreach (var item in value)
            {
                if (item.To.Object == replaced[index])
                    value = value.Remove(item).Add(item with { To = item.To with { Object = UnknownArray } });
            }
        }

        return value;
    }

    // Values that are evaluated one after another: a later one can replace a mark that an earlier one holds.
    private (ImmutableHashSet<Entry> Left, ImmutableHashSet<Entry> Right) Pair(IOperation left, IOperation right)
    {
        var first = Evaluate(left);
        var between = replaced.Count;
        var second = Evaluate(right);
        return (Current(first, between), second);
    }

    private void CheckSameArray(ImmutableHashSet<Entry> left, ImmutableHashSet<Entry> right, SyntaxNode syntax)
    {
        foreach (var one in ArrayMarks(left))
        {
            foreach (var other in ArrayMarks(right))
            {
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

    private void CheckPointerOrdering(ImmutableHashSet<Entry> left, ImmutableHashSet<Entry> right, SyntaxNode syntax)
    {
        var leftNonMarks = left
            .Where(item => !IsMark(item.To.Object))
            .Select(static item => item.To.Object)
            .ToHashSet();
        var rightNonMarks = right
            .Where(item => !IsMark(item.To.Object))
            .Select(static item => item.To.Object)
            .ToHashSet();
        if (left.Contains(NullMark) && leftNonMarks.Count == 0 ||
            right.Contains(NullMark) && rightNonMarks.Count == 0 ||
            leftNonMarks.Count > 0 && rightNonMarks.Count > 0 && !leftNonMarks.Overlaps(rightNonMarks))
        {
            Report(syntax);
        }
    }

    private static bool Compares(BinaryOperatorKind kind) => kind is BinaryOperatorKind.Equals or
        BinaryOperatorKind.NotEquals or BinaryOperatorKind.LessThan or BinaryOperatorKind.LessThanOrEqual or
        BinaryOperatorKind.GreaterThan or BinaryOperatorKind.GreaterThanOrEqual;

    private ImmutableHashSet<Entry> CompareTuples(ITupleBinaryOperation comparison)
    {
        var (left, right) = Pair(comparison.LeftOperand, comparison.RightOperand);
        CheckComparedValues(comparison.LeftOperand, left, comparison.RightOperand, right, comparison.Syntax);
        Implicit(comparison, left.Union(right));
        return Nothing;
    }

    // A comparison of whole structs compares their inline arrays; only one variable is surely the same value twice.
    private void CheckComparedValues(
        IOperation leftOperand,
        ImmutableHashSet<Entry> left,
        IOperation rightOperand,
        ImmutableHashSet<Entry> right,
        SyntaxNode syntax)
    {
        if ((HoldsInlineArray(leftOperand.Type) || HoldsInlineArray(rightOperand.Type)) &&
            !SameVariable(leftOperand, rightOperand))
        {
            Report(syntax);
            return;
        }

        CheckSameArray(left, right, syntax);
    }

    // The fields of a struct that is held by value; a pointer field other than an inline array holds no array.
    private bool HoldsInlineArray(ITypeSymbol? type) =>
        type is INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } structure &&
        structure.GetMembers().OfType<IFieldSymbol>().Any(field =>
            !field.IsStatic && (IsInlineArray(field) || HoldsInlineArray(field.Type)));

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
        if (operands.Count < 2 || method.Name is not (nameof(Equals) or nameof(IComparable.CompareTo)))
            return;
        if (operands.Exists(operand => HoldsInlineArray(operand.Type)))
        {
            Report(syntax);
            return;
        }

        for (var first = 0; first < operands.Count; first++)
        {
            var left = Given(operands[first]);
            for (var second = first + 1; second < operands.Count; second++)
                CheckSameArray(left, Given(operands[second]), syntax);
        }
    }

    private ImmutableHashSet<Entry> Given(Operand operand) =>
        operand.IsAddress ? Load(operand.Value) : operand.Value;
}
