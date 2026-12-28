using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodClassesAndRecordsTests
{
    [Fact]
    public void RuntimeSized1DAnd2DArraysAllocateInMemoryWithBoundsAndOverflowChecks()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class DynamicArrays
            {
                [TranspileToCUDA]
                public static double Compute(int rows, int cols, int y, int x)
                {
                    var window = new double[cols];
                    var grid = new double[rows, cols];
                    window[x] = 3.0;
                    grid[y, x] = window[x];
                    return grid[y, x];
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("char* memory, long long memory_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<double>(memory, memory_length,", result.Source, StringComparison.Ordinal);
        Assert.Contains("OverflowException", result.Source, StringComparison.Ordinal);
        Assert.Contains("OutOfMemoryException", result.Source, StringComparison.Ordinal);
        Assert.Contains("IndexOutOfRangeException", result.Source, StringComparison.Ordinal);
        Assert.Contains("grid[(long long)(y) * grid_columns + (x)]", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void LocalListSupportsCapacityAddCountIndexerClearContainsIndexOfToArrayAndForeach()
    {
        const string source = """
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class LocalListSample
            {
                private static int SumList(List<int> items)
                {
                    int s = 0;
                    foreach (var x in items) s += x;
                    return s;
                }
                [TranspileToCUDA]
                public static int Run(int cap, int v)
                {
                    var list = new List<int>(cap);
                    list.Add(v);
                    list[0] = list[0] + 1;
                    int pos = list.IndexOf(v + 1);
                    bool found = list.Contains(v + 1);
                    var copy = list.ToArray();
                    int total = SumList(list) + copy.Length + list.Count + pos + (found ? 1 : 0);
                    list.Clear();
                    return total + list.Count;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("csharp2cuda_list_with_capacity<int>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ro_index_of(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ro_contains(", result.Source, StringComparison.Ordinal);
        Assert.Contains("list.count = 0;", result.Source, StringComparison.Ordinal);
        Assert.Contains("ArgumentOutOfRangeException", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_list<int>*", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void LocalListWithDoubleContainsUsesNanSafeHelper()
    {
        const string source = """
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class DoubleListSearch
            {
                [TranspileToCUDA]
                public static int Find(double x)
                {
                    var list = new List<double>();
                    list.Add(x);
                    return list.Contains(x) ? list.IndexOf(x) : -1;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("csharp2cuda_f64_contains(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_index_of(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void EntryPointCanReturnLocalListOrToArray()
    {
        const string listReturn = """
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class ReturnListSample
            {
                [TranspileToCUDA]
                public static List<int> Build(int n)
                {
                    var items = new List<int>();
                    for (int i = 0; i < n; i++) items.Add(i);
                    return items;
                }
            }
            """;
        var res1 = CudaTestCompiler.Transpile(listReturn);
        Assert.True(res1.Succeeded, Format(res1));
        Assert.Contains("*result_count = items.count;", res1.Source, StringComparison.Ordinal);

        const string toArrayReturn = """
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class ReturnListArraySample
            {
                [TranspileToCUDA]
                public static int[] Build(int n)
                {
                    var items = new List<int>();
                    for (int i = 0; i < n; i++) items.Add(i);
                    return items.ToArray();
                }
            }
            """;
        var res2 = CudaTestCompiler.Transpile(toArrayReturn);
        Assert.True(res2.Succeeded, Format(res2));
        Assert.Contains("*result_count = items.count;", res2.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void NonEscapingClassEmitsZeroHeapStructAndDeviceMethod()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public class Accumulator
            {
                public double Value;
                public void Add(double v) { Value += v; }
            }
            public static class AccumSample
            {
                [TranspileToCUDA]
                public static double Sum(double[] values)
                {
                    var total = new Accumulator();
                    foreach (double v in values)
                        total.Add(v);
                    return total.Value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("struct Accumulator", result.Source, StringComparison.Ordinal);
        Assert.Contains("Accumulator total =", result.Source, StringComparison.Ordinal);
        Assert.Contains("Accumulator_Add(&(total), v)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("char* memory", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void RecordStructAndRecordClassSupportWithAndValueEquality()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public record struct Vec2(double X, double Y);
            public record class PersonRec(int Id, double Score);
            public static class RecordSample
            {
                [TranspileToCUDA]
                public static bool Check(double x, double y, int id)
                {
                    var v1 = new Vec2(x, y);
                    var v2 = v1 with { X = x + 1.0 };
                    var p1 = new PersonRec(id, x);
                    var p2 = p1 with { Score = y };
                    return (v1 != v2) && (p1 == p2);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("csharp2cuda_f64_equals(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_eq_Vec2(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_eq_PersonRec(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<PersonRec>(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void HeapLinkedNodeClassUsesMemoryArenaAndNullChecks()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public class Node { public int Value; public Node? Next; }
            public static class LinkedSample
            {
                [TranspileToCUDA]
                public static int SumTwo(int a, int b)
                {
                    var head = new Node { Value = a };
                    head.Next = new Node { Value = b };
                    return head.Value + head.Next.Value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("struct Node;", result.Source, StringComparison.Ordinal);
        Assert.Contains("Node* Next;", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<Node>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("NullReferenceException", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PolymorphicShapeHierarchyEmitsTypeTagAndSwitchDispatch()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public abstract class Shape { public abstract double Area(); }
            public class Circle : Shape
            {
                public double R;
                public Circle(double r) { R = r; }
                public override double Area() => 3.14 * R * R;
            }
            public class Square : Shape
            {
                public double S;
                public Square(double s) { S = s; }
                public override double Area() => S * S;
            }
            public static class ShapeSample
            {
                [TranspileToCUDA]
                public static double TotalArea(double r, double s)
                {
                    Shape c = new Circle(r);
                    Shape sq = new Square(s);
                    return c.Area() + sq.Area();
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("int type;", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct Circle : Shape", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct Square : Shape", result.Source, StringComparison.Ordinal);
        Assert.Contains("switch (", result.Source, StringComparison.Ordinal);
        Assert.Contains("case 1:", result.Source, StringComparison.Ordinal);
        Assert.Contains("case 2:", result.Source, StringComparison.Ordinal);
        Assert.Contains("Circle_Area(", result.Source, StringComparison.Ordinal);
        Assert.Contains("Square_Area(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PolymorphicHierarchyTypeChecksAndCastEmitTagGuards()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public abstract class BaseItem { public int Id; }
            public class Alpha : BaseItem { public int A; }
            public class Beta : BaseItem { public int B; }
            public static class TypeCheckSample
            {
                [TranspileToCUDA]
                public static int Inspect(int a, int b)
                {
                    BaseItem x = new Alpha { Id = 1, A = a };
                    BaseItem y = new Beta { Id = 2, B = b };
                    int r = x is Alpha alpha ? alpha.A : 0;
                    var maybeBeta = y as Beta;
                    var forced = (Beta)y;
                    return r + (maybeBeta != null ? forced.B : 0);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("->type ==", result.Source, StringComparison.Ordinal);
        Assert.Contains("InvalidCastException", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CollectionInterfacesAndHelperSpecializationEmitPerCallSiteKinds()
    {
        const string source = """
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class InterfaceSpecSample
            {
                private static double SumAll(IReadOnlyList<double> values)
                {
                    double sum = 0.0;
                    for (int i = 0; i < values.Count; i++)
                        sum += values[i];
                    return sum;
                }
                [TranspileToCUDA]
                public static double Run(IReadOnlyList<double> ro, IList<double> il, IEnumerable<double> en, double[] arr, double extra)
                {
                    var list = new List<double>();
                    list.Add(extra);
                    return ro[0] + il[0] + (en != null ? 1.0 : 0.0) + SumAll(arr) + SumAll(list);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("const double* ro, int ro_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("const double* il, int il_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("const double* en, int en_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("SumAll_ro(", result.Source, StringComparison.Ordinal);
        Assert.Contains("SumAll_list(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_list<double>*", result.Source, StringComparison.Ordinal);
        Assert.Contains("NullReferenceException", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstructorChainingAndComputedPropertyEmitCleanDeviceFunctions()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public class Counter
            {
                private int count;
                public Counter() : this(10) { }
                public Counter(int start) { count = start; }
                public int Doubled => count * 2;
                public int Count { get => count; set => count = value; }
            }
            public static class CtorPropSample
            {
                [TranspileToCUDA]
                public static int Run(int x)
                {
                    var c = new Counter();
                    c.Count = c.Count + x;
                    return c.Doubled;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("Counter_ctor", result.Source, StringComparison.Ordinal);
        Assert.Contains("Counter_get_Doubled(", result.Source, StringComparison.Ordinal);
        Assert.Contains("Counter_get_Count(", result.Source, StringComparison.Ordinal);
        Assert.Contains("Counter_set_Count(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ClassWithFinalizerRefusesWithCs2Cuda061()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public class HasFinalizer
            {
                public int X;
                ~HasFinalizer() { }
            }
            public static class FinalizerSample
            {
                [TranspileToCUDA]
                public static int Run(int x)
                {
                    var h = new HasFinalizer { X = x };
                    return h.X;
                }
            }
            """;

        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(source), "CS2CUDA061");
    }

    [Fact]
    public void AliasedMutatedAndNullCheckedClassesUseHeapPointer()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public class Box { public int Value; }
            public static class HeapAliasSample
            {
                private static void Bump(Box b) { b.Value += 10; }
                [TranspileToCUDA]
                public static int Run(int x)
                {
                    var a = new Box { Value = x };
                    var alias = a;
                    Bump(alias);
                    return a is null ? -1 : alias.Value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("csharp2cuda_new<Box>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("void HeapAliasSample_Bump(Box* b", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void WritableIListMixedListCallsAndForwardedLocalListSpecializeCleanly()
    {
        const string source = """
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class MixedListSpecSample
            {
                private static int Inner(List<int> xs) => xs[0];
                private static int Outer(List<int> xs) => Inner(xs);
                private static void SetFirst(IList<double> target, double v) { target[0] = v; }
                [TranspileToCUDA]
                public static int Run(List<int> entryList, IList<double> writable, int v)
                {
                    var local = new List<int>();
                    local.Add(v);
                    SetFirst(writable, 5.0);
                    return Outer(local) + Outer(entryList);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("double* writable, int writable_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("Outer_list(", result.Source, StringComparison.Ordinal);
        Assert.Contains("Inner_list(", result.Source, StringComparison.Ordinal);
        Assert.Contains("MixedListSpecSample_Outer(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void DerivedCtorInitializesBaseFieldsVirtualPropertyAndCompoundSetter()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public class BaseVal
            {
                public int BaseField = 42;
                public virtual int Score => BaseField;
            }
            public class DerivedVal : BaseVal
            {
                private int bonus;
                public DerivedVal(int b) { bonus = b; }
                public int Bonus { get => bonus; set => bonus = value; }
                public override int Score => BaseField + bonus;
            }
            public static class InheritanceSample
            {
                [TranspileToCUDA]
                public static int Run(int x)
                {
                    var d = new DerivedVal(x);
                    d.Bonus += 5;
                    BaseVal b = d;
                    return b.Score;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("c2c_this->BaseField = 42;", result.Source, StringComparison.Ordinal);
        Assert.Contains("DerivedVal_get_Score(", result.Source, StringComparison.Ordinal);
        Assert.Contains("DerivedVal_set_Bonus(", result.Source, StringComparison.Ordinal);
        Assert.Contains("switch (", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PolymorphicRecordEqualityDispatchesToConcreteDerivedTypes()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public abstract record class BaseRec(int Id);
            public record class RecA(int Id, int Left) : BaseRec(Id);
            public record class RecB(int Id, double Right) : BaseRec(Id);
            public static class PolyRecEqSample
            {
                [TranspileToCUDA]
                public static bool Same(int id, int l1, int l2, double r)
                {
                    BaseRec a = new RecA(id, l1);
                    BaseRec b = new RecA(id, l2);
                    BaseRec c = new RecB(id, r);
                    return (a == b) && (a != c);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("static __device__ __forceinline__ bool csharp2cuda_eq_RecA(", result.Source, StringComparison.Ordinal);
        Assert.Contains("return csharp2cuda_eq_RecA((RecA*)a, (RecA*)b);", result.Source, StringComparison.Ordinal);
        Assert.Contains("return csharp2cuda_eq_RecB((RecB*)a, (RecB*)b);", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void SideEffectingReceiverIsEvaluatedOnceBeforeNullCheckAndDispatch()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public abstract class Metric { public abstract int Value(); }
            public class FixedMetric : Metric { public int V; public override int Value() => V; }
            public static class SingleEvalSample
            {
                private static Metric Make(int v) => new FixedMetric { V = v };
                [TranspileToCUDA]
                public static int Run(int v) => Make(v).Value();
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        var count = result.Source.Split("SingleEvalSample_Make(", StringSplitOptions.None).Length - 1;
        Assert.Equal(3, count);
    }

    private static string Format(CudaTranspilationResult result) =>
        string.Join(
            Environment.NewLine,
            result.Diagnostics.Select(static d => d.GetMessage(CultureInfo.InvariantCulture)));
}
