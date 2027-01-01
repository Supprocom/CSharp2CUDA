using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodClassesAndRecordsTests
{
    [Fact]
    public void RuntimeSized1DAnd2DArraysAllocateInMemoryWithBoundsAndOverflowChecks()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "char* memory, long long memory_length",
            "csharp2cuda_new<double>(memory, memory_length,",
            "OverflowException",
            "OutOfMemoryException",
            "IndexOutOfRangeException",
            "grid[(long long)(y) * grid_columns + (x)]");
    }

    [Fact]
    public void LocalListSupportsCapacityAddCountIndexerClearContainsIndexOfToArrayAndForeach()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "csharp2cuda_list_with_capacity<int>(",
            "csharp2cuda_add(",
            "csharp2cuda_ro_index_of(",
            "csharp2cuda_ro_contains(",
            "list.count = 0;",
            "ArgumentOutOfRangeException",
            "csharp2cuda_list<int>*");
    }

    [Fact]
    public void LocalListWithDoubleContainsUsesNanSafeHelper()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda, "csharp2cuda_f64_contains(", "csharp2cuda_f64_index_of(");
    }

    [Fact]
    public void EntryPointCanReturnLocalListOrToArray()
    {
        var res1 = CudaTestCompiler.Translate("""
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
            """);
        Assert.Contains("*result_count = items.count;", res1, StringComparison.Ordinal);

        var res2 = CudaTestCompiler.Translate("""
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
            """);
        Assert.Contains("*result_count = items.count;", res2, StringComparison.Ordinal);
    }

    [Fact]
    public void NonEscapingClassEmitsZeroHeapStructAndDeviceMethod()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "struct Accumulator",
            "Accumulator total =",
            "Accumulator_Add(&(total), v)");
        Assert.DoesNotContain("char* memory", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void RecordStructAndRecordClassSupportWithAndValueEquality()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "csharp2cuda_f64_equals(",
            "csharp2cuda_eq_Vec2(",
            "csharp2cuda_eq_PersonRec(",
            "csharp2cuda_new<PersonRec>(");
    }

    [Fact]
    public void HeapLinkedNodeClassUsesMemoryArenaAndNullChecks()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "struct Node;",
            "Node* Next;",
            "csharp2cuda_new<Node>(",
            "NullReferenceException");
    }

    [Fact]
    public void PolymorphicShapeHierarchyEmitsTypeTagAndSwitchDispatch()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "int type;",
            "struct Circle : Shape",
            "struct Square : Shape",
            "switch (",
            "case 1:",
            "case 2:",
            "Circle_Area(",
            "Square_Area(");
    }

    [Fact]
    public void PolymorphicHierarchyTypeChecksAndCastEmitTagGuards()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda, "->type ==", "InvalidCastException");
    }

    [Fact]
    public void CollectionInterfacesAndHelperSpecializationEmitPerCallSiteKinds()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "const double* ro, int ro_length",
            "const double* il, int il_length",
            "const double* en, int en_length",
            "SumAll_ro(",
            "SumAll_list(",
            "csharp2cuda_list<double>*",
            "NullReferenceException");
    }

    [Fact]
    public void ConstructorChainingAndComputedPropertyEmitCleanDeviceFunctions()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "Counter_ctor",
            "Counter_get_Doubled(",
            "Counter_get_Count(",
            "Counter_set_Count(");
    }

    [Fact]
    public void ClassWithFinalizerRefusesWithCs2Cuda061()
    {
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile("""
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
            """), "CS2CUDA061");
    }

    [Fact]
    public void AliasedMutatedAndNullCheckedClassesUseHeapPointer()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda, "csharp2cuda_new<Box>(", "void HeapAliasSample_Bump(Box* b");
    }

    [Fact]
    public void WritableIListMixedListCallsAndForwardedLocalListSpecializeCleanly()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "double* writable, int writable_length",
            "Outer_list(",
            "Inner_list(",
            "MixedListSpecSample_Outer(");
    }

    [Fact]
    public void DerivedCtorInitializesBaseFieldsVirtualPropertyAndCompoundSetter()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "c2c_this->BaseField = 42;",
            "DerivedVal_get_Score(",
            "DerivedVal_set_Bonus(",
            "switch (");
    }

    [Fact]
    public void PolymorphicRecordEqualityDispatchesToConcreteDerivedTypes()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "static __device__ __forceinline__ bool csharp2cuda_eq_RecA(",
            "return csharp2cuda_eq_RecA((RecA*)a, (RecA*)b);",
            "return csharp2cuda_eq_RecB((RecB*)a, (RecB*)b);");
    }

    [Fact]
    public void SideEffectingReceiverIsEvaluatedOnceBeforeNullCheckAndDispatch()
    {
        var cuda = CudaTestCompiler.Translate("""
            using Supprocom.CSharp2CUDA;
            public abstract class Metric { public abstract int Value(); }
            public class FixedMetric : Metric { public int V; public override int Value() => V; }
            public static class SingleEvalSample
            {
                private static Metric Make(int v) => new FixedMetric { V = v };
                [TranspileToCUDA]
                public static int Run(int v) => Make(v).Value();
            }
            """);
        var count = cuda.Split("SingleEvalSample_Make(", StringSplitOptions.None).Length - 1;
        Assert.Equal(3, count);
    }
}
