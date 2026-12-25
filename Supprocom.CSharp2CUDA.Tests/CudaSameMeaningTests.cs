using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Forms that were accepted and meant something else on the GPU.
// The expected value of every case is produced by the C# method itself, compiled and run by the test.
public sealed class CudaSameMeaningTests
{
    private static readonly (int A, int B)[] Inputs = [(0, 0), (1, 2), (2, -1), (3, 1), (-3, 3), (5, -2)];

    public static TheoryData<string> CaseNames()
    {
        var data = new TheoryData<string>();
        foreach (var item in Cases)
            data.Add(item.Name);
        return data;
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void TranspileAcceptsTheCase(string name)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(Body(name)));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
    }

    [CudaTheory]
    [MemberData(nameof(CaseNames))]
    public void CudaGivesTheValueManagedCodeGives(string name)
    {
        var source = ModuleSource(Body(name));
        Compare(name, source, source);
    }

    // The atomics and views of Cuda have no managed code: C#'s value is that of the plain statements.
    [CudaTheory]
    [InlineData(
        "s[0] = a; int v = b + 10; Cuda.AtomicAdd(value: v, location: ref s[0]); return s[0] * 100 + v;",
        "int* s = stackalloc int[4]; s[0] = a; int v = b + 10; s[0] += v; return s[0] * 100 + v;")]
    [InlineData(
        "for (int k = 0; k < 8; k++) s[k] = k; int i = a & 3; Cuda.AtomicAdd(ref s[i], i++); int r = i; for (int k = 0; k < 8; k++) r = r * 31 + s[k]; return r;",
        "int* s = stackalloc int[8]; for (int k = 0; k < 8; k++) s[k] = k; int i = a & 3; s[i] += i++; int r = i; for (int k = 0; k < 8; k++) r = r * 31 + s[k]; return r;")]
    [InlineData(
        "s[0] = a; Cuda.AtomicCompareExchange(value: 7, compare: b, location: ref s[0]); return s[0];",
        "int* s = stackalloc int[4]; s[0] = a; if (s[0] == b) s[0] = 7; return s[0];")]
    [InlineData(
        "int* s = stackalloc int[8]; for (int k = 0; k < 8; k++) s[k] = k + a; int[] v = Cuda.ReadOnlyArray<int>(length: 5, address: s + 2); return v.Length * 100 + v[0];",
        "int* s = stackalloc int[8]; for (int k = 0; k < 8; k++) s[k] = k + a; var v = new ReadOnlySpan<int>(s + 2, 5); return v.Length * 100 + v[0];")]
    public void CudaGivesTheValueOfThePlainStatements(string body, string plain)
    {
        ArgumentNullException.ThrowIfNull(body);
        Compare(body, SharedMemoryModuleSource(body), ModuleSource(plain));
    }

    // PTX has atomics for global and shared memory only.
    [Theory]
    [InlineData("int x = 0; Cuda.AtomicAdd(ref x, 1); return x;")]
    [InlineData("long x = 0; Cuda.AtomicAdd(ref x, 1L); return (int)x;")]
    [InlineData("Cuda.AtomicAdd(ref a, 1); return a;")]
    [InlineData("Item x = default; Cuda.AtomicAdd(ref x.A, 1); return x.A;")]
    [InlineData("Item x = default; Cuda.AtomicExchange(ref x.A, 1); return x.A;")]
    [InlineData("int* s = stackalloc int[2]; Cuda.AtomicAdd(ref s[1], 1); return s[1];")]
    [InlineData("int* s = stackalloc int[2]; Cuda.AtomicCompareExchange(ref *(s + 1), 0, 1); return s[1];")]
    [InlineData("Buffered x = default; Cuda.AtomicAdd(ref x.V[0], 1); return 0;")]
    public void TranspileRefusesAnAtomicOnLocalMemory(string body)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(body));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void TranspileAcceptsAnAtomicOnASharedVariable()
    {
        var source = ModuleSource("return a;").Replace(
            "result[0] = Case(input[0], input[1]);",
            "int c = Cuda.Shared<int>(); Cuda.AtomicAdd(ref c, 1); result[0] = c;",
            StringComparison.Ordinal);

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
    }

    [Fact]
    public void TranspileAcceptsAnAtomicThroughAStackPointerAssignedAgain()
    {
        var source = ModuleSource(
                "int* s = stackalloc int[4]; s[0] = 0; if (a > 0) s = cells; Cuda.AtomicAdd(ref s[0], 1); return s[0];")
            .Replace("Case(int a, int b)", "Case(int* cells, int a, int b)", StringComparison.Ordinal)
            .Replace(
                "result[0] = Case(input[0], input[1]);",
                "int* cells = Cuda.SharedArray<int>(4); result[0] = Case(cells, input[0], input[1]);",
                StringComparison.Ordinal);

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
    }

    // The managed member of an inline array is a pointer, so C#'s value is that of the same statements over an array.
    [CudaFact]
    public void CudaReadsAndWritesElementsOfAMisalignedInlineArray()
    {
        const string rest = " v[0] = a; v[1] = b; v[0]++; ++v[1]; v[1] += a; v[i] = v[i] * 3 + v[1 - i]; int r = v[0] * 100 + v[1];";
        const string cells = " w[0].X = a; w[1].Y = b; w[1].Y += 2; w[i].X++; return r * 10000 + w[0].X * 100 + w[1].X * 10 + w[1].Y;";
        var cuda = "int i = a & 1; PackedBuffered s = default; PackedBuffered* v = &s; PackedCells c = default; PackedCells* w = &c;" +
            rest.Replace("v[", "v->V[", StringComparison.Ordinal) +
            cells.Replace("w[", "w->Items[", StringComparison.Ordinal);
        var plain = "int i = a & 1; int* v = stackalloc int[2]; Cell* w = stackalloc Cell[2];" + rest + cells;

        Compare("misaligned_inline_array", ModuleSource(cuda), ModuleSource(plain));
    }

    // Only a kernel declares shared memory, so it declares the array and the case takes it.
    private static string SharedMemoryModuleSource(string body) =>
        body.Contains("Cuda.Atomic", StringComparison.Ordinal)
            ? ModuleSource(body)
                .Replace("Case(int a, int b)", "Case(int* s, int a, int b)", StringComparison.Ordinal)
                .Replace(
                    "result[0] = Case(input[0], input[1]);",
                    "int* s = Cuda.SharedArray<int>(8); result[0] = Case(s, input[0], input[1]);",
                    StringComparison.Ordinal)
            : ModuleSource(body);

    // A form that may be refused. If it is translated, it gives C#'s value.
    [CudaTheory]
    [InlineData("return Use(stackalloc int[4]) + a; static int Use(Span<int> s) => s.Length * 10;")]
    [InlineData("return Use(stackalloc int[] { a, b }); static int Use(Span<int> s) => s[0] * 10 + s[1];")]
    [InlineData("Span<int> s = a > 0 ? stackalloc int[4] : stackalloc int[8]; return s.Length * 100 + s[0] + a;")]
    [InlineData("int calls = 0; var y = new Gate(a) && Touch(&calls, b); return calls * 1000 + y.V; static Gate Touch(int* c, int v) { (*c)++; return new Gate(v); }")]
    [InlineData("int calls = 0; var y = new Gate(a) || Touch(&calls, b); return calls * 1000 + y.V; static Gate Touch(int* c, int v) { (*c)++; return new Gate(v); }")]
    [InlineData("int calls = 0; int r = 0; if (new Gate(a) && Touch(&calls, b)) r = 1; return calls * 1000 + r; static Gate Touch(int* c, int v) { (*c)++; return new Gate(v); }")]
    public void CudaRefusesTheFormOrGivesTheValueManagedCodeGives(string body)
    {
        var source = ModuleSource(
            body,
            "internal readonly record struct Gate(int V) { " +
            "public static bool operator true(Gate x) => x.V > 0; " +
            "public static bool operator false(Gate x) => x.V <= 0; " +
            "public static Gate operator &(Gate x, Gate y) => new(x.V & y.V); " +
            "public static Gate operator |(Gate x, Gate y) => new(x.V | y.V); }");
        var result = CudaTestCompiler.Transpile(source);
        if (!result.Succeeded && result.Diagnostics.Where(static d => d.Severity == DiagnosticSeverity.Error)
                .All(static d => string.Equals(d.Id, "CS2CUDA005", StringComparison.Ordinal)))
        {
            return;
        }

        Compare(body, source, source);
    }

    private static void Compare(string name, string source, string managedSource)
    {
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        var managed = LoadManaged(managedSource);
        using var runtime = CudaTestRuntime.Create(result.Source);

        foreach (var (a, b) in Inputs)
        {
            var expected = (int)managed.Invoke(null, [a, b])!;
            var input = runtime.Allocate<int>([a, b]);
            var output = runtime.Allocate<int>([int.MinValue]);
            try
            {
                runtime.Launch("k", 1, 1, 0, input, output);
                var actual = runtime.Read<int>(output, 1)[0];
                Assert.True(
                    expected == actual,
                    string.Create(CultureInfo.InvariantCulture, $"{name}({a}, {b}): C# {expected}, CUDA {actual}"));
            }
            finally
            {
                runtime.Free(output);
                runtime.Free(input);
            }
        }
    }

    private static string Body(string name) =>
        Cases.Single(item => string.Equals(item.Name, name, StringComparison.Ordinal)).Body;

    private static MethodInfo LoadManaged(string source)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);
        using var stream = new MemoryStream();
        var emit = compilation.Emit(stream);
        Assert.True(emit.Success, FormatDiagnostics(emit.Diagnostics.Where(static d => d.Severity == DiagnosticSeverity.Error)));
        stream.Position = 0;
        var context = new AssemblyLoadContext(null, isCollectible: true);
        var assembly = context.LoadFromStream(stream);
        var type = assembly.GetType("MeaningModule", throwOnError: true)!;
        return type.GetMethod("Case", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)!;
    }

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic => diagnostic.ToString()));

    [Theory]
    [InlineData("Table[0] = 1; return 0;", "")]
    [InlineData("Table[a & 3] += 1; return 0;", "")]
    [InlineData("int x = 0; (a > 0 ? ref Table[0] : ref x) = 1; return x;", "")]
    [InlineData("ref int r = ref Table[0]; r = 5; return 0;", "")]
    [InlineData("int x = 0; ref int r = ref x; for (int k = 0; k < 2; k++) { r = 5; r = ref Table[1]; } return x;", "")]
    [InlineData("ref int r = ref Table[0]; Set(ref r); return 0; static void Set(ref int v) => v = 5;", "")]
    [InlineData("int[] t = Table; ref int r = ref t[0]; r++; return 0;", "")]
    [InlineData("First() = 5; return 0; ref int First() => ref Table[0];", "")]
    [InlineData("Outer(1) += 5; return 0; ref int Outer(int n) { if (n > 0) return ref Inner(); return ref Table[0]; } ref int Inner() => ref Table[1];", "")]
    [InlineData("ref int r = ref Pick(a); r = 5; return 0; ref int Pick(int n) => ref Inner(); ref int Inner() => ref Table[2];", "")]
    [InlineData("Set(ref Table[0]); return 0; static void Set(ref int v) => v = 5;", "")]
    [InlineData("Outer(ref Table[0]); return 0; static void Outer(ref int v) => Inner(ref v); static void Inner(ref int w) => w = 5;", "")]
    [InlineData("Set(out Table[0]); return 0; static void Set(out int v) => v = 5;", "")]
    [InlineData("Set(ref Table[0]); return 0; static void Set(ref int v) { ref int q = ref v; q = 5; }", "")]
    [InlineData("return Table[0];", "static MeaningModule() { Table[0] = 7; }")]
    [InlineData("return Table[0];", "static MeaningModule() { Table = [1, 2, 3, 4]; }")]
    [InlineData("return Table[0];", "public static void Change(int i) => Table[i]++;")]
    [InlineData("return Table[0];", "public static void Change() { var t = MeaningModule.Table; (t[0], t[1]) = (t[1], t[0]); }")]
    [InlineData("return Table[0];", "public static void Change() => Array.Fill(Table, 1);")]
    [InlineData("return Table[0];", "public static void Change() { ref int r = ref Table[0]; r = 5; }")]
    public void TranspileRefusesAWriteToAConstantTable(string body, string members)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(body, members: members));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA020");
    }

    [Fact]
    public void TranspileAcceptsManagedCodeThatOnlyReadsAConstantTable()
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(
            "return Table[0];",
            members: """
                public static int Sum()
                {
                    var t = Table;
                    ref readonly int first = ref Table[0];
                    ref int second = ref Table[1];
                    var span = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(ref Table[0], 4);
                    fixed (int* p = &Table[0])
                        return first + second + span[2] + p[3] + t[1] + Table.Length;
                }
                """));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
    }

    // Without the two operators the same type is translated, and x & y with it.
    [Theory]
    [InlineData("Truth x = new(a); Truth y = x && x; return y.V;")]
    [InlineData("Truth x = new(a); if (x) return 1; return 0;")]
    public void TranspileRefusesOperatorTrueAndFalse(string body)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(
            body,
            "internal readonly record struct Truth(int V) { " +
            "public static bool operator true(Truth x) => x.V > 0; " +
            "public static bool operator false(Truth x) => x.V <= 0; " +
            "public static Truth operator &(Truth x, Truth y) => new(x.V & y.V); }"));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    // A record cannot declare a pointer field, so it cannot hold a [CudaInlineArray] of its own.
    [Fact]
    public void TheCompilerRefusesAnInlineArrayInARecord()
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(
            "return 0;",
            "internal readonly unsafe record struct R(int X) { [CudaInlineArray(4)] public readonly int* Items; }"));

        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, static diagnostic => string.Equals(diagnostic.Id, "CS8908", StringComparison.Ordinal));
    }

    private const string Held = "internal unsafe struct Held { [CudaInlineArray(4)] public int* Values; }";

    [Theory]
    [InlineData("x.Values == y.Values")]
    [InlineData("x.Values != y.Values")]
    [InlineData("(byte*)x.Values == (byte*)y.Values")]
    [InlineData("(void*)x.Values != y.Values")]
    public void TranspileRefusesAComparisonOfTwoInlineArrayMembers(string comparison)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(
            $"Held x = default; Held y = x; return {comparison} ? 1 : 0;",
            Held));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    // The device holds the elements in the structure, so a loop over them compares a member with another pointer.
    [Fact]
    public void TranspileAcceptsALoopOverAnInlineArrayMember()
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(
            "Held x = default; int n = 0; for (int* p = x.Values; p != x.Values + 4; p++) { *p = a + n; n++; } " +
            "int* first = x.Values; return first == x.Values ? n : 0;",
            Held));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
    }

    [Fact]
    public void TranspileRefusesADeconstructThatGivesOutAView()
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(
            "Spanned s = new(a); (_, int y) = s; return y;",
            "internal readonly record struct Spanned(int X) " +
            "{ public void Deconstruct(out System.Span<int> v, out int y) { v = default; y = X; } }"));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    // C# drops the argument of a parameter whose property the record declares; creating such a record is refused.
    [Theory]
    [InlineData("public int X => 7;")]
    [InlineData("public int X { get; }")]
    [InlineData("public readonly int X;")]
    public void TranspileRefusesCreationWhenARecordDeclaresAParametersMember(string member)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(
            "R r = new(a, b); return r.X + r.Y;",
            $"internal readonly record struct R(int X, int Y) {{ {member} }}"));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    // No pointer to a misaligned member may leave the expression: an access through it is undefined on the device.
    [Theory]
    [InlineData("Tight t = default; Set(ref t.B); return 0; static void Set(ref long v) => v = 1;")]
    [InlineData("Tight t = default; Set(out t.B); return 0; static void Set(out long v) => v = 1;")]
    [InlineData("Tight t = default; ref long r = ref t.B; r = 1; return 0;")]
    [InlineData("Tight t = default; Tight* p = &t; Pick(p) = 1; return 0; static ref long Pick(Tight* q) => ref q->B;")]
    [InlineData("Tight t = default; long* q = &t.B; *q = 1; return 0;")]
    [InlineData("Framed f = default; Pair* q = &f.In; return q->A;")]
    [InlineData("Moved m = default; m.In.Bump(); return 0;")]
    [InlineData("Moved m = default; Moved* q = &m; q->In.P = 3; return 0;")]
    [InlineData("Tight t = default; Cuda.AtomicAdd(ref t.B, 1L); return 0;")]
    [InlineData("Framed f = default; int y; default(Bumping).Deconstruct(out f.In.A, out y); return y;")]
    [InlineData("PackedBuffered h = default; return Use(&h); static int Use(PackedBuffered* p) { var s = new Span<int>(p->V, 2); return s[0]; }")]
    [InlineData("PackedBuffered h = default; PackedBuffered* p = &h; ref int r = ref p->V[0]; r = 1; return 0;")]
    [InlineData("PackedBuffered h = default; PackedBuffered* p = &h; int* q = &p->V[0]; return *q;")]
    [InlineData("PackedBuffered h = default; PackedBuffered* p = &h; Set(ref p->V[a & 1]); return 0; static void Set(ref int v) => v = 1;")]
    [InlineData("PackedBuffered h = default; PackedBuffered* p = &h; Cuda.AtomicAdd(ref p->V[0], 1); return 0;")]
    [InlineData("PackedCells c = default; PackedCells* p = &c; Set(ref p->Items[0].X); return 0; static void Set(ref int v) => v = 1;")]
    [InlineData("Tight t = default; return (int)F(in t.B, &t); static long F(in long v, Tight* p) { p->B = 5; return v; }")]
    [InlineData("Tight t = default; return (int)G(in t.B, t.B = 5); static long G(in long v, long w) { return v + w; }")]
    [InlineData("Moved m = default; Moved* q = &m; return m.In.Write(q);")]
    [InlineData("Tight t = default; ref readonly long r = ref F(in t.B); t.B = 5; return (int)r; static ref readonly long F(in long v) => ref v;")]
    [InlineData("Moved m = default; ref readonly int r = ref m.In.Slot(); return r;")]
    public void TranspileRefusesAPointerToAMisalignedMember(string body)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(body));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    // The row "m.In.Slot()" above is refused for the address, not for [UnscopedRef] or the ref return: aligned, it is accepted.
    [Fact]
    public void TranspileAcceptsAReferenceReturnedByAnUnscopedMemberOfAnAlignedStruct()
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(
            "Aligned m = default; ref readonly int r = ref m.In.Slot(); return r;",
            "internal struct Aligned { public byte Head; public Mover In; }"));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
    }

    // A pointer to the misaligned holder would claim the holder's alignment, so the whole path is written as members.
    [Fact]
    public void TranspileWritesAMemberOfAMisalignedStructAsAMemberPath()
    {
        var result = CudaTestCompiler.Transpile(
            ModuleSource("Framed f = default; Framed* q = &f; q->In.B = a; return f.In.B;"));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("->In).B = ", result.Source, StringComparison.Ordinal);
    }

    // C++ leaves the order of function arguments unspecified, so a read before an impure call must be pinned first.
    [Theory]
    [InlineData("int calls = 0; Flag f = new Flag(a, &calls); return calls + TestFlag(f); static int TestFlag(Flag x) { if (!x) return 7; return 5; }")]
    [InlineData("Pair s = default; Counting c = new Counting { Q = &s.A }; return s.A + ByRefLocal(c); static int ByRefLocal(Counting h) { ref int v = ref h.Q[0]; v = v + 5; return 1; }")]
    [InlineData("Pair s = default; Counting c = new Counting { Q = &s.A }; return s.A + ByConstructor(c); static int ByConstructor(Counting h) { var w = new Writer(h.Q); return w.V; }")]
    [InlineData("Pair s = default; Counting c = new Counting { Q = &s.A }; return s.A + ByGetter(c); static int ByGetter(Counting h) { return h.Next; }")]
    public void TranspilePinsAnOperandReadBeforeACallThatWritesThroughAStructParameter(string body)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(body));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.DoesNotContain("return csharp2cuda_i32_add(calls,", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("return csharp2cuda_i32_add((s).A,", result.Source, StringComparison.Ordinal);
    }

    private static string ModuleSource(string body, string types = "", string members = "") => ModuleTemplate
            .Replace("{{types}}", types, StringComparison.Ordinal)
            .Replace("{{members}}", members, StringComparison.Ordinal)
            .Replace("{{body}}", body, StringComparison.Ordinal);

    private const string ModuleTemplate = """
        using System;
        using Supprocom.CSharp2CUDA;

        internal struct Item
        {
            public int A;
            public int B;
            private int c;
            public int C { get; set; }
            public int Wrapped { get => c; set => c = value * 10; }
            public int Total() => A * 1000 + B * 100 + C * 10 + c;
        }

        internal struct Pair
        {
            public int A;
            public int B;
        }

        internal readonly record struct Key(int X, int Y)
        {
            public bool Equals(Key other) => X == other.X;
        }

        internal readonly record struct Same(int X, int Y)
        {
            public bool Equals(Same other) => X == other.X && Y == other.Y;
        }

        internal readonly record struct Wrap(Key K, int Z);

        internal unsafe struct Flag
        {
            public int V;
            public int* Count;
            public Flag(int v, int* count) { V = v; Count = count; }
            public static bool operator !(Flag x) { (*x.Count)++; return x.V <= 0; }
        }

        internal readonly record struct Num(int V)
        {
            public static Num operator ++(Num x) => new Num(x.V + 1);
            public static Num operator +(Num x, Num y) => new Num(x.V + y.V);
            public static implicit operator Num(int v) => new Num(v * 2);
        }

        internal readonly record struct Small(int V)
        {
            public static implicit operator int(Small s) => s.V;
        }

        internal unsafe struct Counter
        {
            public int* Calls;
        }

        internal readonly unsafe record struct Counted(int X, Counter C)
        {
            public bool Equals(Counted other) { (*C.Calls)++; return X == other.X; }
        }

        internal readonly record struct Holder(Counted T);

        internal struct Arrowed
        {
            public int A;
            public int B;
            public long Doubled => A * 2;
            public int this[int i] => i == 0 ? A : B;
            public long Through() => this.Doubled * 3 + this[1];
        }

        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 1)]
        internal struct Tight
        {
            public byte A;
            public long B;
            public short C;
            public int D { get; set; }
        }

        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 1)]
        internal struct Framed
        {
            public byte Head;
            public Pair In;
        }

        internal struct Mover
        {
            public int A;
            public int P { readonly get => A; set => A = value; }
            public void Bump() => A++;
            public readonly int Twice() => A * 2;
            [System.Diagnostics.CodeAnalysis.UnscopedRef]
            public readonly ref readonly int Slot() => ref A;
            public readonly unsafe int Write(Moved* p) { p->In.A = 5; return A; }
        }

        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 1)]
        internal struct Moved
        {
            public byte Head;
            public Mover In;
        }

        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 4)]
        internal struct Quad
        {
            public byte Head;
            public int V;
        }

        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 1)]
        internal unsafe struct PackedBuffered
        {
            public byte Head;
            [CudaInlineArray(2)] public int* V;
        }

        internal struct Cell
        {
            public int X;
            public int Y;
        }

        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 1)]
        internal unsafe struct PackedCells
        {
            public byte Head;
            [CudaInlineArray(2)] public Cell* Items;
        }

        internal unsafe struct Buffered
        {
            public byte Head;
            [CudaInlineArray(2)] public int* V;
        }

        internal unsafe struct Writer
        {
            public int V;
            public Writer(int* q) { q[0] += 7; V = 2; }
        }

        internal unsafe struct Counting
        {
            public int* Q;
            public int Next { get { Q[0] += 3; return 4; } }
        }

        internal readonly unsafe record struct Bumping(Counter C)
        {
            public void Deconstruct(out int x, out int y) { (*C.Calls)++; x = 1; y = 2; }
        }

        internal struct Tally
        {
            public int X;
            public int Seen;
            public bool Equals(Tally other) { Seen++; return X == other.X; }
        }

        internal enum Color : byte { Red = 1 }

        internal static class Picks
        {
            public static int Pick(int v) => v + 1000;
            public static int Pick(byte v) => v + 2000;
            public static int Pick(sbyte v) => v + 3000;
            public static int Pick(short v) => v + 4000;
            public static int Pick(ushort v) => v + 5000;
            public static int Pick(bool v) => v ? 6000 : 6001;
            public static int Pick(Color v) => (int)v + 7000;
            public static int Pick(uint v) => (int)v + 8000;
            public static int Pick(long v) => (int)v + 9000;
            public static int Pick(ulong v) => (int)v + 10000;
        }

        internal readonly record struct Sum(int V)
        {
            public static Sum operator +(Sum x, int y) => new Sum(x.V + y + 1000);
            public static Sum operator +(Sum x, byte y) => new Sum(x.V + y + 2000);
        }

        internal readonly record struct Replaced(int X, int Y)
        {
            public int X => Y + 7;
        }

        internal readonly record struct Shifted(int V)
        {
            public static implicit operator Shifted(int v) => new Shifted(v * 2 + 1);
        }

        internal readonly record struct Couple(int X, int Y);

        internal readonly record struct Swapped(int X, int Y)
        {
            public void Deconstruct(out int x, out int y) { x = Y; y = X; }
        }

        internal readonly record struct Triple(int X, int Y, int Z);

        internal static class Extensions
        {
            public static void Deconstruct(this Triple t, out int x, out int y) { x = t.Y; y = t.X * 10 + t.Z; }
        }

        {{types}}

        [TranspileToCUDA]
        internal static unsafe class MeaningModule
        {
            [CudaConstant]
            private static readonly int[] Table = [2, 0, 3, 1];

        {{members}}
            public static int Case(int a, int b)
            {
        {{body}}
            }

            [CudaGlobal(Name = "k")]
            private static void K(int* input, int* result)
            {
                result[0] = Case(input[0], input[1]);
            }
        }
        """;

    private static readonly (string Name, string Body)[] Cases =
    [
        ("object_initializer", """
            var x = new Item { A = a, B = b + 1, C = 3, Wrapped = a + b };
            return x.Total();
            """),
        ("object_initializer_leaves_other_members_default", """
            var x = new Item { A = a };
            var y = new Item { C = b, Wrapped = a };
            return x.Total() * 100000 + y.Total();
            """),
        ("object_initializer_values_in_order", """
            int i = a;
            var x = new Item { A = i++, B = i++, C = i, Wrapped = i };
            return x.Total() + i * 7;
            """),
        ("constant_floating_to_integer_out_of_range", """
            const double huge = 1e20;
            int r = unchecked((int)huge);
            r = r * 31 + unchecked((int)-1e20f);
            r = r * 31 + (int)unchecked((uint)-5.5);
            r = r * 31 + unchecked((byte)300.7);
            r = r * 31 + unchecked((sbyte)-200.0);
            r = r * 31 + unchecked((char)70000.0);
            r = r * 31 + (int)unchecked((long)1e30);
            r = r * 31 + unchecked((int)double.NaN);
            r = r * 31 + unchecked((int)2.5);
            return r + a;
            """),
        ("nan_constant_pattern", """
            double d = a > 1 ? double.NaN : a;
            float f = b > 0 ? float.NaN : b;
            int r = d is double.NaN ? 1 : 0;
            r = r * 3 + (d is not double.NaN ? 1 : 0);
            r = r * 3 + (f is float.NaN or 0f ? 1 : 0);
            r = r * 3 + (d switch { double.NaN when a > 0 => 1, > 0 => 2, _ => 0 });
            switch (d)
            {
                case double.NaN: r = r * 3 + 1; break;
                case < 0: r = r * 3 + 2; break;
                default: r = r * 3; break;
            }
            return r;
            """),
        ("deconstruction_locates_targets_first", """
            int* s = stackalloc int[8];
            for (int k = 0; k < 8; k++) s[k] = k;
            int i = a & 3;
            (i, s[i]) = (i + 1, 50);
            int r = i;
            for (int k = 0; k < 8; k++) r = r * 31 + s[k];
            (s[i++], s[i]) = (i, i + 20);
            for (int k = 0; k < 8; k++) r = r * 31 + s[k];
            (s[i], s[i - 1]) = (s[i - 1], s[i]);
            for (int k = 0; k < 8; k++) r = r * 31 + s[k];
            return r * 31 + i;
            """),
        ("local_function_writes_by_deconstruction", """
            int x = a, y = b;
            void Swap() { (x, y) = (y, x); }
            Swap();
            return x * 100 + y;
            """),
        ("local_function_binds_a_captured_variable_by_ref", """
            int x = a, y = b;
            void Add() { ref int r = ref x; r += 10; }
            ref int Pick() => ref y;
            Add();
            Pick() += 20;
            return x * 100 + y;
            """),
        ("local_function_reads_a_variable_passed_to_it_by_ref", """
            int x = a, z = b;
            int Change(ref int other) { other += 3; return z * 100 + x; }
            ref int r = ref x;
            return Change(ref z) * 1000 + Change(ref r);
            """),
        ("named_arguments_of_slices_and_spans", """
            int* p = stackalloc int[16];
            for (int k = 0; k < 16; k++) p[k] = k * 3 + 1;
            return Use(p, a & 3);

            // A span over a local stackalloc is refused; over a parameter it is a view.
            static int Use(int* p, int i)
            {
                Span<int> s = new Span<int>(length: 12, pointer: p);
                Span<int> t = s.Slice(length: 4, start: i);
                int r = t.Length * 1000 + t[0];
                Span<int> u = s.Slice(length: i + 2, start: i++);
                r = r * 31 + u.Length * 1000 + u[0];
                return r * 31 + i;
            }
            """),
        ("array_initializer_elements_in_order", """
            int i = a;
            int* s = stackalloc int[] { i, b > -9 ? i++ : 0, i, b > -9 ? ++i : 0 };
            return s[0] * 1000 + s[1] * 100 + s[2] * 10 + s[3] + i * 7;
            """),
        ("record_with_its_own_equals", """
            var x = new Key(a, 1);
            var y = new Key(b, 2);
            int r = x == y ? 1 : 0;
            r = r * 3 + (x != y ? 1 : 0);
            r = r * 3 + (x.Equals(y) ? 1 : 0);
            r = r * 3 + ((x, 5) == (y, 5) ? 1 : 0);
            r = r * 3 + (new Wrap(x, 7) == new Wrap(y, 7) ? 1 : 0);
            r = r * 3 + (new Wrap(x, 7).Equals(new Wrap(y, 7)) ? 1 : 0);
            r = r * 3 + ((new Wrap(x, b), 1) != (new Wrap(y, a), 1) ? 1 : 0);
            r = r * 3 + (new Same(a, b) == new Same(b, a) ? 1 : 0);
            return r;
            """),
        ("continue_in_foreach", """
            System.Span<int> s = stackalloc int[] { a, b, a + b, 4 };
            int r = 0;
            foreach (int x in s)
            {
                if (x == 0)
                    continue;
                int y = x * 3;
                r = r * 5 + y;
            }
            return r;
            """),
        ("continue_before_declarations_in_for_while_and_do", """
            int r = 0;
            for (int i = 0; i < 4; i++)
            {
                if (i == b)
                    continue;
                int y = i + a;
                r = r * 5 + y;
            }
            int j = 0;
            while (j < 4)
            {
                j++;
                if (j == b)
                    continue;
                int y = j + a;
                r = r * 5 + y;
            }
            int k = 0;
            do
            {
                k++;
                if (k == b)
                    continue;
                int y = k + a;
                r = r * 5 + y;
            }
            while (k < 4);
            int m = 0;
            for (int i = 0; i < 3; i++)
                if (m++ == b) continue; else r = r * 3 + m;
            return r;
            """),
        ("break_out_of_a_switch_with_declarations_in_a_loop", """
            int r = 0;
            for (int i = 0; i < 4; i++)
            {
                switch (i + b)
                {
                    case 0:
                        int x = i + a;
                        r = r * 5 + x;
                        break;
                    case 1:
                        int y = i * 2;
                        r = r * 5 + y;
                        break;
                    case 2:
                        continue;
                    default:
                        r++;
                        break;
                }
                r = r * 3 + 1;
            }
            return r;
            """),
        ("user_operators_compound_increment_and_conversion", """
            var x = new Num(a);
            var old = x++;
            var next = ++x;
            x += new Num(b);
            x += 3;
            int r = old.V * 1000 + next.V * 100 + x.V;
            r += Twice(b);
            switch (new Small(a))
            {
                case 1:
                    r += 5;
                    break;
                default:
                    r += 7;
                    break;
            }
            return r;

            static int Twice(Num value) => value.V * 2;
            """),
        ("locals_read_through_a_pointer_before_assignment", """
            int x;
            int* p = &x;
            int r = *p;
            Pair item;
            Pair* q = &item;
            q->A = a;
            r = r * 100 + q->A;
            return r * 100 + q->B + b;
            """),
        ("operand_read_before_a_function_whose_operator_writes", """
            int calls = 0;
            int* count = &calls;
            Flag f = new Flag(a, count);
            int r = calls + Test(a, count);
            r = r * 100 + calls + TestFlag(f);
            return r * 100 + calls;

            static int Test(int v, int* count)
            {
                var x = new Flag(v, count);
                if (!x)
                {
                    return 7;
                }
                return 5;
            }

            static int TestFlag(Flag x)
            {
                if (!x)
                {
                    return 7;
                }
                return 5;
            }
            """),
        ("comparisons_call_an_equals_that_writes", """
            int calls = 0;
            var c = new Counter { Calls = &calls };
            var x = new Counted(a, c);
            var y = new Counted(b, c);
            int r = (x, 1) == (y, 1) ? 1 : 0;
            r = r * 3 + (new Holder(x) != new Holder(y) ? 1 : 0);
            return r * 100 + calls;
            """),
        ("explicit_call_of_a_writing_equals_changes_the_receiver", """
            Tally x = default;
            x.X = a;
            Tally y = default;
            y.X = b;
            int r = x.Equals(y) ? 1 : 0;
            r = r * 3 + (x.Equals(y) ? 1 : 0);
            return r * 100 + x.Seen * 10 + y.Seen;
            """),
        ("break_in_a_pattern_switch_before_a_case_that_needs_temporaries", """
            int r = 0;
            switch (b - a)
            {
                case > 0:
                    r = 1;
                    break;
                case -(10 / 5):
                    r = 2;
                    break;
                default:
                    r = 3;
                    break;
            }
            return r;
            """),
        ("overloads_of_small_number_types", """
            const byte b8 = 5;
            const sbyte s8 = -5;
            const short s16 = 7;
            const ushort u16 = 9;
            const uint u32 = 11;
            const long i64 = 13;
            const ulong u64 = 15;
            int r = Picks.Pick(b8) + Picks.Pick(s8) * 3 + Picks.Pick(s16) * 5 + Picks.Pick(u16) * 7;
            r += Picks.Pick(true) * 11 + Picks.Pick(Color.Red) * 13 + Picks.Pick(u32) * 17 + Picks.Pick(i64) * 19;
            r += Picks.Pick(u64) * 23 + Picks.Pick(a) * 29 + Picks.Pick((byte)b) * 31;
            var x = new Sum(a) + b8;
            x += b8;
            return r + x.V;
            """),
        ("constant_table_read_in_the_index_of_a_write", """
            int* s = stackalloc int[4];
            for (int k = 0; k < 4; k++) s[k] = k;
            s[Table[a & 3]] = 10;
            s[Table[b & 3]] += 5;
            s[Table[1]]++;
            return s[0] + s[1] * 100 + s[2] * 10000 + s[3] * 1000000;
            """),
        ("constant_table_read_through_references", """
            ref int r = ref Table[a & 3];
            int v = r + First() * 10;
            ref int s = ref First();
            v = v * 100 + s + r;
            return v;

            ref int First() => ref Table[0];
            """),
        ("record_property_declared_in_place_of_a_parameter", """
            Replaced r = default;
            return r.X * 100 + r.Y + a;
            """),
        ("delegate_without_a_parameter_list", """
            int unused0 = b;
            return ((Func<int, int, int>)delegate { return a * 3 + unused0; })(b, a);
            """),
        ("constant_table_passed_by_ref_to_methods_that_only_read", """
            int x = a;
            int r = Read(ref Table[1]);
            r = r * 100 + Twice(ref Table[a & 3]);
            return r * 100 + Twice(ref x);

            static int Read(ref int v) => v * 2;
            static int Twice(ref int v) => v * 2;
            """),
        ("deconstruction_applies_user_conversions", """
            (int, int) t = (a, b);
            (Shifted x, int y) = t;
            ((Shifted u, Shifted v), Shifted w) = (t, b);
            Shifted p; Shifted q;
            (p, q) = t;
            (Shifted m, Shifted n) = new Couple(a, b);
            return x.V + y * 3 + u.V * 5 + v.V * 7 + w.V * 11 + p.V * 13 + q.V * 17 + m.V * 19 + n.V * 23;
            """),
        ("deconstruction_widens", """
            (int, int) t = (a, b);
            (long x, double y) = t;
            long p, q;
            long s = ((p, q) = t).Item1 * 1000000000L;
            return (int)((x * 1000000000L + p * 3 + (long)y * 5 + q * 7 + s) % 1000003L);
            """),
        ("declared_and_extension_deconstruct", """
            Swapped s = new(a, b);
            var (x, y) = s;
            int p, q;
            (p, q) = s;
            var ((m, n), z) = (s, 1);
            (long k, Shifted h) = s;
            var (c, d) = new Triple(a, b, 3);
            return x + y * 3 + p * 5 + q * 7 + m * 11 + n * 13 + z + (int)k * 17 + h.V * 19 + c * 23 + d * 29;
            """),
        ("deconstruct_writes_what_a_left_operand_reads", """
            int calls = a;
            var s = new Bumping(new Counter { Calls = &calls });
            int p, q;
            return calls * 1000 + ((p, q) = s).Item2 * 100 + calls;
            """),
        ("expression_bodied_property_and_indexer", """
            Arrowed s = default;
            s.A = a;
            s.B = b;
            Arrowed* p = &s;
            return (int)(s.Doubled + s[1] * 3 + s.Through() * 5 + p->Doubled * 7 + (*p)[0] * 11);
            """),
        ("packed_struct_members_written_in_place", """
            Tight t = default;
            t.B = a;
            t.B += b;
            t.B++;
            ++t.C;
            t.C += (short)b;
            Tight* p = &t;
            p->B += 3;
            p->C--;
            (*p).B++;
            (t.B, p->C) = (p->B * 2, (short)(t.C + a));
            Framed f = default;
            t.D = a;
            t.D += b;
            p->D++;
            f.In.B = a;
            f.In.B += 2;
            f.In.A++;
            Framed* q = &f;
            q->In.B++;
            q->In.A = f.In.B + b;
            return (int)t.B * 1000 + t.C * 100 + f.In.A * 10 + q->In.B + t.D * 100000;
            """),
        ("unchecked_expression_converted_or_combined", """
            int x = a + 2000000000;
            int y = b + 2000000000;
            long sum = unchecked(x + y);
            double product = unchecked(x * y);
            int r = (int)(sum % 1000003);
            r = r * 31 + unchecked((int)(product % 100003));
            r = r * 31 + unchecked((byte)(x + 300));
            r = unchecked(r * 31) + (int)(Wide(x, y) % 997);
            int i = a;
            r = r * 31 + unchecked(i + i++);
            return r * 31 + i;

            static long Wide(int a, int b)
            {
                return unchecked(a + b);
            }
            """),
        ("misaligned_members_copied_for_in_and_readonly_members", """
            Tight t = default;
            t.B = a;
            Moved m = default;
            m.In.A = b;
            Moved* q = &m;
            long r = Read(in t.B) * 100 + Read(t.B) * 1000 + m.In.Twice() * 10 + q->In.P + q->In.Twice() * 7 + m.In.P;
            Quad x = default;
            Add(ref x.V, a + 5);
            AddByte(ref t.A, 3);
            return (int)r * 100 + x.V * 10 + t.A;

            static long Read(in long v) => v;
            static void Add(ref int v, int n) => v += n;
            static void AddByte(ref byte v, int n) => v += (byte)n;
            """),
        ("callees_that_write_are_not_reordered", """
            Pair s = default;
            int* p = &s.A;
            p[0] = a;
            Counting c = new Counting { Q = p };
            int r = p[0] * 100 + ByRefLocal(p);
            r = r * 31 + p[0] * 100 + ByConstructor(p);
            r = r * 31 + p[0] * 100 + ByGetter(p);
            r = r * 31 + p[0] * 100 + Through(p);
            r = r * 31 + p[0] * 100 + ByRefLocalHolder(c);
            r = r * 31 + p[0] * 100 + ByConstructorHolder(c);
            r = r * 31 + p[0] * 100 + ByGetterHolder(c);
            return r * 31 + p[0];

            static int ByRefLocal(int* q) { ref int v = ref q[0]; v = v + 5; return 1; }
            static int ByConstructor(int* q) { var w = new Writer(q); return w.V; }
            static int ByGetter(int* q) { var w = new Counting { Q = q }; return w.Next; }
            static int Through(int* q) { return ByGetter(q) + 1; }
            static int ByRefLocalHolder(Counting holder) { ref int v = ref holder.Q[0]; v = v + 5; return 1; }
            static int ByConstructorHolder(Counting holder) { var w = new Writer(holder.Q); return w.V; }
            static int ByGetterHolder(Counting holder) { return holder.Next; }
            """),
        ("callee_writing_through_a_ref_local_is_not_reordered", """
            int* p = stackalloc int[2];
            p[0] = a;
            int r = p[0] * 100 + ByRefLocal(p);
            return r * 31 + p[0];

            static int ByRefLocal(int* q) { ref int v = ref q[0]; v = v + 5; return 1; }
            """),
        ("callee_writing_in_a_constructor_is_not_reordered", """
            int* p = stackalloc int[2];
            p[0] = a;
            int r = p[0] * 100 + ByConstructor(p);
            return r * 31 + p[0];

            static int ByConstructor(int* q) { var w = new Writer(q); return w.V; }
            """),
        ("callee_writing_in_a_getter_is_not_reordered", """
            Pair s = default;
            int* p = &s.A;
            p[0] = a;
            int r = p[0] * 100 + ByGetter(p);
            return r * 31 + p[0];

            static int ByGetter(int* q) { var w = new Counting { Q = q }; return w.Next; }
            """),
        ("ref_local_write_before_call_arguments", """
            int* p = stackalloc int[2];
            p[0] = a;
            int r = Join(p[0], ByRefLocal(p)); static int Join(int x, int y) => x * 100 + y;
            return r * 31 + p[0];

            static int ByRefLocal(int* q) { ref int v = ref q[0]; v = v + 5; return 1; }
            """),
        ("ref_local_write_before_element_index", """
            int* p = stackalloc int[2];
            p[0] = a;
            int* t = stackalloc int[64]; for (int k = 0; k < 64; k++) t[k] = k; int r = t[p[0] & 15] * 100 + ByRefLocal(p);
            return r * 31 + p[0];

            static int ByRefLocal(int* q) { ref int v = ref q[0]; v = v + 5; return 1; }
            """),
        ("constructor_write_before_call_arguments", """
            int* p = stackalloc int[2];
            p[0] = a;
            int r = Join(p[0], ByConstructor(p)); static int Join(int x, int y) => x * 100 + y;
            return r * 31 + p[0];

            static int ByConstructor(int* q) { var w = new Writer(q); return w.V; }
            """),
        ("constructor_write_before_element_index", """
            int* p = stackalloc int[2];
            p[0] = a;
            int* t = stackalloc int[64]; for (int k = 0; k < 64; k++) t[k] = k; int r = t[p[0] & 15] * 100 + ByConstructor(p);
            return r * 31 + p[0];

            static int ByConstructor(int* q) { var w = new Writer(q); return w.V; }
            """),
        ("getter_write_before_call_arguments", """
            Pair s = default;
            int* p = &s.A;
            p[0] = a;
            int r = Join(p[0], ByGetter(p)); static int Join(int x, int y) => x * 100 + y;
            return r * 31 + p[0];

            static int ByGetter(int* q) { Counting w = default; w.Q = q; return w.Next; }
            """),
        ("getter_write_before_element_index", """
            Pair s = default;
            int* p = &s.A;
            p[0] = a;
            int* t = stackalloc int[64]; for (int k = 0; k < 64; k++) t[k] = k; int r = t[p[0] & 15] * 100 + ByGetter(p);
            return r * 31 + p[0];

            static int ByGetter(int* q) { Counting w = default; w.Q = q; return w.Next; }
            """),
        ("getter_without_initializer_is_not_reordered", """
            Pair s = default;
            int* p = &s.A;
            p[0] = a;
            int r = p[0] * 100 + ByGetter(p);
            return r * 31 + p[0];

            static int ByGetter(int* q) { Counting w = default; w.Q = q; return w.Next; }
            """),
        ("ref_local_write_in_compound_add_to_element", """
            int* p = stackalloc int[2];
            p[0] = a;
            p[0] += ByRefLocal(p);
            return p[0];

            static int ByRefLocal(int* q) { ref int v = ref q[0]; v = v + 5; return 1; }
            """),
        ("ref_local_write_in_compound_add_to_member", """
            Pair s = default;
            s.A = a;
            s.A += ByRefLocal(&s.A);
            return s.A;

            static int ByRefLocal(int* q) { ref int v = ref q[0]; v = v + 5; return 1; }
            """),
        ("constructor_write_in_compound_add_to_element", """
            int* p = stackalloc int[2];
            p[0] = a;
            p[0] += ByConstructor(p);
            return p[0];

            static int ByConstructor(int* q) { var w = new Writer(q); return w.V; }
            """),
        ("constructor_write_in_compound_add_to_member", """
            Pair s = default;
            s.A = a;
            s.A += ByConstructor(&s.A);
            return s.A;

            static int ByConstructor(int* q) { var w = new Writer(q); return w.V; }
            """),
        ("getter_write_in_compound_add_to_element", """
            Pair s = default;
            int* p = &s.A;
            p[0] = a;
            p[0] += ByGetter(p);
            return p[0];

            static int ByGetter(int* q) { Counting w = default; w.Q = q; return w.Next; }
            """),
        ("getter_write_in_compound_add_to_member", """
            Pair s = default;
            s.A = a;
            s.A += ByGetter(&s.A);
            return s.A;

            static int ByGetter(int* q) { Counting w = default; w.Q = q; return w.Next; }
            """),
        ("ref_local_write_in_compound_subtract_to_element", """
            int* p = stackalloc int[2];
            p[0] = a;
            p[0] -= ByRefLocal(p);
            return p[0];

            static int ByRefLocal(int* q) { ref int v = ref q[0]; v = v + 5; return 1; }
            """),
        ("ref_local_write_in_compound_subtract_to_member", """
            Pair s = default;
            s.A = a;
            s.A -= ByRefLocal(&s.A);
            return s.A;

            static int ByRefLocal(int* q) { ref int v = ref q[0]; v = v + 5; return 1; }
            """),
        ("constructor_write_in_compound_subtract_to_element", """
            int* p = stackalloc int[2];
            p[0] = a;
            p[0] -= ByConstructor(p);
            return p[0];

            static int ByConstructor(int* q) { var w = new Writer(q); return w.V; }
            """),
        ("constructor_write_in_compound_subtract_to_member", """
            Pair s = default;
            s.A = a;
            s.A -= ByConstructor(&s.A);
            return s.A;

            static int ByConstructor(int* q) { var w = new Writer(q); return w.V; }
            """),
        ("getter_write_in_compound_subtract_to_element", """
            Pair s = default;
            int* p = &s.A;
            p[0] = a;
            p[0] -= ByGetter(p);
            return p[0];

            static int ByGetter(int* q) { Counting w = default; w.Q = q; return w.Next; }
            """),
        ("getter_write_in_compound_subtract_to_member", """
            Pair s = default;
            s.A = a;
            s.A -= ByGetter(&s.A);
            return s.A;

            static int ByGetter(int* q) { Counting w = default; w.Q = q; return w.Next; }
            """),
        // CASES
    ];
}
