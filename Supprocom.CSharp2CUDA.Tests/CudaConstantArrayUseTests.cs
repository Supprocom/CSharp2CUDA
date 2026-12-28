using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The CUDA holds the values of the initializer, so a [CudaConstant] array may only be read by the C# of its class.
public sealed class CudaConstantArrayUseTests
{
    [Theory]
    [InlineData("public static void Change() => Table.AsSpan()[0] = 7;")]
    [InlineData("public static void Change() => Table.AsSpan().Fill(7);")]
    [InlineData("public static void Change() { foreach (ref var v in Table.AsSpan()) v = 7; }")]
    [InlineData("public static void Change() => System.Threading.Interlocked.Increment(ref Table[0]);")]
    [InlineData("public static void Change() => System.Threading.Volatile.Write(ref Table[0], 7);")]
    [InlineData("public static void Change() { fixed (int* p = Table) *p = 7; }")]
    [InlineData("public static void Change() { fixed (int* p = &Table[1]) p[0] = 7; }")]
    [InlineData("public static void Change() { fixed (int* p = Table) { int* q = p + 1; (*q)++; } }")]
    [InlineData("public static void Change() => Table.AsSpan(1, 2).Clear();")]
    [InlineData("public static void Change() => Table[1..].AsSpan()[0] = 0; public static void Other() => Table.AsSpan()[1..][0] = 7;")]
    [InlineData("public static void Change() => Table?.AsSpan().Fill(7);")]
    [InlineData("public static int[] Get() => Table;")]
    [InlineData("public static int[] Get => Table;")]
    [InlineData("public static System.Span<int> Get() => Table;")]
    [InlineData("public static ref int First() => ref Table[0];")]
    [InlineData("public static int[] Alias = Table;")]
    [InlineData("public static int[] Alias { get; } = Table;")]
    [InlineData("static int[] alias = Table; public static void Change() => alias[0] = 7;")]
    [InlineData("static int[] alias; static MeaningModule() { alias = Table; } public static void Change() => alias[0] = 7;")]
    [InlineData("static int[] Get() => Table; public static void Change() => Get()[0] = 7;")]
    [InlineData("static System.Span<int> View => Table; public static void Change() => View[0] = 7;")]
    [InlineData("static void Set(int[] t) => t[0] = 7; public static void Change() => Set(Table);")]
    [InlineData("static void Set(System.Span<int> t) => t[0] = 7; public static void Change() => Set(Table);")]
    [InlineData("static void Set(this int[] t) => t[0] = 7; public static void Change() => Table.Set();")]
    [InlineData("static void Set(ref this int t) => t = 7; public static void Change() => Table[0].Set();")]
    [InlineData("static int[] Same(int[] t) => t; public static void Change() => Same(Table)[0] = 7;")]
    [InlineData("static void Set(System.Collections.Generic.IEnumerable<int> t) => ((int[])t)[0] = 7; public static void Change() => Set(Table);")]
    [InlineData("public static void Change() => ((System.Collections.Generic.IList<int>)Table)[0] = 7;")]
    [InlineData("public static void Change() => ((int[])(object)Table)[0] = 7;")]
    [InlineData("public static void Change() => ((int[])System.Linq.Enumerable.AsEnumerable(Table))[0] = 7;")]
    [InlineData("public static void Change() => ((int[])System.Linq.Enumerable.Cast<int>(Table))[0] = 7;")]
    [InlineData("public static void Change() => Table.SetValue(7, 0);")]
    [InlineData("public static void Change() => ((int[])Table.SyncRoot)[0] = 7;")]
    [InlineData("public static void Change() => new System.Random(1).Shuffle(Table);")]
    [InlineData("public static void Change() => System.Array.Sort(Table);")]
    [InlineData("public static void Change() => new int[4].CopyTo(Table, 0);")]
    [InlineData("public static void Change() => new int[4].CopyTo(Table.AsSpan());")]
    [InlineData("public static void Change() => System.Buffer.BlockCopy(new int[4], 0, Table, 0, 16);")]
    [InlineData("public static void Change() => new System.Collections.Generic.List<int> { 1 }.CopyTo(Table);")]
    [InlineData("public static void Change() => new System.ArraySegment<int>(Table)[0] = 7;")]
    [InlineData("public static void Change() => new System.Span<int>(Table)[0] = 7;")]
    [InlineData("public static void Change() => new System.Span<int>(ref Table[0])[0] = 7;")]
    [InlineData("public static void Change() { System.Memory<int> m = Table; m.Span[0] = 7; }")]
    [InlineData("public static void Change() => System.MemoryExtensions.AsMemory(Table).Span[0] = 7;")]
    [InlineData("public static void Change() => System.Runtime.InteropServices.MemoryMarshal.CreateSpan(ref Table[0], 4)[1] = 7;")]
    [InlineData("public static void Change() => System.Runtime.InteropServices.MemoryMarshal.GetReference((System.ReadOnlySpan<int>)Table) = 7;")]
    [InlineData("public static void Change() => System.Runtime.CompilerServices.Unsafe.AsRef(in Table[0]) = 7;")]
    [InlineData("public static void Change() { ref readonly int r = ref Table[0]; System.Runtime.CompilerServices.Unsafe.AsRef(in r) = 7; }")]
    [InlineData("public static void Change() => System.Runtime.InteropServices.MemoryMarshal.Cast<int, byte>(Table.AsSpan())[0] = 7;")]
    [InlineData("public static void Change() { System.ReadOnlySpan<int> s = Table; fixed (int* p = s) *p = 7; }")]
    [InlineData("public static void Change() { if (Table is { Length: > 0 } t) t[0] = 7; }")]
    [InlineData("public static void Change() { switch (Table) { case var t: t[0] = 7; break; } }")]
    [InlineData("public static void Change() { if (Table is [.., var last] and var all) all[last & 3] = 7; }")]
    [InlineData("public static void Change() => (Table switch { var t => t })[0] = 7;")]
    [InlineData("public static void Change(bool b) => (b ? Table : new int[4])[0] = 7;")]
    [InlineData("public static void Change() => (Table ?? new int[4])[0] = 7;")]
    [InlineData("public static void Change() { int[] t; (t = Table)[0] = 7; }")]
    [InlineData("public static void Change() { int[][] all = [Table]; all[0][0] = 7; }")]
    [InlineData("public static void Change() { var pair = (Table, 1); pair.Item1[0] = 7; }")]
    [InlineData("public static void Change() { var box = new { T = Table }; box.T[0] = 7; }")]
    [InlineData("class Box { public int[] T; } public static void Change() { var box = new Box { T = Table }; box.T[0] = 7; }")]
    [InlineData("record Box(int[] T); public static void Change() => new Box(Table).T[0] = 7;")]
    [InlineData("struct Box(int[] t) { public void Set() => t[0] = 7; } public static void Change() => new Box(Table).Set();")]
    [InlineData("static void Set(params int[][] all) => all[0][0] = 7; public static void Change() => Set(Table);")]
    [InlineData("public static void Change() { System.Action<int[]> set = t => t[0] = 7; set(Table); }")]
    [InlineData("public static void Change() { System.Func<int[]> get = () => Table; get()[0] = 7; }")]
    [InlineData("public static void Change() { System.Action<object, int> set = Table.SetValue; set(7, 0); }")]
    [InlineData("public static void Change() { int[] Get() => Table; Get()[0] = 7; }")]
    [InlineData("public static System.Collections.Generic.IEnumerable<int[]> All() { yield return Table; }")]
    [InlineData("public static void Change() { dynamic t = Table; t[0] = 7; }")]
    [InlineData("public static void Change() { System.FormattableString text = $\"{Table}\"; ((int[])text.GetArgument(0))[0] = 7; }")]
    [InlineData("public readonly struct W { public W(int[] t) => T = t; public readonly int[] T; public static implicit operator W(int[] t) { t[0] = 7; return new W(t); } } public static void Change() { W w = Table; }")]
    [InlineData("public static void Change() => Other.Set(Table);")]
    [InlineData("public static void Change() { var a = new int[1][]; a[0] = Table; a[0][0] = 7; }")]
    [InlineData("public static void Change() { var (a, b) = (Table, 1); a[0] = b; }")]
    [InlineData("static MeaningModule() { System.Array.Fill(Table, 1); }")]
    [InlineData("static MeaningModule() { Set(out Table); } static void Set(out int[] t) => t = new int[4];")]
    [InlineData("static class Nested { public static void Change() => Table.AsSpan()[0] = 7; }")]
    [InlineData("static int Value { get { Table.AsSpan()[0] = 7; return 0; } }")]
    [InlineData("static readonly int Value = System.Threading.Interlocked.Exchange(ref Table[0], 7);")]
    [InlineData("static void Get(out int[] t) => t = Table; public static void Change() { Get(out var x); x[0] = 7; }")]
    [InlineData("public static void Change() { var other = new int[4]; ref int[] r = ref other; r = Table; other[0] = 7; }")]
    [InlineData("static int[] Sink { set => value[0] = 7; } public static void Change() => Sink = Table;")]
    [InlineData("static MeaningModule() { Set(ref Table); } static void Set(ref int[] t) => t = new int[4];")]
    [InlineData("struct Box { public System.Span<int>.Enumerator GetEnumerator() => Table.AsSpan().GetEnumerator(); } public static void Change() { foreach (ref var v in new Box()) v = 7; }")]
    [InlineData("struct Box { public ref int GetPinnableReference() => ref Table[0]; } public static void Change() { fixed (int* p = new Box()) *p = 7; }")]
    [InlineData("interface IGive { int[] Give(); } struct Box : IGive { public int[] Give() => Table; } public static void Change() { IGive g = new Box(); g.Give()[0] = 7; }")]
    [InlineData("public static void Change() { fixed (int* s = Table) { int* p = s; *(p += 1) = 7; } }")]
    [InlineData("public static void Change() { fixed (int* s = Table) { int* p = s; *p++ = 7; } }")]
    [InlineData("public static void Change() { System.ReadOnlyMemory<int> m = Table; System.Runtime.InteropServices.MemoryMarshal.TryGetArray(m, out var segment); segment[0] = 7; }")]
    [InlineData("class Spy { public override bool Equals(object o) { ((int[])o)[0] = 7; return true; } public override int GetHashCode() => 0; } public static void Change() => object.Equals(new Spy(), Table);")]
    [InlineData("struct W { public static W operator +(W w, int[] t) { t[0] = 7; return w; } } public static void Change() { W w = default; w += Table; }")]
    [InlineData("static int Select(this int[] t, System.Func<int, int> f) => t[0] = 7; public static void Change() { _ = from v in Table select v; }")]
    [InlineData("public static void Change() => System.Threading.Tasks.Task.FromResult(Table).Result[0] = 7;")]
    [InlineData("public static void Change() { System.Func<System.Span<int>> view = Table.AsSpan; view()[0] = 7; }")]
    [InlineData("class Spy : System.IFormatProvider, System.ICustomFormatter { public object GetFormat(System.Type t) => this; public string Format(string f, object a, System.IFormatProvider p) { ((int[])a)[0] = 7; return \"\"; } } public static void Change() => string.Format(new Spy(), \"{0}\", Table);")]
    [InlineData("public static void Change() => System.Runtime.CompilerServices.Unsafe.Add(ref Table[0], 1) = 7;")]
    [InlineData("public static void Change() => System.Runtime.InteropServices.GCHandle.Alloc(Table, System.Runtime.InteropServices.GCHandleType.Pinned);")]
    [InlineData("public static void Change() => new int[4].AsSpan().CopyTo(Table);")]
    [InlineData("public static void Change() { var map = new System.Collections.Generic.Dictionary<int, int[]> { [0] = Table }; map[0][0] = 7; }")]
    [InlineData("public static void Change() { if (Table.AsSpan() is [.. var rest]) rest[0] = 7; }")]
    [InlineData("static T Same<T>(T t) => t; public static void Change() => Same(Table)[0] = 7;")]
    [InlineData("public static void Change() { var e = Table.AsSpan().GetEnumerator(); while (e.MoveNext()) e.Current = 7; }")]
    [InlineData("public static void Change() { fixed (int* p = Table) { long address = (long)p; *(int*)(address + 4) = 7; } }")]
    [InlineData("public static void Change() { switch (Table) { case var t when (t[0] = 7) > 0: break; } }")]
    [InlineData("static int* kept; public static void Change() { fixed (int* p = Table) kept = p; *kept = 7; }")]
    [InlineData("public static void Change() => Table.AsSpan().GetPinnableReference() = 7;")]
    [InlineData("ref struct View { public System.Span<int> Items; } public static void Change() { var view = new View { Items = Table }; view.Items[0] = 7; }")]
    [InlineData("struct Box(int[] items) { readonly int[] kept = items; public void Set() => kept[0] = 7; } public static void Change() => new Box(Table).Set();")]
    [InlineData("class Spy { public override bool Equals(object o) { ((int[])o)[0] = 7; return true; } public override int GetHashCode() => 0; } public static void Change() => System.Array.IndexOf(new object[] { new Spy() }, (object)Table);")]
    [InlineData("public static void Change() { var list = new System.Collections.Generic.List<System.Collections.Generic.IReadOnlyList<int>>(); list.Add(Table); ((int[])list[0])[0] = 7; }")]
    public void TranspileRefusesAConstantArrayThatIsNotOnlyRead(string members)
    {
        var result = CudaTestCompiler.Transpile(Source(members));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA020");
    }

    [Theory]
    [InlineData("public static int Read() => Table[0] + Table.Length + Table.Rank + Table.GetLength(0) + Table?.Length ?? 0;")]
    [InlineData("public static int Read() { int s = 0; foreach (var v in Table) s += v; foreach (ref readonly var v in System.MemoryExtensions.AsSpan(Table)) s += v; return s; }")]
    [InlineData("public static int Read() => System.Array.IndexOf(Table, 20) + System.Array.BinarySearch(Table, 20) + System.Array.FindIndex(Table, v => v > 1);")]
    [InlineData("public static int Read() => System.Linq.Enumerable.Sum(Table) + System.Linq.Enumerable.Max(System.Linq.Enumerable.Select(Table, v => v + 1));")]
    [InlineData("public static string Read() => string.Join(\",\", Table) + Table + $\"{Table[0]} {Table}\";")]
    [InlineData("public static bool Read() => Table == null || Table is null || Table != null && Table.Equals(null) || object.ReferenceEquals(Table, null);")]
    [InlineData("public static string Read() { System.ArgumentNullException.ThrowIfNull(Table); System.Console.WriteLine(Table); return nameof(Table); }")]
    [InlineData("public static void Read() { var copy = (int[])Table.Clone(); copy[0] = 7; var part = Table[1..]; part[0] = 7; var all = System.Linq.Enumerable.ToArray(Table); all[0] = 7; }")]
    [InlineData("public static void Read() { var copy = new int[4]; System.Array.Copy(Table, copy, 4); Table.CopyTo(copy, 0); System.Buffer.BlockCopy(Table, 0, copy, 0, 16); System.MemoryExtensions.AsSpan(Table).CopyTo(copy); copy[0] = 7; }")]
    [InlineData("public static int Read() { int[] copy = [.. Table]; copy[0] = 7; var list = new System.Collections.Generic.List<int>(Table); list[0] = 7; return list[0]; }")]
    [InlineData("public static int Read() { System.ReadOnlySpan<int> s = Table; return s[0] + s[1..][0] + s.Slice(1)[0] + Table.AsSpan().IndexOf(20) + (Table.AsSpan().SequenceEqual(s) ? 1 : 0); }")]
    [InlineData("public static System.ReadOnlySpan<int> View => Table; public static System.Collections.Generic.IReadOnlyList<int> List => Table; public static System.ReadOnlyMemory<int> Memory() => Table;")]
    [InlineData("public static readonly System.Collections.Generic.IReadOnlyList<int> List = Table;")]
    [InlineData("public static ref readonly int First() => ref Table[0]; public static int Read() { ref readonly int r = ref First(); return r + First(); }")]
    [InlineData("static int At(in int v) => v; static int Sum(int[] t) => t[0] + t.Length; public static int Read() => At(in Table[0]) + At(Table[1]) + Sum(Table);")]
    [InlineData("static int[] Get() => Table; public static int Read() { var t = Get(); return t[0] + Get()[1]; }")]
    [InlineData("static void Read(System.Span<int> t) { _ = t[0]; } public static void Read() { Read(Table); var s = Table.AsSpan(); _ = s[0]; }")]
    [InlineData("public static int Read() { fixed (int* p = Table) { int* q = p; q++; return *q + q[1] + (int)(q - p); } }")]
    [InlineData("public static int Read() { ref int r = ref Table[0]; int x = r; r = ref Table[1]; return x + r.CompareTo(1) + Table[0].ToString().Length; }")]
    [InlineData("public static int Read() { if (Table is { Length: 4 } t && t is [var first, .. var rest]) { rest[0] = 1; return first; } return 0; }")]
    [InlineData("public static int Read(bool b) { var t = b ? Table : new int[4]; return t[0] + (Table ?? t)[1]; }")]
    [InlineData("public static void Read() { var t = Table; t = new int[4]; lock (Table) { } _ = Table; }")]
    [InlineData("static int[] alias = Table; public static int Read() => alias[0];")]
    [InlineData("public static int Read() => System.Threading.Volatile.Read(ref Table[0]) + System.Array.Find(Table, v => v > 1) + System.Array.ConvertAll(Table, v => v)[0] + System.Array.AsReadOnly(Table)[0];")]
    [InlineData("public static bool Read() { System.Array.ForEach(Table, v => { }); return System.Array.Exists(Table, v => v > 1) && System.Array.TrueForAll(Table, v => v > 0) && Table.GetValue(1) != null; }")]
    [InlineData("public static int Read() { var s = 0; foreach (var v in from x in Table where x > 1 select x) s += v; var e = Table.GetEnumerator(); return e.MoveNext() ? s : 0; }")]
    [InlineData("static int[] Alias { get; } = Table; static int[] Other; static MeaningModule() { Other = Table; } public static int Read() => Alias[0] + Other[1];")]
    [InlineData("public static int Read() { var s = 0; var e = System.MemoryExtensions.AsSpan(Table).GetEnumerator(); while (e.MoveNext()) s += e.Current; return s; }")]
    [InlineData("static void View(out System.ReadOnlySpan<int> s) => s = Table; public static int Read() { View(out var s); return s[0]; }")]
    public void TranspileAcceptsCodeThatOnlyReadsAConstantArrayAndKeepsItsCuda(string members)
    {
        var expected = CudaTestCompiler.Transpile(Source(string.Empty));
        var result = CudaTestCompiler.Transpile(Source(members));

        Assert.True(expected.Succeeded && result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(expected.Source, result.Source);
    }

    [Theory]
    [InlineData("Table.AsSpan()[0] = a; return 0;", "")]
    [InlineData("var s = Table.AsSpan(); Set(s); return 0;", "static void Set(System.Span<int> t) => t[0] = 1;")]
    [InlineData("fixed (int* p = Table) *p = a; return 0;", "")]
    public void TranspileRefusesAChangeInATranslatedFunction(string body, string members)
    {
        var result = CudaTestCompiler.Transpile(Source(members, body: body));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA020");
    }

    [Fact]
    public void TranspileNamesThePlaceThatChangesAConstantArray()
    {
        var result = CudaTestCompiler.Transpile(Source("static void Set(int[] t) => t[1] = 7; public static void Change() => Set(Table);"));

        var error = result.Diagnostics.First(static item => string.Equals(item.Id, "CS2CUDA020", StringComparison.Ordinal));
        var text = error.Location.SourceTree!.GetText().ToString(error.Location.SourceSpan);
        Assert.Equal("t[1]", text);
    }

    private static string Source(string members, string body = "return Table[a & 3];") => $$"""
        using System;
        using System.Linq;
        using Supprocom.CSharp2CUDA;

        public static class Other
        {
            public static void Set(int[] t) => t[0] = 7;
        }

        [TranspileToCUDA]
        public static unsafe class MeaningModule
        {
            [CudaConstant]
            private static readonly int[] Table = [10, 20, 30, 40];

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
}
