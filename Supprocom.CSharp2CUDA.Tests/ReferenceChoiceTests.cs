using System.Collections.Immutable;
using System.Reflection;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.Compilation;

namespace Supprocom.CSharp2CUDA.Tests;

/// <summary>
/// The files entry reads a module against the platform assemblies its text can reach, chosen before the compiler reads
/// anything. Whatever the text does, that has to give what reading against every platform assembly gives.
/// </summary>
public sealed class ReferenceChoiceTests
{
    private const string FarLibrary = """
        namespace Far.Away { public class Thing { } }
        """;

    // The same namespace from a second assembly, so that a test can tell what chose it: a name, or the namespace.
    private const string FarExtensionsLibrary = """
        namespace Far.Away
        {
            public static class Extensions { public static int Twice(this int value) => value * 2; }
            public static class Blocks { extension(int value) { public int Half => value / 2; public static int Zero => 0; } }
            public static class Plain { public static int NoExtension(int value) => value; }
        }
        """;

    private const string NearLibrary = """
        namespace Near { public class Uses { public Far.Away.Thing? Thing; } }
        """;

    private const string OperatorLibrary = """
        namespace Hidden.Place
        {
            public struct Value { }
            public static class Operators { extension(Value) { public static Value operator +(Value a, Value b) => a; } }
        }
        """;

    private const string NearLibrary = """
        namespace Near { public class Uses { public Far.Away.Thing? Thing; } }
        """;

    /// <summary>Programs written to reach an assembly in a way that a test of names could miss.</summary>
    public static readonly TheoryData<string, string> Programs = new()
    {
        { "uri", """
            using System;
            class C { Uri? u; Console? x; void M() { Console.WriteLine(u); } }
            """ },
        { "numerics", """
            using System.Numerics;
            class C { BigInteger a; Complex b; Vector3 c; }
            """ },
        { "attribute", """
            using System.ComponentModel;
            [Description("x")] class C { [Browsable(false)] public int P { get; set; } }
            """ },
        { "namespace-only", """
            using System.Net.Http;
            using System.Xml;
            using System.Text.Json.Serialization;
            class C { }
            """ },
        { "extensions", """
            using System.Linq;
            using System.Collections.Generic;
            using System.Collections.Immutable;
            class C {
                int M(int[] a, Dictionary<int, int> d) => a.AsParallel().Sum() + d.GetValueOrDefault(1) + a.ToImmutableArray().Length + a.AsQueryable().Count();
            }
            """ },
        { "internal-type", """
            using System;
            class C { object o = typeof(SR); object p = typeof(ThrowHelper); object q = typeof(Interop); }
            """ },
        { "ambiguous", """
            using System.Threading;
            using System.Timers;
            class C { Timer? t; }
            """ },
        { "dynamic", """
            class C { dynamic d = 1; int M() { d.Foo(); return d + 1; } }
            """ },
        { "expression-tree", """
            using System;
            using System.Linq.Expressions;
            class C { Expression<Func<int, int>> e = x => x + 1; }
            """ },
        { "collection-expressions", """
            using System;
            using System.Collections.Generic;
            using System.Collections.Immutable;
            class C {
                ImmutableArray<int> a = [1, 2, 3];
                int[] M(IEnumerable<int> e, List<int> l, ReadOnlySpan<int> s) { int[] b = [.. e, .. l, .. s]; List<int> c = [.. e]; Span<int> d = [1, 2]; IReadOnlyList<int> r = [.. b]; return [.. c, d[0], r[0]]; }
            }
            """ },
        { "constructs", """
            using System;
            using System.Collections.Generic;
            using System.Threading;
            using System.Threading.Tasks;
            record R(int A, string B);
            record struct S(int X) { public required int Y { get; init; } }
            interface IAdd<T> where T : IAdd<T> { static abstract T operator +(T a, T b); }
            class C {
                readonly Lock gate = new();
                (int, string) T1() => (1, "a");
                async Task<int> A(IAsyncEnumerable<int> e) { var s = 0; await foreach (var x in e) s += x; await Task.Yield(); return s; }
                IEnumerable<int> I() { yield return 1; }
                async IAsyncEnumerable<int> AI() { yield return 1; await Task.Delay(1); }
                unsafe int M(int[] a, string t, object o, List<int> l) {
                    var (p, q) = T1(); var r = new R(1, "x") with { A = 2 }; var (ra, rb) = r;
                    lock (gate) { }
                    lock (this) { }
                    fixed (int* f = a) { }
                    fixed (char* ch = t) { }
                    Span<int> sp = stackalloc int[] { 1, 2, 3 };
                    var last = a[^1]; var mid = a[1..^1]; var sl = sp[..2]; var st = t[1..];
                    string msg = $"{p} {q,5:X} {last}"; FormattableString fs = $"{p}"; ReadOnlySpan<byte> u = "abc"u8;
                    var sw = o switch { int n when n > 1 => n, string { Length: > 2 } z => z.Length, [1, .., var e] => e, null => 0, _ => -1 };
                    using var ms = new System.IO.MemoryStream();
                    foreach (var x in a) { } foreach (var x in l) { } foreach (var x in sp) { } foreach (var c2 in t) { }
                    var d = new Dictionary<string, int> { ["a"] = 1, { "b", 2 } }; var li = new List<int> { 1, 2 };
                    int? nn = null; nn ??= 5; checked { nn += 1; }
                    Func<int, int> fn = static x => x * 2; var del = (int x) => x + 1; nint ni = 5; decimal dec = 1.5m * 2;
                    return p + ra + last + mid.Length + sl.Length + st.Length + msg.Length + u.Length + sw + (int)dec + fn(1) + del(2) + (int)ni + nameof(M).Length + d.Count + li.Count + fs.ArgumentCount;
                }
                static void P(params ReadOnlySpan<int> xs) { } static void Q() { P(1, 2, 3); }
            }
            static class E { extension(int x) { public int Twice => x * 2; public static int Zero => 0; } }
            [System.Runtime.CompilerServices.InlineArray(4)] struct B4 { int e; }
            """ },
        { "query", """
            using System.Linq;
            class C {
                int M(int[] a, IQueryable<int> q) { var r = from x in a where x > 1 orderby x select x * 2; var s = from x in q where x > 1 group x by x % 2 into g select g.Key; return r.Count() + s.Count(); }
            }
            """ },
        { "cref", """
            using System;
            /// <summary>See <see cref="Uri"/> and <see cref="System.Net.IPAddress"/> and <see cref="Nope"/>.</summary>
            public class C { }
            """ },
        { "alias", """
            using N = System.Net;
            using H = System.Net.Http.HttpClient;
            class C { N.IPAddress? a; global::System.Text.RegularExpressions.Regex? r; H? h; }
            """ },
        { "own-type-wins", """
            using System;
            namespace My { class Uri { } class C { Uri? u; } }
            """ },
        { "own-type-ambiguous", """
            using System;
            using My;
            namespace My { public class Uri { } }
            class C { Uri? u; }
            """ },
        { "better-extension", """
            using System.Linq;
            class C { int M(System.Collections.Immutable.ImmutableArray<int> a) => a.Select(x => x).Count() + a.First(); }
            """ },
        { "not-found", """
            using System;
            using System.Nope;
            class C { Nope? n; int M(int[] a) => a.NopeNope() + Math.Nope(1) + new Uri("x").Nope; }
            """ },
        { "inside-system", """
            namespace System.Net { class C { IPAddress? a; Http.HttpClient? h; Uri? u; } }
            namespace System { class D { Console? c; Net.IPAddress? a; } }
            """ },
        { "using-static", """
            using static System.Console;
            using static System.Linq.Enumerable;
            class C { void M(int[] a) { WriteLine(a.Sum() + Range(0, 3).Count()); } }
            """ },
        { "await-extension", """
            using System;
            using System.Threading.Tasks;
            class C { async Task M(Task<int> t, ValueTask v, IAsyncDisposable d, IDisposable e) { await t.ConfigureAwait(false); await v; await using (d) { } using (e) { } await Task.WhenAll(t); } }
            """ },
        { "kernel-like", """
            using System;
            using System.Numerics;
            using System.Runtime.InteropServices;
            using System.Runtime.CompilerServices;
            [StructLayout(LayoutKind.Sequential)] struct V { public float X, Y; public static V operator +(V a, V b) => new V { X = a.X + b.X, Y = a.Y + b.Y }; }
            static class K {
                [MethodImpl(MethodImplOptions.AggressiveInlining)] static float Len(V v) => MathF.Sqrt(v.X * v.X + v.Y * v.Y);
                public static void Run(Span<float> o, ReadOnlySpan<V> a, int n) { for (var i = 0; i < n; i++) o[i] = Len(a[i] + a[i]) + Math.Max(1, i) + Vector3.Dot(Vector3.One, Vector3.UnitX) + BitOperations.PopCount((uint)i) + Unsafe.SizeOf<V>(); }
            }
            """ },
        { "spreads", """
            using System;
            using System.Collections.Generic;
            class C {
                int[] M(IEnumerable<int> e, List<int> l, ReadOnlySpan<int> s, int[] a) { int[] b = [.. e, .. l, .. s]; List<int> c = [.. e]; IEnumerable<int> d = [.. a, 1]; IReadOnlyList<int> r = [.. b]; int[] f = [.. e]; return [.. c, .. d, r[0], .. f]; }
            }
            """ },
        { "dynamic-more", """
            using System.Collections.Generic;
            class C { List<dynamic> l = new(); object M(dynamic a, dynamic b) { l.Add(a); foreach (var x in a) { } return a.P[b] + a(b) + (int)a + new C { l = { a } }.l.Count; } }
            """ },
        { "query-no-linq", """
            class Q { public Q Select(System.Func<int, int> f) => this; public Q Where(System.Func<int, bool> f) => this; }
            class C { Q M(Q q) => from x in q where x > 1 select x * 2; }
            """ },
        { "foreach-await-patterns", """
            using System;
            using System.Threading.Tasks;
            class W { } 
            static class X { public static System.Collections.Generic.IEnumerator<int> GetEnumerator(this W w) { yield return 1; } public static System.Runtime.CompilerServices.TaskAwaiter GetAwaiter(this W w) => Task.CompletedTask.GetAwaiter(); public static void Deconstruct(this W w, out int a, out int b) { a = 1; b = 2; } public static void Add(this W w, int x) { } }
            class C : System.Collections.IEnumerable { public System.Collections.IEnumerator GetEnumerator() => throw new NotImplementedException();
                async Task<int> M(W w, int n) { foreach (var x in w) { } await w; var (a, b) = w; foreach (var y in n) { } await n; var (p, q) = n; return a + b; } }
            """ },
    };

    [Theory]
    [MemberData(nameof(Programs))]
    public void FilesGiveWhatEveryPlatformAssemblyGives(string name, string text)
    {
        var directory = Directory.CreateTempSubdirectory("csharp2cuda-references-");
        try
        {
            var path = Path.Combine(directory.FullName, name + ".cs");
            File.WriteAllText(path, text);

            var chosen = CudaTranspiler.TranspileFiles([path], null, WithoutCache());
            var all = CudaTranspiler.Transpile(CompileAgainstEveryPlatformAssembly(path, []), WithoutCache());

            Assert.Equal(Describe(all), Describe(chosen));
            Assert.Equal(all.Source, chosen.Source);
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public void AnAssemblyIsChosenOnlyWhenTheTextCanReachIt()
    {
        var farImage = Emit("Far", FarLibrary, [CoreLibrary()]);
        var extensionsImage = Emit("FarExtensions", FarExtensionsLibrary, [CoreLibrary()]);
        var nearImage = Emit("Near", NearLibrary, [CoreLibrary(), MetadataReference.CreateFromImage(farImage)]);
        var choice = new ReferenceChoice(
        [
            ReadNames(File.ReadAllBytes(typeof(object).Assembly.Location)),
            ReadNames(farImage),
            ReadNames(extensionsImage),
            ReadNames(nearImage),
        ]);

        // A name alone reaches nothing: its namespace has to be written too.
        AssertChosen(choice, [true, false, false, false], ["Thing"], []);
        AssertChosen(choice, [true, false, false, false], ["Away", "Thing"], []);
        // A type with its namespace. The namespace exists then, so its other assembly isn't needed.
        AssertChosen(choice, [true, true, false, false], ["Far", "Away", "Thing"], []);
        AssertChosen(choice, [true, false, true, false], ["Far", "Away", "Plain"], []);
        // A member of an extension class: a classic extension method, and the members of an extension block.
        AssertChosen(choice, [true, false, true, false], ["Far", "Away", "Twice"], []);
        AssertChosen(choice, [true, false, true, false], ["Far", "Away", "Half"], []);
        AssertChosen(choice, [true, false, true, false], ["Far", "Away", "Zero"], []);
        // A method of a class without extensions is reached only through its class, so its own name chooses nothing.
        // A namespace that the text names has to exist, though: the first assembly that declares it is taken.
        AssertChosen(choice, [true, true, false, false], ["Far", "Away", "NoExtension"], []);
        AssertChosen(choice, [true, true, false, false], ["Far"], []);
        // A chosen assembly brings what it refers to.
        AssertChosen(choice, [true, true, false, true], ["Near", "Uses"], []);
        AssertChosen(choice, [true, true, false, true], [], [3]);
    }

    [Fact]
    public void AnAssemblyThatAddsAnOperatorByExtensionIsAlwaysChosen()
    {
        // "a + b" writes no name that leads to an operator which an extension block adds.
        var image = Emit("Operators", OperatorLibrary, [CoreLibrary()]);
        var choice = new ReferenceChoice([ReadNames(File.ReadAllBytes(typeof(object).Assembly.Location)), ReadNames(image)]);

        AssertChosen(choice, [true, true], ["C", "a", "b"], []);
    }

    // The compiler finds a list of types by their full names, whatever the text says. Outside the core library that is
    // where a choice by the text's names could miss an assembly. "dynamic" needs Microsoft.CSharp and the call sites,
    // and has its own rule. An expression tree, a queryable and an immutable array are targets of a conversion: the
    // text names the type, or a chosen assembly refers to it. A spread may be written through Enumerable, which its
    // reading doesn't need. The programs "dynamic", "expression-tree", "collection-expressions" and "spreads" above
    // compare each of these with every platform assembly. A compiler that adds a type fails this test, and whoever
    // updates the list decides whether the choice needs a new rule.
    private const string TypesTheCompilerFindsByItself = """
        Microsoft.CSharp: Microsoft.CSharp.RuntimeBinder.Binder
        Microsoft.CSharp: Microsoft.CSharp.RuntimeBinder.CSharpArgumentInfo
        Microsoft.CSharp: Microsoft.CSharp.RuntimeBinder.CSharpArgumentInfoFlags
        Microsoft.CSharp: Microsoft.CSharp.RuntimeBinder.CSharpBinderFlags
        System.Collections.Immutable: System.Collections.Immutable.ImmutableArray`1
        System.Collections.Immutable: System.Runtime.InteropServices.ImmutableCollectionsMarshal
        System.ComponentModel.Primitives: System.ComponentModel.DesignerSerializationVisibilityAttribute
        System.Linq.Expressions: System.Linq.Expressions.BinaryExpression
        System.Linq.Expressions: System.Linq.Expressions.ConditionalExpression
        System.Linq.Expressions: System.Linq.Expressions.ConstantExpression
        System.Linq.Expressions: System.Linq.Expressions.DefaultExpression
        System.Linq.Expressions: System.Linq.Expressions.ElementInit
        System.Linq.Expressions: System.Linq.Expressions.Expression
        System.Linq.Expressions: System.Linq.Expressions.ExpressionType
        System.Linq.Expressions: System.Linq.Expressions.Expression`1
        System.Linq.Expressions: System.Linq.Expressions.InvocationExpression
        System.Linq.Expressions: System.Linq.Expressions.LambdaExpression
        System.Linq.Expressions: System.Linq.Expressions.ListInitExpression
        System.Linq.Expressions: System.Linq.Expressions.MemberAssignment
        System.Linq.Expressions: System.Linq.Expressions.MemberBinding
        System.Linq.Expressions: System.Linq.Expressions.MemberExpression
        System.Linq.Expressions: System.Linq.Expressions.MemberInitExpression
        System.Linq.Expressions: System.Linq.Expressions.MemberListBinding
        System.Linq.Expressions: System.Linq.Expressions.MemberMemberBinding
        System.Linq.Expressions: System.Linq.Expressions.MethodCallExpression
        System.Linq.Expressions: System.Linq.Expressions.NewArrayExpression
        System.Linq.Expressions: System.Linq.Expressions.NewExpression
        System.Linq.Expressions: System.Linq.Expressions.ParameterExpression
        System.Linq.Expressions: System.Linq.Expressions.TypeBinaryExpression
        System.Linq.Expressions: System.Linq.Expressions.UnaryExpression
        System.Linq.Expressions: System.Linq.IQueryable
        System.Linq.Expressions: System.Linq.IQueryable`1
        System.Linq.Expressions: System.Runtime.CompilerServices.CallSite
        System.Linq.Expressions: System.Runtime.CompilerServices.CallSiteBinder
        System.Linq.Expressions: System.Runtime.CompilerServices.CallSite`1
        System.Linq.Expressions: System.Runtime.CompilerServices.DynamicAttribute
        System.Linq: System.Linq.Enumerable
        System.ObjectModel: System.Collections.Specialized.INotifyCollectionChanged
        System.ObjectModel: System.ComponentModel.INotifyPropertyChanged
        System.Runtime.InteropServices: System.Runtime.CompilerServices.IDispatchConstantAttribute
        System.Runtime.InteropServices: System.Runtime.CompilerServices.IUnknownConstantAttribute
        System.Runtime.InteropServices: System.Runtime.InteropServices.ComAwareEventInfo
        """;

    private static readonly string[] OnlyVisualBasicNeeds = ["Microsoft.VisualBasic.Core", "System.Private.Xml.Linq"];

    [Fact]
    public void TheTypesTheCompilerFindsByItselfOutsideTheCoreLibraryAreTheKnownOnes()
    {
        var compilation = CSharpCompilation.Create("Empty", [], PlatformReferences());
        var coreLibrary = compilation.GetSpecialType(SpecialType.System_Object).ContainingAssembly;
        var found = new List<string>();
        foreach (var name in NamesTheCompilerFindsByItself())
        {
            var assembly = compilation.GetTypeByMetadataName(name)?.ContainingAssembly;
            if (assembly is not null &&
                !SymbolEqualityComparer.Default.Equals(assembly, coreLibrary) &&
                !OnlyVisualBasicNeeds.Contains(assembly.Name, StringComparer.Ordinal))
            {
                found.Add($"{assembly.Name}: {name}");
            }
        }

        Assert.Equal(
            TypesTheCompilerFindsByItself.ReplaceLineEndings("\n"),
            string.Join('\n', found.Order(StringComparer.Ordinal)));
    }

    // The compiler's own list, read from the compiler: the names of its enumeration WellKnownType.
    private static IEnumerable<string> NamesTheCompilerFindsByItself()
    {
        var compiler = typeof(Microsoft.CodeAnalysis.Compilation).Assembly;
        var kinds = compiler.GetType("Microsoft.CodeAnalysis.WellKnownType", throwOnError: true)!;
        var nameOf = compiler.GetType("Microsoft.CodeAnalysis.WellKnownTypes", throwOnError: true)!
            .GetMethod("GetMetadataName", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic, [kinds])!;
        foreach (var kind in Enum.GetValues(kinds))
        {
            string? name;
            try
            {
                name = nameOf.Invoke(null, [kind]) as string;
            }
            catch (TargetInvocationException)
            {
                // The enumeration's markers of its own range have no name.
                continue;
            }

            if (!string.IsNullOrEmpty(name))
                yield return name;
        }
    }

    [Fact]
    public void OnThePlatformATextThatNamesNothingGetsTheCoreLibraryAlone()
    {
        var names = PlatformPaths().Select(static path => ReadNames(File.ReadAllBytes(path))).ToImmutableArray();
        var choice = new ReferenceChoice(names);

        var chosen = Choose(choice, ["C", "M", "value"], []);

        var only = Assert.Single(Enumerable.Range(0, chosen.Length), index => chosen[index]);
        Assert.Equal(typeof(object).Assembly.GetName().Name, names[only].AssemblyName);
    }

    [Fact]
    public void ACallersReferenceBringsThePlatformAssembliesItRefersTo()
    {
        var directory = Directory.CreateTempSubdirectory("csharp2cuda-references-");
        try
        {
            var library = Path.Combine(directory.FullName, "JsonGiver.dll");
            File.WriteAllBytes(library, Emit(
                "JsonGiver",
                "public static class Giver { public static System.Text.Json.JsonDocument? Give() => null; }",
                PlatformReferences()));
            var path = Path.Combine(directory.FullName, "module.cs");
            File.WriteAllText(path, "class C { object? M() => Giver.Give()?.RootElement; }");

            var chosen = CudaTranspiler.TranspileFiles(
                [path],
                new CudaFileCompilationOptions { MetadataReferencePaths = [library] },
                WithoutCache());
            var all = CudaTranspiler.Transpile(CompileAgainstEveryPlatformAssembly(path, [library]), WithoutCache());

            Assert.DoesNotContain(chosen.Diagnostics, static diagnostic => string.Equals(diagnostic.Id, "CS0012", StringComparison.Ordinal));
            Assert.Equal(Describe(all), Describe(chosen));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public void AReferenceThatIsOnlyAModuleIsReportedByTheCompiler() =>
        AssertTheCompilerReports(
            "OnlyAModule.netmodule",
            Emit("OnlyAModule", "public class InModule { }", PlatformReferences(), OutputKind.NetModule));

    [Fact]
    public void AReferenceThatIsNoImageIsReportedByTheCompiler() =>
        AssertTheCompilerReports("NoImage.dll", Encoding.UTF8.GetBytes("This file is text."));

    // The files entry reads what a caller's reference refers to before the compiler sees it. A file it can't read
    // that way changes nothing: the compiler reports it, as it does when every platform assembly is given.
    private static void AssertTheCompilerReports(string fileName, byte[] content)
    {
        var directory = Directory.CreateTempSubdirectory("csharp2cuda-references-");
        try
        {
            var reference = Path.Combine(directory.FullName, fileName);
            File.WriteAllBytes(reference, content);
            var path = Path.Combine(directory.FullName, "module.cs");
            File.WriteAllText(path, "class C { }");

            var chosen = CudaTranspiler.TranspileFiles(
                [path],
                new CudaFileCompilationOptions { MetadataReferencePaths = [reference] },
                WithoutCache());
            var all = CudaTranspiler.Transpile(CompileAgainstEveryPlatformAssembly(path, [reference]), WithoutCache());

            Assert.Contains(all.Diagnostics, static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error);
            Assert.Equal(Describe(all), Describe(chosen));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    private static CudaTranspilationOptions WithoutCache() =>
        new() { Cache = new CudaTranspilationCache(maxMemoryEntries: 0) };

    private static string[] Describe(CudaTranspilationResult result) =>
        [.. result.Diagnostics.Select(static diagnostic => diagnostic.ToString())];

    // The compilation that the files entry would make if it chose nothing: every assembly of the platform.
    private static CSharpCompilation CompileAgainstEveryPlatformAssembly(string path, IEnumerable<string> callersReferences)
    {
        using var stream = File.OpenRead(path);
        var tree = CSharpSyntaxTree.ParseText(
            SourceText.From(stream, encoding: null),
            new CSharpParseOptions(LanguageVersion.CSharp14),
            path);
        return CSharpCompilation.Create(
            "Supprocom.CSharp2CUDA.Input",
            [tree],
            [.. PlatformReferences(), .. callersReferences.Select(static reference => MetadataReference.CreateFromFile(reference))],
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                optimizationLevel: OptimizationLevel.Release,
                checkOverflow: false,
                allowUnsafe: true,
                nullableContextOptions: NullableContextOptions.Enable,
                concurrentBuild: true));
    }

    private static ImmutableArray<MetadataReference> PlatformReferences() =>
        [.. PlatformPaths().Select(static path => MetadataReference.CreateFromFile(path))];

    // The runtime's own assemblies and ours, as the translator takes them.
    private static ImmutableArray<string> PlatformPaths()
    {
        var runtimeDirectory = Path.GetDirectoryName(typeof(object).Assembly.Location);
        var trusted = AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") as string
            ?? throw new InvalidOperationException("This host names no platform assemblies.");
        return
        [
            .. trusted.Split(Path.PathSeparator)
                .Where(path => string.Equals(Path.GetDirectoryName(path), runtimeDirectory, StringComparison.Ordinal))
                .Distinct(StringComparer.Ordinal),
            typeof(TranspileToCUDAAttribute).Assembly.Location,
        ];
    }

    private static MetadataReference CoreLibrary() => MetadataReference.CreateFromFile(typeof(object).Assembly.Location);

    private static void AssertChosen(
        ReferenceChoice choice,
        ReadOnlySpan<bool> expected,
        ReadOnlySpan<string> identifiers,
        ReadOnlySpan<int> always) =>
        Assert.Equal(expected.ToArray(), Choose(choice, identifiers, always));

    private static bool[] Choose(ReferenceChoice choice, ReadOnlySpan<string> identifiers, ReadOnlySpan<int> always) =>
        choice.Choose(new HashSet<string>(identifiers.ToArray(), StringComparer.Ordinal), always.ToArray());

    private static byte[] Emit(
        string assemblyName,
        string text,
        IEnumerable<MetadataReference> references,
        OutputKind kind = OutputKind.DynamicallyLinkedLibrary)
    {
        var compilation = CSharpCompilation.Create(
            assemblyName,
            [CSharpSyntaxTree.ParseText(SourceText.From(text, Encoding.UTF8), new CSharpParseOptions(LanguageVersion.CSharp14))],
            references,
            new CSharpCompilationOptions(kind, nullableContextOptions: NullableContextOptions.Enable));
        using var image = new MemoryStream();
        var emitted = compilation.Emit(image);
        Assert.True(emitted.Success, string.Join(Environment.NewLine, emitted.Diagnostics));
        return image.ToArray();
    }

    private static ReferenceNames ReadNames(byte[] image)
    {
        using var reader = new PEReader([.. image]);
        return ReferenceNames.Read(reader.GetMetadataReader());
    }
}
