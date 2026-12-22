using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// ++, --, +=, -=, + and - on pointers, with int, uint, long and ulong offsets.
// The expected value of every case is produced by the C# method itself, compiled and run by the test.
// Positions are compared through the values read there, or as address differences; never as addresses.
public sealed class CudaPointerArithmeticTests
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
        var result = CudaTestCompiler.Transpile(ModuleSource(name));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
    }

    [CudaTheory]
    [MemberData(nameof(CaseNames))]
    public void CudaGivesTheValueManagedCodeGives(string name)
    {
        var source = ModuleSource(name);
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        var managed = LoadManaged(source);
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

    private static MethodInfo LoadManaged(string source)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);
        using var stream = new MemoryStream();
        var emit = compilation.Emit(stream);
        Assert.True(emit.Success, FormatDiagnostics(emit.Diagnostics.Where(static d => d.Severity == DiagnosticSeverity.Error)));
        stream.Position = 0;
        var context = new AssemblyLoadContext(null, isCollectible: true);
        var assembly = context.LoadFromStream(stream);
        var type = assembly.GetType("PointerModule", throwOnError: true)!;
        return type.GetMethod("Case", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)!;
    }

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic => diagnostic.ToString()));

    private const string ModuleTemplate = """
            using System;
            using Supprocom.CSharp2CUDA;

            internal struct Tri
            {
                public int A;
                public int B;
                public int C;
            }

            internal unsafe struct Holder
            {
                public int* P;
                public int* Field;
                public int* Auto { get; set; }
                public int* Wrapped { get => Field; set => Field = value; }

                public void Advance(int n)
                {
                    this.P += n;
                    P++;
                    --this.Auto;
                    Auto += n;
                    Wrapped -= 1;
                    ++this.Wrapped;
                    this.Wrapped += n;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class PointerModule
            {
                [CudaDevice]
                private static int** Next(int** items, ref int k) => items + k++;

                [CudaDevice]
                private static int Move(ref int* p)
                {
                    p = p + 5;
                    return 2;
                }

                [CudaDevice]
                private static int Step([CudaReadOnly] ref int* p)
                {
                    p += 1;
                    return 3;
                }

                [CudaDevice]
                private static int First([CudaReadOnly] int* x, int d) => *x * 10 + d;

                [CudaDevice]
                private static int Sum([CudaReadOnly] int* p, [CudaReadOnly] int* end)
                {
                    int sum = 0;
                    while (p != end)
                        sum = sum * 31 + *p++;
                    return sum;
                }

                [CudaDevice]
                private static int Walk([CudaReadOnly] int* p)
                {
                    p++;
                    ++p;
                    p += 3;
                    p--;
                    --p;
                    p -= 1;
                    int r = *p;
                    r = r * 31 + *p++;
                    r = r * 31 + *++p;
                    r = r * 31 + *p--;
                    r = r * 31 + *--p;
                    r = r * 31 + *(p += 4);
                    r = r * 31 + *(p -= 2);
                    r = r * 31 + *(p - 1);
                    r = r * 31 + *(p = p + 1);
                    r = r * 31 + First(p++, Step(ref p));
                    r = r * 31 + First(p, Step(ref p));
                    return r * 31 + *p;
                }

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

    private static string ModuleSource(string name)
    {
        var body = Cases.Single(item => string.Equals(item.Name, name, StringComparison.Ordinal)).Body;
        return ModuleTemplate.Replace("{{body}}", body, StringComparison.Ordinal);
    }

    // Every form on one element type; READ(x) is the int value read through the pointer x.
    private static string Forms(string type, string set, Func<string, string> read) => $$"""
        {{type}}* s = stackalloc {{type}}[64];
        for (int k = 0; k < 64; k++) { {{set}}; }
        {{type}}* p = s + 20;
        int n = b;
        uint u = (uint)(a & 3);
        long l = b - 1;
        ulong w = unchecked((ulong)(long)b);
        int r = a;
        r = r * 31 + {{read("(p++)")}}; r = r * 31 + {{read("p")}};
        r = r * 31 + {{read("(++p)")}}; r = r * 31 + {{read("p")}};
        r = r * 31 + {{read("(p--)")}}; r = r * 31 + {{read("p")}};
        r = r * 31 + {{read("(--p)")}}; r = r * 31 + {{read("p")}};
        p++; ++p; p--; --p; r = r * 31 + {{read("p")}};
        r = r * 31 + {{read("(p += n)")}}; r = r * 31 + {{read("(p -= n)")}};
        p += u; r = r * 31 + {{read("p")}}; p -= u; r = r * 31 + {{read("p")}};
        p += l; r = r * 31 + {{read("p")}}; p -= l; r = r * 31 + {{read("p")}};
        p += w; r = r * 31 + {{read("p")}}; p -= w; r = r * 31 + {{read("p")}};
        p += 0; p -= 0; p += -3; p -= -2; r = r * 31 + {{read("p")}};
        r = r * 31 + {{read("(p + n)")}} + {{read("(n + p)")}} * 3 + {{read("(p - n)")}} * 5;
        r = r * 31 + {{read("(p + u)")}} + {{read("(u + p)")}} * 3 + {{read("(p - u)")}} * 5;
        r = r * 31 + {{read("(p + l)")}} + {{read("(l + p)")}} * 3 + {{read("(p - l)")}} * 5;
        r = r * 31 + {{read("(p + w)")}} + {{read("(w + p)")}} * 3 + {{read("(p - w)")}} * 5;
        int count = 0;
        {{type}}* end = p + (a & 7);
        while (p != end) { count = count * 31 + {{read("(p++)")}}; }
        return r * 31 + count;
        """;

    private static string Distances(string type) => $$"""
        {{type}}* s = stackalloc {{type}}[4];
        s[0] = 0;
        uint u = 0x90000000u + (uint)(a & 3);
        long l = b * 0x100000000L;
        ulong w = unchecked((ulong)(long)(b - 2));
        int n = b - 1;
        {{type}}* q = s;
        long r = 0;
        q = s + u; r = r * 31 + ((long)q - (long)s);
        q = u + s; r = r * 31 + ((long)q - (long)s);
        q = s - u; r = r * 31 + ((long)q - (long)s);
        q = s; q += u; r = r * 31 + ((long)q - (long)s);
        q -= u; r = r * 31 + ((long)q - (long)s);
        q = s + l; r = r * 31 + ((long)q - (long)s);
        q = s - l; r = r * 31 + ((long)q - (long)s);
        q = s + w; r = r * 31 + ((long)q - (long)s);
        q = s - w; r = r * 31 + ((long)q - (long)s);
        q = s + n; r = r * 31 + ((long)q - (long)s);
        q = s - n; r = r * 31 + ((long)q - (long)s);
        q = s + int.MinValue; r = r * 31 + ((long)q - (long)s);
        q = s - int.MinValue; r = r * 31 + ((long)q - (long)s);
        return unchecked((int)r) ^ unchecked((int)(r >> 32));
        """;

    private const string Items =
        "int* s = stackalloc int[64]; for (int k = 0; k < 64; k++) s[k] = k * 3 + 1;\n";

    // The pointer fields are set through their address, and the auto-property from a field: assigning a pointer
    // into local storage to a field or property directly is refused as an escape of that storage.
    private const string Holders =
        Items +
        "Holder* h = stackalloc Holder[4];\n" +
        "for (int k = 0; k < 4; k++) { int** slot = &h[k].Field; *slot = s + 12 + k * 8; " +
        "h[k].Auto = h[k].Field + 4; h[k].P = h[k].Field - 4; }\n";

    private static readonly (string Name, string Body)[] Cases =
    [
        ("forms_byte", Forms("byte", "s[k] = (byte)(k * 3 + 1)", static x => $"(int)(*{x})")),
        ("forms_int", Forms("int", "s[k] = k * 3 + 1", static x => $"(*{x})")),
        ("forms_long", Forms("long", "s[k] = k * 3 + 1", static x => $"(int)(*{x})")),
        ("forms_twelve_byte_struct",
            Forms("Tri", "s[k].A = k * 3 + 1; s[k].B = k; s[k].C = -k", static x => $"({x}->A)")),
        ("distances_byte", Distances("byte")),
        ("distances_int", Distances("int")),
        ("p_is_read_before_the_offset_is_evaluated", Items + """
            int* p = s + 4;
            p += Move(ref p);
            int r = *p;
            p -= Move(ref p);
            r = r * 31 + *p;
            int* q = p + Move(ref p);
            return r * 31 * 31 + *q * 31 + *p;
            """),
        ("target_is_evaluated_once_through_an_index", Holders + """
            h[0].Advance(0);
            int i = a & 1;
            int r = *h[i++].P++;
            r = r * 31 + i;
            r = r * 31 + *++h[i++].P;
            r = r * 31 + i;
            h[i++].P += b;
            r = r * 31 + i;
            for (int k = 0; k < 4; k++) r = r * 31 + *h[k].P;
            return r;
            """),
        ("target_is_evaluated_once_through_a_pointer_to_pointer", Items + """
            int** items = stackalloc int*[4];
            for (int k = 0; k < 4; k++) items[k] = s + 10 * k + 10;
            int j = a & 1;
            *Next(items, ref j) += 2;
            int r = j;
            (*Next(items, ref j))++;
            r = r * 31 + j;
            r = r * 31 + *items[j++]--;
            r = r * 31 + j;
            for (int k = 0; k < 4; k++) r = r * 31 + *items[k];
            return r;
            """),
        ("fields_and_properties", Holders + """
            Holder* q = h + 1;
            int r = a;
            r = r * 31 + *q->P++; r = r * 31 + *++q->P; r = r * 31 + *q->P--; r = r * 31 + *--q->P;
            q->P += b; r = r * 31 + *q->P; q->P -= b; r = r * 31 + *q->P;
            r = r * 31 + *q->Auto++; r = r * 31 + *++q->Auto; r = r * 31 + *q->Auto--; r = r * 31 + *--q->Auto;
            q->Auto += b; r = r * 31 + *q->Auto; q->Auto -= b; r = r * 31 + *q->Auto;
            r = r * 31 + *q->Wrapped++; r = r * 31 + *++q->Wrapped; r = r * 31 + *q->Wrapped--; r = r * 31 + *--q->Wrapped;
            q->Wrapped += b; r = r * 31 + *q->Wrapped; q->Wrapped -= b; r = r * 31 + *q->Wrapped;
            (*q).Advance(b);
            r = r * 31 + *q->P; r = r * 31 + *q->Auto; r = r * 31 + *q->Wrapped;
            Holder v = *q;
            v.P++; v.P += b; v.Auto--; v.Wrapped += 2;
            return ((r * 31 + *v.P) * 31 + *v.Auto) * 31 + *v.Wrapped;
            """),
        ("read_only_pointers", Items + """
            return Walk(s + (a & 7)) * 31 + Sum(s, s + (a & 7));
            """),
    ];
}
