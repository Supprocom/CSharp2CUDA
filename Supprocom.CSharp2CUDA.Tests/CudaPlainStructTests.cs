using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The expected CUDA of each case is in Translations/CudaPlainStructTests.txt.
public sealed class CudaPlainStructTests
{
    private const string NestedInitializer = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            private struct In { public int A; public int B; }

            private struct Out { public In I; }

            [CudaGlobal]
            private static void Run(int* output)
            {
                var value = new Out { I = { A = output[1] } };
                output[0] = value.I.A + value.I.B;
            }
        }
        """;

    private const string StaticReadOnly = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            private struct Counter { public int N; public void Bump() => N++; }

            private static readonly Counter Fixed;

            [CudaGlobal]
            private static void Run(int* output)
            {
                Fixed.Bump();
                output[0] = Fixed.N;
            }
        }
        """;

    private const string Constraint = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            private interface IBump { void Bump(); }

            private struct Counter : IBump { public int N; public void Bump() => N++; }

            private static void Twice<T>(ref T value) where T : unmanaged, IBump
            {
                value.Bump();
                value.Bump();
            }

            [CudaGlobal]
            private static void Run(int* output)
            {
                Counter counter = default;
                Twice(ref counter);
                output[0] = counter.N;
            }
        }
        """;

    private const string BoolCompound = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            [CudaGlobal]
            private static void Run(int* output)
            {
                bool flag = false;
                flag |= true;
                flag &= output[1] > 0;
                flag ^= true;
                output[0] = flag ? 1 : 0;
            }
        }
        """;

    private const string ChainedConstructor = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            private struct Pair
            {
                public int A;
                public int B;

                public Pair(int a) : this(a, 2) { }

                public Pair(int a, int b)
                {
                    A = a;
                    B = b;
                }
            }

            [CudaGlobal]
            private static void Run(int* output)
            {
                var pair = new Pair(output[1]);
                output[0] = pair.A + pair.B;
            }
        }
        """;

    private const string Initializers = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            private struct Pair
            {
                public int A = 5;

                public int B { get; set; } = 7;

                public Pair() { }
            }

            [CudaGlobal]
            private static void Run(int* output)
            {
                var pair = new Pair();
                Pair zero = default;
                output[0] = pair.A + pair.B + zero.A;
            }
        }
        """;

    private static readonly string[] Names =
        ["NestedInitializer", "StaticReadOnly", "Constraint", "BoolCompound", "ChainedConstructor", "Initializers"];

    [Theory]
    [InlineData("NestedInitializer", NestedInitializer)]
    [InlineData("StaticReadOnly", StaticReadOnly)]
    [InlineData("Constraint", Constraint)]
    [InlineData("BoolCompound", BoolCompound)]
    [InlineData("ChainedConstructor", ChainedConstructor)]
    [InlineData("Initializers", Initializers)]
    public void OrdinaryCSharpOfAStructIsTranslated(string name, string csharp) =>
        CudaTranslationPairs.AssertPair(nameof(CudaPlainStructTests), name, csharp, CudaTestCompiler.Transpile(csharp));

    [Fact]
    public void EveryPairIsUsed() =>
        CudaTranslationPairs.AssertEveryPairIsUsed(nameof(CudaPlainStructTests), Names);
}
