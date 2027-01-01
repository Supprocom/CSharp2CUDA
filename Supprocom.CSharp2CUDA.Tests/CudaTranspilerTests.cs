using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaTranspilerTests
{
    [Theory]
    [InlineData("Advanced")]
    [InlineData("Complex")]
    [InlineData("DeviceDispatch")]
    [InlineData("Geometry")]
    [InlineData("Graph")]
    [InlineData("Matrix")]
    [InlineData("Probability")]
    [InlineData("Scalar")]
    [InlineData("SequencePath")]
    [InlineData("Statistics")]
    [InlineData("Transport")]
    [InlineData("Vector")]
    public void TranspileProducesDeterministicCatalog(string catalog)
    {
        var (first, second) = TranspileCatalogTwice(catalog);

        CudaTestCompiler.Translated(first);
        CudaTestCompiler.Translated(second);
        Assert.NotEmpty(first.Source);
        Assert.DoesNotContain("csharp2cuda_invalid", first.Source, StringComparison.Ordinal);
        Assert.Equal(first.Source, second.Source);
    }

    [Fact]
    public void TranspileProducesExactReferenceDeviceModule()
    {
        (string Catalog, string EntryPoint)[] catalogs =
        [
            ("Scalar", "mathblocks_scalar"),
            ("Vector", "mathblocks_vector"),
            ("Complex", "mathblocks_complex"),
            ("Matrix", "mathblocks_matrix"),
            ("Probability", "mathblocks_probability"),
            ("SequencePath", "mathblocks_sequence_path"),
            ("Statistics", "mathblocks_statistics"),
            ("Geometry", "mathblocks_geometry"),
            ("Graph", "mathblocks_graph"),
            ("Advanced", "mathblocks_advanced"),
            ("Transport", "mathblocks_transport")
        ];
        var modules = new string[2];
        for (var index = 0; index < modules.Length; index++)
        {
            var builder = new StringBuilder();
            foreach (var (catalog, entryPoint) in catalogs)
            {
                var result = Translation(catalog, index);

                CudaTestCompiler.Translated(result);
                AppendDeviceCatalog(builder, result.Source, entryPoint);
            }

            var dispatch = Translation("DeviceDispatch", index);
            CudaTestCompiler.Translated(dispatch);
            builder.Append('\n').Append(dispatch.Source);
            modules[index] = builder.ToString();
        }

        Assert.Equal(modules[0], modules[1]);
        Assert.True(Encoding.UTF8.GetByteCount(modules[0]) > 500_000);
        Assert.Equal(
            SHA256.HashData(Encoding.UTF8.GetBytes(modules[0])),
            SHA256.HashData(Encoding.UTF8.GetBytes(modules[1])));

        static CudaTranspilationResult Translation(string catalog, int index)
        {
            var (first, second) = TranspileCatalogTwice(catalog);
            return index == 0 ? first : second;
        }
    }

    private static readonly ConcurrentDictionary<string, Lazy<(CudaTranspilationResult First, CudaTranspilationResult Second)>>
        TranslatedCatalogs = new(StringComparer.Ordinal);

    // Two translations from the file, which the tests of the single catalogs and of the whole module share.
    private static (CudaTranspilationResult First, CudaTranspilationResult Second) TranspileCatalogTwice(string catalog) =>
        TranslatedCatalogs.GetOrAdd(catalog, static name => new(() =>
        {
            var sourcePath = Path.Combine(AppContext.BaseDirectory, "Golden", $"{name}Module.cs");
            var compilationOptions = new CudaFileCompilationOptions
            {
                MetadataReferencePaths = [typeof(CudaTestCompiler).Assembly.Location]
            };
            return (
                CudaTranspiler.TranspileFiles([sourcePath], compilationOptions),
                CudaTranspiler.TranspileFiles([sourcePath], compilationOptions));
        })).Value;

    [Fact]
    public void TranspileProducesExactKernelIntrinsics()
    {
        var cuda = CudaTestCompiler.TranslateModule("""
            public struct MathBlockSlot
            {
                public int valid;
            }

            [CudaGlobal]
            private static void mathblocks_kernel(
                [CudaReadOnly] MathBlockSlot** inputs,
                MathBlockSlot* output)
            {
                int thread = (int)threadIdx.x;
                if (blockIdx.x != 0)
                    return;

                MathBlockSlot* first = inputs[0];
                __syncthreads();
                atomicExch(ref output->valid, 0);
            }
            """, usings: "using static Supprocom.CSharp2CUDA.Functions.CudaCalls;");
        CudaTestCompiler.AssertContains(
            cuda,
            "(threadIdx).x",
            "(blockIdx).x",
            "const MathBlockSlot* first",
            "__syncthreads()",
            "atomicExch(");
    }

    [Fact]
    public void TranspileRewritesCallsToValidatedCudaName()
    {
        var cuda = CudaTestCompiler.TranslateModule("""
            [CudaDevice(Name = FunctionNames.Add)]
            private static int Add(int left, int right)
            {
                return left + right;
            }

            [CudaDevice]
            private static int CallAdd(int left, int right)
            {
                return Add(left, right);
            }
            """, types: """
            internal static class FunctionNames
            {
                public const string Add = "cuda_add";
            }
            """);
        CudaTestCompiler.AssertContains(
            cuda,
            "__device__ int cuda_add(int left, int right);",
            "return csharp2cuda_i32_add(left, right);",
            "return cuda_add(left, right);");
    }

    [Fact]
    public void TranspileRewritesNamedCallAcrossTranslationUnits()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class ProviderModule
            {
                [CudaDevice(Name = "cuda_add")]
                internal static int Add(int left, int right)
                {
                    return left + right;
                }
            }

            [TranspileToCUDA]
            internal static class CallerModule
            {
                [CudaDevice]
                private static int CallAdd(int left, int right)
                {
                    return ProviderModule.Add(left, right);
                }
            }
            """;

        var cuda = CudaTestCompiler.Translate(source);
        Assert.Contains("return cuda_add(left, right);", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileRejectsConstantCudaNameInjection()
    {
        var result = CudaTestCompiler.Transpile(CudaTestCompiler.Module("""
            [CudaDevice(Name = FunctionNames.Injection)]
            private static int Safe()
            {
                return 1;
            }

            [CudaGlobal(Name = FunctionNames.Injection)]
            private static void Kernel()
            {
            }
            """, types: """
            internal static class FunctionNames
            {
                public const string Injection =
                    "safe() { return 1; }\n__device__ int injected";
            }
            """));

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Equal(
            2,
            result.Diagnostics.Count(diagnostic => string.Equals(diagnostic.Id, "CS2CUDA010", StringComparison.Ordinal)));
    }

    [Theory]
    [InlineData("return")]
    [InlineData("9invalid")]
    [InlineData("_invalid")]
    [InlineData("invalid.name")]
    public void TranspileRejectsInvalidCudaName(string name)
    {
        var result = CudaTestCompiler.Transpile(CudaTestCompiler.Module($$"""
            [CudaDevice(Name = "{{name}}")]
            private static int Safe()
            {
                return 1;
            }
            """));

        AssertNoSource(result, "CS2CUDA010");
    }

    [Theory]
    [InlineData("int", "int value", "return checked(value + 1);")]
    public void TranspileRejectsUnsafeExpression(
        string returnType,
        string parameters,
        string statements)
    {
        var result = TranspileDeviceMethod(returnType, parameters, statements);

        AssertNoSource(result, "CS2CUDA005");
    }

    [Fact]
    public void TranspileAcceptsIntegralRemainder()
    {
        var cuda = CudaTestCompiler.Translated(TranspileDeviceMethod(
            "int",
            "int left, int right",
            "return left % right;"));
        Assert.Contains("return left % right;", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileUsesExactSystemCharWidth()
    {
        var cuda = CudaTestCompiler.Translated(TranspileDeviceMethod(
            "char",
            "char value",
            "return value;"));
        CudaTestCompiler.AssertContains(
            cuda,
            "__device__ unsigned short Test(unsigned short value)",
            "static_assert(sizeof(unsigned short) == 2");
    }

    [Fact]
    public void TranspileRejectsInvalidIdentifiersAcrossDeclarations()
    {
        var result = CudaTestCompiler.Transpile(CudaTestCompiler.Module("""
            public struct @class
            {
                public int @template;
            }

            [CudaDevice]
            private static int Test(int @class)
            {
                int @template = @class;
                return @template;
            }
            """));

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Equal(
            4,
            result.Diagnostics.Count(diagnostic => string.Equals(diagnostic.Id, "CS2CUDA010", StringComparison.Ordinal)));
    }

    [Fact]
    public void TranspileNormalizesEscapedSafeIdentifiers()
    {
        var cuda = CudaTestCompiler.TranslateModule("""
            [CudaDevice]
            private static int Echo(int @value)
            {
                int @result = @value;
                return @result;
            }
            """);
        CudaTestCompiler.AssertContains(cuda, "Echo(int value)", "int result = value;");
        Assert.DoesNotContain("@", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileDeclaresFunctionsBeforeDefinitions()
    {
        var cuda = CudaTestCompiler.TranslateModule("""
            [CudaDevice]
            private static int Call(int value)
            {
                return Later(value);
            }

            [CudaDevice]
            private static int Later(int value)
            {
                return value;
            }
            """);
        var prototype = cuda.IndexOf(
            "__device__ int Later(int value);",
            StringComparison.Ordinal);
        var definition = cuda.IndexOf(
            "__device__ int Later(int value)",
            prototype + 1,
            StringComparison.Ordinal);
        Assert.True(prototype >= 0);
        Assert.True(definition > prototype);
    }

    [Fact]
    public void TranspileNormalizesNumericSeparators()
    {
        var cuda = CudaTestCompiler.Translated(TranspileDeviceMethod("int", "", "return 1_000;"));
        Assert.Contains("return 1000;", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("1_000", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileLowersEnumToItsFixedUnderlyingType()
    {
        var cuda = CudaTestCompiler.TranslateModule("""
            [CudaDevice]
            private static Mode Read(Mode value)
            {
                return value;
            }
            """, types: """
            internal enum Mode
            {
                First
            }
            """);
        Assert.Contains(
            "__device__ int Read(int value)",
            cuda,
            StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileAcceptsExactUnqualifiedRuntimeConstant()
    {
        var cuda = CudaTestCompiler.TranslateModule("""
            [CudaDevice]
            private static double Read()
            {
                return PI;
            }
            """, usings: "using static System.Math;");
        Assert.Contains("3.141592653589793", cuda, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("threadIdx")]
    [InlineData("CSHARP2CUDA_GLOBAL_TIMER_0_1")]
    [InlineData("CSHARP2CUDA_VOLATILE_MAPPED_MEMORY_0_1")]
    public void TranspileRejectsReservedCudaRuntimeIdentifier(string identifier)
    {
        var result = TranspileDeviceMethod(
            "int",
            $"int {identifier}",
            $"return {identifier};");

        AssertNoSource(result, "CS2CUDA010");
    }

    [Fact]
    public void TranspilePromotesMixedConditionalNumericTypes()
    {
        var cuda = CudaTestCompiler.Translated(TranspileDeviceMethod(
            "long",
            "bool condition",
            "return condition ? -1 : 1u;"));
        Assert.Contains("long long", cuda, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("uint")]
    [InlineData("double")]
    public void TranspileSequencesNativeBinaryOperands(string type)
    {
        var cuda = CudaTestCompiler.TranslateModule($$"""
            [CudaDevice]
            private static {{type}} Next({{type}}* state)
            {
                return (*state)++;
            }

            [CudaDevice]
            private static {{type}} Read({{type}}* state)
            {
                return Next(state) - Next(state);
            }
            """);
        AssertAppearsInOrder(
            cuda,
            "csharp2cuda_temp_0 = Next(state);",
            "csharp2cuda_temp_1 = Next(state);",
string.Equals(type, "double"
, StringComparison.Ordinal) ? "__dsub_rn(csharp2cuda_temp_0, csharp2cuda_temp_1)"
                : "csharp2cuda_temp_0) - (csharp2cuda_temp_1");
    }

    [Fact]
    public void TranspileRejectsCheckedOverflowCompilation()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class CheckedModule
            {
                [CudaDevice]
                private static int Add(int left, int right)
                {
                    return left + right;
                }
            }
            """;
        var syntaxTree = CSharpSyntaxTree.ParseText(
            source,
            new CSharpParseOptions(LanguageVersion.CSharp14));
        var references = GetCompilationReferences();
        var compilation = CSharpCompilation.Create(
            "CheckedInput",
            [syntaxTree],
            references,
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                checkOverflow: true));

        var result = CudaTestCompiler.Transpile(compilation);

        AssertNoSource(result, "CS2CUDA012");
    }

    [Fact]
    public void TranspileAppliesEveryIntegralComparisonPromotion()
    {
        var source = new StringBuilder("""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class ComparisonModule
            {
            """);
        var expectedDefinitions = new List<string>();
        var methodIndex = 0;

        foreach (var left in IntegralTypes)
        {
            foreach (var right in IntegralTypes)
            {
                var promoted = GetIntegralPromotion(left, right);
                if (promoted is null)
                    continue;

                foreach (var comparison in IntegralComparisons)
                {
                    var leftExpression = FormatPromotedOperand(left, promoted, "left");
                    var rightExpression = FormatPromotedOperand(right, promoted, "right");
                    var expected = $"{leftExpression} {comparison.Token} {rightExpression}";
                    var methodName = $"Compare{methodIndex++}";
                    expectedDefinitions.Add($$"""
                        __device__ bool {{methodName}}({{left.CudaName}} left, {{right.CudaName}} right)
                        {
                            return {{expected}};
                        }
                        """);
                    source.AppendLine(System.Globalization.CultureInfo.InvariantCulture, $$"""

                            [CudaDevice]
                            private static bool {{methodName}}({{left.CSharpName}} left, {{right.CSharpName}} right)
                            {
                                return left {{comparison.Token}} right;
                            }
                        """);
                }
            }
        }
        source.AppendLine("}");

        var cuda = CudaTestCompiler.Translate(source.ToString());
        Assert.Equal(336, expectedDefinitions.Count);
        for (var index = 0; index < expectedDefinitions.Count; index++)
        {
            Assert.Contains(
                $"__device__ bool Compare{index}(",
                cuda,
                StringComparison.Ordinal);
        }
        CudaTestCompiler.AssertContains(cuda, "((long long)", "((unsigned long long)");
    }

    [Fact]
    public void TranspilePreservesExactMathMinMaxBits()
    {
        const string maximumHelper = """
            static __device__ __forceinline__ double csharp2cuda_f64_maximum(double left, double right)
            {
                if (left != right)
                {
                    if (!isnan(left))
                        return right < left ? left : right;
                    return left;
                }
                return signbit(right) ? left : right;
            }
            """;
        const string minimumHelper = """
            static __device__ __forceinline__ double csharp2cuda_f64_minimum(double left, double right)
            {
                if (left != right)
                {
                    if (!isnan(left))
                        return left < right ? left : right;
                    return left;
                }
                return signbit(left) ? left : right;
            }
            """;
        var cuda = CudaTestCompiler.TranslateModule("""
            [CudaDevice]
            private static double Maximum(double left, double right)
            {
                return Math.Max(left, right);
            }

            [CudaDevice]
            private static double Minimum(double left, double right)
            {
                return Math.Min(left, right);
            }
            """);
        CudaTestCompiler.AssertContains(
            cuda,
            maximumHelper,
            minimumHelper,
            "return csharp2cuda_f64_maximum(left, right);",
            "return csharp2cuda_f64_minimum(left, right);");

        const ulong positiveZeroBits = 0x0000000000000000UL;
        const ulong negativeZeroBits = 0x8000000000000000UL;
        const ulong firstNaNBits = 0x7ff8000000000001UL;
        const ulong secondNaNBits = 0xfff8000000000002UL;
        var positiveZero = BitConverter.UInt64BitsToDouble(positiveZeroBits);
        var negativeZero = BitConverter.UInt64BitsToDouble(negativeZeroBits);
        var firstNaN = BitConverter.UInt64BitsToDouble(firstNaNBits);
        var secondNaN = BitConverter.UInt64BitsToDouble(secondNaNBits);
        (double Left, double Right, ulong Maximum, ulong Minimum)[] cases =
        [
            (firstNaN, 1.0, firstNaNBits, firstNaNBits),
            (1.0, secondNaN, secondNaNBits, secondNaNBits),
            (firstNaN, secondNaN, firstNaNBits, firstNaNBits),
            (positiveZero, negativeZero, positiveZeroBits, negativeZeroBits),
            (negativeZero, positiveZero, positiveZeroBits, negativeZeroBits),
            (negativeZero, negativeZero, negativeZeroBits, negativeZeroBits),
            (positiveZero, positiveZero, positiveZeroBits, positiveZeroBits)
        ];

        foreach (var item in cases)
        {
            var maximum = Math.Max(item.Left, item.Right);
            var minimum = Math.Min(item.Left, item.Right);
            if (double.IsNaN(item.Left) || double.IsNaN(item.Right))
            {
                Assert.True(double.IsNaN(maximum));
                Assert.True(double.IsNaN(minimum));
                continue;
            }

            Assert.Equal(
                item.Maximum,
                BitConverter.DoubleToUInt64Bits(maximum));
            Assert.Equal(
                item.Minimum,
                BitConverter.DoubleToUInt64Bits(minimum));
        }
    }

    [Theory]
    [InlineData("CS2CUDA030", """
        [CudaDevice]
        private static void invalid_method()
        {
            _ = new object();
        }
        """)]
    [InlineData("CS2CUDA005", """
        [CudaDevice]
        private static double invalid_method()
        {
            ReadOnlySpan<double> values = stackalloc double[3];
            return values[0];
        }
        """)]
    [InlineData("CS2CUDA026", """
        [CudaDevice]
        private static double Read(double value)
        {
            return Math.Log(value, 2.0);
        }
        """)]
    [InlineData("CS2CUDA011", """
        [CudaDevice(Name = "same")]
        private static int First(int value)
        {
            return value;
        }

        [CudaDevice(Name = "same")]
        private static int Second(int value)
        {
            return value;
        }
        """)]
    [InlineData("CS2CUDA005", """
        public struct Data
        {
            public static int Value;
        }

        [CudaDevice]
        private static int Read()
        {
            return Data.Value;
        }
        """)]
    [InlineData("CS2CUDA005", """
        [CudaDevice]
        private static long Difference(int* left, int* right)
        {
            return left - right;
        }
        """)]
    [InlineData("CS2CUDA005", """
        [CudaExternal(IsPure = true)]
        private static int Read(int* value) => throw new NotSupportedException();

        [CudaDevice]
        private static int Call(int* value)
        {
            return Read(value);
        }
        """)]
    public void TranspileRefusesTheConstruct(string diagnosticId, string members) =>
        AssertNoSource(CudaTestCompiler.Transpile(CudaTestCompiler.Module(members)), diagnosticId);

    [Theory]
    [InlineData("""
        public struct MathBlockSlot
        {
            public double scalar_value;
            public ulong data_pointer;
            public ulong scratch_pointer;
            public int boolean_value;
            public int valid;
            public int rows;
            public int columns;
            public int count;
            public int capacity;
        }

        [CudaDevice]
        private static double mathblocks_positive_infinity()
        {
            return BitConverter.Int64BitsToDouble(unchecked((long)0x7ff0000000000000UL));
        }

        [CudaDevice]
        private static double mathblocks_quiet_nan()
        {
            return BitConverter.Int64BitsToDouble(unchecked((long)0x7ff8000000000000UL));
        }

        [CudaDevice]
        private static double mathblocks_square_root(double value)
        {
            if (value == 0.0 || (double.IsInfinity(value) && value > 0.0))
                return value;
            if (value < 0.0 || double.IsNaN(value))
                return mathblocks_quiet_nan();

            double scaled = value;
            double correction = 1.0;
            ulong bits = (ulong)BitConverter.DoubleToInt64Bits(scaled);
            if ((bits & 0x7ff0000000000000UL) == 0UL)
            {
                scaled *= BitConverter.Int64BitsToDouble(unchecked((long)0x4350000000000000UL));
                correction = BitConverter.Int64BitsToDouble(unchecked((long)0x3e40000000000000UL));
                bits = (ulong)BitConverter.DoubleToInt64Bits(scaled);
            }

            double estimate = BitConverter.Int64BitsToDouble((long)((bits >> 1) + 0x1ff8000000000000UL));
            for (int iteration = 0; iteration < 7; iteration++)
                estimate = 0.5 * (estimate + scaled / estimate);
            return estimate * correction;
        }
        """,
        "struct MathBlockSlot;",
        "__device__ double mathblocks_square_root(double value);",
        "__longlong_as_double",
        "9218868437227405312ull",
        "csharp2cuda_u64_shr(bits, 1)",
        "isinf(value)",
        "isnan(value)")]
    [InlineData("""
        [CudaDevice]
        private static void invalid_method(ref int value)
        {
            value++;
        }
        """,
        "int* value",
        "csharp2cuda_i32_post_increment")]
    [InlineData("""
        [CudaDevice]
        private static double valid_method(int count)
        {
            double* values = stackalloc double[count];
            return values[0];
        }
        """,
        "#include <alloca.h>",
        "alloca(",
        "sizeof(double)",
        "< 0)",
        "asm volatile(\"trap;\");")]
    [InlineData("""
        [CudaDevice]
        private static bool ToBoolean(int value)
        {
            return (value != 0) == true;
        }

        [CudaDevice]
        private static ulong Shift(long value)
        {
            return unchecked((ulong)value) >> 1;
        }
        """,
        "!= (0)",
        "(unsigned long long)",
        "csharp2cuda_u64_shr")]
    [InlineData("""
        [CudaDevice]
        private static int Add(int value = 1)
        {
            return value;
        }

        [CudaDevice]
        private static int Call()
        {
            return Add();
        }
        """,
        "Add(1)")]
    [InlineData("""
        [CudaDevice]
        private static int Add(int left, int right)
        {
            return left + right;
        }

        [CudaDevice]
        private static int Shift(int value, int count)
        {
            return value << count;
        }
        """,
        "csharp2cuda_i32_add(left, right)",
        "csharp2cuda_i32_shl(value, count)",
        "(unsigned int)count & 31u")]
    [InlineData("""
        [CudaExternal(IsPure = true)]
        private static int Sample() => throw new NotSupportedException();

        [CudaDevice]
        private static int Read()
        {
            return Sample() - Sample();
        }
        """,
        "csharp2cuda_i32_sub(Sample(), Sample())")]
    public void TranspileEmits(string members, params string[] expected) =>
        CudaTestCompiler.AssertContains(CudaTestCompiler.TranslateModule(members), expected);

    [Theory]
    [InlineData("""
        [CudaDevice]
        private static int Next(int* value)
        {
            return (*value)++;
        }

        [CudaDevice]
        private static int Pair(int left, int right)
        {
            return left + right;
        }

        [CudaDevice]
        private static int Read(int* value)
        {
            return Pair(Next(value), Next(value));
        }
        """,
        "csharp2cuda_temp_0 = Next(value);",
        "csharp2cuda_temp_1 = Next(value);",
        "Pair(csharp2cuda_temp_0, csharp2cuda_temp_1)")]
    [InlineData("""
        [CudaDevice]
        private static int Next(int* state)
        {
            return (*state)++;
        }

        [CudaDevice]
        private static void Write(int* output, int* state)
        {
            output[Next(state)] = Next(state);
        }
        """,
        "csharp2cuda_temp_0 = Next(state);",
        "csharp2cuda_temp_1 = &((output)[csharp2cuda_temp_0]);",
        "csharp2cuda_temp_2 = Next(state);",
        "*(csharp2cuda_temp_1) = csharp2cuda_temp_2")]
    [InlineData("""
        [CudaDevice]
        private static int Next(int* state)
        {
            return (*state)++;
        }

        [CudaDevice]
        private static void Write(int* output, int* state)
        {
            output[Next(state)] += *state;
        }
        """,
        "csharp2cuda_temp_0 = Next(state);",
        "csharp2cuda_temp_1 = &((output)[csharp2cuda_temp_0]);",
        "csharp2cuda_temp_2 = *(csharp2cuda_temp_1);",
        "csharp2cuda_temp_3 = *(state);",
        "*(csharp2cuda_temp_1) = csharp2cuda_i32_add(csharp2cuda_temp_2, csharp2cuda_temp_3)")]
    [InlineData("""
        [CudaExternal]
        private static int Next() => throw new NotSupportedException();

        [CudaDevice]
        private static int Read()
        {
            return Next() - Next();
        }
        """,
        "csharp2cuda_temp_0 = Next();",
        "csharp2cuda_temp_1 = Next();",
        "csharp2cuda_i32_sub(csharp2cuda_temp_0, csharp2cuda_temp_1)")]
    public void TranspileSequences(string members, params string[] fragments) =>
        AssertAppearsInOrder(CudaTestCompiler.TranslateModule(members), fragments);

    private static void AppendDeviceCatalog(
        StringBuilder builder,
        string source,
        string entryPoint)
    {
        var globalDeclaration = $"extern \"C\" __global__ void {entryPoint}(";
        var deviceDeclaration = $"__device__ void {entryPoint}_dispatch(";
        var declarationIndex = source.IndexOf(globalDeclaration, StringComparison.Ordinal);
        Assert.True(declarationIndex >= 0, $"Missing CUDA entry point '{entryPoint}'.");
        var definitionIndex = source.IndexOf(
            globalDeclaration,
            declarationIndex + globalDeclaration.Length,
            StringComparison.Ordinal);
        Assert.True(definitionIndex > declarationIndex);
        Assert.Equal(
            -1,
            source.IndexOf(
                globalDeclaration,
                definitionIndex + globalDeclaration.Length,
                StringComparison.Ordinal));

        var deviceSource = source.Replace(
            globalDeclaration,
            deviceDeclaration,
            StringComparison.Ordinal);
        deviceSource = string.Equals(entryPoint, "mathblocks_scalar"
, StringComparison.Ordinal) ? deviceSource.Replace("blockIdx.x != 0 || ", string.Empty, StringComparison.Ordinal)
            : deviceSource.Replace("blockIdx.x != 0", "false", StringComparison.Ordinal);
        builder.Append(deviceSource).Append('\n');
    }

    private static CudaTranspilationResult TranspileDeviceMethod(
        string returnType,
        string parameters,
        string statements) => CudaTestCompiler.Transpile(CudaTestCompiler.Module($$"""
            [CudaDevice]
            private static {{returnType}} Test({{parameters}})
            {
                {{statements}}
            }
            """));

    private static Dictionary<string, MetadataReference>.ValueCollection GetCompilationReferences()
    {
        var references = new Dictionary<string, MetadataReference>(
            StringComparer.OrdinalIgnoreCase);
        var trustedAssemblies = Assert.IsType<string>(
            AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES"));
        foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
            references[path] = MetadataReference.CreateFromFile(path);
        var assemblyPath = typeof(Cuda).Assembly.Location;
        references[assemblyPath] = MetadataReference.CreateFromFile(assemblyPath);
        return references.Values;
    }

    private static void AssertAppearsInOrder(string source, params string[] fragments)
    {
        var position = 0;
        foreach (var fragment in fragments)
        {
            var next = source.IndexOf(fragment, position, StringComparison.Ordinal);
            Assert.True(next >= position, $"Missing ordered CUDA fragment: {fragment}");
            position = next + fragment.Length;
        }
    }

    private static void AssertNoSource(CudaTranspilationResult result, string diagnosticId)
    {
        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(
            result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, diagnosticId, StringComparison.Ordinal));
    }

    private static IntegralType? GetIntegralPromotion(IntegralType left, IntegralType right)
    {
        if (string.Equals(left.CSharpName, "ulong", StringComparison.Ordinal) || string.Equals(right.CSharpName, "ulong", StringComparison.Ordinal))
        {
            var other = string.Equals(left.CSharpName, "ulong", StringComparison.Ordinal) ? right : left;
            return other.CSharpName is "sbyte" or "short" or "int" or "long"
                ? null
                : IntegralTypes.Single(type => string.Equals(type.CSharpName, "ulong", StringComparison.Ordinal));
        }

        if (string.Equals(left.CSharpName, "long", StringComparison.Ordinal) || string.Equals(right.CSharpName, "long", StringComparison.Ordinal))
            return IntegralTypes.Single(type => string.Equals(type.CSharpName, "long", StringComparison.Ordinal));

        if (string.Equals(left.CSharpName, "uint", StringComparison.Ordinal) || string.Equals(right.CSharpName, "uint", StringComparison.Ordinal))
        {
            var other = string.Equals(left.CSharpName, "uint", StringComparison.Ordinal) ? right : left;
            var promotedName = other.CSharpName is "sbyte" or "short" or "int"
                ? "long"
                : "uint";
            return IntegralTypes.Single(type => string.Equals(type.CSharpName, promotedName, StringComparison.Ordinal));
        }

        return IntegralTypes.Single(type => string.Equals(type.CSharpName, "int", StringComparison.Ordinal));
    }

    private static string FormatPromotedOperand(
        IntegralType source,
        IntegralType promoted,
        string name) => source == promoted ? name : $"({promoted.CudaName})({name})";

    private static readonly IntegralType[] IntegralTypes =
    [
        new("sbyte", "signed char"),
        new("byte", "unsigned char"),
        new("short", "short"),
        new("ushort", "unsigned short"),
        new("int", "int"),
        new("uint", "unsigned int"),
        new("long", "long long"),
        new("ulong", "unsigned long long")
    ];

    private static readonly IntegralComparison[] IntegralComparisons =
    [
        new("=="),
        new("!="),
        new("<"),
        new("<="),
        new(">"),
        new(">=")
    ];

    private sealed record IntegralType(string CSharpName, string CudaName);

    private sealed record IntegralComparison(string Token);
}
