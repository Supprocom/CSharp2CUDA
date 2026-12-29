using System.Collections.Immutable;
using System.Globalization;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.FastPath;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaFastPathEquivalenceTests
{
    private const string UndeclaredVariableSource = """
        using Supprocom.CSharp2CUDA;

        internal static unsafe class InvalidModule
        {
            [CudaDevice]
            private static int Compute(int value)
            {
                return value + missingVariable;
            }
        }
        """;

    private const string TypeMismatchSource = """
        using Supprocom.CSharp2CUDA;

        internal static unsafe class InvalidModule
        {
            [CudaDevice]
            private static int Compute(int value)
            {
                bool flag = value;
                return flag ? 1 : 0;
            }
        }
        """;

    private const string SyntaxErrorSource = """
        using Supprocom.CSharp2CUDA;

        internal static unsafe class InvalidModule
        {
            [CudaDevice]
            private static int Compute(int value)
            {
                return value + ;
            }
        }
        """;

    private const string MissingReturnSource = """
        using Supprocom.CSharp2CUDA;

        internal static unsafe class InvalidModule
        {
            [CudaDevice]
            private static int Compute(int value)
            {
                if (value > 0)
                {
                    return value;
                }
            }
        }
        """;

    private const string ReadOnlyPointerWriteSource = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        internal static unsafe class ReadOnlyWriteModule
        {
            [CudaGlobal(Name = "write_readonly")]
            public static void Run([CudaReadOnly] double* input)
            {
                input[(int)threadIdx.x] = 1.0;
            }
        }
        """;

    private const string DataRaceWarningSource = """
        using Supprocom.CSharp2CUDA;

        internal static unsafe class DataRaceModule
        {
            [CudaGlobal(Name = "race_write")]
            public static void Run(double* output)
            {
                output[0] = 1.0;
            }
        }
        """;

    private const string GenericsSource = """
        using Supprocom.CSharp2CUDA;

        internal static unsafe class GenericModule
        {
            private static T Select<T>(bool takeFirst, T first, T second)
                where T : unmanaged => takeFirst ? first : second;

            [CudaGlobal(Name = "generic_select")]
            public static void Run(int* input, int* output, int count)
            {
                for (int i = 0; i < count; i++)
                    output[i] = Select(i > 0, input[i], 0);
            }
        }
        """;

    private const string MarkedMethodSource = """
        using Supprocom.CSharp2CUDA;

        public static class MarkedMethodModule
        {
            [TranspileToCUDA]
            public static double[] ScaleAll(double[] values, double factor)
            {
                var result = new double[values.Length];
                for (int i = 0; i < values.Length; i++)
                    result[i] = values[i] * factor;
                return result;
            }
        }
        """;

    private const string PreprocessorIfSource = """
        using Supprocom.CSharp2CUDA;

        internal static unsafe class PreprocessorModule
        {
            [CudaGlobal(Name = "preprocessor_kernel")]
            public static void Run(int* input, int* output, int count)
            {
                for (int i = 0; i < count; i++)
                {
        #if true
                    output[i] = input[i] + 1;
        #else
                    output[i] = input[i] + 2;
        #endif
                }
            }
        }
        """;

    private const string InlineArraySource = """
        using System.Runtime.CompilerServices;
        using Supprocom.CSharp2CUDA;

        internal static unsafe class InlineArrayModule
        {
            [InlineArray(4)]
            public struct Int4
            {
                private int _e0;
            }

            public struct Box
            {
                public Int4 Values;
            }

            [CudaGlobal(Name = "inline_array_kernel")]
            public static void Run(Box* input, Box* output, int count)
            {
                for (int i = 0; i < count; i++)
                {
                    for (int j = 0; j < 4; j++)
                        output[i].Values[j] = input[i].Values[j] + 1;
                }
            }
        }
        """;

    private const string LambdaSource = """
        using System;
        using Supprocom.CSharp2CUDA;

        internal static unsafe class LambdaModule
        {
            [CudaGlobal(Name = "lambda_kernel")]
            public static void Run(int* input, int* output, int count)
            {
                for (int i = 0; i < count; i++)
                {
                    int seed = input[i];
                    int doubled = ((Func<int, int>)(value => value + seed))(seed);
                    output[i] = doubled;
                }
            }
        }
        """;

    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    public static TheoryData<string, string, string> InvalidCSharpCases() => new()
    {
        { "undeclared-variable", UndeclaredVariableSource, "CS0103" },
        { "type-mismatch", TypeMismatchSource, "CS0029" },
        { "syntax-error", SyntaxErrorSource, "CS1525" },
        { "missing-return", MissingReturnSource, "CS0161" }
    };

    public static TheoryData<string, string> UnsupportedConstructCases() => new()
    {
        { "generics", GenericsSource },
        { "marked-method", MarkedMethodSource },
        { "preprocessor-if", PreprocessorIfSource },
        { "inline-array", InlineArraySource },
        { "lambda", LambdaSource }
    };

    [Theory]
    [InlineData("AdvancedModule.cs")]
    [InlineData("ComplexModule.cs")]
    [InlineData("DeviceDispatchModule.cs")]
    [InlineData("GeometryModule.cs")]
    [InlineData("GraphModule.cs")]
    [InlineData("MatrixModule.cs")]
    [InlineData("ProbabilityModule.cs")]
    [InlineData("ScalarModule.cs")]
    [InlineData("SequencePathModule.cs")]
    [InlineData("StatisticsModule.cs")]
    [InlineData("TransportModule.cs")]
    [InlineData("VectorModule.cs")]
    public void GoldenModuleFastPathMatchesRoslynByteForByte(string fileName)
    {
        var path = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "Golden", fileName));
        var source = File.ReadAllText(path);
        var sourceText = SourceText.From(source, Encoding.UTF8);
        var options = new CudaTranspilationOptions();

        var fastResult = FastPathTranspiler.TryTranspileSources(
            [new CudaTranspilationCacheKey.SourceInput(path, sourceText)],
            options);

        Assert.NotNull(fastResult);
        Assert.True(fastResult.Succeeded, FormatDiagnostics(fastResult.Diagnostics));
        Assert.Empty(fastResult.Diagnostics);

        var compilation = CudaTestCompiler.CreateCompilation(source, path);
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, options);

        Assert.True(roslynResult.Succeeded, FormatDiagnostics(roslynResult.Diagnostics));
        Assert.Equal(roslynResult.Source, fastResult.Source);
        AssertEntryPointsEqual(roslynResult.EntryPoints, fastResult.EntryPoints);
    }

    [Theory]
    [MemberData(nameof(InvalidCSharpCases))]
    public void FastPathBailsOutCleanlyOnInvalidCSharpAndReportsRoslynError(
        string caseName,
        string source,
        string expectedDiagnosticId)
    {
        var tempDirectory = CreateTempDirectory(caseName);
        try
        {
            var sourcePath = WriteSourceFile(tempDirectory, "Invalid.cs", source);
            var options = CreateUncachedOptions();
            var sourceText = SourceText.From(source, Encoding.UTF8);

            var fastResult = FastPathTranspiler.TryTranspileSources(
                [new CudaTranspilationCacheKey.SourceInput(sourcePath, sourceText)],
                options);
            Assert.Null(fastResult);

            var fileResult = CudaTranspiler.TranspileFiles([sourcePath], options: options);
            Assert.False(fileResult.Succeeded);
            Assert.Empty(fileResult.Source);
            Assert.Contains(
                fileResult.Diagnostics,
                diagnostic => diagnostic.Severity == DiagnosticSeverity.Error &&
                    string.Equals(diagnostic.Id, expectedDiagnosticId, StringComparison.Ordinal));
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Fact]
    public void FastPathBailsOutCleanlyOnReadOnlyPointerWriteAndReportsCs2CudaDiagnostic()
    {
        var tempDirectory = CreateTempDirectory("readonly-write");
        try
        {
            var sourcePath = WriteSourceFile(tempDirectory, "ReadOnlyWrite.cs", ReadOnlyPointerWriteSource);
            var options = CreateUncachedOptions();
            var sourceText = SourceText.From(ReadOnlyPointerWriteSource, Encoding.UTF8);

            var fastResult = FastPathTranspiler.TryTranspileSources(
                [new CudaTranspilationCacheKey.SourceInput(sourcePath, sourceText)],
                options);
            Assert.Null(fastResult);

            var fileResult = CudaTranspiler.TranspileFiles(
                [sourcePath],
                CreateFunctionsCompilationOptions(),
                options);
            CudaTestCompiler.AssertRefused(fileResult, "CS2CUDA031");
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Fact]
    public void FastPathBailsOutCleanlyOnDataRaceWarningAndReportsCs2Cuda058()
    {
        var tempDirectory = CreateTempDirectory("data-race");
        try
        {
            var sourcePath = WriteSourceFile(tempDirectory, "DataRace.cs", DataRaceWarningSource);
            var options = CreateUncachedOptions();
            var sourceText = SourceText.From(DataRaceWarningSource, Encoding.UTF8);

            var fastResult = FastPathTranspiler.TryTranspileSources(
                [new CudaTranspilationCacheKey.SourceInput(sourcePath, sourceText)],
                options);
            Assert.Null(fastResult);

            var fileResult = CudaTranspiler.TranspileFiles([sourcePath], options: options);
            Assert.True(fileResult.Succeeded, FormatDiagnostics(fileResult.Diagnostics));
            Assert.NotEmpty(fileResult.Source);
            Assert.Contains(
                fileResult.Diagnostics,
                static diagnostic => diagnostic.Severity == DiagnosticSeverity.Warning &&
                    string.Equals(diagnostic.Id, "CS2CUDA058", StringComparison.Ordinal));
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Theory]
    [MemberData(nameof(UnsupportedConstructCases))]
    public void FastPathBailsOutCleanlyOnUnsupportedConstructs(string caseName, string source)
    {
        var tempDirectory = CreateTempDirectory(caseName);
        try
        {
            var sourcePath = WriteSourceFile(tempDirectory, "Unsupported.cs", source);
            var options = CreateUncachedOptions();
            var sourceText = SourceText.From(source, Encoding.UTF8);

            var fastResult = FastPathTranspiler.TryTranspileSources(
                [new CudaTranspilationCacheKey.SourceInput(sourcePath, sourceText)],
                options);
            Assert.Null(fastResult);

            var fileResult = CudaTranspiler.TranspileFiles([sourcePath], options: options);
            Assert.True(fileResult.Succeeded, FormatDiagnostics(fileResult.Diagnostics));
            Assert.NotEmpty(fileResult.Source);
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(false, false)]
    public void FastPathHandlesEmitLineDirectivesFalseAndRequireExactMathFalseIdenticallyToRoslyn(
        bool emitLineDirectives,
        bool requireExactMathOptions)
    {
        var path = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "Golden", "ScalarModule.cs"));
        var source = File.ReadAllText(path);
        var sourceText = SourceText.From(source, Encoding.UTF8);
        var options = new CudaTranspilationOptions
        {
            EmitLineDirectives = emitLineDirectives,
            RequireExactMathOptions = requireExactMathOptions
        };

        var fastResult = FastPathTranspiler.TryTranspileSources(
            [new CudaTranspilationCacheKey.SourceInput(path, sourceText)],
            options);

        Assert.NotNull(fastResult);
        Assert.True(fastResult.Succeeded, FormatDiagnostics(fastResult.Diagnostics));
        Assert.Empty(fastResult.Diagnostics);

        var compilation = CudaTestCompiler.CreateCompilation(source, path);
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, options);

        Assert.True(roslynResult.Succeeded, FormatDiagnostics(roslynResult.Diagnostics));
        Assert.Equal(roslynResult.Source, fastResult.Source);
        AssertEntryPointsEqual(roslynResult.EntryPoints, fastResult.EntryPoints);

        if (!emitLineDirectives)
            Assert.DoesNotContain("#line ", fastResult.Source, StringComparison.Ordinal);
        if (!requireExactMathOptions)
            Assert.DoesNotContain("__USE_FAST_MATH__", fastResult.Source, StringComparison.Ordinal);
    }

    private static CudaTranspilationOptions CreateUncachedOptions() => new()
    {
        Cache = new CudaTranspilationCache(maxMemoryEntries: 0)
    };

    private static CudaFileCompilationOptions CreateFunctionsCompilationOptions() => new()
    {
        MetadataReferencePaths = [CudaTestCompiler.FunctionsStubAssemblyPath]
    };

    private static string CreateTempDirectory(string prefix)
    {
        var directory = Path.Combine(
            Path.GetTempPath(),
            string.Concat(
                "c2c-fastpath-tests-",
                prefix,
                "-",
                Guid.NewGuid().ToString("N", CultureInfo.InvariantCulture)));
        _ = Directory.CreateDirectory(directory);
        return directory;
    }

    private static string WriteSourceFile(string directory, string fileName, string source)
    {
        var path = Path.Combine(directory, fileName);
        File.WriteAllText(path, source, Utf8NoBom);
        return path;
    }

    private static void DeleteTempDirectory(string path)
    {
        try
        {
            if (Directory.Exists(path))
                Directory.Delete(path, recursive: true);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    private static void AssertEntryPointsEqual(
        ImmutableArray<CudaEntryPoint> expected,
        ImmutableArray<CudaEntryPoint> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var index = 0;
        foreach (var expectedEntry in expected)
        {
            Assert.Equal(expectedEntry, actual[index]);
            index++;
        }
    }

    private static string FormatDiagnostics(ImmutableArray<Diagnostic> diagnostics)
    {
        var builder = new StringBuilder();
        var first = true;
        foreach (var diagnostic in diagnostics)
        {
            if (!first)
                builder.AppendLine();
            builder.Append(diagnostic.ToString());
            first = false;
        }
        return builder.ToString();
    }
}
