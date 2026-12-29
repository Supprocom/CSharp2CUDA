using System.Collections.Immutable;
using System.Globalization;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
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

    private const string FunctionsThreadIdxSource = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        internal static unsafe class FunctionsThreadIdxModule
        {
            [CudaGlobal(Name = "functions_thread_idx")]
            public static void Run(float* output)
            {
                output[(int)threadIdx.x] = 1.0f;
            }
        }
        """;

    private const string CoreOnlyCudaGlobalSource = """
        using Supprocom.CSharp2CUDA;

        internal static unsafe class MissingCSharp2CudaModule
        {
            [CudaGlobal(Name = "missing_csharp2cuda")]
            public static void Run(int* input, int* output, int count)
            {
                for (int i = 0; i < count; i++)
                    output[i] = input[i] + 1;
            }
        }
        """;

    private const string ShadowingExternalAssemblySource = """
        namespace ShadowReferenceTests;

        public struct ShadowItem
        {
            public double Payload;
        }
        """;

    private const string ShadowedKernelSource = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        namespace ShadowReferenceTests;

        public struct ShadowItem
        {
            public int Value;
        }

        internal static unsafe class ShadowedKernelModule
        {
            [CudaGlobal(Name = "shadowed_kernel")]
            public static void Run(ShadowItem* input, ShadowItem* output)
            {
                int index = (int)threadIdx.x;
                output[index].Value = input[index].Value + 1;
            }
        }
        """;

    private const string BitmaskedThreadIdxGuardSource = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        internal static unsafe class BitmaskedThreadIdxModule
        {
            [CudaGlobal(Name = "bitmasked_thread_idx_race")]
            public static void Run(float* output)
            {
                if (((int)threadIdx.x & 1) == 0)
                    output[0] = 1.0f;
            }
        }
        """;

    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private static readonly StringComparer PathComparer = OperatingSystem.IsWindows()
        ? StringComparer.OrdinalIgnoreCase
        : StringComparer.Ordinal;

    private static readonly StringComparison PathComparison = OperatingSystem.IsWindows()
        ? StringComparison.OrdinalIgnoreCase
        : StringComparison.Ordinal;

    private static readonly Lazy<ImmutableArray<MetadataReference>> CoreRuntimeReferences =
        new(CreateCoreRuntimeReferences, LazyThreadSafetyMode.ExecutionAndPublication);

    private static readonly Lazy<ImmutableArray<MetadataReference>> CoreWithCSharp2CudaReferences =
        new(CreateCoreWithCSharp2CudaReferences, LazyThreadSafetyMode.ExecutionAndPublication);

    private static readonly Lazy<ImmutableArray<MetadataReference>> CoreWithCSharp2CudaAndFunctionsReferences =
        new(CreateCoreWithCSharp2CudaAndFunctionsReferences, LazyThreadSafetyMode.ExecutionAndPublication);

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

    [Fact]
    public void TranspileFilesWithoutFunctionsReferenceFailsWithCompilerErrors()
    {
        var tempDirectory = CreateTempDirectory("missing-functions-files");
        try
        {
            var sourcePath = WriteSourceFile(tempDirectory, "FunctionsMissing.cs", FunctionsThreadIdxSource);
            var options = CreateUncachedOptions();

            var fileResult = CudaTranspiler.TranspileFiles(
                [sourcePath],
                new CudaFileCompilationOptions(),
                options);

            Assert.False(fileResult.Succeeded);
            Assert.Empty(fileResult.Source);
            Assert.Contains(
                fileResult.Diagnostics,
                static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error &&
                    diagnostic.Id is "CS0234" or "CS0103");

            var compilation = CreateCustomCompilation(
                FunctionsThreadIdxSource,
                sourcePath,
                CoreWithCSharp2CudaReferences.Value);
            var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, options);

            Assert.False(roslynResult.Succeeded);
            AssertDiagnosticIdsEqual(roslynResult.Diagnostics, fileResult.Diagnostics);
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Fact]
    public void TranspileCompilationWithoutFunctionsReferenceFailsWithCompilerErrors()
    {
        var options = CreateUncachedOptions();
        var compilation = CreateCustomCompilation(
            FunctionsThreadIdxSource,
            "FunctionsMissing.cs",
            CoreWithCSharp2CudaReferences.Value);

        var fastResult = FastPathTranspiler.TryTranspileCompilation(compilation, options);
        Assert.Null(fastResult);

        var result = CudaTranspiler.Transpile(compilation, options);
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, options);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(
            result.Diagnostics,
            static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error &&
                diagnostic.Id is "CS0234" or "CS0103");
        Assert.False(roslynResult.Succeeded);
        AssertDiagnosticIdsEqual(roslynResult.Diagnostics, result.Diagnostics);
    }

    [Fact]
    public void TranspileCompilationWithoutCSharp2CudaReferenceFailsWithCompilerErrors()
    {
        var options = CreateUncachedOptions();
        var compilation = CreateCustomCompilation(
            CoreOnlyCudaGlobalSource,
            "MissingCSharp2Cuda.cs",
            CoreRuntimeReferences.Value);

        var fastResult = FastPathTranspiler.TryTranspileCompilation(compilation, options);
        Assert.Null(fastResult);

        var result = CudaTranspiler.Transpile(compilation, options);
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, options);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(
            result.Diagnostics,
            static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error &&
                string.Equals(diagnostic.Id, "CS0246", StringComparison.Ordinal));
        Assert.False(roslynResult.Succeeded);
        AssertDiagnosticIdsEqual(roslynResult.Diagnostics, result.Diagnostics);
    }

    [Fact]
    public void TranspileCompilationWithShadowingExternalReferenceBailsOutToRoslyn()
    {
        var tempDirectory = CreateTempDirectory("shadow-reference");
        try
        {
            var assemblyBytes = EmitShadowingExternalAssembly();
            var diskPath = Path.Combine(tempDirectory, "ShadowExternal.dll");
            File.WriteAllBytes(diskPath, assemblyBytes);

            AssertShadowReferenceBailsOutAndMatchesRoslyn(MetadataReference.CreateFromFile(diskPath));
            AssertShadowReferenceBailsOutAndMatchesRoslyn(MetadataReference.CreateFromImage(assemblyBytes));
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Fact]
    public void BitmaskedThreadIdxEqualityEmitsDataRaceWarningInFastPathAndRoslyn()
    {
        var options = CreateUncachedOptions();
        var compilation = CreateCustomCompilation(
            BitmaskedThreadIdxGuardSource,
            "BitmaskedThreadIdx.cs",
            CoreWithCSharp2CudaAndFunctionsReferences.Value);

        var fastResult = FastPathTranspiler.TryTranspileCompilation(compilation, options);
        Assert.Null(fastResult);

        var result = CudaTranspiler.Transpile(compilation, options);
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, options);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.NotEmpty(result.Source);
        Assert.Contains(
            result.Diagnostics,
            static diagnostic => diagnostic.Severity == DiagnosticSeverity.Warning &&
                string.Equals(diagnostic.Id, "CS2CUDA058", StringComparison.Ordinal));
        Assert.True(roslynResult.Succeeded, FormatDiagnostics(roslynResult.Diagnostics));
        Assert.Equal(roslynResult.Source, result.Source);
        AssertEntryPointsEqual(roslynResult.EntryPoints, result.EntryPoints);
        AssertDiagnosticIdsEqual(roslynResult.Diagnostics, result.Diagnostics);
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

    private static void AssertShadowReferenceBailsOutAndMatchesRoslyn(MetadataReference shadowReference)
    {
        var options = CreateUncachedOptions();
        var compilation = CreateCustomCompilation(
            ShadowedKernelSource,
            "ShadowedKernel.cs",
            CoreWithCSharp2CudaAndFunctionsReferences.Value.Add(shadowReference));

        var fastResult = FastPathTranspiler.TryTranspileCompilation(compilation, options);
        Assert.Null(fastResult);

        var result = CudaTranspiler.Transpile(compilation, options);
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, options);

        Assert.Equal(roslynResult.Succeeded, result.Succeeded);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Equal(roslynResult.Source, result.Source);
        AssertEntryPointsEqual(roslynResult.EntryPoints, result.EntryPoints);
        AssertDiagnosticIdsEqual(roslynResult.Diagnostics, result.Diagnostics);
    }

    private static byte[] EmitShadowingExternalAssembly()
    {
        var compilation = CreateCustomCompilation(
            ShadowingExternalAssemblySource,
            "ShadowExternal.cs",
            CoreRuntimeReferences.Value,
            assemblyName: "ShadowExternal");
        using var stream = new MemoryStream();
        var emit = compilation.Emit(stream);
        Assert.True(emit.Success, FormatDiagnostics(emit.Diagnostics));
        return stream.ToArray();
    }

    private static CSharpCompilation CreateCustomCompilation(
        string source,
        string path,
        ImmutableArray<MetadataReference> references,
        string assemblyName = "Supprocom.CSharp2CUDA.Tests.Input")
    {
        var syntaxTree = CSharpSyntaxTree.ParseText(
            SourceText.From(source, Encoding.UTF8),
            new CSharpParseOptions(LanguageVersion.CSharp14),
            path);
        return CSharpCompilation.Create(
            assemblyName,
            [syntaxTree],
            references,
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                optimizationLevel: OptimizationLevel.Release,
                checkOverflow: false,
                allowUnsafe: true,
                nullableContextOptions: NullableContextOptions.Enable));
    }

    private static ImmutableArray<MetadataReference> CreateCoreRuntimeReferences()
    {
        var references = new Dictionary<string, MetadataReference>(PathComparer);
        if (Path.GetDirectoryName(typeof(object).Assembly.Location) is string runtimeDirectory &&
            AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
            {
                if (string.Equals(Path.GetDirectoryName(path), runtimeDirectory, PathComparison))
                {
                    var fullPath = Path.GetFullPath(path);
                    references[fullPath] = MetadataReference.CreateFromFile(fullPath);
                }
            }
        }

        return [.. references.Values];
    }

    private static ImmutableArray<MetadataReference> CreateCoreWithCSharp2CudaReferences() =>
        CoreRuntimeReferences.Value.Add(
            MetadataReference.CreateFromFile(Path.GetFullPath(typeof(Cuda).Assembly.Location)));

    private static ImmutableArray<MetadataReference> CreateCoreWithCSharp2CudaAndFunctionsReferences() =>
        CoreWithCSharp2CudaReferences.Value.Add(CudaTestCompiler.FunctionsStubReference);

    private static void AssertDiagnosticIdsEqual(
        ImmutableArray<Diagnostic> expected,
        ImmutableArray<Diagnostic> actual)
    {
        var expectedIds = CollectDiagnosticSummaries(expected);
        var actualIds = CollectDiagnosticSummaries(actual);
        Assert.Equal(expectedIds, actualIds);
    }

    private static List<string> CollectDiagnosticSummaries(ImmutableArray<Diagnostic> diagnostics)
    {
        var summaries = new List<string>(diagnostics.Length);
        foreach (var diagnostic in diagnostics)
            summaries.Add(string.Concat(diagnostic.Severity.ToString(), ":", diagnostic.Id));
        summaries.Sort(StringComparer.Ordinal);
        return summaries;
    }
}
