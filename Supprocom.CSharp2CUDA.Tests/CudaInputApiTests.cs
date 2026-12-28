using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.Tests.FileInputs;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// These tests read the small checked-in FileInputs fixtures because they test the file-path API itself (TranspileFiles).
public sealed class CudaInputApiTests
{
    private static readonly string[] UseAltSymbols = ["USE_ALT"];

    [Fact]
    public void TranspileFilesReadsASingleCompileCheckedCSharpFile()
    {
        Assert.Equal(6, ManualKernel.Double(3));
        var path = GetInputPath("ManualKernel.cs");

        var result = CudaTranspiler.TranspileFiles([path]);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("__device__ int Double(int value)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("TranspileToCUDA", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileFilesCombinesSelectedCompileCheckedFiles()
    {
        var paths = new[]
        {
            GetInputPath("ManualHelper.cs"),
            GetInputPath("ManualMultiFileKernel.cs")
        };

        var result = CudaTranspiler.TranspileFiles(paths);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("__device__ int AddOne(int value);", result.Source, StringComparison.Ordinal);
        Assert.Contains("AddOne(", result.Source, StringComparison.Ordinal);
        Assert.Contains("(values)[", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileUsesTheManuallySelectedCompilationWithoutAMarker()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            public static class CompilationKernel
            {
                [CudaDevice]
                public static int Identity(int value)
                {
                    return value;
                }
            }
            """;
        var compilation = CudaTestCompiler.CreateCompilation(source);

        var result = CudaTranspiler.Transpile(compilation);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("__device__ int Identity(int value)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileUsesManualSelectionInsteadOfClassMarkerSelection()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA("../ignored.cu")]
            public static class CompilationKernel
            {
                [CudaDevice]
                public static int Identity(int value)
                {
                    return value;
                }
            }
            """;
        var compilation = CudaTestCompiler.CreateCompilation(source);

        var result = CudaTranspiler.Transpile(compilation);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("__device__ int Identity(int value)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileRejectsAnUnsupportedSelectedTopLevelDeclaration()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            public sealed record Result(int Value);

            public static class CompilationKernel
            {
                [CudaDevice]
                public static int Identity(int value)
                {
                    return value;
                }
            }
            """;
        var compilation = CudaTestCompiler.CreateCompilation(source);

        var result = CudaTranspiler.Transpile(compilation);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS2CUDA005", StringComparison.Ordinal));
    }

    [Fact]
    public void PublicApiDoesNotAcceptRawSourceText()
    {
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var rawSourceOverload = typeof(CudaTranspiler).GetMethods()
            .Where(method => string.Equals(method.Name, nameof(CudaTranspiler.Transpile), StringComparison.Ordinal))
            .SingleOrDefault(method => method.GetParameters().FirstOrDefault()?.ParameterType ==
                typeof(string));
#pragma warning restore HLQ005

        Assert.Null(rawSourceOverload);
        Assert.Null(typeof(CudaTranspiler).Assembly.GetType(
            "Supprocom.CSharp2CUDA.CudaTranslationUnitAttribute"));
        Assert.Null(typeof(CudaTranspilationOptions).GetProperty(
            "TranspileAttributedClassesOnly"));
        Assert.Null(typeof(CudaTranspilationResult).GetProperty(
            "RequestedOutputPath"));
    }

    [Fact]
    public void TranspileFilesHonorsPreprocessorSymbolsAndMetadataReferencePaths()
    {
        var directory = Path.Combine(Path.GetTempPath(), "cs2cuda-input-api-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            var path = Path.Combine(directory, "ConditionalKernel.cs");
            File.WriteAllText(
                path,
                """
                using Supprocom.CSharp2CUDA;

                public static class ConditionalKernel
                {
                    [CudaDevice]
                    public static int Pick()
                    {
                #if USE_ALT
                        return 42;
                #else
                        return 7;
                #endif
                    }
                }
                """,
                Encoding.UTF8);

            var options = new CudaFileCompilationOptions
            {
                PreprocessorSymbols = UseAltSymbols,
                MetadataReferencePaths = [typeof(object).Assembly.Location]
            };

            var withSymbol = CudaTranspiler.TranspileFiles([path], options);
            var withoutSymbol = CudaTranspiler.TranspileFiles([path]);

            Assert.True(withSymbol.Succeeded, FormatDiagnostics(withSymbol.Diagnostics));
            Assert.True(withoutSymbol.Succeeded, FormatDiagnostics(withoutSymbol.Diagnostics));
            Assert.Contains("return 42;", withSymbol.Source, StringComparison.Ordinal);
            Assert.Contains("return 7;", withoutSymbol.Source, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void TranspileAcceptsCustomCSharpCompilationOptions()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            public static class EntryKernel
            {
                public static void Main()
                {
                }

                [CudaDevice]
                public static int Identity(int value) => value;
            }
            """;
        var references = CudaTestCompiler.CreateCompilation(source).References;
        var tree = CSharpSyntaxTree.ParseText(
            SourceText.From(source, Encoding.UTF8),
            new CSharpParseOptions(LanguageVersion.CSharp13),
            "EntryKernel.cs");
        var compilation = CSharpCompilation.Create(
            "CustomCudaAssembly",
            [tree],
            references,
            new CSharpCompilationOptions(
                OutputKind.ConsoleApplication,
                mainTypeName: "EntryKernel",
                optimizationLevel: OptimizationLevel.Debug,
                checkOverflow: false,
                allowUnsafe: false,
                nullableContextOptions: NullableContextOptions.Disable));

        var result = CudaTranspiler.Transpile(compilation);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("__device__ int Identity(int value)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileRejectsCheckedOverflowCompilationOption()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            public static class CheckedKernel
            {
                [CudaDevice]
                public static int Add(int left, int right) => left + right;
            }
            """;
        var compilation = CudaTestCompiler.CreateCompilation(source);
        compilation = compilation.WithOptions(compilation.Options.WithOverflowChecks(true));

        var result = CudaTranspiler.Transpile(compilation);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(
            result.Diagnostics,
            static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA012", StringComparison.Ordinal));
    }

    [Fact]
    public void TranspileRejectsUnsafeCodeWhenAllowUnsafeIsDisabled()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            public static unsafe class UnsafeKernel
            {
                [CudaGlobal]
                public static void Write(int* output)
                {
                    output[0] = 1;
                }
            }
            """;
        var compilation = CudaTestCompiler.CreateCompilation(source);
        compilation = compilation.WithOptions(new CSharpCompilationOptions(
            OutputKind.DynamicallyLinkedLibrary,
            allowUnsafe: false));

        var result = CudaTranspiler.Transpile(compilation);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(
            result.Diagnostics,
            static diagnostic => string.Equals(diagnostic.Id, "CS0227", StringComparison.Ordinal));
    }

    [Fact]
    public void TranspileFilesRejectsANonCSharpPath()
    {
        var exception = Assert.Throws<ArgumentException>(() =>
            CudaTranspiler.TranspileFiles([GetInputPath("ManualKernel.cs") + ".txt"]));

        Assert.Contains(".cs file", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileFilesRejectsAMissingFile()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "FileInputs", "Missing.cs");

        Assert.Throws<FileNotFoundException>(() => CudaTranspiler.TranspileFiles([path]));
    }

    [Fact]
    public void TranspileFilesRejectsDuplicatePaths()
    {
        var path = GetInputPath("ManualKernel.cs");

        Assert.Throws<ArgumentException>(() => CudaTranspiler.TranspileFiles([path, path]));
    }

    [Fact]
    public void TranspileReturnsEmptySourceForACompilerError()
    {
        var compilation = CudaTestCompiler.CreateCompilation(
            "public static class Broken { public static int Value() => missing; }",
            "/memory/Broken.cs");
        var result = CudaTranspiler.Transpile(compilation);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS0103", StringComparison.Ordinal));
    }

    [Fact]
    public void ClassMarkerSelectsOnlyTheMarkedClassAndReturnsItsPath()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            public static class OrdinaryClass
            {
                public static int Value = 1;
            }

            [TranspileToCUDA("cuda/Selected.cu")]
            public static class SelectedKernel
            {
                [CudaDevice]
                public static int Identity(int value)
                {
                    return value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Equal("cuda/Selected.cu", result.RequestedOutputPath);
        Assert.Contains("Identity", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("OrdinaryClass", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ClassMarkerUsesTheDefaultPathForAnEmptyArgument()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA("")]
            public static class SelectedKernel
            {
                [CudaDevice]
                public static int Identity(int value)
                {
                    return value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Null(result.RequestedOutputPath);
    }

    [Fact]
    public void ClassMarkerRejectsANullOutputPath()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA(null)]
            public static class SelectedKernel
            {
                [CudaDevice]
                public static int Identity(int value)
                {
                    return value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS2CUDA021", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("../escape.cu")]
    [InlineData("cuda/not-cuda.txt")]
    [InlineData("C:/escape.cu")]
    [InlineData("cuda//kernel.cu")]
    [InlineData("cuda/CON.cu")]
    [InlineData("cuda/COM¹.cu")]
    [InlineData("cuda/ kernel.cu")]
    public void ClassMarkerRejectsAnInvalidOutputPath(string path)
    {
        var source = $$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA("{{path}}")]
            public static class SelectedKernel
            {
                [CudaDevice]
                public static int Identity(int value)
                {
                    return value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS2CUDA021", StringComparison.Ordinal));
    }

    [Fact]
    public void ClassMarkerNormalizesPortableDirectorySeparators()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA(@"cuda\Selected.cu")]
            public static class SelectedKernel
            {
                [CudaDevice]
                public static int Identity(int value)
                {
                    return value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Equal("cuda/Selected.cu", result.RequestedOutputPath);
    }

    [Fact]
    public void ClassMarkerAcceptsEquivalentPortableOutputPaths()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA("cuda/Selected.cu")]
            public static class FirstKernel
            {
                [CudaDevice]
                public static int First(int value)
                {
                    return value;
                }
            }

            [TranspileToCUDA(@"cuda\selected.cu")]
            public static class SecondKernel
            {
                [CudaDevice]
                public static int Second(int value)
                {
                    return value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Equal("cuda/Selected.cu", result.RequestedOutputPath);
        Assert.Contains("First", result.Source, StringComparison.Ordinal);
        Assert.Contains("Second", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ClassMarkerRejectsConflictingOutputPaths()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA("cuda/One.cu")]
            public static class FirstKernel
            {
                [CudaDevice]
                public static int First(int value)
                {
                    return value;
                }
            }

            [TranspileToCUDA("cuda/Two.cu")]
            public static class SecondKernel
            {
                [CudaDevice]
                public static int Second(int value)
                {
                    return value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS2CUDA022", StringComparison.Ordinal));
    }

    [Fact]
    public void ClassMarkerRequiresTheExactRoslynSymbol()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            public sealed class TranspileToCUDAAttribute : Attribute
            {
            }

            [TranspileToCUDA]
            public static class LookalikeKernel
            {
                [CudaDevice]
                public static int Identity(int value)
                {
                    return value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Empty(result.Source);
    }

    [Fact]
    public void ClassMarkerRejectsAMarkedRecord()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public sealed record SelectedKernel(int Value);
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS2CUDA002", StringComparison.Ordinal));
    }

    [Fact]
    public void ClassMarkerRejectsANestedMarkedClass()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            public static class Container
            {
                [TranspileToCUDA]
                public static class SelectedKernel
                {
                    [CudaDevice]
                    public static int Identity(int value)
                    {
                        return value;
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS2CUDA002", StringComparison.Ordinal));
    }

    private static string GetInputPath(string name) =>
        Path.Combine(AppContext.BaseDirectory, "FileInputs", name);

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));
}
