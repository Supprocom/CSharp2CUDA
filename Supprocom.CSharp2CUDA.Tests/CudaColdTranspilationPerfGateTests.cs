using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.FastPath;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaColdTranspilationPerfGateTests
{
    private const int DiamondDagDepth = 14;
    private const double DiamondDagCeilingMs = 10_000.0;

    private const int LargeKernelHelperCount = 6;
    private const int LargeKernelHelperBlocks = 50;
    private const int LargeKernelEntryBlocks = 60;
    private const double LargeKernelCeilingMs = 10_000.0;

    private const int ChainedLocalDepth = 28;
    private const int ChainedLocalBranchCount = 12;
    private const double ChainedLocalsCeilingMs = 10_000.0;

    private const int MultiUnitCount = 12;
    private const int MultiUnitHelperCount = 6;
    private const int MultiUnitMinTotalLines = 3_000;
    private const double MultiUnitCeilingMs = 10_000.0;

    private const int MultiFileSweepCount = 10;
    private const double MultiFileSweepCeilingMs = 10_000.0;

    private const double CompilationFastPathCeilingMs = 8_000.0;
    private const double MinFastPathSpeedupRatio = 4.0;

    private const string WarmupSource = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        namespace PerfGateWarmup;

        [TranspileToCUDA]
        public static unsafe class WarmupModule
        {
            [CudaGlobal(Name = "warmup_kernel")]
            public static void Run(float* output, int count)
            {
                int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
                if (idx < count)
                    output[idx] = (float)idx;
            }
        }
        """;

    private const string SdkAssemblyAttributesSource = """
        using System;
        using System.Reflection;
        [assembly: global::System.Runtime.Versioning.TargetFrameworkAttribute(".NETCoreApp,Version=v10.0", FrameworkDisplayName = ".NET 10.0")]
        """;

    private const string SdkAssemblyInfoSource = """
        using System;
        using System.Reflection;
        [assembly: System.Reflection.AssemblyCompanyAttribute("Sample")]
        [assembly: System.Reflection.AssemblyConfigurationAttribute("Release")]
        [assembly: System.Reflection.AssemblyFileVersionAttribute("1.0.0.0")]
        [assembly: System.Reflection.AssemblyInformationalVersionAttribute("1.0.0")]
        [assembly: System.Reflection.AssemblyProductAttribute("Sample")]
        [assembly: System.Reflection.AssemblyTitleAttribute("Sample")]
        [assembly: System.Reflection.AssemblyVersionAttribute("1.0.0.0")]
        """;

    private const string SdkGlobalUsingsSource = """
        global using global::System;
        global using global::System.Collections.Generic;
        global using global::System.IO;
        global using global::System.Linq;
        global using global::System.Threading;
        global using global::System.Threading.Tasks;
        """;

    private const string PreprocessorBranchSource = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        namespace PerfGatePreprocessor;

        [TranspileToCUDA]
        public static unsafe class PreprocessorBranchModule
        {
            [CudaDevice]
            private static int SelectOffset()
            {
        #if USE_ALT
                return 42;
        #else
                return 7;
        #endif
            }

            [CudaGlobal(Name = "preprocessor_branch_kernel")]
            public static void Run(int* input, int* output, int count)
            {
                int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
                if (idx < count)
                    output[idx] = input[idx] + SelectOffset();
            }
        }
        """;

    private static readonly string[] SdkPreprocessorSymbols =
        ["NET", "NET10_0", "NET10_0_OR_GREATER", "RELEASE", "TRACE"];

    private static readonly string[] PreprocessorWithAltSymbols =
        ["NET", "NET10_0", "USE_ALT"];

    private static readonly string[] PreprocessorWithoutAltSymbols =
        ["NET", "NET10_0"];

    private static readonly string[] FilePreprocessorSymbols =
        ["NET", "NET10_0", "RELEASE"];

    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private static readonly CudaFileCompilationOptions DefaultCompilationOptions = new()
    {
        MetadataReferencePaths = [CudaTestCompiler.FunctionsStubAssemblyPath]
    };

    [Fact]
    public void DiamondCallDagColdTranspilationAvoidsExponentialAddressAnalysisBlowup()
    {
        var tempDirectory = CreateTempDirectory();
        try
        {
            var source = BuildDiamondCallDagSource(DiamondDagDepth);
            var sourcePath = WriteSourceFile(tempDirectory, "DiamondDag.cuda.cs", source);
            var options = CreateColdOptions(tempDirectory);

            var (result, elapsedMs) = TranspileFilesColdTimed([sourcePath], options);

            AssertSucceededWithoutErrors(result);
            Assert.NotEmpty(result.Source);
            Assert.Contains("diamond_dag_kernel", result.Source, StringComparison.Ordinal);
            Assert.Contains("Level14", result.Source, StringComparison.Ordinal);
            Assert.True(
                elapsedMs < DiamondDagCeilingMs,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Diamond DAG cold transpilation took {elapsedMs:F1} ms (ceiling {DiamondDagCeilingMs:F0} ms)."));
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Fact]
    public void LargeKernelWithLineDirectivesScalesNearLinearlyWithoutQuadraticInsertBlowup()
    {
        var tempDirectory = CreateTempDirectory();
        try
        {
            var source = BuildLargeLineDirectiveKernelSource(
                LargeKernelHelperCount,
                LargeKernelHelperBlocks,
                LargeKernelEntryBlocks);
            var sourcePath = WriteSourceFile(tempDirectory, "LargeKernel.cuda.cs", source);
            var options = CreateColdOptions(tempDirectory);

            var (result, elapsedMs) = TranspileFilesColdTimed([sourcePath], options);

            AssertSucceededWithoutErrors(result);
            Assert.NotEmpty(result.Source);
            Assert.Contains("#line ", result.Source, StringComparison.Ordinal);
            Assert.Contains("LargeKernel.cuda.cs", result.Source, StringComparison.Ordinal);
            Assert.Contains("large_line_directive_kernel", result.Source, StringComparison.Ordinal);
            Assert.True(
                elapsedMs < LargeKernelCeilingMs,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Large kernel with #line directives cold transpilation took {elapsedMs:F1} ms (ceiling {LargeKernelCeilingMs:F0} ms)."));
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Fact]
    public void ChainedLocalExpressionsAvoidExponentialMemoryWarningBlowup()
    {
        var tempDirectory = CreateTempDirectory();
        try
        {
            var source = BuildChainedLocalWarningSource(ChainedLocalDepth, ChainedLocalBranchCount);
            var sourcePath = WriteSourceFile(tempDirectory, "ChainedLocals.cuda.cs", source);
            var options = CreateColdOptions(tempDirectory);

            var (result, elapsedMs) = TranspileFilesColdTimed([sourcePath], options);

            AssertSucceededWithoutErrors(result);
            Assert.NotEmpty(result.Source);
            Assert.Contains("chained_local_kernel", result.Source, StringComparison.Ordinal);
            Assert.True(
                elapsedMs < ChainedLocalsCeilingMs,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Chained-local memory-warning cold transpilation took {elapsedMs:F1} ms (ceiling {ChainedLocalsCeilingMs:F0} ms)."));
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Fact]
    public void MultiUnitColdTranspilationMeetsThroughputGateAndIsByteDeterministic()
    {
        var tempDirectory = CreateTempDirectory();
        try
        {
            var paths = new string[MultiUnitCount];
            var totalLines = 0;
            for (var index = 0; index < MultiUnitCount; index++)
            {
                var unitSource = BuildMultiUnitSource(index);
                totalLines += CountLines(unitSource);
                var fileName = string.Create(CultureInfo.InvariantCulture, $"Unit{index:D2}.cuda.cs");
                paths[index] = WriteSourceFile(tempDirectory, fileName, unitSource);
            }

            Assert.True(
                totalLines >= MultiUnitMinTotalLines,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Expected at least {MultiUnitMinTotalLines} generated source lines across {MultiUnitCount} units, got {totalLines}."));

            var (first, firstElapsedMs) = TranspileFilesColdTimed(paths, CreateColdOptions(tempDirectory));
            var (second, secondElapsedMs) = TranspileFilesColdTimed(paths, CreateColdOptions(tempDirectory));

            // Prove multi-unit cold transpilation takes the Zero-Roslyn FastPath directly.
            var sourceInputs = new List<CudaTranspilationCacheKey.SourceInput>(paths.Length);
            foreach (var p in paths)
            {
                using var stream = File.OpenRead(p);
                sourceInputs.Add(new CudaTranspilationCacheKey.SourceInput(
                    p,
                    SourceText.From(stream, encoding: null, checksumAlgorithm: SourceHashAlgorithm.Sha256)));
            }
            var directMulti = FastPathTranspiler.TryTranspileSources(sourceInputs, CreateColdOptions(tempDirectory));
            Assert.NotNull(directMulti);
            Assert.Equal(directMulti.Source, first.Source, StringComparer.Ordinal);

            AssertSucceededWithoutErrors(first);
            AssertSucceededWithoutErrors(second);
            Assert.Equal(MultiUnitCount, first.EntryPoints.Length);
            Assert.Equal(first.Source, second.Source, StringComparer.Ordinal);
            Assert.Equal(Sha256Hex(first.Source), Sha256Hex(second.Source), StringComparer.Ordinal);
            Assert.True(
                firstElapsedMs < MultiUnitCeilingMs,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Multi-unit cold run 1 took {firstElapsedMs:F1} ms (ceiling {MultiUnitCeilingMs:F0} ms)."));
            Assert.True(
                secondElapsedMs < MultiUnitCeilingMs,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Multi-unit cold run 2 took {secondElapsedMs:F1} ms (ceiling {MultiUnitCeilingMs:F0} ms)."));
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Fact]
    public void ColdMultiFileSweepReusesBaseCompilationAndMeetsPerFileLatencyGate()
    {
        var tempDirectory = CreateTempDirectory();
        try
        {
            var warmupPath = WriteSourceFile(tempDirectory, "Warmup.cuda.cs", WarmupSource);
            var warmupResult = CudaTranspiler.TranspileFiles(
                [warmupPath],
                DefaultCompilationOptions,
                CreateColdOptions(tempDirectory));
            AssertSucceededWithoutErrors(warmupResult);

            var sweepPaths = new string[MultiFileSweepCount];
            for (var index = 0; index < MultiFileSweepCount; index++)
            {
                var fileName = string.Create(CultureInfo.InvariantCulture, $"Sweep{index:D2}.cuda.cs");
                sweepPaths[index] = WriteSourceFile(tempDirectory, fileName, BuildSweepUnitSource(index));
            }

            var startTimestamp = Stopwatch.GetTimestamp();
            for (var index = 0; index < MultiFileSweepCount; index++)
            {
                var result = CudaTranspiler.TranspileFiles(
                    [sweepPaths[index]],
                    DefaultCompilationOptions,
                    CreateColdOptions(tempDirectory));
                AssertSucceededWithoutErrors(result);
                Assert.NotEmpty(result.Source);
                var expectedKernel = string.Create(CultureInfo.InvariantCulture, $"sweep_{index:D2}_kernel");
                Assert.Contains(expectedKernel, result.Source, StringComparison.Ordinal);
            }

            var elapsedMs = Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds;
            Assert.True(
                elapsedMs < MultiFileSweepCeilingMs,
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"Cold sweep across {MultiFileSweepCount} distinct files took {elapsedMs:F1} ms (ceiling {MultiFileSweepCeilingMs:F0} ms)."));
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Fact]
    public void TranspileCompilationFastPathMeetsColdLatencyGateAndMatchesRoslynByteForByte()
    {
        var source = BuildLargeLineDirectiveKernelSource(
            LargeKernelHelperCount,
            LargeKernelHelperBlocks,
            LargeKernelEntryBlocks);
        var compilation = CudaTestCompiler.CreateCompilation(source, "CompilationPerfGate.cuda.cs");
        var options = new CudaTranspilationOptions
        {
            EmitLineDirectives = true,
            Cache = new CudaTranspilationCache(maxMemoryEntries: 0)
        };

        var warmupCompilation = CudaTestCompiler.CreateCompilation(WarmupSource, "Warmup.cuda.cs");
        var warmup = CudaTranspiler.Transpile(warmupCompilation, options);
        AssertSucceededWithoutErrors(warmup);

        var startTimestamp = Stopwatch.GetTimestamp();
        var fastResult = CudaTranspiler.Transpile(compilation, options);
        var elapsedMs = Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds;

        AssertSucceededWithoutErrors(fastResult);
        Assert.NotEmpty(fastResult.Source);
        Assert.Contains("large_line_directive_kernel", fastResult.Source, StringComparison.Ordinal);

        // Prove the zero-Roslyn fast-path directly handles this compilation (never silently bailing out).
        var directFast = FastPathTranspiler.TryTranspileCompilation(compilation, options);
        Assert.NotNull(directFast);
        Assert.Equal(directFast.Source, fastResult.Source, StringComparer.Ordinal);

        Assert.True(
            elapsedMs < CompilationFastPathCeilingMs,
            string.Create(
                CultureInfo.InvariantCulture,
                $"Transpile(CSharpCompilation) cold fast-path took {elapsedMs:F1} ms (ceiling {CompilationFastPathCeilingMs:F0} ms)."));

        var roslynStart = Stopwatch.GetTimestamp();
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, options);
        var roslynMs = Stopwatch.GetElapsedTime(roslynStart).TotalMilliseconds;
        AssertSucceededWithoutErrors(roslynResult);
        Assert.Equal(roslynResult.Source, fastResult.Source, StringComparer.Ordinal);

        // Re-measure fast-path directly beside Roslyn under identical host load for a load-invariant ratio gate.
        var directStart = Stopwatch.GetTimestamp();
        var directCheck = FastPathTranspiler.TryTranspileCompilation(compilation, options);
        var directMs = Math.Max(0.01, Stopwatch.GetElapsedTime(directStart).TotalMilliseconds);
        Assert.NotNull(directCheck);
        var ratio = roslynMs / directMs;
        Assert.True(
            ratio >= MinFastPathSpeedupRatio,
            string.Create(
                CultureInfo.InvariantCulture,
                $"Expected FastPath cold speedup >= {MinFastPathSpeedupRatio:F1}x over Roslyn, got {ratio:F1}x (Roslyn {roslynMs:F1} ms vs FastPath {directMs:F1} ms)."));
    }

    [Fact]
    public void RoslynFallbackSharedMemoryMultiUnitIsByteDeterministic()
    {
        var tempDirectory = CreateTempDirectory();
        try
        {
            var paths = new string[3];
            for (var index = 0; index < paths.Length; index++)
            {
                var unitSource = BuildSharedMemoryFallbackUnitSource(index);
                var fileName = string.Create(CultureInfo.InvariantCulture, $"SharedUnit{index:D2}.cuda.cs");
                paths[index] = WriteSourceFile(tempDirectory, fileName, unitSource);
            }

            var (first, _) = TranspileFilesColdTimed(paths, CreateColdOptions(tempDirectory));
            var (second, _) = TranspileFilesColdTimed(paths, CreateColdOptions(tempDirectory));

            AssertSucceededWithoutErrors(first);
            AssertSucceededWithoutErrors(second);
            Assert.Equal(paths.Length, first.EntryPoints.Length);
            Assert.Equal(first.Source, second.Source, StringComparer.Ordinal);
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    [Fact]
    public void RealProjectCompilationWithPreprocessorSymbolsAndSdkTreesUsesFastPathAndMeetsSpeedupGate()
    {
        var kernelSource = BuildLargeLineDirectiveKernelSource(
            LargeKernelHelperCount,
            LargeKernelHelperBlocks,
            LargeKernelEntryBlocks);
        var compilation = CreateRealProjectCompilation(kernelSource);
        var options = CreateColdCompilationOptions();

        var warmupCompilation = CudaTestCompiler.CreateCompilation(WarmupSource, "Warmup.cuda.cs");
        AssertSucceededWithoutErrors(CudaTranspiler.Transpile(warmupCompilation, options));

        var startTimestamp = Stopwatch.GetTimestamp();
        var fastResult = CudaTranspiler.Transpile(compilation, options);
        var elapsedMs = Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds;

        AssertSucceededWithoutErrors(fastResult);
        Assert.Empty(fastResult.Diagnostics);
        Assert.NotEmpty(fastResult.Source);
        Assert.Contains("large_line_directive_kernel", fastResult.Source, StringComparison.Ordinal);

        var directFast = FastPathTranspiler.TryTranspileCompilation(compilation, options);
        Assert.NotNull(directFast);
        Assert.Empty(directFast.Diagnostics);
        Assert.Equal(directFast.Source, fastResult.Source, StringComparer.Ordinal);
        Assert.True(
            elapsedMs < CompilationFastPathCeilingMs,
            string.Create(
                CultureInfo.InvariantCulture,
                $"Real-project Transpile(CSharpCompilation) cold fast-path took {elapsedMs:F1} ms (ceiling {CompilationFastPathCeilingMs:F0} ms)."));

        var roslynStart = Stopwatch.GetTimestamp();
        var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(compilation, options);
        var roslynMs = Stopwatch.GetElapsedTime(roslynStart).TotalMilliseconds;
        AssertSucceededWithoutErrors(roslynResult);
        Assert.Empty(roslynResult.Diagnostics);
        Assert.Equal(roslynResult.Source, fastResult.Source, StringComparer.Ordinal);

        // Re-measure CudaTranspiler.Transpile beside Roslyn under identical host load for a load-invariant ratio gate.
        var fastStart = Stopwatch.GetTimestamp();
        var fastCheck = CudaTranspiler.Transpile(compilation, options);
        var fastMs = Math.Max(0.01, Stopwatch.GetElapsedTime(fastStart).TotalMilliseconds);
        AssertSucceededWithoutErrors(fastCheck);
        Assert.Empty(fastCheck.Diagnostics);
        var ratio = roslynMs / fastMs;
        Assert.True(
            ratio >= MinFastPathSpeedupRatio,
            string.Create(
                CultureInfo.InvariantCulture,
                $"Expected real-project FastPath speedup >= {MinFastPathSpeedupRatio:F1}x over Roslyn, got {ratio:F1}x (Roslyn {roslynMs:F1} ms vs FastPath {fastMs:F1} ms)."));
    }

    [Fact]
    public void CompilationWithPreprocessorDirectiveStillFallsBackToRoslynAndRespectsSymbols()
    {
        var withAltCompilation = CreateCompilationWithParseOptions(
            new CSharpParseOptions(LanguageVersion.CSharp14, preprocessorSymbols: PreprocessorWithAltSymbols),
            [("PreprocessorBranch.cuda.cs", PreprocessorBranchSource)]);
        var withoutAltCompilation = CreateCompilationWithParseOptions(
            new CSharpParseOptions(LanguageVersion.CSharp14, preprocessorSymbols: PreprocessorWithoutAltSymbols),
            [("PreprocessorBranch.cuda.cs", PreprocessorBranchSource)]);
        var options = CreateColdCompilationOptions();

        Assert.Null(FastPathTranspiler.TryTranspileCompilation(withAltCompilation, options));
        Assert.Null(FastPathTranspiler.TryTranspileCompilation(withoutAltCompilation, options));

        var withAltResult = CudaTranspiler.Transpile(withAltCompilation, options);
        var withoutAltResult = CudaTranspiler.Transpile(withoutAltCompilation, options);

        AssertSucceededWithoutErrors(withAltResult);
        AssertSucceededWithoutErrors(withoutAltResult);
        Assert.Empty(withAltResult.Diagnostics);
        Assert.Empty(withoutAltResult.Diagnostics);
        Assert.NotEqual(withAltResult.Source, withoutAltResult.Source, StringComparer.Ordinal);
        Assert.Contains("return 42;", withAltResult.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("return 7;", withAltResult.Source, StringComparison.Ordinal);
        Assert.Contains("return 7;", withoutAltResult.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("return 42;", withoutAltResult.Source, StringComparison.Ordinal);

        var withAltRoslyn = CudaTranspiler.TranspileViaRoslynForTesting(withAltCompilation, options);
        var withoutAltRoslyn = CudaTranspiler.TranspileViaRoslynForTesting(withoutAltCompilation, options);
        AssertSucceededWithoutErrors(withAltRoslyn);
        AssertSucceededWithoutErrors(withoutAltRoslyn);
        Assert.Equal(withAltRoslyn.Source, withAltResult.Source, StringComparer.Ordinal);
        Assert.Equal(withoutAltRoslyn.Source, withoutAltResult.Source, StringComparer.Ordinal);
    }

    [Fact]
    public void TranspileFilesWithPreprocessorSymbolsTakesFastPathWhenNoDirectivesPresent()
    {
        var tempDirectory = CreateTempDirectory();
        try
        {
            var source = BuildSweepUnitSource(0);
            var sourcePath = WriteSourceFile(tempDirectory, "CleanSymbolsKernel.cuda.cs", source);
            var coldOptions = CreateColdOptions(tempDirectory);
            var fileCompilationOptions = new CudaFileCompilationOptions
            {
                PreprocessorSymbols = FilePreprocessorSymbols,
                MetadataReferencePaths = [CudaTestCompiler.FunctionsStubAssemblyPath]
            };

            var result = CudaTranspiler.TranspileFiles([sourcePath], fileCompilationOptions, coldOptions);

            AssertSucceededWithoutErrors(result);
            Assert.Empty(result.Diagnostics);
            Assert.Contains("sweep_00_kernel", result.Source, StringComparison.Ordinal);

            using var stream = File.OpenRead(sourcePath);
            var sourceText = SourceText.From(stream, encoding: null, checksumAlgorithm: SourceHashAlgorithm.Sha256);
            var directFast = FastPathTranspiler.TryTranspileSources(
                [new CudaTranspilationCacheKey.SourceInput(sourcePath, sourceText)],
                coldOptions);
            Assert.NotNull(directFast);
            Assert.Equal(directFast.Source, result.Source, StringComparer.Ordinal);

            var roslynCompilation = CreateCompilationWithParseOptions(
                new CSharpParseOptions(LanguageVersion.CSharp14, preprocessorSymbols: FilePreprocessorSymbols),
                [(sourcePath, source)]);
            var roslynResult = CudaTranspiler.TranspileViaRoslynForTesting(roslynCompilation, coldOptions);
            AssertSucceededWithoutErrors(roslynResult);
            Assert.Empty(roslynResult.Diagnostics);
            Assert.Equal(roslynResult.Source, result.Source, StringComparer.Ordinal);
        }
        finally
        {
            DeleteTempDirectory(tempDirectory);
        }
    }

    private static string BuildDiamondCallDagSource(int depth)
    {
        var builder = new StringBuilder(4096);
        builder.AppendLine("using Supprocom.CSharp2CUDA;");
        builder.AppendLine("using static Supprocom.CSharp2CUDA.Functions.CudaCalls;");
        builder.AppendLine();
        builder.AppendLine("namespace PerfGateDiamond;");
        builder.AppendLine();
        builder.AppendLine("[TranspileToCUDA]");
        builder.AppendLine("public static unsafe class DiamondDagModule");
        builder.AppendLine("{");
        builder.AppendLine("    [CudaDevice]");
        builder.AppendLine("    private static float Level00(float* data, ref float acc, int idx)");
        builder.AppendLine("    {");
        builder.AppendLine("        float value = data[idx] + acc;");
        builder.AppendLine("        acc = value * 0.5f;");
        builder.AppendLine("        return value;");
        builder.AppendLine("    }");
        builder.AppendLine();

        for (var level = 1; level <= depth; level++)
        {
            builder.AppendLine("    [CudaDevice]");
            builder.AppendLine(CultureInfo.InvariantCulture, $"    private static float Level{level:D2}(float* data, ref float acc, int idx)");
            builder.AppendLine("    {");
            builder.AppendLine(CultureInfo.InvariantCulture, $"        float left = Level{level - 1:D2}(data, ref acc, idx);");
            builder.AppendLine(CultureInfo.InvariantCulture, $"        float right = Level{level - 1:D2}(data, ref acc, idx + 1);");
            builder.AppendLine("        return (left + right) * 0.5f;");
            builder.AppendLine("    }");
            builder.AppendLine();
        }

        builder.AppendLine("    [CudaGlobal(Name = \"diamond_dag_kernel\")]");
        builder.AppendLine("    public static void Run(float* input, float* output, int count)");
        builder.AppendLine("    {");
        builder.AppendLine("        int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        if (i + {depth + 1} >= count)");
        builder.AppendLine("            return;");
        builder.AppendLine("        float acc = input[i];");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        output[i] = Level{depth:D2}(input, ref acc, i) + acc;");
        builder.AppendLine("    }");
        builder.AppendLine("}");
        return builder.ToString();
    }

    private static string BuildLargeLineDirectiveKernelSource(int helperCount, int helperBlocks, int kernelBlocks)
    {
        var builder = new StringBuilder(128 * 1024);
        builder.AppendLine("using System;");
        builder.AppendLine("using Supprocom.CSharp2CUDA;");
        builder.AppendLine("using static Supprocom.CSharp2CUDA.Functions.CudaCalls;");
        builder.AppendLine();
        builder.AppendLine("namespace PerfGateLargeKernel;");
        builder.AppendLine();
        builder.AppendLine("[TranspileToCUDA]");
        builder.AppendLine("public static unsafe class LargeLineDirectiveModule");
        builder.AppendLine("{");

        for (var helperIndex = 0; helperIndex < helperCount; helperIndex++)
        {
            builder.AppendLine("    [CudaDevice]");
            builder.AppendLine(CultureInfo.InvariantCulture, $"    private static float Stage{helperIndex}(float* data, int index, float seed)");
            builder.AppendLine("    {");
            builder.AppendLine("        float a = seed;");
            builder.AppendLine("        float b = data[index];");
            AppendLargeComputationBlocks(builder, helperBlocks, helperIndex * 11, "a", "b", "data", "index");
            builder.AppendLine("        return a + b;");
            builder.AppendLine("    }");
            builder.AppendLine();
        }

        builder.AppendLine("    [CudaGlobal(Name = \"large_line_directive_kernel\")]");
        builder.AppendLine("    public static void Run(float* input, float* output, int count)");
        builder.AppendLine("    {");
        builder.AppendLine("        int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);");
        builder.AppendLine("        if (idx + 8 >= count)");
        builder.AppendLine("            return;");
        builder.AppendLine("        float acc = input[idx];");
        for (var helperIndex = 0; helperIndex < helperCount; helperIndex++)
            builder.AppendLine(CultureInfo.InvariantCulture, $"        acc = Stage{helperIndex}(input, idx, acc);");
        builder.AppendLine("        float secondary = input[idx + 1];");
        AppendLargeComputationBlocks(builder, kernelBlocks, 73, "acc", "secondary", "input", "idx");
        builder.AppendLine("        output[idx] = acc + secondary;");
        builder.AppendLine("    }");
        builder.AppendLine("}");
        return builder.ToString();
    }

    private static void AppendLargeComputationBlocks(
        StringBuilder builder,
        int blockCount,
        int seedOffset,
        string accVar,
        string auxVar,
        string ptrName,
        string indexVar)
    {
        for (var block = 0; block < blockCount; block++)
        {
            var offset = (block + seedOffset) & 7;
            var weight = ((block + seedOffset) % 7 + 1) * 0.125f;
            var threshold = ((block + seedOffset) % 5 + 2) * 0.5f;
            var weightLiteral = weight.ToString("0.0###", CultureInfo.InvariantCulture);
            var thresholdLiteral = threshold.ToString("0.0###", CultureInfo.InvariantCulture);

            builder.AppendLine(
                CultureInfo.InvariantCulture,
                $"        {accVar} = MathF.FusedMultiplyAdd({accVar}, 0.995f, {ptrName}[{indexVar} + {offset}] * {weightLiteral}f);");
            builder.AppendLine(CultureInfo.InvariantCulture, $"        {auxVar} = MathF.Sqrt(MathF.Abs({accVar} - {auxVar}) + 1.0f);");
            builder.AppendLine(CultureInfo.InvariantCulture, $"        if ({auxVar} > {thresholdLiteral}f)");
            builder.AppendLine(CultureInfo.InvariantCulture, $"            {accVar} = {accVar} - MathF.Floor({auxVar}) * 0.25f;");
            builder.AppendLine(CultureInfo.InvariantCulture, $"        {auxVar} = ({accVar} > {auxVar}) ? ({auxVar} + 0.125f) : ({auxVar} * 0.875f + 0.0625f);");
            builder.AppendLine(CultureInfo.InvariantCulture, $"        {accVar} = {accVar} + {auxVar} * 0.03125f;");
        }
    }

    private static string BuildChainedLocalWarningSource(int chainDepth, int branchCount)
    {
        var builder = new StringBuilder(8192);
        AppendChainedLocalHeader(builder);
        for (var step = 1; step <= chainDepth; step++)
            builder.AppendLine(CultureInfo.InvariantCulture, $"        float v{step:D2} = v{step - 1:D2} + v{step - 1:D2};");

        builder.AppendLine(CultureInfo.InvariantCulture, $"        float acc = v{chainDepth:D2};");
        builder.AppendLine("        if (tid == 0)");
        builder.AppendLine("        {");
        builder.AppendLine("            sharedBuf[0] = acc;");
        builder.AppendLine("        }");
        builder.AppendLine("        else if (tid < 16)");
        builder.AppendLine("        {");
        builder.AppendLine(CultureInfo.InvariantCulture, $"            acc = v{chainDepth:D2} > 0.0f ? acc + v{chainDepth / 2:D2} : acc - v{chainDepth / 2:D2};");
        builder.AppendLine("        }");
        builder.AppendLine("        else");
        builder.AppendLine("        {");
        builder.AppendLine(CultureInfo.InvariantCulture, $"            acc = tid < 24 ? acc + v{chainDepth - 4:D2} : acc - v{chainDepth - 4:D2};");
        builder.AppendLine("        }");
        AppendChainedLocalBranches(builder, branchCount, chainDepth);
        builder.AppendLine("        if (tid < 32)");
        builder.AppendLine("        {");
        builder.AppendLine("            sharedBuf[tid] = acc;");
        builder.AppendLine("        }");
        builder.AppendLine("        __syncthreads();");
        builder.AppendLine("        if (active)");
        builder.AppendLine("        {");
        builder.AppendLine(CultureInfo.InvariantCulture, $"            float picked = (tid & 1) == 0 ? sharedBuf[0] + v{chainDepth:D2} : sharedBuf[tid & 31] - v{chainDepth - 1:D2};");
        builder.AppendLine(CultureInfo.InvariantCulture, $"            output[idx] = picked > 0.0f ? picked + v{chainDepth - 2:D2} : picked - v{chainDepth - 3:D2};");
        builder.AppendLine("        }");
        builder.AppendLine("    }");
        builder.AppendLine("}");
        return builder.ToString();
    }

    private static void AppendChainedLocalHeader(StringBuilder builder)
    {
        builder.AppendLine("using System;");
        builder.AppendLine("using Supprocom.CSharp2CUDA;");
        builder.AppendLine("using static Supprocom.CSharp2CUDA.Functions.CudaCalls;");
        builder.AppendLine();
        builder.AppendLine("namespace PerfGateChainedLocals;");
        builder.AppendLine();
        builder.AppendLine("[TranspileToCUDA]");
        builder.AppendLine("public static unsafe class ChainedLocalWarningModule");
        builder.AppendLine("{");
        builder.AppendLine("    [CudaGlobal(Name = \"chained_local_kernel\")]");
        builder.AppendLine("    public static void Run(float* input, float* output, int count)");
        builder.AppendLine("    {");
        builder.AppendLine("        int tid = (int)threadIdx.x;");
        builder.AppendLine("        int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);");
        builder.AppendLine("        bool active = idx < count;");
        builder.AppendLine("        Span<float> sharedBuf = sharedArray<float>(\"chain_shared\", 32);");
        builder.AppendLine("        float v00 = (active ? input[idx] : 0.0f) + (float)tid;");
    }

    private static void AppendChainedLocalBranches(StringBuilder builder, int branchCount, int chainDepth)
    {
        for (var branch = 0; branch < branchCount; branch++)
        {
            var left = branch * 2 % (chainDepth - 2) + 1;
            var right = left + 1;
            var bitMask = 1 << (branch & 3);
            builder.AppendLine(CultureInfo.InvariantCulture, $"        if ((tid & {bitMask}) == 0)");
            builder.AppendLine(CultureInfo.InvariantCulture, $"            acc = v{left:D2} > 0.0f ? acc + v{right:D2} : acc - v{right:D2};");
            builder.AppendLine("        else");
            builder.AppendLine(CultureInfo.InvariantCulture, $"            acc = v{right:D2} > 0.0f ? acc + v{left:D2} : acc - v{left:D2};");
        }
    }

    private static string BuildMultiUnitSource(int unitIndex)
    {
        var suffix = unitIndex.ToString("D2", CultureInfo.InvariantCulture);
        var builder = new StringBuilder(16 * 1024);
        builder.AppendLine("using System;");
        builder.AppendLine("using Supprocom.CSharp2CUDA;");
        builder.AppendLine("using static Supprocom.CSharp2CUDA.Functions.CudaCalls;");
        builder.AppendLine();
        builder.AppendLine(CultureInfo.InvariantCulture, $"namespace PerfGateUnit{suffix};");
        builder.AppendLine();
        builder.AppendLine(CultureInfo.InvariantCulture, $"public struct State{suffix}");
        builder.AppendLine("{");
        builder.AppendLine("    public float Value;");
        builder.AppendLine("    public float Weight;");
        builder.AppendLine("    public int Flags;");
        builder.AppendLine("    public int Step;");
        builder.AppendLine("}");
        builder.AppendLine();
        builder.AppendLine("[TranspileToCUDA]");
        builder.AppendLine(CultureInfo.InvariantCulture, $"public static unsafe class Unit{suffix}Module");
        builder.AppendLine("{");

        for (var helperIndex = 0; helperIndex < MultiUnitHelperCount; helperIndex++)
            AppendMultiUnitHelper(builder, suffix, helperIndex);

        AppendMultiUnitKernel(builder, suffix);
        builder.AppendLine("}");
        return builder.ToString();
    }

    private static void AppendMultiUnitHelper(StringBuilder builder, string suffix, int helperIndex)
    {
        var scale = (0.125f * (helperIndex + 1)).ToString("0.0###", CultureInfo.InvariantCulture);
        builder.AppendLine("    [CudaDevice]");
        builder.AppendLine(CultureInfo.InvariantCulture, $"    private static float Unit{suffix}Combine{helperIndex}(ref State{suffix} state, float* values, int index, int count)");
        builder.AppendLine("    {");
        builder.AppendLine("        float acc = state.Value;");
        builder.AppendLine("        float weight = state.Weight;");
        builder.AppendLine("        int limit = count < 8 ? count : 8;");
        builder.AppendLine("        for (int k = 0; k < limit; k++)");
        builder.AppendLine("        {");
        builder.AppendLine("            float sample = values[index + k];");
        builder.AppendLine(CultureInfo.InvariantCulture, $"            acc = MathF.FusedMultiplyAdd(acc, weight, sample * {scale}f);");
        builder.AppendLine("            if ((state.Flags & 1) != 0)");
        builder.AppendLine("                acc = MathF.Sqrt(MathF.Abs(acc) + 1.0f);");
        builder.AppendLine("            else");
        builder.AppendLine("                acc = acc - MathF.Floor(acc) * 0.125f;");
        builder.AppendLine("        }");

        for (var step = 0; step < 5; step++)
        {
            var offset = (helperIndex + step) & 7;
            var factor = (0.25f + step * 0.0625f).ToString("0.0###", CultureInfo.InvariantCulture);
            builder.AppendLine(CultureInfo.InvariantCulture, $"        float tap{step} = values[index + {offset}];");
            builder.AppendLine(CultureInfo.InvariantCulture, $"        acc = MathF.FusedMultiplyAdd(acc, 0.99f, tap{step} * {factor}f);");
            builder.AppendLine(CultureInfo.InvariantCulture, $"        if (tap{step} > acc)");
            builder.AppendLine(CultureInfo.InvariantCulture, $"            acc = MathF.Ceiling(acc) * 0.5f + tap{step} * 0.25f;");
            builder.AppendLine("        acc = (acc > 0.0f) ? (acc + 0.0625f) : (acc - 0.0625f);");
        }

        builder.AppendLine("        state.Value = acc;");
        builder.AppendLine("        state.Step += 1;");
        builder.AppendLine("        return acc;");
        builder.AppendLine("    }");
        builder.AppendLine();
    }

    private static void AppendMultiUnitKernel(StringBuilder builder, string suffix)
    {
        builder.AppendLine(CultureInfo.InvariantCulture, $"    [CudaGlobal(Name = \"unit_{suffix}_kernel\")]");
        builder.AppendLine(CultureInfo.InvariantCulture, $"    public static void Run{suffix}(State{suffix}* states, float* input, float* output, int count)");
        builder.AppendLine("    {");
        builder.AppendLine("        int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);");
        builder.AppendLine("        if (idx + 8 >= count)");
        builder.AppendLine("            return;");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        State{suffix} local = states[idx];");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        float v0 = Unit{suffix}Combine0(ref local, input, idx, 8);");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        float v1 = Unit{suffix}Combine1(ref local, input, idx, 8);");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        float v2 = Unit{suffix}Combine2(ref local, input, idx, 8);");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        float v3 = Unit{suffix}Combine3(ref local, input, idx, 8);");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        float v4 = Unit{suffix}Combine4(ref local, input, idx, 8);");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        float v5 = Unit{suffix}Combine5(ref local, input, idx, 8);");
        builder.AppendLine("        double damped = Math.Sqrt(Math.Abs((double)(v0 + v1)) + 1.0) + Math.FusedMultiplyAdd((double)v2, 0.5, (double)v3);");
        builder.AppendLine("        float combined = (float)damped + v4 + v5;");
        builder.AppendLine("        float neighbor = input[idx + 1];");
        builder.AppendLine("        states[idx] = local;");
        builder.AppendLine("        output[idx] = combined > neighbor ? combined : (combined + neighbor) * 0.5f;");
        builder.AppendLine("    }");
    }

    private static string BuildSharedMemoryFallbackUnitSource(int unitIndex)
    {
        var suffix = unitIndex.ToString("D2", CultureInfo.InvariantCulture);
        return string.Create(
            CultureInfo.InvariantCulture,
            $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            namespace PerfGateShared{{suffix}};

            [TranspileToCUDA]
            public static unsafe class SharedUnit{{suffix}}Module
            {
                [CudaGlobal(Name = "shared_unit_{{suffix}}_kernel")]
                public static void Run(float* input, float* output, int count)
                {
                    int tid = (int)threadIdx.x;
                    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
                    Span<float> tile = sharedArray<float>("tile_{{suffix}}", 64);
                    int lane = tid & 63;
                    float value = idx < count ? input[idx] : 0.0f;
                    tile[lane] = value;
                    __syncthreads();
                    if (idx < count)
                    {
                        float neighbor = tile[(lane + 1) & 63];
                        output[idx] = value + neighbor;
                    }
                }
            }
            """);
    }

    private static string BuildSweepUnitSource(int fileIndex)
    {
        var suffix = fileIndex.ToString("D2", CultureInfo.InvariantCulture);
        var bias = ((fileIndex + 1) * 0.125f).ToString("0.0###", CultureInfo.InvariantCulture);
        var factor = (0.5f + fileIndex * 0.0625f).ToString("0.0###", CultureInfo.InvariantCulture);
        var builder = new StringBuilder(2048);
        builder.AppendLine("using System;");
        builder.AppendLine("using Supprocom.CSharp2CUDA;");
        builder.AppendLine("using static Supprocom.CSharp2CUDA.Functions.CudaCalls;");
        builder.AppendLine();
        builder.AppendLine(CultureInfo.InvariantCulture, $"namespace PerfGateSweep{suffix};");
        builder.AppendLine();
        builder.AppendLine(CultureInfo.InvariantCulture, $"public struct Item{suffix}");
        builder.AppendLine("{");
        builder.AppendLine("    public float X;");
        builder.AppendLine("    public float Y;");
        builder.AppendLine("    public float Scale;");
        builder.AppendLine("    public int Tag;");
        builder.AppendLine("}");
        builder.AppendLine();
        builder.AppendLine("[TranspileToCUDA]");
        builder.AppendLine(CultureInfo.InvariantCulture, $"public static unsafe class Sweep{suffix}Module");
        builder.AppendLine("{");
        AppendSweepHelpers(builder, suffix, bias, factor);
        builder.AppendLine(CultureInfo.InvariantCulture, $"    [CudaGlobal(Name = \"sweep_{suffix}_kernel\")]");
        builder.AppendLine(CultureInfo.InvariantCulture, $"    public static void Run(Item{suffix}* items, float* input, float* output, int count)");
        builder.AppendLine("    {");
        builder.AppendLine("        int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);");
        builder.AppendLine("        if (idx + 4 >= count)");
        builder.AppendLine("            return;");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        Item{suffix} item = items[idx];");
        builder.AppendLine("        float a = TransformA(ref item, input, idx);");
        builder.AppendLine("        float b = TransformB(item, a);");
        builder.AppendLine("        items[idx] = item;");
        builder.AppendLine("        output[idx] = a > b ? a : b;");
        builder.AppendLine("    }");
        builder.AppendLine("}");
        return builder.ToString();
    }

    private static void AppendSweepHelpers(
        StringBuilder builder,
        string suffix,
        string bias,
        string factor)
    {
        builder.AppendLine("    [CudaDevice]");
        builder.AppendLine(CultureInfo.InvariantCulture, $"    private static float TransformA(ref Item{suffix} item, float* input, int idx)");
        builder.AppendLine("    {");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        float sum = item.X + {bias}f;");
        builder.AppendLine("        for (int k = 0; k < 4; k++)");
        builder.AppendLine("        {");
        builder.AppendLine("            float sample = input[idx + k];");
        builder.AppendLine(CultureInfo.InvariantCulture, $"            sum = MathF.FusedMultiplyAdd(sum, item.Scale, sample * {factor}f);");
        builder.AppendLine("            if ((item.Tag & 1) != 0)");
        builder.AppendLine("                sum = MathF.Sqrt(MathF.Abs(sum) + 1.0f);");
        builder.AppendLine("        }");
        builder.AppendLine("        item.X = sum;");
        builder.AppendLine("        return sum;");
        builder.AppendLine("    }");
        builder.AppendLine();
        builder.AppendLine("    [CudaDevice]");
        builder.AppendLine(CultureInfo.InvariantCulture, $"    private static float TransformB(Item{suffix} item, float seed)");
        builder.AppendLine("    {");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        float adjusted = MathF.FusedMultiplyAdd(item.Y, {factor}f, seed);");
        builder.AppendLine("        float floored = MathF.Floor(adjusted);");
        builder.AppendLine(CultureInfo.InvariantCulture, $"        return adjusted > floored ? adjusted - floored * 0.25f : adjusted + {bias}f;");
        builder.AppendLine("    }");
        builder.AppendLine();
    }

    private static CudaTranspilationOptions CreateColdOptions(string sourceRoot) => new()
    {
        EmitLineDirectives = true,
        SourceRoot = sourceRoot,
        Cache = new CudaTranspilationCache(maxMemoryEntries: 0)
    };

    private static CudaTranspilationOptions CreateColdCompilationOptions() => new()
    {
        EmitLineDirectives = true,
        Cache = new CudaTranspilationCache(maxMemoryEntries: 0)
    };

    private static CSharpCompilation CreateRealProjectCompilation(string kernelSource) =>
        CreateCompilationWithParseOptions(
            new CSharpParseOptions(LanguageVersion.CSharp14, preprocessorSymbols: SdkPreprocessorSymbols),
            [
                (".NETCoreApp,Version=v10.0.AssemblyAttributes.cs", SdkAssemblyAttributesSource),
                ("SampleCudaProject.AssemblyInfo.cs", SdkAssemblyInfoSource),
                ("SampleCudaProject.GlobalUsings.g.cs", SdkGlobalUsingsSource),
                ("RealProjectLargeKernel.cuda.cs", kernelSource)
            ],
            new DefaultSyntaxTreeOptionsProvider());

    private static CSharpCompilation CreateCompilationWithParseOptions(
        CSharpParseOptions parseOptions,
        ReadOnlySpan<(string Path, string Source)> files,
        SyntaxTreeOptionsProvider? optionsProvider = null)
    {
        var template = CudaTestCompiler.CreateCompilation(WarmupSource, "Template.cuda.cs");
        var trees = new SyntaxTree[files.Length];
        for (var index = 0; index < files.Length; index++)
        {
            trees[index] = CSharpSyntaxTree.ParseText(
                SourceText.From(files[index].Source, Utf8NoBom, SourceHashAlgorithm.Sha256),
                parseOptions,
                files[index].Path);
        }

        var compilationOptions = optionsProvider is null
            ? template.Options
            : template.Options.WithSyntaxTreeOptionsProvider(optionsProvider);
        return CSharpCompilation.Create(
            "SampleCudaProject",
            trees,
            template.References,
            compilationOptions);
    }

    private static (CudaTranspilationResult Result, double ElapsedMs) TranspileFilesColdTimed(
        string[] paths,
        CudaTranspilationOptions options)
    {
        var startTimestamp = Stopwatch.GetTimestamp();
        var result = CudaTranspiler.TranspileFiles(paths, DefaultCompilationOptions, options);
        var elapsedMs = Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds;
        return (result, elapsedMs);
    }

    private static void AssertSucceededWithoutErrors(CudaTranspilationResult result)
    {
        Assert.True(result.Succeeded, FormatDiagnostics(result));
        Assert.DoesNotContain(
            result.Diagnostics,
            static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error);
    }

    private static int CountLines(string text)
    {
        var lines = 1;
        foreach (var ch in text)
        {
            if (ch == '\n')
                lines++;
        }
        return lines;
    }

    private static string CreateTempDirectory()
    {
        var path = Path.GetFullPath(Path.Combine(
            Path.GetTempPath(),
            string.Concat("csharp2cuda-perf-gates-", Guid.NewGuid().ToString("N", CultureInfo.InvariantCulture))));
        _ = Directory.CreateDirectory(path);
        return path;
    }

    private static string WriteSourceFile(string directory, string fileName, string source)
    {
        var path = Path.Combine(directory, fileName);
        File.WriteAllText(path, source, Utf8NoBom);
        return path;
    }

    private static void DeleteTempDirectory(string directory)
    {
        try
        {
            if (Directory.Exists(directory))
                Directory.Delete(directory, recursive: true);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    private static string Sha256Hex(string text) =>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));

    private static string FormatDiagnostics(CudaTranspilationResult result)
    {
        var builder = new StringBuilder();
        var first = true;
        foreach (var diagnostic in result.Diagnostics)
        {
            if (!first)
                builder.AppendLine();
            builder.Append(diagnostic.ToString());
            first = false;
        }
        return builder.ToString();
    }

    private sealed class DefaultSyntaxTreeOptionsProvider : SyntaxTreeOptionsProvider
    {
        public override GeneratedKind IsGenerated(SyntaxTree tree, CancellationToken cancellationToken) =>
            GeneratedKind.NotGenerated;

        public override bool TryGetDiagnosticValue(
            SyntaxTree tree,
            string diagnosticId,
            CancellationToken cancellationToken,
            out ReportDiagnostic severity)
        {
            severity = ReportDiagnostic.Default;
            return false;
        }

        public override bool TryGetGlobalDiagnosticValue(
            string diagnosticId,
            CancellationToken cancellationToken,
            out ReportDiagnostic severity)
        {
            severity = ReportDiagnostic.Default;
            return false;
        }
    }
}
