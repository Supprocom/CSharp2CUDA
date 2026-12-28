using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaSourceMappingTests
{
    [Fact]
    public void TranspileReportsEntryPointsAndNormalizedSourceMappings()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class KernelModule
            {
                [CudaGlobal(Name = "run")]
                private static void Run(int* output, int value)
                {
                    output[0] = value + 1;
                }
            }
            """;
        var sourceRoot = Path.GetFullPath(Path.Combine(
            Path.DirectorySeparatorChar.ToString(),
            "csharp2cuda-source-map"));
        var sourcePath = Path.Combine(sourceRoot, "Algorithms", "Kernel.cs");

        var result = CudaTestCompiler.Transpile(
            source,
            new CudaTranspilationOptions { SourceRoot = sourceRoot },
            sourcePath);

        Assert.True(result.Succeeded, FormatDiagnostics(result));
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var entryPoint = Assert.Single(result.EntryPoints);
#pragma warning restore HLQ005
        Assert.Contains("KernelModule.Run", entryPoint.ManagedName, StringComparison.Ordinal);
        Assert.Equal("run", entryPoint.CudaName);
        Assert.NotEmpty(result.SourceMap);
        Assert.All(result.SourceMap, entry =>
            Assert.Equal("Algorithms/Kernel.cs", entry.SourcePath));
        Assert.Contains("\"Algorithms/Kernel.cs\"", result.Source, StringComparison.Ordinal);

#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var sourceLine = source.Split('\n')
            .Select((line, index) => (line, index))
            .Single(item => item.line.Contains("output[0]", StringComparison.Ordinal))
            .index + 1;
#pragma warning restore HLQ005
        var generatedLines = result.Source.Replace("\r\n", "\n", StringComparison.Ordinal)
            .Split('\n');
        Assert.Contains(result.SourceMap, entry =>
            entry.SourceLine == sourceLine &&
            entry.GeneratedLine > 0 &&
            entry.GeneratedLine <= generatedLines.Length &&
            generatedLines[entry.GeneratedLine - 1].Contains("output", StringComparison.Ordinal));
    }

    [Fact]
    public void TranspilePreservesSourceMapWhenLineDirectivesAreDisabled()
    {
        var result = CudaTestCompiler.Transpile(
            MinimalKernel,
            new CudaTranspilationOptions { EmitLineDirectives = false });

        Assert.True(result.Succeeded, FormatDiagnostics(result));
        Assert.DoesNotContain("#line", result.Source, StringComparison.Ordinal);
        Assert.NotEmpty(result.SourceMap);
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        Assert.Single(result.EntryPoints);
#pragma warning restore HLQ005
    }

    [Fact]
    public void TranspileSourceMapDoesNotDependOnNewLineStyle()
    {
        var lineFeed = CudaTestCompiler.Transpile(
            MinimalKernel,
            new CudaTranspilationOptions { NewLine = "\n" });
        var carriageReturn = CudaTestCompiler.Transpile(
            MinimalKernel,
            new CudaTranspilationOptions { NewLine = "\r\n" });

        Assert.True(lineFeed.Succeeded, FormatDiagnostics(lineFeed));
        Assert.True(carriageReturn.Succeeded, FormatDiagnostics(carriageReturn));
        Assert.Equal(lineFeed.EntryPoints.ToArray(), carriageReturn.EntryPoints.ToArray());
        Assert.Equal(lineFeed.SourceMap.ToArray(), carriageReturn.SourceMap.ToArray());
    }

    [Fact]
    public void TranspileFailureReturnsNoEntryPointsOrSourceMap()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class KernelModule
            {
                [CudaGlobal]
                private static object Run() => new object();
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Empty(result.EntryPoints);
        Assert.Empty(result.SourceMap);
    }

    [Fact]
    public void TranspileRejectsRelativeSourceRoot()
    {
        var compilation = CudaTestCompiler.CreateCompilation(MinimalKernel);

        var exception = Assert.Throws<ArgumentException>(() => CudaTranspiler.Transpile(
            compilation,
            new CudaTranspilationOptions { SourceRoot = "relative" }));

        Assert.Contains("fully qualified", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileOutputDoesNotDependOnSyntaxTreeOrder()
    {
        const string firstSource = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class FirstKernel
            {
                [CudaGlobal(Name = "first")]
                private static void Run(int* output) => output[0] = 1;
            }
            """;
        const string secondSource = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class SecondKernel
            {
                [CudaGlobal(Name = "second")]
                private static void Run(int* output) => output[0] = 2;
            }
            """;
        var firstTree = CSharpSyntaxTree.ParseText(firstSource, path: "first.cs");
        var secondTree = CSharpSyntaxTree.ParseText(secondSource, path: "second.cs");
        var template = CudaTestCompiler.CreateCompilation(string.Empty);
        var forward = template.RemoveAllSyntaxTrees().AddSyntaxTrees(firstTree, secondTree);
        var reverse = template.RemoveAllSyntaxTrees().AddSyntaxTrees(secondTree, firstTree);

        var first = CudaTestCompiler.Transpile(forward);
        var second = CudaTestCompiler.Transpile(reverse);

        Assert.True(first.Succeeded, FormatDiagnostics(first));
        Assert.True(second.Succeeded, FormatDiagnostics(second));
        Assert.Equal(first.Source, second.Source);
        Assert.Equal(first.EntryPoints.ToArray(), second.EntryPoints.ToArray());
        Assert.Equal(first.SourceMap.ToArray(), second.SourceMap.ToArray());
    }

    [Fact]
    public void TranspileMapsEveryGeneratedLineOfAStatementToThatStatement()
    {
        var result = CudaTestCompiler.Transpile(StatementKernel);
        Assert.True(result.Succeeded, FormatDiagnostics(result));

#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var method = CSharpSyntaxTree.ParseText(StatementKernel).GetRoot()
            .DescendantNodes().OfType<MethodDeclarationSyntax>().Single();
#pragma warning restore HLQ005
        var statements = method.Body!.DescendantNodesAndSelf()
            .Where(static node => node is StatementSyntax or SwitchSectionSyntax)
            .Select(static node => node.GetLocation().GetLineSpan().StartLinePosition.Line + 1)
            .ToHashSet();
        var sourceLines = StatementKernel.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');

        var generated = result.Source.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');
        var effective = new int[generated.Length];
        var next = 0;
        for (var index = 0; index < generated.Length; index++)
        {
            if (generated[index].StartsWith("#line ", StringComparison.Ordinal))
                next = int.Parse(generated[index].Split(' ')[1], System.Globalization.CultureInfo.InvariantCulture);
            else
                effective[index] = next++;
        }

        var header = Array.FindLastIndex(generated, static line => line.Contains("k_lines(", StringComparison.Ordinal));
        var start = Array.IndexOf(generated, "{", header);
        Assert.True(header >= 0 && start > header, result.Source);
        for (var index = start; index < generated.Length; index++)
        {
            if (generated[index].Length == 0 || generated[index].StartsWith("#line ", StringComparison.Ordinal))
                continue;
            Assert.True(
                statements.Contains(effective[index]),
                $"'{generated[index]}' is reported as line {effective[index]}, where no statement starts.\n{result.Source}");
            // Each marker stands in exactly one statement: a generated line that has it must be reported as that line.
            foreach (var marker in new[] { "101", "202", "303", "404", "505", "606", "707" })
            {
                if (generated[index].Contains(marker, StringComparison.Ordinal))
                    Assert.Contains(marker, sourceLines[effective[index] - 1], StringComparison.Ordinal);
            }
        }

        // The conditional expression becomes several lines, and all of them belong to its statement.
        var conditional = Array.FindIndex(sourceLines, static line => line.Contains("202", StringComparison.Ordinal)) + 1;
        Assert.True(Enumerable.Range(start, generated.Length - start)
            .Count(index => effective[index] == conditional && !generated[index].StartsWith("#line ", StringComparison.Ordinal)) >= 3);
        Assert.All(result.SourceMap, entry =>
            Assert.False(generated[entry.GeneratedLine - 1].StartsWith("#line ", StringComparison.Ordinal)));
    }

    // The empty lines make a line that drifts past its statement fall where no statement starts.
    private const string StatementKernel = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class LineModule
        {
            [CudaConstant]
            private static readonly int[] Table = [10, 20, 30, 40];

            [CudaGlobal(Name = "k_lines")]
            private static void Lines(int* r, int n)
            {
                int a = r[0] + 101;



                int b = n > 0 ? a++ + 202 : a-- - 202;



                int c = Table[a & 3] + Table[b & 3] + 303;



                if (a > 404 && b++ > 404)



                {
                    r[1] = c + 404;



                }



                for (int i = 0; i < n; i++)



                    r[2] += i + 505;



                switch (a)



                {
                    case 606:
                        r[3] = b + 606;



                        break;



                    default:
                        r[3] = c;



                        break;



                }



                while (a++ < 707)



                    b += a + 707;



                do



                    b--;



                while (b > 808);
            }
        }
        """;

    private const string MinimalKernel = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class KernelModule
        {
            [CudaGlobal(Name = "run")]
            private static void Run(int* output)
            {
                output[0] = 1;
            }
        }
        """;

    private static string FormatDiagnostics(CudaTranspilationResult result) =>
        string.Join(Environment.NewLine, result.Diagnostics.Select(static item => item.ToString()));
}
