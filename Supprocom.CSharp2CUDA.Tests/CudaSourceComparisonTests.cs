using System.Diagnostics;
using System.Globalization;
using System.Text;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaSourceComparisonTests(ITestOutputHelper output)
{
    private static string Numbered(int count, Func<int, string?>? change = null)
    {
        var builder = new StringBuilder();
        for (var line = 1; line <= count; line++)
        {
            var text = change?.Invoke(line) ?? "l" + line.ToString(CultureInfo.InvariantCulture);
            if (text.Length > 0)
                builder.Append(text).Append('\n');
        }

        return builder.ToString();
    }

    private static string Lines(params string[] lines) =>
        string.Concat(lines.Select(static line => line + "\n"));

    [Fact]
    public void EqualInputsHaveNoDifference()
    {
        var result = CudaSourceComparison.Compare(Numbered(20), Numbered(20));

        Assert.True(result.AreEqual);
        Assert.Null(result.FirstDifferentLine);
        Assert.Equal(string.Empty, result.UnifiedDiff);
    }

    [Fact]
    public void EmptyInputsAreEqual() =>
        Assert.True(CudaSourceComparison.Compare(string.Empty, string.Empty).AreEqual);

    [Fact]
    public void OneChangedLineIsReportedWithContext()
    {
        var result = CudaSourceComparison.Compare(Numbered(10), Numbered(10, static line => line == 5 ? "X" : null));

        Assert.False(result.AreEqual);
        Assert.Equal(5, result.FirstDifferentLine);
        Assert.Equal(
            "--- expected\n+++ actual\n@@ -2,7 +2,7 @@\n l2\n l3\n l4\n-l5\n+X\n l6\n l7\n l8\n",
            result.UnifiedDiff);
    }

    [Fact]
    public void OneInsertedLineIsReportedWithContext()
    {
        var result = CudaSourceComparison.Compare(Numbered(10), Lines("l1", "l2", "l3", "l4", "l5", "new", "l6", "l7", "l8", "l9", "l10"));

        Assert.Equal(6, result.FirstDifferentLine);
        Assert.Equal(
            "--- expected\n+++ actual\n@@ -3,6 +3,7 @@\n l3\n l4\n l5\n+new\n l6\n l7\n l8\n",
            result.UnifiedDiff);
    }

    [Fact]
    public void OneDeletedLineIsReportedWithContext()
    {
        var result = CudaSourceComparison.Compare(Numbered(10), Numbered(10, static line => line == 5 ? string.Empty : null));

        Assert.Equal(5, result.FirstDifferentLine);
        Assert.Equal(
            "--- expected\n+++ actual\n@@ -2,7 +2,6 @@\n l2\n l3\n l4\n-l5\n l6\n l7\n l8\n",
            result.UnifiedDiff);
    }

    [Fact]
    public void ChangeAtTheStart()
    {
        var result = CudaSourceComparison.Compare(Numbered(10), Numbered(10, static line => line == 1 ? "X" : null));

        Assert.Equal(1, result.FirstDifferentLine);
        Assert.Equal(
            "--- expected\n+++ actual\n@@ -1,4 +1,4 @@\n-l1\n+X\n l2\n l3\n l4\n",
            result.UnifiedDiff);
    }

    [Fact]
    public void ChangeAtTheEnd()
    {
        var result = CudaSourceComparison.Compare(Numbered(10), Numbered(10, static line => line == 10 ? "X" : null));

        Assert.Equal(10, result.FirstDifferentLine);
        Assert.Equal(
            "--- expected\n+++ actual\n@@ -7,4 +7,4 @@\n l7\n l8\n l9\n-l10\n+X\n",
            result.UnifiedDiff);
    }

    [Fact]
    public void LinesAddedToAnEmptyTextStartAtZero()
    {
        var result = CudaSourceComparison.Compare(string.Empty, Lines("a", "b"));

        Assert.Equal(1, result.FirstDifferentLine);
        Assert.Equal("--- expected\n+++ actual\n@@ -0,0 +1,2 @@\n+a\n+b\n", result.UnifiedDiff);
    }

    [Fact]
    public void ContextLinesCanBeZero()
    {
        var result = CudaSourceComparison.Compare(
            Numbered(10),
            Numbered(10, static line => line == 5 ? "X" : null),
            new CudaSourceComparisonOptions { ContextLines = 0 });

        Assert.Equal("--- expected\n+++ actual\n@@ -5,1 +5,1 @@\n-l5\n+X\n", result.UnifiedDiff);
    }

    [Fact]
    public void NearbyChangesShareOneHunk()
    {
        var result = CudaSourceComparison.Compare(
            Numbered(12),
            Numbered(12, static line => line is 4 or 8 ? "X" + line.ToString(CultureInfo.InvariantCulture) : null),
            new CudaSourceComparisonOptions { ContextLines = 2 });

        Assert.Equal(
            "--- expected\n+++ actual\n@@ -2,9 +2,9 @@\n l2\n l3\n-l4\n+X4\n l5\n l6\n l7\n-l8\n+X8\n l9\n l10\n",
            result.UnifiedDiff);
    }

    [Fact]
    public void MissingFinalLineFeedIsADifference()
    {
        var result = CudaSourceComparison.Compare("a\nb\n", "a\nb");

        Assert.False(result.AreEqual);
        Assert.Equal(2, result.FirstDifferentLine);
        Assert.Equal(
            "--- expected\n+++ actual\n@@ -1,2 +1,2 @@\n a\n-b\n+b\n\\ No newline at end of file\n",
            result.UnifiedDiff);
    }

    [Theory]
    [InlineData("a\r\nb\r\nc\r\n", "a\nb\nc\n")]
    [InlineData("a\rb\rc\r", "a\nb\nc\n")]
    [InlineData("a\r\nb\nc\r", "a\nb\nc\n")]
    public void LineEndingNormalizationIsOnByDefault(string expected, string actual)
    {
        Assert.True(CudaSourceComparison.Compare(expected, actual).AreEqual);
        Assert.True(CudaSourceComparison.Compare(actual, expected).AreEqual);
    }

    [Fact]
    public void LineEndingNormalizationCanBeSwitchedOff()
    {
        var result = CudaSourceComparison.Compare(
            "a\r\nb\r\n",
            "a\nb\n",
            new CudaSourceComparisonOptions { NormalizeLineEndings = false });

        Assert.False(result.AreEqual);
        Assert.Equal(1, result.FirstDifferentLine);
        Assert.Contains("-a\r\n", result.UnifiedDiff, StringComparison.Ordinal);
        Assert.Contains("+a\n", result.UnifiedDiff, StringComparison.Ordinal);
    }

    [Fact]
    public void RealDifferencesSurviveNormalization()
    {
        var result = CudaSourceComparison.Compare("a\r\nb\r\n", "a\nc\n");

        Assert.Equal(2, result.FirstDifferentLine);
        Assert.Equal("--- expected\n+++ actual\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n", result.UnifiedDiff);
    }

    [Fact]
    public void MaxHunksTruncatesTheDiff()
    {
        var expected = Numbered(30);
        var actual = Numbered(30, static line => line is 3 or 13 or 23 ? "X" + line.ToString(CultureInfo.InvariantCulture) : null);

        var result = CudaSourceComparison.Compare(
            expected,
            actual,
            new CudaSourceComparisonOptions { ContextLines = 1, MaxHunks = 2 });

        Assert.Equal(
            "--- expected\n+++ actual\n" +
            "@@ -2,3 +2,3 @@\n l2\n-l3\n+X3\n l4\n" +
            "@@ -12,3 +12,3 @@\n l12\n-l13\n+X13\n l14\n" +
            "... 1 more hunks\n",
            result.UnifiedDiff);
        var all = CudaSourceComparison.Compare(expected, actual, new CudaSourceComparisonOptions { ContextLines = 1 });
        Assert.DoesNotContain("more hunks", all.UnifiedDiff, StringComparison.Ordinal);
        Assert.Contains("@@ -22,3 +22,3 @@", all.UnifiedDiff, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(-1, 10)]
    [InlineData(3, 0)]
    [InlineData(3, -1)]
    public void InvalidOptionsAreConfigurationErrors(int contextLines, int maxHunks) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaSourceComparison.Compare(
            "a",
            "b",
            new CudaSourceComparisonOptions { ContextLines = contextLines, MaxHunks = maxHunks }));

    [Fact]
    public void NullTextsAreArgumentErrors()
    {
        // "!" on purpose: the argument check is under test.
        Assert.Throws<ArgumentNullException>(() => CudaSourceComparison.Compare(null!, "a"));
        Assert.Throws<ArgumentNullException>(() => CudaSourceComparison.Compare("a", null!));
    }

    [Fact]
    public void SixtyThousandLinesWithThreeChangesAreComparedQuickly()
    {
        var changed = new HashSet<int> { 100, 30000, 59000 };
        var expected = Numbered(60000);
        var actual = Numbered(60000, line => changed.Contains(line) ? "changed " + line.ToString(CultureInfo.InvariantCulture) : null);
        CudaSourceComparison.Compare(Numbered(200), Numbered(200, static line => line == 7 ? "x" : null));

        var stopwatch = Stopwatch.StartNew();
        var result = CudaSourceComparison.Compare(expected, actual);
        stopwatch.Stop();

        output.WriteLine("Myers diff of 60000 lines with 3 changed lines: " + stopwatch.ElapsedMilliseconds.ToString(CultureInfo.InvariantCulture) + " ms");
        Assert.Equal(100, result.FirstDifferentLine);
        Assert.Equal(3, result.UnifiedDiff.Split('\n').Count(static line => line.StartsWith("@@ ", StringComparison.Ordinal)));
        Assert.Contains("@@ -29997,7 +29997,7 @@\n", result.UnifiedDiff, StringComparison.Ordinal);
        Assert.Contains("-l30000\n+changed 30000\n", result.UnifiedDiff, StringComparison.Ordinal);
        Assert.True(stopwatch.ElapsedMilliseconds < 5000, "Took " + stopwatch.ElapsedMilliseconds.ToString(CultureInfo.InvariantCulture) + " ms.");
    }

    [Fact]
    public void CompletelyDifferentTextsStayCorrectAndBoundedInMemory()
    {
        var expected = string.Concat(Enumerable.Range(0, 4000).Select(static index => "e" + index.ToString(CultureInfo.InvariantCulture) + "\n"));
        var actual = string.Concat(Enumerable.Range(0, 3000).Select(static index => "a" + index.ToString(CultureInfo.InvariantCulture) + "\n"));

        var result = CudaSourceComparison.Compare(expected, actual, new CudaSourceComparisonOptions { MaxHunks = 1 });

        Assert.Equal(1, result.FirstDifferentLine);
        Assert.StartsWith("--- expected\n+++ actual\n@@ -1,4000 +1,3000 @@\n-e0\n", result.UnifiedDiff, StringComparison.Ordinal);
    }

    [Fact]
    public void RandomEditsRoundTripAndAreMinimal()
    {
        var state = 20260612u;
        int Next(int limit)
        {
            state = unchecked((state * 1664525u) + 1013904223u);
            return (int)((state >> 8) % (uint)limit);
        }

        for (var trial = 0; trial < 300; trial++)
        {
            var expectedLines = Enumerable.Range(0, Next(40)).Select(_ => "v" + Next(6).ToString(CultureInfo.InvariantCulture)).ToList();
            var actualLines = Enumerable.Range(0, Next(40)).Select(_ => "v" + Next(6).ToString(CultureInfo.InvariantCulture)).ToList();
            var expected = string.Concat(expectedLines.Select(static line => line + "\n"));
            var actual = string.Concat(actualLines.Select(static line => line + "\n"));

            var result = CudaSourceComparison.Compare(
                expected,
                actual,
                new CudaSourceComparisonOptions { ContextLines = 1000, MaxHunks = 1 });

            Assert.Equal(string.Equals(expected, actual, StringComparison.Ordinal), result.AreEqual);
            if (result.AreEqual)
                continue;
            var body = result.UnifiedDiff.Split('\n').Skip(3).Where(static line => line.Length > 0).ToList();
            Assert.Equal(expectedLines, body.Where(static line => line[0] != '+').Select(static line => line[1..]), StringComparer.Ordinal);
            Assert.Equal(actualLines, body.Where(static line => line[0] != '-').Select(static line => line[1..]), StringComparer.Ordinal);
            Assert.Equal(
                expectedLines.Count + actualLines.Count - (2 * LongestCommonSubsequence(expectedLines, actualLines)),
                body.Count(static line => line[0] != ' '));
        }
    }

    private static int LongestCommonSubsequence(List<string> a, List<string> b)
    {
        var width = b.Count + 1;
        var table = new int[(a.Count + 1) * width];
        for (var i = a.Count - 1; i >= 0; i--)
        {
            for (var j = b.Count - 1; j >= 0; j--)
            {
                table[(i * width) + j] = string.Equals(a[i], b[j], StringComparison.Ordinal)
                    ? table[((i + 1) * width) + j + 1] + 1
                    : Math.Max(table[((i + 1) * width) + j], table[(i * width) + j + 1]);
            }
        }

        return table[0];
    }
}
