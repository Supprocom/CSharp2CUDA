using System.Globalization;
using System.Text;

namespace Supprocom.CSharp2CUDA;

/// <summary>
/// Compares emitted CUDA source with an expected text and describes the differences as a unified diff.
/// </summary>
public static class CudaSourceComparison
{
    /// <summary>
    /// Compares <paramref name="actual"/> with <paramref name="expected"/>.
    /// </summary>
    /// <param name="expected">The expected text, for example a golden file.</param>
    /// <param name="actual">The text to check.</param>
    /// <param name="options">The comparison options, or <see langword="null"/> for the defaults.</param>
    /// <returns>The comparison result.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="expected"/> or <paramref name="actual"/> is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><see cref="CudaSourceComparisonOptions.ContextLines"/> is negative, or <see cref="CudaSourceComparisonOptions.MaxHunks"/> is zero or less.</exception>
    public static CudaSourceComparisonResult Compare(
        string expected,
        string actual,
        CudaSourceComparisonOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(expected);
        ArgumentNullException.ThrowIfNull(actual);
        options ??= new CudaSourceComparisonOptions();
        ArgumentOutOfRangeException.ThrowIfNegative(options.ContextLines, nameof(options));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.MaxHunks, nameof(options));

        if (options.NormalizeLineEndings)
        {
            expected = Normalize(expected);
            actual = Normalize(actual);
        }

        if (string.Equals(expected, actual, StringComparison.Ordinal))
            return new CudaSourceComparisonResult(true, null, string.Empty);

        var expectedLines = SplitLines(expected);
        var actualLines = SplitLines(actual);
        var (expectedIds, actualIds) = Intern(expectedLines, actualLines);
        var prefix = 0;
        var shortest = Math.Min(expectedIds.Length, actualIds.Length);
        while (prefix < shortest && expectedIds[prefix] == actualIds[prefix])
            prefix++;

        var diff = new MyersDiff(expectedIds, actualIds);
        diff.Run();
        var operations = BuildOperations(expectedLines.Length, actualLines.Length, diff);
        var unified = FormatUnifiedDiff(expectedLines, actualLines, operations, options);
        return new CudaSourceComparisonResult(false, prefix + 1, unified);
    }

    private static string Normalize(string text) =>
        text.Contains('\r', StringComparison.Ordinal)
            ? text.Replace("\r\n", "\n", StringComparison.Ordinal).Replace('\r', '\n')
            : text;

    // Every line keeps its terminating line feed, so a missing final line feed is a visible difference.
    private static string[] SplitLines(string text)
    {
        var lines = new List<string>();
        var start = 0;
        while (start < text.Length)
        {
            var end = text.IndexOf('\n', start);
            end = end < 0 ? text.Length : end + 1;
            lines.Add(text[start..end]);
            start = end;
        }

        return [.. lines];
    }

    private static (int[] Expected, int[] Actual) Intern(string[] expected, string[] actual)
    {
        var ids = new Dictionary<string, int>(expected.Length + actual.Length, StringComparer.Ordinal);
        return (Convert(expected), Convert(actual));

        int[] Convert(string[] lines)
        {
            var result = new int[lines.Length];
            for (var index = 0; index < lines.Length; index++)
            {
                if (!ids.TryGetValue(lines[index], out var id))
                {
                    id = ids.Count;
                    ids.Add(lines[index], id);
                }

                result[index] = id;
            }

            return result;
        }
    }

    // One entry per line of the merged sequence: ' ' unchanged, '-' only expected, '+' only actual.
    private static List<(char Kind, int ExpectedIndex, int ActualIndex)> BuildOperations(
        int expectedCount,
        int actualCount,
        MyersDiff diff)
    {
        var operations = new List<(char Kind, int ExpectedIndex, int ActualIndex)>();
        var e = 0;
        var a = 0;
        while (e < expectedCount || a < actualCount)
        {
            if (e < expectedCount && diff.Deleted[e])
            {
                operations.Add(('-', e, a));
                e++;
            }
            else if (a < actualCount && diff.Inserted[a])
            {
                operations.Add(('+', e, a));
                a++;
            }
            else
            {
                operations.Add((' ', e, a));
                e++;
                a++;
            }
        }

        return operations;
    }

    private static List<(int Start, int End)> BuildHunks(
        List<(char Kind, int ExpectedIndex, int ActualIndex)> operations,
        int contextLines)
    {
        var hunks = new List<(int Start, int End)>();
        for (var index = 0; index < operations.Count; index++)
        {
            if (operations[index].Kind == ' ')
                continue;
            var start = Math.Max(0, index - contextLines);
            var changeEnd = index;
            while (changeEnd + 1 < operations.Count && operations[changeEnd + 1].Kind != ' ')
                changeEnd++;
            var end = (int)Math.Min((long)operations.Count, (long)changeEnd + 1 + contextLines);
            if (hunks.Count > 0 && start <= hunks[^1].End)
                hunks[^1] = (hunks[^1].Start, end);
            else
                hunks.Add((start, end));
            index = changeEnd;
        }

        return hunks;
    }

    private static string FormatUnifiedDiff(
        string[] expected,
        string[] actual,
        List<(char Kind, int ExpectedIndex, int ActualIndex)> operations,
        CudaSourceComparisonOptions options)
    {
        var hunks = BuildHunks(operations, options.ContextLines);
        var builder = new StringBuilder();
        builder.Append("--- expected\n+++ actual\n");
        var written = Math.Min(hunks.Count, options.MaxHunks);
        for (var hunkIndex = 0; hunkIndex < written; hunkIndex++)
            AppendHunk(builder, expected, actual, operations, hunks[hunkIndex]);

        if (hunks.Count > written)
        {
            builder.Append("... ").Append((hunks.Count - written).ToString(CultureInfo.InvariantCulture))
                .Append(" more hunks\n");
        }

        return builder.ToString();
    }

    private static void AppendHunk(
        StringBuilder builder,
        string[] expected,
        string[] actual,
        List<(char Kind, int ExpectedIndex, int ActualIndex)> operations,
        (int Start, int End) hunk)
    {
        var expectedCount = 0;
        var actualCount = 0;
        for (var index = hunk.Start; index < hunk.End; index++)
        {
            if (operations[index].Kind != '+')
                expectedCount++;
            if (operations[index].Kind != '-')
                actualCount++;
        }

        // An empty side is numbered by the line before it, as in other unified diffs.
        var expectedBefore = operations[hunk.Start].ExpectedIndex;
        var actualBefore = operations[hunk.Start].ActualIndex;
        builder.Append("@@ -")
            .Append((expectedCount == 0 ? expectedBefore : expectedBefore + 1).ToString(CultureInfo.InvariantCulture))
            .Append(',').Append(expectedCount.ToString(CultureInfo.InvariantCulture))
            .Append(" +")
            .Append((actualCount == 0 ? actualBefore : actualBefore + 1).ToString(CultureInfo.InvariantCulture))
            .Append(',').Append(actualCount.ToString(CultureInfo.InvariantCulture))
            .Append(" @@\n");
        for (var index = hunk.Start; index < hunk.End; index++)
        {
            var (kind, expectedIndex, actualIndex) = operations[index];
            var line = kind == '+' ? actual[actualIndex] : expected[expectedIndex];
            builder.Append(kind).Append(line);
            if (!line.EndsWith('\n'))
                builder.Append("\n\\ No newline at end of file\n");
        }
    }

    /// <summary>
    /// The linear-space variant of the Myers difference algorithm: time O((N+M)D), memory O(N+M).
    /// </summary>
    private sealed class MyersDiff(int[] expected, int[] actual)
    {
        // The furthest position of a diagonal that no path has reached. Every reached position is 0 or more.
        private const int Unreached = -1;

        private readonly int[] forward = new int[(((expected.Length + actual.Length + 1) / 2) + 1) * 2 + 2];
        private readonly int[] backward = new int[(((expected.Length + actual.Length + 1) / 2) + 1) * 2 + 2];

        // State of the current middle-snake search, over expected[expectedStart..] and actual[actualStart..].
        private int expectedStart;
        private int expectedEnd;
        private int actualStart;
        private int actualEnd;
        private int n;
        private int m;
        private int offset;
        private int length;
        private int delta;
        private int forwardLow;
        private int forwardHigh;
        private int backwardLow;
        private int backwardHigh;

        public bool[] Deleted { get; } = new bool[expected.Length];

        public bool[] Inserted { get; } = new bool[actual.Length];

        public void Run() => Solve(0, expected.Length, 0, actual.Length);

        private void Solve(int expectedFrom, int expectedTo, int actualFrom, int actualTo)
        {
            while (expectedFrom < expectedTo && actualFrom < actualTo &&
                   expected[expectedFrom] == actual[actualFrom])
            {
                expectedFrom++;
                actualFrom++;
            }

            while (expectedFrom < expectedTo && actualFrom < actualTo &&
                   expected[expectedTo - 1] == actual[actualTo - 1])
            {
                expectedTo--;
                actualTo--;
            }

            if (expectedFrom == expectedTo || actualFrom == actualTo)
            {
                Array.Fill(Deleted, true, expectedFrom, expectedTo - expectedFrom);
                Array.Fill(Inserted, true, actualFrom, actualTo - actualFrom);
                return;
            }

            if (!TryFindMiddle(expectedFrom, expectedTo, actualFrom, actualTo, out var splitX, out var splitY) ||
                (splitX == 0 && splitY == 0) ||
                (splitX == expectedTo - expectedFrom && splitY == actualTo - actualFrom))
            {
                Array.Fill(Deleted, true, expectedFrom, expectedTo - expectedFrom);
                Array.Fill(Inserted, true, actualFrom, actualTo - actualFrom);
                return;
            }

            Solve(expectedFrom, expectedFrom + splitX, actualFrom, actualFrom + splitY);
            Solve(expectedFrom + splitX, expectedTo, actualFrom + splitY, actualTo);
        }

        // Finds a point on a shortest edit path by growing a forward and a backward search until they meet.
        private bool TryFindMiddle(
            int expectedFrom,
            int expectedTo,
            int actualFrom,
            int actualTo,
            out int splitX,
            out int splitY)
        {
            expectedStart = expectedFrom;
            expectedEnd = expectedTo;
            actualStart = actualFrom;
            actualEnd = actualTo;
            n = expectedTo - expectedFrom;
            m = actualTo - actualFrom;
            var maxD = (n + m + 1) / 2;
            offset = maxD;
            length = (2 * maxD) + 2;
            Array.Fill(forward, Unreached, 0, length);
            Array.Fill(backward, Unreached, 0, length);
            forward[offset + 1] = 0;
            backward[offset + 1] = 0;
            delta = n - m;
            forwardLow = 0;
            forwardHigh = 0;
            backwardLow = 0;
            backwardHigh = 0;
            for (var d = 0; d < maxD; d++)
            {
                if (ForwardPass(d, out splitX, out splitY) || BackwardPass(d, out splitX, out splitY))
                    return true;
            }

            splitX = 0;
            splitY = 0;
            return false;
        }

        private bool ForwardPass(int d, out int splitX, out int splitY)
        {
            var odd = delta % 2 != 0;
            for (var k = -d + forwardLow; k <= d - forwardHigh; k += 2)
            {
                var index = offset + k;
                var x = k == -d || (k != d && forward[index - 1] < forward[index + 1])
                    ? forward[index + 1]
                    : forward[index - 1] + 1;
                var y = x - k;
                while (x < n && y < m && expected[expectedStart + x] == actual[actualStart + y])
                {
                    x++;
                    y++;
                }

                forward[index] = x;
                if (x > n)
                {
                    forwardHigh += 2;
                }
                else if (y > m)
                {
                    forwardLow += 2;
                }
                else if (odd)
                {
                    var other = offset + delta - k;
                    if (other >= 0 && other < length && backward[other] != Unreached && x >= n - backward[other])
                    {
                        splitX = x;
                        splitY = y;
                        return true;
                    }
                }
            }

            splitX = 0;
            splitY = 0;
            return false;
        }

        private bool BackwardPass(int d, out int splitX, out int splitY)
        {
            var even = delta % 2 == 0;
            for (var k = -d + backwardLow; k <= d - backwardHigh; k += 2)
            {
                var index = offset + k;
                var x = k == -d || (k != d && backward[index - 1] < backward[index + 1])
                    ? backward[index + 1]
                    : backward[index - 1] + 1;
                var y = x - k;
                while (x < n && y < m && expected[expectedEnd - 1 - x] == actual[actualEnd - 1 - y])
                {
                    x++;
                    y++;
                }

                backward[index] = x;
                if (x > n)
                {
                    backwardHigh += 2;
                }
                else if (y > m)
                {
                    backwardLow += 2;
                }
                else if (even)
                {
                    var other = offset + delta - k;
                    if (other >= 0 && other < length && forward[other] != Unreached && forward[other] >= n - x)
                    {
                        splitX = forward[other];
                        splitY = splitX - (other - offset);
                        return true;
                    }
                }
            }

            splitX = 0;
            splitY = 0;
            return false;
        }
    }
}
