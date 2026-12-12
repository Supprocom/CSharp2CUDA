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
        ArgumentOutOfRangeException.ThrowIfNegative(options.ContextLines, nameof(options) + "." + nameof(options.ContextLines));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.MaxHunks, nameof(options) + "." + nameof(options.MaxHunks));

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
        var unified = FormatUnifiedDiff(expectedLines, actualLines, diff, options);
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

    private static string FormatUnifiedDiff(
        string[] expected,
        string[] actual,
        MyersDiff diff,
        CudaSourceComparisonOptions options)
    {
        // One entry per line of the merged sequence: ' ' unchanged, '-' only expected, '+' only actual.
        var operations = new List<(char Kind, int ExpectedIndex, int ActualIndex)>();
        var e = 0;
        var a = 0;
        while (e < expected.Length || a < actual.Length)
        {
            if (e < expected.Length && diff.Deleted[e])
            {
                operations.Add(('-', e, a));
                e++;
            }
            else if (a < actual.Length && diff.Inserted[a])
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

        var hunks = new List<(int Start, int End)>();
        for (var index = 0; index < operations.Count; index++)
        {
            if (operations[index].Kind == ' ')
                continue;
            var start = Math.Max(0, index - options.ContextLines);
            var changeEnd = index;
            while (changeEnd + 1 < operations.Count && operations[changeEnd + 1].Kind != ' ')
                changeEnd++;
            var end = (int)Math.Min((long)operations.Count, (long)changeEnd + 1 + options.ContextLines);
            if (hunks.Count > 0 && start <= hunks[^1].End)
                hunks[^1] = (hunks[^1].Start, end);
            else
                hunks.Add((start, end));
            index = changeEnd;
        }

        var builder = new StringBuilder();
        builder.Append("--- expected\n+++ actual\n");
        var written = Math.Min(hunks.Count, options.MaxHunks);
        for (var hunkIndex = 0; hunkIndex < written; hunkIndex++)
        {
            var (start, end) = hunks[hunkIndex];
            var expectedCount = 0;
            var actualCount = 0;
            for (var index = start; index < end; index++)
            {
                if (operations[index].Kind != '+')
                    expectedCount++;
                if (operations[index].Kind != '-')
                    actualCount++;
            }

            var expectedBefore = operations[start].ExpectedIndex;
            var actualBefore = operations[start].ActualIndex;
            builder.Append("@@ -")
                .Append(((expectedCount == 0 ? expectedBefore : expectedBefore + 1)).ToString(CultureInfo.InvariantCulture))
                .Append(',').Append(expectedCount.ToString(CultureInfo.InvariantCulture))
                .Append(" +")
                .Append(((actualCount == 0 ? actualBefore : actualBefore + 1)).ToString(CultureInfo.InvariantCulture))
                .Append(',').Append(actualCount.ToString(CultureInfo.InvariantCulture))
                .Append(" @@\n");
            for (var index = start; index < end; index++)
            {
                var (kind, expectedIndex, actualIndex) = operations[index];
                var line = kind == '+' ? actual[actualIndex] : expected[expectedIndex];
                builder.Append(kind);
                if (line.EndsWith('\n'))
                {
                    builder.Append(line);
                }
                else
                {
                    builder.Append(line).Append("\n\\ No newline at end of file\n");
                }
            }
        }

        if (hunks.Count > written)
        {
            builder.Append("... ").Append((hunks.Count - written).ToString(CultureInfo.InvariantCulture))
                .Append(" more hunks\n");
        }

        return builder.ToString();
    }

    /// <summary>
    /// The linear-space variant of the Myers difference algorithm: time O((N+M)D), memory O(N+M).
    /// </summary>
    private sealed class MyersDiff(int[] expected, int[] actual)
    {
        private readonly int[] forward = new int[(((expected.Length + actual.Length + 1) / 2) + 1) * 2 + 2];
        private readonly int[] backward = new int[(((expected.Length + actual.Length + 1) / 2) + 1) * 2 + 2];

        public bool[] Deleted { get; } = new bool[expected.Length];

        public bool[] Inserted { get; } = new bool[actual.Length];

        public void Run() => Solve(0, expected.Length, 0, actual.Length);

        private void Solve(int expectedStart, int expectedEnd, int actualStart, int actualEnd)
        {
            while (expectedStart < expectedEnd && actualStart < actualEnd &&
                   expected[expectedStart] == actual[actualStart])
            {
                expectedStart++;
                actualStart++;
            }

            while (expectedStart < expectedEnd && actualStart < actualEnd &&
                   expected[expectedEnd - 1] == actual[actualEnd - 1])
            {
                expectedEnd--;
                actualEnd--;
            }

            if (expectedStart == expectedEnd)
            {
                for (var index = actualStart; index < actualEnd; index++)
                    Inserted[index] = true;
                return;
            }

            if (actualStart == actualEnd)
            {
                for (var index = expectedStart; index < expectedEnd; index++)
                    Deleted[index] = true;
                return;
            }

            if (!TryFindMiddle(expectedStart, expectedEnd, actualStart, actualEnd, out var splitX, out var splitY) ||
                (splitX == 0 && splitY == 0) ||
                (splitX == expectedEnd - expectedStart && splitY == actualEnd - actualStart))
            {
                for (var index = expectedStart; index < expectedEnd; index++)
                    Deleted[index] = true;
                for (var index = actualStart; index < actualEnd; index++)
                    Inserted[index] = true;
                return;
            }

            Solve(expectedStart, expectedStart + splitX, actualStart, actualStart + splitY);
            Solve(expectedStart + splitX, expectedEnd, actualStart + splitY, actualEnd);
        }

        // Finds a point on a shortest edit path by growing a forward and a backward search until they meet.
        private bool TryFindMiddle(
            int expectedStart,
            int expectedEnd,
            int actualStart,
            int actualEnd,
            out int splitX,
            out int splitY)
        {
            var n = expectedEnd - expectedStart;
            var m = actualEnd - actualStart;
            var maxD = (n + m + 1) / 2;
            var offset = maxD;
            var length = 2 * maxD + 2;
            Array.Fill(forward, -1, 0, length);
            Array.Fill(backward, -1, 0, length);
            forward[offset + 1] = 0;
            backward[offset + 1] = 0;
            var delta = n - m;
            var front = delta % 2 != 0;
            var forwardStart = 0;
            var forwardEnd = 0;
            var backwardStart = 0;
            var backwardEnd = 0;
            for (var d = 0; d < maxD; d++)
            {
                for (var k = -d + forwardStart; k <= d - forwardEnd; k += 2)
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
                        forwardEnd += 2;
                    }
                    else if (y > m)
                    {
                        forwardStart += 2;
                    }
                    else if (front)
                    {
                        var other = offset + delta - k;
                        if (other >= 0 && other < length && backward[other] != -1 && x >= n - backward[other])
                        {
                            splitX = x;
                            splitY = y;
                            return true;
                        }
                    }
                }

                for (var k = -d + backwardStart; k <= d - backwardEnd; k += 2)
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
                        backwardEnd += 2;
                    }
                    else if (y > m)
                    {
                        backwardStart += 2;
                    }
                    else if (!front)
                    {
                        var other = offset + delta - k;
                        if (other >= 0 && other < length && forward[other] != -1)
                        {
                            var forwardX = forward[other];
                            if (forwardX >= n - x)
                            {
                                splitX = forwardX;
                                splitY = forwardX - (other - offset);
                                return true;
                            }
                        }
                    }
                }
            }

            splitX = 0;
            splitY = 0;
            return false;
        }
    }
}
