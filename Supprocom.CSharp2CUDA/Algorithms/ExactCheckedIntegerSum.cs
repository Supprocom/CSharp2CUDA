using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Algorithms;

/// <summary>
/// Self-contained, exact parallel piece-summary algorithms for checked and unchecked
/// <see cref="int"/> and <see cref="long"/> sums and prefix sums.
/// </summary>
/// <remarks>
/// <para>
/// Proof of exactness for <c>checked</c> integer sums (C# signed two's-complement arithmetic):
/// </para>
/// <list type="number">
/// <item>
/// For <see cref="int"/>: each piece computes its exact running total, minimum prefix, and
/// maximum prefix in signed 64-bit <see cref="long"/>. For any span of length at most
/// <see cref="int.MaxValue"/> with values in <c>[int.MinValue, int.MaxValue]</c>, the magnitude
/// of every partial sum (plus any valid <see cref="int"/> starting total) is at most
/// <c>(int.MaxValue + 1L) * 2^31 &lt;= 2^62 + 2^31 &lt; long.MaxValue</c>, so <see cref="long"/>
/// accumulation cannot overflow.
/// </item>
/// <item>
/// For <see cref="long"/>: each piece computes its exact running total, minimum prefix, and
/// maximum prefix in signed 128-bit <see cref="Int128"/>. For any span of length at most
/// <see cref="int.MaxValue"/> with values in <c>[long.MinValue, long.MaxValue]</c>, the magnitude
/// of every partial sum (plus any valid <see cref="long"/> starting total) is at most
/// <c>(int.MaxValue + 1) * 2^63 &lt; 2^95 &lt;&lt; Int128.MaxValue</c>, so <see cref="Int128"/>
/// accumulation cannot overflow.
/// </item>
/// <item>
/// Joining pieces in C#'s order checks whether <c>currentSum + piece.MinPrefix</c> or
/// <c>currentSum + piece.MaxPrefix</c> leaves the target type's range, including cases that
/// overflow and later cancel back into range. The first piece that leaves the range is walked
/// step by step to identify the exact first step index where C# throws
/// <see cref="OverflowException"/> (and, for prefix sums, to write only the elements strictly
/// before that index).
/// </item>
/// </list>
/// </remarks>
internal static class ExactCheckedIntegerSum
{
    internal const int DefaultPieceSize = 1024;

    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct Int32PieceSummary(long Total, long MinPrefix, long MaxPrefix);

    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct Int64PieceSummary(Int128 Total, Int128 MinPrefix, Int128 MaxPrefix);

    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct CheckedInt32SumResult(bool Overflowed, int Value, int FirstOverflowIndex);

    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct CheckedInt64SumResult(bool Overflowed, long Value, int FirstOverflowIndex);

    internal static Int32PieceSummary SummarizeInt32Piece(ReadOnlySpan<int> piece)
    {
        long total = 0L;
        long minPrefix = 0L;
        long maxPrefix = 0L;
        foreach (ref readonly int value in piece)
        {
            total += value;
            if (total < minPrefix)
            {
                minPrefix = total;
            }

            if (total > maxPrefix)
            {
                maxPrefix = total;
            }
        }

        return new Int32PieceSummary(total, minPrefix, maxPrefix);
    }

    internal static Int64PieceSummary SummarizeInt64Piece(ReadOnlySpan<long> piece)
    {
        Int128 total = Int128.Zero;
        Int128 minPrefix = Int128.Zero;
        Int128 maxPrefix = Int128.Zero;
        foreach (ref readonly long value in piece)
        {
            total += value;
            if (total < minPrefix)
            {
                minPrefix = total;
            }

            if (total > maxPrefix)
            {
                maxPrefix = total;
            }
        }

        return new Int64PieceSummary(total, minPrefix, maxPrefix);
    }

    internal static CheckedInt32SumResult SumCheckedInt32(
        ReadOnlySpan<int> values,
        int initialSum = 0,
        int pieceSize = DefaultPieceSize)
    {
        ValidatePieceSize(pieceSize);
        if (values.IsEmpty)
        {
            return new CheckedInt32SumResult(Overflowed: false, initialSum, FirstOverflowIndex: -1);
        }

        int pieceCount = 1 + ((values.Length - 1) / pieceSize);
        Int32PieceSummary[] summaries = SummarizeInt32Pieces(values, pieceSize, pieceCount);

        long currentSum = initialSum;
        for (int p = 0; p < pieceCount; p++)
        {
            Int32PieceSummary summary = summaries[p];
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            if (currentSum + summary.MinPrefix < int.MinValue || currentSum + summary.MaxPrefix > int.MaxValue)
            {
                return FindFirstInt32Overflow(values, start, end, currentSum);
            }

            currentSum += summary.Total;
        }

        return new CheckedInt32SumResult(Overflowed: false, (int)currentSum, FirstOverflowIndex: -1);
    }

    internal static CheckedInt64SumResult SumCheckedInt64(
        ReadOnlySpan<long> values,
        long initialSum = 0L,
        int pieceSize = DefaultPieceSize)
    {
        ValidatePieceSize(pieceSize);
        if (values.IsEmpty)
        {
            return new CheckedInt64SumResult(Overflowed: false, initialSum, FirstOverflowIndex: -1);
        }

        int pieceCount = 1 + ((values.Length - 1) / pieceSize);
        Int64PieceSummary[] summaries = SummarizeInt64Pieces(values, pieceSize, pieceCount);

        Int128 currentSum = initialSum;
        for (int p = 0; p < pieceCount; p++)
        {
            Int64PieceSummary summary = summaries[p];
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            if (currentSum + summary.MinPrefix < long.MinValue || currentSum + summary.MaxPrefix > long.MaxValue)
            {
                return FindFirstInt64Overflow(values, start, end, currentSum);
            }

            currentSum += summary.Total;
        }

        return new CheckedInt64SumResult(Overflowed: false, (long)currentSum, FirstOverflowIndex: -1);
    }

    internal static CheckedInt32SumResult PrefixSumCheckedInt32(
        ReadOnlySpan<int> values,
        Span<int> output,
        int initialSum = 0,
        int pieceSize = DefaultPieceSize)
    {
        ValidatePieceSize(pieceSize);
        if (output.Length != values.Length)
        {
            throw new ArgumentException("Output span length must match input span length.", nameof(output));
        }

        if (values.Overlaps(output, out int overlapOffset) && overlapOffset != 0)
        {
            throw new ArgumentException("Output span must not partially overlap input span.", nameof(output));
        }

        if (values.IsEmpty)
        {
            return new CheckedInt32SumResult(Overflowed: false, initialSum, FirstOverflowIndex: -1);
        }

        int pieceCount = 1 + ((values.Length - 1) / pieceSize);
        Int32PieceSummary[] summaries = SummarizeInt32Pieces(values, pieceSize, pieceCount);

        int[] pieceStarts = new int[pieceCount];
        long currentSum = initialSum;
        int validPieceCount = 0;
        int overflowIndex = -1;
        for (int p = 0; p < pieceCount; p++)
        {
            Int32PieceSummary summary = summaries[p];
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            if (currentSum + summary.MinPrefix < int.MinValue || currentSum + summary.MaxPrefix > int.MaxValue)
            {
                overflowIndex = WriteInt32PrefixUntilOverflow(values, output, start, end, currentSum);
                break;
            }

            pieceStarts[p] = (int)currentSum;
            currentSum += summary.Total;
            validPieceCount++;
        }

        FillValidInt32Pieces(values, output, pieceStarts, pieceSize, validPieceCount);
        return overflowIndex >= 0
            ? new CheckedInt32SumResult(Overflowed: true, Value: 0, overflowIndex)
            : new CheckedInt32SumResult(Overflowed: false, (int)currentSum, FirstOverflowIndex: -1);
    }

    internal static CheckedInt64SumResult PrefixSumCheckedInt64(
        ReadOnlySpan<long> values,
        Span<long> output,
        long initialSum = 0L,
        int pieceSize = DefaultPieceSize)
    {
        ValidatePieceSize(pieceSize);
        if (output.Length != values.Length)
        {
            throw new ArgumentException("Output span length must match input span length.", nameof(output));
        }

        if (values.Overlaps(output, out int overlapOffset) && overlapOffset != 0)
        {
            throw new ArgumentException("Output span must not partially overlap input span.", nameof(output));
        }

        if (values.IsEmpty)
        {
            return new CheckedInt64SumResult(Overflowed: false, initialSum, FirstOverflowIndex: -1);
        }

        int pieceCount = 1 + ((values.Length - 1) / pieceSize);
        Int64PieceSummary[] summaries = SummarizeInt64Pieces(values, pieceSize, pieceCount);

        long[] pieceStarts = new long[pieceCount];
        Int128 currentSum = initialSum;
        int validPieceCount = 0;
        int overflowIndex = -1;
        for (int p = 0; p < pieceCount; p++)
        {
            Int64PieceSummary summary = summaries[p];
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            if (currentSum + summary.MinPrefix < long.MinValue || currentSum + summary.MaxPrefix > long.MaxValue)
            {
                overflowIndex = WriteInt64PrefixUntilOverflow(values, output, start, end, currentSum);
                break;
            }

            pieceStarts[p] = (long)currentSum;
            currentSum += summary.Total;
            validPieceCount++;
        }

        FillValidInt64Pieces(values, output, pieceStarts, pieceSize, validPieceCount);
        return overflowIndex >= 0
            ? new CheckedInt64SumResult(Overflowed: true, Value: 0L, overflowIndex)
            : new CheckedInt64SumResult(Overflowed: false, (long)currentSum, FirstOverflowIndex: -1);
    }

    internal static int PrefixSumUncheckedInt32(
        ReadOnlySpan<int> values,
        Span<int> output,
        int initialSum = 0,
        int pieceSize = DefaultPieceSize)
    {
        ValidatePieceSize(pieceSize);
        if (output.Length != values.Length)
        {
            throw new ArgumentException("Output span length must match input span length.", nameof(output));
        }

        if (values.Overlaps(output, out int overlapOffset) && overlapOffset != 0)
        {
            throw new ArgumentException("Output span must not partially overlap input span.", nameof(output));
        }

        if (values.IsEmpty)
        {
            return initialSum;
        }

        int pieceCount = 1 + ((values.Length - 1) / pieceSize);
        int[] pieceTotals = new int[pieceCount];
        for (int p = 0; p < pieceCount; p++)
        {
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            int total = 0;
            foreach (ref readonly int value in values[start..end])
            {
                total = unchecked(total + value);
            }

            pieceTotals[p] = total;
        }

        int[] pieceStarts = new int[pieceCount];
        int currentSum = initialSum;
        for (int p = 0; p < pieceCount; p++)
        {
            pieceStarts[p] = currentSum;
            currentSum = unchecked(currentSum + pieceTotals[p]);
        }

        FillValidInt32Pieces(values, output, pieceStarts, pieceSize, pieceCount);
        return currentSum;
    }

    internal static long PrefixSumUncheckedInt64(
        ReadOnlySpan<long> values,
        Span<long> output,
        long initialSum = 0L,
        int pieceSize = DefaultPieceSize)
    {
        ValidatePieceSize(pieceSize);
        if (output.Length != values.Length)
        {
            throw new ArgumentException("Output span length must match input span length.", nameof(output));
        }

        if (values.Overlaps(output, out int overlapOffset) && overlapOffset != 0)
        {
            throw new ArgumentException("Output span must not partially overlap input span.", nameof(output));
        }

        if (values.IsEmpty)
        {
            return initialSum;
        }

        int pieceCount = 1 + ((values.Length - 1) / pieceSize);
        long[] pieceTotals = new long[pieceCount];
        for (int p = 0; p < pieceCount; p++)
        {
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            long total = 0L;
            foreach (ref readonly long value in values[start..end])
            {
                total = unchecked(total + value);
            }

            pieceTotals[p] = total;
        }

        long[] pieceStarts = new long[pieceCount];
        long currentSum = initialSum;
        for (int p = 0; p < pieceCount; p++)
        {
            pieceStarts[p] = currentSum;
            currentSum = unchecked(currentSum + pieceTotals[p]);
        }

        FillValidInt64Pieces(values, output, pieceStarts, pieceSize, pieceCount);
        return currentSum;
    }

    private static void ValidatePieceSize(int pieceSize)
    {
        if (pieceSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(pieceSize), pieceSize, "Piece size must be positive.");
        }
    }

    private static Int32PieceSummary[] SummarizeInt32Pieces(ReadOnlySpan<int> values, int pieceSize, int pieceCount)
    {
        Int32PieceSummary[] summaries = new Int32PieceSummary[pieceCount];
        for (int p = 0; p < pieceCount; p++)
        {
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            summaries[p] = SummarizeInt32Piece(values[start..end]);
        }

        return summaries;
    }

    private static Int64PieceSummary[] SummarizeInt64Pieces(ReadOnlySpan<long> values, int pieceSize, int pieceCount)
    {
        Int64PieceSummary[] summaries = new Int64PieceSummary[pieceCount];
        for (int p = 0; p < pieceCount; p++)
        {
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            summaries[p] = SummarizeInt64Piece(values[start..end]);
        }

        return summaries;
    }

    private static CheckedInt32SumResult FindFirstInt32Overflow(ReadOnlySpan<int> values, int start, int end, long currentSum)
    {
        for (int i = start; i < end; i++)
        {
            currentSum += values[i];
            if (currentSum < int.MinValue || currentSum > int.MaxValue)
            {
                return new CheckedInt32SumResult(Overflowed: true, Value: 0, i);
            }
        }

        throw new InvalidOperationException("Expected checked Int32 overflow inside the flagged piece.");
    }

    private static CheckedInt64SumResult FindFirstInt64Overflow(ReadOnlySpan<long> values, int start, int end, Int128 currentSum)
    {
        for (int i = start; i < end; i++)
        {
            currentSum += values[i];
            if (currentSum < long.MinValue || currentSum > long.MaxValue)
            {
                return new CheckedInt64SumResult(Overflowed: true, Value: 0L, i);
            }
        }

        throw new InvalidOperationException("Expected checked Int64 overflow inside the flagged piece.");
    }

    private static int WriteInt32PrefixUntilOverflow(ReadOnlySpan<int> values, Span<int> output, int start, int end, long currentSum)
    {
        for (int i = start; i < end; i++)
        {
            currentSum += values[i];
            if (currentSum < int.MinValue || currentSum > int.MaxValue)
            {
                return i;
            }

            output[i] = (int)currentSum;
        }

        throw new InvalidOperationException("Expected checked Int32 overflow inside the flagged piece.");
    }

    private static int WriteInt64PrefixUntilOverflow(ReadOnlySpan<long> values, Span<long> output, int start, int end, Int128 currentSum)
    {
        for (int i = start; i < end; i++)
        {
            currentSum += values[i];
            if (currentSum < long.MinValue || currentSum > long.MaxValue)
            {
                return i;
            }

            output[i] = (long)currentSum;
        }

        throw new InvalidOperationException("Expected checked Int64 overflow inside the flagged piece.");
    }

    private static void FillValidInt32Pieces(
        ReadOnlySpan<int> values,
        Span<int> output,
        ReadOnlySpan<int> pieceStarts,
        int pieceSize,
        int pieceCount)
    {
        for (int p = 0; p < pieceCount; p++)
        {
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            int localSum = pieceStarts[p];
            for (int i = start; i < end; i++)
            {
                localSum = unchecked(localSum + values[i]);
                output[i] = localSum;
            }
        }
    }

    private static void FillValidInt64Pieces(
        ReadOnlySpan<long> values,
        Span<long> output,
        ReadOnlySpan<long> pieceStarts,
        int pieceSize,
        int pieceCount)
    {
        for (int p = 0; p < pieceCount; p++)
        {
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            long localSum = pieceStarts[p];
            for (int i = start; i < end; i++)
            {
                localSum = unchecked(localSum + values[i]);
                output[i] = localSum;
            }
        }
    }
}
