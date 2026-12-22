using System.Globalization;
using System.Text.RegularExpressions;

namespace Supprocom.CSharp2CUDA.Tests;

// Runs one kernel in its own process, because a device trap poisons every later context of the
// process that hit it. The CUDA source arrives on stdin. The argument count selects the form:
// kernel bufferBytes inRangeIndex outOfRangeIndex readInt32Index runs the kernel in range and
// then out of range.
// kernel width(32|64) left right runs a (left*, right*, result*) kernel on one operand pair.
internal static partial class Program
{
    private static int Main(string[] args)
    {
        if (args.Length == 4)
            RunOperandPair(args);
        else
            RunInAndOutOfRange(args);
        return 0;
    }

    private static void RunInAndOutOfRange(string[] args)
    {
        var kernel = args[0];
        var bufferBytes = int.Parse(args[1], CultureInfo.InvariantCulture);
        var inRangeIndex = ulong.Parse(args[2], CultureInfo.InvariantCulture);
        var outOfRangeIndex = ulong.Parse(args[3], CultureInfo.InvariantCulture);
        var readIndex = int.Parse(args[4], CultureInfo.InvariantCulture);
        var source = Console.In.ReadToEnd();

        using var runtime = CudaTestRuntime.Create(source);
        var data = runtime.Allocate<byte>(new byte[bufferBytes]);

        runtime.Launch(kernel, 1, 1, 0, data, inRangeIndex);
        var value = BitConverter.ToInt32(runtime.Read<byte>(data, bufferBytes), readIndex * sizeof(int));
        Console.Out.WriteLine(string.Create(CultureInfo.InvariantCulture, $"inrange ok {value}"));

        try
        {
            runtime.Launch(kernel, 1, 1, 0, data, outOfRangeIndex);
            Console.Out.WriteLine("outofrange ok");
        }
        catch (InvalidOperationException failure)
        {
            Console.Out.WriteLine($"outofrange {DescribeFailure(failure)}");
        }
    }

    private static void RunOperandPair(string[] args)
    {
        var kernel = args[0];
        var wide = string.Equals(args[1], "64", StringComparison.Ordinal);
        var left = long.Parse(args[2], CultureInfo.InvariantCulture);
        var right = long.Parse(args[3], CultureInfo.InvariantCulture);
        var source = Console.In.ReadToEnd();

        using var runtime = CudaTestRuntime.Create(source);
        var leftBuffer = wide ? runtime.Allocate<long>([left]) : runtime.Allocate<int>([(int)left]);
        var rightBuffer = wide ? runtime.Allocate<long>([right]) : runtime.Allocate<int>([(int)right]);
        var resultBuffer = wide ? runtime.Allocate<long>([-1L]) : runtime.Allocate<int>([-1]);
        try
        {
            runtime.Launch(kernel, 1, 1, 0, leftBuffer, rightBuffer, resultBuffer);
            var result = wide ? runtime.Read<long>(resultBuffer, 1)[0] : runtime.Read<int>(resultBuffer, 1)[0];
            Console.Out.WriteLine(string.Create(CultureInfo.InvariantCulture, $"ok {result}"));
        }
        catch (InvalidOperationException failure)
        {
            Console.Out.WriteLine(DescribeFailure(failure));
        }
    }

    private static string DescribeFailure(InvalidOperationException failure)
    {
        var match = FailureMessage().Match(failure.Message);
        return match.Success
            ? $"error {match.Groups["code"].Value} {match.Groups["operation"].Value}"
            : $"error unknown {failure.Message}";
    }

    [GeneratedRegex(@"^(?<operation>\w+) failed with result (?<code>\d+)\.$", RegexOptions.ExplicitCapture, matchTimeoutMilliseconds: 1000)]
    private static partial Regex FailureMessage();
}
