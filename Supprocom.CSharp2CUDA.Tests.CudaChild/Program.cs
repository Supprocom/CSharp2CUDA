using System.Globalization;
using System.Text.RegularExpressions;

namespace Supprocom.CSharp2CUDA.Tests;

// Runs one kernel on one operand pair in its own process, because a device trap poisons every
// later context of the process that hit it. The CUDA source arrives on stdin.
// Arguments: kernel width(32|64) left right. The kernel takes (left*, right*, result*).
internal static partial class Program
{
    private static int Main(string[] args)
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
            var match = FailureMessage().Match(failure.Message);
            Console.Out.WriteLine(match.Success
                ? $"error {match.Groups["code"].Value} {match.Groups["operation"].Value}"
                : $"error unknown {failure.Message}");
        }
        return 0;
    }

    [GeneratedRegex(@"^(?<operation>\w+) failed with result (?<code>\d+)\.$", RegexOptions.ExplicitCapture, matchTimeoutMilliseconds: 1000)]
    private static partial Regex FailureMessage();
}
