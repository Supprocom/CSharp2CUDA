using System.Globalization;
using System.Text.RegularExpressions;

namespace Supprocom.CSharp2CUDA.Tests;

// Runs one kernel in range and then out of range in its own process, because a device trap
// poisons every later context of the process that hit it. The CUDA source arrives on stdin.
// Arguments: kernel bufferBytes inRangeIndex outOfRangeIndex readInt32Index.
internal static partial class Program
{
    private static int Main(string[] args)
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
            var match = FailureMessage().Match(failure.Message);
            Console.Out.WriteLine(match.Success
                ? $"outofrange error {match.Groups["code"].Value} {match.Groups["operation"].Value}"
                : $"outofrange error unknown {failure.Message}");
        }
        return 0;
    }

    [GeneratedRegex(@"^(?<operation>\w+) failed with result (?<code>\d+)\.$", RegexOptions.ExplicitCapture, matchTimeoutMilliseconds: 1000)]
    private static partial Regex FailureMessage();
}
