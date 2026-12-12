namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>The child process: reads one request from standard input, runs it, writes one result line.</summary>
public static class ParityChildEntry
{
    public static int Run(TextReader input, TextWriter output)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(output);
        var request = ParityJson.ReadRequest(input.ReadToEnd());
        var result = ParityRunner.RunBatch([request.Case], request.Options)[0] with { InChild = true };
        output.WriteLine(ParityJson.ResultMarker + ParityJson.ToLine(result));
        output.Flush();
        return 0;
    }
}
