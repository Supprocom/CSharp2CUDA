using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Supprocom.CSharp2CUDA.Runtime;
using Supprocom.CSharp2CUDA.Runtime.Benchmarks;

var arguments = BenchArguments.Parse(args);
var parts = BenchRunner.ReadParts(arguments.SourcesDirectory);
var headers = BenchRunner.ReadHeaders(arguments.HeadersDirectory);
var kernel = arguments.Kernel ?? BenchRunner.FindKernel(parts);

// Setup outside the measured stages: the libraries, the device, the context and the pipeline objects.
_ = CudaLibraries.Load();
var device = CudaDevice.Get(0);
using var context = CudaContext.RetainPrimary(device);
context.MakeCurrent();
IBenchPipeline pipeline = arguments.Side switch
{
    "pr" => new PrPipeline(device, arguments.CacheDirectory),
    _ => new PackagePipeline(context, device, string.Equals(arguments.Variant, "cubin", StringComparison.Ordinal), arguments.CacheDirectory),
};

var total = Stopwatch.StartNew();
var result = pipeline.Run(parts, headers);
var totalMilliseconds = total.Elapsed.TotalMilliseconds;
var kernelUsable = kernel is not null && result.Module.HasFunction(kernel);
result.Module.Dispose();

using var stream = new MemoryStream();
using (var json = new Utf8JsonWriter(stream))
{
    json.WriteStartObject();
    json.WriteString("side", arguments.Side);
    json.WriteString("variant", arguments.Variant);
    json.WriteString("mode", arguments.Mode);
    json.WriteNumber("compileMs", Math.Round(result.CompileMilliseconds, 3));
    json.WriteNumber("linkMs", Math.Round(result.LinkMilliseconds, 3));
    json.WriteNumber("loadMs", Math.Round(result.LoadMilliseconds, 3));
    json.WriteNumber("totalMs", Math.Round(totalMilliseconds, 3));
    json.WriteString("compileCache", result.CompileCache);
    json.WriteString("linkCache", result.LinkCache);
    json.WriteString("loadCache", "n/a");
    json.WriteStartArray("partSizes");
    foreach (var size in result.PartSizes)
        json.WriteNumberValue(size);
    json.WriteEndArray();
    json.WriteNumber("cubinSize", result.LinkedCubin.Length);
    json.WriteString("cubinSha256", Convert.ToHexStringLower(SHA256.HashData(result.LinkedCubin)));
    json.WriteString("kernel", kernel ?? "none");
    json.WriteBoolean("kernelUsable", kernelUsable);
    json.WriteEndObject();
}
Console.Out.WriteLine(Encoding.UTF8.GetString(stream.ToArray()));
return 0;
