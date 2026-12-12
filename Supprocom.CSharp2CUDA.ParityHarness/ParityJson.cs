using System.Text.Json;
using System.Text.Json.Serialization;
using Supprocom.CSharp2CUDA.Runtime;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>The JSON used for the one-line-per-case output and for the child process protocol.</summary>
public static class ParityJson
{
    private static readonly JsonSerializerOptions Options = CreateOptions();

    /// <summary>The marker that starts the child's result line, so stray output cannot be mistaken for it.</summary>
    public const string ResultMarker = "PARITY-RESULT ";

    public static string ToLine(ParityResult result) => JsonSerializer.Serialize(result, Options);

    public static ParityResult ReadResult(string json) =>
        JsonSerializer.Deserialize<ParityResult>(json, Options) ?? throw new JsonException("The result is empty.");

    public static string ToJson(ParityChildRequest request) => JsonSerializer.Serialize(request, Options);

    public static ParityChildRequest ReadRequest(string json) =>
        JsonSerializer.Deserialize<ParityChildRequest>(json, Options) ?? throw new JsonException("The request is empty.");

    private static JsonSerializerOptions CreateOptions() => new()
    {
        WriteIndented = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        Converters = { new JsonStringEnumConverter<CudaMathMode>() },
    };
}
