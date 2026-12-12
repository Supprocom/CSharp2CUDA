using System.Text.Json.Serialization;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>The primitive types a parity case can take and return.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<ParityType>))]
public enum ParityType
{
    Bool,
    U8,
    I8,
    I16,
    U16,
    Char16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}
