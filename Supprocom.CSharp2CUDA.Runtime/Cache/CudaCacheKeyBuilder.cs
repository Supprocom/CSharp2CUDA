using System.Buffers;
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;

namespace Supprocom.CSharp2CUDA.Runtime;

/// <summary>
/// Builds a <see cref="CudaCacheKey"/> as the SHA-256 of length-prefixed (name, value) fields.
/// The first field is the schema string, so a change of key layout gives new keys.
/// </summary>
public sealed class CudaCacheKeyBuilder
{
    private const byte StringTag = (byte)'s';
    private const byte BytesTag = (byte)'b';
    private const byte Int64Tag = (byte)'l';

    private readonly ArrayBufferWriter<byte> buffer = new();

    /// <summary>Starts a key with the given schema string.</summary>
    public CudaCacheKeyBuilder(string schema)
    {
        Add("schema", schema);
    }

    /// <summary>Adds a string field (UTF-8).</summary>
    public CudaCacheKeyBuilder Add(string name, string value) =>
        Append(StringTag, name, Encoding.UTF8.GetBytes(value));

    /// <summary>Adds a binary field.</summary>
    public CudaCacheKeyBuilder Add(string name, ReadOnlySpan<byte> value) => Append(BytesTag, name, value);

    /// <summary>Adds an integer field (8 bytes, little endian).</summary>
    public CudaCacheKeyBuilder Add(string name, long value)
    {
        Span<byte> encoded = stackalloc byte[sizeof(long)];
        BinaryPrimitives.WriteInt64LittleEndian(encoded, value);
        return Append(Int64Tag, name, encoded);
    }

    /// <summary>Returns the key for the fields added so far.</summary>
    public CudaCacheKey Build() => new(SHA256.HashData(buffer.WrittenSpan));

    private CudaCacheKeyBuilder Append(byte tag, string name, ReadOnlySpan<byte> value)
    {
        var nameBytes = Encoding.UTF8.GetBytes(name);
        var span = buffer.GetSpan(sizeof(int) + nameBytes.Length + 1 + sizeof(long) + value.Length);
        BinaryPrimitives.WriteInt32LittleEndian(span, nameBytes.Length);
        nameBytes.CopyTo(span[sizeof(int)..]);
        var offset = sizeof(int) + nameBytes.Length;
        span[offset++] = tag;
        BinaryPrimitives.WriteInt64LittleEndian(span[offset..], value.Length);
        offset += sizeof(long);
        value.CopyTo(span[offset..]);
        buffer.Advance(offset + value.Length);
        return this;
    }
}
