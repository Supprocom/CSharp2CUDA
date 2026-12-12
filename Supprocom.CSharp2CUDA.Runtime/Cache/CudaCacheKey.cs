using System.Security.Cryptography;

namespace Supprocom.CSharp2CUDA.Runtime;

/// <summary>A 32-byte SHA-256 content key built by <see cref="CudaCacheKeyBuilder"/>.</summary>
public sealed class CudaCacheKey : IEquatable<CudaCacheKey>
{
    private readonly byte[] bytes;

    internal CudaCacheKey(byte[] bytes)
    {
        this.bytes = bytes;
    }

    /// <summary>The 32 key bytes.</summary>
    public ReadOnlySpan<byte> Bytes => bytes;

    /// <inheritdoc/>
    public bool Equals(CudaCacheKey? other) =>
        other is not null && CryptographicOperations.FixedTimeEquals(bytes, other.bytes);

    /// <inheritdoc/>
    public override bool Equals(object? obj) => Equals(obj as CudaCacheKey);

    /// <inheritdoc/>
    public override int GetHashCode() => BitConverter.ToInt32(bytes, 0);

    /// <summary>Returns the key as 64 lowercase hex characters.</summary>
    public override string ToString() => Convert.ToHexStringLower(bytes);
}
