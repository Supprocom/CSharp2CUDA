namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>How a device function receives an array: <c>T[]</c>, <c>Span&lt;T&gt;</c> or <c>ReadOnlySpan&lt;T&gt;</c>.</summary>
public enum ArrayForm
{
    Array,
    Span,
    ReadOnlySpan,
}
