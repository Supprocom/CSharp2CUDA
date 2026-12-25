using System.Reflection;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The pairs of the other tests leave the library helpers out, so each is pinned here, in Translations/Helpers.txt.
public sealed class CudaHelperTextTests
{
    // Every helper the emitter can write is one of its constant texts.
    private static readonly FieldInfo[] Helpers = typeof(CudaModuleEmitter)
        .GetFields(BindingFlags.Static | BindingFlags.NonPublic)
        .Where(static field => field.IsLiteral && field.FieldType == typeof(string))
        .ToArray();

    [Fact]
    public void EveryHelperIsPinned()
    {
        var pinned = CudaTranslationPairs.Read("Helpers").Keys.Order(StringComparer.Ordinal);
        var emitted = Helpers.Select(static field => "helper " + field.Name).Order(StringComparer.Ordinal);

        Assert.Equal(emitted, pinned);
    }

    [Fact]
    public void EveryHelperHasThePinnedText()
    {
        var pinned = CudaTranslationPairs.Read("Helpers");

        Assert.All(Helpers, field => Assert.Equal(pinned["helper " + field.Name]["CUDA"], (string)field.GetRawConstantValue()!));
    }
}
