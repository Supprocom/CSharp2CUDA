using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Supprocom.CSharp2CUDA;

// All names in the source of a compilation, found in one walk of its trees, so that no search walks them again.
internal sealed class CudaSourceNames
{
    private readonly ILookup<string, SimpleNameSyntax> names;
    private readonly Dictionary<SyntaxTree, SemanticModel> models = [];

    public CudaSourceNames(CSharpCompilation compilation)
    {
        Compilation = compilation;
        names = compilation.SyntaxTrees
            .SelectMany(static tree => tree.GetRoot().DescendantNodes().OfType<SimpleNameSyntax>())
            .ToLookup(static name => name.Identifier.ValueText, StringComparer.Ordinal);
        HasFriendAssemblies = compilation.Assembly.GetAttributes().Any(static attribute => string.Equals(
            attribute.AttributeClass?.ToDisplayString(),
            "System.Runtime.CompilerServices.InternalsVisibleToAttribute",
            StringComparison.Ordinal));
    }

    public CSharpCompilation Compilation { get; }

    // Internal names can then be used by another assembly.
    public bool HasFriendAssemblies { get; }

    public IEnumerable<SimpleNameSyntax> Named(string name) => names[name];

    public SemanticModel GetModel(SyntaxTree tree)
    {
        if (!models.TryGetValue(tree, out var model))
            models.Add(tree, model = Compilation.GetSemanticModel(tree));
        return model;
    }
}
