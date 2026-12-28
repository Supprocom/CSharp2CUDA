using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Supprocom.CSharp2CUDA.Semantics;

/// <summary>
/// An array made in a step of a loop that can still be reached in a later step needs other memory there. It gets one
/// row more than there are variables that can point into it, so that one of the rows is always free.
/// </summary>
internal static class CudaLoopArrays
{
    /// <summary>Whether a loop of its function makes the array again and again.</summary>
    public static bool Repeats(SyntaxNode creation) => Loop(creation) is not null;

    /// <summary>Whether the array is made by a local function or a lambda.</summary>
    public static bool IsInLocalFunction(SyntaxNode creation) => creation.Ancestors()
        .Any(static node => node is LocalFunctionStatementSyntax or AnonymousFunctionExpressionSyntax);

    /// <summary>
    /// What has to be compared with the rows before the array is made: nothing when no array of an earlier step can
    /// be reached then.
    /// </summary>
    public static ImmutableArray<CudaArrayHolder> Holders(
        SyntaxNode creation,
        CudaLocalArrayUse use,
        SemanticModel model,
        Func<ITypeSymbol?, ITypeSymbol?> elementTypeOf)
    {
        if (Loop(creation) is not { } step)
            return [];
        var statement = creation.FirstAncestorOrSelf<StatementSyntax>()!;
        var declared = statement is LocalDeclarationStatementSyntax declaration
            ? model.GetDeclaredSymbol(declaration.Declaration.Variables[0])
            : null;
        var holders = use.Holders
            .Where(holder => !SymbolEqualityComparer.Default.Equals(holder, declared) && IsInScope(holder, statement, model))
            .OrderBy(static holder => holder.Locations[0].SourceSpan.Start)
            .ToArray();
        if (!holders.Any(holder => !IsDeclaredIn(holder, step)))
            return [];

        // A foreach keeps the collection it started with.
        var collections = creation.Ancestors()
            .OfType<ForEachStatementSyntax>()
            .Where(loop => use.ElementType is not null &&
                SymbolEqualityComparer.Default.Equals(
                    elementTypeOf(model.GetTypeInfo(loop.Expression).Type),
                    use.ElementType));
        return
        [
            .. holders.Select(static holder => new CudaArrayHolder(holder, null)),
            .. collections.Select(static loop => new CudaArrayHolder(null, loop))
        ];
    }

    // The innermost loop that runs the code again.
    private static StatementSyntax? Loop(SyntaxNode creation)
    {
        for (var node = creation; node.Parent is { } parent && !IsFunction(node); node = parent)
        {
            switch (parent)
            {
                case ForStatementSyntax loop when node == loop.Statement || node == loop.Condition ||
                    node is ExpressionSyntax expression && loop.Incrementors.Contains(expression):
                    return loop;
                case ForEachStatementSyntax loop when node == loop.Statement:
                    return loop;
                case WhileStatementSyntax or DoStatementSyntax:
                    return (StatementSyntax)parent;
            }
        }
        return null;
    }

    private static bool IsFunction(SyntaxNode node) =>
        node is MemberDeclarationSyntax or AccessorDeclarationSyntax or LocalFunctionStatementSyntax or
            AnonymousFunctionExpressionSyntax;

    private static bool IsInScope(ISymbol holder, StatementSyntax statement, SemanticModel model)
    {
        if (holder is IParameterSymbol)
            return true;
        if (holder.DeclaringSyntaxReferences is not [var reference])
            return false;
        var declaration = reference.GetSyntax();
        if (declaration is ForEachStatementSyntax loop)
            return loop.Statement.Span.Contains(statement.Span);
        var scope = declaration.Ancestors().First(static node =>
            node is BlockSyntax or ForStatementSyntax or ForEachStatementSyntax or SwitchStatementSyntax ||
            IsFunction(node));
        if (declaration.SpanStart >= statement.SpanStart || !scope.Span.Contains(statement.Span))
            return false;

        // The sections of a switch that do not use each other's variables are scopes of their own in CUDA.
        var section = declaration.FirstAncestorOrSelf<SwitchSectionSyntax>();
        var current = statement.Ancestors().OfType<SwitchSectionSyntax>()
            .FirstOrDefault(candidate => candidate.Parent == section?.Parent);
        return section is null || current is null || current == section ||
            current.DescendantNodes().OfType<IdentifierNameSyntax>()
                .Any(name => SymbolEqualityComparer.Default.Equals(model.GetSymbolInfo(name).Symbol, holder));
    }

    private static bool IsDeclaredIn(ISymbol holder, StatementSyntax loop)
    {
        if (holder.DeclaringSyntaxReferences is not [var reference] || holder is IParameterSymbol)
            return false;
        var declaration = reference.GetSyntax();
        var body = loop switch
        {
            ForStatementSyntax counted => counted.Statement,
            ForEachStatementSyntax each => each,
            WhileStatementSyntax conditional => conditional.Statement,
            DoStatementSyntax repeated => repeated.Statement,
            _ => loop
        };
        return body.Span.Contains(declaration.Span);
    }
}
