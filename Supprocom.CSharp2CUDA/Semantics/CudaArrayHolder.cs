using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Supprocom.CSharp2CUDA.Semantics;

/// <summary>What can point into the rows of an array: a variable, or the collection that a foreach loop goes through.</summary>
internal sealed record CudaArrayHolder(ISymbol? Variable, ForEachStatementSyntax? Collection);
