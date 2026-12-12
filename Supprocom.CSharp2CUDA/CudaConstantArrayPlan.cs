using System.Collections.Immutable;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.Emission;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA;

internal sealed record CudaConstantArrayPlan(
    FieldDeclarationSyntax Declaration,
    VariableDeclaratorSyntax Variable,
    IFieldSymbol Symbol,
    string EmittedName,
    ITypeSymbol ElementType,
    string ElementCType,
    ImmutableArray<object> Values,
    CudaMemory Memory = CudaMemory.Constant);
