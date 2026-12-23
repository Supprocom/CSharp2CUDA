using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Semantics;

// A member that lies less aligned than its type needs. Container is null when AddressCode already stays the same
// whatever is evaluated after it.
internal sealed record CudaPackedMember(CudaPlaceIr? Container, string Name, SyntaxNode Syntax);
