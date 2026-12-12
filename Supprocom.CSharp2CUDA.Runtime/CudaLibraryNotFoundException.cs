using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaLibraryNotFoundException : Exception
{
    public CudaLibraryNotFoundException()
        : this("CUDA library", [])
    {
    }

    public CudaLibraryNotFoundException(string message)
        : base(message)
    {
    }

    public CudaLibraryNotFoundException(string message, Exception innerException)
        : base(message, innerException)
    {
    }

    public CudaLibraryNotFoundException(string library, ImmutableArray<string> searchedNames)
        : base($"The {library} library was not found. Names tried, in order: {string.Join(", ", searchedNames)}.")
    {
        SearchedNames = searchedNames;
    }

    public ImmutableArray<string> SearchedNames { get; }
}
