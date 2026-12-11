namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaLibraryOptions
{
    public string? NvrtcLibrary { get; init; }
    public string? DriverLibrary { get; init; }
    public bool LoadDriver { get; init; } = true;

    internal bool Matches(CudaLibraryOptions other) =>
        string.Equals(NvrtcLibrary, other.NvrtcLibrary, StringComparison.Ordinal)
        && string.Equals(DriverLibrary, other.DriverLibrary, StringComparison.Ordinal)
        && LoadDriver == other.LoadDriver;

    internal string Describe() =>
        $"NvrtcLibrary={NvrtcLibrary ?? "(null)"}, DriverLibrary={DriverLibrary ?? "(null)"}, LoadDriver={LoadDriver}";
}
