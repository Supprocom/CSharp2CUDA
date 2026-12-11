using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Runtime;

[StructLayout(LayoutKind.Sequential)]
internal struct DlInfo
{
    public nint FileName;
    public nint BaseAddress;
    public nint SymbolName;
    public nint SymbolAddress;
}

internal static partial class LoaderNative
{
    [LibraryImport("libc.so.6", EntryPoint = "dladdr")]
    internal static partial int DlAddr(nint address, out DlInfo info);

    [LibraryImport("kernel32", EntryPoint = "GetModuleFileNameW", StringMarshalling = StringMarshalling.Utf16)]
    internal static partial uint GetModuleFileName(nint module, Span<char> fileName, uint size);
}
