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
