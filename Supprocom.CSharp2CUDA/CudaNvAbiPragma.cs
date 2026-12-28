using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct CudaNvAbiPragma(int? PreserveData, int? PreserveControl);
