using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Runtime;

internal sealed class Utf8StringArray : IDisposable
{
    private readonly nint[] pointers;

    public Utf8StringArray(IReadOnlyList<string> values)
    {
        pointers = new nint[values.Count];
        try
        {
            for (var index = 0; index < pointers.Length; index++)
                pointers[index] = Marshal.StringToCoTaskMemUTF8(values[index]);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public nint[] Pointers => pointers;

    public void Dispose()
    {
        for (var index = 0; index < pointers.Length; index++)
        {
            if (pointers[index] != 0)
            {
                Marshal.FreeCoTaskMem(pointers[index]);
                pointers[index] = 0;
            }
        }
    }
}
