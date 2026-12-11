namespace Supprocom.CSharp2CUDA.Runtime.Tests;

internal sealed class FakeCompilerBackend(CudaCompilerIdentity identity) : ICudaCompilerBackend
{
    public int CallCount { get; private set; }

    public CudaCompilerIdentity Identity { get; } = identity;

    public CudaCompiledImage Compile(CudaCompileRequest request)
    {
        CallCount++;
        var bytes = System.Text.Encoding.UTF8.GetBytes("image:" + request.Source);
        return new CudaCompiledImage(
            CudaImageKind.Ptx,
            [.. bytes],
            "log:" + request.ProgramName,
            [.. CudaCompiler.BuildOptionList(request)],
            request.Target);
    }
}
