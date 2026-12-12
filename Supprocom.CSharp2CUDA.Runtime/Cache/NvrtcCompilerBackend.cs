namespace Supprocom.CSharp2CUDA.Runtime;

internal sealed class NvrtcCompilerBackend(CudaCompiler compiler) : ICudaCompilerBackend
{
    public CudaCompilerIdentity Identity { get; } = CudaCompilerIdentity.From(compiler.Libraries.Nvrtc);

    public CudaCompiledImage Compile(CudaCompileRequest request) => compiler.Compile(request);
}
