namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaRuntimeEvents(Action<CudaStageEvent> sink)
{
    public void Raise(CudaStageEvent stageEvent) => sink(stageEvent);
}
