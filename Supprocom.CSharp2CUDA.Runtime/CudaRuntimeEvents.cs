namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaRuntimeEvents(Action<CudaStageEvent> sink)
{
    public void Publish(CudaStageEvent stageEvent) => sink(stageEvent);
}
