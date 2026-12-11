extern __device__ int sample_scale(int value);
extern __device__ float sample_mix(float a, float b);

extern "C" __global__ void sample_kernel(const int* input, float* output, int count)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] = sample_mix((float)sample_scale(input[index]), 1.5f);
}
