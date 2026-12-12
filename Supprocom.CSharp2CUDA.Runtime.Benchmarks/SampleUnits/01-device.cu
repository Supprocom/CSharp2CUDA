__device__ int sample_scale(int value)
{
    int result = value;
    for (int i = 0; i < 8; ++i)
        result = result * 3 + i;
    return result;
}

__device__ float sample_mix(float a, float b)
{
    return a * 0.5f + b / 3.0f;
}
