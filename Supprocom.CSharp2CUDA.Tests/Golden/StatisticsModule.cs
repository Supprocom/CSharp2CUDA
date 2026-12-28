#pragma warning disable CS0078, CS0649

using System;
using Supprocom.CSharp2CUDA;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

internal static unsafe class StatisticsModule
{
    [CudaExternal]
    public struct MathBlockSlot
    {
        public double scalar_value;
        public ulong data_pointer;
        public ulong scratch_pointer;
        public int boolean_value;
        public int valid;
        public int rows;
        public int columns;
        public int count;
        public int capacity;
    }

    [CudaExternal(IsPure = true)]
    private static double mathblocks_compensated_product_sum([CudaReadOnly] double* first, [CudaReadOnly] double* second, int count) => throw new NotSupportedException();

    [CudaExternal(IsPure = true)]
    private static double mathblocks_compensated_sum([CudaReadOnly] double* values, int count) => throw new NotSupportedException();

    [CudaExternal]
    private static bool mathblocks_nonnegative_integer(double value, int* result) => throw new NotSupportedException();

    [CudaExternal(IsPure = true)]
    private static double mathblocks_power(double value, double exponent) => throw new NotSupportedException();

    [CudaExternal]
    private static bool mathblocks_sequence_positive_integer(double value, int* result) => throw new NotSupportedException();

    [CudaExternal]
    private static void mathblocks_sequence_set_matrix_shape(MathBlockSlot* output, int rows, int columns) => throw new NotSupportedException();

    [CudaExternal]
    private static void mathblocks_sequence_set_vector_shape(MathBlockSlot* output, int count) => throw new NotSupportedException();

    [CudaExternal(IsPure = true)]
    private static double mathblocks_square_root(double value) => throw new NotSupportedException();
    [CudaDevice]
    private static double mathblocks_statistics_mean([CudaReadOnly] double* values, int count)
    {
        return mathblocks_compensated_sum(values, count) / count;
    }

    [CudaDevice]
    private static double mathblocks_statistics_population_variance(
        [CudaReadOnly] double* values,
        int count)
    {
        double mean = mathblocks_statistics_mean(values, count);
        double sum = 0.0;
        for (int index = 0; index < count; index++)
        {
            double difference = values[index] - mean;
            sum += difference * difference;
        }
        return sum / count;
    }

    [CudaDevice]
    private static double mathblocks_statistics_population_covariance(
        [CudaReadOnly] double* left,
        [CudaReadOnly] double* right,
        int count)
    {
        double left_mean = mathblocks_statistics_mean(left, count);
        double right_mean = mathblocks_statistics_mean(right, count);
        double sum = 0.0;
        for (int index = 0; index < count; index++)
            sum += (left[index] - left_mean) * (right[index] - right_mean);
        return sum / count;
    }

    [CudaDevice]
    private static double mathblocks_statistics_pearson(
        [CudaReadOnly] double* left,
        [CudaReadOnly] double* right,
        int count)
    {
        return mathblocks_statistics_population_covariance(left, right, count) /
            (mathblocks_square_root(mathblocks_statistics_population_variance(left, count)) *
             mathblocks_square_root(mathblocks_statistics_population_variance(right, count)));
    }

    [CudaDevice]
    private static void mathblocks_statistics_sort_copy(
        [CudaReadOnly] double* values,
        int count,
        double* result)
    {
        for (int index = 0; index < count; index++)
        {
            double value = values[index];
            int position = index;
            while (position > 0 && result[position - 1] > value)
            {
                result[position] = result[position - 1];
                position--;
            }
            result[position] = value;
        }
    }

    [CudaDevice]
    private static void mathblocks_statistics_sort_in_place(double* values, int count)
    {
        for (int index = 1; index < count; index++)
        {
            double value = values[index];
            int position = index;
            while (position > 0 && values[position - 1] > value)
            {
                values[position] = values[position - 1];
                position--;
            }
            values[position] = value;
        }
    }

    [CudaDevice]
    private static double mathblocks_statistics_sorted_quantile(
        [CudaReadOnly] double* sorted,
        int count,
        double probability)
    {
        if (count == 1)
            return sorted[0];
        double position = probability * (count - 1);
        int lower = (int)Math.Floor(position);
        int upper = (int)Math.Ceiling(position);
        double weight = position - lower;
        return sorted[lower] * (1.0 - weight) + sorted[upper] * weight;
    }

    [CudaDevice]
    private static double mathblocks_statistics_median(double* values, int count)
    {
        mathblocks_statistics_sort_in_place(values, count);
        return mathblocks_statistics_sorted_quantile(values, count, 0.5);
    }

    [CudaDevice]
    private static void mathblocks_statistics_rank(
        [CudaReadOnly] double* values,
        int count,
        double* result)
    {
        for (int index = 0; index < count; index++)
        {
            int lower = 0;
            int equal = 0;
            for (int candidate = 0; candidate < count; candidate++)
            {
                if (values[candidate] < values[index])
                    lower++;
                else if (values[candidate] == values[index])
                    equal++;
            }
            result[index] = lower + (equal + 1.0) / 2.0;
        }
    }

    [CudaDevice]
    private static void mathblocks_statistics_center_distance(
        [CudaReadOnly] double* values,
        int count,
        double* result,
        double* row_means)
    {
        double total_mean = 0.0;
        for (int row = 0; row < count; row++)
        {
            row_means[row] = 0.0;
            for (int column = 0; column < count; column++)
            {
                double distance = Math.Abs(values[row] - values[column]);
                result[row * count + column] = distance;
                row_means[row] += distance;
                total_mean += distance;
            }
            row_means[row] /= count;
        }
        total_mean /= count * count;
        for (int row = 0; row < count; row++)
            for (int column = 0; column < count; column++)
                result[row * count + column] -=
                    row_means[row] + row_means[column] - total_mean;
    }

    [CudaGlobal]
    private static void mathblocks_statistics(
        int opcode,
        [CudaReadOnly] MathBlockSlot** inputs,
        int input_count,
        MathBlockSlot* output)
    {
        int thread = (int)threadIdx.x;
        if (blockIdx.x != 0)
            return;

        MathBlockSlot* first = input_count > 0 ? inputs[0] : null;
        MathBlockSlot* second = input_count > 1 ? inputs[1] : null;
        if (thread == 0)
        {
            output->scalar_value = 0.0;
            output->boolean_value = 0;
            output->rows = 0;
            output->columns = 0;
            output->count = 0;
            output->valid = (first == null || first->valid != 0) ? 1 : 0;
            if (second != null)
                output->valid = (output->valid != 0 && second->valid != 0) ? 1 : 0;
        }
        __syncthreads();
        if (output->valid == 0)
            return;

        double* a = first == null ? null : (double*)first->data_pointer;
        double* b = second == null ? null : (double*)second->data_pointer;
        double* result = (double*)output->data_pointer;
        double* scratch = (double*)output->scratch_pointer;

        if (thread == 0)
        {
            switch (opcode)
            {
                case 0:
                {
                    int lag = 0;
                    if (!mathblocks_sequence_positive_integer(second->scalar_value, &lag) || lag >= first->count)
                    {
                        output->valid = 0;
                        break;
                    }
                    int count = first->count - lag;
                    output->scalar_value = mathblocks_statistics_pearson(a, a + lag, count);
                    break;
                }
                case 1:
                case 18:
                {
                    int order = 0;
                    if (first->count <= 0 ||
                        !mathblocks_nonnegative_integer(second->scalar_value, &order))
                    {
                        output->valid = 0;
                        break;
                    }
                    double mean = opcode == 1 ? mathblocks_statistics_mean(a, first->count) : 0.0;
                    double sum = 0.0;
                    for (int index = 0; index < first->count; index++)
                        sum += mathblocks_power(a[index] - mean, (double)order);
                    output->scalar_value = sum / first->count;
                    break;
                }
                case 2:
                {
                    int rows = first->rows;
                    int columns = first->columns;
                    mathblocks_sequence_set_matrix_shape(output, columns, columns);
                    if (rows <= 0 || columns <= 0 || scratch == null)
                    {
                        output->valid = 0;
                        break;
                    }
                    for (int column = 0; column < columns; column++)
                    {
                        scratch[column] = 0.0;
                        for (int row = 0; row < rows; row++)
                            scratch[column] += a[row * columns + column] / rows;
                    }
                    for (int left = 0; left < columns; left++)
                    {
                        for (int right = left; right < columns; right++)
                        {
                            double sum = 0.0;
                            for (int row = 0; row < rows; row++)
                            {
                                sum += (a[row * columns + left] - scratch[left]) *
                                       (a[row * columns + right] - scratch[right]);
                            }
                            double covariance = sum / rows;
                            result[left * columns + right] = covariance;
                            result[right * columns + left] = covariance;
                        }
                    }
                    break;
                }
                case 3:
                {
                    int count = first->count;
                    if (count <= 0 || count != second->count || scratch == null)
                    {
                        output->valid = 0;
                        break;
                    }
                    double* left_distances = scratch;
                    double* right_distances = scratch + count * count;
                    double* row_means = right_distances + count * count;
                    mathblocks_statistics_center_distance(a, count, left_distances, row_means);
                    mathblocks_statistics_center_distance(b, count, right_distances, row_means);
                    double covariance_square = 0.0;
                    double left_variance_square = 0.0;
                    double right_variance_square = 0.0;
                    for (int index = 0; index < count * count; index++)
                    {
                        covariance_square += left_distances[index] * right_distances[index];
                        left_variance_square += left_distances[index] * left_distances[index];
                        right_variance_square += right_distances[index] * right_distances[index];
                    }
                    covariance_square /= count * count;
                    left_variance_square /= count * count;
                    right_variance_square /= count * count;
                    output->scalar_value = mathblocks_square_root(
                        covariance_square /
                        mathblocks_square_root(left_variance_square * right_variance_square));
                    break;
                }
                case 4:
                {
                    mathblocks_sequence_set_vector_shape(output, second->count + 1);
                    for (int index = 1; index < second->count; index++)
                    {
                        if (b[index] <= b[index - 1])
                        {
                            output->valid = 0;
                            break;
                        }
                    }
                    for (int index = 0; output->valid != 0 && index < output->count; index++)
                        result[index] = 0.0;
                    for (int value_index = 0; output->valid != 0 && value_index < first->count; value_index++)
                    {
                        int lower = 0;
                        int upper = second->count;
                        while (lower < upper)
                        {
                            int middle = lower + (upper - lower) / 2;
                            if (a[value_index] <= b[middle])
                                upper = middle;
                            else
                                lower = middle + 1;
                        }
                        result[lower] += 1.0;
                    }
                    break;
                }
                case 5:
                {
                    if (first->count <= 0 || scratch == null)
                    {
                        output->valid = 0;
                        break;
                    }
                    mathblocks_statistics_sort_copy(a, first->count, scratch);
                    output->scalar_value =
                        mathblocks_statistics_sorted_quantile(scratch, first->count, 0.75) -
                        mathblocks_statistics_sorted_quantile(scratch, first->count, 0.25);
                    break;
                }
                case 6:
                {
                    if (first->count != second->count)
                    {
                        output->valid = 0;
                        break;
                    }
                    long concordant = 0;
                    long discordant = 0;
                    long left_ties = 0;
                    long right_ties = 0;
                    for (int left = 0; left < first->count; left++)
                    {
                        for (int right = left + 1; right < first->count; right++)
                        {
                            double left_difference = a[left] - a[right];
                            double right_difference = b[left] - b[right];
                            int left_sign = left_difference > 0.0 ? 1 : left_difference < 0.0 ? -1 : 0;
                            int right_sign = right_difference > 0.0 ? 1 : right_difference < 0.0 ? -1 : 0;
                            if (left_sign == 0 && right_sign == 0)
                                continue;
                            if (left_sign == 0)
                                left_ties++;
                            else if (right_sign == 0)
                                right_ties++;
                            else if (left_sign == right_sign)
                                concordant++;
                            else
                                discordant++;
                        }
                    }
                    output->scalar_value = (double)(concordant - discordant) /
                        mathblocks_square_root(
                            (double)(concordant + discordant + left_ties) *
                            (concordant + discordant + right_ties));
                    break;
                }
                case 7:
                case 8:
                case 9:
                case 11:
                case 12:
                case 20:
                {
                    if (first->count <= 0 || first->count != second->count)
                    {
                        output->valid = 0;
                        break;
                    }
                    double covariance = mathblocks_statistics_population_covariance(a, b, first->count);
                    if (opcode == 12 || opcode == 20)
                    {
                        output->scalar_value = opcode == 12
                            ? covariance
                            : covariance * first->count / (first->count - 1.0);
                    }
                    else if (opcode == 9)
                    {
                        output->scalar_value = covariance /
                            mathblocks_statistics_population_variance(a, first->count);
                    }
                    else if (opcode == 7)
                    {
                        double slope = covariance /
                            mathblocks_statistics_population_variance(a, first->count);
                        output->scalar_value = mathblocks_statistics_mean(b, first->count) -
                            slope * mathblocks_statistics_mean(a, first->count);
                    }
                    else
                    {
                        double correlation = covariance /
                            (mathblocks_square_root(mathblocks_statistics_population_variance(a, first->count)) *
                             mathblocks_square_root(mathblocks_statistics_population_variance(b, first->count)));
                        output->scalar_value = opcode == 8 ? correlation * correlation : correlation;
                    }
                    break;
                }
                case 10:
                {
                    if (first->count <= 0 || scratch == null)
                    {
                        output->valid = 0;
                        break;
                    }
                    double* sorted = scratch;
                    double* deviations = scratch + first->count;
                    mathblocks_statistics_sort_copy(a, first->count, sorted);
                    double median = mathblocks_statistics_sorted_quantile(sorted, first->count, 0.5);
                    for (int index = 0; index < first->count; index++)
                        deviations[index] = Math.Abs(a[index] - median);
                    mathblocks_statistics_sort_copy(deviations, first->count, sorted);
                    output->scalar_value = mathblocks_statistics_sorted_quantile(sorted, first->count, 0.5);
                    break;
                }
                case 13:
                case 14:
                {
                    if (first->count <= 0)
                    {
                        output->valid = 0;
                        break;
                    }
                    double mean = mathblocks_statistics_mean(a, first->count);
                    double second_moment = 0.0;
                    double higher_moment = 0.0;
                    for (int index = 0; index < first->count; index++)
                    {
                        double difference = a[index] - mean;
                        double square = difference * difference;
                        second_moment += square;
                        higher_moment += opcode == 13 ? square * square : square * difference;
                    }
                    second_moment /= first->count;
                    higher_moment /= first->count;
                    output->scalar_value = opcode == 13
                        ? higher_moment / (second_moment * second_moment) - 3.0
                        : higher_moment / mathblocks_power(second_moment, 1.5);
                    break;
                }
                case 15:
                case 16:
                case 21:
                case 22:
                {
                    if (first->count <= 0)
                    {
                        output->valid = 0;
                        break;
                    }
                    double variance = mathblocks_statistics_population_variance(a, first->count);
                    if (opcode == 21 || opcode == 22)
                        variance = variance * first->count / (first->count - 1.0);
                    output->scalar_value = opcode == 15 || opcode == 21
                        ? mathblocks_square_root(variance)
                        : variance;
                    break;
                }
                case 17:
                {
                    if (first->count <= 0 || scratch == null)
                    {
                        output->valid = 0;
                        break;
                    }
                    int count = 0;
                    for (int left = 0; left < first->count; left++)
                        for (int right = left; right < first->count; right++)
                            scratch[count++] = (a[left] + a[right]) / 2.0;
                    output->scalar_value = mathblocks_statistics_median(scratch, count);
                    break;
                }
                case 19:
                    output->scalar_value = mathblocks_square_root(
                        mathblocks_compensated_product_sum(a, a, first->count) / first->count);
                    break;
                case 23:
                {
                    if (first->count <= 0 || first->count != second->count || scratch == null)
                    {
                        output->valid = 0;
                        break;
                    }
                    double* left_ranks = scratch;
                    double* right_ranks = scratch + first->count;
                    mathblocks_statistics_rank(a, first->count, left_ranks);
                    mathblocks_statistics_rank(b, first->count, right_ranks);
                    output->scalar_value = mathblocks_statistics_pearson(
                        left_ranks,
                        right_ranks,
                        first->count);
                    break;
                }
                case 24:
                {
                    if (first->count != second->count || scratch == null)
                    {
                        output->valid = 0;
                        break;
                    }
                    int count = 0;
                    for (int left = 0; left < first->count; left++)
                    {
                        for (int right = left + 1; right < first->count; right++)
                        {
                            double difference = a[right] - a[left];
                            if (difference != 0.0)
                                scratch[count++] = (b[right] - b[left]) / difference;
                        }
                    }
                    if (count == 0)
                        output->valid = 0;
                    else
                        output->scalar_value = mathblocks_statistics_median(scratch, count);
                    break;
                }
                case 25:
                case 26:
                {
                    if (first->count <= 0 || first->count != second->count)
                    {
                        output->valid = 0;
                        break;
                    }
                    double weight_sum = mathblocks_compensated_sum(b, first->count);
                    double mean = mathblocks_compensated_product_sum(a, b, first->count) / weight_sum;
                    if (opcode == 25)
                    {
                        output->scalar_value = mean;
                    }
                    else
                    {
                        double numerator = 0.0;
                        for (int index = 0; index < first->count; index++)
                        {
                            double difference = a[index] - mean;
                            numerator += b[index] * difference * difference;
                        }
                        output->scalar_value = numerator / weight_sum;
                    }
                    break;
                }
            }
            if (output->valid != 0 && opcode != 2 && opcode != 4 && !double.IsFinite(output->scalar_value))
                output->valid = 0;
        }
    }
}
