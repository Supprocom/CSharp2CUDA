#pragma warning disable CS0078, CS0649

using System;
using Supprocom.CSharp2CUDA;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

internal static unsafe class ScalarModule
{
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

    [CudaDevice]
    private static double mathblocks_positive_infinity()
    {
        return BitConverter.Int64BitsToDouble((long)0x7ff0000000000000UL);
    }

    [CudaDevice]
    private static double mathblocks_quiet_nan()
    {
        return BitConverter.Int64BitsToDouble((long)0x7ff8000000000000UL);
    }

    [CudaDevice]
    private static double mathblocks_square_root(double value)
    {
        if (value == 0.0 || (double.IsInfinity(value) && value > 0.0))
            return value;
        if (value < 0.0 || double.IsNaN(value))
            return mathblocks_quiet_nan();

        double scaled = value;
        double correction = 1.0;
        ulong bits = (ulong)BitConverter.DoubleToInt64Bits(scaled);
        if ((bits & 0x7ff0000000000000UL) == 0UL)
        {
            scaled *= BitConverter.Int64BitsToDouble((long)0x4350000000000000UL);
            correction = BitConverter.Int64BitsToDouble((long)0x3e40000000000000UL);
            bits = (ulong)BitConverter.DoubleToInt64Bits(scaled);
        }

        double estimate = BitConverter.Int64BitsToDouble((long)((bits >> 1) + 0x1ff8000000000000UL));
        for (int iteration = 0; iteration < 7; iteration++)
            estimate = 0.5 * (estimate + scaled / estimate);
        return estimate * correction;
    }

    [CudaDevice]
    private static double mathblocks_exponential(double value)
    {
        if (value > 709.782712893383973096)
            return mathblocks_positive_infinity();
        if (value < -745.13321910194110842)
            return 0.0;

        double exponent_value = Math.Floor(1.44269504088896340736 * value + 0.5);
        int exponent = (int)exponent_value;
        double reduced = value - exponent_value * 0.693359375;
        reduced -= exponent_value * -0.000212194440054690582768;
        double square = reduced * reduced;
        double numerator = reduced * ((
            0.000126177193074810590878 * square + 0.03029944077074419613) * square + 1.0);
        double denominator = (((
            0.00000300198505138664455042 * square + 0.00252448340349684104192) * square +
            0.227265548208155028766) * square + 2.0);
        double result = 1.0 + 2.0 * numerator / (denominator - numerator);
        return Math.ScaleB(result, exponent);
    }

    [CudaDevice]
    private static double mathblocks_natural_logarithm(double value)
    {
        if (value == 0.0)
            return -mathblocks_positive_infinity();
        if (value < 0.0 || double.IsNaN(value))
            return mathblocks_quiet_nan();
        if (double.IsInfinity(value))
            return mathblocks_positive_infinity();

        int exponent = Math.ILogB(value) + 1;
        double reduced = Math.ScaleB(value, -exponent);
        if (reduced < 0.70710678118654752440)
        {
            exponent--;
            reduced = 2.0 * reduced - 1.0;
        }
        else
        {
            reduced -= 1.0;
        }

        double square = reduced * reduced;
        double numerator = (((((
            0.000101875663804580931796 * reduced + 0.497494994976747001425) * reduced +
            4.70579119878881725854) * reduced + 14.4989225341610930846) * reduced +
            17.9368678507819816313) * reduced + 7.70838733755885391666);
        double denominator = (((((
            reduced + 11.2873587189167450590) * reduced + 45.2279145837532221105) * reduced +
            82.9875266912776603211) * reduced + 71.1544750618563894466) * reduced +
            23.1251620126765340583);
        double correction = reduced * (square * numerator / denominator);
        correction -= exponent * 0.000212194440054690582768;
        correction -= 0.5 * square;
        return reduced + correction + exponent * 0.693359375;
    }

    [CudaDevice]
    private static double mathblocks_log_one_plus(double value)
    {
        double sum = 1.0 + value;
        return sum == 1.0
            ? value
            : mathblocks_natural_logarithm(sum) - ((sum - 1.0) - value) / sum;
    }

    [CudaDevice]
    private static double mathblocks_binary_logarithm(double value)
    {
        ulong bits = (ulong)BitConverter.DoubleToInt64Bits(value);
        int exponent = (int)((bits >> 52) & 0x7ffUL);
        ulong fraction = bits & 0x000fffffffffffffUL;
        if (exponent > 0 && exponent < 0x7ff && fraction == 0UL)
            return (double)(exponent - 1023);
        return mathblocks_natural_logarithm(value) / 0.69314718055994530942;
    }

    [CudaDevice]
    private static double mathblocks_integer_power(double value, long exponent)
    {
        if (exponent == 0)
            return 1.0;
        bool negative = exponent < 0;
        ulong remaining = negative
            ? (ulong)(-(exponent + 1)) + 1UL
            : (ulong)exponent;
        double power_base = value;
        double result = 1.0;
        while (remaining != 0UL)
        {
            if ((remaining & 1UL) != 0UL)
                result *= power_base;
            remaining >>= 1;
            if (remaining != 0UL)
                power_base *= power_base;
        }
        return negative ? 1.0 / result : result;
    }

    [CudaDevice]
    private static double mathblocks_power(double value, double exponent)
    {
        if (exponent == Math.Truncate(exponent) && Math.Abs(exponent) <= 9223372036854775807.0)
            return mathblocks_integer_power(value, (long)exponent);
        if (value < 0.0)
            return mathblocks_quiet_nan();
        if (value == 0.0)
            return exponent > 0.0 ? 0.0 : mathblocks_positive_infinity();
        return mathblocks_exponential(exponent * mathblocks_natural_logarithm(value));
    }

    [CudaDevice]
    private static double mathblocks_cube_root(double value)
    {
        if (value == 0.0)
            return value;
        double magnitude = Math.Abs(value);
        double estimate = mathblocks_exponential(mathblocks_natural_logarithm(magnitude) / 3.0);
        for (int iteration = 0; iteration < 3; iteration++)
            estimate = (2.0 * estimate + magnitude / (estimate * estimate)) / 3.0;
        return Math.CopySign(estimate, value);
    }

    [CudaDevice]
    private static double mathblocks_sine(double value)
    {
        double sign = 1.0;
        double x = value;
        if (x < 0.0)
        {
            sign = -1.0;
            x = -x;
        }
        double octant_value = Math.Floor(x / 0.78539816339744830962);
        int octant = (int)(octant_value - Math.Floor(octant_value * 0.125) * 8.0);
        if ((octant & 1) != 0)
        {
            octant++;
            octant_value++;
        }
        octant &= 7;
        if (octant > 3)
        {
            sign = -sign;
            octant -= 4;
        }
        double reduced = ((x - octant_value * 0.785398125648498535156) -
                          octant_value * 0.0000000377489470793079817668) -
                         octant_value * 0.00000000000000269515142907905952645;
        double square = reduced * reduced;
        if (octant == 1 || octant == 2)
        {
            double polynomial = (((((
                -0.0000000000113585365213876817300 * square +
                0.00000000208757008419747316778) * square -
                0.000000275573141792967388112) * square +
                0.0000248015872888517045348) * square -
                0.00138888888888730564116) * square +
                0.0416666666666665929218);
            return sign * (1.0 - 0.5 * square + square * square * polynomial);
        }
        double sine_polynomial = (((((
            0.000000000158962301576546568060 * square -
            0.0000000250507477628578072866) * square +
            0.00000275573136213857245213) * square -
            0.000198412698295895385996) * square +
            0.00833333333332211858878) * square -
            0.166666666666666307295);
        return sign * (reduced + reduced * square * sine_polynomial);
    }

    [CudaDevice]
    private static double mathblocks_cosine(double value)
    {
        double x = Math.Abs(value);
        double sign = 1.0;
        double octant_value = Math.Floor(x / 0.78539816339744830962);
        int octant = (int)(octant_value - Math.Floor(octant_value * 0.125) * 8.0);
        if ((octant & 1) != 0)
        {
            octant++;
            octant_value++;
        }
        octant &= 7;
        if (octant > 3)
        {
            octant -= 4;
            sign = -sign;
        }
        if (octant > 1)
            sign = -sign;
        double reduced = ((x - octant_value * 0.785398125648498535156) -
                          octant_value * 0.0000000377489470793079817668) -
                         octant_value * 0.00000000000000269515142907905952645;
        double square = reduced * reduced;
        if (octant == 1 || octant == 2)
        {
            double sine_polynomial = (((((
                0.000000000158962301576546568060 * square -
                0.0000000250507477628578072866) * square +
                0.00000275573136213857245213) * square -
                0.000198412698295895385996) * square +
                0.00833333333332211858878) * square -
                0.166666666666666307295);
            return sign * (reduced + reduced * square * sine_polynomial);
        }
        double polynomial = (((((
            -0.0000000000113585365213876817300 * square +
            0.00000000208757008419747316778) * square -
            0.000000275573141792967388112) * square +
            0.0000248015872888517045348) * square -
            0.00138888888888730564116) * square +
            0.0416666666666665929218);
        return sign * (1.0 - 0.5 * square + square * square * polynomial);
    }

    [CudaDevice]
    private static double mathblocks_arc_tangent(double value)
    {
        double sign = value < 0.0 ? -1.0 : 1.0;
        double x = Math.Abs(value);
        double offset = 0.0;
        if (x > 2.4142135623730950488)
        {
            offset = 3.14159265358979323846 / 2.0;
            x = -1.0 / x;
        }
        else if (x > 0.4142135623730950488)
        {
            offset = 3.14159265358979323846 / 4.0;
            x = (x - 1.0) / (x + 1.0);
        }

        double z = x * x;
        double numerator = ((((
            -0.8750608600031904122785 * z - 16.15753718733365076637) * z -
            75.00855792314704667340) * z - 122.8866684490136173410) * z -
            64.85021904942025371773);
        double denominator = (((((
            z + 24.85846490142306297962) * z + 165.0270098316988542046) * z +
            432.8810604912902668951) * z + 485.3903996359136964868) * z +
            194.5506571482613964425);
        return sign * (offset + x + x * z * numerator / denominator);
    }

    [CudaDevice]
    private static double mathblocks_arc_tangent_2(double y, double x)
    {
        const double pi = 3.14159265358979323846;
        if (x > 0.0)
            return mathblocks_arc_tangent(y / x);
        if (x < 0.0)
            return y >= 0.0
                ? mathblocks_arc_tangent(y / x) + pi
                : mathblocks_arc_tangent(y / x) - pi;
        if (y > 0.0)
            return pi / 2.0;
        if (y < 0.0)
            return -pi / 2.0;
        return 0.0;
    }

    [CudaDevice]
    private static double mathblocks_arc_cosine(double value)
    {
        if (value < -1.0 || value > 1.0)
            return mathblocks_quiet_nan();
        return mathblocks_arc_tangent_2(
            mathblocks_square_root((1.0 - value) * (1.0 + value)),
            value);
    }

    [CudaDevice]
    private static double mathblocks_inverse_hyperbolic_sine(double value)
    {
        if (value == 0.0)
            return value;
        double magnitude = Math.Abs(value);
        return Math.CopySign(
            mathblocks_natural_logarithm(magnitude + mathblocks_square_root(magnitude * magnitude + 1.0)),
            value);
    }

    [CudaDevice]
    private static double mathblocks_error_function(double value)
    {
        if (value == 0.0)
            return 0.0;
        double magnitude = Math.Abs(value);
        double t = 1.0 / (1.0 + 0.5 * magnitude);
        double tau = t * mathblocks_exponential(
            -magnitude * magnitude - 1.26551223 +
            t * (1.00002368 +
            t * (0.37409196 +
            t * (0.09678418 +
            t * (-0.18628806 +
            t * (0.27886807 +
            t * (-1.13520398 +
            t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))));
        return Math.CopySign(1.0 - tau, value);
    }

    [CudaGlobal]
    private static void mathblocks_scalar(
        int opcode,
        [CudaReadOnly] MathBlockSlot** inputs,
        int input_count,
        MathBlockSlot* output)
    {
        if (blockIdx.x != 0 || threadIdx.x != 0)
            return;

        MathBlockSlot* first = input_count > 0 ? inputs[0] : null;
        MathBlockSlot* second = input_count > 1 ? inputs[1] : null;
        MathBlockSlot* third = input_count > 2 ? inputs[2] : null;

        output->scalar_value = 0.0;
        output->boolean_value = 0;
        output->valid = (first == null || first->valid != 0) ? 1 : 0;
        if (second != null)
            output->valid = (output->valid != 0 && second->valid != 0) ? 1 : 0;
        if (third != null)
            output->valid = (output->valid != 0 && third->valid != 0) ? 1 : 0;
        if (output->valid == 0)
            return;

        double a = first == null ? 0.0 : first->scalar_value;
        double b = second == null ? 0.0 : second->scalar_value;
        double c = third == null ? 0.0 : third->scalar_value;
        bool scalar_output = true;

        switch (opcode)
        {
            case 0: output->scalar_value = a + b; break;
            case 1: output->scalar_value = a - b; break;
            case 2: output->scalar_value = a * b; break;
            case 3: output->scalar_value = a / b; break;
            case 4: output->scalar_value = -a; break;
            case 5: output->scalar_value = Math.Abs(a); break;
            case 6: output->scalar_value = (a > 0.0 ? 1 : 0) - (a < 0.0 ? 1 : 0); break;
            case 7: output->scalar_value = a > 0.0 ? a : 0.0; break;
            case 8: output->scalar_value = Math.Min(a, b); break;
            case 9: output->scalar_value = Math.Max(a, b); break;
            case 10: output->scalar_value = Math.Min(Math.Max(a, b), c); break;
            case 11: output->scalar_value = 1.0 / a; break;
            case 12: output->scalar_value = a * a; break;
            case 13: output->scalar_value = a * a * a; break;
            case 14: output->scalar_value = mathblocks_square_root(a); break;
            case 15: output->scalar_value = mathblocks_cube_root(a); break;
            case 16: output->scalar_value = mathblocks_power(a, b); break;
            case 17: output->scalar_value = mathblocks_exponential(a); break;
            case 18: output->scalar_value = mathblocks_natural_logarithm(a); break;
            case 19: output->scalar_value = mathblocks_binary_logarithm(a); break;
            case 20:
                output->scalar_value = mathblocks_natural_logarithm(a) / 2.30258509299404568402;
                break;
            case 21: output->scalar_value = mathblocks_sine(a); break;
            case 22: output->scalar_value = mathblocks_cosine(a); break;
            case 23: output->scalar_value = mathblocks_sine(a) / mathblocks_cosine(a); break;
            case 24:
                output->scalar_value = mathblocks_arc_tangent_2(a, mathblocks_square_root((1.0 - a) * (1.0 + a)));
                break;
            case 25: output->scalar_value = mathblocks_arc_cosine(a); break;
            case 26: output->scalar_value = mathblocks_arc_tangent(a); break;
            case 27: output->scalar_value = mathblocks_arc_tangent_2(a, b); break;
            case 28:
            {
                double positive = mathblocks_exponential(a);
                double negative = mathblocks_exponential(-a);
                output->scalar_value = (positive - negative) / 2.0;
                break;
            }
            case 29:
            {
                double positive = mathblocks_exponential(a);
                double negative = mathblocks_exponential(-a);
                output->scalar_value = (positive + negative) / 2.0;
                break;
            }
            case 30:
            {
                double positive = mathblocks_exponential(a);
                double negative = mathblocks_exponential(-a);
                output->scalar_value = (positive - negative) / (positive + negative);
                break;
            }
            case 31: output->scalar_value = mathblocks_inverse_hyperbolic_sine(a); break;
            case 32:
                output->scalar_value = mathblocks_natural_logarithm(
                    a + mathblocks_square_root(a * a - 1.0));
                break;
            case 33: output->scalar_value = 0.5 * mathblocks_log_one_plus(2.0 * a / (1.0 - a)); break;
            case 34: output->scalar_value = Math.Floor(a); break;
            case 35: output->scalar_value = Math.Ceiling(a); break;
            case 36: output->scalar_value = Math.Round(a); break;
            case 37: output->scalar_value = Math.Truncate(a); break;
            case 38: output->scalar_value = a % b; break;
            case 39:
                output->scalar_value = a >= 0.0
                    ? 1.0 / (1.0 + mathblocks_exponential(-a))
                    : mathblocks_exponential(a) / (1.0 + mathblocks_exponential(a));
                break;
            case 40:
                output->scalar_value = mathblocks_natural_logarithm(a / (1.0 - a));
                break;
            case 41:
                output->scalar_value = Math.Max(a, 0.0) +
                    mathblocks_log_one_plus(mathblocks_exponential(-Math.Abs(a)));
                break;
            case 42: output->scalar_value = mathblocks_log_one_plus(a); break;
            case 43: output->scalar_value = mathblocks_error_function(a); break;
            case 44: output->boolean_value = a == b ? 1 : 0; scalar_output = false; break;
            case 45: output->boolean_value = a != b ? 1 : 0; scalar_output = false; break;
            case 46: output->boolean_value = a < b ? 1 : 0; scalar_output = false; break;
            case 47: output->boolean_value = a <= b ? 1 : 0; scalar_output = false; break;
            case 48: output->boolean_value = a > b ? 1 : 0; scalar_output = false; break;
            case 49: output->boolean_value = a >= b ? 1 : 0; scalar_output = false; break;
            case 50:
                output->boolean_value = (first->boolean_value != 0 && second->boolean_value != 0) ? 1 : 0;
                scalar_output = false;
                break;
            case 51:
                output->boolean_value = (first->boolean_value != 0 || second->boolean_value != 0) ? 1 : 0;
                scalar_output = false;
                break;
            case 52:
                output->boolean_value = (first->boolean_value != second->boolean_value) ? 1 : 0;
                scalar_output = false;
                break;
            case 53:
                output->boolean_value = first->boolean_value == 0 ? 1 : 0;
                scalar_output = false;
                break;
            case 54:
                output->scalar_value = first->boolean_value != 0 ? second->scalar_value : third->scalar_value;
                break;
            default: output->valid = 0; return;
        }

        if (scalar_output && !double.IsFinite(output->scalar_value))
            output->valid = 0;
    }
}
