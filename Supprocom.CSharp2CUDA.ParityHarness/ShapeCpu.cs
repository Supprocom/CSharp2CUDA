using System.Reflection;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>Runs chunk 2 cases on the CPU through their shims, by reflection.</summary>
internal static class ShapeCpu
{
    public static ShapeCpuRun Run(ParityCpuModule module, ShapeCase shapeCase, int caseIndex, ShapeInputs inputs)
    {
        var shim = module.GetType(ShapeWrapper.ShimNamespace + "." + ShapeWrapper.ShimClass(caseIndex))
            .GetMethod("Run", BindingFlags.Public | BindingFlags.Static)!;
        var structTypes = shapeCase.Parameters.Select(parameter => parameter.Kind == ShapeKind.Struct ? module.GetType(parameter.Struct!.Name) : null).ToArray();
        var returnType = shapeCase.Return?.Kind == ShapeKind.Struct ? module.GetType(shapeCase.Return.Struct!.Name) : null;
        var outputs = new ulong[inputs.Count][];
        var called = new ulong[inputs.Count][][];
        var threw = 0;
        string? threwType = null;
        for (var row = 0; row < inputs.Count; row++)
        {
            var arguments = new object[shapeCase.Parameters.Length];
            for (var position = 0; position < arguments.Length; position++)
                arguments[position] = Build(shapeCase.Parameters[position], structTypes[position], inputs.Rows[row][position]);
            called[row] = [.. arguments.Select((argument, position) => ReadBits(shapeCase.Parameters[position], argument))];
            try
            {
                var result = shim.Invoke(null, arguments);
                var flat = new List<ulong>();
                if (shapeCase.Return is not null)
                    flat.AddRange(ReadBits(shapeCase.Return, result!));
                for (var position = 0; position < arguments.Length; position++)
                {
                    if (shapeCase.Parameters[position].IsMutableArray)
                        flat.AddRange(ReadBits(shapeCase.Parameters[position], arguments[position]));
                }
                outputs[row] = [.. flat];
            }
            catch (TargetInvocationException exception)
            {
                outputs[row] = null!;
                threw++;
                threwType ??= (exception.InnerException ?? exception).GetType().Name;
            }
        }
        return new ShapeCpuRun { Outputs = outputs, Called = called, ThrewCount = threw, ThrewType = threwType };
    }

    private static object Build(ShapeParam parameter, Type? structType, ulong[] bits)
    {
        switch (parameter.Kind)
        {
            case ShapeKind.Scalar:
                return ParityTypes.FromBits(parameter.Type, bits[0]);
            case ShapeKind.Array:
                var array = Array.CreateInstance(ParityTypes.ClrType(parameter.Type), bits.Length);
                for (var index = 0; index < bits.Length; index++)
                    array.SetValue(ParityTypes.FromBits(parameter.Type, bits[index]), index);
                return array;
            default:
                var boxed = Activator.CreateInstance(structType!)!;
                for (var index = 0; index < bits.Length; index++)
                {
                    var field = parameter.Struct!.Fields[index];
                    structType!.GetField(field.Name)!.SetValue(boxed, ParityTypes.FromBits(field.Type, bits[index]));
                }
                return boxed;
        }
    }

    private static ulong[] ReadBits(ShapeParam parameter, object value)
    {
        switch (parameter.Kind)
        {
            case ShapeKind.Scalar:
                return [ParityTypes.ToBits(parameter.Type, value is Enum ? Convert.ChangeType(value, ParityTypes.ClrType(parameter.Type), System.Globalization.CultureInfo.InvariantCulture) : value)];
            case ShapeKind.Array:
                var array = (Array)value;
                var bits = new ulong[array.Length];
                for (var index = 0; index < bits.Length; index++)
                    bits[index] = ParityTypes.ToBits(parameter.Type, array.GetValue(index)!);
                return bits;
            default:
                return [.. parameter.Struct!.Fields.Select(field => ParityTypes.ToBits(field.Type, value.GetType().GetField(field.Name)!.GetValue(value)!))];
        }
    }
}
