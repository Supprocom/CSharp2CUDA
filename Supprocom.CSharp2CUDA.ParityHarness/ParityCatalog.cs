using System.Collections.Immutable;
using System.Globalization;
using System.Numerics;
using System.Reflection;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>The chunk 1 cases: operators, conversions, the Math and MathF members the translator maps, intrinsics, and the corpus.</summary>
public static class ParityCatalog
{
    private static readonly Lazy<ImmutableArray<ParityCase>> AllCases = new(BuildAll);

    private static readonly ParityType[] Numeric =
        [.. ParityTypes.All.Where(static type => type != ParityType.Bool)];

    private static readonly ParityType[] Integral =
        [.. ParityTypes.All.Where(ParityTypes.IsIntegral)];

    private static readonly string[] DoubleUnary =
    [
        "Abs", "Acos", "Acosh", "Asin", "Asinh", "Atan", "Atanh", "Cbrt", "Ceiling", "Cos", "Cosh", "Exp", "Floor", "ILogB",
        "Log", "Log10", "Log2", "Round", "Sign", "Sin", "Sinh", "Sqrt", "Tan", "Tanh", "Truncate",
    ];

    private static readonly string[] DoubleBinary = ["Atan2", "CopySign", "IEEERemainder", "Max", "Min", "Pow"];

    private static readonly string[] DoubleTernary = ["Clamp", "FusedMultiplyAdd"];

    public static ImmutableArray<ParityCase> All => AllCases.Value;

    public static IEnumerable<ParityCase> InGroup(string group) =>
        All.Where(parityCase => string.Equals(parityCase.Group, group, StringComparison.Ordinal));

    public static ImmutableArray<string> Groups { get; } = [.. All.Select(static parityCase => parityCase.Group).Distinct(StringComparer.Ordinal)];

    public static ParityCase ById(string id) =>
        All.First(parityCase => string.Equals(parityCase.Id, id, StringComparison.Ordinal));

    /// <summary>The Math and MathF members whose parameters and return are primitive, with the cases the catalog has for them.</summary>
    public static IReadOnlyList<MethodInfo> MathCandidates() =>
    [
        .. new[] { typeof(Math), typeof(MathF) }
            .SelectMany(static owner => owner.GetMethods(BindingFlags.Public | BindingFlags.Static))
            .Where(IsPrimitiveSignature)
            .OrderBy(static method => method.DeclaringType!.Name, StringComparer.Ordinal)
            .ThenBy(static method => method.Name, StringComparer.Ordinal)
            .ThenBy(static method => string.Join(",", method.GetParameters().Select(static parameter => parameter.ParameterType.Name)), StringComparer.Ordinal),
    ];

    /// <summary>A one-line case that calls the method with its own parameter types (the case the catalog would build for it).</summary>
    public static ParityCase ForMethod(MethodInfo method, string group, string category)
    {
        ArgumentNullException.ThrowIfNull(method);
        var parameters = method.GetParameters().Select(static parameter => ParityTypes.FromClr(parameter.ParameterType)).ToImmutableArray();
        var arguments = string.Join(", ", parameters.Select((_, index) => ParityCaseFactory.ParameterName(index)));
        var owner = method.DeclaringType!.FullName!.Replace('+', '.');
        var id = $"{category}.{method.DeclaringType.Name}.{method.Name}.{string.Join("_", parameters.Select(ParityTypes.Keyword))}";
        return ParityCaseFactory.OneLine(
            id,
            group,
            category,
            parameters,
            ParityTypes.FromClr(method.ReturnType),
            $"{owner}.{method.Name}({arguments})",
            canTrap: CanThrow(method, parameters));
    }

    private static bool IsPrimitiveSignature(MethodInfo method) =>
        !method.IsGenericMethod
        && ParityTypes.TryFromClr(method.ReturnType, out _)
        && method.GetParameters().All(static parameter =>
            !parameter.ParameterType.IsByRef && ParityTypes.TryFromClr(parameter.ParameterType, out _));

    // Members the framework documents as throwing: Abs of the minimum value, Sign of NaN, Clamp with min greater than max.
    private static bool CanThrow(MethodInfo method, ImmutableArray<ParityType> parameters) => method.Name switch
    {
        "Abs" => ParityTypes.IsIntegral(parameters[0]) && ParityTypes.IsSigned(parameters[0]),
        "Sign" => ParityTypes.IsFloating(parameters[0]),
        "Clamp" => true,
        _ => false,
    };

    private static ImmutableArray<ParityCase> BuildAll()
    {
        var cases = new List<ParityCase>();
        AddOperators(cases);
        AddConversions(cases);
        AddMath(cases);
        AddIntrinsics(cases);
        AddCorpus(cases);
        return [.. cases];
    }

    // ---- Operators ----

    private static void AddOperators(List<ParityCase> cases)
    {
        foreach (var type in Numeric)
            AddNumericOperators(cases, type);
        foreach (var type in Integral)
            AddIntegralOperators(cases, type);
        AddBoolOperators(cases);
        foreach (var type in new[] { ParityType.U8, ParityType.I8, ParityType.I16, ParityType.U16, ParityType.Char16 })
        {
            var keyword = ParityTypes.Keyword(type);
            foreach (var (name, symbol) in new[] { ("add", "+"), ("sub", "-"), ("mul", "*") })
            {
                cases.Add(Operator(type, "narrow_" + name, [type, type], type, $"({keyword})(a {symbol} b)"));
            }
        }
    }

    private static void AddNumericOperators(List<ParityCase> cases, ParityType type)
    {
        var promoted = Promote(type);
        var integral = ParityTypes.IsIntegral(type);
        foreach (var (name, symbol) in new[] { ("add", "+"), ("sub", "-"), ("mul", "*") })
            cases.Add(Operator(type, name, [type, type], promoted, $"a {symbol} b"));
        foreach (var (name, symbol) in new[] { ("div", "/"), ("rem", "%") })
            cases.Add(Operator(type, name, [type, type], promoted, $"a {symbol} b", canTrap: integral));
        if (type != ParityType.U64)
            cases.Add(Operator(type, "neg", [type], type == ParityType.U32 ? ParityType.I64 : promoted, "-a"));
        foreach (var (name, symbol) in new[] { ("eq", "=="), ("ne", "!="), ("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">=") })
            cases.Add(Operator(type, name, [type, type], ParityType.Bool, $"a {symbol} b"));
    }

    private static void AddIntegralOperators(List<ParityCase> cases, ParityType type)
    {
        var promoted = Promote(type);
        foreach (var (name, symbol) in new[] { ("and", "&"), ("or", "|"), ("xor", "^") })
            cases.Add(Operator(type, name, [type, type], promoted, $"a {symbol} b"));
        cases.Add(Operator(type, "not", [type], promoted, "~a"));
        foreach (var (name, symbol) in new[] { ("shl", "<<"), ("shr", ">>"), ("ushr", ">>>") })
            cases.Add(Operator(type, name, [type, ParityType.I32], promoted, $"a {symbol} b"));
    }

    private static void AddBoolOperators(List<ParityCase> cases)
    {
        foreach (var (name, symbol) in new[] { ("and", "&"), ("or", "|"), ("xor", "^"), ("eq", "=="), ("ne", "!="), ("andalso", "&&"), ("orelse", "||") })
            cases.Add(Operator(ParityType.Bool, name, [ParityType.Bool, ParityType.Bool], ParityType.Bool, $"a {symbol} b"));
        cases.Add(Operator(ParityType.Bool, "not", [ParityType.Bool], ParityType.Bool, "!a"));
    }

    private static ParityCase Operator(
        ParityType type,
        string name,
        ImmutableArray<ParityType> parameters,
        ParityType returnType,
        string expression,
        bool canTrap = false) =>
        ParityCaseFactory.OneLine(
            $"op.{ParityTypes.Keyword(type)}.{name}",
            $"ops.{ParityTypes.Keyword(type)}",
            "operators",
            parameters,
            returnType,
            expression,
            canTrap);

    private static ParityType Promote(ParityType type) => type is ParityType.U8 or ParityType.I8 or ParityType.I16 or ParityType.U16 or ParityType.Char16
        ? ParityType.I32
        : type;

    // ---- Conversions ----

    private static void AddConversions(List<ParityCase> cases)
    {
        foreach (var from in Numeric)
        {
            foreach (var to in Numeric)
            {
                if (from == to)
                    continue;
                cases.Add(ParityCaseFactory.OneLine(
                    $"conv.{ParityTypes.Keyword(from)}.{ParityTypes.Keyword(to)}",
                    $"conv.{ParityTypes.Keyword(from)}",
                    "conversions",
                    [from],
                    to,
                    $"({ParityTypes.Keyword(to)})a"));
            }
        }
    }

    // ---- Math and MathF ----

    private static void AddMath(List<ParityCase> cases)
    {
        AddFloatingMath(cases, typeof(Math), typeof(double), "math.double");
        AddFloatingMath(cases, typeof(MathF), typeof(float), "math.float");
        foreach (var type in new[] { typeof(sbyte), typeof(short), typeof(int), typeof(long) })
        {
            AddMath(cases, typeof(Math), "Abs", [type], "math.integral");
            AddMath(cases, typeof(Math), "Sign", [type], "math.integral");
        }
        foreach (var type in new[] { typeof(sbyte), typeof(byte), typeof(short), typeof(ushort), typeof(int), typeof(uint), typeof(long), typeof(ulong) })
        {
            AddMath(cases, typeof(Math), "Min", [type, type], "math.integral");
            AddMath(cases, typeof(Math), "Max", [type, type], "math.integral");
            AddMath(cases, typeof(Math), "Clamp", [type, type, type], "math.integral");
        }
    }

    private static void AddFloatingMath(List<ParityCase> cases, Type owner, Type element, string group)
    {
        foreach (var name in DoubleUnary)
            AddMath(cases, owner, name, [element], group);
        foreach (var name in DoubleBinary)
            AddMath(cases, owner, name, [element, element], group);
        foreach (var name in DoubleTernary)
        {
            // MathF has no Clamp.
            if (owner.GetMethod(name, [element, element, element]) is not null)
                AddMath(cases, owner, name, [element, element, element], group);
        }
        AddMath(cases, owner, "ScaleB", [element, typeof(int)], group);
    }

    private static void AddMath(List<ParityCase> cases, Type owner, string name, Type[] parameters, string group)
    {
        var method = owner.GetMethod(name, parameters)
            ?? throw new InvalidOperationException($"{owner.Name}.{name} has no such overload.");
        cases.Add(ForMethod(method, group, "math"));
    }

    // ---- Intrinsics the translator maps next to Math ----

    private static void AddIntrinsics(List<ParityCase> cases)
    {
        foreach (var type in new[] { typeof(double), typeof(float) })
        {
            foreach (var name in new[] { "IsNaN", "IsFinite", "IsInfinity" })
                Add(cases, type, name, type);
        }
        Add(cases, typeof(BitConverter), "DoubleToInt64Bits", typeof(double));
        Add(cases, typeof(BitConverter), "Int64BitsToDouble", typeof(long));
        Add(cases, typeof(BitConverter), "SingleToInt32Bits", typeof(float));
        Add(cases, typeof(BitConverter), "Int32BitsToSingle", typeof(int));
        foreach (var type in new[] { typeof(uint), typeof(ulong) })
        {
            foreach (var name in new[] { "LeadingZeroCount", "PopCount", "TrailingZeroCount", "Log2", "RoundUpToPowerOf2" })
                Add(cases, typeof(BitOperations), name, type);
            foreach (var name in new[] { "RotateLeft", "RotateRight" })
                Add(cases, typeof(BitOperations), name, type, typeof(int));
        }
        foreach (var type in new[] { typeof(int), typeof(long), typeof(uint), typeof(ulong) })
            Add(cases, typeof(BitOperations), "IsPow2", type);
    }

    private static void Add(List<ParityCase> cases, Type owner, string name, params Type[] parameters)
    {
        var method = owner.GetMethod(name, parameters)
            ?? throw new InvalidOperationException($"{owner.Name}.{name} has no such overload.");
        cases.Add(ForMethod(method, "intrinsics", "intrinsics"));
    }

    // ---- The portability corpus (primitive signatures only) ----

    private static void AddCorpus(List<ParityCase> cases)
    {
        const string corpusNamespace = "Supprocom.CSharp2CUDA.Tests.PortabilityCorpus";
        var d = ParityType.F64;
        var i = ParityType.I32;
        var u = ParityType.U32;
        AddCorpus(cases, corpusNamespace, "AbsDifference", "Calculate", [i, i], i);
        AddCorpus(cases, corpusNamespace, "ClampValue", "Calculate", [d, d, d], d, canTrap: true);
        AddCorpus(cases, corpusNamespace, "Polynomial", "Evaluate", [d], d);
        AddCorpus(cases, corpusNamespace, "LinearInterpolation", "Calculate", [d, d, d], d);
        AddCorpus(cases, corpusNamespace, "ExponentialDecay", "Calculate", [d, d, d], d);
        AddCorpus(cases, corpusNamespace, "Hypotenuse", "Calculate", [d, d], d);
        AddCorpus(cases, corpusNamespace, "PowerValue", "Calculate", [d, d], d);
        AddCorpus(cases, corpusNamespace, "LogGrowth", "Calculate", [d], d);
        AddCorpus(cases, corpusNamespace, "RotateBits", "Calculate", [u, i], u);
        AddCorpus(cases, corpusNamespace, "FibonacciValue", "Calculate", [i], i, domains: [new ParityDomain(-3, 100)]);
        AddCorpus(cases, corpusNamespace, "WeightedScore", "Calculate", [d, d, d], d);
        AddCorpus(cases, corpusNamespace, "HashMix", "Calculate", [u], u);
        AddCorpus(cases, corpusNamespace, "GreatestCommonDivisor", "Calculate", [i, i], i, canTrap: true);
        AddCorpus(cases, corpusNamespace, "PropertyCounter", "Increment", [i], i);
    }

    private static void AddCorpus(
        List<ParityCase> cases,
        string corpusNamespace,
        string className,
        string methodName,
        ImmutableArray<ParityType> parameters,
        ParityType returnType,
        bool canTrap = false,
        ImmutableArray<ParityDomain?> domains = default)
    {
        var resource = "Corpus/" + className + ".cs";
        using var stream = typeof(ParityCatalog).Assembly.GetManifestResourceStream(resource)
            ?? throw new InvalidOperationException($"The corpus resource {resource} is missing.");
        using var reader = new StreamReader(stream);
        cases.Add(new ParityCase(
            string.Create(CultureInfo.InvariantCulture, $"corpus.{className}.{methodName}"),
            "corpus",
            "corpus",
            reader.ReadToEnd(),
            corpusNamespace + "." + className,
            methodName,
            parameters,
            returnType,
            canTrap)
        {
            Domains = domains.IsDefault ? [] : domains,
        });
    }
}
