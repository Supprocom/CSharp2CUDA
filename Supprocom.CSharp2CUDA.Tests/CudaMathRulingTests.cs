using System.Collections;
using System.Globalization;
using System.Reflection;
using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.Compilation;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// A .NET math method is translated only if CUDA gives the same value by definition or if its C# source is translated.
public sealed class CudaMathRulingTests
{
    private const string Reason =
        " has no CUDA translation: .NET has no C# source for it, and CUDA's function differs from it in the last digits. ";

    // Method, CUDA's name of its double form, parameter names.
    private static readonly (string Name, string Function, string Parameters)[] Refused =
    [
        ("Acos", "acos", "x"), ("Acosh", "acosh", "x"), ("Asin", "asin", "x"), ("Asinh", "asinh", "x"),
        ("Atan", "atan", "x"), ("Atan2", "atan2", "y,x"), ("Atanh", "atanh", "x"), ("Cbrt", "cbrt", "x"),
        ("Cos", "cos", "x"), ("Cosh", "cosh", "x"), ("Exp", "exp", "x"), ("Log", "log", "x"),
        ("Log10", "log10", "x"), ("Log2", "log2", "x"), ("Pow", "pow", "x,y"), ("Sin", "sin", "x"),
        ("Sinh", "sinh", "x"), ("Tan", "tan", "x"), ("Tanh", "tanh", "x")
    ];

    public static TheoryData<string, string> RefusedCalls()
    {
        var data = new TheoryData<string, string>();
        foreach (var (name, _, _) in Refused)
        {
            foreach (var type in new[] { "Math", "MathF", "double", "float" })
                data.Add(type, name);
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(RefusedCalls))]
    public void RefusesTheCallWithTheMessageThatSaysWhatToWrite(string type, string name)
    {
        var call = $"{type}.{name}({Arguments(type, name)})";

        var result = CudaTestCompiler.Transpile(Module($"{Target(type)}[0] = {call};"));

        AssertOnlyRefusal(result, Message(type, name));
    }

    // The advice is followed to the letter: the C# the message quotes goes into the program, and the CUDA is read.
    [Theory]
    [MemberData(nameof(RefusedCalls))]
    public void TranslatesWhatTheMessageSaysToWrite(string type, string name)
    {
        var message = Message(type, name);
        var arguments = Arguments(type, name);
        var function = Function(type, name);
        var quoted = message.IndexOf("'[CudaExternal]", StringComparison.Ordinal);
        var declaration = quoted < 0 ? "" : message[(quoted + 1)..message.LastIndexOf('\'')];
        var call = quoted < 0 ? $"Cuda.{name}({arguments})" : $"{function}({arguments})";
        var elsewhere = quoted < 0 ? "" : "internal static class Elsewhere { " +
            declaration.Replace("] static ", "] internal static ", StringComparison.Ordinal) + " }";
        var fromElsewhere = quoted < 0 ? call : "Elsewhere." + call;

        foreach (var source in new[]
        {
            Module($"{Target(type)}[0] = {call};", declaration),
            Module($"{Target(type)}[0] = {fromElsewhere};", before: elsewhere)
        })
        {
            var result = CudaTestCompiler.Transpile(source);

            Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
            Assert.Contains($"{function}(", result.Source, StringComparison.Ordinal);
            Assert.DoesNotContain($"{Scalar(type)} {function}(", result.Source, StringComparison.Ordinal);
        }
    }

    [Theory]
    [MemberData(nameof(RefusedCalls))]
    public void RefusesTheGenericMathCallForTheTypeItIsMadeWith(string type, string name)
    {
        var keyword = Scalar(type);
        var parameters = string.Join(", ", Enumerable.Repeat("x", Count(name)));
        var helper = "private static T Generic<T>(T x) where T : System.Numerics.IFloatingPointIeee754<T> => " +
            $"T.{name}({parameters});";

        var result = CudaTestCompiler.Transpile(Module($"{Target(type)}[0] = Generic({Target(type)}[0]);", helper));

        AssertOnlyRefusal(result, Message(keyword, name));
    }

    [Theory]
    [InlineData("Math", "Func<double, double> f = Math.Exp; a[0] = f(a[0]);", "", "")]
    [InlineData("Math", "a[0] = ((Func<double, double>)Math.Exp)(a[0]);", "", "")]
    [InlineData("Math", "a[0] = new Func<double, double>(Math.Exp)(a[0]);", "", "")]
    [InlineData("Math", "a[0] = Apply(Math.Exp, a[0]);",
        "private static double Apply(Func<double, double> f, double x) => f(x);", "")]
    [InlineData("Math", "delegate*<double, double> f = &Math.Exp; a[0] = f(a[0]);", "", "")]
    [InlineData("Math", "a[0] = ((Func<double, double>)(x => Math.Exp(x)))(a[0]);", "", "")]
    [InlineData("Math", "double Local(double x) => Math.Exp(x); a[0] = Local(a[0]);", "", "")]
    [InlineData("Math", "a[0] = Exp(a[0]);", "", "using static System.Math;")]
    [InlineData("double", "a[0] = Holder<double>.Call(a[0]);", "",
        "internal static class Holder<T> where T : System.Numerics.IExponentialFunctions<T> { public static T Call(T x) => T.Exp(x); }")]
    [InlineData("double", "a[0] = Generic(a[0]);",
        "private static T Generic<T>(T x) where T : System.Numerics.IExponentialFunctions<T> { Func<T, T> f = T.Exp; return f(x); }", "")]
    public void RefusesEveryOtherWayToTheMethod(string type, string body, string members, string before)
    {
        var result = CudaTestCompiler.Transpile(Module(body, members, before));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA061");
        Assert.All(
            result.Diagnostics.Where(static item => string.Equals(item.Id, "CS2CUDA061", StringComparison.Ordinal)),
            item => Assert.Equal(Message(type, "Exp"), item.GetMessage(CultureInfo.InvariantCulture)));
        Assert.DoesNotContain(result.Diagnostics, static item => item.Id is "CS2CUDA026" or "CS2CUDA034" or "CS2CUDA006");
    }

    public static TheoryData<string, string> TranslatedCalls => new()
    {
        { "ScaleB", "a[0] = Math.ScaleB(a[0], n[0]); b[0] = MathF.ScaleB(b[0], n[0]);" },
        { "IEEERemainder", "a[0] = Math.IEEERemainder(a[0], a[1]); b[0] = MathF.IEEERemainder(b[0], b[1]);" },
        { "ILogB", "n[0] = Math.ILogB(a[0]); n[1] = MathF.ILogB(b[0]);" }
    };

    // The helpers themselves are pinned word for word in Translations/Helpers.txt.
    [Theory]
    [MemberData(nameof(TranslatedCalls))]
    public void TranslatesTheMethodFromItsSource(string name, string body)
    {
        var source = Module(body);

        CudaTranslationPairs.AssertPair(nameof(CudaMathRulingTests), name, source, CudaTestCompiler.Transpile(source));
    }

    [Fact]
    public void EveryTranslationPairIsUsed() => CudaTranslationPairs.AssertEveryPairIsUsed(
        nameof(CudaMathRulingTests),
        TranslatedCalls.Select(static row => (string)row[0]));

    [Theory]
    [InlineData("a[0] = Math.ScaleB(a[0], n[0]);", "ScaleBHelpers", "")]
    [InlineData("b[0] = MathF.ScaleB(b[0], n[0]);", "ScaleBHelpers", "")]
    [InlineData("a[0] = Math.IEEERemainder(a[0], a[1]);", "IeeeRemainderHelpers", "IsNegativeHelpers")]
    [InlineData("b[0] = MathF.IEEERemainder(b[0], b[1]);", "IeeeRemainderHelpers", "IsNegativeHelpers")]
    [InlineData("n[0] = Math.ILogB(a[0]);", "ILogBHelpers", "IsNormalHelpers")]
    [InlineData("n[0] = MathF.ILogB(b[0]);", "ILogBHelpers", "IsNormalHelpers")]
    public void WritesAHelperAndWhatItCallsOnlyForAProgramThatCallsTheMethod(string body, string helper, string called)
    {
        ArgumentNullException.ThrowIfNull(called);
        var source = CudaTestCompiler.Transpile(Module(body)).Source;
        var without = CudaTestCompiler.Transpile(Module("a[0] = a[1];")).Source;

        var text = Helper(helper);
        Assert.Contains(text, source, StringComparison.Ordinal);
        Assert.DoesNotContain(text, without, StringComparison.Ordinal);
        if (called.Length == 0)
            return;
        Assert.InRange(source.IndexOf(Helper(called), StringComparison.Ordinal), 0, source.IndexOf(text, StringComparison.Ordinal));
        Assert.DoesNotContain(Helper(called), without, StringComparison.Ordinal);
    }

    // A release opens no new methods: the helpers' own callees stay refused in a developer's code.
    [Theory]
    [InlineData("n[0] = double.IsNegative(a[0]) ? 1 : 0;")]
    [InlineData("n[0] = double.IsNormal(a[0]) ? 1 : 0;")]
    [InlineData("n[0] = (int)BitConverter.DoubleToUInt64Bits(a[0]);")]
    public void DoesNotOpenWhatTheHelpersCallToTheDeveloper(string body) =>
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(Module(body)), "CS2CUDA026");

    // asin is CUDA's name: a declaration of CUDA's function may have it, and nothing of the developer's own.
    [Theory]
    [InlineData("a[0] = Own(a[1]);", "[CudaDevice(Name = \"asin\")] private static double Own(double x) => x;")]
    [InlineData("double asin = a[1]; a[0] = asin;", "")]
    [InlineData("a[0] = Own(a[1]);", "[CudaDevice] private static double Own(double asin) => asin;")]
    [InlineData("asin x = default; a[0] = x.Value;", "private struct asin { public double Value; }")]
    [InlineData("Holder x = default; a[0] = x.asin;", "private struct Holder { public double asin; }")]
    public void RefusesTheNameAsinForTheDevelopersOwn(string body, string members) =>
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(Module(body, members)), "CS2CUDA010");

    [Fact]
    public void WritesTheDevelopersOwnAsinUnderAnotherName()
    {
        var result = CudaTestCompiler.Transpile(Module("a[0] = asin(a[1]);", "[CudaDevice] private static double asin(double x) => x;"));

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Matches(@"__device__ double \w+_asin\(double x\)", result.Source);
        Assert.DoesNotMatch(@"\basin\(", result.Source);
    }

    [Theory]
    [InlineData("[CudaExternal] private static double asin(double x) => throw new NotSupportedException();", "a[0] = asin(a[1]);")]
    [InlineData("[CudaExternalDevice] private static void asin(double* x) => throw new NotSupportedException();", "asin(a);")]
    [InlineData("[CudaExternalDevice(Name = \"asin\")] private static double Own(double x) => throw new NotSupportedException();", "a[0] = Own(a[1]);")]
    public void GivesTheNameAsinToADeclarationOfCudasFunction(string members, string body)
    {
        var result = CudaTestCompiler.Transpile(Module(body, members));

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("asin(", result.Source, StringComparison.Ordinal);
    }

    // Every System.Math, System.MathF, System.Double and System.Single entry of the catalogue has a ruling here.
    [Fact]
    public void EveryCatalogueEntryHasARuling()
    {
        var expected = new List<string>();
        foreach (var (name, _, _) in Refused)
        {
            var doubles = string.Join(",", Enumerable.Repeat("double", Count(name)));
            var singles = string.Join(",", Enumerable.Repeat("float", Count(name)));
            expected.AddRange(
            [
                $"System.Math.{name}({doubles}) refused", $"System.Double.{name}({doubles}) refused",
                $"System.MathF.{name}({singles}) refused", $"System.Single.{name}({singles}) refused"
            ]);
        }

        AddSameByDefinition(expected);
        AddTranslatedAndConstants(expected);

        Assert.Equal(expected.Order(StringComparer.Ordinal), CatalogueEntries().Order(StringComparer.Ordinal));
    }

    // The same value by definition: the CUDA function or operation that stands for the method.
    private static void AddSameByDefinition(List<string> expected)
    {
        expected.AddRange(
        [
            "System.Math.Abs(double) fabs", "System.MathF.Abs(float) fabsf",
            "System.Math.Ceiling(double) ceil", "System.MathF.Ceiling(float) ceilf",
            "System.Math.Floor(double) floor", "System.MathF.Floor(float) floorf",
            "System.Math.Truncate(double) trunc", "System.MathF.Truncate(float) truncf",
            "System.Math.Round(double) nearbyint", "System.MathF.Round(float) nearbyintf",
            "System.Math.Sqrt(double) sqrt", "System.MathF.Sqrt(float) sqrtf",
            "System.Math.FusedMultiplyAdd(double,double,double) fma",
            "System.MathF.FusedMultiplyAdd(float,float,float) fmaf",
            "System.Math.CopySign(double,double) copysign", "System.MathF.CopySign(float,float) copysignf",
            "System.Math.Min(double,double) csharp2cuda_f64_minimum",
            "System.MathF.Min(float,float) csharp2cuda_f32_minimum",
            "System.Math.Max(double,double) csharp2cuda_f64_maximum",
            "System.MathF.Max(float,float) csharp2cuda_f32_maximum",
            "System.Math.Clamp(double,double,double) csharp2cuda_f64_clamp",
            "System.Math.Clamp(float,float,float) csharp2cuda_f32_clamp",
            "System.Math.Sign(double) csharp2cuda_f64_sign", "System.Math.Sign(float) csharp2cuda_f32_sign",
            "System.MathF.Sign(float) csharp2cuda_f32_sign",
            "System.Double.IsFinite(double) isfinite", "System.Single.IsFinite(float) isfinite",
            "System.Double.IsInfinity(double) isinf", "System.Single.IsInfinity(float) isinf",
            "System.Double.IsNaN(double) isnan", "System.Single.IsNaN(float) isnan"
        ]);
        foreach (var type in new[] { "sbyte", "short", "int", "long" })
        {
            expected.Add($"System.Math.Abs({type}) csharp2cuda_integral_abs");
            expected.Add($"System.Math.Sign({type}) csharp2cuda_integral_sign");
        }

        foreach (var type in new[] { "sbyte", "byte", "short", "ushort", "int", "uint", "long", "ulong" })
        {
            expected.Add($"System.Math.Min({type},{type}) csharp2cuda_integral_minimum");
            expected.Add($"System.Math.Max({type},{type}) csharp2cuda_integral_maximum");
            expected.Add($"System.Math.Clamp({type},{type},{type}) csharp2cuda_integral_clamp");
        }

    }

    private static void AddTranslatedAndConstants(List<string> expected)
    {
        // Translated from .NET's C# source.
        expected.AddRange(
        [
            "System.Math.ScaleB(double,int) csharp2cuda_net_f64_scale_b",
            "System.MathF.ScaleB(float,int) csharp2cuda_net_f32_scale_b",
            "System.Math.IEEERemainder(double,double) csharp2cuda_net_f64_ieee_remainder",
            "System.MathF.IEEERemainder(float,float) csharp2cuda_net_f32_ieee_remainder",
            "System.Math.ILogB(double) csharp2cuda_net_f64_ilogb",
            "System.MathF.ILogB(float) csharp2cuda_net_f32_ilogb"
        ]);

        // Constants: the value of the C# constant.
        foreach (var type in new[] { "System.Math", "System.MathF" })
            expected.AddRange([$"{type}.E constant", $"{type}.PI constant", $"{type}.Tau constant"]);
        foreach (var type in new[] { "System.Double", "System.Single" })
        {
            foreach (var name in "Epsilon,MaxValue,MinValue,NaN,NegativeInfinity,NegativeZero,PositiveInfinity".Split(','))
                expected.Add($"{type}.{name} constant");
        }
    }

    private static string Helper(string name) => CudaTranslationPairs.Read("Helpers")["helper " + name]["CUDA"];

    private static IEnumerable<string> CatalogueEntries()
    {
        var catalogue = new CudaSymbolCatalog(CudaTestCompiler.CreateCompilation(""));
        return Entries(catalogue, "runtimeMethods")
            .Select(static entry => $"{Member((ISymbol)entry.Key)} {entry.Value}")
            .Concat(Entries(catalogue, "refusedMethods").Select(static entry => $"{Member((ISymbol)entry.Key)} refused"))
            .Concat(Entries(catalogue, "runtimeFields").Select(static entry => $"{Member((ISymbol)entry.Key)} constant"))
            .Where(static entry =>
                entry.StartsWith("System.Math.", StringComparison.Ordinal) ||
                entry.StartsWith("System.MathF.", StringComparison.Ordinal) ||
                entry.StartsWith("System.Double.", StringComparison.Ordinal) ||
                entry.StartsWith("System.Single.", StringComparison.Ordinal));
    }

    private static IEnumerable<DictionaryEntry> Entries(CudaSymbolCatalog catalogue, string field)
    {
        var dictionary = typeof(CudaSymbolCatalog)
            .GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(catalogue) as IDictionary;
        if (dictionary is null)
            yield break;
        var enumerator = dictionary.GetEnumerator();
        while (enumerator.MoveNext())
            yield return enumerator.Entry;
    }

    private static string Member(ISymbol member)
    {
        var name = $"{member.ContainingType.ContainingNamespace}.{member.ContainingType.MetadataName}.{member.Name}";
        return member is IMethodSymbol method
            ? $"{name}({string.Join(",", method.Parameters.Select(static parameter => parameter.Type.ToDisplayString()))})"
            : name;
    }

    private static int Count(string name) => Entry(name).Parameters.Split(',').Length;

    private static (string Name, string Function, string Parameters) Entry(string name) =>
        Array.Find(Refused, item => string.Equals(item.Name, name, StringComparison.Ordinal));

    private static string Scalar(string type) => type is "Math" or "double" ? "double" : "float";

    private static string Target(string type) => type is "Math" or "double" ? "a" : "b";

    private static string Function(string type, string name) =>
        type is "Math" or "double" ? Entry(name).Function : Entry(name).Function + "f";

    private static string Arguments(string type, string name) =>
        string.Join(", ", Enumerable.Range(0, Count(name)).Select(index => $"{Target(type)}[{index}]"));

    private static string Message(string type, string name)
    {
        var start = $"'{type}.{name}'{Reason}";
        var scalar = Scalar(type);
        if (scalar is "double" && name is "Exp" or "Log" or "Pow")
            return start + $"Write Cuda.{name} to use CUDA's function.";
        var parameters = string.Join(", ", Entry(name).Parameters.Split(',').Select(item => $"{scalar} {item}"));
        var function = Function(type, name);
        return start + $"To use CUDA's function, declare '{function}' with [CudaExternal] and call that, as in " +
            $"'[CudaExternal] static {scalar} {function}({parameters}) => throw new System.NotSupportedException();'.";
    }

    private static void AssertOnlyRefusal(CudaTranspilationResult result, string message)
    {
        CudaTestCompiler.AssertRefused(result, "CS2CUDA061");
        Assert.All(
            result.Diagnostics.Where(static item => item.Severity == DiagnosticSeverity.Error),
            item =>
            {
                Assert.Equal("CS2CUDA061", item.Id);
                Assert.Equal(message, item.GetMessage(CultureInfo.InvariantCulture));
            });
    }

    private static string Module(string body, string members = "", string before = "") => $$"""
        using System;
        using Supprocom.CSharp2CUDA;
        {{before}}
        [TranspileToCUDA]
        internal static unsafe class MathModule
        {
            {{members}}
            [CudaGlobal(Name = "math")]
            private static void Run(double* a, float* b, int* n)
            {
                {{body}}
            }
        }
        """;
}
