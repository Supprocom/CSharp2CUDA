using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed partial class FastLowerer
{
    private static readonly FastLoweredExpr EmptyExpr =
        new(string.Empty, FastType.VoidType, false, false, false, false, false, 0);
    private static readonly FastType[] Double1 = [FastType.DoubleType];
    private static readonly FastType[] Double2 = [FastType.DoubleType, FastType.DoubleType];
    private static readonly FastType[] Double3 = [FastType.DoubleType, FastType.DoubleType, FastType.DoubleType];
    private static readonly FastType[] DoubleInt = [FastType.DoubleType, FastType.IntType];
    private static readonly FastType[] Float1 = [FastType.FloatType];
    private static readonly FastType[] Float2 = [FastType.FloatType, FastType.FloatType];
    private static readonly FastType[] Float3 = [FastType.FloatType, FastType.FloatType, FastType.FloatType];
    private static readonly FastType[] FloatInt = [FastType.FloatType, FastType.IntType];
    private static readonly FastType[] Int1 = [FastType.IntType];
    private static readonly FastType[] UInt1 = [FastType.UIntType];
    private static readonly FastType[] Long1 = [FastType.LongType];

    private readonly record struct FastPlace(
        string AccessCode,
        string AddressCode,
        FastType Type,
        bool IsConst,
        bool HoldsReadOnlyPointer,
        bool IsAddressPinned,
        int Line);

    private sealed class FastOperandSlot(FastExpr expression, FastLoweredExpr value, string? fixedCode = null)
    {
        public FastExpr Expression { get; } = expression;

        public FastLoweredExpr Value { get; set; } = value;

        public FastOperandAccess? Access { get; set; }

        public string? FixedCode { get; } = fixedCode;

        public string Code => FixedCode ?? Value.Code;
    }

    private sealed class FastOperandAccess
    {
        public static readonly FastOperandAccess Empty = new();

        public HashSet<string>? ReadLocals { get; set; }

        public HashSet<string>? WrittenLocals { get; set; }

        public bool ReadsMemory { get; set; }

        public bool WritesMemory { get; set; }

        public bool Writes => WritesMemory || (WrittenLocals is not null && WrittenLocals.Count > 0);
    }

    private readonly record struct FastAtomicSpec(bool IsSupported, bool IsReadOnlyFirst, int Arity, bool ReturnsVoid);

    private bool TryResolveType(FastTypeRef typeRef, out FastType type)
    {
        if (typeRef.IsReadOnlySpan)
        {
            if (typeRef.PointerDepth == 0 &&
                typeRef.TypeArgument is not null &&
                TryResolveType(typeRef.TypeArgument, out var elem) &&
                !elem.IsPointer &&
                !elem.IsReadOnlySpan)
            {
                type = new FastType(FastPrimitiveKind.ReadOnlySpan, 0, null, false, elem);
                return true;
            }
            type = FastType.VoidType;
            return false;
        }

        if (TryResolvePrimitiveKind(typeRef.Name, out var kind))
        {
            type = CreatePrimitiveType(kind, typeRef.PointerDepth);
            return true;
        }

        if (TryFindStruct(typeRef.Name, out var structSymbol))
        {
            type = new FastType(FastPrimitiveKind.Struct, typeRef.PointerDepth, structSymbol.EmittedName);
            return true;
        }

        type = FastType.VoidType;
        return false;
    }

    private bool TryResolvePrimitiveKind(string name, out FastPrimitiveKind kind)
    {
        kind = name switch
        {
            "void" => FastPrimitiveKind.Void,
            "bool" or "Boolean" or "System.Boolean" => FastPrimitiveKind.Bool,
            "sbyte" or "SByte" or "System.SByte" => FastPrimitiveKind.SByte,
            "byte" or "Byte" or "System.Byte" => FastPrimitiveKind.Byte,
            "short" or "Int16" or "System.Int16" => FastPrimitiveKind.Short,
            "ushort" or "UInt16" or "System.UInt16" => FastPrimitiveKind.UShort,
            "char" or "Char" or "System.Char" => FastPrimitiveKind.Char,
            "int" or "Int32" or "System.Int32" => FastPrimitiveKind.Int,
            "uint" or "UInt32" or "System.UInt32" => FastPrimitiveKind.UInt,
            "long" or "Int64" or "System.Int64" => FastPrimitiveKind.Long,
            "ulong" or "UInt64" or "System.UInt64" => FastPrimitiveKind.ULong,
            "float" or "Single" or "System.Single" => FastPrimitiveKind.Float,
            "double" or "Double" or "System.Double" => FastPrimitiveKind.Double,
            "uint3" when HasCudaFunctionsScope() => FastPrimitiveKind.CudaUint3,
            "dim3" when HasCudaFunctionsScope() => FastPrimitiveKind.CudaDim3,
            _ => FastPrimitiveKind.None
        };
        return kind != FastPrimitiveKind.None;
    }

    private static FastType CreatePrimitiveType(FastPrimitiveKind kind, int pointerDepth)
    {
        if (pointerDepth > 0)
            return new FastType(kind, pointerDepth);

        return kind switch
        {
            FastPrimitiveKind.Void => FastType.VoidType,
            FastPrimitiveKind.Bool => FastType.BoolType,
            FastPrimitiveKind.SByte => FastType.SByteType,
            FastPrimitiveKind.Byte => FastType.ByteType,
            FastPrimitiveKind.Short => FastType.ShortType,
            FastPrimitiveKind.UShort => FastType.UShortType,
            FastPrimitiveKind.Char => FastType.CharType,
            FastPrimitiveKind.Int => FastType.IntType,
            FastPrimitiveKind.UInt => FastType.UIntType,
            FastPrimitiveKind.Long => FastType.LongType,
            FastPrimitiveKind.ULong => FastType.ULongType,
            FastPrimitiveKind.Float => FastType.FloatType,
            FastPrimitiveKind.Double => FastType.DoubleType,
            FastPrimitiveKind.CudaUint3 => FastType.CudaUint3Type,
            FastPrimitiveKind.CudaDim3 => FastType.CudaDim3Type,
            _ => FastType.VoidType
        };
    }

    private bool HasCudaFunctionsScope() =>
        context.ModulePlan.HasStaticCudaCallsUsing || context.ModulePlan.HasFunctionsUsing;

    private static bool TryFormatConstant(FastLiteralExpr literal, FastType targetType, out string code)
    {
        if (literal.Kind == FastLiteralKind.Null)
        {
            code = "nullptr";
            return targetType.IsPointer || targetType.Kind == FastPrimitiveKind.None;
        }
        if (targetType.IsPointer)
        {
            code = string.Empty;
            return false;
        }
        if (literal.Kind == FastLiteralKind.Bool)
        {
            code = literal.BoolValue ? "true" : "false";
            return targetType.Kind == FastPrimitiveKind.Bool;
        }
        return TryFormatNumericConstant(literal, targetType.Kind, out code);
    }

    private static bool TryFormatNumericConstant(
        FastLiteralExpr literal,
        FastPrimitiveKind targetKind,
        out string code)
    {
        if (targetKind == FastPrimitiveKind.Float)
            return TryFormatFloatConstant(literal, out code);
        if (targetKind == FastPrimitiveKind.Double)
            return TryFormatDoubleConstant(literal, out code);
        if (literal.Kind is FastLiteralKind.Float or FastLiteralKind.Double)
        {
            code = string.Empty;
            return false;
        }

        var isUnsigned = literal.Kind is FastLiteralKind.UInt or FastLiteralKind.ULong or FastLiteralKind.Char;
        var uval = isUnsigned ? literal.UnsignedValue : unchecked((ulong)literal.SignedValue);
        var sval = isUnsigned ? unchecked((long)literal.UnsignedValue) : literal.SignedValue;
        code = targetKind switch
        {
            FastPrimitiveKind.SByte => unchecked((sbyte)sval).ToString(CultureInfo.InvariantCulture),
            FastPrimitiveKind.Byte => unchecked((byte)uval).ToString(CultureInfo.InvariantCulture),
            FastPrimitiveKind.Short => unchecked((short)sval).ToString(CultureInfo.InvariantCulture),
            FastPrimitiveKind.UShort or FastPrimitiveKind.Char => unchecked((ushort)uval).ToString(CultureInfo.InvariantCulture),
            FastPrimitiveKind.Int => FormatInt32(unchecked((int)sval)),
            FastPrimitiveKind.UInt => unchecked((uint)uval).ToString(CultureInfo.InvariantCulture) + "u",
            FastPrimitiveKind.Long => FormatInt64(sval),
            FastPrimitiveKind.ULong => uval.ToString(CultureInfo.InvariantCulture) + "ull",
            _ => string.Empty
        };
        return code.Length > 0;
    }

    private static bool TryFormatFloatConstant(FastLiteralExpr literal, out string code)
    {
        var value = literal.Kind switch
        {
            FastLiteralKind.Float => literal.FloatValue,
            FastLiteralKind.Double => (float)literal.DoubleValue,
            FastLiteralKind.UInt or FastLiteralKind.ULong or FastLiteralKind.Char => (float)literal.UnsignedValue,
            _ => (float)literal.SignedValue
        };
        code = FormatFloat(value);
        return true;
    }

    private static bool TryFormatDoubleConstant(FastLiteralExpr literal, out string code)
    {
        var value = literal.Kind switch
        {
            FastLiteralKind.Double => literal.DoubleValue,
            FastLiteralKind.Float => literal.FloatValue,
            FastLiteralKind.UInt or FastLiteralKind.ULong or FastLiteralKind.Char => (double)literal.UnsignedValue,
            _ => (double)literal.SignedValue
        };
        code = FormatDouble(value);
        return true;
    }

    private static string FormatInt32(int value) =>
        value == int.MinValue
            ? "(-2147483647 - 1)"
            : value.ToString(CultureInfo.InvariantCulture);

    private static string FormatInt64(long value) =>
        value == long.MinValue
            ? "(-9223372036854775807LL - 1LL)"
            : value.ToString(CultureInfo.InvariantCulture) + "LL";

    private static string FormatFloat(float value)
    {
        var bits = BitConverter.SingleToUInt32Bits(value);
        if (!float.IsFinite(value) || bits == 0x80000000u)
            return $"__int_as_float(csharp2cuda_i32_from_bits(0x{bits:x8}u))";
        var text = value.ToString("R", CultureInfo.InvariantCulture);
        if (!text.Contains('.', StringComparison.Ordinal) &&
            !text.Contains('E', StringComparison.Ordinal) &&
            !text.Contains('e', StringComparison.Ordinal))
        {
            text += ".0";
        }
        return text + "f";
    }

    private static string FormatDouble(double value)
    {
        var bits = BitConverter.DoubleToUInt64Bits(value);
        if (!double.IsFinite(value) || bits == 0x8000000000000000ul)
            return $"__longlong_as_double(csharp2cuda_i64_from_bits(0x{bits:x16}ull))";
        var text = value.ToString("R", CultureInfo.InvariantCulture);
        if (!text.Contains('.', StringComparison.Ordinal) &&
            !text.Contains('E', StringComparison.Ordinal) &&
            !text.Contains('e', StringComparison.Ordinal))
        {
            text += ".0";
        }
        return text;
    }

    private FastLoweredExpr LowerExpr(FastExpr expr, List<FastEmittedStmt> prefix, bool requireValue = true)
    {
        var result = LowerExprCore(expr, prefix);
        if (requireValue && result.Type.Kind == FastPrimitiveKind.Void && !result.Type.IsPointer)
            return FailExpr();
        return result;
    }

    private FastLoweredExpr LowerExprCore(FastExpr expr, List<FastEmittedStmt> prefix) => expr switch
    {
        FastParenExpr paren => LowerExprCore(paren.Inner, prefix),
        FastLiteralExpr literal => LowerLiteral(literal),
        FastIdentExpr ident => LowerIdent(ident),
        FastMemberExpr member => LowerMember(member, prefix),
        FastIndexExpr indexExpr => LowerIndex(indexExpr, prefix),
        FastCallExpr call => LowerCall(call, prefix),
        FastUnaryExpr unary => LowerUnary(unary, prefix),
        FastBinaryExpr binary => LowerBinary(binary, prefix),
        FastAssignExpr assign => LowerAssign(assign, prefix),
        FastTernaryExpr ternary => LowerTernary(ternary, prefix),
        FastCastExpr cast => LowerCast(cast, prefix),
        FastDefaultExpr defaultExpr => LowerDefault(defaultExpr, null),
        FastSizeofExpr sizeofExpr => LowerSizeof(sizeofExpr),
        FastObjectCreateExpr create => LowerObjectCreate(create, prefix),
        _ => FailExpr()
    };

    private FastLoweredExpr LowerTopLevelExpr(FastExpr expr, List<FastEmittedStmt> prefix, bool requireValue = true)
    {
        if (TryLowerTopLevelConstantUnary(expr, out var constant))
            return constant;
        return LowerExpr(expr, prefix, requireValue);
    }

    private FastLoweredExpr LowerTopLevelExprConverted(
        FastExpr expr,
        FastType targetType,
        List<FastEmittedStmt> prefix)
    {
        var unwrapped = UnwrapParens(expr);
        if (unwrapped is FastDefaultExpr { Type: null } defaultExpr)
            return LowerDefault(defaultExpr, targetType);

        var lowered = TryLowerTopLevelConstantUnary(unwrapped, out var constant)
            ? constant
            : LowerExpr(unwrapped, prefix);
        return ApplyConversion(lowered, targetType, prefix, isExplicit: false);
    }

    private bool TryLowerTopLevelConstantUnary(FastExpr expr, out FastLoweredExpr result)
    {
        var unwrapped = UnwrapParens(expr);
        if (unwrapped is FastUnaryExpr { IsPostfix: false, Operator: FastTokenKind.Minus } minus &&
            UnwrapParens(minus.Operand) is FastLiteralExpr lit)
        {
            if (TryLowerNegatedMinLiteral(minus, out result))
                return true;
            if (lit.Kind == FastLiteralKind.Int && lit.SignedValue >= 0)
            {
                result = new FastLoweredExpr((-lit.SignedValue).ToString(CultureInfo.InvariantCulture), FastType.IntType, false, false, false, false, false, minus.Line);
                return true;
            }
            if (lit.Kind == FastLiteralKind.Long && lit.SignedValue >= 0)
            {
                result = new FastLoweredExpr($"{(-lit.SignedValue).ToString(CultureInfo.InvariantCulture)}LL", FastType.LongType, false, false, false, false, false, minus.Line);
                return true;
            }
            if (lit.Kind == FastLiteralKind.Float)
            {
                result = new FastLoweredExpr(FormatFloat(-(float)lit.DoubleValue), FastType.FloatType, false, false, false, false, false, minus.Line);
                return true;
            }
            if (lit.Kind == FastLiteralKind.Double)
            {
                result = new FastLoweredExpr(FormatDouble(-lit.DoubleValue), FastType.DoubleType, false, false, false, false, false, minus.Line);
                return true;
            }
        }
        if (unwrapped is FastUnaryExpr { IsPostfix: false, Operator: FastTokenKind.Plus } plus &&
            UnwrapParens(plus.Operand) is FastLiteralExpr plusLit &&
            plusLit.Kind is FastLiteralKind.Int or FastLiteralKind.Long or FastLiteralKind.Float or FastLiteralKind.Double)
        {
            result = LowerLiteral(plusLit);
            return true;
        }
        result = EmptyExpr;
        return false;
    }

    private FastLoweredExpr LowerExprConverted(
        FastExpr expr,
        FastType targetType,
        List<FastEmittedStmt> prefix)
    {
        var unwrapped = UnwrapParens(expr);
        if (unwrapped is FastDefaultExpr { Type: null } defaultExpr)
            return LowerDefault(defaultExpr, targetType);

        var lowered = LowerExpr(unwrapped, prefix);
        return ApplyConversion(lowered, targetType, prefix, isExplicit: false);
    }

    private FastLoweredExpr LowerLiteral(FastLiteralExpr literal)
    {
        var type = literal.Kind switch
        {
            FastLiteralKind.Bool => FastType.BoolType,
            FastLiteralKind.Int => FastType.IntType,
            FastLiteralKind.UInt => FastType.UIntType,
            FastLiteralKind.Long => FastType.LongType,
            FastLiteralKind.ULong => FastType.ULongType,
            FastLiteralKind.Float => FastType.FloatType,
            FastLiteralKind.Double => FastType.DoubleType,
            FastLiteralKind.Char => FastType.CharType,
            FastLiteralKind.Null => new FastType(FastPrimitiveKind.None),
            _ => FailType()
        };

        if (!TryFormatConstant(literal, type, out var code))
            return FailExpr();

        return new FastLoweredExpr(code, type, false, false, false, false, false, literal.Line);
    }

    private FastLoweredExpr LowerIdent(FastIdentExpr ident)
    {
        if (locals.TryGetValue(ident.Name, out var localType))
        {
            var isConstLocal = constLocals.ContainsKey(ident.Name);
            var isIndirect = isRefParam.Contains(ident.Name) ||
                (isInParam.Contains(ident.Name) && context.Method.Kind != CudaFunctionKind.Global);
            var code = isIndirect ? $"*({ident.Name})" : ident.Name;
            var isReadOnly = localType.IsPointer && (localType.IsReadOnlyPointee || readOnlyLocals.Contains(ident.Name));
            return new FastLoweredExpr(code, localType, isReadOnly, false, !isConstLocal, false, !isConstLocal && !isInParam.Contains(ident.Name), ident.Line);
        }

        if (context.ModulePlan.HasStaticCudaCallsUsing &&
            TryLowerCudaBuiltInProperty(ident.Name, ident.Line, out var cudaBuiltIn))
        {
            return cudaBuiltIn;
        }

        if (TryLowerEnclosingConstField(ident.Name, ident.Line, out var constField))
            return constField;

        return FailExpr();
    }

    private static bool TryLowerCudaBuiltInProperty(string name, int line, out FastLoweredExpr result)
    {
        var type = name switch
        {
            "threadIdx" or "blockIdx" => FastType.CudaUint3Type,
            "blockDim" or "gridDim" => FastType.CudaDim3Type,
            "warpSize" => FastType.IntType,
            _ => null
        };
        if (type is null)
        {
            result = EmptyExpr;
            return false;
        }
        result = new FastLoweredExpr(name, type, false, false, true, false, false, line);
        return true;
    }

    private bool TryLowerEnclosingConstField(string name, int line, out FastLoweredExpr result)
    {
        var enclosingClass = FindEnclosingClass();
        if (enclosingClass is null)
        {
            result = EmptyExpr;
            return false;
        }

        var fields = enclosingClass.Fields;
        foreach (var field in fields)
        {
            if (!field.IsConst || !string.Equals(field.Name, name, StringComparison.Ordinal))
                continue;
            if (field.Initializer is null || !TryResolveType(field.Type, out var fieldType))
                break;
            if (TryFormatConstInitializer(field.Initializer, fieldType, out var code))
            {
                result = new FastLoweredExpr(code, fieldType, false, false, false, false, false, line);
                return true;
            }
        }

        result = EmptyExpr;
        return false;
    }

    private static bool TryFormatConstInitializer(FastExpr initializer, FastType targetType, out string code)
    {
        var expr = UnwrapParens(initializer);
        if (expr is FastLiteralExpr literal)
            return TryFormatConstant(literal, targetType, out code);
        if (expr is FastUnaryExpr { IsPostfix: false, Operator: FastTokenKind.Minus } unary &&
            UnwrapParens(unary.Operand) is FastLiteralExpr negLiteral)
        {
            return TryFormatNegatedConstant(negLiteral, targetType, out code);
        }
        code = string.Empty;
        return false;
    }

    private static bool TryFormatNegatedConstant(FastLiteralExpr literal, FastType targetType, out string code)
    {
        if (targetType.IsPointer)
        {
            code = string.Empty;
            return false;
        }
        if (targetType.Kind == FastPrimitiveKind.Double)
        {
            var val = literal.Kind == FastLiteralKind.Double ? literal.DoubleValue
                : literal.Kind == FastLiteralKind.Float ? literal.FloatValue
                : literal.SignedValue;
            code = FormatDouble(-val);
            return true;
        }
        if (targetType.Kind == FastPrimitiveKind.Float)
        {
            var val = literal.Kind == FastLiteralKind.Float ? literal.FloatValue
                : literal.Kind == FastLiteralKind.Double ? (float)literal.DoubleValue
                : literal.SignedValue;
            code = FormatFloat(-val);
            return true;
        }
        if (targetType.Kind == FastPrimitiveKind.Int)
        {
            code = literal.UnsignedValue == 2147483648UL
                ? "(-2147483647 - 1)"
                : FormatInt32(unchecked(-(int)literal.SignedValue));
            return true;
        }
        if (targetType.Kind == FastPrimitiveKind.Long)
        {
            code = literal.UnsignedValue == 9223372036854775808UL
                ? "(-9223372036854775807LL - 1LL)"
                : FormatInt64(unchecked(-literal.SignedValue));
            return true;
        }
        code = string.Empty;
        return false;
    }

    private FastClassDecl? FindEnclosingClass()
    {
        var targetDecl = context.Method.Declaration;
        var units = context.ModulePlan.Units;
        foreach (var item_u in units)
        {
            foreach (var cls in item_u.Classes)
            {
                foreach (var method in cls.Methods)
                {
                    if (ReferenceEquals(method, targetDecl))
                        return cls;
                }
            }
        }
        return null;
    }

    private FastLoweredExpr LowerDefault(FastDefaultExpr expr, FastType? contextualType)
    {
        FastType targetType;
        if (expr.Type is not null)
        {
            if (!TryResolveType(expr.Type, out targetType))
                return FailExpr();
        }
        else if (contextualType is not null)
        {
            targetType = contextualType;
        }
        else
        {
            return FailExpr();
        }

        var code = FormatDefaultValue(targetType);
        return new FastLoweredExpr(code, targetType, false, false, false, false, false, expr.Line);
    }

    private string FormatDefaultValue(FastType targetType)
    {
        if (targetType.IsPointer)
            return "nullptr";
        if (targetType.IsReadOnlySpan && targetType.ElementType is not null)
        {
            context.UsesArrayViews = true;
            return $"csharp2cuda_readonly_array_view<{FormatType(targetType.ElementType)}>(nullptr, 0, false)";
        }

        return targetType.Kind switch
        {
            FastPrimitiveKind.Bool => "false",
            FastPrimitiveKind.Float => "0.0f",
            FastPrimitiveKind.Double => "0.0",
            FastPrimitiveKind.SByte or FastPrimitiveKind.Byte or
            FastPrimitiveKind.Short or FastPrimitiveKind.UShort or FastPrimitiveKind.Char or
            FastPrimitiveKind.Int or FastPrimitiveKind.UInt or
            FastPrimitiveKind.Long or FastPrimitiveKind.ULong => "0",
            FastPrimitiveKind.Struct or FastPrimitiveKind.CudaUint3 or FastPrimitiveKind.CudaDim3 =>
                $"{FormatType(targetType)}{{}}",
            _ => FailString()
        };
    }

    private FastLoweredExpr LowerSizeof(FastSizeofExpr expr)
    {
        if (!TryResolveType(expr.Type, out var targetType))
            return FailExpr();
        var code = $"((int)sizeof({FormatType(targetType)}))";
        return new FastLoweredExpr(code, FastType.IntType, false, false, false, false, false, expr.Line);
    }

    private FastLoweredExpr LowerObjectCreate(FastObjectCreateExpr create, List<FastEmittedStmt> prefix)
    {
        if (!TryResolveType(create.Type, out var targetType))
            return FailExpr();

        if (create.Arguments.Length == 0 &&
            (targetType.IsStruct || targetType.Kind is FastPrimitiveKind.CudaUint3 or FastPrimitiveKind.CudaDim3))
        {
            return new FastLoweredExpr($"{FormatType(targetType)}{{}}", targetType, false, false, false, false, false, create.Line);
        }

        if (targetType.Kind == FastPrimitiveKind.CudaDim3 && create.Arguments.Length is >= 1 and <= 3)
            return LowerDim3Create(create, prefix);

        return FailExpr();
    }

    private FastLoweredExpr LowerDim3Create(FastObjectCreateExpr create, List<FastEmittedStmt> prefix)
    {
        var slots = new List<FastOperandSlot>(create.Arguments.Length);
        foreach (var item in create.Arguments)
        {
            if (item.RefKind != FastParamRefKind.None)
                return FailExpr();
            PinEarlierOperands(slots, item.Expression, prefix);
            var val = Materialize(LowerExprConverted(item.Expression, FastType.UIntType, prefix), prefix);
            slots.Add(new FastOperandSlot(item.Expression, val));
        }

        var args = new string[slots.Count];
        for (var i = 0; i < slots.Count; i++)
            args[i] = $"((unsigned int)({slots[i].Code}))";
        return new FastLoweredExpr($"dim3({string.Join(", ", args)})", FastType.CudaDim3Type, false, false, false, false, false, create.Line);
    }

    private FastLoweredExpr LowerCast(FastCastExpr cast, List<FastEmittedStmt> prefix)
    {
        if (!TryResolveType(cast.TargetType, out var targetType))
            return FailExpr();
        if (IsOutOfRangeConstantFloatCast(cast.Operand, targetType))
            return FailExpr();

        var operand = LowerExpr(cast.Operand, prefix);
        return ApplyConversion(operand, targetType, prefix, isExplicit: true);
    }

    private FastLoweredExpr ApplyConversion(
        FastLoweredExpr source,
        FastType targetType,
        List<FastEmittedStmt> prefix,
        bool isExplicit)
    {
        if (source.Type.Kind == FastPrimitiveKind.None)
        {
            if (!targetType.IsPointer)
                return FailExpr();
            var nullCast = $"(({FormatType(targetType with { IsReadOnlyPointee = false })})({source.Code}))";
            return new FastLoweredExpr(nullCast, targetType, false, false, false, false, false, source.Line);
        }

        if (IsSameBaseType(source.Type, targetType))
        {
            var effectiveReadOnly = source.IsReadOnlyPointee || source.Type.IsReadOnlyPointee || targetType.IsReadOnlyPointee;
            var effectiveType = targetType.IsPointer && effectiveReadOnly && !targetType.IsReadOnlyPointee
                ? targetType with { IsReadOnlyPointee = true }
                : targetType;
            return source with { Type = effectiveType, IsReadOnlyPointee = effectiveReadOnly };
        }

        if (!TryGetConversionHelper(source.Type, targetType, out var helper))
            return FailExpr();

        var materialized = Materialize(source, prefix);
        var code = helper is not null
            ? $"{helper}({materialized.Code})"
            : $"(({FormatType(targetType)})({materialized.Code}))";
        return new FastLoweredExpr(code, targetType, false, false, false, false, false, source.Line);
    }

    private static bool TryGetConversionHelper(FastType source, FastType target, out string? helper)
    {
        helper = null;
        if (!IsSupportedConversion(source, target))
            return false;

        if (source.IsFloatingPoint && target.IsInteger)
        {
            helper = target.Kind switch
            {
                FastPrimitiveKind.SByte => "csharp2cuda_f64_to_i8",
                FastPrimitiveKind.Byte => "csharp2cuda_f64_to_u8",
                FastPrimitiveKind.Short => "csharp2cuda_f64_to_i16",
                FastPrimitiveKind.UShort or FastPrimitiveKind.Char => "csharp2cuda_f64_to_u16",
                FastPrimitiveKind.Int => "csharp2cuda_f64_to_i32",
                FastPrimitiveKind.UInt => "csharp2cuda_f64_to_u32",
                FastPrimitiveKind.Long => "csharp2cuda_f64_to_i64",
                FastPrimitiveKind.ULong => "csharp2cuda_f64_to_u64",
                _ => null
            };
            return helper is not null;
        }

        if (target.PointerDepth == 0 && source.PointerDepth == 0)
        {
            if (target.Kind == FastPrimitiveKind.SByte && source.Kind != FastPrimitiveKind.SByte)
                helper = "csharp2cuda_i8_from_bits";
            else if (target.Kind == FastPrimitiveKind.Short && source.Kind != FastPrimitiveKind.Short)
                helper = "csharp2cuda_i16_from_bits";
            else if (target.Kind == FastPrimitiveKind.Int &&
                source.Kind is FastPrimitiveKind.UInt or FastPrimitiveKind.Long or FastPrimitiveKind.ULong)
                helper = "csharp2cuda_i32_from_bits";
            else if (target.Kind == FastPrimitiveKind.Long && source.Kind == FastPrimitiveKind.ULong)
                helper = "csharp2cuda_i64_from_bits";
        }
        return true;
    }

    private static bool IsSupportedConversion(FastType source, FastType target) =>
        (source.IsNumeric && target.IsNumeric) ||
        (source.IsPointer && target.IsPointer) ||
        (source.IsPointer && target.PointerDepth == 0 && target.Kind is FastPrimitiveKind.Long or FastPrimitiveKind.ULong) ||
        (target.IsPointer && source.PointerDepth == 0 && source.Kind is FastPrimitiveKind.Long or FastPrimitiveKind.ULong);

    private bool IsOutOfRangeConstantFloatCast(FastExpr expr, FastType targetType)
    {
        if (!targetType.IsInteger)
            return false;
        var unwrapped = UnwrapParens(expr);
        var negated = false;
        if (unwrapped is FastUnaryExpr { IsPostfix: false, Operator: FastTokenKind.Minus } neg)
        {
            negated = true;
            unwrapped = UnwrapParens(neg.Operand);
        }
        if (unwrapped is FastIdentExpr ident && constLocals.ContainsKey(ident.Name))
            return true;
        if (unwrapped is FastMemberExpr { IsArrow: false } member && TryLowerStaticMember(member, out var staticConst) && staticConst.Type.IsFloatingPoint)
            return true;
        if (unwrapped is not FastLiteralExpr { Kind: FastLiteralKind.Float or FastLiteralKind.Double } lit)
            return false;
        var value = lit.Kind == FastLiteralKind.Float ? lit.FloatValue : lit.DoubleValue;
        if (negated)
            value = -value;
        return IsDoubleOutOfIntegralRange(value, targetType.Kind);
    }

    private static bool IsDoubleOutOfIntegralRange(double value, FastPrimitiveKind targetKind)
    {
        if (!double.IsFinite(value))
            return true;
        var truncated = Math.Truncate(value);
        return targetKind switch
        {
            FastPrimitiveKind.SByte => truncated is < sbyte.MinValue or > sbyte.MaxValue,
            FastPrimitiveKind.Byte => truncated is < byte.MinValue or > byte.MaxValue,
            FastPrimitiveKind.Short => truncated is < short.MinValue or > short.MaxValue,
            FastPrimitiveKind.UShort or FastPrimitiveKind.Char => truncated is < ushort.MinValue or > ushort.MaxValue,
            FastPrimitiveKind.Int => truncated is < int.MinValue or > int.MaxValue,
            FastPrimitiveKind.UInt => truncated is < uint.MinValue or > uint.MaxValue,
            FastPrimitiveKind.Long => truncated is < -9223372036854775808.0 or >= 9223372036854775808.0,
            FastPrimitiveKind.ULong => truncated is < 0.0 or >= 18446744073709551616.0,
            _ => true
        };
    }

    private static bool IsSameBaseType(FastType left, FastType right) =>
        left.Kind == right.Kind &&
        left.PointerDepth == right.PointerDepth &&
        string.Equals(left.StructName, right.StructName, StringComparison.Ordinal) &&
        ((left.ElementType is null && right.ElementType is null) ||
         (left.ElementType is not null && right.ElementType is not null && IsSameBaseType(left.ElementType, right.ElementType)));

    private FastLoweredExpr LowerUnary(FastUnaryExpr unary, List<FastEmittedStmt> prefix)
    {
        if (unary.Operator is FastTokenKind.PlusPlus or FastTokenKind.MinusMinus)
            return LowerIncrement(unary, prefix);
        if (unary.IsPostfix)
            return FailExpr();
        if (unary.Operator == FastTokenKind.Star)
            return LowerIndirection(unary, prefix);
        if (unary.Operator == FastTokenKind.Amp)
            return LowerAddressOf(unary, prefix);
        if (unary.Operator == FastTokenKind.Minus && TryLowerNegatedMinLiteral(unary, out var minLit))
            return minLit;

        var operand = Materialize(LowerExpr(unary.Operand, prefix), prefix);
        return LowerUnaryArithmeticOrLogical(unary.Operator, operand, unary.Line, prefix);
    }

    private static bool TryLowerNegatedMinLiteral(FastUnaryExpr unary, out FastLoweredExpr result)
    {
        if (UnwrapParens(unary.Operand) is FastLiteralExpr lit)
        {
            if (lit.Kind is FastLiteralKind.UInt or FastLiteralKind.Long && lit.UnsignedValue == 2147483648UL)
            {
                result = new FastLoweredExpr("(-2147483647 - 1)", FastType.IntType, false, false, false, false, false, unary.Line);
                return true;
            }
            if (lit.Kind == FastLiteralKind.ULong && lit.UnsignedValue == 9223372036854775808UL)
            {
                result = new FastLoweredExpr("(-9223372036854775807LL - 1LL)", FastType.LongType, false, false, false, false, false, unary.Line);
                return true;
            }
        }
        result = EmptyExpr;
        return false;
    }

    private FastLoweredExpr LowerUnaryArithmeticOrLogical(
        FastTokenKind op,
        FastLoweredExpr operand,
        int line,
        List<FastEmittedStmt> prefix)
    {
        if (op == FastTokenKind.Bang)
        {
            if (operand.Type.PointerDepth != 0 || operand.Type.Kind != FastPrimitiveKind.Bool)
                return FailExpr();
            return new FastLoweredExpr($"(!({operand.Code}))", FastType.BoolType, false, false, false, false, false, line);
        }

        var promotedType = ResolveUnaryPromotedType(op, operand.Type);
        if (promotedType is null)
            return FailExpr();

        if (!IsSameBaseType(operand.Type, promotedType))
            operand = ApplyConversion(operand, promotedType, prefix, isExplicit: false);

        var helper = GetUnaryHelper(promotedType.Kind, op);
        var code = helper is not null
            ? $"{helper}({operand.Code})"
            : $"({GetUnaryOpText(op)}({operand.Code}))";
        return new FastLoweredExpr(code, promotedType, false, false, false, false, false, line);
    }

    private static FastType? ResolveUnaryPromotedType(FastTokenKind op, FastType operandType)
    {
        if (!operandType.IsNumeric)
            return null;
        if (op == FastTokenKind.Tilde && operandType.IsFloatingPoint)
            return null;
        if (op == FastTokenKind.Minus && operandType.Kind == FastPrimitiveKind.ULong)
            return null;
        if (op == FastTokenKind.Minus && operandType.Kind == FastPrimitiveKind.UInt)
            return FastType.LongType;
        if (operandType.Kind is FastPrimitiveKind.SByte or FastPrimitiveKind.Byte or
            FastPrimitiveKind.Short or FastPrimitiveKind.UShort or FastPrimitiveKind.Char)
        {
            return FastType.IntType;
        }
        return operandType;
    }

    private static string? GetUnaryHelper(FastPrimitiveKind kind, FastTokenKind op) => (op, kind) switch
    {
        (FastTokenKind.Minus, FastPrimitiveKind.Int) => "csharp2cuda_i32_neg",
        (FastTokenKind.Minus, FastPrimitiveKind.Long) => "csharp2cuda_i64_neg",
        (FastTokenKind.Tilde, FastPrimitiveKind.Int) => "csharp2cuda_i32_not",
        (FastTokenKind.Tilde, FastPrimitiveKind.Long) => "csharp2cuda_i64_not",
        _ => null
    };

    private static string GetUnaryOpText(FastTokenKind op) => op switch
    {
        FastTokenKind.Plus => "+",
        FastTokenKind.Minus => "-",
        FastTokenKind.Bang => "!",
        FastTokenKind.Tilde => "~",
        _ => string.Empty
    };

    private FastLoweredExpr LowerIncrement(FastUnaryExpr unary, List<FastEmittedStmt> prefix)
    {
        var place = LowerPlace(unary.Operand, prefix);
        if (place.IsConst)
            return FailExpr();

        var target = MaterializeTarget(place, prefix);
        var isIncrement = unary.Operator == FastTokenKind.PlusPlus;
        var helper = GetIncrementHelper(place.Type, isIncrement, unary.IsPostfix);
        if (helper is null && !IsRawIncrementType(place.Type))
            return FailExpr();

        var opText = isIncrement ? "++" : "--";
        var code = helper is not null
            ? $"{helper}({target})"
            : unary.IsPostfix ? $"({target}){opText}" : $"{opText}({target})";
        return new FastLoweredExpr(
            code,
            place.Type,
            place.HoldsReadOnlyPointer,
            true,
            true,
            true,
            false,
            unary.Line);
    }

    private static string? GetIncrementHelper(FastType type, bool isIncrement, bool isPostfix)
    {
        if (type.IsPointer)
        {
            return (isIncrement, isPostfix) switch
            {
                (true, true) => "csharp2cuda_pointer_post_increment",
                (true, false) => "csharp2cuda_pointer_pre_increment",
                (false, true) => "csharp2cuda_pointer_post_decrement",
                (false, false) => "csharp2cuda_pointer_pre_decrement"
            };
        }

        return (type.Kind, isIncrement, isPostfix) switch
        {
            (FastPrimitiveKind.SByte, true, true) => "csharp2cuda_i8_post_increment",
            (FastPrimitiveKind.SByte, true, false) => "csharp2cuda_i8_pre_increment",
            (FastPrimitiveKind.SByte, false, true) => "csharp2cuda_i8_post_decrement",
            (FastPrimitiveKind.SByte, false, false) => "csharp2cuda_i8_pre_decrement",
            (FastPrimitiveKind.Short, true, true) => "csharp2cuda_i16_post_increment",
            (FastPrimitiveKind.Short, true, false) => "csharp2cuda_i16_pre_increment",
            (FastPrimitiveKind.Short, false, true) => "csharp2cuda_i16_post_decrement",
            (FastPrimitiveKind.Short, false, false) => "csharp2cuda_i16_pre_decrement",
            (FastPrimitiveKind.Int, true, true) => "csharp2cuda_i32_post_increment",
            (FastPrimitiveKind.Int, true, false) => "csharp2cuda_i32_pre_increment",
            (FastPrimitiveKind.Int, false, true) => "csharp2cuda_i32_post_decrement",
            (FastPrimitiveKind.Int, false, false) => "csharp2cuda_i32_pre_decrement",
            (FastPrimitiveKind.Long, true, true) => "csharp2cuda_i64_post_increment",
            (FastPrimitiveKind.Long, true, false) => "csharp2cuda_i64_pre_increment",
            (FastPrimitiveKind.Long, false, true) => "csharp2cuda_i64_post_decrement",
            (FastPrimitiveKind.Long, false, false) => "csharp2cuda_i64_pre_decrement",
            _ => null
        };
    }

    private static bool IsRawIncrementType(FastType type) =>
        type.PointerDepth == 0 &&
        type.Kind is FastPrimitiveKind.Byte or FastPrimitiveKind.UShort or FastPrimitiveKind.Char or
            FastPrimitiveKind.UInt or FastPrimitiveKind.ULong or
            FastPrimitiveKind.Float or FastPrimitiveKind.Double;

    private FastLoweredExpr LowerIndirection(FastUnaryExpr unary, List<FastEmittedStmt> prefix)
    {
        var pointer = Materialize(LowerExpr(unary.Operand, prefix), prefix);
        if (!pointer.Type.IsPointer)
            return FailExpr();

        var elementType = pointer.Type.Dereference();
        return new FastLoweredExpr(
            $"*({pointer.Code})",
            elementType,
            elementType.IsPointer && pointer.IsReadOnlyPointee,
            false,
            true,
            false,
            true,
            unary.Line);
    }

    private FastLoweredExpr LowerAddressOf(FastUnaryExpr unary, List<FastEmittedStmt> prefix)
    {
        var place = LowerPlace(unary.Operand, prefix);
        var ptrType = place.Type.MakePointer(place.IsConst);
        return new FastLoweredExpr(
            place.AddressCode,
            ptrType,
            place.IsConst,
            false,
            true,
            false,
            false,
            unary.Line);
    }

    private FastLoweredExpr LowerBinary(FastBinaryExpr binary, List<FastEmittedStmt> prefix)
    {
        if (binary.Operator is FastTokenKind.AmpAmp or FastTokenKind.PipePipe)
            return LowerShortCircuit(binary, prefix);
        if (binary.Operator is FastTokenKind.Shl or FastTokenKind.Shr or FastTokenKind.UShr)
            return LowerShiftBinary(binary, prefix);

        var left = Materialize(LowerExpr(binary.Left, prefix), prefix);
        if (ShouldPinLeft(binary.Left, left, binary.Right))
            left = PinValue(left, prefix);
        var right = Materialize(LowerExpr(binary.Right, prefix), prefix);

        if (left.Type.IsPointer || right.Type.IsPointer ||
            left.Type.Kind == FastPrimitiveKind.None || right.Type.Kind == FastPrimitiveKind.None)
        {
            return LowerPointerBinary(binary, left, right, prefix);
        }

        return LowerNumericOrBoolBinary(binary, left, right, prefix);
    }

    private FastLoweredExpr LowerShortCircuit(FastBinaryExpr binary, List<FastEmittedStmt> prefix)
    {
        var left = Materialize(LowerExpr(binary.Left, prefix), prefix);
        if (left.Type.PointerDepth != 0 || left.Type.Kind != FastPrimitiveKind.Bool)
            return FailExpr();

        var resultName = context.NextTempName();
        prefix.Add(new FastEmittedStmt($"bool {resultName};", binary.Line));

        List<FastEmittedStmt> rightStmts = [];
        var right = LowerExpr(binary.Right, rightStmts);
        if (right.Type.PointerDepth != 0 || right.Type.Kind != FastPrimitiveKind.Bool)
            return FailExpr();
        rightStmts.Add(new FastEmittedStmt($"{resultName} = {right.Code};", binary.Line));

        var isAnd = binary.Operator == FastTokenKind.AmpAmp;
        var condCode = isAnd ? left.Code : $"!({left.Code})";
        List<FastEmittedStmt> fallbackStmts = [new FastEmittedStmt($"{resultName} = {(isAnd ? "false" : "true")};", binary.Line)];
        EmitIfElseBlock(condCode, rightStmts, fallbackStmts, binary.Line, prefix);

        return new FastLoweredExpr(resultName, FastType.BoolType, false, false, false, false, false, binary.Line);
    }

    private FastLoweredExpr LowerShiftBinary(FastBinaryExpr binary, List<FastEmittedStmt> prefix)
    {
        var left = Materialize(LowerExpr(binary.Left, prefix), prefix);
        if (!left.Type.IsInteger)
            return FailExpr();

        var promotedLeftType = PromoteNarrowToInt(left.Type);
        if (!IsSameBaseType(left.Type, promotedLeftType))
            left = ApplyConversion(left, promotedLeftType, prefix, isExplicit: false);
        if (ShouldPinLeft(binary.Left, left, binary.Right))
            left = PinValue(left, prefix);

        var right = Materialize(LowerExprConverted(binary.Right, FastType.IntType, prefix), prefix);
        var helper = GetBinaryHelper(promotedLeftType.Kind, binary.Operator);
        if (helper is null)
            return FailExpr();

        return new FastLoweredExpr(
            $"{helper}({left.Code}, {right.Code})",
            promotedLeftType,
            false,
            false,
            false,
            false,
            false,
            binary.Line);
    }

    private FastLoweredExpr LowerPointerBinary(
        FastBinaryExpr binary,
        FastLoweredExpr left,
        FastLoweredExpr right,
        List<FastEmittedStmt> prefix)
    {
        if (IsComparisonOperator(binary.Operator))
            return LowerPointerComparison(binary.Operator, left, right, binary.Line);

        if (binary.Operator == FastTokenKind.Plus && left.Type.IsPointer && right.Type.IsInteger)
        {
            var offset = PromotePointerOffset(right, prefix);
            return CreatePointerExpr($"csharp2cuda_pointer_add({left.Code}, {offset.Code})", left, binary.Line);
        }
        if (binary.Operator == FastTokenKind.Plus && left.Type.IsInteger && right.Type.IsPointer)
        {
            var offset = PromotePointerOffset(left, prefix);
            return CreatePointerExpr($"csharp2cuda_pointer_add_reverse({offset.Code}, {right.Code})", right, binary.Line);
        }
        if (binary.Operator == FastTokenKind.Minus && left.Type.IsPointer && right.Type.IsInteger)
        {
            var offset = PromotePointerOffset(right, prefix);
            return CreatePointerExpr($"csharp2cuda_pointer_sub({left.Code}, {offset.Code})", left, binary.Line);
        }
        return FailExpr();
    }

    private static FastLoweredExpr CreatePointerExpr(string code, FastLoweredExpr ptrSource, int line) =>
        new(code, ptrSource.Type, ptrSource.IsReadOnlyPointee, false, false, false, false, line);

    private FastLoweredExpr LowerPointerComparison(
        FastTokenKind op,
        FastLoweredExpr left,
        FastLoweredExpr right,
        int line)
    {
        var isEquality = op is FastTokenKind.EqEq or FastTokenKind.BangEq;
        if (!isEquality && (!left.Type.IsPointer || !right.Type.IsPointer))
            return FailExpr();
        if (isEquality && !(left.Type.IsPointer || left.Type.Kind == FastPrimitiveKind.None))
            return FailExpr();
        if (isEquality && !(right.Type.IsPointer || right.Type.Kind == FastPrimitiveKind.None))
            return FailExpr();

        var leftCode = FormatVoidPointerOperand(left);
        var rightCode = FormatVoidPointerOperand(right);
        return new FastLoweredExpr(
            $"(({leftCode}) {GetBinaryOpText(op)} ({rightCode}))",
            FastType.BoolType,
            false,
            false,
            false,
            false,
            false,
            line);
    }

    private static string FormatVoidPointerOperand(FastLoweredExpr operand) =>
        operand.Type.Kind == FastPrimitiveKind.Void && operand.Type.PointerDepth == 1
            ? operand.Code
            : $"((void*)({operand.Code}))";

    private FastLoweredExpr PromotePointerOffset(FastLoweredExpr offset, List<FastEmittedStmt> prefix)
    {
        var promoted = PromoteNarrowToInt(offset.Type);
        return IsSameBaseType(offset.Type, promoted)
            ? offset
            : ApplyConversion(offset, promoted, prefix, isExplicit: false);
    }

    private FastLoweredExpr LowerNumericOrBoolBinary(
        FastBinaryExpr binary,
        FastLoweredExpr left,
        FastLoweredExpr right,
        List<FastEmittedStmt> prefix)
    {
        if (left.Type.Kind == FastPrimitiveKind.Bool && right.Type.Kind == FastPrimitiveKind.Bool)
            return LowerBoolBinary(binary.Operator, left, right, binary.Line);

        var commonType = ResolveBinaryNumericPromotion(left.Type, binary.Left, right.Type, binary.Right);
        if (commonType is null)
            return FailExpr();

        if (!IsSameBaseType(left.Type, commonType))
            left = ApplyConversion(left, commonType, prefix, isExplicit: false);
        if (!IsSameBaseType(right.Type, commonType))
            right = ApplyConversion(right, commonType, prefix, isExplicit: false);

        if (IsComparisonOperator(binary.Operator))
            return new FastLoweredExpr($"(({left.Code}) {GetBinaryOpText(binary.Operator)} ({right.Code}))", FastType.BoolType, false, false, false, false, false, binary.Line);

        var helper = GetBinaryHelper(commonType.Kind, binary.Operator);
        if (helper is null && !IsRawBinaryArithmetic(commonType.Kind, binary.Operator))
            return FailExpr();

        var code = helper is not null
            ? $"{helper}({left.Code}, {right.Code})"
            : $"(({left.Code}) {GetBinaryOpText(binary.Operator)} ({right.Code}))";
        var hasTrap = binary.Operator is FastTokenKind.Slash or FastTokenKind.Percent;
        return new FastLoweredExpr(code, commonType, false, hasTrap, false, false, false, binary.Line);
    }

    private FastLoweredExpr LowerBoolBinary(FastTokenKind op, FastLoweredExpr left, FastLoweredExpr right, int line)
    {
        if (op is not (FastTokenKind.EqEq or FastTokenKind.BangEq or
            FastTokenKind.Amp or FastTokenKind.Pipe or FastTokenKind.Caret))
        {
            return FailExpr();
        }
        return new FastLoweredExpr($"(({left.Code}) {GetBinaryOpText(op)} ({right.Code}))", FastType.BoolType, false, false, false, false, false, line);
    }

    private static FastType? ResolveBinaryNumericPromotion(
        FastType left,
        FastExpr leftExpr,
        FastType right,
        FastExpr rightExpr)
    {
        if (!left.IsNumeric || !right.IsNumeric)
            return null;
        if (left.Kind == FastPrimitiveKind.Double || right.Kind == FastPrimitiveKind.Double)
            return FastType.DoubleType;
        if (left.Kind == FastPrimitiveKind.Float || right.Kind == FastPrimitiveKind.Float)
            return FastType.FloatType;
        if (left.Kind == FastPrimitiveKind.ULong || right.Kind == FastPrimitiveKind.ULong)
        {
            if (left.IsSignedInteger && !IsNonNegativeIntLiteral(leftExpr))
                return null;
            if (right.IsSignedInteger && !IsNonNegativeIntLiteral(rightExpr))
                return null;
            return FastType.ULongType;
        }
        if (left.Kind == FastPrimitiveKind.Long || right.Kind == FastPrimitiveKind.Long)
            return FastType.LongType;
        if (left.Kind == FastPrimitiveKind.UInt || right.Kind == FastPrimitiveKind.UInt)
        {
            if (left.IsSignedInteger)
                return IsNonNegativeIntLiteral(leftExpr) ? FastType.UIntType : FastType.LongType;
            if (right.IsSignedInteger)
                return IsNonNegativeIntLiteral(rightExpr) ? FastType.UIntType : FastType.LongType;
            return FastType.UIntType;
        }
        return FastType.IntType;
    }

    private static bool IsNonNegativeIntLiteral(FastExpr expr) =>
        UnwrapParens(expr) is FastLiteralExpr { Kind: FastLiteralKind.Int or FastLiteralKind.Long, SignedValue: >= 0 };

    private static FastType PromoteNarrowToInt(FastType type) =>
        type.PointerDepth == 0 &&
        type.Kind is FastPrimitiveKind.SByte or FastPrimitiveKind.Byte or
            FastPrimitiveKind.Short or FastPrimitiveKind.UShort or FastPrimitiveKind.Char
            ? FastType.IntType
            : type;

    private static bool IsComparisonOperator(FastTokenKind op) => op is
        FastTokenKind.EqEq or FastTokenKind.BangEq or
        FastTokenKind.Lt or FastTokenKind.LtEq or
        FastTokenKind.Gt or FastTokenKind.GtEq;

    private static bool IsRawBinaryArithmetic(FastPrimitiveKind kind, FastTokenKind op) =>
        kind is FastPrimitiveKind.UInt or FastPrimitiveKind.ULong &&
        op is FastTokenKind.Plus or FastTokenKind.Minus or FastTokenKind.Star or
            FastTokenKind.Amp or FastTokenKind.Pipe or FastTokenKind.Caret;

    private static string? GetBinaryHelper(FastPrimitiveKind kind, FastTokenKind op) => kind switch
    {
        FastPrimitiveKind.Int => GetInt32BinaryHelper(op),
        FastPrimitiveKind.Long => GetInt64BinaryHelper(op),
        FastPrimitiveKind.UInt => GetUInt32BinaryHelper(op),
        FastPrimitiveKind.ULong => GetUInt64BinaryHelper(op),
        FastPrimitiveKind.Float => GetFloatBinaryHelper(op),
        FastPrimitiveKind.Double => GetDoubleBinaryHelper(op),
        _ => null
    };

    private static string? GetInt32BinaryHelper(FastTokenKind op) => op switch
    {
        FastTokenKind.Plus => "csharp2cuda_i32_add",
        FastTokenKind.Minus => "csharp2cuda_i32_sub",
        FastTokenKind.Star => "csharp2cuda_i32_mul",
        FastTokenKind.Slash => "csharp2cuda_i32_div",
        FastTokenKind.Percent => "csharp2cuda_i32_rem",
        FastTokenKind.Amp => "csharp2cuda_i32_and",
        FastTokenKind.Pipe => "csharp2cuda_i32_or",
        FastTokenKind.Caret => "csharp2cuda_i32_xor",
        FastTokenKind.Shl => "csharp2cuda_i32_shl",
        FastTokenKind.Shr => "csharp2cuda_i32_shr",
        FastTokenKind.UShr => "csharp2cuda_i32_ushr",
        _ => null
    };

    private static string? GetInt64BinaryHelper(FastTokenKind op) => op switch
    {
        FastTokenKind.Plus => "csharp2cuda_i64_add",
        FastTokenKind.Minus => "csharp2cuda_i64_sub",
        FastTokenKind.Star => "csharp2cuda_i64_mul",
        FastTokenKind.Slash => "csharp2cuda_i64_div",
        FastTokenKind.Percent => "csharp2cuda_i64_rem",
        FastTokenKind.Amp => "csharp2cuda_i64_and",
        FastTokenKind.Pipe => "csharp2cuda_i64_or",
        FastTokenKind.Caret => "csharp2cuda_i64_xor",
        FastTokenKind.Shl => "csharp2cuda_i64_shl",
        FastTokenKind.Shr => "csharp2cuda_i64_shr",
        FastTokenKind.UShr => "csharp2cuda_i64_ushr",
        _ => null
    };

    private static string? GetUInt32BinaryHelper(FastTokenKind op) => op switch
    {
        FastTokenKind.Slash => "csharp2cuda_u32_div",
        FastTokenKind.Percent => "csharp2cuda_u32_rem",
        FastTokenKind.Shl => "csharp2cuda_u32_shl",
        FastTokenKind.Shr or FastTokenKind.UShr => "csharp2cuda_u32_shr",
        _ => null
    };

    private static string? GetUInt64BinaryHelper(FastTokenKind op) => op switch
    {
        FastTokenKind.Slash => "csharp2cuda_u64_div",
        FastTokenKind.Percent => "csharp2cuda_u64_rem",
        FastTokenKind.Shl => "csharp2cuda_u64_shl",
        FastTokenKind.Shr or FastTokenKind.UShr => "csharp2cuda_u64_shr",
        _ => null
    };

    private static string? GetFloatBinaryHelper(FastTokenKind op) => op switch
    {
        FastTokenKind.Plus => "__fadd_rn",
        FastTokenKind.Minus => "__fsub_rn",
        FastTokenKind.Star => "__fmul_rn",
        FastTokenKind.Slash => "__fdiv_rn",
        FastTokenKind.Percent => "fmodf",
        _ => null
    };

    private static string? GetDoubleBinaryHelper(FastTokenKind op) => op switch
    {
        FastTokenKind.Plus => "__dadd_rn",
        FastTokenKind.Minus => "__dsub_rn",
        FastTokenKind.Star => "__dmul_rn",
        FastTokenKind.Slash => "__ddiv_rn",
        FastTokenKind.Percent => "fmod",
        _ => null
    };

    private static string GetBinaryOpText(FastTokenKind op) => op switch
    {
        FastTokenKind.Plus => "+",
        FastTokenKind.Minus => "-",
        FastTokenKind.Star => "*",
        FastTokenKind.Slash => "/",
        FastTokenKind.Percent => "%",
        FastTokenKind.Shl => "<<",
        FastTokenKind.Shr or FastTokenKind.UShr => ">>",
        FastTokenKind.Amp => "&",
        FastTokenKind.Pipe => "|",
        FastTokenKind.Caret => "^",
        FastTokenKind.EqEq => "==",
        FastTokenKind.BangEq => "!=",
        FastTokenKind.Lt => "<",
        FastTokenKind.LtEq => "<=",
        FastTokenKind.Gt => ">",
        FastTokenKind.GtEq => ">=",
        _ => string.Empty
    };

    private FastLoweredExpr LowerAssign(FastAssignExpr assign, List<FastEmittedStmt> prefix) =>
        assign.Operator == FastTokenKind.Assign
            ? LowerSimpleAssign(assign, prefix)
            : LowerCompoundAssign(assign, prefix);

    private FastLoweredExpr LowerSimpleAssign(FastAssignExpr assign, List<FastEmittedStmt> prefix)
    {
        if (UnwrapParens(assign.Target) is FastIdentExpr { Name: "_" } && !locals.ContainsKey("_"))
            return LowerExpr(assign.Value, prefix);

        var place = LowerPlace(assign.Target, prefix);
        if (place.IsConst)
            return FailExpr();

        var target = MaterializeTarget(place, prefix);
        var value = Materialize(LowerExprConverted(assign.Value, place.Type, prefix), prefix);
        if (place.Type.IsPointer && value.IsReadOnlyPointee && !place.HoldsReadOnlyPointer)
            return FailExpr();

        return new FastLoweredExpr(
            $"({target} = {value.Code})",
            place.Type,
            place.HoldsReadOnlyPointer,
            true,
            false,
            true,
            false,
            assign.Line);
    }

    private FastLoweredExpr LowerCompoundAssign(FastAssignExpr assign, List<FastEmittedStmt> prefix)
    {
        var binaryOp = MapCompoundOperator(assign.Operator);
        if (binaryOp == FastTokenKind.Eof)
            return FailExpr();

        var place = LowerPlace(assign.Target, prefix);
        if (place.IsConst)
            return FailExpr();

        var target = MaterializeTarget(place, prefix);
        var current = DeclareTemp(place.Type, place.HoldsReadOnlyPointer, target, assign.Target.Line, prefix);
        var value = LowerCompoundRhs(assign.Value, place.Type, binaryOp, prefix);

        if (!TryPlanCompoundHelper(place.Type, binaryOp, value.Type, out var helper))
            return FailExpr();

        var resultCode = helper is not null
            ? $"{helper}({current.Code}, {value.Code})"
            : $"(({current.Code}) {GetBinaryOpText(binaryOp)} ({value.Code}))";
        resultCode = ApplyCompoundResultConversion(resultCode, place.Type);

        return new FastLoweredExpr(
            $"({target} = {resultCode})",
            place.Type,
            place.HoldsReadOnlyPointer,
            true,
            true,
            true,
            false,
            assign.Line);
    }

    private FastLoweredExpr LowerCompoundRhs(
        FastExpr rhsExpr,
        FastType targetType,
        FastTokenKind binaryOp,
        List<FastEmittedStmt> prefix)
    {
        if (targetType.IsPointer)
        {
            var raw = Materialize(LowerExpr(rhsExpr, prefix), prefix);
            return raw.Type.IsInteger ? PromotePointerOffset(raw, prefix) : FailExpr();
        }
        if (binaryOp is FastTokenKind.Shl or FastTokenKind.Shr or FastTokenKind.UShr)
            return Materialize(LowerExprConverted(rhsExpr, FastType.IntType, prefix), prefix);
        if (IsNarrowInteger(targetType))
        {
            var raw = LowerExpr(rhsExpr, prefix);
            if (raw.Type.PointerDepth != 0 ||
                raw.Type.Kind is not (FastPrimitiveKind.SByte or FastPrimitiveKind.Byte or
                    FastPrimitiveKind.Short or FastPrimitiveKind.UShort or FastPrimitiveKind.Char or FastPrimitiveKind.Int))
            {
                return FailExpr();
            }
            return Materialize(ApplyConversion(raw, FastType.IntType, prefix, isExplicit: false), prefix);
        }
        return Materialize(LowerExprConverted(rhsExpr, targetType, prefix), prefix);
    }

    private static FastTokenKind MapCompoundOperator(FastTokenKind op) => op switch
    {
        FastTokenKind.PlusAssign => FastTokenKind.Plus,
        FastTokenKind.MinusAssign => FastTokenKind.Minus,
        FastTokenKind.StarAssign => FastTokenKind.Star,
        FastTokenKind.SlashAssign => FastTokenKind.Slash,
        FastTokenKind.PercentAssign => FastTokenKind.Percent,
        FastTokenKind.AmpAssign => FastTokenKind.Amp,
        FastTokenKind.PipeAssign => FastTokenKind.Pipe,
        FastTokenKind.CaretAssign => FastTokenKind.Caret,
        FastTokenKind.ShlAssign => FastTokenKind.Shl,
        FastTokenKind.ShrAssign => FastTokenKind.Shr,
        FastTokenKind.UShrAssign => FastTokenKind.UShr,
        _ => FastTokenKind.Eof
    };

    private static bool TryPlanCompoundHelper(
        FastType targetType,
        FastTokenKind binaryOp,
        FastType rhsType,
        out string? helper)
    {
        helper = null;
        if (targetType.IsPointer)
        {
            helper = binaryOp switch
            {
                FastTokenKind.Plus => "csharp2cuda_pointer_add",
                FastTokenKind.Minus => "csharp2cuda_pointer_sub",
                _ => null
            };
            return helper is not null && rhsType.IsInteger;
        }
        if (targetType.Kind == FastPrimitiveKind.Bool)
            return binaryOp is FastTokenKind.Amp or FastTokenKind.Pipe or FastTokenKind.Caret;
        if (IsNarrowInteger(targetType))
        {
            helper = GetInt32BinaryHelper(binaryOp);
            return helper is not null;
        }

        helper = GetBinaryHelper(targetType.Kind, binaryOp);
        return helper is not null || IsRawBinaryArithmetic(targetType.Kind, binaryOp);
    }

    private static string ApplyCompoundResultConversion(string code, FastType targetType) =>
        targetType.PointerDepth != 0
            ? code
            : targetType.Kind switch
            {
                FastPrimitiveKind.SByte => $"csharp2cuda_i8_from_bits({code})",
                FastPrimitiveKind.Short => $"csharp2cuda_i16_from_bits({code})",
                FastPrimitiveKind.Byte => $"((unsigned char)({code}))",
                FastPrimitiveKind.UShort or FastPrimitiveKind.Char => $"((unsigned short)({code}))",
                _ => code
            };

    private static bool IsNarrowInteger(FastType type) =>
        type.PointerDepth == 0 &&
        type.Kind is FastPrimitiveKind.SByte or FastPrimitiveKind.Byte or
            FastPrimitiveKind.Short or FastPrimitiveKind.UShort or FastPrimitiveKind.Char;

    private FastLoweredExpr LowerTernary(FastTernaryExpr ternary, List<FastEmittedStmt> prefix)
    {
        var condition = Materialize(LowerExpr(ternary.Condition, prefix), prefix);
        if (condition.Type.PointerDepth != 0 || condition.Type.Kind != FastPrimitiveKind.Bool)
            return FailExpr();

        var resultName = context.NextTempName();
        List<FastEmittedStmt> trueStmts = [];
        var whenTrue = LowerExpr(ternary.WhenTrue, trueStmts);
        List<FastEmittedStmt> falseStmts = [];
        var whenFalse = LowerExpr(ternary.WhenFalse, falseStmts);

        var resultType = ResolveTernaryType(whenTrue, ternary.WhenTrue, whenFalse, ternary.WhenFalse);
        if (resultType is null)
            return FailExpr();

        whenTrue = ApplyConversion(whenTrue, resultType, trueStmts, isExplicit: false);
        whenFalse = ApplyConversion(whenFalse, resultType, falseStmts, isExplicit: false);

        var isReadOnlyPtr = resultType.IsPointer && (whenTrue.IsReadOnlyPointee || whenFalse.IsReadOnlyPointee);
        var declType = isReadOnlyPtr ? resultType with { IsReadOnlyPointee = true } : resultType;
        prefix.Add(new FastEmittedStmt($"{FormatType(declType)} {resultName};", ternary.Line));

        trueStmts.Add(new FastEmittedStmt($"{resultName} = {whenTrue.Code};", ternary.Line));
        falseStmts.Add(new FastEmittedStmt($"{resultName} = {whenFalse.Code};", ternary.Line));
        EmitIfElseBlock(condition.Code, trueStmts, falseStmts, ternary.Line, prefix);

        return new FastLoweredExpr(resultName, declType, isReadOnlyPtr, false, false, false, false, ternary.Line);
    }

    private static FastType? ResolveTernaryType(
        FastLoweredExpr whenTrue,
        FastExpr trueExpr,
        FastLoweredExpr whenFalse,
        FastExpr falseExpr)
    {
        if (IsSameBaseType(whenTrue.Type, whenFalse.Type))
            return whenTrue.Type;
        if (whenTrue.Type.Kind == FastPrimitiveKind.None && whenFalse.Type.IsPointer)
            return whenFalse.Type;
        if (whenFalse.Type.Kind == FastPrimitiveKind.None && whenTrue.Type.IsPointer)
            return whenTrue.Type;
        if (!whenTrue.Type.IsNumeric || !whenFalse.Type.IsNumeric)
            return null;
        if (CanImplicitlyConvertNumeric(whenTrue.Type, trueExpr, whenFalse.Type))
            return whenFalse.Type;
        if (CanImplicitlyConvertNumeric(whenFalse.Type, falseExpr, whenTrue.Type))
            return whenTrue.Type;
        return null;
    }

    private static bool CanImplicitlyConvertNumeric(FastType source, FastExpr sourceExpr, FastType target)
    {
        if (source.Kind == target.Kind)
            return true;
        if (target.Kind == FastPrimitiveKind.Double)
            return true;
        if (target.Kind == FastPrimitiveKind.Float)
            return source.Kind != FastPrimitiveKind.Double;
        if (source.Kind == FastPrimitiveKind.Int && IsConstantFittingTarget(sourceExpr, target.Kind))
            return true;

        return (source.Kind, target.Kind) switch
        {
            (FastPrimitiveKind.SByte, FastPrimitiveKind.Short or FastPrimitiveKind.Int or FastPrimitiveKind.Long) => true,
            (FastPrimitiveKind.Byte, FastPrimitiveKind.Short or FastPrimitiveKind.UShort or FastPrimitiveKind.Int or FastPrimitiveKind.UInt or FastPrimitiveKind.Long or FastPrimitiveKind.ULong) => true,
            (FastPrimitiveKind.Short, FastPrimitiveKind.Int or FastPrimitiveKind.Long) => true,
            (FastPrimitiveKind.UShort or FastPrimitiveKind.Char, FastPrimitiveKind.Int or FastPrimitiveKind.UInt or FastPrimitiveKind.Long or FastPrimitiveKind.ULong) => true,
            (FastPrimitiveKind.Int, FastPrimitiveKind.Long) => true,
            (FastPrimitiveKind.UInt, FastPrimitiveKind.Long or FastPrimitiveKind.ULong) => true,
            _ => false
        };
    }

    private static bool IsConstantFittingTarget(FastExpr expr, FastPrimitiveKind target)
    {
        if (UnwrapParens(expr) is not FastLiteralExpr { Kind: FastLiteralKind.Int } lit)
            return false;
        var val = lit.SignedValue;
        return target switch
        {
            FastPrimitiveKind.SByte => val is >= sbyte.MinValue and <= sbyte.MaxValue,
            FastPrimitiveKind.Byte => val is >= byte.MinValue and <= byte.MaxValue,
            FastPrimitiveKind.Short => val is >= short.MinValue and <= short.MaxValue,
            FastPrimitiveKind.UShort or FastPrimitiveKind.Char => val is >= ushort.MinValue and <= ushort.MaxValue,
            FastPrimitiveKind.UInt or FastPrimitiveKind.ULong => val >= 0,
            _ => false
        };
    }

    private static void EmitIfElseBlock(
        string condCode,
        List<FastEmittedStmt> trueStmts,
        List<FastEmittedStmt> falseStmts,
        int line,
        List<FastEmittedStmt> prefix)
    {
        prefix.Add(new FastEmittedStmt($"if ({condCode})", line));
        prefix.Add(new FastEmittedStmt("{", line));
        for (var i = 0; i < trueStmts.Count; i++)
            prefix.Add(trueStmts[i] with { Code = "    " + trueStmts[i].Code });
        prefix.Add(new FastEmittedStmt("}", line));
        prefix.Add(new FastEmittedStmt("else", line));
        prefix.Add(new FastEmittedStmt("{", line));
        for (var i = 0; i < falseStmts.Count; i++)
            prefix.Add(falseStmts[i] with { Code = "    " + falseStmts[i].Code });
        prefix.Add(new FastEmittedStmt("}", line));
    }

    private FastLoweredExpr LowerMember(FastMemberExpr member, List<FastEmittedStmt> prefix)
    {
        if (!member.IsArrow && TryLowerStaticMember(member, out var staticResult))
            return staticResult;

        if (member.IsArrow)
            return LowerPointerMember(member, prefix);

        var unwrappedTarget = UnwrapParens(member.Target);
        if (unwrappedTarget is FastUnaryExpr { IsPostfix: false, Operator: FastTokenKind.Star } deref)
            return LowerPointerMember(new FastMemberExpr(deref.Operand, member.MemberName, true, member.Line), prefix);

        FastType targetType;
        string targetCode;
        var targetAddressable = false;
        if (IsAddressableExpr(unwrappedTarget))
        {
            var place = LowerPlace(unwrappedTarget, prefix);
            targetType = place.Type;
            targetCode = place.AccessCode;
            targetAddressable = !place.IsConst;
        }
        else
        {
            var lowered = Materialize(LowerExpr(unwrappedTarget, prefix), prefix);
            targetType = lowered.Type;
            targetCode = lowered.Code;
        }

        return LowerValueMember(targetType, targetCode, member.MemberName, targetAddressable, member.Line);
    }

    private FastLoweredExpr LowerPointerMember(FastMemberExpr member, List<FastEmittedStmt> prefix)
    {
        var pointer = Materialize(LowerExpr(member.Target, prefix), prefix);
        if (pointer.Type.PointerDepth != 1 || pointer.Type.Kind != FastPrimitiveKind.Struct ||
            pointer.Type.StructName is null || !TryFindStruct(pointer.Type.StructName, out var structSymbol) ||
            !structSymbol.FieldsByName.TryGetValue(member.MemberName, out var field))
        {
            return FailExpr();
        }

        return new FastLoweredExpr(
            $"({pointer.Code})->{field.Name}",
            field.Type,
            field.Type.IsPointer && field.Type.IsReadOnlyPointee,
            false,
            true,
            false,
            !pointer.IsReadOnlyPointee,
            member.Line);
    }

    private FastLoweredExpr LowerValueMember(
        FastType targetType,
        string targetCode,
        string memberName,
        bool targetAddressable,
        int line)
    {
        if (targetType.PointerDepth == 0 && targetType.Kind is FastPrimitiveKind.CudaUint3 or FastPrimitiveKind.CudaDim3 &&
            memberName is "x" or "y" or "z")
        {
            return new FastLoweredExpr($"({targetCode}).{memberName}", FastType.UIntType, false, false, true, false, targetAddressable, line);
        }

        if (targetType.IsReadOnlySpan)
        {
            if (string.Equals(memberName, "Length", StringComparison.Ordinal))
                return new FastLoweredExpr($"({targetCode}).get_length()", FastType.IntType, false, false, true, false, false, line);
            if (string.Equals(memberName, "IsEmpty", StringComparison.Ordinal))
                return new FastLoweredExpr($"({targetCode}).is_empty()", FastType.BoolType, false, false, true, false, false, line);
            return FailExpr();
        }

        if (targetType.IsStruct && targetType.StructName is not null &&
            TryFindStruct(targetType.StructName, out var structSymbol) &&
            structSymbol.FieldsByName.TryGetValue(memberName, out var field))
        {
            return new FastLoweredExpr(
                $"({targetCode}).{field.Name}",
                field.Type,
                field.Type.IsPointer && field.Type.IsReadOnlyPointee,
                false,
                true,
                false,
                targetAddressable,
                line);
        }

        return FailExpr();
    }

    private bool TryLowerStaticMember(FastMemberExpr member, out FastLoweredExpr result)
    {
        if (!TryExtractTypeName(member.Target, out var typeName))
        {
            result = EmptyExpr;
            return false;
        }

        if (string.Equals(typeName, "CudaCalls", StringComparison.Ordinal) &&
            HasCudaFunctionsScope() &&
            TryLowerCudaBuiltInProperty(member.MemberName, member.Line, out result))
        {
            return true;
        }

        return TryFormatTypeConstant(typeName, member.MemberName, member.Line, out result);
    }

    private static bool TryFormatTypeConstant(string typeName, string memberName, int line, out FastLoweredExpr result)
    {
        if (typeName is "Math" or "System.Math")
            return TryFormatMathDoubleConst(memberName, line, out result);
        if (typeName is "MathF" or "System.MathF")
            return TryFormatMathFloatConst(memberName, line, out result);
        if (typeName is "double" or "Double" or "System.Double")
            return TryFormatDoubleSpecialConst(memberName, line, out result);
        if (typeName is "float" or "Single" or "System.Single")
            return TryFormatFloatSpecialConst(memberName, line, out result);
        return TryFormatIntegralBoundConst(typeName, memberName, line, out result);
    }

    private static bool TryFormatMathDoubleConst(string member, int line, out FastLoweredExpr result)
    {
        double? val = member switch { "PI" => Math.PI, "E" => Math.E, "Tau" => Math.Tau, _ => null };
        if (val is null)
        {
            result = EmptyExpr;
            return false;
        }
        result = new FastLoweredExpr(FormatDouble(val.Value), FastType.DoubleType, false, false, false, false, false, line);
        return true;
    }

    private static bool TryFormatMathFloatConst(string member, int line, out FastLoweredExpr result)
    {
        float? val = member switch { "PI" => MathF.PI, "E" => MathF.E, "Tau" => MathF.Tau, _ => null };
        if (val is null)
        {
            result = EmptyExpr;
            return false;
        }
        result = new FastLoweredExpr(FormatFloat(val.Value), FastType.FloatType, false, false, false, false, false, line);
        return true;
    }

    private static bool TryFormatDoubleSpecialConst(string member, int line, out FastLoweredExpr result)
    {
        double? val = member switch
        {
            "NaN" => double.NaN,
            "PositiveInfinity" => double.PositiveInfinity,
            "NegativeInfinity" => double.NegativeInfinity,
            "NegativeZero" => double.NegativeZero,
            "MaxValue" => double.MaxValue,
            "MinValue" => double.MinValue,
            "Epsilon" => double.Epsilon,
            _ => null
        };
        if (val is null)
        {
            result = EmptyExpr;
            return false;
        }
        result = new FastLoweredExpr(FormatDouble(val.Value), FastType.DoubleType, false, false, false, false, false, line);
        return true;
    }

    private static bool TryFormatFloatSpecialConst(string member, int line, out FastLoweredExpr result)
    {
        float? val = member switch
        {
            "NaN" => float.NaN,
            "PositiveInfinity" => float.PositiveInfinity,
            "NegativeInfinity" => float.NegativeInfinity,
            "NegativeZero" => float.NegativeZero,
            "MaxValue" => float.MaxValue,
            "MinValue" => float.MinValue,
            "Epsilon" => float.Epsilon,
            _ => null
        };
        if (val is null)
        {
            result = EmptyExpr;
            return false;
        }
        result = new FastLoweredExpr(FormatFloat(val.Value), FastType.FloatType, false, false, false, false, false, line);
        return true;
    }

    private static bool TryFormatIntegralBoundConst(string typeName, string member, int line, out FastLoweredExpr result)
    {
        var isMin = string.Equals(member, "MinValue", StringComparison.Ordinal);
        var isMax = string.Equals(member, "MaxValue", StringComparison.Ordinal);
        if (!isMin && !isMax)
        {
            result = EmptyExpr;
            return false;
        }

        (string Code, FastType Type)? bound = typeName switch
        {
            "sbyte" or "SByte" or "System.SByte" => (isMin ? "-128" : "127", FastType.SByteType),
            "byte" or "Byte" or "System.Byte" => (isMin ? "0" : "255", FastType.ByteType),
            "short" or "Int16" or "System.Int16" => (isMin ? "-32768" : "32767", FastType.ShortType),
            "ushort" or "UInt16" or "System.UInt16" => (isMin ? "0" : "65535", FastType.UShortType),
            "char" or "Char" or "System.Char" => (isMin ? "0" : "65535", FastType.CharType),
            "int" or "Int32" or "System.Int32" => (isMin ? "(-2147483647 - 1)" : "2147483647", FastType.IntType),
            "uint" or "UInt32" or "System.UInt32" => (isMin ? "0u" : "4294967295u", FastType.UIntType),
            "long" or "Int64" or "System.Int64" => (isMin ? "(-9223372036854775807LL - 1LL)" : "9223372036854775807LL", FastType.LongType),
            "ulong" or "UInt64" or "System.UInt64" => (isMin ? "0ull" : "18446744073709551615ull", FastType.ULongType),
            _ => null
        };
        if (bound is null)
        {
            result = EmptyExpr;
            return false;
        }
        result = new FastLoweredExpr(bound.Value.Code, bound.Value.Type, false, false, false, false, false, line);
        return true;
    }

    private FastLoweredExpr LowerIndex(FastIndexExpr indexExpr, List<FastEmittedStmt> prefix)
    {
        var target = Materialize(LowerExpr(indexExpr.Target, prefix), prefix);
        var index = Materialize(LowerExpr(indexExpr.Index, prefix), prefix);
        if (!index.Type.IsInteger)
            return FailExpr();

        if (target.Type.IsPointer)
        {
            index = PromotePointerOffset(index, prefix);
            var elementType = target.Type.Dereference();
            return new FastLoweredExpr(
                $"({target.Code})[{index.Code}]",
                elementType,
                elementType.IsPointer && target.IsReadOnlyPointee,
                false,
                true,
                false,
                !target.IsReadOnlyPointee,
                indexExpr.Line);
        }

        if (target.Type.IsReadOnlySpan && target.Type.ElementType is not null)
        {
            index = ApplyConversion(index, FastType.IntType, prefix, isExplicit: false);
            return new FastLoweredExpr(
                $"({target.Code})[{index.Code}]",
                target.Type.ElementType,
                false,
                false,
                true,
                false,
                false,
                indexExpr.Line);
        }

        return FailExpr();
    }

    private FastPlace LowerPlace(FastExpr expr, List<FastEmittedStmt> prefix)
    {
        var unwrapped = UnwrapParens(expr);
        return unwrapped switch
        {
            FastIdentExpr ident => LowerIdentPlace(ident),
            FastMemberExpr member => LowerMemberPlace(member, prefix),
            FastIndexExpr indexExpr => LowerIndexPlace(indexExpr, prefix),
            FastUnaryExpr { IsPostfix: false, Operator: FastTokenKind.Star } deref => LowerIndirectionPlace(deref, prefix),
            _ => FailPlace()
        };
    }

    private FastPlace LowerIdentPlace(FastIdentExpr ident)
    {
        if (constLocals.ContainsKey(ident.Name) || !locals.TryGetValue(ident.Name, out var type))
            return FailPlace();

        var isIn = isInParam.Contains(ident.Name);
        var isGridConstant = isIn && context.Method.Kind == CudaFunctionKind.Global;
        var isIndirect = isRefParam.Contains(ident.Name) || (isIn && !isGridConstant);
        var holdsReadOnly = type.IsPointer && (type.IsReadOnlyPointee || readOnlyLocals.Contains(ident.Name));
        var access = isIndirect ? $"*({ident.Name})" : ident.Name;
        var address = isIndirect ? ident.Name : $"&({ident.Name})";
        return new FastPlace(access, address, type, isIn, holdsReadOnly, isGridConstant, ident.Line);
    }

    private FastPlace LowerMemberPlace(FastMemberExpr member, List<FastEmittedStmt> prefix)
    {
        if (member.IsArrow)
            return LowerPointerMemberPlace(member.Target, member.MemberName, member.Line, prefix);

        var unwrapped = UnwrapParens(member.Target);
        if (unwrapped is FastUnaryExpr { IsPostfix: false, Operator: FastTokenKind.Star } deref)
            return LowerPointerMemberPlace(deref.Operand, member.MemberName, member.Line, prefix);

        var owner = LowerPlace(unwrapped, prefix);
        if (!TryResolveMemberField(owner.Type, member.MemberName, out var fieldType, out var fieldName))
            return FailPlace();

        var memberAccess = $"({owner.AccessCode}).{fieldName}";
        return new FastPlace(
            memberAccess,
            $"&({memberAccess})",
            fieldType,
            owner.IsConst,
            fieldType.IsPointer && fieldType.IsReadOnlyPointee,
            false,
            member.Line);
    }

    private FastPlace LowerPointerMemberPlace(FastExpr target, string memberName, int line, List<FastEmittedStmt> prefix)
    {
        var ptr = Materialize(LowerExpr(target, prefix), prefix);
        if (ptr.Type.PointerDepth != 1 || ptr.Type.Kind != FastPrimitiveKind.Struct ||
            ptr.Type.StructName is null || !TryFindStruct(ptr.Type.StructName, out var s) ||
            !s.FieldsByName.TryGetValue(memberName, out var f))
        {
            return FailPlace();
        }
        var access = $"({ptr.Code})->{f.Name}";
        return new FastPlace(access, $"&({access})", f.Type, ptr.IsReadOnlyPointee, f.Type.IsPointer && f.Type.IsReadOnlyPointee, false, line);
    }

    private bool TryResolveMemberField(FastType ownerType, string memberName, out FastType fieldType, out string fieldName)
    {
        if (ownerType.PointerDepth == 0 && ownerType.Kind is FastPrimitiveKind.CudaUint3 or FastPrimitiveKind.CudaDim3 &&
            memberName is "x" or "y" or "z")
        {
            fieldType = FastType.UIntType;
            fieldName = memberName;
            return true;
        }
        if (ownerType.IsStruct && ownerType.StructName is not null &&
            TryFindStruct(ownerType.StructName, out var s) &&
            s.FieldsByName.TryGetValue(memberName, out var f))
        {
            fieldType = f.Type;
            fieldName = f.Name;
            return true;
        }
        fieldType = FastType.VoidType;
        fieldName = string.Empty;
        return false;
    }

    private FastPlace LowerIndexPlace(FastIndexExpr indexExpr, List<FastEmittedStmt> prefix)
    {
        var target = Materialize(LowerExpr(indexExpr.Target, prefix), prefix);
        var index = Materialize(LowerExpr(indexExpr.Index, prefix), prefix);
        if (!target.Type.IsPointer || !index.Type.IsInteger)
            return FailPlace();

        index = PromotePointerOffset(index, prefix);
        var elemType = target.Type.Dereference();
        var access = $"({target.Code})[{index.Code}]";
        return new FastPlace(
            access,
            $"&({access})",
            elemType,
            target.IsReadOnlyPointee,
            elemType.IsPointer && target.IsReadOnlyPointee,
            false,
            indexExpr.Line);
    }

    private FastPlace LowerIndirectionPlace(FastUnaryExpr deref, List<FastEmittedStmt> prefix)
    {
        var ptr = Materialize(LowerExpr(deref.Operand, prefix), prefix);
        if (!ptr.Type.IsPointer)
            return FailPlace();
        var elemType = ptr.Type.Dereference();
        return new FastPlace(
            $"*({ptr.Code})",
            ptr.Code,
            elemType,
            ptr.IsReadOnlyPointee,
            elemType.IsPointer && ptr.IsReadOnlyPointee,
            false,
            deref.Line);
    }

    private string MaterializeTarget(FastPlace place, List<FastEmittedStmt> prefix) =>
        $"*({MaterializeAddress(place, prefix)})";

    private string PinAddress(FastPlace place, List<FastEmittedStmt> prefix) =>
        place.IsAddressPinned ? place.AddressCode : MaterializeAddress(place, prefix);

    private string MaterializeAddress(FastPlace place, List<FastEmittedStmt> prefix)
    {
        string ptrTypeName;
        if (place.HoldsReadOnlyPointer)
        {
            var pointee = FormatType(place.Type with { IsReadOnlyPointee = true });
            ptrTypeName = place.IsConst ? $"{pointee} const*" : $"{pointee}*";
        }
        else if (place.IsConst)
        {
            var elem = FormatType(place.Type);
            ptrTypeName = place.Type.IsPointer ? $"{elem} const*" : $"const {elem}*";
        }
        else
        {
            ptrTypeName = $"{FormatType(place.Type)}*";
        }

        var tempName = context.NextTempName();
        prefix.Add(new FastEmittedStmt($"{ptrTypeName} {tempName} = {place.AddressCode};", place.Line));
        return tempName;
    }

    private FastLoweredExpr LowerCall(FastCallExpr call, List<FastEmittedStmt> prefix)
    {
        var callee = UnwrapParens(call.Callee);
        if (callee is FastMemberExpr { IsArrow: false } member &&
            TryLowerQualifiedCall(member, call.Arguments, call.Line, prefix, out var qualified))
        {
            return qualified;
        }

        if (callee is FastIdentExpr ident)
        {
            if (HasUserMethodNamed(ident.Name))
                return LowerUserCall(ident.Name, call.Arguments, call.Line, prefix);
            if (context.ModulePlan.HasStaticCudaCallsUsing &&
                TryLowerCudaFunctionsCall(ident.Name, call.Arguments, call.Line, prefix, out var cudaCall))
            {
                return cudaCall;
            }
        }

        return FailExpr();
    }

    private bool TryLowerQualifiedCall(
        FastMemberExpr member,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix,
        out FastLoweredExpr result)
    {
        if (!TryExtractTypeName(member.Target, out var typeName))
        {
            result = EmptyExpr;
            return false;
        }

        if (typeName is "Math" or "System.Math")
            return TryLowerMathCall(member.MemberName, args, line, prefix, out result);
        if (typeName is "MathF" or "System.MathF")
            return TryLowerMathFCall(member.MemberName, args, line, prefix, out result);
        if (typeName is "double" or "Double" or "System.Double")
            return TryLowerFloatPredicate(FastType.DoubleType, member.MemberName, args, line, prefix, out result);
        if (typeName is "float" or "Single" or "System.Single")
            return TryLowerFloatPredicate(FastType.FloatType, member.MemberName, args, line, prefix, out result);
        if (typeName is "BitConverter" or "System.BitConverter")
            return TryLowerBitConverterCall(member.MemberName, args, line, prefix, out result);
        if (typeName is "BitOperations" or "System.Numerics.BitOperations")
            return TryLowerBitOperationsCall(member.MemberName, args, line, prefix, out result);
        if (string.Equals(typeName, "CudaCalls", StringComparison.Ordinal) && HasCudaFunctionsScope())
            return TryLowerCudaFunctionsCall(member.MemberName, args, line, prefix, out result);

        var enclosing = FindEnclosingClass();
        if (enclosing is not null && string.Equals(typeName, enclosing.Name, StringComparison.Ordinal) &&
            HasUserMethodNamed(member.MemberName))
        {
            result = LowerUserCall(member.MemberName, args, line, prefix);
            return true;
        }

        result = EmptyExpr;
        return false;
    }

    private bool TryLowerMathCall(
        string methodName,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix,
        out FastLoweredExpr result)
    {
        if (methodName is "Abs" or "Sign" or "Min" or "Max" or "Clamp")
            return TryLowerOverloadedMathCall(methodName, args, line, prefix, out result);

        result = methodName switch
        {
            "Ceiling" when args.Length == 1 => LowerPureDirectCall("ceil", Double1, FastType.DoubleType, args, line, prefix),
            "CopySign" when args.Length == 2 => LowerPureDirectCall("copysign", Double2, FastType.DoubleType, args, line, prefix),
            "Floor" when args.Length == 1 => LowerPureDirectCall("floor", Double1, FastType.DoubleType, args, line, prefix),
            "FusedMultiplyAdd" when args.Length == 3 => LowerPureDirectCall("fma", Double3, FastType.DoubleType, args, line, prefix),
            "IEEERemainder" when args.Length == 2 => LowerDotNetHelperCall("csharp2cuda_net_f64_ieee_remainder", "ieee_remainder", "is_negative", Double2, FastType.DoubleType, args, line, prefix),
            "ILogB" when args.Length == 1 => LowerDotNetHelperCall("csharp2cuda_net_f64_ilogb", "ilogb", "is_normal", Double1, FastType.IntType, args, line, prefix),
            "Round" when args.Length == 1 => LowerPureDirectCall("nearbyint", Double1, FastType.DoubleType, args, line, prefix),
            "ScaleB" when args.Length == 2 => LowerDotNetHelperCall("csharp2cuda_net_f64_scale_b", "scale_b", null, DoubleInt, FastType.DoubleType, args, line, prefix),
            "Sqrt" when args.Length == 1 => LowerPureDirectCall("sqrt", Double1, FastType.DoubleType, args, line, prefix),
            "Truncate" when args.Length == 1 => LowerPureDirectCall("trunc", Double1, FastType.DoubleType, args, line, prefix),
            _ => FailExpr()
        };
        return true;
    }

    private bool TryLowerOverloadedMathCall(
        string methodName,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix,
        out FastLoweredExpr result)
    {
        var expectedArity = methodName switch
        {
            "Abs" or "Sign" => 1,
            "Min" or "Max" => 2,
            "Clamp" => 3,
            _ => -1
        };
        if (args.Length != expectedArity)
        {
            result = FailExpr();
            return true;
        }

        var lowered = LowerPureArgList(args, prefix);
        var common = ResolveSameTypeOverload(lowered, args, methodName);
        if (common is null)
        {
            result = FailExpr();
            return true;
        }

        var cudaName = MapOverloadedMathName(methodName, common.Kind);
        if (cudaName is null)
        {
            result = FailExpr();
            return true;
        }

        var formatted = FormatConvertedArgs(lowered, common, prefix);
        var returnType = string.Equals(methodName, "Sign", StringComparison.Ordinal) ? FastType.IntType : common;
        result = new FastLoweredExpr($"{cudaName}({string.Join(", ", formatted)})", returnType, false, false, false, false, false, line);
        return true;
    }

    private static FastType? ResolveSameTypeOverload(FastLoweredExpr[] lowered, FastCallArg[] args, string methodName)
    {
        var common = lowered[0].Type;
        for (var i = 1; i < lowered.Length; i++)
        {
            if (IsSameBaseType(common, lowered[i].Type))
                continue;
            var promoted = ResolveBinaryNumericPromotion(common, args[i - 1].Expression, lowered[i].Type, args[i].Expression);
            if (promoted is null)
                return null;
            common = promoted;
        }
        if (methodName is "Abs" or "Sign" && common.Kind is FastPrimitiveKind.Byte or FastPrimitiveKind.UShort or FastPrimitiveKind.Char)
            return FastType.IntType;
        return common;
    }

    private static string? MapOverloadedMathName(string methodName, FastPrimitiveKind kind) => methodName switch
    {
        "Abs" => kind switch
        {
            FastPrimitiveKind.Double => "fabs",
            FastPrimitiveKind.SByte or FastPrimitiveKind.Short or FastPrimitiveKind.Int or FastPrimitiveKind.Long => "csharp2cuda_integral_abs",
            _ => null
        },
        "Sign" => kind switch
        {
            FastPrimitiveKind.Double => "csharp2cuda_f64_sign",
            FastPrimitiveKind.Float => "csharp2cuda_f32_sign",
            FastPrimitiveKind.SByte or FastPrimitiveKind.Short or FastPrimitiveKind.Int or FastPrimitiveKind.Long => "csharp2cuda_integral_sign",
            _ => null
        },
        "Min" => kind switch
        {
            FastPrimitiveKind.Double => "csharp2cuda_f64_minimum",
            FastPrimitiveKind.SByte or FastPrimitiveKind.Byte or FastPrimitiveKind.Short or FastPrimitiveKind.UShort or
            FastPrimitiveKind.Int or FastPrimitiveKind.UInt or FastPrimitiveKind.Long or FastPrimitiveKind.ULong => "csharp2cuda_integral_minimum",
            _ => null
        },
        "Max" => kind switch
        {
            FastPrimitiveKind.Double => "csharp2cuda_f64_maximum",
            FastPrimitiveKind.SByte or FastPrimitiveKind.Byte or FastPrimitiveKind.Short or FastPrimitiveKind.UShort or
            FastPrimitiveKind.Int or FastPrimitiveKind.UInt or FastPrimitiveKind.Long or FastPrimitiveKind.ULong => "csharp2cuda_integral_maximum",
            _ => null
        },
        "Clamp" => kind switch
        {
            FastPrimitiveKind.Double => "csharp2cuda_f64_clamp",
            FastPrimitiveKind.Float => "csharp2cuda_f32_clamp",
            FastPrimitiveKind.SByte or FastPrimitiveKind.Byte or FastPrimitiveKind.Short or FastPrimitiveKind.UShort or
            FastPrimitiveKind.Int or FastPrimitiveKind.UInt or FastPrimitiveKind.Long or FastPrimitiveKind.ULong => "csharp2cuda_integral_clamp",
            _ => null
        },
        _ => null
    };

    private bool TryLowerMathFCall(
        string methodName,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix,
        out FastLoweredExpr result)
    {
        result = methodName switch
        {
            "Abs" when args.Length == 1 => LowerPureDirectCall("fabsf", Float1, FastType.FloatType, args, line, prefix),
            "Ceiling" when args.Length == 1 => LowerPureDirectCall("ceilf", Float1, FastType.FloatType, args, line, prefix),
            "CopySign" when args.Length == 2 => LowerPureDirectCall("copysignf", Float2, FastType.FloatType, args, line, prefix),
            "Floor" when args.Length == 1 => LowerPureDirectCall("floorf", Float1, FastType.FloatType, args, line, prefix),
            "FusedMultiplyAdd" when args.Length == 3 => LowerPureDirectCall("fmaf", Float3, FastType.FloatType, args, line, prefix),
            "IEEERemainder" when args.Length == 2 => LowerDotNetHelperCall("csharp2cuda_net_f32_ieee_remainder", "ieee_remainder", "is_negative", Float2, FastType.FloatType, args, line, prefix),
            "ILogB" when args.Length == 1 => LowerDotNetHelperCall("csharp2cuda_net_f32_ilogb", "ilogb", "is_normal", Float1, FastType.IntType, args, line, prefix),
            "Max" when args.Length == 2 => LowerPureDirectCall("csharp2cuda_f32_maximum", Float2, FastType.FloatType, args, line, prefix),
            "Min" when args.Length == 2 => LowerPureDirectCall("csharp2cuda_f32_minimum", Float2, FastType.FloatType, args, line, prefix),
            "Round" when args.Length == 1 => LowerPureDirectCall("nearbyintf", Float1, FastType.FloatType, args, line, prefix),
            "ScaleB" when args.Length == 2 => LowerDotNetHelperCall("csharp2cuda_net_f32_scale_b", "scale_b", null, FloatInt, FastType.FloatType, args, line, prefix),
            "Sign" when args.Length == 1 => LowerPureDirectCall("csharp2cuda_f32_sign", Float1, FastType.IntType, args, line, prefix),
            "Sqrt" when args.Length == 1 => LowerPureDirectCall("sqrtf", Float1, FastType.FloatType, args, line, prefix),
            "Truncate" when args.Length == 1 => LowerPureDirectCall("truncf", Float1, FastType.FloatType, args, line, prefix),
            _ => FailExpr()
        };
        return true;
    }

    private bool TryLowerFloatPredicate(
        FastType paramType,
        string methodName,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix,
        out FastLoweredExpr result)
    {
        if (args.Length != 1)
        {
            result = FailExpr();
            return true;
        }
        var cudaName = methodName switch
        {
            "IsFinite" => "isfinite",
            "IsInfinity" => "isinf",
            "IsNaN" => "isnan",
            _ => null
        };
        var paramTypes = paramType.Kind == FastPrimitiveKind.Double ? Double1 : Float1;
        result = cudaName is not null
            ? LowerPureDirectCall(cudaName, paramTypes, FastType.BoolType, args, line, prefix)
            : FailExpr();
        return true;
    }

    private bool TryLowerBitConverterCall(
        string methodName,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix,
        out FastLoweredExpr result)
    {
        if (args.Length != 1)
        {
            result = FailExpr();
            return true;
        }
        result = methodName switch
        {
            "DoubleToInt64Bits" => LowerPureDirectCall("__double_as_longlong", Double1, FastType.LongType, args, line, prefix),
            "Int64BitsToDouble" => LowerPureDirectCall("__longlong_as_double", Long1, FastType.DoubleType, args, line, prefix),
            "SingleToInt32Bits" => LowerPureDirectCall("__float_as_int", Float1, FastType.IntType, args, line, prefix),
            "Int32BitsToSingle" => LowerPureDirectCall("__int_as_float", Int1, FastType.FloatType, args, line, prefix),
            "SingleToUInt32Bits" => LowerPureDirectCall("__float_as_uint", Float1, FastType.UIntType, args, line, prefix),
            "UInt32BitsToSingle" => LowerPureDirectCall("__uint_as_float", UInt1, FastType.FloatType, args, line, prefix),
            _ => FailExpr()
        };
        return true;
    }

    private bool TryLowerBitOperationsCall(
        string methodName,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix,
        out FastLoweredExpr result)
    {
        if (methodName is "RotateLeft" or "RotateRight" && args.Length == 2)
        {
            var lowered = LowerPureArgList(args, prefix);
            var isLeft = string.Equals(methodName, "RotateLeft", StringComparison.Ordinal);
            if (lowered[0].Type.Kind is not (FastPrimitiveKind.UInt or FastPrimitiveKind.ULong) || lowered[0].Type.PointerDepth != 0)
            {
                result = FailExpr();
                return true;
            }
            var offset = ApplyConversion(lowered[1], FastType.IntType, prefix, isExplicit: false);
            var name = (lowered[0].Type.Kind == FastPrimitiveKind.UInt, isLeft) switch
            {
                (true, true) => "csharp2cuda_u32_rotate_left",
                (true, false) => "csharp2cuda_u32_rotate_right",
                (false, true) => "csharp2cuda_u64_rotate_left",
                (false, false) => "csharp2cuda_u64_rotate_right"
            };
            result = new FastLoweredExpr($"{name}({lowered[0].Code}, {offset.Code})", lowered[0].Type, false, false, false, false, false, line);
            return true;
        }

        if (args.Length == 1)
        {
            var lowered = LowerPureArgList(args, prefix);
            var (cudaName, retType) = MapUnaryBitOperation(methodName, lowered[0].Type);
            if (cudaName is not null && retType is not null)
            {
                result = new FastLoweredExpr($"{cudaName}({lowered[0].Code})", retType, false, false, false, false, false, line);
                return true;
            }
        }

        result = FailExpr();
        return true;
    }

    private static (string? Name, FastType? ReturnType) MapUnaryBitOperation(string methodName, FastType argType)
    {
        if (argType.PointerDepth != 0)
            return (null, null);
        return (methodName, argType.Kind) switch
        {
            ("LeadingZeroCount", FastPrimitiveKind.UInt) => ("__clz", FastType.IntType),
            ("LeadingZeroCount", FastPrimitiveKind.ULong) => ("__clzll", FastType.IntType),
            ("PopCount", FastPrimitiveKind.UInt) => ("__popc", FastType.IntType),
            ("PopCount", FastPrimitiveKind.ULong) => ("__popcll", FastType.IntType),
            ("TrailingZeroCount", FastPrimitiveKind.UInt) => ("csharp2cuda_u32_trailing_zero_count", FastType.IntType),
            ("TrailingZeroCount", FastPrimitiveKind.ULong) => ("csharp2cuda_u64_trailing_zero_count", FastType.IntType),
            ("Log2", FastPrimitiveKind.UInt) => ("csharp2cuda_u32_log2", FastType.IntType),
            ("Log2", FastPrimitiveKind.ULong) => ("csharp2cuda_u64_log2", FastType.IntType),
            ("IsPow2", FastPrimitiveKind.Int or FastPrimitiveKind.Long or FastPrimitiveKind.UInt or FastPrimitiveKind.ULong) => ("csharp2cuda_is_pow2", FastType.BoolType),
            ("RoundUpToPowerOf2", FastPrimitiveKind.UInt) => ("csharp2cuda_u32_round_up_to_power_of_two", FastType.UIntType),
            ("RoundUpToPowerOf2", FastPrimitiveKind.ULong) => ("csharp2cuda_u64_round_up_to_power_of_two", FastType.ULongType),
            _ => (null, null)
        };
    }

    private FastLoweredExpr LowerDotNetHelperCall(
        string cudaName,
        string helperKey,
        string? dependencyKey,
        FastType[] paramTypes,
        FastType returnType,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix)
    {
        context.DotNetHelpers.Add(helperKey);
        if (dependencyKey is not null)
            context.DotNetHelpers.Add(dependencyKey);
        return LowerPureDirectCall(cudaName, paramTypes, returnType, args, line, prefix);
    }

    private FastLoweredExpr LowerPureDirectCall(
        string cudaName,
        FastType[] paramTypes,
        FastType returnType,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix)
    {
        var slots = new List<FastOperandSlot>(args.Length);
        for (var i = 0; i < args.Length; i++)
        {
            if (args[i].RefKind != FastParamRefKind.None)
                return FailExpr();
            PinEarlierOperands(slots, args[i].Expression, prefix);
            var val = Materialize(LowerExprConverted(args[i].Expression, paramTypes[i], prefix), prefix);
            slots.Add(new FastOperandSlot(args[i].Expression, val));
        }
        var formatted = new string[slots.Count];
        for (var i = 0; i < slots.Count; i++)
            formatted[i] = slots[i].Code;
        return new FastLoweredExpr($"{cudaName}({string.Join(", ", formatted)})", returnType, false, false, false, false, false, line);
    }

    private FastLoweredExpr[] LowerPureArgList(FastCallArg[] args, List<FastEmittedStmt> prefix)
    {
        var slots = new List<FastOperandSlot>(args.Length);
        foreach (var item in args)
        {
            if (item.RefKind != FastParamRefKind.None)
                Fail();
            PinEarlierOperands(slots, item.Expression, prefix);
            var val = Materialize(LowerExpr(item.Expression, prefix), prefix);
            slots.Add(new FastOperandSlot(item.Expression, val));
        }
        var result = new FastLoweredExpr[slots.Count];
        for (var i = 0; i < slots.Count; i++)
            result[i] = slots[i].Value;
        return result;
    }

    private string[] FormatConvertedArgs(FastLoweredExpr[] lowered, FastType targetType, List<FastEmittedStmt> prefix)
    {
        var formatted = new string[lowered.Length];
        for (var i = 0; i < lowered.Length; i++)
            formatted[i] = ApplyConversion(lowered[i], targetType, prefix, isExplicit: false).Code;
        return formatted;
    }

    private bool TryLowerCudaFunctionsCall(
        string methodName,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix,
        out FastLoweredExpr result)
    {
        if (args.Length == 0 && methodName is "__syncthreads" or "__threadfence" or "__threadfence_block" or "__threadfence_system" or "__trap")
        {
            result = new FastLoweredExpr($"{methodName}()", FastType.VoidType, false, true, true, true, false, line);
            return true;
        }
        if (args.Length == 1 && methodName is "__syncwarp" or "__nanosleep")
        {
            result = LowerFunctionsScalarCall(methodName, UInt1, FastType.VoidType, args, line, prefix);
            return true;
        }
        if (TryGetCudaRefCallSpec(methodName, out var refSpec) && args.Length == refSpec.Arity)
        {
            result = LowerCudaRefFunctionsCall(methodName, refSpec, args, line, prefix);
            return true;
        }
        if (string.Equals(methodName, "signbit", StringComparison.Ordinal) && args.Length == 1)
        {
            result = LowerCudaSignbitCall(args[0], line, prefix);
            return true;
        }
        if (TryGetCudaMathSignature(methodName, args.Length, out var paramTypes, out var returnType))
        {
            result = LowerFunctionsScalarCall(methodName, paramTypes, returnType, args, line, prefix);
            return true;
        }

        result = EmptyExpr;
        return false;
    }

    private static FastAtomicSpec GetAtomicSpec(int arity) => new(true, false, arity, false);

    private static bool TryGetCudaRefCallSpec(string methodName, out FastAtomicSpec spec)
    {
        spec = methodName switch
        {
            "atomicAdd" or "atomicSub" or "atomicExch" or "atomicMin" or "atomicMax" or
            "atomicAnd" or "atomicOr" or "atomicXor" => GetAtomicSpec(2),
            "atomicCAS" => GetAtomicSpec(3),
            "__ldg" or "__ldcg" or "__ldca" or "__ldcs" or "__ldlu" or "__ldcv" => new FastAtomicSpec(true, true, 1, false),
            "__stwb" or "__stcg" or "__stcs" or "__stwt" => new FastAtomicSpec(true, false, 2, true),
            _ => default
        };
        return spec.IsSupported;
    }

    private FastLoweredExpr LowerCudaRefFunctionsCall(
        string methodName,
        FastAtomicSpec spec,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix)
    {
        if (args[0].RefKind != FastParamRefKind.Ref || !IsAddressableExpr(args[0].Expression))
            return FailExpr();

        if (methodName.StartsWith("atomic", StringComparison.Ordinal))
            context.UsesAtomics = true;

        var place = LowerPlace(args[0].Expression, prefix);
        if (!spec.IsReadOnlyFirst && place.IsConst)
            return FailExpr();

        var elemType = place.Type;
        var cudaElemType = FormatType(elemType);
        var pinnedAddr = PinAddress(spec.IsReadOnlyFirst ? place with { IsConst = true } : place, prefix);
        var refArg = spec.IsReadOnlyFirst
            ? $"(({cudaElemType} const*)({pinnedAddr}))"
            : $"(({cudaElemType}*)({pinnedAddr}))";

        var slots = new List<FastOperandSlot>(args.Length) { new(args[0].Expression, EmptyExpr, refArg) };
        foreach (ref readonly var arg in args.AsSpan(1))
        {
            if (arg.RefKind != FastParamRefKind.None)
                return FailExpr();
            PinEarlierOperands(slots, arg.Expression, prefix);
            var val = Materialize(LowerExprConverted(arg.Expression, elemType, prefix), prefix);
            var argCode = IsScalarCastType(elemType) ? $"(({cudaElemType})({val.Code}))" : val.Code;
            slots.Add(new FastOperandSlot(arg.Expression, val, argCode));
        }

        var formatted = new string[slots.Count];
        for (var i = 0; i < slots.Count; i++)
            formatted[i] = slots[i].Code;
        var retType = spec.ReturnsVoid ? FastType.VoidType : elemType;
        return new FastLoweredExpr($"{methodName}({string.Join(", ", formatted)})", retType, false, true, true, true, false, line);
    }

    private FastLoweredExpr LowerCudaSignbitCall(FastCallArg arg, int line, List<FastEmittedStmt> prefix)
    {
        if (arg.RefKind != FastParamRefKind.None)
            return FailExpr();
        var lowered = Materialize(LowerExpr(arg.Expression, prefix), prefix);
        var paramType = lowered.Type.Kind == FastPrimitiveKind.Float && lowered.Type.PointerDepth == 0
            ? FastType.FloatType
            : FastType.DoubleType;
        if (!IsSameBaseType(lowered.Type, paramType))
            lowered = ApplyConversion(lowered, paramType, prefix, isExplicit: false);
        var castType = FormatType(paramType);
        return new FastLoweredExpr($"signbit((({castType})({lowered.Code})))", FastType.IntType, false, true, true, true, false, line);
    }

    private FastLoweredExpr LowerFunctionsScalarCall(
        string methodName,
        FastType[] paramTypes,
        FastType returnType,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix)
    {
        var slots = new List<FastOperandSlot>(args.Length);
        for (var i = 0; i < args.Length; i++)
        {
            if (args[i].RefKind != FastParamRefKind.None)
                return FailExpr();
            PinEarlierOperands(slots, args[i].Expression, prefix);
            var val = Materialize(LowerExprConverted(args[i].Expression, paramTypes[i], prefix), prefix);
            var castType = FormatType(paramTypes[i]);
            var argCode = IsScalarCastType(paramTypes[i]) ? $"(({castType})({val.Code}))" : val.Code;
            slots.Add(new FastOperandSlot(args[i].Expression, val, argCode));
        }
        var formatted = new string[slots.Count];
        for (var i = 0; i < slots.Count; i++)
            formatted[i] = slots[i].Code;
        return new FastLoweredExpr($"{methodName}({string.Join(", ", formatted)})", returnType, false, true, true, true, false, line);
    }

    private static bool TryGetCudaMathSignature(
        string name,
        int arity,
        out FastType[] paramTypes,
        out FastType returnType)
    {
        return arity switch
        {
            1 => TryGetCudaUnaryMathSignature(name, out paramTypes, out returnType),
            2 => TryGetCudaBinaryMathSignature(name, out paramTypes, out returnType),
            3 => TryGetCudaTernaryMathSignature(name, out paramTypes, out returnType),
            _ => FailMathSignature(out paramTypes, out returnType)
        };
    }

    private static bool TryGetCudaUnaryMathSignature(string name, out FastType[] paramTypes, out FastType returnType)
    {
        if (IsCudaDoubleUnaryMath(name))
        {
            paramTypes = Double1;
            returnType = FastType.DoubleType;
            return true;
        }
        if (name.EndsWith('f') && IsCudaDoubleUnaryMath(name[..^1]))
        {
            paramTypes = Float1;
            returnType = FastType.FloatType;
            return true;
        }
        return FailMathSignature(out paramTypes, out returnType);
    }

    private static bool TryGetCudaBinaryMathSignature(string name, out FastType[] paramTypes, out FastType returnType)
    {
        if (IsCudaDoubleBinaryMath(name))
        {
            paramTypes = Double2;
            returnType = FastType.DoubleType;
            return true;
        }
        if (name.EndsWith('f') && IsCudaDoubleBinaryMath(name[..^1]))
        {
            paramTypes = Float2;
            returnType = FastType.FloatType;
            return true;
        }
        if (name is "ldexp" or "scalbn")
        {
            paramTypes = DoubleInt;
            returnType = FastType.DoubleType;
            return true;
        }
        if (name is "ldexpf" or "scalbnf")
        {
            paramTypes = FloatInt;
            returnType = FastType.FloatType;
            return true;
        }
        return FailMathSignature(out paramTypes, out returnType);
    }

    private static bool TryGetCudaTernaryMathSignature(string name, out FastType[] paramTypes, out FastType returnType)
    {
        if (string.Equals(name, "fma", StringComparison.Ordinal))
        {
            paramTypes = Double3;
            returnType = FastType.DoubleType;
            return true;
        }
        if (string.Equals(name, "fmaf", StringComparison.Ordinal))
        {
            paramTypes = Float3;
            returnType = FastType.FloatType;
            return true;
        }
        return FailMathSignature(out paramTypes, out returnType);
    }

    private static bool FailMathSignature(out FastType[] paramTypes, out FastType returnType)
    {
        paramTypes = [];
        returnType = FastType.VoidType;
        return false;
    }

    private static bool IsCudaDoubleUnaryMath(string name) => name is
        "acos" or "acosh" or "asin" or "asinh" or "atan" or "atanh" or "cbrt" or "ceil" or
        "cos" or "cosh" or "erf" or "erfc" or "erfcinv" or "erfcx" or "erfinv" or "exp" or
        "exp10" or "exp2" or "expm1" or "fabs" or "floor" or "lgamma" or "log" or "log10" or
        "log1p" or "log2" or "nearbyint" or "normcdf" or "normcdfinv" or "rcbrt" or "rint" or
        "round" or "rsqrt" or "sin" or "sinh" or "sqrt" or "tan" or "tanh" or "tgamma" or "trunc";

    private static bool IsCudaDoubleBinaryMath(string name) => name is
        "atan2" or "copysign" or "fdim" or "fmax" or "fmin" or "fmod" or "hypot" or "nextafter" or "pow" or "remainder";

    private bool HasUserMethodNamed(string name) =>
        context.ModulePlan.FunctionsByName.ContainsKey(name) ||
        context.ModulePlan.OverloadedNames.Contains(name);

    private FastLoweredExpr LowerUserCall(string name, FastCallArg[] args, int line, List<FastEmittedStmt> prefix)
    {
        if (!context.ModulePlan.OverloadedNames.Contains(name))
        {
            if (!context.ModulePlan.FunctionsByName.TryGetValue(name, out var single) ||
                single.Parameters.Length != args.Length)
            {
                return FailExpr();
            }
            return LowerResolvedUserCall(single, args, line, prefix);
        }

        var candidates = CollectUserOverloads(name, args);
        if (candidates.Count == 1)
            return LowerResolvedUserCall(candidates[0], args, line, prefix);
        return FailExpr();
    }

    private List<FastMethodSymbol> CollectUserOverloads(string name, FastCallArg[] args)
    {
        List<FastMethodSymbol> matches = [];
        AddMatchingOverloads(context.ModulePlan.OrderedFunctions, name, args, matches);
        AddMatchingOverloads(context.ModulePlan.OrderedPrototypes, name, args, matches);
        return matches;
    }

    private static void AddMatchingOverloads(
        FastMethodSymbol[] methods,
        string name,
        FastCallArg[] args,
        List<FastMethodSymbol> matches)
    {
        foreach (var candidate in methods)
        {
            if (!string.Equals(candidate.Name, name, StringComparison.Ordinal) ||
                candidate.Parameters.Length != args.Length ||
                !RefKindsMatch(candidate.Parameters, args) ||
                ContainsReference(matches, candidate))
            {
                continue;
            }
            matches.Add(candidate);
        }
    }

    private static bool RefKindsMatch(FastParamSymbol[] parameters, FastCallArg[] args)
    {
        for (var i = 0; i < parameters.Length; i++)
        {
            var paramRef = parameters[i].RefKind;
            var argRef = args[i].RefKind;
            if (paramRef == FastParamRefKind.None && argRef != FastParamRefKind.None)
                return false;
            if (paramRef is FastParamRefKind.Ref or FastParamRefKind.Out && argRef != paramRef)
                return false;
            if (paramRef == FastParamRefKind.In && argRef is FastParamRefKind.Ref or FastParamRefKind.Out)
                return false;
        }
        return true;
    }

    private static bool ContainsReference(List<FastMethodSymbol> list, FastMethodSymbol target)
    {
        for (var i = 0; i < list.Count; i++)
        {
            if (ReferenceEquals(list[i], target))
                return true;
        }
        return false;
    }

    private FastLoweredExpr LowerResolvedUserCall(
        FastMethodSymbol target,
        FastCallArg[] args,
        int line,
        List<FastEmittedStmt> prefix)
    {
        var needsOverloadCasts = context.ModulePlan.OverloadedNames.Contains(target.EmittedName);
        var slots = new List<FastOperandSlot>(args.Length);
        for (var i = 0; i < args.Length; i++)
        {
            var param = target.Parameters[i];
            PinEarlierOperands(slots, args[i].Expression, prefix);
            var slot = LowerUserCallArg(args[i], param, prefix);
            slots.Add(slot);
        }

        var formatted = new string[slots.Count];
        for (var i = 0; i < slots.Count; i++)
        {
            var param = target.Parameters[i];
            var argCode = slots[i].Code;
            formatted[i] = needsOverloadCasts && param.RefKind == FastParamRefKind.None && IsScalarCastType(param.Type)
                ? $"(({FormatType(param.Type)})({argCode}))"
                : argCode;
        }

        var isPure = target.IsPure;
        return new FastLoweredExpr(
            $"{target.EmittedName}({string.Join(", ", formatted)})",
            target.ReturnType,
            false,
            !isPure,
            false,
            !isPure,
            false,
            line);
    }

    private FastOperandSlot LowerUserCallArg(
        FastCallArg arg,
        FastParamSymbol param,
        List<FastEmittedStmt> prefix)
    {
        if (param.RefKind == FastParamRefKind.None)
        {
            if (arg.RefKind != FastParamRefKind.None)
                Fail();
            var value = Materialize(LowerExprConverted(arg.Expression, param.Type, prefix), prefix);
            if (param.Type.IsPointer && value.IsReadOnlyPointee && !param.IsReadOnly)
                Fail();
            return new FastOperandSlot(arg.Expression, value);
        }

        if (param.RefKind is FastParamRefKind.Ref or FastParamRefKind.Out && arg.RefKind != param.RefKind)
            Fail();

        if (IsAddressableExpr(arg.Expression))
        {
            var place = LowerPlace(arg.Expression, prefix);
            if (param.RefKind is FastParamRefKind.Ref or FastParamRefKind.Out && place.IsConst)
                Fail();
            if (!IsSameBaseType(place.Type, param.Type))
                Fail();
            return new FastOperandSlot(arg.Expression, EmptyExpr, PinAddress(place, prefix));
        }

        if (param.RefKind != FastParamRefKind.In)
            Fail();

        var copyVal = Materialize(LowerExprConverted(arg.Expression, param.Type, prefix), prefix);
        var copyName = context.NextTempName();
        prefix.Add(new FastEmittedStmt($"{FormatType(param.Type)} {copyName} = {copyVal.Code};", arg.Line));
        return new FastOperandSlot(arg.Expression, EmptyExpr, $"&({copyName})");
    }

    private static bool IsScalarCastType(FastType type) =>
        type.PointerDepth == 0 &&
        type.Kind is >= FastPrimitiveKind.Bool and <= FastPrimitiveKind.Double;

    private FastLoweredExpr Materialize(FastLoweredExpr value, List<FastEmittedStmt> prefix)
    {
        if (!NeedsMaterialization(value))
            return value;
        return DeclareTemp(value.Type, value.IsReadOnlyPointee, value.Code, value.Line, prefix);
    }

    private bool NeedsMaterialization(FastLoweredExpr value)
    {
        if (value.Type.Kind == FastPrimitiveKind.Void && !value.Type.IsPointer)
            return false;
        if (value.HasSideEffect || value.WritesMemory)
            return true;
        return value.ReadsMemory && !IsSimpleReferenceCode(value.Code);
    }

    private bool IsSimpleReferenceCode(string code)
    {
        if (IsPlainIdentifier(code))
            return true;
        if (code.Length > 3 && code.StartsWith("*(", StringComparison.Ordinal) && code.EndsWith(')'))
        {
            var inner = code[2..^1];
            return isRefParam.Contains(inner) || isInParam.Contains(inner);
        }
        return false;
    }

    private static bool IsPlainIdentifier(string text)
    {
        if (text.Length == 0)
            return false;
        var first = text[0];
        if (!char.IsAsciiLetter(first) && first != '_')
            return false;
        for (var i = 1; i < text.Length; i++)
        {
            var ch = text[i];
            if (!char.IsAsciiLetterOrDigit(ch) && ch != '_')
                return false;
        }
        return true;
    }

    private FastLoweredExpr DeclareTemp(
        FastType type,
        bool isReadOnlyPointee,
        string initCode,
        int line,
        List<FastEmittedStmt> prefix)
    {
        var effectiveType = type.IsPointer && isReadOnlyPointee ? type with { IsReadOnlyPointee = true } : type;
        var tempName = context.NextTempName();
        prefix.Add(new FastEmittedStmt($"{FormatType(effectiveType)} {tempName} = {initCode};", line));
        return new FastLoweredExpr(tempName, effectiveType, isReadOnlyPointee, false, false, false, false, line);
    }

    private FastLoweredExpr PinValue(FastLoweredExpr value, List<FastEmittedStmt> prefix) =>
        DeclareTemp(value.Type, value.IsReadOnlyPointee, value.Code, value.Line, prefix);

    private bool ShouldPinLeft(FastExpr leftExpr, FastLoweredExpr leftValue, FastExpr rightExpr)
    {
        if (!CanBeAffectedByLaterOperand(leftExpr, leftValue))
            return false;
        var later = AnalyzeAccess(rightExpr);
        return later.Writes && CanAccessChange(AnalyzeAccess(leftExpr), later);
    }

    private void PinEarlierOperands(List<FastOperandSlot> earlier, FastExpr next, List<FastEmittedStmt> prefix)
    {
        if (earlier.Count == 0)
            return;
        FastOperandAccess? later = null;
        foreach (ref var slot in CollectionsMarshal.AsSpan(earlier))
        {
            if (slot.FixedCode is not null || !CanBeAffectedByLaterOperand(slot.Expression, slot.Value))
                continue;
            later ??= AnalyzeAccess(next);
            if (!later.Writes)
                return;
            var earlierAccess = slot.Access ??= AnalyzeAccess(slot.Expression);
            if (!CanAccessChange(earlierAccess, later))
                continue;
            slot.Value = PinValue(slot.Value, prefix);
        }
    }

    private static bool CanBeAffectedByLaterOperand(FastExpr expr, FastLoweredExpr value)
    {
        if (value.Type.Kind == FastPrimitiveKind.Void && !value.Type.IsPointer)
            return false;
        if (UnwrapParens(expr) is FastLiteralExpr or FastDefaultExpr or FastSizeofExpr)
            return false;
        if (!value.HasSideEffect && !value.ReadsMemory && !value.WritesMemory &&
            value.Code.StartsWith("csharp2cuda_temp_", StringComparison.Ordinal))
        {
            return false;
        }
        return true;
    }

    private FastOperandAccess AnalyzeAccess(FastExpr expr)
    {
        var unwrapped = UnwrapParens(expr);
        if (unwrapped is FastLiteralExpr or FastDefaultExpr or FastSizeofExpr)
            return FastOperandAccess.Empty;
        var access = new FastOperandAccess();
        VisitAccess(unwrapped, access);
        return access;
    }

    private void VisitAccess(FastExpr expr, FastOperandAccess access)
    {
        switch (expr)
        {
            case FastParenExpr paren:
                VisitAccess(paren.Inner, access);
                break;
            case FastIdentExpr ident:
                VisitIdentAccess(ident.Name, access);
                break;
            case FastMemberExpr member:
                VisitMemberAccess(member, access);
                break;
            case FastIndexExpr indexExpr:
                access.ReadsMemory = true;
                VisitAccess(indexExpr.Target, access);
                VisitAccess(indexExpr.Index, access);
                break;
            case FastUnaryExpr unary:
                VisitUnaryAccess(unary, access);
                break;
            case FastBinaryExpr binary:
                VisitAccess(binary.Left, access);
                VisitAccess(binary.Right, access);
                break;
            default:
                VisitCompoundAccess(expr, access);
                break;
        }
    }

    private void VisitCompoundAccess(FastExpr expr, FastOperandAccess access)
    {
        switch (expr)
        {
            case FastAssignExpr assign:
                NoteWriteAccess(assign.Target, access);
                VisitAccess(assign.Target, access);
                VisitAccess(assign.Value, access);
                break;
            case FastTernaryExpr ternary:
                VisitAccess(ternary.Condition, access);
                VisitAccess(ternary.WhenTrue, access);
                VisitAccess(ternary.WhenFalse, access);
                break;
            case FastCastExpr cast:
                VisitAccess(cast.Operand, access);
                break;
            case FastCallExpr call:
                VisitCallAccess(call, access);
                break;
            case FastObjectCreateExpr create:
                foreach (var item in create.Arguments)
                    VisitAccess(item.Expression, access);
                break;
        }
    }

    private void VisitIdentAccess(string name, FastOperandAccess access)
    {
        if (constLocals.ContainsKey(name))
            return;
        if (context.ModulePlan.HasStaticCudaCallsUsing &&
            name is "threadIdx" or "blockIdx" or "blockDim" or "gridDim" or "warpSize")
        {
            access.ReadsMemory = true;
            access.WritesMemory = true;
            return;
        }
        if (!locals.ContainsKey(name))
            return;
        if (isRefParam.Contains(name) || isInParam.Contains(name))
            access.ReadsMemory = true;
        access.ReadLocals ??= new HashSet<string>(StringComparer.Ordinal);
        access.ReadLocals.Add(name);
    }

    private void VisitMemberAccess(FastMemberExpr member, FastOperandAccess access)
    {
        if (!member.IsArrow && TryExtractTypeName(member.Target, out var typeName))
        {
            if (string.Equals(typeName, "CudaCalls", StringComparison.Ordinal) &&
                member.MemberName is "threadIdx" or "blockIdx" or "blockDim" or "gridDim" or "warpSize")
            {
                access.ReadsMemory = true;
                access.WritesMemory = true;
                return;
            }
            if (TryFormatTypeConstant(typeName, member.MemberName, member.Line, out _))
                return;
        }
        access.ReadsMemory = true;
        VisitAccess(member.Target, access);
    }

    private void VisitUnaryAccess(FastUnaryExpr unary, FastOperandAccess access)
    {
        if (unary.Operator is FastTokenKind.PlusPlus or FastTokenKind.MinusMinus)
            NoteWriteAccess(unary.Operand, access);
        else if (unary.Operator == FastTokenKind.Star)
            access.ReadsMemory = true;
        VisitAccess(unary.Operand, access);
    }

    private void VisitCallAccess(FastCallExpr call, FastOperandAccess access)
    {
        foreach (var arg in call.Arguments)
        {
            if (arg.RefKind is FastParamRefKind.Ref or FastParamRefKind.Out)
                NoteWriteAccess(arg.Expression, access);
            VisitAccess(arg.Expression, access);
        }
        if (!IsKnownPureCallExpr(call))
        {
            access.ReadsMemory = true;
            access.WritesMemory = true;
        }
    }

    private bool IsKnownPureCallExpr(FastCallExpr call)
    {
        var callee = UnwrapParens(call.Callee);
        if (callee is FastMemberExpr { IsArrow: false } member && TryExtractTypeName(member.Target, out var typeName))
        {
            if (typeName is "Math" or "System.Math" or "MathF" or "System.MathF" or
                "double" or "Double" or "System.Double" or "float" or "Single" or "System.Single" or
                "BitConverter" or "System.BitConverter" or "BitOperations" or "System.Numerics.BitOperations")
            {
                return true;
            }
        }
        if (callee is FastIdentExpr ident &&
            !context.ModulePlan.OverloadedNames.Contains(ident.Name) &&
            context.ModulePlan.FunctionsByName.TryGetValue(ident.Name, out var method))
        {
            return method.IsPure;
        }
        return false;
    }

    private void NoteWriteAccess(FastExpr target, FastOperandAccess access)
    {
        var unwrapped = UnwrapParens(target);
        if (unwrapped is FastIdentExpr ident)
        {
            if (isRefParam.Contains(ident.Name))
                access.WritesMemory = true;
            access.WrittenLocals ??= new HashSet<string>(StringComparer.Ordinal);
            access.WrittenLocals.Add(ident.Name);
            return;
        }
        if (unwrapped is FastMemberExpr { IsArrow: false } member)
        {
            NoteWriteAccess(member.Target, access);
            return;
        }
        access.WritesMemory = true;
    }

    private static bool CanAccessChange(FastOperandAccess earlier, FastOperandAccess later)
    {
        if (!later.Writes)
            return false;
        if (earlier.ReadLocals is not null && later.WrittenLocals is not null)
        {
            foreach (var written in later.WrittenLocals)
            {
                if (earlier.ReadLocals.Contains(written))
                    return true;
            }
        }
        return later.WritesMemory && earlier.ReadsMemory;
    }

    private bool TryFindStruct(string name, out FastStructSymbol structSymbol)
    {
        if (context.ModulePlan.StructsByName.TryGetValue(name, out structSymbol!))
            return true;
        var ordered = context.ModulePlan.OrderedStructs;
        foreach (var item in ordered)
        {
            if (string.Equals(item.EmittedName, name, StringComparison.Ordinal))
            {
                structSymbol = item;
                return true;
            }
        }
        structSymbol = null!;
        return false;
    }

    private bool IsAddressableExpr(FastExpr expr)
    {
        var unwrapped = UnwrapParens(expr);
        return unwrapped switch
        {
            FastIdentExpr ident => locals.ContainsKey(ident.Name) && !constLocals.ContainsKey(ident.Name),
            FastIndexExpr => true,
            FastUnaryExpr { IsPostfix: false, Operator: FastTokenKind.Star } => true,
            FastMemberExpr { IsArrow: true } => true,
            FastMemberExpr { IsArrow: false } member => IsAddressableExpr(member.Target),
            _ => false
        };
    }

    private static bool TryExtractTypeName(FastExpr expr, out string typeName)
    {
        var unwrapped = UnwrapParens(expr);
        if (unwrapped is FastIdentExpr ident)
        {
            typeName = ident.Name;
            return true;
        }
        if (unwrapped is FastMemberExpr { IsArrow: false } member &&
            TryExtractTypeName(member.Target, out var prefix))
        {
            typeName = $"{prefix}.{member.MemberName}";
            return true;
        }
        typeName = string.Empty;
        return false;
    }

    private static FastExpr UnwrapParens(FastExpr expr)
    {
        while (expr is FastParenExpr paren)
            expr = paren.Inner;
        return expr;
    }

    [DoesNotReturn]
    private FastLoweredExpr FailExpr()
    {
        Fail();
        throw new OperationCanceledException();
    }

    [DoesNotReturn]
    private FastPlace FailPlace()
    {
        Fail();
        throw new OperationCanceledException();
    }

    [DoesNotReturn]
    private FastType FailType()
    {
        Fail();
        throw new OperationCanceledException();
    }

    [DoesNotReturn]
    private string FailString()
    {
        Fail();
        throw new OperationCanceledException();
    }
}
