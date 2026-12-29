namespace Supprocom.CSharp2CUDA.FastPath;

internal static class FastSafetyAnalyzer
{
    private const int ParallelFunctionThreshold = 4;
    private const int SafeLocalStorageBytes = 4096;
    private const int SafeLocalStorageElements = 1024;
    private const int ScalarRegisterSizeLimit = 8;

    public static bool IsProvablyClean(FastModulePlan plan)
    {
        ArgumentNullException.ThrowIfNull(plan);
        if (!ValidateModulePreconditions(plan, out var structLayouts))
            return false;

        var functions = plan.OrderedFunctions;
        var calleesByIndex = new HashSet<string>?[functions.Length];
        if (!ValidateAllFunctions(plan, structLayouts, functions, calleesByIndex))
            return false;

        return !HasCallCycle(plan, calleesByIndex);
    }

    private static bool ValidateAllFunctions(
        FastModulePlan plan,
        Dictionary<string, StructLayoutInfo> structLayouts,
        FastMethodSymbol[] functions,
        HashSet<string>?[] calleesByIndex)
    {
        if (functions.Length < ParallelFunctionThreshold)
        {
            for (var index = 0; index < functions.Length; index++)
            {
                var method = functions[index];
                if (!method.IsExternal && !ValidateFunction(plan, structLayouts, method, out calleesByIndex[index]))
                    return false;
            }
            return true;
        }

        var failed = 0;
        Parallel.For(0, functions.Length, (index, loopState) =>
        {
            if (Volatile.Read(ref failed) != 0)
            {
                loopState.Stop();
                return;
            }
            var method = functions[index];
            if (method.IsExternal)
                return;
            if (!ValidateFunction(plan, structLayouts, method, out calleesByIndex[index]))
            {
                Volatile.Write(ref failed, 1);
                loopState.Stop();
            }
        });
        return Volatile.Read(ref failed) == 0;
    }

    private static bool ValidateModulePreconditions(
        FastModulePlan plan,
        out Dictionary<string, StructLayoutInfo> structLayouts)
    {
        structLayouts = new Dictionary<string, StructLayoutInfo>(plan.OrderedStructs.Length, StringComparer.Ordinal);
        if (plan.OverloadedNames.Count > 0)
            return false;
        foreach (var unit in plan.Units)
        {
            if (!ValidateUnitDeclarations(unit))
                return false;
        }
        if (!TryComputeStructLayouts(plan, structLayouts))
            return false;
        foreach (var method in plan.OrderedFunctions)
        {
            if (!ValidateMethodSignature(plan, method))
                return false;
        }
        return true;
    }

    private static bool ValidateUnitDeclarations(FastCompilationUnit unit)
    {
        foreach (var structure in unit.TopLevelStructs)
        {
            if (!ValidateStructAttributes(structure.Attributes))
                return false;
        }
        foreach (var cls in unit.Classes)
        {
            if (cls.Fields.Length > 0 || HasAttributeName(cls.Attributes, "SkipLocalsInit"))
                return false;
            foreach (var nested in cls.NestedStructs)
            {
                if (!ValidateStructAttributes(nested.Attributes))
                    return false;
            }
        }
        return true;
    }

    private static bool ValidateStructAttributes(FastAttr[] attributes) =>
        !HasAttributeName(attributes, "StructLayout") &&
        !HasAttributeName(attributes, "InlineArray") &&
        !HasAttributeName(attributes, "SkipLocalsInit");

    private static bool HasAttributeName(FastAttr[] attributes, string expected)
    {
        foreach (var attr in attributes)
        {
            var name = attr.Name;
            if (string.Equals(name, expected, StringComparison.Ordinal) ||
                (name.Length == expected.Length + 9 &&
                    name.StartsWith(expected, StringComparison.Ordinal) &&
                    name.EndsWith("Attribute", StringComparison.Ordinal)))
            {
                return true;
            }
        }
        return false;
    }

    private static bool TryComputeStructLayouts(
        FastModulePlan plan,
        Dictionary<string, StructLayoutInfo> layouts)
    {
        foreach (var structure in plan.OrderedStructs)
        {
            if (!ValidateStructAttributes(structure.Declaration.Attributes) || structure.Fields.Length == 0)
                return false;
            if (!TryComputeSingleStructLayout(structure, layouts, out var info))
                return false;
            layouts[structure.Name] = info;
            layouts[structure.EmittedName] = info;
        }
        foreach (var structure in plan.StructsByName.Values)
        {
            if (layouts.ContainsKey(structure.Name))
                continue;
            if (structure.Fields.Length == 0)
                return false;
            if (!TryComputeSingleStructLayout(structure, layouts, out var info))
                return false;
            layouts[structure.Name] = info;
            layouts[structure.EmittedName] = info;
        }
        return true;
    }

    private static bool TryComputeSingleStructLayout(
        FastStructSymbol structure,
        Dictionary<string, StructLayoutInfo> layouts,
        out StructLayoutInfo info)
    {
        var offset = 0;
        var maxAlign = 1;
        var containsPointer = false;
        foreach (var field in structure.Fields)
        {
            if (field.Type.IsReadOnlySpan || !TryGetTypeLayout(field.Type, layouts, out var fieldSize, out var fieldAlign))
            {
                info = default;
                return false;
            }
            if (TypeCanHoldPointer(field.Type, layouts))
                containsPointer = true;
            if (fieldAlign > maxAlign)
                maxAlign = fieldAlign;
            offset = AlignUp(offset, fieldAlign) + fieldSize;
        }
        var totalSize = AlignUp(offset, maxAlign);
        info = new StructLayoutInfo(totalSize, maxAlign, containsPointer);
        return totalSize > 0;
    }

    private static bool ValidateMethodSignature(FastModulePlan plan, FastMethodSymbol method)
    {
        if (HasAttributeName(method.Declaration.Attributes, "SkipLocalsInit"))
            return false;
        if (!method.IsExternal && method.Declaration.Body is null)
            return false;
        if (method.Kind == CudaFunctionKind.Global &&
            (method.ReturnType.IsPointer || method.ReturnType.Kind != FastPrimitiveKind.Void))
        {
            return false;
        }
        if (!IsValidReturnType(plan, method, method.ReturnType))
            return false;

        var seenParams = new HashSet<string>(method.Parameters.Length, StringComparer.Ordinal);
        foreach (var param in method.Parameters)
        {
            if (!seenParams.Add(param.Name) || !ValidateParameter(plan, method, param))
                return false;
        }
        return true;
    }

    private static bool ValidateParameter(FastModulePlan plan, FastMethodSymbol method, FastParamSymbol param)
    {
        if ((param.IsReadOnly || param.IsRestrict) && !param.Type.IsPointer)
            return false;
        if (!IsValidValueOrPointerType(plan, method, param.Type))
            return false;
        if (!method.IsExternal && param.RefKind == FastParamRefKind.Out)
            return false;
        if (method.Kind == CudaFunctionKind.Global)
        {
            if (param.RefKind != FastParamRefKind.None || param.Type.IsReadOnlySpan ||
                param.Type.Kind is FastPrimitiveKind.CudaUint3 or FastPrimitiveKind.CudaDim3)
            {
                return false;
            }
        }
        return true;
    }

    private static bool IsValidReturnType(FastModulePlan plan, FastMethodSymbol method, FastType type)
    {
        if (!type.IsPointer && type.Kind == FastPrimitiveKind.Void)
            return true;
        return !type.IsReadOnlySpan && IsValidValueOrPointerType(plan, method, type);
    }

    private static bool IsValidValueOrPointerType(FastModulePlan plan, FastMethodSymbol method, FastType type)
    {
        if (type.Kind == FastPrimitiveKind.None)
            return false;
        if (!type.IsPointer && type.Kind == FastPrimitiveKind.Void)
            return false;
        if (type.IsReadOnlySpan)
            return type.ElementType is not null && IsValidValueOrPointerType(plan, method, type.ElementType);
        if (type.Kind == FastPrimitiveKind.Struct)
            return TryResolveStruct(plan, type.StructName, out var structSym) && IsStructAccessibleFromMethod(structSym, method);
        return true;
    }

    private static bool IsStructAccessibleFromMethod(FastStructSymbol structSym, FastMethodSymbol method)
    {
        if (structSym.EffectiveAccessibility == FastAccessibility.Private ||
            !string.IsNullOrEmpty(structSym.ContainingClass))
        {
            return string.Equals(structSym.ContainingClass, method.ContainingClass, StringComparison.Ordinal) &&
                string.Equals(structSym.Namespace, method.Namespace, StringComparison.Ordinal);
        }
        return true;
    }

    private static bool HasCallCycle(FastModulePlan plan, HashSet<string>?[] calleesByIndex)
    {
        var functions = plan.OrderedFunctions;
        var indexByName = new Dictionary<string, int>(functions.Length, StringComparer.Ordinal);
        for (var index = 0; index < functions.Length; index++)
            indexByName[functions[index].Name] = index;

        var state = new byte[functions.Length];
        for (var index = 0; index < functions.Length; index++)
        {
            if (state[index] == 0 && VisitCallNode(index, indexByName, calleesByIndex, state))
                return true;
        }
        return false;
    }

    private static bool VisitCallNode(
        int index,
        Dictionary<string, int> indexByName,
        HashSet<string>?[] calleesByIndex,
        byte[] state)
    {
        state[index] = 1;
        var callees = calleesByIndex[index];
        if (callees is not null)
        {
            foreach (var calleeName in callees)
            {
                if (!indexByName.TryGetValue(calleeName, out var next))
                    continue;
                if (state[next] == 1)
                    return true;
                if (state[next] == 0 && VisitCallNode(next, indexByName, calleesByIndex, state))
                    return true;
            }
        }
        state[index] = 2;
        return false;
    }

    private static bool ValidateFunction(
        FastModulePlan plan,
        Dictionary<string, StructLayoutInfo> structLayouts,
        FastMethodSymbol method,
        out HashSet<string>? callees)
    {
        var validator = new FunctionValidator(plan, structLayouts, method);
        if (!validator.Validate())
        {
            callees = null;
            return false;
        }
        callees = validator.Callees;
        return true;
    }

    private static bool TryGetTypeLayout(
        FastType type,
        Dictionary<string, StructLayoutInfo> structLayouts,
        out int size,
        out int alignment)
    {
        if (type.IsPointer)
        {
            size = 8;
            alignment = 8;
            return true;
        }
        if (type.Kind == FastPrimitiveKind.Struct)
        {
            if (type.StructName is not null && structLayouts.TryGetValue(type.StructName, out var layout))
            {
                size = layout.Size;
                alignment = layout.Alignment;
                return true;
            }
            size = 0;
            alignment = 0;
            return false;
        }
        return TryGetPrimitiveLayout(type.Kind, out size, out alignment);
    }

    private static bool TryGetPrimitiveLayout(FastPrimitiveKind kind, out int size, out int alignment)
    {
        (size, alignment) = kind switch
        {
            FastPrimitiveKind.Bool or FastPrimitiveKind.SByte or FastPrimitiveKind.Byte => (1, 1),
            FastPrimitiveKind.Short or FastPrimitiveKind.UShort or FastPrimitiveKind.Char => (2, 2),
            FastPrimitiveKind.Int or FastPrimitiveKind.UInt or FastPrimitiveKind.Float => (4, 4),
            FastPrimitiveKind.Long or FastPrimitiveKind.ULong or FastPrimitiveKind.Double => (8, 8),
            FastPrimitiveKind.CudaUint3 or FastPrimitiveKind.CudaDim3 => (12, 4),
            _ => (0, 0)
        };
        return size != 0;
    }

    private static bool TryResolveStruct(FastModulePlan plan, string? name, out FastStructSymbol symbol)
    {
        if (string.IsNullOrEmpty(name))
        {
            symbol = null!;
            return false;
        }
        if (plan.StructsByName.TryGetValue(name, out symbol!))
            return true;
        foreach (var candidate in plan.OrderedStructs)
        {
            if (string.Equals(candidate.EmittedName, name, StringComparison.Ordinal))
            {
                symbol = candidate;
                return true;
            }
        }
        symbol = null!;
        return false;
    }

    private static bool AreSameType(FastModulePlan plan, FastType left, FastType right)
    {
        if (left.Kind != right.Kind || left.PointerDepth != right.PointerDepth)
            return false;
        if (left.Kind == FastPrimitiveKind.ReadOnlySpan)
        {
            return left.ElementType is not null &&
                right.ElementType is not null &&
                AreSameType(plan, left.ElementType, right.ElementType);
        }
        if (left.Kind != FastPrimitiveKind.Struct)
            return true;
        if (string.Equals(left.StructName, right.StructName, StringComparison.Ordinal))
            return true;
        return TryResolveStruct(plan, left.StructName, out var leftStruct) &&
            TryResolveStruct(plan, right.StructName, out var rightStruct) &&
            ReferenceEquals(leftStruct, rightStruct);
    }

    private static bool TypeCanHoldPointer(FastType type, Dictionary<string, StructLayoutInfo> structLayouts)
    {
        if (type.IsPointer || type.IsReadOnlySpan)
            return true;
        return type.Kind == FastPrimitiveKind.Struct &&
            type.StructName is not null &&
            structLayouts.TryGetValue(type.StructName, out var layout) &&
            layout.ContainsPointer;
    }

    private static bool ParamCanStorePointer(FastParamSymbol param, Dictionary<string, StructLayoutInfo> structLayouts)
    {
        if (param.RefKind is FastParamRefKind.Ref or FastParamRefKind.Out)
            return TypeCanHoldPointer(param.Type, structLayouts);
        if (param.RefKind == FastParamRefKind.None && param.Type.IsPointer && !param.IsReadOnly)
            return TypeCanHoldPointer(param.Type.Dereference(), structLayouts);
        return false;
    }

    private static bool TryResolveTypeRef(
        FastModulePlan plan,
        FastMethodSymbol method,
        FastTypeRef typeRef,
        bool hasSystemUsing,
        bool hasFunctionsUsing,
        out FastType type)
    {
        if (typeRef.IsReadOnlySpan)
        {
            if (!hasSystemUsing || typeRef.PointerDepth != 0 || typeRef.TypeArgument is null ||
                !TryResolveTypeRef(plan, method, typeRef.TypeArgument, hasSystemUsing, hasFunctionsUsing, out var elemType) ||
                elemType.IsPointer || elemType.IsReadOnlySpan || elemType.Kind == FastPrimitiveKind.Void)
            {
                type = null!;
                return false;
            }
            type = new FastType(FastPrimitiveKind.ReadOnlySpan, ElementType: elemType);
            return true;
        }
        if (typeRef.TypeArgument is not null)
        {
            type = null!;
            return false;
        }
        var kind = ResolvePrimitiveKind(typeRef.Name, hasSystemUsing, hasFunctionsUsing);
        if (kind != FastPrimitiveKind.None)
        {
            type = new FastType(kind, PointerDepth: typeRef.PointerDepth);
            return true;
        }
        if (TryResolveStruct(plan, typeRef.Name, out var structSym) && IsStructAccessibleFromMethod(structSym, method))
        {
            type = new FastType(FastPrimitiveKind.Struct, PointerDepth: typeRef.PointerDepth, StructName: structSym.EmittedName);
            return true;
        }
        type = null!;
        return false;
    }

    private static FastPrimitiveKind ResolvePrimitiveKind(string name, bool hasSystemUsing, bool hasFunctionsUsing) => name switch
    {
        "void" => FastPrimitiveKind.Void,
        "bool" => FastPrimitiveKind.Bool,
        "sbyte" => FastPrimitiveKind.SByte,
        "byte" => FastPrimitiveKind.Byte,
        "short" => FastPrimitiveKind.Short,
        "ushort" => FastPrimitiveKind.UShort,
        "char" => FastPrimitiveKind.Char,
        "int" => FastPrimitiveKind.Int,
        "uint" => FastPrimitiveKind.UInt,
        "long" => FastPrimitiveKind.Long,
        "ulong" => FastPrimitiveKind.ULong,
        "float" => FastPrimitiveKind.Float,
        "double" => FastPrimitiveKind.Double,
        "Boolean" when hasSystemUsing => FastPrimitiveKind.Bool,
        "SByte" when hasSystemUsing => FastPrimitiveKind.SByte,
        "Byte" when hasSystemUsing => FastPrimitiveKind.Byte,
        "Int16" when hasSystemUsing => FastPrimitiveKind.Short,
        "UInt16" when hasSystemUsing => FastPrimitiveKind.UShort,
        "Char" when hasSystemUsing => FastPrimitiveKind.Char,
        "Int32" when hasSystemUsing => FastPrimitiveKind.Int,
        "UInt32" when hasSystemUsing => FastPrimitiveKind.UInt,
        "Int64" when hasSystemUsing => FastPrimitiveKind.Long,
        "UInt64" when hasSystemUsing => FastPrimitiveKind.ULong,
        "Single" when hasSystemUsing => FastPrimitiveKind.Float,
        "Double" when hasSystemUsing => FastPrimitiveKind.Double,
        "uint3" when hasFunctionsUsing => FastPrimitiveKind.CudaUint3,
        "dim3" when hasFunctionsUsing => FastPrimitiveKind.CudaDim3,
        _ => FastPrimitiveKind.None
    };

    private static bool IsCSharpKeywordTypeName(string name) => name is
        "void" or "bool" or "sbyte" or "byte" or "short" or "ushort" or "char" or
        "int" or "uint" or "long" or "ulong" or "float" or "double";

    private static bool IsImplicitlyConvertible(FastModulePlan plan, in ExprInfo src, FastType target)
    {
        if (src.TypeName is not null)
            return false;
        if (AreSameType(plan, src.Type, target))
            return true;
        if (src.IsNullLiteral && target.IsPointer)
            return true;
        if (src.Type.IsPointer && target.IsPointer && target.PointerDepth == 1 && target.Kind == FastPrimitiveKind.Void)
            return true;
        if (src.IsStackAlloc && src.Type.PointerDepth == 1 && target.IsReadOnlySpan &&
            target.ElementType is not null && AreSameType(plan, src.Type.Dereference(), target.ElementType))
        {
            return true;
        }
        if (src.Type.IsPointer || target.IsPointer)
            return false;
        if (src.IsConstantInt && IsConstantIntConvertible(src.Type.Kind, src.ConstantIntValue, target.Kind))
            return true;
        return IsStandardNumericWidening(src.Type.Kind, target.Kind);
    }

    private static bool IsConstantIntConvertible(FastPrimitiveKind srcKind, long value, FastPrimitiveKind targetKind)
    {
        if (srcKind == FastPrimitiveKind.Long)
            return targetKind == FastPrimitiveKind.ULong && value >= 0;
        if (srcKind != FastPrimitiveKind.Int)
            return false;
        return targetKind switch
        {
            FastPrimitiveKind.SByte => value is >= sbyte.MinValue and <= sbyte.MaxValue,
            FastPrimitiveKind.Byte => value is >= byte.MinValue and <= byte.MaxValue,
            FastPrimitiveKind.Short => value is >= short.MinValue and <= short.MaxValue,
            FastPrimitiveKind.UShort => value is >= ushort.MinValue and <= ushort.MaxValue,
            FastPrimitiveKind.UInt => value is >= 0 and <= uint.MaxValue,
            FastPrimitiveKind.ULong => value >= 0,
            FastPrimitiveKind.Long => true,
            _ => false
        };
    }

    private static bool IsStandardNumericWidening(FastPrimitiveKind src, FastPrimitiveKind target) => src switch
    {
        FastPrimitiveKind.SByte => target is FastPrimitiveKind.Short or FastPrimitiveKind.Int or
            FastPrimitiveKind.Long or FastPrimitiveKind.Float or FastPrimitiveKind.Double,
        FastPrimitiveKind.Byte => target is FastPrimitiveKind.Short or FastPrimitiveKind.UShort or
            FastPrimitiveKind.Int or FastPrimitiveKind.UInt or FastPrimitiveKind.Long or
            FastPrimitiveKind.ULong or FastPrimitiveKind.Float or FastPrimitiveKind.Double,
        FastPrimitiveKind.Short => target is FastPrimitiveKind.Int or FastPrimitiveKind.Long or
            FastPrimitiveKind.Float or FastPrimitiveKind.Double,
        FastPrimitiveKind.UShort => target is FastPrimitiveKind.Int or FastPrimitiveKind.UInt or
            FastPrimitiveKind.Long or FastPrimitiveKind.ULong or FastPrimitiveKind.Float or
            FastPrimitiveKind.Double,
        FastPrimitiveKind.Char => target is FastPrimitiveKind.UShort or FastPrimitiveKind.Int or
            FastPrimitiveKind.UInt or FastPrimitiveKind.Long or FastPrimitiveKind.ULong or
            FastPrimitiveKind.Float or FastPrimitiveKind.Double,
        FastPrimitiveKind.Int => target is FastPrimitiveKind.Long or FastPrimitiveKind.Float or
            FastPrimitiveKind.Double,
        FastPrimitiveKind.UInt => target is FastPrimitiveKind.Long or FastPrimitiveKind.ULong or
            FastPrimitiveKind.Float or FastPrimitiveKind.Double,
        FastPrimitiveKind.Long or FastPrimitiveKind.ULong => target is FastPrimitiveKind.Float or
            FastPrimitiveKind.Double,
        FastPrimitiveKind.Float => target == FastPrimitiveKind.Double,
        _ => false
    };

    private static bool TryPromoteBinaryNumeric(in ExprInfo left, in ExprInfo right, out FastType resultType)
    {
        if (!left.Type.IsNumeric || !right.Type.IsNumeric)
        {
            resultType = null!;
            return false;
        }
        var lk = left.Type.Kind;
        var rk = right.Type.Kind;
        if (lk == FastPrimitiveKind.Double || rk == FastPrimitiveKind.Double)
        {
            resultType = FastType.DoubleType;
            return true;
        }
        if (lk == FastPrimitiveKind.Float || rk == FastPrimitiveKind.Float)
        {
            resultType = FastType.FloatType;
            return true;
        }
        return TryPromoteBinaryInteger(left, right, out resultType);
    }

    private static bool TryPromoteBinaryInteger(in ExprInfo left, in ExprInfo right, out FastType resultType)
    {
        var lk = left.Type.Kind;
        var rk = right.Type.Kind;
        if (lk == FastPrimitiveKind.ULong || rk == FastPrimitiveKind.ULong)
        {
            var other = lk == FastPrimitiveKind.ULong ? right : left;
            if (other.Type.IsSignedInteger &&
                (!other.IsConstantInt || !IsConstantIntConvertible(other.Type.Kind, other.ConstantIntValue, FastPrimitiveKind.ULong)))
            {
                resultType = null!;
                return false;
            }
            resultType = FastType.ULongType;
            return true;
        }
        if (lk == FastPrimitiveKind.Long || rk == FastPrimitiveKind.Long)
        {
            resultType = FastType.LongType;
            return true;
        }
        if (lk == FastPrimitiveKind.UInt || rk == FastPrimitiveKind.UInt)
        {
            var other = lk == FastPrimitiveKind.UInt ? right : left;
            resultType = other.Type.IsSignedInteger &&
                (!other.IsConstantInt || !IsConstantIntConvertible(other.Type.Kind, other.ConstantIntValue, FastPrimitiveKind.UInt))
                ? FastType.LongType
                : FastType.UIntType;
            return true;
        }
        resultType = FastType.IntType;
        return true;
    }

    private static bool TryPromoteUnaryNumeric(FastTokenKind op, FastType operandType, out FastType resultType)
    {
        if (op == FastTokenKind.Tilde)
        {
            if (!operandType.IsInteger)
            {
                resultType = null!;
                return false;
            }
            resultType = operandType.Kind is FastPrimitiveKind.UInt or FastPrimitiveKind.Long or FastPrimitiveKind.ULong
                ? operandType
                : FastType.IntType;
            return true;
        }
        if (!operandType.IsNumeric)
        {
            resultType = null!;
            return false;
        }
        if (op == FastTokenKind.Minus && operandType.Kind == FastPrimitiveKind.ULong)
        {
            resultType = null!;
            return false;
        }
        if (op == FastTokenKind.Minus && operandType.Kind == FastPrimitiveKind.UInt)
        {
            resultType = FastType.LongType;
            return true;
        }
        resultType = operandType.Kind is FastPrimitiveKind.Int or FastPrimitiveKind.UInt or
            FastPrimitiveKind.Long or FastPrimitiveKind.ULong or FastPrimitiveKind.Float or FastPrimitiveKind.Double
            ? operandType
            : FastType.IntType;
        return true;
    }

    private static bool TryFoldConstantBinaryInt(
        FastTokenKind op,
        FastPrimitiveKind resultKind,
        long left,
        long right,
        out long result)
    {
        result = 0;
        if (op is FastTokenKind.Slash or FastTokenKind.Percent && right == 0)
            return false;
        try
        {
            if (resultKind == FastPrimitiveKind.Int)
            {
                result = FoldInt32Binary(op, checked((int)left), checked((int)right));
                return true;
            }
            if (resultKind == FastPrimitiveKind.UInt && left >= 0 && right >= 0)
            {
                result = FoldUInt32Binary(op, checked((uint)left), checked((uint)right));
                return true;
            }
            result = FoldInt64Binary(op, left, right);
            return true;
        }
        catch (OverflowException)
        {
            return false;
        }
    }

    private static int FoldInt32Binary(FastTokenKind op, int left, int right) => op switch
    {
        FastTokenKind.Plus => checked(left + right),
        FastTokenKind.Minus => checked(left - right),
        FastTokenKind.Star => checked(left * right),
        FastTokenKind.Slash => checked(left / right),
        FastTokenKind.Percent => checked(left % right),
        FastTokenKind.Amp => left & right,
        FastTokenKind.Pipe => left | right,
        FastTokenKind.Caret => left ^ right,
        FastTokenKind.Shl => left << right,
        FastTokenKind.Shr => left >> right,
        FastTokenKind.UShr => left >>> right,
        _ => throw new OverflowException()
    };

    private static uint FoldUInt32Binary(FastTokenKind op, uint left, uint right) => op switch
    {
        FastTokenKind.Plus => checked(left + right),
        FastTokenKind.Minus => checked(left - right),
        FastTokenKind.Star => checked(left * right),
        FastTokenKind.Slash => checked(left / right),
        FastTokenKind.Percent => checked(left % right),
        FastTokenKind.Amp => left & right,
        FastTokenKind.Pipe => left | right,
        FastTokenKind.Caret => left ^ right,
        FastTokenKind.Shl => left << (int)right,
        FastTokenKind.Shr => left >> (int)right,
        FastTokenKind.UShr => left >>> (int)right,
        _ => throw new OverflowException()
    };

    private static long FoldInt64Binary(FastTokenKind op, long left, long right) => op switch
    {
        FastTokenKind.Plus => checked(left + right),
        FastTokenKind.Minus => checked(left - right),
        FastTokenKind.Star => checked(left * right),
        FastTokenKind.Slash => checked(left / right),
        FastTokenKind.Percent => checked(left % right),
        FastTokenKind.Amp => left & right,
        FastTokenKind.Pipe => left | right,
        FastTokenKind.Caret => left ^ right,
        FastTokenKind.Shl => left << (int)right,
        FastTokenKind.Shr => left >> (int)right,
        FastTokenKind.UShr => left >>> (int)right,
        _ => throw new OverflowException()
    };

    private static bool TryFoldConstantBinaryULong(
        FastTokenKind op,
        ulong left,
        in ExprInfo right,
        out ulong result)
    {
        result = 0;
        if (op is FastTokenKind.Shl or FastTokenKind.Shr or FastTokenKind.UShr)
        {
            if (!right.IsConstantInt)
                return false;
            var shift = (int)right.ConstantIntValue;
            result = op switch
            {
                FastTokenKind.Shl => left << shift,
                FastTokenKind.Shr => left >> shift,
                FastTokenKind.UShr => left >>> shift,
                _ => 0UL
            };
            return true;
        }
        if (!TryGetConstantULong(right, out var rightU))
            return false;
        if (op is FastTokenKind.Slash or FastTokenKind.Percent && rightU == 0)
            return false;
        try
        {
            result = op switch
            {
                FastTokenKind.Plus => checked(left + rightU),
                FastTokenKind.Minus => checked(left - rightU),
                FastTokenKind.Star => checked(left * rightU),
                FastTokenKind.Slash => left / rightU,
                FastTokenKind.Percent => left % rightU,
                FastTokenKind.Amp => left & rightU,
                FastTokenKind.Pipe => left | rightU,
                FastTokenKind.Caret => left ^ rightU,
                _ => throw new OverflowException()
            };
            return true;
        }
        catch (OverflowException)
        {
            return false;
        }
    }

    private static bool TryFoldConstantBinaryFloat(
        FastTokenKind op,
        FastPrimitiveKind resultKind,
        double left,
        double right,
        out double result)
    {
        result = 0.0;
        if (resultKind == FastPrimitiveKind.Float)
        {
            var lf = (float)left;
            var rf = (float)right;
            result = op switch
            {
                FastTokenKind.Plus => lf + rf,
                FastTokenKind.Minus => lf - rf,
                FastTokenKind.Star => lf * rf,
                FastTokenKind.Slash => lf / rf,
                FastTokenKind.Percent => lf % rf,
                _ => double.NaN
            };
            return op is FastTokenKind.Plus or FastTokenKind.Minus or FastTokenKind.Star or FastTokenKind.Slash or FastTokenKind.Percent;
        }
        result = op switch
        {
            FastTokenKind.Plus => left + right,
            FastTokenKind.Minus => left - right,
            FastTokenKind.Star => left * right,
            FastTokenKind.Slash => left / right,
            FastTokenKind.Percent => left % right,
            _ => double.NaN
        };
        return op is FastTokenKind.Plus or FastTokenKind.Minus or FastTokenKind.Star or FastTokenKind.Slash or FastTokenKind.Percent;
    }

    private static bool TryGetConstantULong(in ExprInfo info, out ulong value)
    {
        if (info.IsConstantULong)
        {
            value = info.ConstantULongValue;
            return true;
        }
        if (info.IsConstantInt && info.ConstantIntValue >= 0)
        {
            value = (ulong)info.ConstantIntValue;
            return true;
        }
        value = 0;
        return false;
    }

    private static bool TryGetConstantDouble(in ExprInfo info, out double value)
    {
        if (info.IsConstantFloat)
        {
            value = info.ConstantDoubleValue;
            return true;
        }
        if (info.IsConstantInt)
        {
            value = info.ConstantIntValue;
            return true;
        }
        if (info.IsConstantULong)
        {
            value = info.ConstantULongValue;
            return true;
        }
        value = 0.0;
        return false;
    }

    private static bool IsConstantIntInTargetRange(long value, FastPrimitiveKind kind) => kind switch
    {
        FastPrimitiveKind.SByte => value is >= sbyte.MinValue and <= sbyte.MaxValue,
        FastPrimitiveKind.Byte => value is >= byte.MinValue and <= byte.MaxValue,
        FastPrimitiveKind.Short => value is >= short.MinValue and <= short.MaxValue,
        FastPrimitiveKind.UShort or FastPrimitiveKind.Char => value is >= ushort.MinValue and <= ushort.MaxValue,
        FastPrimitiveKind.Int => value is >= int.MinValue and <= int.MaxValue,
        FastPrimitiveKind.UInt => value is >= 0 and <= uint.MaxValue,
        FastPrimitiveKind.Long => true,
        FastPrimitiveKind.ULong => value >= 0,
        _ => false
    };

    private static bool IsConstantULongInTargetRange(ulong value, FastPrimitiveKind kind) => kind switch
    {
        FastPrimitiveKind.SByte => value <= (ulong)sbyte.MaxValue,
        FastPrimitiveKind.Byte => value <= byte.MaxValue,
        FastPrimitiveKind.Short => value <= (ulong)short.MaxValue,
        FastPrimitiveKind.UShort or FastPrimitiveKind.Char => value <= ushort.MaxValue,
        FastPrimitiveKind.Int => value <= int.MaxValue,
        FastPrimitiveKind.UInt => value <= uint.MaxValue,
        FastPrimitiveKind.Long => value <= long.MaxValue,
        FastPrimitiveKind.ULong => true,
        _ => false
    };

    private static bool IsConstantFloatInTargetRange(double value, FastPrimitiveKind kind)
    {
        if (!double.IsFinite(value))
            return false;
        return kind switch
        {
            FastPrimitiveKind.SByte => value > -129.0 && value < 128.0,
            FastPrimitiveKind.Byte => value > -1.0 && value < 256.0,
            FastPrimitiveKind.Short => value > -32769.0 && value < 32768.0,
            FastPrimitiveKind.UShort or FastPrimitiveKind.Char => value > -1.0 && value < 65536.0,
            FastPrimitiveKind.Int => value > -2147483649.0 && value < 2147483648.0,
            FastPrimitiveKind.UInt => value > -1.0 && value < 4294967296.0,
            FastPrimitiveKind.Long => Math.Abs(value) < 9223372036854775808.0,
            FastPrimitiveKind.ULong => value > -1.0 && value < 9223372036854775808.0,
            _ => false
        };
    }

    private static int GetIntegerBitWidth(FastPrimitiveKind kind) => kind switch
    {
        FastPrimitiveKind.SByte or FastPrimitiveKind.Byte => 8,
        FastPrimitiveKind.Short or FastPrimitiveKind.UShort or FastPrimitiveKind.Char => 16,
        FastPrimitiveKind.Int or FastPrimitiveKind.UInt => 32,
        FastPrimitiveKind.Long or FastPrimitiveKind.ULong => 64,
        _ => 0
    };

    private static int AlignUp(int value, int alignment) =>
        alignment <= 1 ? value : (value + alignment - 1) / alignment * alignment;

    private readonly record struct StructLayoutInfo(int Size, int Alignment, bool ContainsPointer);

    private readonly record struct StmtFlow(
        bool AlwaysReturns,
        bool AlwaysTerminatesSection,
        bool AlwaysExitsBlock = false,
        bool MayBreakCurrentLoop = false,
        bool MayContinueCurrentLoop = false);

    private readonly record struct ExprInfo(
        FastType Type,
        bool IsNullLiteral = false,
        bool IsConstantInt = false,
        long ConstantIntValue = 0,
        bool IsConstantULong = false,
        ulong ConstantULongValue = 0,
        bool IsConstantFloat = false,
        double ConstantDoubleValue = 0.0,
        bool IsConstantBool = false,
        bool ConstantBoolValue = false,
        bool IsConstantNonInt = false,
        bool IsSignExtendedCast = false,
        bool IsLValue = false,
        bool IsImmutableLValue = false,
        bool IsValidAtomicTarget = false,
        bool IsReadOnlyPointer = false,
        bool IsGlobalPointer = false,
        bool IsGlobalMemoryLocation = false,
        bool IsAddressThreadVarying = false,
        bool IsThreadVarying = false,
        bool IsIntraBlockVarying = false,
        bool MayBeThreadVarying = false,
        bool MayBeIntraBlockVarying = false,
        bool PointsToLocal = false,
        bool IsStackAlloc = false,
        int LocalTargetScope = -1,
        bool LocationPointsToLocal = false,
        int LocationLocalScope = -1,
        int BoundedLength = -1,
        long BoundedOffset = 0,
        int BoundedElemSize = 0,
        int BaseAlignment = 0,
        long ByteOffset = 0,
        bool HasAlignment = false,
        int LocationBaseAlignment = 0,
        long LocationByteOffset = 0,
        bool LocationHasAlignment = false,
        string? TypeName = null);

    private readonly record struct VarState(
        bool IsAssigned,
        HashSet<string>? AssignedFields,
        bool IsReadOnlyPointee,
        bool IsGlobalPointer,
        bool PointsToLocal,
        bool IsStackAlloc,
        int LocalTargetScope,
        bool IsDangling,
        int BoundedLength,
        long BoundedOffset,
        int BoundedElemSize,
        int BaseAlignment,
        long ByteOffset,
        bool HasAlignment,
        bool IsThreadVarying,
        bool IsIntraBlockVarying,
        bool MayBeThreadVarying,
        bool MayBeIntraBlockVarying,
        bool IsCanonicalSingleThreadIndex);

    private sealed class ScopeFrame
    {
        public List<string> Declared { get; } = [];
        public HashSet<string>? DescendantDeclared { get; set; }
        public HashSet<string>? ReferencedSimpleNames { get; set; }
    }

    private sealed class VarEntry(
        string name,
        FastType type,
        bool isParameter,
        FastParamRefKind paramRefKind,
        bool isConst,
        bool hasConstInt,
        long constIntValue,
        int scopeDepth)
    {
        public string Name { get; } = name;
        public FastType Type { get; } = type;
        public bool IsParameter { get; } = isParameter;
        public FastParamRefKind ParamRefKind { get; } = paramRefKind;
        public bool IsConst { get; } = isConst;
        public bool HasConstInt { get; } = hasConstInt;
        public long ConstIntValue { get; } = constIntValue;
        public bool HasConstULong { get; init; }
        public ulong ConstULongValue { get; init; }
        public bool HasConstFloat { get; init; }
        public double ConstDoubleValue { get; init; }
        public bool HasConstBool { get; init; }
        public bool ConstBoolValue { get; init; }
        public int ScopeDepth { get; } = scopeDepth;

        public bool IsRead { get; set; }
        public bool IsAssigned { get; set; }
        public HashSet<string>? AssignedFields { get; set; }
        public bool IsReadOnlyPointee { get; set; }
        public bool IsGlobalPointer { get; set; }
        public bool PointsToLocal { get; set; }
        public bool IsStackAlloc { get; set; }
        public int LocalTargetScope { get; set; } = -1;
        public bool IsDangling { get; set; }
        public int BoundedLength { get; set; } = -1;
        public long BoundedOffset { get; set; }
        public int BoundedElemSize { get; set; }
        public int BaseAlignment { get; set; }
        public long ByteOffset { get; set; }
        public bool HasAlignment { get; set; }
        public bool IsThreadVarying { get; set; }
        public bool IsIntraBlockVarying { get; set; }
        public bool MayBeThreadVarying { get; set; }
        public bool MayBeIntraBlockVarying { get; set; }
        public bool IsCanonicalSingleThreadIndex { get; set; }

        public VarState Capture() => new(
            IsAssigned,
            AssignedFields is null ? null : new HashSet<string>(AssignedFields, StringComparer.Ordinal),
            IsReadOnlyPointee,
            IsGlobalPointer,
            PointsToLocal,
            IsStackAlloc,
            LocalTargetScope,
            IsDangling,
            BoundedLength,
            BoundedOffset,
            BoundedElemSize,
            BaseAlignment,
            ByteOffset,
            HasAlignment,
            IsThreadVarying,
            IsIntraBlockVarying,
            MayBeThreadVarying,
            MayBeIntraBlockVarying,
            IsCanonicalSingleThreadIndex);

        public void Restore(in VarState state)
        {
            IsAssigned = state.IsAssigned;
            AssignedFields = state.AssignedFields is null ? null : new HashSet<string>(state.AssignedFields, StringComparer.Ordinal);
            IsReadOnlyPointee = state.IsReadOnlyPointee;
            IsGlobalPointer = state.IsGlobalPointer;
            PointsToLocal = state.PointsToLocal;
            IsStackAlloc = state.IsStackAlloc;
            LocalTargetScope = state.LocalTargetScope;
            IsDangling = state.IsDangling;
            BoundedLength = state.BoundedLength;
            BoundedOffset = state.BoundedOffset;
            BoundedElemSize = state.BoundedElemSize;
            BaseAlignment = state.BaseAlignment;
            ByteOffset = state.ByteOffset;
            HasAlignment = state.HasAlignment;
            IsThreadVarying = state.IsThreadVarying;
            IsIntraBlockVarying = state.IsIntraBlockVarying;
            MayBeThreadVarying = state.MayBeThreadVarying;
            MayBeIntraBlockVarying = state.MayBeIntraBlockVarying;
            IsCanonicalSingleThreadIndex = state.IsCanonicalSingleThreadIndex;
        }

        public void JoinWith(in VarState other)
        {
            IsAssigned = IsAssigned && other.IsAssigned;
            AssignedFields = IntersectFields(AssignedFields, other.AssignedFields);
            IsReadOnlyPointee = IsReadOnlyPointee || other.IsReadOnlyPointee;
            IsGlobalPointer = IsGlobalPointer || other.IsGlobalPointer;
            PointsToLocal = PointsToLocal || other.PointsToLocal;
            IsStackAlloc = IsStackAlloc || other.IsStackAlloc;
            LocalTargetScope = Math.Max(LocalTargetScope, other.LocalTargetScope);
            IsDangling = IsDangling || other.IsDangling;
            JoinBoundsAndAlignment(other);
            IsThreadVarying = IsThreadVarying && other.IsThreadVarying;
            IsIntraBlockVarying = IsIntraBlockVarying && other.IsIntraBlockVarying;
            MayBeThreadVarying = MayBeThreadVarying || other.MayBeThreadVarying;
            MayBeIntraBlockVarying = MayBeIntraBlockVarying || other.MayBeIntraBlockVarying;
            IsCanonicalSingleThreadIndex = IsCanonicalSingleThreadIndex && other.IsCanonicalSingleThreadIndex;
        }

        private void JoinBoundsAndAlignment(in VarState other)
        {
            if (BoundedLength != other.BoundedLength ||
                BoundedOffset != other.BoundedOffset ||
                BoundedElemSize != other.BoundedElemSize)
            {
                BoundedLength = -1;
                BoundedOffset = 0;
                BoundedElemSize = 0;
            }
            if (!HasAlignment || !other.HasAlignment ||
                BaseAlignment != other.BaseAlignment ||
                ByteOffset != other.ByteOffset)
            {
                HasAlignment = false;
                BaseAlignment = 0;
                ByteOffset = 0;
            }
        }

        private static HashSet<string>? IntersectFields(HashSet<string>? left, HashSet<string>? right)
        {
            if (left is null || left.Count == 0 || right is null || right.Count == 0)
                return null;
            HashSet<string>? result = null;
            foreach (var item in left)
            {
                if (right.Contains(item))
                {
                    result ??= new HashSet<string>(StringComparer.Ordinal);
                    result.Add(item);
                }
            }
            return result;
        }
    }

    private sealed class FunctionValidator(
        FastModulePlan plan,
        Dictionary<string, StructLayoutInfo> structLayouts,
        FastMethodSymbol method)
    {
        private readonly Dictionary<string, VarEntry> activeVars = new(StringComparer.Ordinal);
        private readonly List<ScopeFrame> scopes = [];

        private int scopeDepth;
        private int loopDepth;
        private int switchDepth;
        private int switchLoopDepth;
        private bool isThreadGuarded;
        private bool inIntraBlockDivergent;
        private bool sawSyncThreads;
        private bool hasUnusedLocal;
        private long localStorageBytes;
        private long localStorageElements;

        public HashSet<string>? Callees { get; private set; }

        public bool Validate()
        {
            if (method.Declaration.Body is not { } body)
                return false;
            BindParameters();
            if (!TryValidateBlock(body, out var flow) || hasUnusedLocal)
                return false;
            if (localStorageBytes > SafeLocalStorageBytes || localStorageElements > SafeLocalStorageElements)
                return false;
            var isVoid = !method.ReturnType.IsPointer && method.ReturnType.Kind == FastPrimitiveKind.Void;
            return isVoid || flow.AlwaysReturns;
        }

        private void BindParameters()
        {
            var isGlobal = method.Kind == CudaFunctionKind.Global;
            foreach (var param in method.Parameters)
            {
                var entry = new VarEntry(
                    param.Name,
                    param.Type,
                    isParameter: true,
                    param.RefKind,
                    isConst: false,
                    hasConstInt: false,
                    constIntValue: 0,
                    scopeDepth: 0)
                {
                    IsAssigned = true,
                    IsReadOnlyPointee = param.IsReadOnly || param.Type.IsReadOnlySpan || param.Type.IsReadOnlyPointee,
                    IsGlobalPointer = isGlobal && param.Type.IsPointer
                };
                if (param.Type.IsPointer &&
                    TryGetTypeLayout(param.Type.Dereference(), structLayouts, out _, out var align))
                {
                    entry.HasAlignment = true;
                    entry.BaseAlignment = align;
                    entry.ByteOffset = 0;
                }
                activeVars[param.Name] = entry;
            }
        }

        private void PushScope()
        {
            scopeDepth++;
            scopes.Add(new ScopeFrame());
        }

        private bool PopScope()
        {
            var deadDepth = scopeDepth;
            var frame = scopes[^1];
            scopes.RemoveAt(scopes.Count - 1);
            var allLocalsRead = true;
            foreach (ref readonly var name in System.Runtime.InteropServices.CollectionsMarshal.AsSpan(frame.Declared))
            {
                if (activeVars.TryGetValue(name, out var entry) && !entry.IsParameter && !entry.IsRead)
                    allLocalsRead = false;
                activeVars.Remove(name);
            }
            if (!allLocalsRead)
                hasUnusedLocal = true;
            if (scopes.Count > 0)
                PropagateChildScope(scopes[^1], frame);
            foreach (var entry in activeVars.Values)
            {
                if (entry.PointsToLocal && entry.LocalTargetScope >= deadDepth)
                    entry.IsDangling = true;
            }
            scopeDepth--;
            return allLocalsRead;
        }

        private static void PropagateChildScope(ScopeFrame parent, ScopeFrame child)
        {
            if (child.Declared.Count > 0 || child.DescendantDeclared is { Count: > 0 })
            {
                parent.DescendantDeclared ??= new HashSet<string>(StringComparer.Ordinal);
                foreach (ref readonly var name in System.Runtime.InteropServices.CollectionsMarshal.AsSpan(child.Declared))
                    parent.DescendantDeclared.Add(name);
                if (child.DescendantDeclared is not null)
                {
                    foreach (var name in child.DescendantDeclared)
                        parent.DescendantDeclared.Add(name);
                }
            }
            if (child.ReferencedSimpleNames is { Count: > 0 })
            {
                parent.ReferencedSimpleNames ??= new HashSet<string>(StringComparer.Ordinal);
                foreach (var name in child.ReferencedSimpleNames)
                    parent.ReferencedSimpleNames.Add(name);
            }
        }

        private bool CanDeclareLocalName(string name)
        {
            if (activeVars.ContainsKey(name))
                return false;
            var current = scopes[^1];
            if (current.DescendantDeclared is not null && current.DescendantDeclared.Contains(name))
                return false;
            for (var index = 0; index < scopes.Count; index++)
            {
                if (scopes[index].ReferencedSimpleNames is { } referenced && referenced.Contains(name))
                    return false;
            }
            return true;
        }

        private void RecordReferencedSimpleName(string name)
        {
            if (scopes.Count == 0)
                return;
            var current = scopes[^1];
            current.ReferencedSimpleNames ??= new HashSet<string>(StringComparer.Ordinal);
            current.ReferencedSimpleNames.Add(name);
        }

        private void RecordTypeRefSimpleNames(FastTypeRef typeRef)
        {
            if (typeRef.IsReadOnlySpan)
            {
                RecordReferencedSimpleName("ReadOnlySpan");
                if (typeRef.TypeArgument is not null)
                    RecordTypeRefSimpleNames(typeRef.TypeArgument);
                return;
            }
            if (!IsCSharpKeywordTypeName(typeRef.Name))
                RecordReferencedSimpleName(typeRef.Name);
        }

        private bool TryResolveLocalTypeRef(FastTypeRef typeRef, out FastType type)
        {
            if (!TryResolveTypeRef(plan, method, typeRef, method.HasSystemUsing, method.HasFunctionsUsing, out type))
                return false;
            RecordTypeRefSimpleNames(typeRef);
            return true;
        }

        private Dictionary<string, VarState> CaptureSnapshot()
        {
            var snapshot = new Dictionary<string, VarState>(activeVars.Count, StringComparer.Ordinal);
            foreach (var (name, entry) in activeVars)
                snapshot[name] = entry.Capture();
            return snapshot;
        }

        private void RestoreSnapshot(Dictionary<string, VarState> snapshot)
        {
            foreach (var (name, state) in snapshot)
            {
                if (activeVars.TryGetValue(name, out var entry))
                    entry.Restore(state);
            }
        }

        private void JoinWithSnapshot(Dictionary<string, VarState> snapshot)
        {
            foreach (var (name, state) in snapshot)
            {
                if (activeVars.TryGetValue(name, out var entry))
                    entry.JoinWith(state);
            }
        }

        private bool TryValidateStmt(FastStmt stmt, out StmtFlow flow)
        {
            flow = default;
            switch (stmt)
            {
                case FastBlockStmt block:
                    return TryValidateBlock(block, out flow);
                case FastEmptyStmt:
                    return true;
                case FastLocalDeclStmt localDecl:
                    return TryValidateLocalDecl(localDecl);
                case FastExprStmt exprStmt:
                    return TryValidateExprStmt(exprStmt);
                case FastIfStmt ifStmt:
                    return TryValidateIf(ifStmt, out flow);
                case FastForStmt forStmt:
                    return TryValidateFor(forStmt, out flow);
                case FastWhileStmt whileStmt:
                    return TryValidateWhile(whileStmt, out flow);
                case FastDoWhileStmt doWhileStmt:
                    return TryValidateDoWhile(doWhileStmt, out flow);
                case FastSwitchStmt switchStmt:
                    return TryValidateSwitch(switchStmt, out flow);
                case FastReturnStmt returnStmt:
                    flow = new StmtFlow(AlwaysReturns: true, AlwaysTerminatesSection: true, AlwaysExitsBlock: true);
                    return TryValidateReturn(returnStmt);
                case FastBreakStmt:
                    var breaksSwitch = switchDepth > 0 && loopDepth == switchLoopDepth;
                    flow = new StmtFlow(
                        AlwaysReturns: false,
                        AlwaysTerminatesSection: breaksSwitch,
                        AlwaysExitsBlock: true,
                        MayBreakCurrentLoop: !breaksSwitch && loopDepth > 0);
                    return loopDepth > 0 || switchDepth > 0;
                case FastContinueStmt:
                    flow = new StmtFlow(
                        AlwaysReturns: false,
                        AlwaysTerminatesSection: switchDepth > 0 && loopDepth == switchLoopDepth,
                        AlwaysExitsBlock: true,
                        MayContinueCurrentLoop: loopDepth > 0);
                    return loopDepth > 0;
                default:
                    return false;
            }
        }

        private bool TryValidateBlock(FastBlockStmt block, out StmtFlow flow)
        {
            PushScope();
            var savedGuarded = isThreadGuarded;
            var savedDivergent = inIntraBlockDivergent;
            var endReachable = true;
            var alwaysReturns = false;
            var alwaysTerminates = false;
            var alwaysExitsBlock = false;
            var mayBreakLoop = false;
            var mayContinueLoop = false;

            foreach (var stmt in block.Statements)
            {
                if (!endReachable || !TryValidateStmt(stmt, out var stmtFlow))
                {
                    PopScope();
                    isThreadGuarded = savedGuarded;
                    inIntraBlockDivergent = savedDivergent;
                    flow = default;
                    return false;
                }
                alwaysReturns |= stmtFlow.AlwaysReturns;
                alwaysTerminates |= stmtFlow.AlwaysTerminatesSection;
                alwaysExitsBlock |= stmtFlow.AlwaysExitsBlock;
                mayBreakLoop |= stmtFlow.MayBreakCurrentLoop;
                mayContinueLoop |= stmtFlow.MayContinueCurrentLoop;
                if (stmtFlow.AlwaysExitsBlock)
                    endReachable = false;
                UpdateBlockGuardAfterExitIf(stmt);
            }

            isThreadGuarded = savedGuarded;
            inIntraBlockDivergent = savedDivergent;
            if (!PopScope())
            {
                flow = default;
                return false;
            }
            flow = new StmtFlow(alwaysReturns, alwaysTerminates, alwaysExitsBlock, mayBreakLoop, mayContinueLoop);
            return true;
        }

        private void UpdateBlockGuardAfterExitIf(FastStmt stmt)
        {
            if (stmt is not FastIfStmt { ElseBranch: null } ifStmt || !StmtAlwaysReturns(ifStmt.ThenBranch))
                return;
            if (method.Kind == CudaFunctionKind.Global && !isThreadGuarded &&
                IsSingleThreadDisqualifyingGuard(ifStmt.Condition))
            {
                isThreadGuarded = true;
            }
            if (IsPureIntraBlockVarying(ifStmt.Condition, mayBe: true))
                inIntraBlockDivergent = true;
        }

        private static bool StmtAlwaysReturns(FastStmt stmt) => stmt switch
        {
            FastReturnStmt => true,
            FastBlockStmt block when block.Statements.Length > 0 => StmtAlwaysReturns(block.Statements[^1]),
            FastIfStmt { ElseBranch: not null } ifStmt =>
                StmtAlwaysReturns(ifStmt.ThenBranch) && StmtAlwaysReturns(ifStmt.ElseBranch),
            _ => false
        };

        private bool TryValidateLocalDecl(FastLocalDeclStmt decl)
        {
            if (decl.Declarators.Length == 0)
                return false;
            if (decl.IsVar && (decl.IsConst || decl.Declarators.Length != 1))
                return false;

            FastType? explicitType = null;
            if (!decl.IsVar)
            {
                if (decl.Type is null || !TryResolveLocalTypeRef(decl.Type, out var resolved) ||
                    (!resolved.IsPointer && resolved.Kind == FastPrimitiveKind.Void))
                {
                    return false;
                }
                if (decl.IsConst && (resolved.IsPointer || resolved.IsReadOnlySpan ||
                    (!resolved.IsNumeric && resolved.Kind != FastPrimitiveKind.Bool)))
                {
                    return false;
                }
                explicitType = resolved;
            }

            foreach (var declarator in decl.Declarators)
            {
                if (!TryValidateDeclarator(declarator, explicitType, decl.IsConst, decl.IsVar))
                    return false;
            }
            return true;
        }

        private bool TryValidateDeclarator(
            FastVarDeclarator declarator,
            FastType? explicitType,
            bool isConst,
            bool isVar)
        {
            if (!CanDeclareLocalName(declarator.Name))
                return false;
            if (declarator.Initializer is null)
                return !isVar && !isConst && explicitType is not null && TryDeclareUninitializedLocal(declarator.Name, explicitType);

            if (!TryEvalExpr(declarator.Initializer, out var initInfo))
                return false;
            if (!CanDeclareLocalName(declarator.Name))
                return false;
            if (initInfo.TypeName is not null || (!initInfo.Type.IsPointer && initInfo.Type.Kind == FastPrimitiveKind.Void))
                return false;

            var declType = isVar ? initInfo.Type : explicitType!;
            if (isVar && initInfo.IsNullLiteral)
                return false;
            if (!IsImplicitlyConvertible(plan, initInfo, declType))
                return false;
            if (isConst && !IsConstScalar(initInfo))
                return false;

            var isCanonicalThreadIndex = !isConst && IsCanonicalSingleThreadIndex(declarator.Initializer, allowNegative: false);
            return RegisterInitializedLocal(declarator.Name, declType, isConst, initInfo, isCanonicalThreadIndex);
        }

        private bool TryDeclareUninitializedLocal(string name, FastType declType)
        {
            if (declType.IsReadOnlySpan)
                return false;
            if (!TrackNonStackallocLocalStorage(declType))
                return false;
            var entry = new VarEntry(name, declType, false, FastParamRefKind.None, false, false, 0, scopeDepth);
            SetDefaultPointerAlignment(entry, declType);
            AddLocalToScope(entry);
            return true;
        }

        private bool RegisterInitializedLocal(
            string name,
            FastType declType,
            bool isConst,
            in ExprInfo initInfo,
            bool isCanonicalThreadIndex)
        {
            if (!initInfo.IsStackAlloc && !TrackNonStackallocLocalStorage(declType))
                return false;
            var hasConstInt = isConst && declType.IsInteger && initInfo.IsConstantInt;
            var constULongVal = 0UL;
            var hasConstULong = isConst && declType.Kind is FastPrimitiveKind.UInt or FastPrimitiveKind.ULong &&
                TryGetConstantULong(initInfo, out constULongVal);
            var constDoubleVal = 0.0;
            var hasConstFloat = isConst && declType.IsFloatingPoint &&
                TryGetConstantDouble(initInfo, out constDoubleVal);
            if (hasConstFloat && declType.Kind == FastPrimitiveKind.Float)
                constDoubleVal = (float)constDoubleVal;
            var hasConstBool = isConst && IsBoolType(declType) && initInfo.IsConstantBool;
            var entry = new VarEntry(
                name, declType, false, FastParamRefKind.None, isConst, hasConstInt, initInfo.ConstantIntValue, scopeDepth)
            {
                HasConstULong = hasConstULong,
                ConstULongValue = hasConstULong ? constULongVal : 0,
                HasConstFloat = hasConstFloat,
                ConstDoubleValue = hasConstFloat ? constDoubleVal : 0.0,
                HasConstBool = hasConstBool,
                ConstBoolValue = hasConstBool && initInfo.ConstantBoolValue,
                IsAssigned = true,
                IsReadOnlyPointee = declType.IsReadOnlySpan || (declType.IsPointer && initInfo.IsReadOnlyPointer),
                IsGlobalPointer = declType.IsPointer && initInfo.IsGlobalPointer,
                PointsToLocal = initInfo.PointsToLocal,
                IsStackAlloc = initInfo.IsStackAlloc,
                LocalTargetScope = initInfo.LocalTargetScope,
                IsThreadVarying = initInfo.IsThreadVarying,
                IsIntraBlockVarying = initInfo.IsIntraBlockVarying,
                MayBeThreadVarying = initInfo.MayBeThreadVarying,
                MayBeIntraBlockVarying = initInfo.MayBeIntraBlockVarying,
                IsCanonicalSingleThreadIndex = isCanonicalThreadIndex
            };
            ApplyPointerFactsToEntry(entry, declType, initInfo);
            AddLocalToScope(entry);
            return true;
        }

        private void ApplyPointerFactsToEntry(VarEntry entry, FastType declType, in ExprInfo initInfo)
        {
            if (!declType.IsPointer && !declType.IsReadOnlySpan)
                return;
            if (initInfo.BoundedLength >= 0)
            {
                entry.BoundedLength = initInfo.BoundedLength;
                entry.BoundedOffset = initInfo.BoundedOffset;
                entry.BoundedElemSize = initInfo.BoundedElemSize;
            }
            if (initInfo.HasAlignment)
            {
                entry.HasAlignment = true;
                entry.BaseAlignment = initInfo.BaseAlignment;
                entry.ByteOffset = initInfo.ByteOffset;
            }
            else
            {
                SetDefaultPointerAlignment(entry, declType);
            }
        }

        private void SetDefaultPointerAlignment(VarEntry entry, FastType declType)
        {
            if (declType.IsPointer && TryGetTypeLayout(declType.Dereference(), structLayouts, out _, out var align))
            {
                entry.HasAlignment = true;
                entry.BaseAlignment = align;
                entry.ByteOffset = 0;
            }
        }

        private void AddLocalToScope(VarEntry entry)
        {
            activeVars[entry.Name] = entry;
            scopes[^1].Declared.Add(entry.Name);
        }

        private bool TrackNonStackallocLocalStorage(FastType type)
        {
            if (type.IsPointer || type.IsReadOnlySpan || type.Kind != FastPrimitiveKind.Struct)
                return true;
            if (!TryGetTypeLayout(type, structLayouts, out var size, out _))
                return false;
            if (size > ScalarRegisterSizeLimit)
            {
                localStorageBytes += size;
                localStorageElements += 1;
            }
            return localStorageBytes <= SafeLocalStorageBytes && localStorageElements <= SafeLocalStorageElements;
        }

        private bool TryValidateExprStmt(FastExprStmt stmt) =>
            IsValidStatementExpression(stmt.Expression) && TryEvalExpr(stmt.Expression, out _);

        private static bool IsValidStatementExpression(FastExpr expr) => expr switch
        {
            FastAssignExpr => true,
            FastCallExpr => true,
            FastUnaryExpr { Operator: FastTokenKind.PlusPlus or FastTokenKind.MinusMinus } => true,
            _ => false
        };

        private bool TryValidateIf(FastIfStmt ifStmt, out StmtFlow flow)
        {
            flow = default;
            if (ifStmt.ThenBranch is FastEmptyStmt || ifStmt.ElseBranch is FastEmptyStmt)
                return false;
            if (!TryEvalExpr(ifStmt.Condition, out var condInfo) || !IsBoolType(condInfo.Type) || IsConstScalar(condInfo))
                return false;

            var savedGuarded = isThreadGuarded;
            var savedDivergent = inIntraBlockDivergent;
            var condMayDiverge = condInfo.MayBeIntraBlockVarying;
            var before = CaptureSnapshot();

            isThreadGuarded = savedGuarded || (method.Kind == CudaFunctionKind.Global && IsSingleThreadGuard(ifStmt.Condition));
            inIntraBlockDivergent = savedDivergent || condMayDiverge;
            if (!TryValidateStmt(ifStmt.ThenBranch, out var thenFlow))
                return false;

            if (ifStmt.ElseBranch is null)
            {
                isThreadGuarded = savedGuarded;
                inIntraBlockDivergent = savedDivergent;
                if (thenFlow.AlwaysReturns)
                    RestoreSnapshot(before);
                else
                    JoinWithSnapshot(before);
                flow = new StmtFlow(
                    AlwaysReturns: false,
                    AlwaysTerminatesSection: false,
                    AlwaysExitsBlock: false,
                    MayBreakCurrentLoop: thenFlow.MayBreakCurrentLoop,
                    MayContinueCurrentLoop: thenFlow.MayContinueCurrentLoop);
                return true;
            }

            return TryValidateIfElse(ifStmt, savedGuarded, savedDivergent, condMayDiverge, before, thenFlow, out flow);
        }

        private bool TryValidateIfElse(
            FastIfStmt ifStmt,
            bool savedGuarded,
            bool savedDivergent,
            bool condMayDiverge,
            Dictionary<string, VarState> before,
            StmtFlow thenFlow,
            out StmtFlow flow)
        {
            flow = default;
            var afterThen = CaptureSnapshot();
            RestoreSnapshot(before);

            isThreadGuarded = savedGuarded ||
                (method.Kind == CudaFunctionKind.Global && IsSingleThreadDisqualifyingGuard(ifStmt.Condition));
            inIntraBlockDivergent = savedDivergent || condMayDiverge;
            if (!TryValidateStmt(ifStmt.ElseBranch!, out var elseFlow))
                return false;

            isThreadGuarded = savedGuarded;
            inIntraBlockDivergent = savedDivergent;
            if (!thenFlow.AlwaysReturns && !elseFlow.AlwaysReturns)
                JoinWithSnapshot(afterThen);
            else if (elseFlow.AlwaysReturns && !thenFlow.AlwaysReturns)
                RestoreSnapshot(afterThen);

            flow = new StmtFlow(
                AlwaysReturns: thenFlow.AlwaysReturns && elseFlow.AlwaysReturns,
                AlwaysTerminatesSection: thenFlow.AlwaysTerminatesSection && elseFlow.AlwaysTerminatesSection,
                AlwaysExitsBlock: thenFlow.AlwaysExitsBlock && elseFlow.AlwaysExitsBlock,
                MayBreakCurrentLoop: thenFlow.MayBreakCurrentLoop || elseFlow.MayBreakCurrentLoop,
                MayContinueCurrentLoop: thenFlow.MayContinueCurrentLoop || elseFlow.MayContinueCurrentLoop);
            return true;
        }

        private bool TryValidateFor(FastForStmt forStmt, out StmtFlow flow)
        {
            flow = default;
            if (forStmt.Body is FastEmptyStmt)
                return false;
            PushScope();
            if (!TryValidateForHeader(forStmt, out var condMayDiverge, out var isUnconditional))
            {
                PopScope();
                return false;
            }

            var savedDivergent = inIntraBlockDivergent;
            var beforeBody = CaptureSnapshot();
            inIntraBlockDivergent = savedDivergent || condMayDiverge;
            loopDepth++;
            var bodyOk = TryValidateStmt(forStmt.Body, out var bodyFlow);
            if (bodyOk && forStmt.Incrementors.Length > 0 && bodyFlow.AlwaysExitsBlock && !bodyFlow.MayContinueCurrentLoop)
                bodyOk = false;
            if (bodyOk)
                bodyOk = TryValidateStatementExprList(forStmt.Incrementors);
            loopDepth--;
            inIntraBlockDivergent = savedDivergent;
            if (bodyOk)
            {
                JoinWithSnapshot(beforeBody);
                if (isUnconditional && !bodyFlow.MayBreakCurrentLoop)
                    flow = new StmtFlow(AlwaysReturns: true, AlwaysTerminatesSection: true, AlwaysExitsBlock: true);
            }
            var scopeOk = PopScope();
            return bodyOk && scopeOk;
        }

        private bool TryValidateForHeader(FastForStmt forStmt, out bool condMayDiverge, out bool isUnconditional)
        {
            condMayDiverge = false;
            isUnconditional = false;
            if (forStmt.Declaration is not null && !TryValidateLocalDecl(forStmt.Declaration))
                return false;
            if (!TryValidateStatementExprList(forStmt.Initializers))
                return false;
            if (forStmt.Condition is null)
            {
                isUnconditional = true;
                return true;
            }
            if (!TryEvalExpr(forStmt.Condition, out var condInfo) || !IsBoolType(condInfo.Type))
                return false;
            if (IsConstScalar(condInfo))
            {
                if (!condInfo.IsConstantBool || !condInfo.ConstantBoolValue)
                    return false;
                isUnconditional = true;
            }
            condMayDiverge = condInfo.MayBeIntraBlockVarying;
            return true;
        }

        private bool TryValidateStatementExprList(FastExpr[] expressions)
        {
            foreach (var expr in expressions)
            {
                if (!IsValidStatementExpression(expr) || !TryEvalExpr(expr, out _))
                    return false;
            }
            return true;
        }

        private bool TryValidateWhile(FastWhileStmt whileStmt, out StmtFlow flow)
        {
            flow = default;
            if (whileStmt.Body is FastEmptyStmt)
                return false;
            if (!TryEvalExpr(whileStmt.Condition, out var condInfo) || !IsBoolType(condInfo.Type))
                return false;
            var isAlwaysTrue = false;
            if (IsConstScalar(condInfo))
            {
                if (!condInfo.IsConstantBool || !condInfo.ConstantBoolValue)
                    return false;
                isAlwaysTrue = true;
            }

            var savedDivergent = inIntraBlockDivergent;
            var beforeBody = CaptureSnapshot();
            inIntraBlockDivergent = savedDivergent || condInfo.MayBeIntraBlockVarying;
            loopDepth++;
            var bodyOk = TryValidateStmt(whileStmt.Body, out var bodyFlow);
            loopDepth--;
            inIntraBlockDivergent = savedDivergent;
            if (!bodyOk)
                return false;
            JoinWithSnapshot(beforeBody);
            if (isAlwaysTrue && !bodyFlow.MayBreakCurrentLoop)
                flow = new StmtFlow(AlwaysReturns: true, AlwaysTerminatesSection: true, AlwaysExitsBlock: true);
            return true;
        }

        private bool TryValidateDoWhile(FastDoWhileStmt doWhileStmt, out StmtFlow flow)
        {
            flow = default;
            var beforeBody = CaptureSnapshot();
            var prevSawSync = sawSyncThreads;
            sawSyncThreads = false;
            loopDepth++;
            var bodyOk = TryValidateStmt(doWhileStmt.Body, out var bodyFlow);
            loopDepth--;
            var bodySawSync = sawSyncThreads;
            sawSyncThreads = prevSawSync || bodySawSync;
            if (!bodyOk || (bodyFlow.AlwaysExitsBlock && !bodyFlow.MayContinueCurrentLoop))
                return false;
            if (!TryEvalExpr(doWhileStmt.Condition, out var condInfo) || !IsBoolType(condInfo.Type))
                return false;
            if (bodySawSync && condInfo.MayBeIntraBlockVarying)
                return false;
            if (IsConstScalar(condInfo))
            {
                if (!condInfo.IsConstantBool)
                    return false;
                if (condInfo.ConstantBoolValue && !bodyFlow.MayBreakCurrentLoop)
                    flow = new StmtFlow(AlwaysReturns: true, AlwaysTerminatesSection: true, AlwaysExitsBlock: true);
            }
            JoinWithSnapshot(beforeBody);
            return true;
        }

        private bool TryValidateSwitch(FastSwitchStmt switchStmt, out StmtFlow flow)
        {
            flow = default;
            if (!TryEvalExpr(switchStmt.Expression, out var switchInfo) || !switchInfo.Type.IsInteger || IsConstScalar(switchInfo))
                return false;
            if (!TryValidateSwitchLabels(switchStmt, switchInfo.Type, out var hasDefault))
                return false;

            PushScope();
            var before = CaptureSnapshot();
            var savedSwitchLoopDepth = switchLoopDepth;
            switchDepth++;
            switchLoopDepth = loopDepth;
            var ok = TryValidateSwitchSections(switchStmt, switchInfo, hasDefault, before, out flow);
            switchDepth--;
            switchLoopDepth = savedSwitchLoopDepth;
            var scopeOk = PopScope();
            return ok && scopeOk;
        }

        private bool TryValidateSwitchLabels(FastSwitchStmt switchStmt, FastType switchType, out bool hasDefault)
        {
            hasDefault = false;
            var seenLabels = new HashSet<long>();
            foreach (var section in switchStmt.Sections)
            {
                if (section.Labels.Length == 0 || section.Statements.Length == 0)
                    return false;
                foreach (var label in section.Labels)
                {
                    if (label.IsDefault)
                    {
                        if (hasDefault)
                            return false;
                        hasDefault = true;
                        continue;
                    }
                    if (label.Value is null || !TryEvalExpr(label.Value, out var valInfo) ||
                        !valInfo.IsConstantInt || !IsImplicitlyConvertible(plan, valInfo, switchType) ||
                        !seenLabels.Add(valInfo.ConstantIntValue))
                    {
                        return false;
                    }
                }
            }
            return true;
        }

        private bool TryValidateSwitchSections(
            FastSwitchStmt switchStmt,
            in ExprInfo switchInfo,
            bool hasDefault,
            Dictionary<string, VarState> before,
            out StmtFlow flow)
        {
            flow = default;
            var savedGuarded = isThreadGuarded;
            var savedDivergent = inIntraBlockDivergent;
            var switchOnIntra = method.Kind == CudaFunctionKind.Global && !savedGuarded &&
                IsCanonicalSingleThreadIndex(switchStmt.Expression);
            Dictionary<string, VarState>? merged = hasDefault ? null : before;
            var allReturn = hasDefault && switchStmt.Sections.Length > 0;
            var mayBreakLoop = false;
            var mayContinueLoop = false;

            foreach (var section in switchStmt.Sections)
            {
                ResetSwitchScopedLocals();
                RestoreSnapshot(before);
                isThreadGuarded = savedGuarded || (switchOnIntra && section.Labels.Length == 1 && !section.Labels[0].IsDefault);
                inIntraBlockDivergent = savedDivergent || switchInfo.MayBeIntraBlockVarying;
                if (!TryValidateSwitchSectionBody(section, out var sectionFlow) || !sectionFlow.AlwaysTerminatesSection)
                    return false;
                allReturn &= sectionFlow.AlwaysReturns;
                mayBreakLoop |= sectionFlow.MayBreakCurrentLoop;
                mayContinueLoop |= sectionFlow.MayContinueCurrentLoop;
                if (!sectionFlow.AlwaysReturns)
                    merged = MergeSwitchSectionSnapshot(merged);
            }

            isThreadGuarded = savedGuarded;
            inIntraBlockDivergent = savedDivergent;
            if (merged is not null)
                RestoreSnapshot(merged);
            flow = new StmtFlow(allReturn, allReturn, allReturn, mayBreakLoop, mayContinueLoop);
            return true;
        }

        private bool TryValidateSwitchSectionBody(FastSwitchSection section, out StmtFlow flow)
        {
            var endReachable = true;
            var alwaysReturns = false;
            var alwaysTerminates = false;
            var alwaysExitsBlock = false;
            var mayBreakLoop = false;
            var mayContinueLoop = false;
            foreach (var stmt in section.Statements)
            {
                if (!endReachable || !TryValidateStmt(stmt, out var stmtFlow))
                {
                    flow = default;
                    return false;
                }
                alwaysReturns |= stmtFlow.AlwaysReturns;
                alwaysTerminates |= stmtFlow.AlwaysTerminatesSection;
                alwaysExitsBlock |= stmtFlow.AlwaysExitsBlock;
                mayBreakLoop |= stmtFlow.MayBreakCurrentLoop;
                mayContinueLoop |= stmtFlow.MayContinueCurrentLoop;
                if (stmtFlow.AlwaysExitsBlock)
                    endReachable = false;
            }
            flow = new StmtFlow(alwaysReturns, alwaysTerminates, alwaysExitsBlock, mayBreakLoop, mayContinueLoop);
            return true;
        }

        private void ResetSwitchScopedLocals()
        {
            foreach (ref readonly var name in System.Runtime.InteropServices.CollectionsMarshal.AsSpan(scopes[^1].Declared))
            {
                if (activeVars.TryGetValue(name, out var entry))
                {
                    entry.IsAssigned = false;
                    entry.AssignedFields = null;
                }
            }
        }

        private Dictionary<string, VarState> MergeSwitchSectionSnapshot(Dictionary<string, VarState>? merged)
        {
            if (merged is null)
                return CaptureSnapshot();
            JoinWithSnapshot(merged);
            return CaptureSnapshot();
        }

        private bool TryValidateReturn(FastReturnStmt returnStmt)
        {
            var isVoid = !method.ReturnType.IsPointer && method.ReturnType.Kind == FastPrimitiveKind.Void;
            if (isVoid)
                return returnStmt.Expression is null;
            if (returnStmt.Expression is null || !TryEvalExpr(returnStmt.Expression, out var retInfo))
                return false;
            if (!IsImplicitlyConvertible(plan, retInfo, method.ReturnType))
                return false;
            if (method.ReturnType.IsPointer)
            {
                if (retInfo.PointsToLocal || retInfo.IsStackAlloc)
                    return false;
                if (retInfo.IsReadOnlyPointer && !method.ReturnType.IsReadOnlyPointee)
                    return false;
            }
            return true;
        }

        private bool TryEvalExpr(
            FastExpr expr,
            out ExprInfo info,
            bool allowTypeName = false,
            bool isWriteTarget = false,
            bool isAddressOfOperand = false)
        {
            info = default;
            return expr switch
            {
                FastLiteralExpr lit => TryEvalLiteral(lit, out info),
                FastIdentExpr ident => TryEvalIdent(ident, allowTypeName, isWriteTarget, isAddressOfOperand, out info),
                FastMemberExpr member => TryEvalMember(member, isWriteTarget, isAddressOfOperand, out info),
                FastIndexExpr index => TryEvalIndex(index, out info),
                FastCallExpr call => TryEvalCall(call, out info),
                FastUnaryExpr unary => TryEvalUnary(unary, out info),
                FastBinaryExpr binary => TryEvalBinary(binary, out info),
                FastAssignExpr assign => TryEvalAssign(assign, out info),
                FastTernaryExpr ternary => TryEvalTernary(ternary, out info),
                FastCastExpr cast => TryEvalCast(cast, out info),
                FastParenExpr paren => TryEvalExpr(paren.Inner, out info, allowTypeName, isWriteTarget, isAddressOfOperand),
                FastDefaultExpr def => TryEvalDefault(def, out info),
                FastStackallocExpr alloc => TryEvalStackalloc(alloc, out info),
                _ => false
            };
        }

        private static bool TryEvalLiteral(FastLiteralExpr lit, out ExprInfo info)
        {
            switch (lit.Kind)
            {
                case FastLiteralKind.Bool:
                    info = new ExprInfo(FastType.BoolType, IsConstantBool: true, ConstantBoolValue: lit.BoolValue);
                    return true;
                case FastLiteralKind.Int:
                    info = new ExprInfo(FastType.IntType, IsConstantInt: true, ConstantIntValue: lit.SignedValue);
                    return true;
                case FastLiteralKind.UInt:
                    info = new ExprInfo(
                        FastType.UIntType,
                        IsConstantInt: true,
                        ConstantIntValue: (long)lit.UnsignedValue,
                        IsConstantULong: true,
                        ConstantULongValue: lit.UnsignedValue);
                    return true;
                case FastLiteralKind.Long:
                    info = new ExprInfo(FastType.LongType, IsConstantInt: true, ConstantIntValue: lit.SignedValue);
                    return true;
                case FastLiteralKind.ULong:
                    var fitsSigned = lit.UnsignedValue <= long.MaxValue;
                    info = new ExprInfo(
                        FastType.ULongType,
                        IsConstantInt: fitsSigned,
                        ConstantIntValue: fitsSigned ? (long)lit.UnsignedValue : 0,
                        IsConstantULong: true,
                        ConstantULongValue: lit.UnsignedValue);
                    return true;
                case FastLiteralKind.Float:
                    info = new ExprInfo(FastType.FloatType, IsConstantFloat: true, ConstantDoubleValue: lit.FloatValue);
                    return true;
                case FastLiteralKind.Double:
                    info = new ExprInfo(FastType.DoubleType, IsConstantFloat: true, ConstantDoubleValue: lit.DoubleValue);
                    return true;
                case FastLiteralKind.Char:
                    info = new ExprInfo(FastType.CharType, IsConstantInt: true, ConstantIntValue: lit.SignedValue);
                    return true;
                case FastLiteralKind.Null:
                    info = new ExprInfo(FastType.VoidType.MakePointer(), IsNullLiteral: true);
                    return true;
                default:
                    info = default;
                    return false;
            }
        }

        private bool TryEvalIdent(
            FastIdentExpr ident,
            bool allowTypeName,
            bool isWriteTarget,
            bool isAddressOfOperand,
            out ExprInfo info)
        {
            if (activeVars.TryGetValue(ident.Name, out var entry))
            {
                if (entry.IsDangling && !isWriteTarget)
                {
                    info = default;
                    return false;
                }
                if (!entry.IsAssigned && !isWriteTarget && !isAddressOfOperand)
                {
                    info = default;
                    return false;
                }
                if (!isWriteTarget)
                    entry.IsRead = true;
                info = BuildVarExprInfo(entry);
                return true;
            }
            return TryEvalBuiltInOrTypeIdent(ident.Name, allowTypeName, out info);
        }

        private static ExprInfo BuildVarExprInfo(VarEntry entry) => new(
            entry.Type,
            IsConstantInt: entry.IsConst && entry.HasConstInt,
            ConstantIntValue: entry.ConstIntValue,
            IsConstantULong: entry.IsConst && entry.HasConstULong,
            ConstantULongValue: entry.ConstULongValue,
            IsConstantFloat: entry.IsConst && entry.HasConstFloat,
            ConstantDoubleValue: entry.ConstDoubleValue,
            IsConstantBool: entry.IsConst && entry.HasConstBool,
            ConstantBoolValue: entry.ConstBoolValue,
            IsConstantNonInt: entry.IsConst && !entry.HasConstInt && !entry.HasConstULong && !entry.HasConstFloat && !entry.HasConstBool,
            IsLValue: !entry.IsConst,
            IsImmutableLValue: entry.IsConst || entry.ParamRefKind == FastParamRefKind.In || entry.Type.IsReadOnlySpan,
            IsReadOnlyPointer: entry.Type.IsPointer && entry.IsReadOnlyPointee,
            IsGlobalPointer: entry.Type.IsPointer && entry.IsGlobalPointer,
            IsThreadVarying: entry.IsThreadVarying,
            IsIntraBlockVarying: entry.IsIntraBlockVarying,
            MayBeThreadVarying: entry.MayBeThreadVarying,
            MayBeIntraBlockVarying: entry.MayBeIntraBlockVarying,
            PointsToLocal: entry.PointsToLocal,
            IsStackAlloc: entry.IsStackAlloc,
            LocalTargetScope: entry.LocalTargetScope,
            LocationPointsToLocal: true,
            LocationLocalScope: entry.ScopeDepth,
            BoundedLength: entry.BoundedLength,
            BoundedOffset: entry.BoundedOffset,
            BoundedElemSize: entry.BoundedElemSize,
            BaseAlignment: entry.BaseAlignment,
            ByteOffset: entry.ByteOffset,
            HasAlignment: entry.HasAlignment);

        private bool TryEvalBuiltInOrTypeIdent(string name, bool allowTypeName, out ExprInfo info)
        {
            if (method.HasStaticCudaCallsUsing && TryEvalCudaCoordinateIdent(name, out info))
            {
                RecordReferencedSimpleName(name);
                return true;
            }
            if (allowTypeName && IsKnownStaticTypeName(name))
            {
                if (!IsCSharpKeywordTypeName(name))
                    RecordReferencedSimpleName(name);
                info = new ExprInfo(FastType.VoidType, TypeName: name);
                return true;
            }
            info = default;
            return false;
        }

        private static bool TryEvalCudaCoordinateIdent(string name, out ExprInfo info)
        {
            switch (name)
            {
                case "threadIdx":
                    info = new ExprInfo(
                        FastType.CudaUint3Type,
                        IsImmutableLValue: true,
                        IsThreadVarying: true,
                        IsIntraBlockVarying: true,
                        MayBeThreadVarying: true,
                        MayBeIntraBlockVarying: true);
                    return true;
                case "blockIdx":
                    info = new ExprInfo(
                        FastType.CudaUint3Type,
                        IsImmutableLValue: true,
                        IsThreadVarying: true,
                        MayBeThreadVarying: true);
                    return true;
                case "blockDim":
                case "gridDim":
                    info = new ExprInfo(FastType.CudaDim3Type, IsImmutableLValue: true);
                    return true;
                default:
                    info = default;
                    return false;
            }
        }

        private bool IsKnownStaticTypeName(string name) => name switch
        {
            "double" or "float" or "sbyte" or "byte" or
            "short" or "ushort" or "char" or "int" or "uint" or "long" or "ulong" => true,
            "Math" or "MathF" or "BitConverter" or
            "Boolean" or "SByte" or "Byte" or "Int16" or "UInt16" or "Char" or
            "Int32" or "UInt32" or "Int64" or "UInt64" or "Single" or "Double" => method.HasSystemUsing,
            "CudaCalls" => method.HasFunctionsUsing,
            _ => false
        };

        private bool TryEvalMember(
            FastMemberExpr member,
            bool isWriteTarget,
            bool isAddressOfOperand,
            out ExprInfo info)
        {
            info = default;
            if (member.IsArrow)
                return TryEvalArrowMember(member, out info);
            if (!TryEvalExpr(member.Target, out var target, allowTypeName: true, isWriteTarget: isWriteTarget, isAddressOfOperand: isAddressOfOperand))
                return false;
            if (target.TypeName is not null)
                return TryEvalStaticMember(target.TypeName, member.MemberName, out info);
            return TryEvalValueMember(member, target, isWriteTarget, isAddressOfOperand, out info);
        }

        private bool TryEvalArrowMember(FastMemberExpr member, out ExprInfo info)
        {
            info = default;
            if (!TryEvalExpr(member.Target, out var target) ||
                target.Type.PointerDepth != 1 || target.Type.Kind != FastPrimitiveKind.Struct)
            {
                return false;
            }
            if (!CheckBoundedAccess(target, 0) ||
                !TryResolveStruct(plan, target.Type.StructName, out var structSym) ||
                !IsStructAccessibleFromMethod(structSym, method) ||
                !structSym.FieldsByName.TryGetValue(member.MemberName, out var field))
            {
                return false;
            }
            var isImmutable = target.IsReadOnlyPointer || field.IsReadOnly;
            info = new ExprInfo(
                field.Type,
                IsLValue: true,
                IsImmutableLValue: isImmutable,
                IsValidAtomicTarget: !isImmutable && !target.PointsToLocal && !target.IsStackAlloc,
                IsReadOnlyPointer: field.Type.IsPointer && target.IsReadOnlyPointer,
                IsGlobalPointer: field.Type.IsPointer && target.IsGlobalPointer,
                IsGlobalMemoryLocation: target.IsGlobalPointer,
                IsAddressThreadVarying: target.IsThreadVarying,
                IsThreadVarying: target.IsThreadVarying,
                IsIntraBlockVarying: target.IsIntraBlockVarying,
                MayBeThreadVarying: target.MayBeThreadVarying,
                MayBeIntraBlockVarying: target.MayBeIntraBlockVarying,
                LocationPointsToLocal: target.PointsToLocal || target.IsStackAlloc,
                LocationLocalScope: target.LocalTargetScope);
            return true;
        }

        private bool TryEvalValueMember(
            FastMemberExpr member,
            in ExprInfo target,
            bool isWriteTarget,
            bool isAddressOfOperand,
            out ExprInfo info)
        {
            info = default;
            if (target.Type.Kind is FastPrimitiveKind.CudaUint3 or FastPrimitiveKind.CudaDim3 && !target.Type.IsPointer)
            {
                if (member.MemberName is not ("x" or "y" or "z"))
                    return false;
                info = new ExprInfo(
                    FastType.UIntType,
                    IsImmutableLValue: true,
                    IsThreadVarying: target.IsThreadVarying,
                    IsIntraBlockVarying: target.IsIntraBlockVarying,
                    MayBeThreadVarying: target.MayBeThreadVarying,
                    MayBeIntraBlockVarying: target.MayBeIntraBlockVarying);
                return true;
            }
            if (target.Type.IsReadOnlySpan)
            {
                if (!string.Equals(member.MemberName, "Length", StringComparison.Ordinal))
                    return false;
                info = new ExprInfo(
                    FastType.IntType,
                    IsConstantInt: target.BoundedLength >= 0,
                    ConstantIntValue: target.BoundedLength >= 0 ? target.BoundedLength : 0,
                    IsImmutableLValue: true);
                return true;
            }
            return TryEvalStructFieldMember(member, target, isWriteTarget, isAddressOfOperand, out info);
        }

        private bool TryEvalStructFieldMember(
            FastMemberExpr member,
            in ExprInfo target,
            bool isWriteTarget,
            bool isAddressOfOperand,
            out ExprInfo info)
        {
            info = default;
            if (!target.Type.IsStruct ||
                !TryResolveStruct(plan, target.Type.StructName, out var structSym) ||
                !IsStructAccessibleFromMethod(structSym, method) ||
                !structSym.FieldsByName.TryGetValue(member.MemberName, out var field))
            {
                return false;
            }
            if (!isWriteTarget && !isAddressOfOperand &&
                UnwrapParens(member.Target) is FastIdentExpr rootIdent &&
                activeVars.TryGetValue(rootIdent.Name, out var entry) &&
                !entry.IsAssigned &&
                (entry.AssignedFields is null || !entry.AssignedFields.Contains(member.MemberName)))
            {
                return false;
            }
            var isImmutable = target.IsImmutableLValue || field.IsReadOnly;
            info = new ExprInfo(
                field.Type,
                IsLValue: target.IsLValue,
                IsImmutableLValue: isImmutable,
                IsValidAtomicTarget: target.IsValidAtomicTarget && !field.IsReadOnly,
                IsReadOnlyPointer: field.Type.IsPointer && target.IsImmutableLValue,
                IsGlobalPointer: field.Type.IsPointer && target.IsGlobalMemoryLocation,
                IsGlobalMemoryLocation: target.IsGlobalMemoryLocation,
                IsAddressThreadVarying: target.IsAddressThreadVarying,
                IsThreadVarying: target.IsThreadVarying,
                IsIntraBlockVarying: target.IsIntraBlockVarying,
                MayBeThreadVarying: target.MayBeThreadVarying,
                MayBeIntraBlockVarying: target.MayBeIntraBlockVarying,
                LocationPointsToLocal: target.LocationPointsToLocal,
                LocationLocalScope: target.LocationLocalScope);
            return true;
        }

        private static bool TryEvalStaticMember(string typeName, string memberName, out ExprInfo info)
        {
            info = default;
            if (string.Equals(typeName, "CudaCalls", StringComparison.Ordinal))
                return TryEvalCudaCoordinateIdent(memberName, out info);
            if (string.Equals(typeName, "Math", StringComparison.Ordinal) &&
                TryGetMathDoubleConstant(memberName, out var mathDouble))
            {
                info = new ExprInfo(FastType.DoubleType, IsConstantFloat: true, ConstantDoubleValue: mathDouble);
                return true;
            }
            if (string.Equals(typeName, "MathF", StringComparison.Ordinal) &&
                TryGetMathFloatConstant(memberName, out var mathFloat))
            {
                info = new ExprInfo(FastType.FloatType, IsConstantFloat: true, ConstantDoubleValue: mathFloat);
                return true;
            }
            if (typeName is "double" or "Double" && TryGetDoubleConstant(memberName, out var dblConst))
            {
                info = new ExprInfo(FastType.DoubleType, IsConstantFloat: true, ConstantDoubleValue: dblConst);
                return true;
            }
            if (typeName is "float" or "Single" && TryGetFloatConstant(memberName, out var fltConst))
            {
                info = new ExprInfo(FastType.FloatType, IsConstantFloat: true, ConstantDoubleValue: fltConst);
                return true;
            }
            return TryEvalIntegralBoundConstant(typeName, memberName, out info);
        }

        private static bool TryGetMathDoubleConstant(string name, out double value)
        {
            switch (name)
            {
                case "E":
                    value = Math.E;
                    return true;
                case "PI":
                    value = Math.PI;
                    return true;
                case "Tau":
                    value = Math.Tau;
                    return true;
                default:
                    value = 0.0;
                    return false;
            }
        }

        private static bool TryGetMathFloatConstant(string name, out float value)
        {
            switch (name)
            {
                case "E":
                    value = MathF.E;
                    return true;
                case "PI":
                    value = MathF.PI;
                    return true;
                case "Tau":
                    value = MathF.Tau;
                    return true;
                default:
                    value = 0.0f;
                    return false;
            }
        }

        private static bool TryGetDoubleConstant(string name, out double value)
        {
            switch (name)
            {
                case "Epsilon":
                    value = double.Epsilon;
                    return true;
                case "MaxValue":
                    value = double.MaxValue;
                    return true;
                case "MinValue":
                    value = double.MinValue;
                    return true;
                case "NaN":
                    value = double.NaN;
                    return true;
                case "NegativeInfinity":
                    value = double.NegativeInfinity;
                    return true;
                case "NegativeZero":
                    value = double.NegativeZero;
                    return true;
                case "PositiveInfinity":
                    value = double.PositiveInfinity;
                    return true;
                default:
                    value = 0.0;
                    return false;
            }
        }

        private static bool TryGetFloatConstant(string name, out float value)
        {
            switch (name)
            {
                case "Epsilon":
                    value = float.Epsilon;
                    return true;
                case "MaxValue":
                    value = float.MaxValue;
                    return true;
                case "MinValue":
                    value = float.MinValue;
                    return true;
                case "NaN":
                    value = float.NaN;
                    return true;
                case "NegativeInfinity":
                    value = float.NegativeInfinity;
                    return true;
                case "NegativeZero":
                    value = float.NegativeZero;
                    return true;
                case "PositiveInfinity":
                    value = float.PositiveInfinity;
                    return true;
                default:
                    value = 0.0f;
                    return false;
            }
        }

        private static bool TryEvalIntegralBoundConstant(string typeName, string memberName, out ExprInfo info)
        {
            info = default;
            if (memberName is not ("MinValue" or "MaxValue"))
                return false;
            var isMin = string.Equals(memberName, "MinValue", StringComparison.Ordinal);
            if (typeName is "ulong" or "UInt64")
            {
                info = isMin
                    ? new ExprInfo(FastType.ULongType, IsConstantInt: true, ConstantIntValue: 0, IsConstantULong: true, ConstantULongValue: 0)
                    : new ExprInfo(FastType.ULongType, IsConstantULong: true, ConstantULongValue: ulong.MaxValue);
                return true;
            }
            (FastType? type, long value) = typeName switch
            {
                "sbyte" or "SByte" => (FastType.SByteType, isMin ? sbyte.MinValue : sbyte.MaxValue),
                "byte" or "Byte" => (FastType.ByteType, isMin ? byte.MinValue : byte.MaxValue),
                "short" or "Int16" => (FastType.ShortType, isMin ? short.MinValue : short.MaxValue),
                "ushort" or "UInt16" => (FastType.UShortType, isMin ? ushort.MinValue : ushort.MaxValue),
                "char" or "Char" => (FastType.CharType, isMin ? char.MinValue : char.MaxValue),
                "int" or "Int32" => (FastType.IntType, isMin ? int.MinValue : int.MaxValue),
                "uint" or "UInt32" => (FastType.UIntType, isMin ? uint.MinValue : uint.MaxValue),
                "long" or "Int64" => (FastType.LongType, isMin ? long.MinValue : long.MaxValue),
                _ => (null, 0L)
            };
            if (type is null)
                return false;
            var isUInt = type.Kind == FastPrimitiveKind.UInt;
            info = new ExprInfo(
                type,
                IsConstantInt: true,
                ConstantIntValue: value,
                IsConstantULong: isUInt,
                ConstantULongValue: isUInt ? (ulong)value : 0);
            return true;
        }

        private bool TryEvalIndex(FastIndexExpr indexExpr, out ExprInfo info)
        {
            info = default;
            if (!TryEvalExpr(indexExpr.Target, out var target) || !TryEvalExpr(indexExpr.Index, out var idx) ||
                !idx.Type.IsInteger || (idx.IsConstantInt && !CheckBoundedAccess(target, idx.ConstantIntValue)))
            {
                return false;
            }
            if (target.Type.IsReadOnlySpan)
                return TryEvalReadOnlySpanIndex(target, idx, out info);
            if (!target.Type.IsPointer || (target.Type.PointerDepth == 1 && target.Type.Kind == FastPrimitiveKind.Void))
                return false;
            return TryEvalPointerIndex(target, idx, out info);
        }

        private bool TryEvalReadOnlySpanIndex(in ExprInfo target, in ExprInfo idx, out ExprInfo info)
        {
            info = default;
            if (target.Type.ElementType is null || !IsImplicitlyConvertible(plan, idx, FastType.IntType))
                return false;
            info = CombineFlowFlags(target.Type.ElementType, target, idx, false) with
            {
                IsLValue = true,
                IsImmutableLValue = true
            };
            return true;
        }

        private bool TryEvalPointerIndex(in ExprInfo target, in ExprInfo idx, out ExprInfo info)
        {
            var elemType = target.Type.Dereference();
            var elemSize = 0;
            var hasAlign = target.HasAlignment && idx.IsConstantInt &&
                TryGetTypeLayout(elemType, structLayouts, out elemSize, out _);
            var byteOffset = hasAlign ? target.ByteOffset + (idx.ConstantIntValue * elemSize) : 0L;
            var addrVarying = target.IsThreadVarying || idx.IsThreadVarying;
            info = CombineFlowFlags(elemType, target, idx, false) with
            {
                IsLValue = true,
                IsImmutableLValue = target.IsReadOnlyPointer,
                IsValidAtomicTarget = !target.IsReadOnlyPointer && !target.PointsToLocal && !target.IsStackAlloc,
                IsReadOnlyPointer = elemType.IsPointer && target.IsReadOnlyPointer,
                IsGlobalPointer = elemType.IsPointer && target.IsGlobalPointer,
                IsGlobalMemoryLocation = target.IsGlobalPointer,
                IsAddressThreadVarying = addrVarying,
                LocationPointsToLocal = target.PointsToLocal || target.IsStackAlloc,
                LocationLocalScope = target.LocalTargetScope,
                LocationHasAlignment = hasAlign,
                LocationBaseAlignment = hasAlign ? target.BaseAlignment : 0,
                LocationByteOffset = byteOffset
            };
            return true;
        }

        private static bool CheckBoundedAccess(in ExprInfo target, long index)
        {
            if (target.BoundedLength <= 0)
                return true;
            var effective = target.BoundedOffset + index;
            return effective >= 0 && effective < target.BoundedLength;
        }

        private bool TryEvalUnary(FastUnaryExpr unary, out ExprInfo info)
        {
            info = default;
            return unary.Operator switch
            {
                FastTokenKind.PlusPlus or FastTokenKind.MinusMinus => TryEvalIncrementDecrement(unary, out info),
                FastTokenKind.Amp when !unary.IsPostfix => TryEvalAddressOf(unary.Operand, out info),
                FastTokenKind.Star when !unary.IsPostfix => TryEvalDereference(unary.Operand, out info),
                FastTokenKind.Bang when !unary.IsPostfix => TryEvalLogicalNot(unary.Operand, out info),
                FastTokenKind.Plus or FastTokenKind.Minus or FastTokenKind.Tilde when !unary.IsPostfix =>
                    TryEvalNumericUnary(unary, out info),
                _ => false
            };
        }

        private bool TryEvalLogicalNot(FastExpr operandExpr, out ExprInfo info)
        {
            info = default;
            if (!TryEvalExpr(operandExpr, out var op) || !IsBoolType(op.Type))
                return false;
            info = new ExprInfo(
                FastType.BoolType,
                IsConstantBool: op.IsConstantBool,
                ConstantBoolValue: op.IsConstantBool && !op.ConstantBoolValue,
                IsConstantNonInt: !op.IsConstantBool && op.IsConstantNonInt,
                IsThreadVarying: op.IsThreadVarying,
                IsIntraBlockVarying: op.IsIntraBlockVarying,
                MayBeThreadVarying: op.MayBeThreadVarying,
                MayBeIntraBlockVarying: op.MayBeIntraBlockVarying);
            return true;
        }

        private bool TryEvalNumericUnary(FastUnaryExpr unary, out ExprInfo info)
        {
            info = default;
            if (!TryEvalExpr(unary.Operand, out var op) || !TryPromoteUnaryNumeric(unary.Operator, op.Type, out var resultType))
                return false;
            var baseInfo = new ExprInfo(
                resultType,
                IsThreadVarying: op.IsThreadVarying,
                IsIntraBlockVarying: op.IsIntraBlockVarying,
                MayBeThreadVarying: op.MayBeThreadVarying,
                MayBeIntraBlockVarying: op.MayBeIntraBlockVarying);
            return TryApplyConstantUnaryResult(unary.Operator, resultType, op, baseInfo, out info);
        }

        private static bool TryApplyConstantUnaryResult(
            FastTokenKind opKind,
            FastType resultType,
            in ExprInfo op,
            in ExprInfo baseInfo,
            out ExprInfo info)
        {
            if (resultType.Kind == FastPrimitiveKind.ULong && op.IsConstantULong)
            {
                var uval = opKind == FastTokenKind.Tilde ? ~op.ConstantULongValue : op.ConstantULongValue;
                var fitsSigned = uval <= long.MaxValue;
                info = baseInfo with
                {
                    IsConstantInt = fitsSigned,
                    ConstantIntValue = fitsSigned ? (long)uval : 0,
                    IsConstantULong = true,
                    ConstantULongValue = uval
                };
                return true;
            }
            if (op.IsConstantInt && resultType.IsInteger)
            {
                if (!TryFoldConstantUnaryInt(opKind, resultType.Kind, op.ConstantIntValue, out var constVal))
                {
                    info = default;
                    return false;
                }
                var isUInt = resultType.Kind == FastPrimitiveKind.UInt && constVal >= 0;
                info = baseInfo with
                {
                    IsConstantInt = true,
                    ConstantIntValue = constVal,
                    IsConstantULong = isUInt,
                    ConstantULongValue = isUInt ? (ulong)constVal : 0
                };
                return true;
            }
            if (op.IsConstantFloat && resultType.IsFloatingPoint)
            {
                var dval = opKind == FastTokenKind.Minus
                    ? (resultType.Kind == FastPrimitiveKind.Float ? -(float)op.ConstantDoubleValue : -op.ConstantDoubleValue)
                    : op.ConstantDoubleValue;
                info = baseInfo with { IsConstantFloat = true, ConstantDoubleValue = dval };
                return true;
            }
            info = baseInfo with { IsConstantNonInt = IsConstScalar(op) };
            return true;
        }

        private static bool TryFoldConstantUnaryInt(
            FastTokenKind op,
            FastPrimitiveKind resultKind,
            long value,
            out long result)
        {
            result = 0;
            if (op == FastTokenKind.Minus)
            {
                if (resultKind == FastPrimitiveKind.Int && value == int.MinValue)
                    return false;
                if (resultKind == FastPrimitiveKind.Long && value == long.MinValue)
                    return false;
            }
            try
            {
                result = op switch
                {
                    FastTokenKind.Plus => value,
                    FastTokenKind.Minus => checked(-value),
                    FastTokenKind.Tilde => resultKind switch
                    {
                        FastPrimitiveKind.Int => ~(int)value,
                        FastPrimitiveKind.UInt => ~(uint)value,
                        _ => ~value
                    },
                    _ => 0
                };
                return true;
            }
            catch (OverflowException)
            {
                return false;
            }
        }

        private bool TryEvalDereference(FastExpr operandExpr, out ExprInfo info)
        {
            info = default;
            if (!TryEvalExpr(operandExpr, out var op) || !op.Type.IsPointer ||
                (op.Type.PointerDepth == 1 && op.Type.Kind == FastPrimitiveKind.Void))
            {
                return false;
            }
            if (!CheckBoundedAccess(op, 0))
                return false;
            var elemType = op.Type.Dereference();
            info = new ExprInfo(
                elemType,
                IsLValue: true,
                IsImmutableLValue: op.IsReadOnlyPointer,
                IsValidAtomicTarget: !op.IsReadOnlyPointer && !op.PointsToLocal && !op.IsStackAlloc,
                IsReadOnlyPointer: elemType.IsPointer && op.IsReadOnlyPointer,
                IsGlobalPointer: elemType.IsPointer && op.IsGlobalPointer,
                IsGlobalMemoryLocation: op.IsGlobalPointer,
                IsAddressThreadVarying: op.IsThreadVarying,
                IsThreadVarying: op.IsThreadVarying,
                IsIntraBlockVarying: op.IsIntraBlockVarying,
                MayBeThreadVarying: op.MayBeThreadVarying,
                MayBeIntraBlockVarying: op.MayBeIntraBlockVarying,
                LocationPointsToLocal: op.PointsToLocal || op.IsStackAlloc,
                LocationLocalScope: op.LocalTargetScope,
                LocationHasAlignment: op.HasAlignment,
                LocationBaseAlignment: op.BaseAlignment,
                LocationByteOffset: op.ByteOffset);
            return true;
        }

        private bool TryEvalAddressOf(FastExpr operandExpr, out ExprInfo info)
        {
            info = default;
            if (!TryEvalExpr(operandExpr, out var op, isAddressOfOperand: true))
                return false;
            if (!op.IsLValue || op.IsImmutableLValue || op.Type.IsReadOnlySpan ||
                op.Type.Kind is FastPrimitiveKind.Void or FastPrimitiveKind.CudaUint3 or FastPrimitiveKind.CudaDim3)
            {
                return false;
            }
            MarkAddressOfLocalAssigned(operandExpr);
            info = new ExprInfo(
                op.Type.MakePointer(),
                IsGlobalPointer: op.IsGlobalMemoryLocation,
                IsThreadVarying: op.IsThreadVarying,
                IsIntraBlockVarying: op.IsIntraBlockVarying,
                MayBeThreadVarying: op.MayBeThreadVarying,
                MayBeIntraBlockVarying: op.MayBeIntraBlockVarying,
                PointsToLocal: op.LocationPointsToLocal,
                LocalTargetScope: op.LocationLocalScope,
                BaseAlignment: op.LocationBaseAlignment,
                ByteOffset: op.LocationByteOffset,
                HasAlignment: op.LocationHasAlignment);
            return true;
        }

        private void MarkAddressOfLocalAssigned(FastExpr operandExpr)
        {
            var current = UnwrapParens(operandExpr);
            if (current is FastIdentExpr ident && activeVars.TryGetValue(ident.Name, out var entry))
            {
                entry.IsAssigned = true;
                entry.IsCanonicalSingleThreadIndex = false;
            }
        }

        private bool TryEvalIncrementDecrement(FastUnaryExpr unary, out ExprInfo info)
        {
            info = default;
            if (!TryEvalExpr(unary.Operand, out var op) || !op.IsLValue || op.IsImmutableLValue)
                return false;
            var isValidPointer = op.Type.IsPointer && !(op.Type.PointerDepth == 1 && op.Type.Kind == FastPrimitiveKind.Void);
            if (!op.Type.IsNumeric && !isValidPointer)
                return false;
            if (!CheckGlobalWriteRace(op))
                return false;
            if (UnwrapParens(unary.Operand) is FastIdentExpr ident &&
                activeVars.TryGetValue(ident.Name, out var entry))
            {
                entry.IsCanonicalSingleThreadIndex = false;
                if (isValidPointer)
                    StepLocalPointer(entry, unary.Operator == FastTokenKind.PlusPlus ? 1L : -1L);
            }
            info = new ExprInfo(
                op.Type,
                IsReadOnlyPointer: op.IsReadOnlyPointer,
                IsGlobalPointer: op.IsGlobalPointer,
                IsThreadVarying: op.IsThreadVarying,
                IsIntraBlockVarying: op.IsIntraBlockVarying,
                MayBeThreadVarying: op.MayBeThreadVarying,
                MayBeIntraBlockVarying: op.MayBeIntraBlockVarying,
                PointsToLocal: op.PointsToLocal,
                IsStackAlloc: op.IsStackAlloc,
                LocalTargetScope: op.LocalTargetScope);
            return true;
        }

        private void StepLocalPointer(VarEntry entry, long elementDelta)
        {
            if (entry.BoundedLength >= 0)
                entry.BoundedOffset += elementDelta;
            if (entry.HasAlignment && entry.Type.IsPointer &&
                TryGetTypeLayout(entry.Type.Dereference(), structLayouts, out var elemSize, out _))
            {
                entry.ByteOffset += elementDelta * elemSize;
            }
        }

        private bool TryEvalBinary(FastBinaryExpr binary, out ExprInfo info)
        {
            info = default;
            if (binary.Operator is FastTokenKind.AmpAmp or FastTokenKind.PipePipe)
                return TryEvalShortCircuitBinary(binary, out info);
            if (binary.Operator is FastTokenKind.EqEq or FastTokenKind.BangEq or
                    FastTokenKind.Lt or FastTokenKind.LtEq or FastTokenKind.Gt or FastTokenKind.GtEq &&
                AreSyntacticallySameSimpleRef(binary.Left, binary.Right))
            {
                return false;
            }
            if (!TryEvalExpr(binary.Left, out var left) || !TryEvalExpr(binary.Right, out var right))
                return false;

            return binary.Operator switch
            {
                FastTokenKind.EqEq or FastTokenKind.BangEq => TryEvalEqualityBinary(binary.Operator, left, right, out info),
                FastTokenKind.Lt or FastTokenKind.LtEq or FastTokenKind.Gt or FastTokenKind.GtEq =>
                    TryEvalRelationalBinary(binary.Operator, left, right, out info),
                FastTokenKind.Shl or FastTokenKind.Shr or FastTokenKind.UShr =>
                    TryEvalShiftBinary(binary.Operator, left, right, out info),
                FastTokenKind.Amp or FastTokenKind.Pipe or FastTokenKind.Caret =>
                    TryEvalBitwiseBinary(binary.Operator, left, right, out info),
                FastTokenKind.Plus or FastTokenKind.Minus or FastTokenKind.Star or FastTokenKind.Slash or FastTokenKind.Percent =>
                    TryEvalArithmeticBinary(binary.Operator, left, right, out info),
                _ => false
            };
        }

        private bool TryEvalShortCircuitBinary(FastBinaryExpr binary, out ExprInfo info)
        {
            info = default;
            if (!TryEvalExpr(binary.Left, out var left) || !IsBoolType(left.Type))
                return false;
            var beforeRight = CaptureSnapshot();
            if (!TryEvalExpr(binary.Right, out var right) || !IsBoolType(right.Type))
                return false;
            JoinWithSnapshot(beforeRight);
            var isConstBool = left.IsConstantBool && right.IsConstantBool;
            var constBoolVal = isConstBool && (binary.Operator == FastTokenKind.AmpAmp
                ? left.ConstantBoolValue && right.ConstantBoolValue
                : left.ConstantBoolValue || right.ConstantBoolValue);
            var isConstNonInt = !isConstBool && IsConstScalar(left) && IsConstScalar(right);
            info = CombineFlowFlags(FastType.BoolType, left, right, isConstNonInt) with
            {
                IsConstantBool = isConstBool,
                ConstantBoolValue = constBoolVal
            };
            return true;
        }

        private static bool TryEvalEqualityBinary(FastTokenKind op, in ExprInfo left, in ExprInfo right, out ExprInfo info)
        {
            info = default;
            if (IsBoolType(left.Type) && IsBoolType(right.Type))
            {
                var isConstBool = left.IsConstantBool && right.IsConstantBool;
                var constBoolVal = isConstBool && (op == FastTokenKind.EqEq
                    ? left.ConstantBoolValue == right.ConstantBoolValue
                    : left.ConstantBoolValue != right.ConstantBoolValue);
                info = CombineFlowFlags(FastType.BoolType, left, right, !isConstBool && IsConstScalar(left) && IsConstScalar(right)) with
                {
                    IsConstantBool = isConstBool,
                    ConstantBoolValue = constBoolVal
                };
                return true;
            }
            if ((left.Type.IsPointer || left.IsNullLiteral) && (right.Type.IsPointer || right.IsNullLiteral))
            {
                info = CombineFlowFlags(FastType.BoolType, left, right, false);
                return true;
            }
            if (!TryPromoteBinaryNumeric(left, right, out _))
                return false;
            if (IsUselessIntegralConstantComparison(op, left, right))
                return false;
            info = CombineFlowFlags(FastType.BoolType, left, right, IsConstScalar(left) && IsConstScalar(right));
            return true;
        }

        private bool TryEvalRelationalBinary(FastTokenKind op, in ExprInfo left, in ExprInfo right, out ExprInfo info)
        {
            info = default;
            if (left.Type.IsPointer && right.Type.IsPointer && !left.IsNullLiteral && !right.IsNullLiteral &&
                AreSameType(plan, left.Type, right.Type))
            {
                info = CombineFlowFlags(FastType.BoolType, left, right, false);
                return true;
            }
            if (!TryPromoteBinaryNumeric(left, right, out _))
                return false;
            if (IsUselessIntegralConstantComparison(op, left, right))
                return false;
            info = CombineFlowFlags(FastType.BoolType, left, right, IsConstScalar(left) && IsConstScalar(right));
            return true;
        }

        private static bool IsUselessIntegralConstantComparison(FastTokenKind op, in ExprInfo left, in ExprInfo right)
        {
            if (left.Type.IsInteger && !IsConstScalar(left) && (right.IsConstantInt || right.IsConstantULong))
                return IsConstantOutOfRangeOrTrivial(op, left.Type.Kind, right, varOnLeft: true);
            if (right.Type.IsInteger && !IsConstScalar(right) && (left.IsConstantInt || left.IsConstantULong))
                return IsConstantOutOfRangeOrTrivial(op, right.Type.Kind, left, varOnLeft: false);
            return false;
        }

        private static bool IsConstantOutOfRangeOrTrivial(
            FastTokenKind op,
            FastPrimitiveKind varKind,
            in ExprInfo constOp,
            bool varOnLeft)
        {
            if (constOp.IsConstantInt)
            {
                if (!IsConstantIntInTargetRange(constOp.ConstantIntValue, varKind))
                    return true;
            }
            else if (constOp.IsConstantULong && !IsConstantULongInTargetRange(constOp.ConstantULongValue, varKind))
            {
                return true;
            }
            var normOp = varOnLeft ? op : FlipRelationalOp(op);
            if (normOp == FastTokenKind.Lt && IsConstantEqualMin(constOp, varKind))
                return true;
            if (normOp == FastTokenKind.Gt && IsConstantEqualMax(constOp, varKind))
                return true;
            return false;
        }

        private static FastTokenKind FlipRelationalOp(FastTokenKind op) => op switch
        {
            FastTokenKind.Lt => FastTokenKind.Gt,
            FastTokenKind.LtEq => FastTokenKind.GtEq,
            FastTokenKind.Gt => FastTokenKind.Lt,
            FastTokenKind.GtEq => FastTokenKind.LtEq,
            _ => op
        };

        private static bool IsConstantEqualMin(in ExprInfo constOp, FastPrimitiveKind varKind)
        {
            if (constOp.IsConstantInt)
            {
                return varKind switch
                {
                    FastPrimitiveKind.SByte => constOp.ConstantIntValue == sbyte.MinValue,
                    FastPrimitiveKind.Byte or FastPrimitiveKind.UShort or FastPrimitiveKind.Char or
                        FastPrimitiveKind.UInt or FastPrimitiveKind.ULong => constOp.ConstantIntValue == 0,
                    FastPrimitiveKind.Short => constOp.ConstantIntValue == short.MinValue,
                    FastPrimitiveKind.Int => constOp.ConstantIntValue == int.MinValue,
                    FastPrimitiveKind.Long => constOp.ConstantIntValue == long.MinValue,
                    _ => false
                };
            }
            return constOp.IsConstantULong && constOp.ConstantULongValue == 0 &&
                varKind is FastPrimitiveKind.Byte or FastPrimitiveKind.UShort or FastPrimitiveKind.Char or
                    FastPrimitiveKind.UInt or FastPrimitiveKind.ULong;
        }

        private static bool IsConstantEqualMax(in ExprInfo constOp, FastPrimitiveKind varKind)
        {
            if (constOp.IsConstantInt)
            {
                return varKind switch
                {
                    FastPrimitiveKind.SByte => constOp.ConstantIntValue == sbyte.MaxValue,
                    FastPrimitiveKind.Byte => constOp.ConstantIntValue == byte.MaxValue,
                    FastPrimitiveKind.Short => constOp.ConstantIntValue == short.MaxValue,
                    FastPrimitiveKind.UShort or FastPrimitiveKind.Char => constOp.ConstantIntValue == ushort.MaxValue,
                    FastPrimitiveKind.Int => constOp.ConstantIntValue == int.MaxValue,
                    FastPrimitiveKind.UInt => constOp.ConstantIntValue == uint.MaxValue,
                    FastPrimitiveKind.Long => constOp.ConstantIntValue == long.MaxValue,
                    _ => false
                };
            }
            return constOp.IsConstantULong && varKind == FastPrimitiveKind.ULong &&
                constOp.ConstantULongValue == ulong.MaxValue;
        }

        private bool TryEvalShiftBinary(FastTokenKind op, in ExprInfo left, in ExprInfo right, out ExprInfo info)
        {
            info = default;
            if (!left.Type.IsInteger || !IsImplicitlyConvertible(plan, right, FastType.IntType))
                return false;
            var resultType = left.Type.Kind is FastPrimitiveKind.UInt or FastPrimitiveKind.Long or FastPrimitiveKind.ULong
                ? left.Type
                : FastType.IntType;
            return BuildNumericBinaryResult(op, resultType, left, right, out info);
        }

        private static bool TryEvalBitwiseBinary(FastTokenKind op, in ExprInfo left, in ExprInfo right, out ExprInfo info)
        {
            info = default;
            if (IsBoolType(left.Type) && IsBoolType(right.Type))
            {
                var isConstBool = left.IsConstantBool && right.IsConstantBool;
                var constBoolVal = isConstBool && op switch
                {
                    FastTokenKind.Amp => left.ConstantBoolValue & right.ConstantBoolValue,
                    FastTokenKind.Pipe => left.ConstantBoolValue | right.ConstantBoolValue,
                    FastTokenKind.Caret => left.ConstantBoolValue ^ right.ConstantBoolValue,
                    _ => false
                };
                info = CombineFlowFlags(FastType.BoolType, left, right, !isConstBool && IsConstScalar(left) && IsConstScalar(right)) with
                {
                    IsConstantBool = isConstBool,
                    ConstantBoolValue = constBoolVal
                };
                return true;
            }
            if (!left.Type.IsInteger || !right.Type.IsInteger || !TryPromoteBinaryInteger(left, right, out var resultType))
                return false;
            if (op == FastTokenKind.Pipe &&
                (IsSignExtendedBitwiseOrOperand(left, resultType) || IsSignExtendedBitwiseOrOperand(right, resultType)))
            {
                return false;
            }
            return BuildNumericBinaryResult(op, resultType, left, right, out info);
        }

        private static bool IsSignExtendedBitwiseOrOperand(in ExprInfo operand, FastType resultType)
        {
            if (operand.IsSignExtendedCast)
                return true;
            return !IsConstScalar(operand) &&
                operand.Type.IsSignedInteger &&
                GetIntegerBitWidth(resultType.Kind) > GetIntegerBitWidth(operand.Type.Kind);
        }

        private bool TryEvalArithmeticBinary(FastTokenKind op, in ExprInfo left, in ExprInfo right, out ExprInfo info)
        {
            info = default;
            if (op is FastTokenKind.Plus or FastTokenKind.Minus && (left.Type.IsPointer || right.Type.IsPointer))
                return TryEvalPointerArithmetic(op, left, right, out info);
            if (!TryPromoteBinaryNumeric(left, right, out var resultType))
                return false;
            return BuildNumericBinaryResult(op, resultType, left, right, out info);
        }

        private static bool BuildNumericBinaryResult(
            FastTokenKind op,
            FastType resultType,
            in ExprInfo left,
            in ExprInfo right,
            out ExprInfo info)
        {
            var baseInfo = CombineFlowFlags(resultType, left, right, false);
            if (resultType.Kind == FastPrimitiveKind.ULong && TryGetConstantULong(left, out var leftU) &&
                ((op is FastTokenKind.Shl or FastTokenKind.Shr or FastTokenKind.UShr && right.IsConstantInt) ||
                 TryGetConstantULong(right, out _)))
            {
                if (!TryFoldConstantBinaryULong(op, leftU, right, out var constULongVal))
                {
                    info = default;
                    return false;
                }
                var fitsSigned = constULongVal <= long.MaxValue;
                info = baseInfo with
                {
                    IsConstantInt = fitsSigned,
                    ConstantIntValue = fitsSigned ? (long)constULongVal : 0,
                    IsConstantULong = true,
                    ConstantULongValue = constULongVal
                };
                return true;
            }
            if (resultType.IsInteger && left.IsConstantInt && right.IsConstantInt)
            {
                if (!TryFoldConstantBinaryInt(op, resultType.Kind, left.ConstantIntValue, right.ConstantIntValue, out var constVal))
                {
                    info = default;
                    return false;
                }
                var isUInt = resultType.Kind == FastPrimitiveKind.UInt && constVal >= 0;
                info = baseInfo with
                {
                    IsConstantInt = true,
                    ConstantIntValue = constVal,
                    IsConstantULong = isUInt,
                    ConstantULongValue = isUInt ? (ulong)constVal : 0
                };
                return true;
            }
            if (resultType.IsFloatingPoint &&
                TryGetConstantDouble(left, out var leftD) && TryGetConstantDouble(right, out var rightD) &&
                TryFoldConstantBinaryFloat(op, resultType.Kind, leftD, rightD, out var constDoubleVal))
            {
                info = baseInfo with { IsConstantFloat = true, ConstantDoubleValue = constDoubleVal };
                return true;
            }
            info = baseInfo with { IsConstantNonInt = IsConstScalar(left) && IsConstScalar(right) };
            return true;
        }

        private bool TryEvalPointerArithmetic(FastTokenKind op, in ExprInfo left, in ExprInfo right, out ExprInfo info)
        {
            info = default;
            if (left.IsNullLiteral || right.IsNullLiteral)
                return false;
            if (op == FastTokenKind.Minus && left.Type.IsPointer && right.Type.IsPointer)
            {
                if (!AreSameType(plan, left.Type, right.Type) ||
                    (left.Type.PointerDepth == 1 && left.Type.Kind == FastPrimitiveKind.Void))
                {
                    return false;
                }
                info = CombineFlowFlags(FastType.LongType, left, right, false);
                return true;
            }
            if (left.Type.IsPointer && right.Type.IsInteger)
                return BuildPointerOffsetInfo(left, right, subtract: op == FastTokenKind.Minus, out info);
            if (op == FastTokenKind.Plus && left.Type.IsInteger && right.Type.IsPointer)
                return BuildPointerOffsetInfo(right, left, subtract: false, out info);
            return false;
        }

        private bool BuildPointerOffsetInfo(in ExprInfo ptr, in ExprInfo offset, bool subtract, out ExprInfo info)
        {
            if (ptr.Type.PointerDepth == 1 && ptr.Type.Kind == FastPrimitiveKind.Void)
            {
                info = default;
                return false;
            }
            var delta = subtract ? -offset.ConstantIntValue : offset.ConstantIntValue;
            var boundedLength = offset.IsConstantInt ? ptr.BoundedLength : -1;
            var boundedOffset = offset.IsConstantInt ? ptr.BoundedOffset + delta : 0;
            var hasAlign = false;
            var byteOffset = 0L;
            if (offset.IsConstantInt && ptr.HasAlignment &&
                TryGetTypeLayout(ptr.Type.Dereference(), structLayouts, out var elemSize, out _))
            {
                hasAlign = true;
                byteOffset = ptr.ByteOffset + (delta * elemSize);
            }
            info = new ExprInfo(
                ptr.Type,
                IsReadOnlyPointer: ptr.IsReadOnlyPointer,
                IsGlobalPointer: ptr.IsGlobalPointer,
                IsThreadVarying: ptr.IsThreadVarying || offset.IsThreadVarying,
                IsIntraBlockVarying: ptr.IsIntraBlockVarying || offset.IsIntraBlockVarying,
                MayBeThreadVarying: ptr.MayBeThreadVarying || offset.MayBeThreadVarying,
                MayBeIntraBlockVarying: ptr.MayBeIntraBlockVarying || offset.MayBeIntraBlockVarying,
                PointsToLocal: ptr.PointsToLocal,
                IsStackAlloc: ptr.IsStackAlloc,
                LocalTargetScope: ptr.LocalTargetScope,
                BoundedLength: boundedLength,
                BoundedOffset: boundedOffset,
                BoundedElemSize: boundedLength >= 0 ? ptr.BoundedElemSize : 0,
                BaseAlignment: hasAlign ? ptr.BaseAlignment : 0,
                ByteOffset: byteOffset,
                HasAlignment: hasAlign);
            return true;
        }

        private static ExprInfo CombineFlowFlags(FastType type, in ExprInfo left, in ExprInfo right, bool isConstNonInt) => new(
            type,
            IsConstantNonInt: isConstNonInt,
            IsThreadVarying: left.IsThreadVarying || right.IsThreadVarying,
            IsIntraBlockVarying: left.IsIntraBlockVarying || right.IsIntraBlockVarying,
            MayBeThreadVarying: left.MayBeThreadVarying || right.MayBeThreadVarying,
            MayBeIntraBlockVarying: left.MayBeIntraBlockVarying || right.MayBeIntraBlockVarying);

        private static bool IsConstScalar(in ExprInfo info) =>
            info.IsConstantInt || info.IsConstantULong || info.IsConstantFloat || info.IsConstantBool || info.IsConstantNonInt;

        private bool TryEvalAssign(FastAssignExpr assign, out ExprInfo info)
        {
            info = default;
            var isSimple = assign.Operator == FastTokenKind.Assign;
            if (isSimple && AreSyntacticallySameSimpleRef(assign.Target, assign.Value))
                return false;
            if (!TryEvalExpr(assign.Target, out var target, isWriteTarget: isSimple) ||
                !TryEvalExpr(assign.Value, out var value))
            {
                return false;
            }
            if (!target.IsLValue || target.IsImmutableLValue || !CheckGlobalWriteRace(target))
                return false;
            if (isSimple)
                return TryEvalSimpleAssign(assign.Target, assign.Value, target, value, out info);
            return TryEvalCompoundAssign(assign, target, value, out info);
        }

        private bool TryEvalSimpleAssign(
            FastExpr targetExpr,
            FastExpr valueExpr,
            in ExprInfo target,
            in ExprInfo value,
            out ExprInfo info)
        {
            info = default;
            if (!IsImplicitlyConvertible(plan, value, target.Type))
                return false;
            if (!TryApplySimpleAssignSideEffects(targetExpr, valueExpr, target, value))
                return false;
            info = value with { Type = target.Type, IsLValue = false, IsImmutableLValue = false };
            return true;
        }

        private bool TryApplySimpleAssignSideEffects(
            FastExpr targetExpr,
            FastExpr valueExpr,
            in ExprInfo target,
            in ExprInfo value)
        {
            var unwrapped = UnwrapParens(targetExpr);
            if (unwrapped is FastIdentExpr ident && activeVars.TryGetValue(ident.Name, out var entry))
                return TryAssignLocalEntry(entry, valueExpr, value);

            if (target.Type.IsPointer)
            {
                if (value.IsReadOnlyPointer || value.PointsToLocal || value.IsStackAlloc)
                    return false;
            }
            else if ((value.PointsToLocal || value.IsStackAlloc) && TypeCanHoldPointer(target.Type, structLayouts))
            {
                return false;
            }
            TryMarkStructFieldAssigned(unwrapped);
            return true;
        }

        private bool TryAssignLocalEntry(VarEntry entry, FastExpr valueExpr, in ExprInfo value)
        {
            if (entry.Type.IsPointer && value.IsReadOnlyPointer && !entry.IsReadOnlyPointee && loopDepth > 0)
                return false;
            if (entry.IsParameter && entry.ParamRefKind is FastParamRefKind.Ref or FastParamRefKind.Out &&
                (value.PointsToLocal || value.IsStackAlloc))
            {
                return false;
            }

            entry.IsAssigned = true;
            entry.IsDangling = false;
            entry.IsThreadVarying = value.IsThreadVarying;
            entry.IsIntraBlockVarying = value.IsIntraBlockVarying;
            entry.MayBeThreadVarying |= value.MayBeThreadVarying;
            entry.MayBeIntraBlockVarying |= value.MayBeIntraBlockVarying;
            entry.IsCanonicalSingleThreadIndex = IsCanonicalSingleThreadIndex(valueExpr, allowNegative: false);
            if (entry.Type.IsPointer)
                UpdateAssignedPointerEntry(entry, value);
            return true;
        }

        private void UpdateAssignedPointerEntry(VarEntry entry, in ExprInfo value)
        {
            entry.IsReadOnlyPointee |= value.IsReadOnlyPointer;
            entry.IsGlobalPointer = value.IsGlobalPointer;
            entry.PointsToLocal = value.PointsToLocal;
            entry.IsStackAlloc = value.IsStackAlloc;
            entry.LocalTargetScope = value.LocalTargetScope;
            entry.BoundedLength = value.BoundedLength;
            entry.BoundedOffset = value.BoundedOffset;
            entry.BoundedElemSize = value.BoundedElemSize;
            entry.HasAlignment = value.HasAlignment;
            entry.BaseAlignment = value.BaseAlignment;
            entry.ByteOffset = value.ByteOffset;
            if (!entry.HasAlignment)
                SetDefaultPointerAlignment(entry, entry.Type);
        }

        private void TryMarkStructFieldAssigned(FastExpr unwrappedTarget)
        {
            if (unwrappedTarget is not FastMemberExpr { IsArrow: false } member ||
                UnwrapParens(member.Target) is not FastIdentExpr ident ||
                !activeVars.TryGetValue(ident.Name, out var entry) ||
                entry.IsAssigned || !entry.Type.IsStruct ||
                !TryResolveStruct(plan, entry.Type.StructName, out var structSym))
            {
                return;
            }
            entry.AssignedFields ??= new HashSet<string>(StringComparer.Ordinal);
            entry.AssignedFields.Add(member.MemberName);
            if (entry.AssignedFields.Count >= structSym.Fields.Length)
                entry.IsAssigned = true;
        }

        private bool TryEvalCompoundAssign(FastAssignExpr assign, in ExprInfo target, in ExprInfo value, out ExprInfo info)
        {
            info = default;
            if (target.Type.IsPointer)
            {
                if (assign.Operator is not (FastTokenKind.PlusAssign or FastTokenKind.MinusAssign) ||
                    !value.Type.IsInteger ||
                    (target.Type.PointerDepth == 1 && target.Type.Kind == FastPrimitiveKind.Void))
                {
                    return false;
                }
                UpdateLocalPointerCompoundStep(assign.Target, assign.Operator == FastTokenKind.MinusAssign, value);
                info = target with { IsLValue = false, IsImmutableLValue = false };
                return true;
            }
            var binOp = MapCompoundToBinary(assign.Operator);
            if (binOp == FastTokenKind.Eof || !TryEvalCompoundNumeric(binOp, target, value, out var resultType))
                return false;
            if (binOp is not (FastTokenKind.Shl or FastTokenKind.Shr or FastTokenKind.UShr) &&
                !IsImplicitlyConvertible(plan, new ExprInfo(resultType), target.Type) &&
                !IsImplicitlyConvertible(plan, value, target.Type))
            {
                return false;
            }
            if (binOp == FastTokenKind.Pipe &&
                (IsSignExtendedBitwiseOrOperand(target, resultType) || IsSignExtendedBitwiseOrOperand(value, resultType)))
            {
                return false;
            }
            UpdateCompoundLocalVarying(assign.Target, value);
            info = CombineFlowFlags(target.Type, target, value, false);
            return true;
        }

        private bool TryEvalCompoundNumeric(FastTokenKind binOp, in ExprInfo target, in ExprInfo value, out FastType resultType)
        {
            resultType = null!;
            if (binOp is FastTokenKind.Shl or FastTokenKind.Shr or FastTokenKind.UShr)
            {
                if (!target.Type.IsInteger || !IsImplicitlyConvertible(plan, value, FastType.IntType))
                    return false;
                resultType = target.Type.Kind is FastPrimitiveKind.UInt or FastPrimitiveKind.Long or FastPrimitiveKind.ULong
                    ? target.Type
                    : FastType.IntType;
                return true;
            }
            if (binOp is FastTokenKind.Amp or FastTokenKind.Pipe or FastTokenKind.Caret)
            {
                if (IsBoolType(target.Type) && IsBoolType(value.Type))
                {
                    resultType = FastType.BoolType;
                    return true;
                }
                return target.Type.IsInteger && value.Type.IsInteger && TryPromoteBinaryInteger(target, value, out resultType);
            }
            return TryPromoteBinaryNumeric(target, value, out resultType);
        }

        private void UpdateLocalPointerCompoundStep(FastExpr targetExpr, bool subtract, in ExprInfo value)
        {
            if (UnwrapParens(targetExpr) is not FastIdentExpr ident || !activeVars.TryGetValue(ident.Name, out var entry))
                return;
            if (value.IsConstantInt)
            {
                StepLocalPointer(entry, subtract ? -value.ConstantIntValue : value.ConstantIntValue);
                return;
            }
            entry.BoundedLength = -1;
            entry.HasAlignment = false;
            entry.MayBeThreadVarying |= value.MayBeThreadVarying;
            entry.MayBeIntraBlockVarying |= value.MayBeIntraBlockVarying;
        }

        private void UpdateCompoundLocalVarying(FastExpr targetExpr, in ExprInfo value)
        {
            if (UnwrapParens(targetExpr) is FastIdentExpr ident && activeVars.TryGetValue(ident.Name, out var entry))
            {
                entry.IsThreadVarying |= value.IsThreadVarying;
                entry.IsIntraBlockVarying |= value.IsIntraBlockVarying;
                entry.MayBeThreadVarying |= value.MayBeThreadVarying;
                entry.MayBeIntraBlockVarying |= value.MayBeIntraBlockVarying;
                entry.IsCanonicalSingleThreadIndex = false;
            }
        }

        private static FastTokenKind MapCompoundToBinary(FastTokenKind op) => op switch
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

        private static bool IsSmallInteger(FastPrimitiveKind kind) => kind is
            FastPrimitiveKind.SByte or FastPrimitiveKind.Byte or
            FastPrimitiveKind.Short or FastPrimitiveKind.UShort or FastPrimitiveKind.Char;

        private bool TryEvalTernary(FastTernaryExpr ternary, out ExprInfo info)
        {
            info = default;
            if (!TryEvalExpr(ternary.Condition, out var cond) || !IsBoolType(cond.Type))
                return false;
            var beforeBranches = CaptureSnapshot();
            if (!TryEvalExpr(ternary.WhenTrue, out var whenTrue))
                return false;
            var afterTrue = CaptureSnapshot();
            RestoreSnapshot(beforeBranches);
            if (!TryEvalExpr(ternary.WhenFalse, out var whenFalse))
                return false;
            JoinWithSnapshot(afterTrue);
            if (!TryResolveTernaryType(whenTrue, whenFalse, out var resultType))
                return false;

            var isConstBoolTernary = IsBoolType(resultType) &&
                IsConstScalar(cond) && IsConstScalar(whenTrue) && IsConstScalar(whenFalse);
            info = new ExprInfo(
                resultType,
                IsConstantNonInt: isConstBoolTernary,
                IsReadOnlyPointer: whenTrue.IsReadOnlyPointer || whenFalse.IsReadOnlyPointer,
                IsGlobalPointer: whenTrue.IsGlobalPointer || whenFalse.IsGlobalPointer,
                IsThreadVarying: cond.IsThreadVarying || whenTrue.IsThreadVarying || whenFalse.IsThreadVarying,
                IsIntraBlockVarying: cond.IsIntraBlockVarying || whenTrue.IsIntraBlockVarying || whenFalse.IsIntraBlockVarying,
                MayBeThreadVarying: cond.MayBeThreadVarying || whenTrue.MayBeThreadVarying || whenFalse.MayBeThreadVarying,
                MayBeIntraBlockVarying: cond.MayBeIntraBlockVarying || whenTrue.MayBeIntraBlockVarying || whenFalse.MayBeIntraBlockVarying,
                PointsToLocal: whenTrue.PointsToLocal || whenFalse.PointsToLocal,
                IsStackAlloc: whenTrue.IsStackAlloc || whenFalse.IsStackAlloc,
                LocalTargetScope: Math.Max(whenTrue.LocalTargetScope, whenFalse.LocalTargetScope));
            return true;
        }

        private bool TryResolveTernaryType(in ExprInfo whenTrue, in ExprInfo whenFalse, out FastType resultType)
        {
            if (AreSameType(plan, whenTrue.Type, whenFalse.Type))
            {
                resultType = whenTrue.Type;
                return true;
            }
            if (whenTrue.IsNullLiteral && whenFalse.Type.IsPointer)
            {
                resultType = whenFalse.Type;
                return true;
            }
            if (whenFalse.IsNullLiteral && whenTrue.Type.IsPointer)
            {
                resultType = whenTrue.Type;
                return true;
            }
            var trueToFalse = IsImplicitlyConvertible(plan, whenTrue, whenFalse.Type);
            var falseToTrue = IsImplicitlyConvertible(plan, whenFalse, whenTrue.Type);
            if (trueToFalse && !falseToTrue)
            {
                resultType = whenFalse.Type;
                return true;
            }
            if (falseToTrue && !trueToFalse)
            {
                resultType = whenTrue.Type;
                return true;
            }
            resultType = null!;
            return false;
        }

        private bool TryEvalCast(FastCastExpr cast, out ExprInfo info)
        {
            info = default;
            if (!TryResolveLocalTypeRef(cast.TargetType, out var target) ||
                (!target.IsPointer && target.Kind == FastPrimitiveKind.Void) ||
                !TryEvalExpr(cast.Operand, out var src) || src.TypeName is not null)
            {
                return false;
            }
            if (src.IsNullLiteral && target.IsPointer)
            {
                info = new ExprInfo(target);
                return true;
            }
            if (src.Type.IsPointer && target.IsPointer)
                return TryEvalPointerCast(src, target, out info);
            if ((src.Type.IsInteger && target.IsPointer) ||
                (src.Type.IsPointer && !src.IsNullLiteral && target.IsInteger))
            {
                if (src.Type.IsPointer && (src.PointsToLocal || src.IsStackAlloc))
                    return false;
                info = src with { Type = target, IsLValue = false, IsImmutableLValue = false, HasAlignment = false, BoundedLength = -1 };
                return true;
            }
            if (AreSameType(plan, src.Type, target) || (src.Type.IsNumeric && target.IsNumeric))
            {
                if (!IsConstantCastInRange(src, target))
                    return false;
                info = BuildScalarCastInfo(src, target);
                return true;
            }
            return false;
        }

        private static bool IsConstantCastInRange(in ExprInfo src, FastType target)
        {
            if (!target.IsInteger || !IsConstScalar(src))
                return true;
            if (src.IsConstantInt)
                return IsConstantIntInTargetRange(src.ConstantIntValue, target.Kind);
            if (src.IsConstantULong)
                return IsConstantULongInTargetRange(src.ConstantULongValue, target.Kind);
            if (src.IsConstantFloat)
                return IsConstantFloatInTargetRange(src.ConstantDoubleValue, target.Kind);
            return false;
        }

        private static ExprInfo BuildScalarCastInfo(in ExprInfo src, FastType target)
        {
            var isSignExtendedCast = !IsConstScalar(src) && target.IsInteger &&
                ((src.Type.IsSignedInteger && GetIntegerBitWidth(target.Kind) > GetIntegerBitWidth(src.Type.Kind)) ||
                 (src.IsSignExtendedCast && GetIntegerBitWidth(target.Kind) >= GetIntegerBitWidth(src.Type.Kind)));
            var result = new ExprInfo(
                target,
                IsSignExtendedCast: isSignExtendedCast,
                IsThreadVarying: src.IsThreadVarying,
                IsIntraBlockVarying: src.IsIntraBlockVarying,
                MayBeThreadVarying: src.MayBeThreadVarying,
                MayBeIntraBlockVarying: src.MayBeIntraBlockVarying);
            if (!IsConstScalar(src))
                return result;
            return ApplyConstantCastValues(result, src, target);
        }

        private static ExprInfo ApplyConstantCastValues(in ExprInfo baseInfo, in ExprInfo src, FastType target)
        {
            if (target.IsInteger)
            {
                if (src.IsConstantInt)
                {
                    var isUnsignedWide = target.Kind is FastPrimitiveKind.UInt or FastPrimitiveKind.ULong;
                    return baseInfo with
                    {
                        IsConstantInt = true,
                        ConstantIntValue = src.ConstantIntValue,
                        IsConstantULong = isUnsignedWide,
                        ConstantULongValue = isUnsignedWide ? (ulong)src.ConstantIntValue : 0
                    };
                }
                if (src.IsConstantULong)
                {
                    var fitsSigned = src.ConstantULongValue <= long.MaxValue;
                    var isUnsignedWide = target.Kind is FastPrimitiveKind.UInt or FastPrimitiveKind.ULong;
                    return baseInfo with
                    {
                        IsConstantInt = fitsSigned,
                        ConstantIntValue = fitsSigned ? (long)src.ConstantULongValue : 0,
                        IsConstantULong = isUnsignedWide,
                        ConstantULongValue = isUnsignedWide ? src.ConstantULongValue : 0
                    };
                }
                if (src.IsConstantFloat)
                {
                    var truncated = (long)src.ConstantDoubleValue;
                    var isUnsignedWide = target.Kind is FastPrimitiveKind.UInt or FastPrimitiveKind.ULong;
                    return baseInfo with
                    {
                        IsConstantInt = true,
                        ConstantIntValue = truncated,
                        IsConstantULong = isUnsignedWide,
                        ConstantULongValue = isUnsignedWide ? (ulong)truncated : 0
                    };
                }
            }
            if (target.IsFloatingPoint && TryGetConstantDouble(src, out var dblVal))
            {
                var narrowed = target.Kind == FastPrimitiveKind.Float ? (float)dblVal : dblVal;
                return baseInfo with { IsConstantFloat = true, ConstantDoubleValue = narrowed };
            }
            if (IsBoolType(target) && src.IsConstantBool)
                return baseInfo with { IsConstantBool = true, ConstantBoolValue = src.ConstantBoolValue };
            return baseInfo with { IsConstantNonInt = true };
        }

        private bool TryEvalPointerCast(in ExprInfo src, FastType target, out ExprInfo info)
        {
            info = default;
            if (TryGetTypeLayout(target.Dereference(), structLayouts, out var targetSize, out var targetAlign) &&
                targetAlign > 1 && src.HasAlignment)
            {
                var remainder = ((src.ByteOffset % targetAlign) + targetAlign) % targetAlign;
                if (remainder != 0)
                    return false;
            }
            var (newLen, newOffset, newElemSize) = RescaleBoundedStorage(src, targetSize);
            info = src with
            {
                Type = target,
                IsLValue = false,
                IsImmutableLValue = false,
                BoundedLength = newLen,
                BoundedOffset = newOffset,
                BoundedElemSize = newElemSize
            };
            return true;
        }

        private static (int Length, long Offset, int ElemSize) RescaleBoundedStorage(in ExprInfo src, int targetSize)
        {
            if (src.BoundedLength <= 0 || src.BoundedElemSize <= 0 || targetSize <= 0)
                return (-1, 0, 0);
            if (src.BoundedElemSize == targetSize)
                return (src.BoundedLength, src.BoundedOffset, src.BoundedElemSize);
            var totalBytes = (long)src.BoundedLength * src.BoundedElemSize;
            var offsetBytes = src.BoundedOffset * src.BoundedElemSize;
            var rescaled = totalBytes / targetSize;
            if (rescaled is <= 0 or > int.MaxValue || offsetBytes % targetSize != 0)
                return (-1, 0, 0);
            return ((int)rescaled, offsetBytes / targetSize, targetSize);
        }

        private bool TryEvalDefault(FastDefaultExpr def, out ExprInfo info)
        {
            info = default;
            if (def.Type is null || !TryResolveLocalTypeRef(def.Type, out var target) ||
                target.IsReadOnlySpan || (!target.IsPointer && target.Kind == FastPrimitiveKind.Void))
            {
                return false;
            }
            info = new ExprInfo(
                target,
                IsConstantInt: target.IsInteger,
                IsConstantULong: target.Kind is FastPrimitiveKind.UInt or FastPrimitiveKind.ULong,
                IsConstantFloat: target.IsFloatingPoint,
                IsConstantBool: IsBoolType(target),
                IsConstantNonInt: !target.IsInteger && !target.IsFloatingPoint && !IsBoolType(target) && !target.IsPointer);
            return true;
        }

        private bool TryEvalStackalloc(FastStackallocExpr alloc, out ExprInfo info)
        {
            info = default;
            if (loopDepth > 0)
                return false;
            if (!TryResolveLocalTypeRef(alloc.ElementType, out var elemType) ||
                elemType.IsPointer || elemType.IsReadOnlySpan ||
                elemType.Kind is FastPrimitiveKind.Void or FastPrimitiveKind.CudaUint3 or FastPrimitiveKind.CudaDim3)
            {
                return false;
            }
            if (!TryGetTypeLayout(elemType, structLayouts, out var elemSize, out var elemAlign))
                return false;
            if (!TryResolveStackallocCount(alloc, elemType, out var count))
                return false;

            localStorageElements += count;
            localStorageBytes += (long)count * elemSize;
            if (localStorageBytes > SafeLocalStorageBytes || localStorageElements > SafeLocalStorageElements)
                return false;

            info = new ExprInfo(
                elemType.MakePointer(),
                PointsToLocal: true,
                IsStackAlloc: true,
                LocalTargetScope: scopeDepth,
                BoundedLength: count,
                BoundedOffset: 0,
                BoundedElemSize: elemSize,
                BaseAlignment: elemAlign,
                ByteOffset: 0,
                HasAlignment: true);
            return true;
        }

        private bool TryResolveStackallocCount(FastStackallocExpr alloc, FastType elemType, out int count)
        {
            count = 0;
            var hasCount = alloc.CountExpression is not null;
            if (hasCount)
            {
                if (!TryEvalExpr(alloc.CountExpression!, out var countInfo) || !countInfo.Type.IsInteger ||
                    !countInfo.IsConstantInt || countInfo.ConstantIntValue is < 0 or > SafeLocalStorageElements)
                {
                    return false;
                }
                count = (int)countInfo.ConstantIntValue;
            }
            if (alloc.Initializers is not null)
            {
                if (hasCount && alloc.Initializers.Length != count)
                    return false;
                count = alloc.Initializers.Length;
                if (count > SafeLocalStorageElements)
                    return false;
                foreach (var item in alloc.Initializers)
                {
                    if (!TryEvalExpr(item, out var itemInfo) || !IsImplicitlyConvertible(plan, itemInfo, elemType))
                        return false;
                }
                return true;
            }
            return hasCount;
        }

        private bool TryEvalCall(FastCallExpr call, out ExprInfo info)
        {
            info = default;
            if (call.Callee is FastIdentExpr ident)
            {
                if (activeVars.ContainsKey(ident.Name))
                    return false;
                if (method.HasStaticCudaCallsUsing && TryEvalCudaBuiltinCall(ident.Name, call.Arguments, out info, out var handled))
                {
                    if (handled)
                        RecordReferencedSimpleName(ident.Name);
                    return handled;
                }
                if (plan.FunctionsByName.TryGetValue(ident.Name, out var target) &&
                    string.Equals(target.ContainingClass, method.ContainingClass, StringComparison.Ordinal) &&
                    string.Equals(target.Namespace, method.Namespace, StringComparison.Ordinal))
                {
                    RecordReferencedSimpleName(ident.Name);
                    return TryEvalModuleCall(target, call.Arguments, out info);
                }
                return false;
            }
            if (call.Callee is FastMemberExpr { IsArrow: false, Target: FastIdentExpr targetIdent } member &&
                !activeVars.ContainsKey(targetIdent.Name))
            {
                return TryEvalQualifiedCall(targetIdent.Name, member.MemberName, call.Arguments, out info);
            }
            return false;
        }

        private bool TryEvalCudaBuiltinCall(string name, FastCallArg[] args, out ExprInfo info, out bool handled)
        {
            info = default;
            if (string.Equals(name, "__syncthreads", StringComparison.Ordinal))
            {
                handled = args.Length == 0 && !inIntraBlockDivergent;
                sawSyncThreads = true;
                info = new ExprInfo(FastType.VoidType);
                return true;
            }
            if (name.StartsWith("shared", StringComparison.Ordinal))
            {
                handled = false;
                return true;
            }
            if (string.Equals(name, "signbit", StringComparison.Ordinal))
            {
                handled = args.Length == 1 &&
                    args[0].RefKind == FastParamRefKind.None &&
                    TryEvalExpr(args[0].Expression, out var argInfo) &&
                    argInfo.Type.IsFloatingPoint;
                info = new ExprInfo(FastType.IntType);
                return true;
            }
            if (IsSupportedAtomicName(name))
            {
                handled = TryEvalAtomicCall(name, args, out info);
                return true;
            }
            handled = false;
            return false;
        }

        private static bool IsSupportedAtomicName(string name) => name is
            "atomicAdd" or "atomicExch" or "atomicCAS" or "atomicMin" or
            "atomicMax" or "atomicAnd" or "atomicOr" or "atomicXor";

        private bool TryEvalAtomicCall(string name, FastCallArg[] args, out ExprInfo info)
        {
            info = default;
            var expectedArgs = string.Equals(name, "atomicCAS", StringComparison.Ordinal) ? 3 : 2;
            if (args.Length != expectedArgs || args[0].RefKind != FastParamRefKind.Ref)
                return false;
            if (!TryValidateAtomicTarget(args[0].Expression, out var targetInfo) ||
                !IsValidAtomicType(name, targetInfo.Type))
            {
                return false;
            }
            foreach (ref readonly var arg in args.AsSpan(1))
            {
                if (arg.RefKind != FastParamRefKind.None ||
                    !TryEvalExpr(arg.Expression, out var argInfo) ||
                    !IsImplicitlyConvertible(plan, argInfo, targetInfo.Type))
                {
                    return false;
                }
            }
            info = new ExprInfo(targetInfo.Type);
            return true;
        }

        private bool TryValidateAtomicTarget(FastExpr targetExpr, out ExprInfo info) =>
            TryEvalExpr(targetExpr, out info) && info.IsLValue && !info.IsImmutableLValue && info.IsValidAtomicTarget;

        private static bool IsValidAtomicType(string name, FastType type)
        {
            if (type.IsPointer)
                return false;
            return name switch
            {
                "atomicAdd" => type.Kind is FastPrimitiveKind.Int or FastPrimitiveKind.UInt or
                    FastPrimitiveKind.ULong or FastPrimitiveKind.Float or FastPrimitiveKind.Double,
                "atomicExch" => type.Kind is FastPrimitiveKind.Int or FastPrimitiveKind.UInt or
                    FastPrimitiveKind.ULong or FastPrimitiveKind.Float,
                "atomicCAS" => type.Kind is FastPrimitiveKind.Int or FastPrimitiveKind.UInt or
                    FastPrimitiveKind.ULong or FastPrimitiveKind.UShort,
                _ => type.Kind is FastPrimitiveKind.Int or FastPrimitiveKind.UInt or FastPrimitiveKind.ULong
            };
        }

        private bool TryEvalModuleCall(FastMethodSymbol target, FastCallArg[] args, out ExprInfo info)
        {
            info = default;
            if (target.Kind == CudaFunctionKind.Global || args.Length != target.Parameters.Length)
                return false;
            Callees ??= new HashSet<string>(StringComparer.Ordinal);
            Callees.Add(target.Name);

            var anyVarying = false;
            var anyIntra = false;
            var anyMayVarying = false;
            var anyMayIntra = false;
            for (var index = 0; index < args.Length; index++)
            {
                if (!TryValidateModuleCallArg(target, index, args[index], out var argInfo))
                    return false;
                anyVarying |= argInfo.IsThreadVarying;
                anyIntra |= argInfo.IsIntraBlockVarying;
                anyMayVarying |= argInfo.MayBeThreadVarying;
                anyMayIntra |= argInfo.MayBeIntraBlockVarying;
            }
            info = new ExprInfo(
                target.ReturnType,
                IsReadOnlyPointer: target.ReturnType.IsPointer && target.ReturnType.IsReadOnlyPointee,
                IsThreadVarying: anyVarying,
                IsIntraBlockVarying: anyIntra,
                MayBeThreadVarying: anyMayVarying,
                MayBeIntraBlockVarying: anyMayIntra);
            return true;
        }

        private bool TryValidateModuleCallArg(
            FastMethodSymbol target,
            int index,
            FastCallArg arg,
            out ExprInfo argInfo)
        {
            argInfo = default;
            var param = target.Parameters[index];
            if (!IsCompatibleCallArgRefKind(param.RefKind, arg.RefKind))
                return false;
            if (!TryEvalExpr(arg.Expression, out argInfo))
                return false;
            if (param.RefKind is FastParamRefKind.Ref or FastParamRefKind.Out)
            {
                if (!ValidateRefOutCallArg(param, argInfo))
                    return false;
                if (UnwrapParens(arg.Expression) is FastIdentExpr argIdent && activeVars.TryGetValue(argIdent.Name, out var argEntry))
                    argEntry.IsCanonicalSingleThreadIndex = false;
                return true;
            }
            if (param.RefKind == FastParamRefKind.In)
                return ValidateInCallArg(param, arg, argInfo);
            if (!IsImplicitlyConvertible(plan, argInfo, param.Type))
                return false;
            if (param.Type.IsPointer && argInfo.IsReadOnlyPointer && !param.IsReadOnly)
                return false;
            return ValidateLocalEscapeInCall(target, index, argInfo);
        }

        private static bool IsCompatibleCallArgRefKind(FastParamRefKind paramKind, FastParamRefKind argKind) => paramKind switch
        {
            FastParamRefKind.None => argKind == FastParamRefKind.None,
            FastParamRefKind.Ref => argKind == FastParamRefKind.Ref,
            FastParamRefKind.Out => argKind == FastParamRefKind.Out,
            FastParamRefKind.In => argKind is FastParamRefKind.None or FastParamRefKind.In,
            _ => false
        };

        private bool ValidateRefOutCallArg(FastParamSymbol param, in ExprInfo argInfo)
        {
            if (!argInfo.IsLValue || argInfo.IsImmutableLValue || !AreSameType(plan, argInfo.Type, param.Type))
                return false;
            if (param.Type.IsPointer && argInfo.IsReadOnlyPointer)
                return false;
            return CheckGlobalWriteRace(argInfo);
        }

        private bool ValidateInCallArg(FastParamSymbol param, FastCallArg arg, in ExprInfo argInfo)
        {
            if (arg.RefKind == FastParamRefKind.In)
                return argInfo.IsLValue && AreSameType(plan, argInfo.Type, param.Type);
            return IsImplicitlyConvertible(plan, argInfo, param.Type);
        }

        private bool ValidateLocalEscapeInCall(FastMethodSymbol target, int argIndex, in ExprInfo argInfo)
        {
            if (!argInfo.PointsToLocal && !argInfo.IsStackAlloc)
                return true;
            if (argInfo.IsStackAlloc && target.IsExternal)
                return false;
            if (TypeCanHoldPointer(target.ReturnType, structLayouts))
                return false;
            for (var other = 0; other < target.Parameters.Length; other++)
            {
                if (other != argIndex && ParamCanStorePointer(target.Parameters[other], structLayouts))
                    return false;
            }
            return true;
        }

        private bool TryEvalQualifiedCall(string typeName, string methodName, FastCallArg[] args, out ExprInfo info)
        {
            info = default;
            if (!IsKnownStaticTypeName(typeName))
                return false;
            if (!IsCSharpKeywordTypeName(typeName))
                RecordReferencedSimpleName(typeName);
            if (string.Equals(typeName, "CudaCalls", StringComparison.Ordinal))
                return TryEvalCudaBuiltinCall(methodName, args, out info, out var handled) && handled;
            if (string.Equals(typeName, "Math", StringComparison.Ordinal))
                return TryEvalMathCall(methodName, args, out info);
            if (string.Equals(typeName, "MathF", StringComparison.Ordinal))
                return TryEvalMathFCall(methodName, args, out info);
            if (typeName is "double" or "Double")
                return TryEvalFloatPredicateCall(FastPrimitiveKind.Double, methodName, args, out info);
            if (typeName is "float" or "Single")
                return TryEvalFloatPredicateCall(FastPrimitiveKind.Float, methodName, args, out info);
            if (string.Equals(typeName, "BitConverter", StringComparison.Ordinal))
                return TryEvalBitConverterCall(methodName, args, out info);
            return false;
        }

        private bool TryEvalMathCall(string name, FastCallArg[] args, out ExprInfo info)
        {
            info = default;
            if (!TryEvalValueArgs(args, out var evaluated))
                return false;
            return name switch
            {
                "Abs" when evaluated.Length == 1 => TryResolveMathAbs(evaluated[0], out info),
                "Sign" when evaluated.Length == 1 => TryResolveMathSign(evaluated[0], out info),
                "Min" or "Max" when evaluated.Length == 2 => TryResolveMathMinMax(evaluated[0], evaluated[1], out info),
                "Clamp" when evaluated.Length == 3 => TryResolveMathClamp(evaluated, out info),
                "Ceiling" or "Floor" or "Round" or "Sqrt" or "Truncate" when evaluated.Length == 1 =>
                    TryResolveFixedCall(evaluated, FastType.DoubleType, FastType.DoubleType, out info),
                "CopySign" or "IEEERemainder" when evaluated.Length == 2 =>
                    TryResolveFixedCall2(evaluated, FastType.DoubleType, FastType.DoubleType, FastType.DoubleType, out info),
                "FusedMultiplyAdd" when evaluated.Length == 3 =>
                    TryResolveFixedCall3(evaluated, FastType.DoubleType, FastType.DoubleType, out info),
                "ILogB" when evaluated.Length == 1 =>
                    TryResolveFixedCall(evaluated, FastType.DoubleType, FastType.IntType, out info),
                "ScaleB" when evaluated.Length == 2 =>
                    TryResolveFixedCall2(evaluated, FastType.DoubleType, FastType.IntType, FastType.DoubleType, out info),
                _ => false
            };
        }

        private bool TryEvalMathFCall(string name, FastCallArg[] args, out ExprInfo info)
        {
            info = default;
            if (!TryEvalValueArgs(args, out var evaluated))
                return false;
            return name switch
            {
                "Abs" or "Ceiling" or "Floor" or "Round" or "Sqrt" or "Truncate" when evaluated.Length == 1 =>
                    TryResolveFixedCall(evaluated, FastType.FloatType, FastType.FloatType, out info),
                "CopySign" or "IEEERemainder" or "Max" or "Min" when evaluated.Length == 2 =>
                    TryResolveFixedCall2(evaluated, FastType.FloatType, FastType.FloatType, FastType.FloatType, out info),
                "FusedMultiplyAdd" when evaluated.Length == 3 =>
                    TryResolveFixedCall3(evaluated, FastType.FloatType, FastType.FloatType, out info),
                "ILogB" or "Sign" when evaluated.Length == 1 =>
                    TryResolveFixedCall(evaluated, FastType.FloatType, FastType.IntType, out info),
                "ScaleB" when evaluated.Length == 2 =>
                    TryResolveFixedCall2(evaluated, FastType.FloatType, FastType.IntType, FastType.FloatType, out info),
                _ => false
            };
        }

        private bool TryEvalFloatPredicateCall(
            FastPrimitiveKind expectedKind,
            string name,
            FastCallArg[] args,
            out ExprInfo info)
        {
            info = default;
            if (name is not ("IsFinite" or "IsInfinity" or "IsNaN") || !TryEvalValueArgs(args, out var evaluated) || evaluated.Length != 1)
                return false;
            var expectedType = expectedKind == FastPrimitiveKind.Double ? FastType.DoubleType : FastType.FloatType;
            return TryResolveFixedCall(evaluated, expectedType, FastType.BoolType, out info);
        }

        private bool TryEvalBitConverterCall(string name, FastCallArg[] args, out ExprInfo info)
        {
            info = default;
            if (!TryEvalValueArgs(args, out var evaluated) || evaluated.Length != 1)
                return false;
            return name switch
            {
                "DoubleToInt64Bits" => TryResolveFixedCall(evaluated, FastType.DoubleType, FastType.LongType, out info),
                "Int64BitsToDouble" => TryResolveFixedCall(evaluated, FastType.LongType, FastType.DoubleType, out info),
                "SingleToInt32Bits" => TryResolveFixedCall(evaluated, FastType.FloatType, FastType.IntType, out info),
                "Int32BitsToSingle" => TryResolveFixedCall(evaluated, FastType.IntType, FastType.FloatType, out info),
                "SingleToUInt32Bits" => TryResolveFixedCall(evaluated, FastType.FloatType, FastType.UIntType, out info),
                "UInt32BitsToSingle" => TryResolveFixedCall(evaluated, FastType.UIntType, FastType.FloatType, out info),
                _ => false
            };
        }

        private bool TryEvalValueArgs(FastCallArg[] args, out ExprInfo[] evaluated)
        {
            evaluated = new ExprInfo[args.Length];
            for (var index = 0; index < args.Length; index++)
            {
                if (args[index].RefKind != FastParamRefKind.None || !TryEvalExpr(args[index].Expression, out evaluated[index]))
                    return false;
            }
            return true;
        }

        private static bool TryResolveMathAbs(in ExprInfo arg, out ExprInfo info)
        {
            info = default;
            if (arg.Type.IsPointer)
                return false;
            FastType? resultType = arg.Type.Kind switch
            {
                FastPrimitiveKind.Double => FastType.DoubleType,
                FastPrimitiveKind.SByte => FastType.SByteType,
                FastPrimitiveKind.Short => FastType.ShortType,
                FastPrimitiveKind.Int or FastPrimitiveKind.Byte or FastPrimitiveKind.UShort or FastPrimitiveKind.Char => FastType.IntType,
                FastPrimitiveKind.Long => FastType.LongType,
                _ => null
            };
            if (resultType is null)
                return false;
            info = CopyFlowFlags(resultType, arg);
            return true;
        }

        private static bool TryResolveMathSign(in ExprInfo arg, out ExprInfo info)
        {
            info = default;
            if (arg.Type.IsPointer || !arg.Type.IsNumeric ||
                arg.Type.Kind is FastPrimitiveKind.UInt or FastPrimitiveKind.ULong)
            {
                return false;
            }
            info = CopyFlowFlags(FastType.IntType, arg);
            return true;
        }

        private static bool TryResolveMathMinMax(in ExprInfo left, in ExprInfo right, out ExprInfo info)
        {
            info = default;
            if (!TryPromoteBinaryNumeric(left, right, out var promoted) || promoted.Kind == FastPrimitiveKind.Float)
                return false;
            if (left.Type.Kind == right.Type.Kind && IsSmallInteger(left.Type.Kind) && left.Type.Kind != FastPrimitiveKind.Char)
                promoted = left.Type;
            info = CombineFlowFlags(promoted, left, right, false);
            return true;
        }

        private static bool TryResolveMathClamp(ExprInfo[] args, out ExprInfo info)
        {
            info = default;
            if (!TryPromoteBinaryNumeric(args[0], args[1], out var first) ||
                !TryPromoteBinaryNumeric(new ExprInfo(first), args[2], out var resultType))
            {
                return false;
            }
            info = CombineFlowFlags(resultType, CombineFlowFlags(first, args[0], args[1], false), args[2], false);
            return true;
        }

        private bool TryResolveFixedCall(ExprInfo[] args, FastType expectedArg, FastType returnType, out ExprInfo info)
        {
            info = default;
            if (!IsImplicitlyConvertible(plan, args[0], expectedArg))
                return false;
            info = CopyFlowFlags(returnType, args[0]);
            return true;
        }

        private bool TryResolveFixedCall2(
            ExprInfo[] args,
            FastType expected0,
            FastType expected1,
            FastType returnType,
            out ExprInfo info)
        {
            info = default;
            if (!IsImplicitlyConvertible(plan, args[0], expected0) || !IsImplicitlyConvertible(plan, args[1], expected1))
                return false;
            info = CombineFlowFlags(returnType, args[0], args[1], false);
            return true;
        }

        private bool TryResolveFixedCall3(ExprInfo[] args, FastType expectedAll, FastType returnType, out ExprInfo info)
        {
            info = default;
            if (!IsImplicitlyConvertible(plan, args[0], expectedAll) ||
                !IsImplicitlyConvertible(plan, args[1], expectedAll) ||
                !IsImplicitlyConvertible(plan, args[2], expectedAll))
            {
                return false;
            }
            info = CombineFlowFlags(returnType, CombineFlowFlags(returnType, args[0], args[1], false), args[2], false);
            return true;
        }

        private static ExprInfo CopyFlowFlags(FastType type, in ExprInfo src) => new(
            type,
            IsThreadVarying: src.IsThreadVarying,
            IsIntraBlockVarying: src.IsIntraBlockVarying,
            MayBeThreadVarying: src.MayBeThreadVarying,
            MayBeIntraBlockVarying: src.MayBeIntraBlockVarying);

        private bool CheckGlobalWriteRace(in ExprInfo target)
        {
            if (method.Kind != CudaFunctionKind.Global || isThreadGuarded || !target.IsGlobalMemoryLocation)
                return true;
            return target.IsAddressThreadVarying;
        }

        private bool IsSingleThreadGuard(FastExpr expr)
        {
            var unwrapped = UnwrapParens(expr);
            if (unwrapped is FastBinaryExpr { Operator: FastTokenKind.AmpAmp } andOp)
                return IsSingleThreadGuard(andOp.Left) || IsSingleThreadGuard(andOp.Right);
            if (unwrapped is FastBinaryExpr { Operator: FastTokenKind.EqEq } eq)
            {
                return (IsCanonicalSingleThreadIndex(eq.Left) && TryInspectConstInt(eq.Right, out _)) ||
                    (IsCanonicalSingleThreadIndex(eq.Right) && TryInspectConstInt(eq.Left, out _));
            }
            if (unwrapped is FastBinaryExpr { Operator: FastTokenKind.Lt } lt)
                return IsCanonicalSingleThreadIndex(lt.Left, allowNegative: false) && TryInspectConstInt(lt.Right, out var bound) && bound == 1;
            if (unwrapped is FastBinaryExpr { Operator: FastTokenKind.LtEq } le)
                return IsCanonicalSingleThreadIndex(le.Left, allowNegative: false) && TryInspectConstInt(le.Right, out var bound) && bound == 0;
            return false;
        }

        private bool IsSingleThreadDisqualifyingGuard(FastExpr expr)
        {
            var unwrapped = UnwrapParens(expr);
            if (unwrapped is FastBinaryExpr { Operator: FastTokenKind.PipePipe } orOp)
                return IsSingleThreadDisqualifyingGuard(orOp.Left) || IsSingleThreadDisqualifyingGuard(orOp.Right);
            if (unwrapped is FastBinaryExpr { Operator: FastTokenKind.BangEq } ne)
            {
                return (IsCanonicalSingleThreadIndex(ne.Left) && TryInspectConstInt(ne.Right, out _)) ||
                    (IsCanonicalSingleThreadIndex(ne.Right) && TryInspectConstInt(ne.Left, out _));
            }
            if (unwrapped is FastBinaryExpr { Operator: FastTokenKind.Gt } gt)
                return IsCanonicalSingleThreadIndex(gt.Left, allowNegative: false) && TryInspectConstInt(gt.Right, out var bound) && bound == 0;
            if (unwrapped is FastBinaryExpr { Operator: FastTokenKind.GtEq } ge)
                return IsCanonicalSingleThreadIndex(ge.Left, allowNegative: false) && TryInspectConstInt(ge.Right, out var bound) && bound == 1;
            return unwrapped is FastUnaryExpr { Operator: FastTokenKind.Bang, IsPostfix: false } notOp &&
                IsSingleThreadGuard(notOp.Operand);
        }

        private bool IsCanonicalSingleThreadIndex(FastExpr expr, bool allowNegative = true) => UnwrapParens(expr) switch
        {
            FastIdentExpr ident when activeVars.TryGetValue(ident.Name, out var entry) =>
                entry.IsCanonicalSingleThreadIndex,
            FastMemberExpr { IsArrow: false, MemberName: "x" or "y" or "z" } member =>
                IsThreadIdxExpr(member.Target),
            FastCastExpr cast => IsCanonicalSingleThreadIndex(cast.Operand, allowNegative),
            FastUnaryExpr { Operator: FastTokenKind.Plus, IsPostfix: false } unary =>
                IsCanonicalSingleThreadIndex(unary.Operand, allowNegative),
            FastUnaryExpr { Operator: FastTokenKind.Minus, IsPostfix: false } unary when allowNegative =>
                IsCanonicalSingleThreadIndex(unary.Operand, allowNegative: true),
            FastBinaryExpr { Operator: FastTokenKind.Plus } binary =>
                (IsCanonicalSingleThreadIndex(binary.Left, allowNegative) && IsIntraBlockUniformExpr(binary.Right)) ||
                (IsIntraBlockUniformExpr(binary.Left) && IsCanonicalSingleThreadIndex(binary.Right, allowNegative)),
            FastBinaryExpr { Operator: FastTokenKind.Minus } binary when allowNegative =>
                (IsCanonicalSingleThreadIndex(binary.Left, allowNegative: true) && IsIntraBlockUniformExpr(binary.Right)) ||
                (IsIntraBlockUniformExpr(binary.Left) && IsCanonicalSingleThreadIndex(binary.Right, allowNegative: true)),
            FastBinaryExpr { Operator: FastTokenKind.Star } binary =>
                (IsCanonicalSingleThreadIndex(binary.Left, allowNegative) && IsNonZeroIntraBlockUniformExpr(binary.Right)) ||
                (IsNonZeroIntraBlockUniformExpr(binary.Left) && IsCanonicalSingleThreadIndex(binary.Right, allowNegative)),
            _ => false
        };

        private bool IsThreadIdxExpr(FastExpr expr) => UnwrapParens(expr) switch
        {
            FastIdentExpr { Name: "threadIdx" } when method.HasStaticCudaCallsUsing => true,
            FastMemberExpr { IsArrow: false, Target: FastIdentExpr { Name: "CudaCalls" }, MemberName: "threadIdx" }
                when method.HasFunctionsUsing => true,
            _ => false
        };

        private bool IsIntraBlockUniformExpr(FastExpr expr) => UnwrapParens(expr) switch
        {
            FastLiteralExpr => true,
            FastIdentExpr { Name: "blockIdx" or "blockDim" or "gridDim" } when method.HasStaticCudaCallsUsing => true,
            FastIdentExpr ident when activeVars.TryGetValue(ident.Name, out var entry) => !entry.MayBeIntraBlockVarying,
            FastMemberExpr { IsArrow: false, Target: FastIdentExpr { Name: "CudaCalls" }, MemberName: "blockIdx" or "blockDim" or "gridDim" }
                when method.HasFunctionsUsing => true,
            FastMemberExpr { IsArrow: false } member => IsIntraBlockUniformExpr(member.Target),
            FastCastExpr cast => IsIntraBlockUniformExpr(cast.Operand),
            FastUnaryExpr { Operator: FastTokenKind.Plus or FastTokenKind.Minus or FastTokenKind.Tilde, IsPostfix: false } unary =>
                IsIntraBlockUniformExpr(unary.Operand),
            FastBinaryExpr binary =>
                IsIntraBlockUniformExpr(binary.Left) && IsIntraBlockUniformExpr(binary.Right),
            _ => false
        };

        private bool IsNonZeroIntraBlockUniformExpr(FastExpr expr) =>
            IsIntraBlockUniformExpr(expr) && !(TryInspectConstInt(expr, out var value) && value == 0);

        private bool AreSyntacticallySameSimpleRef(FastExpr left, FastExpr right)
        {
            var lhs = UnwrapParens(left);
            var rhs = UnwrapParens(right);
            if (lhs is FastIdentExpr leftIdent && rhs is FastIdentExpr rightIdent)
            {
                return string.Equals(leftIdent.Name, rightIdent.Name, StringComparison.Ordinal) &&
                    activeVars.ContainsKey(leftIdent.Name);
            }
            if (lhs is FastMemberExpr leftMember && rhs is FastMemberExpr rightMember)
            {
                return leftMember.IsArrow == rightMember.IsArrow &&
                    string.Equals(leftMember.MemberName, rightMember.MemberName, StringComparison.Ordinal) &&
                    AreSyntacticallySameSimpleRef(leftMember.Target, rightMember.Target);
            }
            return false;
        }

        private bool TryInspectConstInt(FastExpr expr, out long value)
        {
            switch (UnwrapParens(expr))
            {
                case FastLiteralExpr { Kind: FastLiteralKind.Int or FastLiteralKind.Long or FastLiteralKind.Char } lit:
                    value = lit.SignedValue;
                    return true;
                case FastLiteralExpr { Kind: FastLiteralKind.UInt or FastLiteralKind.ULong } ulit
                    when ulit.UnsignedValue <= long.MaxValue:
                    value = (long)ulit.UnsignedValue;
                    return true;
                case FastIdentExpr ident when activeVars.TryGetValue(ident.Name, out var entry) && entry.IsConst && entry.HasConstInt:
                    value = entry.ConstIntValue;
                    return true;
                case FastUnaryExpr { Operator: FastTokenKind.Plus or FastTokenKind.Minus or FastTokenKind.Tilde, IsPostfix: false } unary
                    when TryInspectConstInt(unary.Operand, out var inner):
                    return TryFoldConstantUnaryInt(unary.Operator, FastPrimitiveKind.Long, inner, out value);
                case FastCastExpr cast when TryInspectConstInt(cast.Operand, out value):
                    return true;
                default:
                    value = 0;
                    return false;
            }
        }

        private bool IsPureIntraBlockVarying(FastExpr expr, bool mayBe) => UnwrapParens(expr) switch
        {
            FastIdentExpr ident when activeVars.TryGetValue(ident.Name, out var entry) =>
                mayBe ? entry.MayBeIntraBlockVarying : entry.IsIntraBlockVarying,
            FastIdentExpr { Name: "threadIdx" } when method.HasStaticCudaCallsUsing => true,
            FastMemberExpr { IsArrow: false, Target: FastIdentExpr { Name: "CudaCalls" }, MemberName: "threadIdx" }
                when method.HasFunctionsUsing => true,
            FastMemberExpr { IsArrow: false } member => IsPureIntraBlockVarying(member.Target, mayBe),
            FastCastExpr cast => IsPureIntraBlockVarying(cast.Operand, mayBe),
            FastUnaryExpr { IsPostfix: false } unary => IsPureIntraBlockVarying(unary.Operand, mayBe),
            FastBinaryExpr binary =>
                IsPureIntraBlockVarying(binary.Left, mayBe) || IsPureIntraBlockVarying(binary.Right, mayBe),
            _ => false
        };

        private static bool IsBoolType(FastType type) => !type.IsPointer && type.Kind == FastPrimitiveKind.Bool;

        private static FastExpr UnwrapParens(FastExpr expr)
        {
            while (expr is FastParenExpr paren)
                expr = paren.Inner;
            return expr;
        }
    }
}
