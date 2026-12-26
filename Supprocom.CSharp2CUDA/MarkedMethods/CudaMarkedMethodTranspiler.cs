using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class CudaMarkedMethodTranspiler
{
    private const string TranspileAttributeName = "Supprocom.CSharp2CUDA.TranspileToCUDAAttribute";
    private const string LoopAttributeName = "Supprocom.CSharp2CUDA.CudaLoopAttribute";

    public static List<MethodDeclarationSyntax> FindMarkedMethods(
        CSharpCompilation compilation,
        INamedTypeSymbol? attribute,
        bool validateInvalidTargets,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var methods = new List<MethodDeclarationSyntax>();
        if (attribute is null)
            return methods;

        foreach (var tree in compilation.SyntaxTrees)
        {
            var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
            foreach (var candidate in tree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>())
            {
                if (model.GetDeclaredSymbol(candidate) is not IMethodSymbol symbol)
                    continue;
                if (!HasAttribute(symbol, attribute))
                    continue;
                if (!symbol.IsStatic || symbol.IsGenericMethod || symbol.ReturnsByRef || symbol.ReturnsByRefReadonly)
                {
                    if (validateInvalidTargets)
                    {
                        diagnostics.Add(Diagnostic.Create(
                            CudaDiagnostics.InvalidTranslationUnit,
                            candidate.Identifier.GetLocation(),
                            symbol.Name));
                    }
                    continue;
                }
                methods.Add(candidate);
            }
        }
        return methods;
    }

    public static CudaTranspilationResult Transpile(
        CSharpCompilation compilation,
        IReadOnlyList<MethodDeclarationSyntax> markedMethods,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var context = new MarkedContext(compilation, options, diagnostics);
        var queue = new Queue<MarkedMethodPlan>();

        foreach (var syntax in markedMethods)
        {
            var model = compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
            if (model.GetDeclaredSymbol(syntax) is not IMethodSymbol symbol)
                continue;
            var plan = CreateMethodPlan(symbol, syntax, model, isEntryPoint: true, context);
            context.EntryPoints.Add(plan);
            context.Methods[symbol] = plan;
            queue.Enqueue(plan);
        }

        DiscoverReachableMembers(context, queue);
        if (context.HasErrors())
            return Failed(diagnostics);

        ClassifyParameterMutability(context);
        var loopAnalysis = new CudaLoopDependencyAnalysis(context);
        foreach (var method in context.Methods.Values)
            loopAnalysis.Analyze(method);
        if (context.HasErrors())
            return Failed(diagnostics);

        var emitter = new CudaMarkedMethodEmitter(context);
        var output = emitter.Emit();
        if (context.HasErrors())
            return Failed(diagnostics);

        var entryPoints = context.EntryPoints
            .Select(static m => new CudaEntryPoint(
                $"{m.Symbol.ContainingType?.ToDisplayString()}.{m.Symbol.Name}",
                m.EmittedName))
            .ToImmutableArray();
        var manifest = BuildManifest(context, emitter);
        return new CudaTranspilationResult(
            output.Source,
            diagnostics.ToImmutable(),
            GetRequestedOutputPath(context),
            entryPoints,
            output.SourceMap,
            manifest);
    }

    private static CudaTranspilationResult Failed(ImmutableArray<Diagnostic>.Builder diagnostics) =>
        new(string.Empty, diagnostics.ToImmutable());

    private static string? GetRequestedOutputPath(MarkedContext context)
    {
        var attribute = context.Compilation.GetTypeByMetadataName(TranspileAttributeName);
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(context.EntryPoints))
        {
            var marker = entry.Symbol.GetAttributes().FirstOrDefault(item =>
                SymbolEqualityComparer.Default.Equals(item.AttributeClass, attribute));
            if (marker is { ConstructorArguments: [{ Value: string path }] } &&
                !string.IsNullOrWhiteSpace(path) &&
                CudaOutputPath.TryNormalize(path, out var normalized))
            {
                return normalized;
            }
        }
        return null;
    }

    private static MarkedMethodPlan CreateMethodPlan(
        IMethodSymbol symbol,
        MethodDeclarationSyntax syntax,
        SemanticModel model,
        bool isEntryPoint,
        MarkedContext context)
    {
        var emittedName = isEntryPoint
            ? symbol.Name
            : BuildDeviceMethodName(symbol);
        var loopOrders = ReadLoopOrders(symbol, context);
        var parameters = symbol.Parameters
            .Select(static p => CreateParam(p))
            .ToImmutableArray();
        var (returnKind, returnElem, tupleFields) = ClassifyReturnType(symbol.ReturnType);
        var plan = new MarkedMethodPlan(
            symbol,
            syntax,
            model,
            emittedName,
            isEntryPoint,
            parameters,
            returnKind,
            returnElem,
            tupleFields,
            loopOrders);
        if (symbol.Parameters.Any(static p => IsNullableType(p.Type)) ||
            IsNullableType(symbol.ReturnType))
        {
            plan.UsesNullable = true;
            context.UsesNullable = true;
        }
        return plan;
    }

    private static string BuildDeviceMethodName(IMethodSymbol symbol)
    {
        var type = symbol.ContainingType?.Name;
        return string.IsNullOrEmpty(type) ? symbol.Name : $"{type}_{symbol.Name}";
    }

    private static ImmutableDictionary<string, CudaLoopOrder> ReadLoopOrders(IMethodSymbol symbol, MarkedContext context)
    {
        var attrType = context.Compilation.GetTypeByMetadataName(LoopAttributeName);
        if (attrType is null)
            return ImmutableDictionary<string, CudaLoopOrder>.Empty;
        var builder = ImmutableDictionary.CreateBuilder<string, CudaLoopOrder>(StringComparer.Ordinal);
        foreach (var attr in symbol.GetAttributes())
        {
            if (!SymbolEqualityComparer.Default.Equals(attr.AttributeClass, attrType))
                continue;
            if (attr.ConstructorArguments is [{ Value: string variable }, { Value: int rawOrder }])
                builder[variable] = (CudaLoopOrder)rawOrder;
        }
        return builder.ToImmutable();
    }

    private static MarkedParam CreateParam(IParameterSymbol param)
    {
        if (param.RefKind is RefKind.Ref or RefKind.Out && !IsSequenceType(param.Type, out _))
            return new MarkedParam(param, param.Name, MarkedParamKind.RefOrOutScalar, param.Type, false);
        if (param.Type is IArrayTypeSymbol { Rank: 2 } array2D)
            return new MarkedParam(param, param.Name, MarkedParamKind.Array2D, array2D.ElementType, true);
        if (IsSequenceType(param.Type, out var elemType))
            return new MarkedParam(param, param.Name, MarkedParamKind.ReadOnlySequence, elemType, true);
        return new MarkedParam(param, param.Name, MarkedParamKind.Scalar, param.Type, true);
    }

    private static (MarkedReturnKind Kind, ITypeSymbol? ElementType, ImmutableArray<MarkedTupleField> TupleFields)
        ClassifyReturnType(ITypeSymbol returnType)
    {
        if (returnType.SpecialType == SpecialType.System_Void)
            return (MarkedReturnKind.Void, null, []);
        if (returnType is INamedTypeSymbol { IsTupleType: true } tuple)
        {
            var fields = tuple.TupleElements
                .Select(static (element, index) => new MarkedTupleField(
                    string.IsNullOrEmpty(element.Name) ? $"Item{index + 1}" : element.Name,
                    element.Type))
                .ToImmutableArray();
            return (MarkedReturnKind.Tuple, null, fields);
        }
        if (returnType is IArrayTypeSymbol { Rank: 1 } array)
            return (MarkedReturnKind.Sequence, array.ElementType, []);
        if (returnType is INamedTypeSymbol { Name: "List", TypeArguments.Length: 1 } list &&
            string.Equals(list.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal))
        {
            return (MarkedReturnKind.Sequence, list.TypeArguments[0], []);
        }
        return (MarkedReturnKind.Scalar, returnType, []);
    }

    private static void DiscoverReachableMembers(MarkedContext context, Queue<MarkedMethodPlan> queue)
    {
        while (queue.Count > 0)
        {
            var current = queue.Dequeue();
            var body = (SyntaxNode?)current.Syntax.Body ?? current.Syntax.ExpressionBody?.Expression;
            if (body is null)
                continue;
            var root = current.Model.GetOperation(body);
            if (root is null)
                continue;

            RegisterStructTypesInMethod(current, context);
            foreach (var node in root.DescendantsAndSelf())
            {
                InspectNode(node, current, context, queue);
            }
        }
    }

    private static void RegisterStructTypesInMethod(MarkedMethodPlan method, MarkedContext context)
    {
        foreach (var param in method.Symbol.Parameters)
            RegisterStructIfNeeded(param.Type, context);
        RegisterStructIfNeeded(method.Symbol.ReturnType, context);
    }

    private static void RegisterStructIfNeeded(ITypeSymbol? type, MarkedContext context)
    {
        if (type is null)
            return;
        if (IsNullableType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } nullable)
        {
            context.UsesNullable = true;
            RegisterStructIfNeeded(nullable.TypeArguments[0], context);
            return;
        }
        if (type is IArrayTypeSymbol array)
        {
            RegisterStructIfNeeded(array.ElementType, context);
            return;
        }
        if (type is INamedTypeSymbol { IsTupleType: true } tuple)
        {
            foreach (var elem in tuple.TupleElements)
                RegisterStructIfNeeded(elem.Type, context);
            return;
        }
        if (type is INamedTypeSymbol { TypeKind: TypeKind.Struct, SpecialType: SpecialType.None } named &&
            !named.ContainingNamespace.ToDisplayString().StartsWith("System", StringComparison.Ordinal) &&
            context.StructSet.Add(named))
        {
            foreach (var field in named.GetMembers().OfType<IFieldSymbol>().Where(static f => !f.IsStatic))
                RegisterStructIfNeeded(field.Type, context);
            context.Structs.Add(named);
        }
    }

    private static void InspectNode(
        IOperation node,
        MarkedMethodPlan current,
        MarkedContext context,
        Queue<MarkedMethodPlan> queue)
    {
        switch (node)
        {
            case ILocalReferenceOperation localRef when IsNullableType(localRef.Local.Type):
                current.UsesNullable = true;
                context.UsesNullable = true;
                break;
            case IVariableDeclaratorOperation declarator:
                RegisterStructIfNeeded(declarator.Symbol.Type, context);
                break;
            case IInvocationOperation invocation:
                HandleInvocationDiscovery(invocation, current, context, queue);
                break;
            case IFieldReferenceOperation fieldRef when fieldRef.Field.IsStatic:
                HandleStaticFieldDiscovery(fieldRef, current, context, queue);
                break;
            case IPropertyReferenceOperation propRef when propRef.Property.IsStatic:
                HandleStaticPropertyDiscovery(propRef, current, context);
                break;
            case IObjectCreationOperation creation:
                RegisterStructIfNeeded(creation.Type, context);
                if (creation.Type is INamedTypeSymbol { TypeKind: TypeKind.Struct } &&
                    creation.Constructor is { DeclaringSyntaxReferences.Length: > 0 })
                {
                    break;
                }
                if (string.Equals(creation.Type?.ToDisplayString(), "System.Random", StringComparison.Ordinal))
                {
                    context.RefuseMethod(
                        creation.Constructor!,
                        current.Symbol,
                        creation.Syntax.GetLocation(),
                        "System.Random has no deterministic CUDA translation without a seed",
                        "Pass a seed or precomputed values as a parameter");
                }
                break;
        }
    }

    private static void HandleInvocationDiscovery(
        IInvocationOperation invocation,
        MarkedMethodPlan current,
        MarkedContext context,
        Queue<MarkedMethodPlan> queue)
    {
        var method = invocation.TargetMethod;
        if (MarkedContext.IsNonExactMathMethod(method))
        {
            context.RefuseMethod(
                method,
                current.Symbol,
                invocation.Syntax.GetLocation(),
                $".NET's {method.ContainingType.Name}.{method.Name} differs from CUDA's version in the last digits and has no C# source",
                $"Use Cuda.{method.Name} if CUDA's rounding is intended");
            return;
        }
        if (IsSupportedIntrinsic(method))
        {
            if (IsErrorThrowingIntrinsic(method))
                current.UsesError = true;
            return;
        }
        if (context.Methods.TryGetValue(method, out var existing))
        {
            foreach (ref readonly var used in CollectionsMarshal.AsSpan(existing.UsedStatics))
            {
                if (!current.UsedStatics.Contains(used))
                    current.UsedStatics.Add(used);
            }
            return;
        }
        if (method.DeclaringSyntaxReferences.FirstOrDefault()?.GetSyntax() is MethodDeclarationSyntax syntax &&
            context.Compilation.ContainsSyntaxTree(syntax.SyntaxTree))
        {
            var model = context.Compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
            var plan = CreateMethodPlan(method, syntax, model, isEntryPoint: false, context);
            context.Methods[method] = plan;
            queue.Enqueue(plan);
            return;
        }
        context.RefuseMethod(
            method,
            current.Symbol,
            invocation.Syntax.GetLocation(),
            "it has no C# source available to translate",
            "Call it before the marked method and pass the result as a parameter");
    }

    private static void HandleStaticFieldDiscovery(
        IFieldReferenceOperation fieldRef,
        MarkedMethodPlan current,
        MarkedContext context,
        Queue<MarkedMethodPlan> queue)
    {
        var field = fieldRef.Field;
        if (field.HasConstantValue)
            return;
        if (IsWrittenTarget(fieldRef))
            context.WrittenStatics.Add(field);

        if (!context.Statics.TryGetValue(field, out var entry))
        {
            entry = ClassifyStaticField(field, context);
            if (entry is null)
                return;
            context.Statics[field] = entry;
            _ = queue;
        }
        else if (context.WrittenStatics.Contains(field) && entry.Kind != MarkedStaticKind.WrittenParameter)
        {
            entry = entry with { Kind = MarkedStaticKind.WrittenParameter };
            context.Statics[field] = entry;
        }
        if (!current.UsedStatics.Exists(s => SymbolEqualityComparer.Default.Equals(s.Symbol, field)))
            current.UsedStatics.Add(entry);
    }

    private static MarkedStaticEntry? ClassifyStaticField(IFieldSymbol field, MarkedContext context)
    {
        var sourceDisplay = $"{field.ContainingType?.Name}.{field.Name}";
        var isArray = field.Type is IArrayTypeSymbol { Rank: 1 };
        var elemType = field.Type is IArrayTypeSymbol arr ? arr.ElementType : field.Type;
        var syntax = field.DeclaringSyntaxReferences.FirstOrDefault()?.GetSyntax() as VariableDeclaratorSyntax;

        if (isArray && field.IsReadOnly && syntax?.Initializer?.Value is { } initExpr)
        {
            var model = context.Compilation.GetSemanticModel(initExpr.SyntaxTree, ignoreAccessibility: true);
            if (TryExtractLiteralElements(initExpr, model, elemType, out var values))
            {
                return new MarkedStaticEntry(
                    field,
                    field.Name,
                    MarkedStaticKind.LiteralDeviceConst,
                    elemType,
                    true,
                    values.Length,
                    values,
                    sourceDisplay);
            }
            return new MarkedStaticEntry(
                field,
                field.Name,
                MarkedStaticKind.ComputedParameter,
                elemType,
                true,
                0,
                [],
                sourceDisplay);
        }

        if (context.WrittenStatics.Contains(field) || !field.IsReadOnly)
        {
            return new MarkedStaticEntry(
                field,
                field.Name,
                MarkedStaticKind.WrittenParameter,
                elemType,
                isArray,
                0,
                [],
                sourceDisplay);
        }
        return null;
    }

    private static void HandleStaticPropertyDiscovery(
        IPropertyReferenceOperation propRef,
        MarkedMethodPlan current,
        MarkedContext context)
    {
        var property = propRef.Property;
        if (property.Type is not INamedTypeSymbol { Name: "ReadOnlySpan", TypeArguments.Length: 1 } spanType)
            return;
        if (context.Statics.TryGetValue(property, out var existing))
        {
            if (!current.UsedStatics.Exists(s => SymbolEqualityComparer.Default.Equals(s.Symbol, property)))
                current.UsedStatics.Add(existing);
            return;
        }
        var syntax = property.DeclaringSyntaxReferences.FirstOrDefault()?.GetSyntax() as PropertyDeclarationSyntax;
        var expr = syntax?.ExpressionBody?.Expression ?? syntax?.Initializer?.Value;
        if (expr is null)
            return;
        var model = context.Compilation.GetSemanticModel(expr.SyntaxTree, ignoreAccessibility: true);
        if (!TryExtractLiteralElements(expr, model, spanType.TypeArguments[0], out var values))
            return;
        var entry = new MarkedStaticEntry(
            property,
            property.Name,
            MarkedStaticKind.LiteralDeviceConst,
            spanType.TypeArguments[0],
            true,
            values.Length,
            values,
            $"{property.ContainingType?.Name}.{property.Name}");
        context.Statics[property] = entry;
        current.UsedStatics.Add(entry);
    }

    private static bool TryExtractLiteralElements(
        ExpressionSyntax expr,
        SemanticModel model,
        ITypeSymbol elementType,
        out ImmutableArray<string> literals)
    {
        IEnumerable<ExpressionSyntax>? items = expr switch
        {
            CollectionExpressionSyntax collection => collection.Elements
                .OfType<ExpressionElementSyntax>()
                .Select(static e => e.Expression),
            ArrayCreationExpressionSyntax { Initializer: { } init } => init.Expressions,
            ImplicitArrayCreationExpressionSyntax { Initializer: { } init } => init.Expressions,
            _ => null
        };
        if (items is null)
        {
            literals = [];
            return false;
        }
        var builder = ImmutableArray.CreateBuilder<string>();
        foreach (var item in items)
        {
            var constant = model.GetConstantValue(item);
            if (!constant.HasValue || constant.Value is null)
            {
                literals = [];
                return false;
            }
            builder.Add(FormatConstantLiteral(constant.Value, elementType));
        }
        literals = builder.ToImmutable();
        return builder.Count > 0;
    }

    private static string FormatConstantLiteral(object value, ITypeSymbol elementType) => elementType.SpecialType switch
    {
        SpecialType.System_Double => Convert.ToDouble(value, CultureInfo.InvariantCulture).ToString("R", CultureInfo.InvariantCulture),
        SpecialType.System_Single => Convert.ToSingle(value, CultureInfo.InvariantCulture).ToString("R", CultureInfo.InvariantCulture) + "f",
        SpecialType.System_Byte or SpecialType.System_UInt16 or SpecialType.System_UInt32 =>
            Convert.ToUInt64(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture) + "u",
        SpecialType.System_UInt64 =>
            Convert.ToUInt64(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture) + "ull",
        SpecialType.System_Int64 =>
            Convert.ToInt64(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture) + "ll",
        SpecialType.System_Boolean => value is true ? "true" : "false",
        SpecialType.System_Char => ((int)Convert.ToChar(value, CultureInfo.InvariantCulture)).ToString(CultureInfo.InvariantCulture),
        _ => Convert.ToInt64(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture)
    };

    private static void ClassifyParameterMutability(MarkedContext context)
    {
        foreach (var method in context.Methods.Values)
        {
            var body = (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression;
            if (body is null)
                continue;
            var root = method.Model.GetOperation(body);
            if (root is null)
                continue;

            var writtenParams = CollectWrittenParameters(root);
            var updated = ImmutableArray.CreateBuilder<MarkedParam>(method.Parameters.Length);
            foreach (var param in method.Parameters)
            {
                if (writtenParams.Contains(param.Symbol))
                {
                    var isList = param.Symbol.Type is INamedTypeSymbol { Name: "List" };
                    var newKind = param.Kind switch
                    {
                        MarkedParamKind.ReadOnlySequence when isList => MarkedParamKind.WritableList,
                        MarkedParamKind.ReadOnlySequence => MarkedParamKind.WritableSequence,
                        _ => param.Kind
                    };
                    updated.Add(param with { Kind = newKind, IsReadOnly = false });
                }
                else
                {
                    updated.Add(param);
                }
            }
            PropagateParameterUpdates(method, updated.MoveToImmutable(), context);
        }
    }

    private static void PropagateParameterUpdates(
        MarkedMethodPlan method,
        ImmutableArray<MarkedParam> updated,
        MarkedContext context)
    {
        var replacement = new MarkedMethodPlan(
            method.Symbol,
            method.Syntax,
            method.Model,
            method.EmittedName,
            method.IsEntryPoint,
            updated,
            method.ReturnKind,
            method.ReturnElementType,
            method.TupleFields,
            method.LoopOrders)
        {
            UsesError = method.UsesError,
            UsesNullable = method.UsesNullable
        };
        replacement.UsedStatics.AddRange(method.UsedStatics);
        context.Methods[method.Symbol] = replacement;
        var entryIndex = context.EntryPoints.IndexOf(method);
        if (entryIndex >= 0)
            context.EntryPoints[entryIndex] = replacement;
    }

    private static HashSet<IParameterSymbol> CollectWrittenParameters(IOperation root)
    {
        var written = new HashSet<IParameterSymbol>(SymbolEqualityComparer.Default);
        foreach (var node in root.DescendantsAndSelf())
        {
            switch (node)
            {
                case ISimpleAssignmentOperation assignment:
                    MarkWrittenParam(assignment.Target, written);
                    break;
                case ICompoundAssignmentOperation compound:
                    MarkWrittenParam(compound.Target, written);
                    break;
                case IIncrementOrDecrementOperation increment:
                    MarkWrittenParam(increment.Target, written);
                    break;
                case IInvocationOperation invocation
                    when string.Equals(invocation.TargetMethod.ContainingType?.ToDisplayString(), "System.Array", StringComparison.Ordinal) &&
                         invocation.TargetMethod.Name is "Fill" or "Clear" &&
                         invocation.Arguments.Length >= 1:
                    MarkWrittenParam(invocation.Arguments[0].Value, written);
                    break;
                case IInvocationOperation invocation
                    when invocation.Instance is IParameterReferenceOperation listParam &&
                         invocation.TargetMethod.Name is "Add" or "Clear":
                    written.Add(listParam.Parameter);
                    break;
            }
        }
        return written;
    }

    private static void MarkWrittenParam(IOperation target, HashSet<IParameterSymbol> written)
    {
        switch (target)
        {
            case IArrayElementReferenceOperation { ArrayReference: IParameterReferenceOperation param }:
                written.Add(param.Parameter);
                break;
            case IPropertyReferenceOperation { Property.IsIndexer: true, Instance: IParameterReferenceOperation param }:
                written.Add(param.Parameter);
                break;
            case IParameterReferenceOperation param:
                written.Add(param.Parameter);
                break;
        }
    }

    private static bool IsWrittenTarget(IOperation op) =>
        op.Parent is ISimpleAssignmentOperation a && ReferenceEquals(a.Target, op) ||
        op.Parent is ICompoundAssignmentOperation c && ReferenceEquals(c.Target, op) ||
        op.Parent is IIncrementOrDecrementOperation ||
        op.Parent is IArgumentOperation { Parameter.RefKind: RefKind.Ref or RefKind.Out };

    internal static bool IsSupportedIntrinsic(IMethodSymbol method)
    {
        if (MarkedContext.IsExactMathMethod(method))
            return true;
        if (method.ContainingType?.SpecialType is SpecialType.System_Double or SpecialType.System_Single)
        {
            return method.Name is "IsNaN" or "IsInfinity" or "IsFinite" or "IsPositiveInfinity" or
                "IsNegativeInfinity" or "IsNegative" or "IsNormal" or "IsSubnormal";
        }
        if (method.ContainingType?.SpecialType == SpecialType.System_Array)
            return method.Name is "Fill" or "Clear" or "GetLength";
        var typeName = method.ContainingType?.ToDisplayString();
        return typeName switch
        {
            "System.ArgumentNullException" =>
                string.Equals(method.Name, "ThrowIfNull", StringComparison.Ordinal),
            "System.ArgumentOutOfRangeException" =>
                method.Name is "ThrowIfNegative" or "ThrowIfNegativeOrZero" or "ThrowIfZero" or
                    "ThrowIfEqual" or "ThrowIfNotEqual" or "ThrowIfGreaterThan" or
                    "ThrowIfGreaterThanOrEqual" or "ThrowIfLessThan" or "ThrowIfLessThanOrEqual",
            "System.Array" =>
                method.Name is "Fill" or "Clear" or "GetLength",
            "System.Threading.Interlocked" =>
                method.Name is "Increment" or "Decrement" or "Add",
            _ when IsNullableType(method.ContainingType) &&
                   string.Equals(method.Name, "GetValueOrDefault", StringComparison.Ordinal) => true,
            _ when method.ContainingType is { Name: "List" } &&
                   method.Name is "Add" or "Clear" => true,
            _ => false
        };
    }

    private static bool IsErrorThrowingIntrinsic(IMethodSymbol method)
    {
        var typeName = method.ContainingType?.ToDisplayString();
        return typeName is "System.ArgumentNullException" or "System.ArgumentOutOfRangeException";
    }

    internal static bool IsSequenceType(ITypeSymbol type, out ITypeSymbol elementType)
    {
        if (type is IArrayTypeSymbol { Rank: 1 } array)
        {
            elementType = array.ElementType;
            return true;
        }
        if (type is INamedTypeSymbol { TypeArguments.Length: 1 } named)
        {
            var ns = named.ContainingNamespace?.ToDisplayString();
            if ((string.Equals(ns, "System", StringComparison.Ordinal) &&
                 named.Name is "Span" or "ReadOnlySpan") ||
                (string.Equals(ns, "System.Collections.Generic", StringComparison.Ordinal) &&
                 named.Name is "List" or "IReadOnlyList" or "IList" or "IEnumerable"))
            {
                elementType = named.TypeArguments[0];
                return true;
            }
        }
        elementType = null!;
        return false;
    }

    internal static bool IsNullableType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { OriginalDefinition.SpecialType: SpecialType.System_Nullable_T };

    private static bool HasAttribute(ISymbol symbol, INamedTypeSymbol attribute) =>
        symbol.GetAttributes().Any(item => SymbolEqualityComparer.Default.Equals(item.AttributeClass, attribute));

    private static CudaModuleManifest BuildManifest(MarkedContext context, CudaMarkedMethodEmitter emitter)
    {
        var kernels = context.EntryPoints
            .Select(method => new CudaManifestKernel(
                method.EmittedName,
                $"{method.Symbol.ContainingType?.ToDisplayString()}.{method.Symbol.Name}",
                emitter.BuildKernelManifestParameters(method)))
            .ToImmutableArray();
        var functions = context.Methods.Values
            .Where(static m => !m.IsEntryPoint)
            .Select(method => new CudaManifestFunction(
                method.EmittedName,
                $"{method.Symbol.ContainingType?.ToDisplayString()}.{method.Symbol.Name}",
                emitter.FormatType(method.Symbol.ReturnType),
                emitter.BuildKernelManifestParameters(method),
                CudaManifestFunctionKind.Defined))
            .ToImmutableArray();
        return new CudaModuleManifest(kernels, functions, [], [], []);
    }
}
