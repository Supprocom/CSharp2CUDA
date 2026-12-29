using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA;

internal sealed partial class CudaEmissionPlan
{
    internal const string RestrictAttributeName = "Supprocom.CSharp2CUDA.CudaRestrictAttribute";
    internal const string LaunchBoundsAttributeName = "Supprocom.CSharp2CUDA.CudaLaunchBoundsAttribute";
    internal const string MaxRegistersAttributeName = "Supprocom.CSharp2CUDA.CudaMaxRegistersAttribute";
    internal const string DeviceMemoryAttributeName = "Supprocom.CSharp2CUDA.CudaDeviceMemoryAttribute";
    internal const string ManagedAttributeName = "Supprocom.CSharp2CUDA.CudaManagedAttribute";
    internal const string TileMemoryAttributeName = "Supprocom.CSharp2CUDA.CudaTileMemoryAttribute";
    internal const string NvPureAttributeName = "Supprocom.CSharp2CUDA.CudaNvPureAttribute";
    internal const string NvAbiAttributeName = "Supprocom.CSharp2CUDA.CudaNvAbiAttribute";
    internal const string MmaThroughputAttributeName = "Supprocom.CSharp2CUDA.CudaMmaThroughputAttribute";
    internal const string AsmAttributeName = "Supprocom.CSharp2CUDA.CudaAsmAttribute";
    internal const string AsmOperandAttributeName = "Supprocom.CSharp2CUDA.CudaAsmOperandAttribute";

    private Dictionary<IFieldSymbol, CudaDeviceVariablePlan>? deviceVariablePlans;
    private List<CudaDeviceVariablePlan>? pendingDeviceVariables;
    private bool hasManagedVariables;

    public ImmutableArray<CudaDeviceVariablePlan> DeviceVariables { get; private set; } = [];

    public bool TryGetDeviceVariable(IFieldSymbol field, out CudaDeviceVariablePlan variable)
    {
        if (deviceVariablePlans is null)
        {
            variable = null!;
            return false;
        }
        return deviceVariablePlans.TryGetValue(field, out variable!);
    }

    private void RecordDeviceVariable(CudaDeviceVariablePlan entry)
    {
        (pendingDeviceVariables ??= []).Add(entry);
        (deviceVariablePlans ??= new Dictionary<IFieldSymbol, CudaDeviceVariablePlan>(SymbolEqualityComparer.Default))[entry.Symbol] = entry;
    }

    public bool IsGridConstantParameter(CudaFunctionPlan function, IParameterSymbol parameter) =>
        function.Kind == CudaFunctionKind.Global &&
        parameter.RefKind == RefKind.In &&
        !IsArrayViewType(parameter.Type) &&
        (parameter.Type is IPointerTypeSymbol || parameter.Type.IsUnmanagedType);

    private bool HasDeviceVariableAttribute(SemanticModel model, FieldDeclarationSyntax syntax)
    {
        if (syntax.AttributeLists.Count == 0)
            return false;
        foreach (var variable in syntax.Declaration.Variables)
        {
            if (model.GetDeclaredSymbol(variable) is IFieldSymbol symbol &&
                TryGetDeviceVariableKind(symbol, out _, out _))
            {
                return true;
            }
        }
        return false;
    }

    private bool TryGetDeviceVariableKind(
        IFieldSymbol symbol,
        out CudaDeviceVariableKind kind,
        out AttributeData attribute)
    {
        var attributes = symbol.GetAttributes();
        if (!attributes.IsEmpty)
        {
            AttributeData? managed = null;
            AttributeData? constant = null;
            AttributeData? tile = null;
            foreach (var candidate in attributes)
            {
                if (candidate.AttributeClass is not { Arity: 0, ContainingType: null } attrClass)
                    continue;
                switch (attrClass.Name)
                {
                    case "CudaDeviceMemoryAttribute" when symbols.IsAttributeType(attrClass, DeviceMemoryAttributeName):
                        kind = CudaDeviceVariableKind.Device;
                        attribute = candidate;
                        return true;
                    case "CudaManagedAttribute" when managed is null && symbols.IsAttributeType(attrClass, ManagedAttributeName):
                        managed = candidate;
                        break;
                    case "CudaConstantAttribute" when constant is null && symbols.IsAttributeType(attrClass, ConstantAttributeName):
                        constant = candidate;
                        break;
                    case "CudaTileMemoryAttribute" when tile is null && symbols.IsAttributeType(attrClass, TileMemoryAttributeName):
                        tile = candidate;
                        break;
                }
            }
            if (TrySelectDeviceVariable(managed, constant, tile, out kind, out attribute))
                return true;
        }
        kind = default;
        attribute = null!;
        return false;
    }

    private static bool TrySelectDeviceVariable(
        AttributeData? managed,
        AttributeData? constant,
        AttributeData? tile,
        out CudaDeviceVariableKind kind,
        out AttributeData attribute)
    {
        if (managed is not null)
        {
            kind = CudaDeviceVariableKind.Managed;
            attribute = managed;
            return true;
        }
        if (constant is not null)
        {
            kind = CudaDeviceVariableKind.ConstantMemory;
            attribute = constant;
            return true;
        }
        if (tile is not null)
        {
            kind = CudaDeviceVariableKind.TileMemory;
            attribute = tile;
            return true;
        }
        kind = default;
        attribute = null!;
        return false;
    }

    private void RegisterDeviceVariable(SemanticModel model, FieldDeclarationSyntax syntax)
    {
        if (syntax.Declaration.Variables.Count != 1)
        {
            ReportInvalidDeviceVariable(syntax, syntax.Declaration.ToString(), "declare one variable per field");
            return;
        }

        var variable = syntax.Declaration.Variables[0];
        if (model.GetDeclaredSymbol(variable) is not IFieldSymbol symbol ||
            !TryGetDeviceVariableKind(symbol, out var kind, out var attribute))
        {
            return;
        }

        var attributeName = kind switch
        {
            CudaDeviceVariableKind.Device => DeviceMemoryAttributeName,
            CudaDeviceVariableKind.Managed => ManagedAttributeName,
            CudaDeviceVariableKind.TileMemory => TileMemoryAttributeName,
            _ => ConstantAttributeName
        };
        if (kind == CudaDeviceVariableKind.TileMemory)
            UsesTileHeader = true;
        if (!HasOnlyAttributes(syntax.AttributeLists, symbol, attributeName))
        {
            ReportInvalidDeviceVariable(syntax, symbol.Name, "conflicting or unsupported attributes");
            return;
        }

        if (!symbol.IsStatic)
        {
            ReportInvalidDeviceVariable(variable, symbol.Name, "field must be static");
            return;
        }

        if (symbol.Type is IArrayTypeSymbol arrayType)
            RegisterDeviceArrayVariable(model, syntax, variable, symbol, kind, attribute, arrayType);
        else
            RegisterDeviceScalarVariable(model, syntax, variable, symbol, kind);
    }

    private bool TryRegisterPlainStaticReadOnlyScalar(SemanticModel model, FieldDeclarationSyntax syntax)
    {
        if (syntax.AttributeLists.Count != 0 || syntax.Declaration.Variables.Count != 1)
            return false;
        var variable = syntax.Declaration.Variables[0];
        if (variable.Initializer?.Value is not { } initializer ||
            !HasStaticAndReadOnlyModifiers(syntax.Modifiers) ||
            model.GetDeclaredSymbol(variable) is not IFieldSymbol
            {
                IsStatic: true,
                IsReadOnly: true,
                IsConst: false
            } symbol ||
            symbol.Type is IArrayTypeSymbol ||
            !symbol.Type.IsUnmanagedType ||
            HasExplicitStaticConstructor(symbol.ContainingType) ||
            !IsFileScopeConstantValue(model.GetConstantValue(initializer)) ||
            !TryFormatScalarInitializer(initializer, model, symbol.Type, out var literal))
        {
            return false;
        }
        var qualifiedName = BuildQualifiedStaticReadOnlyName(symbol, variable.Identifier.ValueText);
        var name = RegisterIdentifier(symbol, qualifiedName, variable.Identifier.GetLocation());
        var entry = new CudaDeviceVariablePlan(
            syntax,
            variable,
            symbol,
            name,
            CudaDeviceVariableKind.ConstantMemory,
            string.Empty,
            literal);
        RecordDeviceVariable(entry);
        return true;
    }

    private static bool HasStaticAndReadOnlyModifiers(SyntaxTokenList modifiers)
    {
        var hasStatic = false;
        var hasReadOnly = false;
        for (var i = 0; i < modifiers.Count; i++)
        {
            switch (modifiers[i].RawKind)
            {
                case (int)SyntaxKind.StaticKeyword:
                    hasStatic = true;
                    break;
                case (int)SyntaxKind.ReadOnlyKeyword:
                    hasReadOnly = true;
                    break;
            }
        }
        return hasStatic && hasReadOnly;
    }

    private static bool HasPartialModifier(SyntaxTokenList modifiers)
    {
        for (var i = 0; i < modifiers.Count; i++)
        {
            if (modifiers[i].RawKind == (int)SyntaxKind.PartialKeyword)
                return true;
        }
        return false;
    }

    private static bool IsFileScopeConstantValue(Optional<object?> constant) =>
        constant.HasValue && constant.Value switch
        {
            float f => float.IsFinite(f) && BitConverter.SingleToUInt32Bits(f) != 0x80000000u,
            double d => double.IsFinite(d) && BitConverter.DoubleToUInt64Bits(d) != 0x8000000000000000ul,
            _ => true
        };

    private string BuildQualifiedStaticReadOnlyName(IFieldSymbol symbol, string fieldName)
    {
        string baseName;
        if (symbol.ContainingType is { ContainingType: null } singleOwner)
        {
            baseName = $"{NormalizeIdentifierPart(singleOwner.Name)}_{NormalizeIdentifierPart(fieldName)}";
        }
        else
        {
            var parts = new Stack<string>();
            parts.Push(NormalizeIdentifierPart(fieldName));
            for (var owner = symbol.ContainingType; owner is not null; owner = owner.ContainingType)
                parts.Push(NormalizeIdentifierPart(owner.Name));
            baseName = string.Join("_", parts);
        }
        var candidate = baseName;
        for (var suffix = 2; usedIdentifierNames.Contains(candidate); suffix++)
            candidate = $"{baseName}_{suffix.ToString(CultureInfo.InvariantCulture)}";
        return candidate;
    }

    private void RegisterDeviceScalarVariable(
        SemanticModel model,
        FieldDeclarationSyntax syntax,
        VariableDeclaratorSyntax variable,
        IFieldSymbol symbol,
        CudaDeviceVariableKind kind)
    {
        if (kind == CudaDeviceVariableKind.Managed && (symbol.IsConst || symbol.IsReadOnly))
        {
            ReportInvalidDeviceVariable(variable, symbol.Name, "managed scalar cannot be const or readonly");
            return;
        }
        if (symbol.IsConst)
        {
            ReportInvalidDeviceVariable(variable, symbol.Name, "field cannot be const");
            return;
        }
        if (!symbol.Type.IsUnmanagedType)
        {
            ReportInvalidDeviceVariable(syntax.Declaration.Type, symbol.Name, "type must be unmanaged");
            return;
        }

        string? literal = null;
        if (variable.Initializer is { Value: { } initializer })
        {
            if (!TryFormatScalarInitializer(initializer, model, symbol.Type, out literal))
            {
                ReportInvalidDeviceVariable(initializer, symbol.Name, "initializer must be a compile-time constant");
                return;
            }
        }

        var name = RegisterIdentifier(symbol, variable.Identifier.ValueText, variable.Identifier.GetLocation());
        var plan = new CudaDeviceVariablePlan(syntax, variable, symbol, name, kind, string.Empty, literal);
        RecordDeviceVariable(plan);
        if (kind == CudaDeviceVariableKind.Managed)
            hasManagedVariables = true;
    }

    private void RegisterDeviceArrayVariable(
        SemanticModel model,
        FieldDeclarationSyntax syntax,
        VariableDeclaratorSyntax variable,
        IFieldSymbol symbol,
        CudaDeviceVariableKind kind,
        AttributeData attribute,
        IArrayTypeSymbol arrayType)
    {
        if (kind != CudaDeviceVariableKind.ConstantMemory && !symbol.IsReadOnly)
        {
            ReportInvalidDeviceVariable(variable, symbol.Name, "array field must be static readonly");
            return;
        }
        if (arrayType.Rank != 1 || !arrayType.ElementType.IsUnmanagedType)
        {
            ReportInvalidDeviceVariable(syntax.Declaration.Type, symbol.Name, "array element type must be unmanaged");
            return;
        }

        var declaredLength = GetOptionalNamedInt(attribute, "Length");
        if (declaredLength is <= 0)
        {
            ReportInvalidDeviceVariable(variable, symbol.Name, "Length must be positive");
            return;
        }

        if (!TryParseDeviceArrayInitializer(
                variable.Initializer?.Value,
                model,
                arrayType.ElementType,
                out var initLength,
                out var literal))
        {
            ReportInvalidDeviceVariable(
                variable.Initializer ?? (SyntaxNode)variable,
                symbol.Name,
                "array initializer must have a constant length and constant elements");
            return;
        }

        if (declaredLength is { } expected && initLength is { } actual && expected != actual)
        {
            ReportInvalidDeviceVariable(
                variable,
                symbol.Name,
                $"Length {expected} does not match initializer length {actual}");
            return;
        }

        var length = declaredLength ?? initLength;
        if (length is not > 0)
        {
            ReportInvalidDeviceVariable(variable, symbol.Name, "array must have a constant positive length");
            return;
        }

        var name = RegisterIdentifier(symbol, variable.Identifier.ValueText, variable.Identifier.GetLocation());
        var plan = new CudaDeviceVariablePlan(syntax, variable, symbol, name, kind, string.Empty, literal, arrayType.ElementType, length.Value);
        RecordDeviceVariable(plan);
        if (kind == CudaDeviceVariableKind.Managed)
            hasManagedVariables = true;
    }

    private static bool TryFormatScalarInitializer(
        ExpressionSyntax initializer,
        SemanticModel model,
        ITypeSymbol targetType,
        out string? literal)
    {
        literal = null;
        var constant = model.GetConstantValue(initializer);
        if (!constant.HasValue)
            return false;
        if (constant.Value is null)
        {
            if (targetType is not IPointerTypeSymbol)
                return false;
            literal = "nullptr";
            return true;
        }
        var value = constant.Value;
        if (GetParameterClrType(targetType.SpecialType) is { } clrType)
        {
            if (!TryConvertConstant(value, clrType, out var converted))
                return false;
            value = converted;
        }
        else if (targetType.TypeKind != TypeKind.Enum)
        {
            return false;
        }
        literal = CudaOperationLowerer.FormatConstant(value, targetType);
        return true;
    }

    private bool TryParseDeviceArrayInitializer(
        ExpressionSyntax? initializer,
        SemanticModel model,
        ITypeSymbol elementType,
        out int? length,
        out string? literal)
    {
        length = null;
        literal = null;
        if (initializer is null)
            return true;

        initializer = WithoutParentheses(initializer);
        if (initializer is ArrayCreationExpressionSyntax { Initializer: null } sizedCreation)
        {
            if (sizedCreation.Type.RankSpecifiers is not [{ Sizes: [var sizeExpr] }] ||
                !TryEvaluateInt(sizeExpr, model, out var size) ||
                size <= 0)
            {
                return false;
            }
            length = size;
            return true;
        }

        int? explicitSize = null;
        if (initializer is ArrayCreationExpressionSyntax { Type.RankSpecifiers: [{ Sizes: [var sizeSyntax] }] } &&
            sizeSyntax is not OmittedArraySizeExpressionSyntax)
        {
            if (!TryEvaluateInt(sizeSyntax, model, out var parsed) || parsed <= 0)
                return false;
            explicitSize = parsed;
        }

        if (!TryGetDeviceArrayConstantValues(initializer, model, elementType, out var values))
            return false;
        if (explicitSize is { } expected && expected != values.Length)
            return false;
        length = values.Length;
        literal = FormatConstantList(values, elementType);
        return true;
    }

    private static bool TryGetDeviceArrayConstantValues(
        ExpressionSyntax initializer,
        SemanticModel model,
        ITypeSymbol elementType,
        out ImmutableArray<object> values)
    {
        values = [];
        var clrType = GetParameterClrType(elementType.SpecialType);
        var builder = ImmutableArray.CreateBuilder<object>();
        switch (initializer)
        {
            case CollectionExpressionSyntax collection:
                foreach (var element in collection.Elements)
                {
                    if (element is not ExpressionElementSyntax expressionElement ||
                        !TryAppendInitializerValue(expressionElement.Expression, model, elementType, clrType, builder))
                    {
                        return false;
                    }
                }
                break;
            case ArrayCreationExpressionSyntax { Initializer: { } array }:
                if (!TryAppendInitializerValues(array.Expressions, model, elementType, clrType, builder))
                    return false;
                break;
            case ImplicitArrayCreationExpressionSyntax { Initializer: { } array }:
                if (!TryAppendInitializerValues(array.Expressions, model, elementType, clrType, builder))
                    return false;
                break;
            default:
                return false;
        }
        values = builder.ToImmutable();
        return values.Length > 0;
    }

    private static bool HasExplicitStaticConstructor(INamedTypeSymbol type)
    {
        foreach (var ctor in type.StaticConstructors)
        {
            if (!ctor.IsImplicitlyDeclared || !ctor.DeclaringSyntaxReferences.IsEmpty)
                return true;
        }
        return false;
    }

    private static bool TryAppendInitializerValues(
        SeparatedSyntaxList<ExpressionSyntax> expressions,
        SemanticModel model,
        ITypeSymbol elementType,
        Type? clrType,
        ImmutableArray<object>.Builder builder)
    {
        foreach (var expression in expressions)
        {
            if (!TryAppendInitializerValue(expression, model, elementType, clrType, builder))
                return false;
        }
        return true;
    }

    private static bool TryAppendInitializerValue(
        ExpressionSyntax expression,
        SemanticModel model,
        ITypeSymbol elementType,
        Type? clrType,
        ImmutableArray<object>.Builder builder)
    {
        var constant = model.GetConstantValue(expression);
        if (constant is not { HasValue: true, Value: { } raw })
            return false;
        if (clrType is not null)
        {
            if (!TryConvertConstant(raw, clrType, out var converted))
                return false;
            builder.Add(converted);
            return true;
        }
        if (elementType.TypeKind == TypeKind.Enum)
        {
            builder.Add(raw);
            return true;
        }
        return false;
    }

    private void ValidateManagedVariableAddresses()
    {
        if (!hasManagedVariables)
            return;
        foreach (var unit in Units)
            ValidateManagedAddressesInNode(unit.Syntax);
        foreach (var structure in topLevelStructs)
            ValidateManagedAddressesInNode(structure);
    }

    private void ValidateManagedAddressesInNode(SyntaxNode root)
    {
        foreach (var node in root.DescendantNodes())
        {
            if (node is not FieldDeclarationSyntax field)
                continue;
            foreach (var variable in field.Declaration.Variables)
            {
                if (variable.Initializer?.Value is { } initializer)
                    ValidateManagedAddressesInInitializer(initializer);
            }
        }
    }

    private void ValidateManagedAddressesInInitializer(ExpressionSyntax initializer)
    {
        var model = GetSemanticModel(initializer);
        foreach (var candidate in initializer.DescendantNodesAndSelf())
        {
            if (candidate is not PrefixUnaryExpressionSyntax address ||
                !address.IsKind(SyntaxKind.AddressOfExpression))
            {
                continue;
            }
            var operand = WithoutParentheses(address.Operand);
            if (deviceVariablePlans is not null &&
                model.GetSymbolInfo(operand).Symbol is IFieldSymbol target &&
                deviceVariablePlans.TryGetValue(target, out var plan) &&
                plan.Kind == CudaDeviceVariableKind.Managed)
            {
                ReportInvalidDeviceVariable(
                    address,
                    target.Name,
                    "the address of a managed variable cannot be used in a field initializer");
            }
        }
    }

    private void FinalizeDeviceVariables()
    {
        if (pendingDeviceVariables is null)
            return;
        var builder = ImmutableArray.CreateBuilder<CudaDeviceVariablePlan>(pendingDeviceVariables.Count);
        foreach (ref readonly var variable in CollectionsMarshal.AsSpan(pendingDeviceVariables))
        {
            var targetType = variable.ElementType ?? variable.Symbol.Type;
            var cudaType = FormatType(targetType, false, variable.Declaration.Declaration.Type.GetLocation());
            var finalized = variable with { CudaType = cudaType };
            builder.Add(finalized);
            deviceVariablePlans![finalized.Symbol] = finalized;
        }
        DeviceVariables = builder.MoveToImmutable();
    }

    private void ValidateTileCrossKindCalls(List<CudaFunctionPlan> allFunctions)
    {
        if (!hasTileFunctions)
            return;
        foreach (ref readonly var caller in CollectionsMarshal.AsSpan(allFunctions))
        {
            if (caller.IsExternal || caller.HasAsmAttribute)
                continue;
            foreach (var callSite in EnumerateCallSites(caller))
            {
                var resolved = ResolveMethod(callSite.Target, caller);
                if (!TryGetFunction(resolved, out var callee) || callee.IsExternal)
                    continue;
                if (caller.IsTile && !callee.IsTile)
                {
                    ReportInvalidQualifier(
                        caller,
                        $"tile function cannot call non-tile function '{callee.Symbol.Name}'");
                }
                else if (!caller.IsTile && callee.IsTile)
                {
                    ReportInvalidQualifier(
                        caller,
                        $"non-tile function cannot call or launch tile function '{callee.Symbol.Name}'");
                }
            }
        }
    }

    private static bool TryGetLaunchTargetMethod(IDelegateCreationOperation creation, out IMethodSymbol method)
    {
        if (creation.Target is IMethodReferenceOperation reference)
        {
            method = reference.Method;
            return true;
        }
        if (creation.Target is IAnonymousFunctionOperation { Symbol.Parameters.Length: 0 } anonymous &&
            TryExtractSingleLaunchInvocation(anonymous, out var invocation))
        {
            method = invocation.TargetMethod;
            return true;
        }
        method = null!;
        return false;
    }

    internal static bool TryExtractSingleLaunchInvocation(
        IAnonymousFunctionOperation anonymous,
        out IInvocationOperation invocation)
    {
        invocation = null!;
        IInvocationOperation? found = null;
        var foundCount = 0;
        foreach (var operation in anonymous.Body.Operations)
        {
            if (operation is IReturnOperation { ReturnedValue: null })
                continue;
            if (foundCount > 0)
                return false;
            var candidate = operation switch
            {
                IExpressionStatementOperation expression => expression.Operation,
                IReturnOperation { ReturnedValue: { } returned } => returned,
                _ => null
            };
            while (candidate is IParenthesizedOperation parenthesized)
                candidate = parenthesized.Operand;
            if (candidate is not IInvocationOperation match)
                return false;
            found = match;
            foundCount++;
        }
        if (foundCount == 0)
            return false;
        invocation = found!;
        return true;
    }

    private static bool CanSkipFunctionQualifierAttributes(CudaFunctionPlan function)
    {
        if (function.HasAsmAttribute || function.Symbol.IsImplicitlyDeclared)
            return false;
        return function.Syntax.Node switch
        {
            MethodDeclarationSyntax method =>
                method.AttributeLists.Count == 0 && !HasPartialModifier(method.Modifiers),
            LocalFunctionStatementSyntax local =>
                local.AttributeLists.Count == 0,
            ConstructorDeclarationSyntax ctor =>
                ctor.AttributeLists.Count == 0,
            OperatorDeclarationSyntax op =>
                op.AttributeLists.Count == 0,
            ConversionOperatorDeclarationSyntax conv =>
                conv.AttributeLists.Count == 0,
            LambdaExpressionSyntax lambda =>
                lambda.AttributeLists.Count == 0,
            AnonymousMethodExpressionSyntax =>
                true,
            _ => false
        };
    }

    private void ValidateFunctionQualifiersAndAsm(CudaFunctionPlan function)
    {
        if (CanSkipFunctionQualifierAttributes(function))
            return;
        var attributes = function.Symbol.GetAttributes();
        if (attributes.IsEmpty)
            return;
        if (attributes.Length == 1 &&
            !function.HasAsmAttribute &&
            attributes[0].AttributeClass is
            {
                Arity: 0,
                ContainingType: null,
                Name: "CudaDeviceAttribute" or "CudaGlobalAttribute" or "CudaExternalAttribute" or "CudaExternalDeviceAttribute"
            })
        {
            return;
        }
        var collector = new FunctionQualifierCollector();
        var hasAny = false;
        foreach (var attribute in attributes)
        {
            if (attribute.AttributeClass is { Arity: 0, ContainingType: null } attrClass &&
                RecordFunctionQualifier(ref collector, attribute, attrClass))
            {
                hasAny = true;
            }
        }
        if (!hasAny && !function.HasAsmAttribute)
            return;
        var qualifiers = collector.ToReadOnly();
        ValidateLaunchQualifiers(function, in qualifiers);
        ValidateRemainingQualifiers(function, in qualifiers);
        ValidateAsmFunction(function, qualifiers.Asm);
    }

    private bool RecordFunctionQualifier(
        ref FunctionQualifierCollector collector,
        AttributeData attribute,
        INamedTypeSymbol attrClass)
    {
        switch (attrClass.Name)
        {
            case "CudaLaunchBoundsAttribute" when collector.LaunchBounds is null && symbols.IsAttributeType(attrClass, LaunchBoundsAttributeName):
                collector.LaunchBounds = attribute;
                return true;
            case "CudaMaxRegistersAttribute" when collector.MaxRegisters is null && symbols.IsAttributeType(attrClass, MaxRegistersAttributeName):
                collector.MaxRegisters = attribute;
                return true;
            case "ClusterDimsAttribute" when collector.ClusterDims is null && CudaFunctionsMetadata.IsFunctionsNamespace(attrClass.ContainingNamespace):
                collector.ClusterDims = attribute;
                return true;
            case "CudaInlineHintAttribute" when collector.InlineHint is null && symbols.IsAttributeType(attrClass, InlineHintAttributeName):
                collector.InlineHint = attribute;
                return true;
            case "MethodImplAttribute" when collector.MethodImpl is null && symbols.IsAttributeType(attrClass, MethodImplAttributeName):
                collector.MethodImpl = attribute;
                return true;
            case "CudaNvPureAttribute" when collector.NvPure is null && symbols.IsAttributeType(attrClass, NvPureAttributeName):
                collector.NvPure = attribute;
                return true;
            case "CudaNvAbiAttribute" when collector.NvAbi is null && symbols.IsAttributeType(attrClass, NvAbiAttributeName):
                collector.NvAbi = attribute;
                return true;
            case "CudaMmaThroughputAttribute" when collector.MmaThroughput is null && symbols.IsAttributeType(attrClass, MmaThroughputAttributeName):
                collector.MmaThroughput = attribute;
                return true;
            case "CutileHintAttribute" when CudaFunctionsMetadata.IsFunctionsNamespace(attrClass.ContainingNamespace):
                (collector.CutileHints ??= ImmutableArray.CreateBuilder<AttributeData>()).Add(attribute);
                return true;
            case "CudaAsmAttribute" when collector.Asm is null && symbols.IsAttributeType(attrClass, AsmAttributeName):
                collector.Asm = attribute;
                return true;
            default:
                return false;
        }
    }

    private void ValidateLaunchQualifiers(CudaFunctionPlan function, in FunctionQualifierAttributes qualifiers)
    {
        var hasLaunchBounds = TryValidateLaunchBounds(function, qualifiers.LaunchBounds);
        var hasMaxRegisters = TryValidateMaxRegisters(function, qualifiers.MaxRegisters);
        if (hasLaunchBounds && hasMaxRegisters)
            ReportInvalidQualifier(function, "CudaLaunchBounds and CudaMaxRegisters cannot be combined");
        ValidateClusterDims(function, qualifiers.ClusterDims);
    }

    private bool TryValidateLaunchBounds(CudaFunctionPlan function, AttributeData? attribute)
    {
        if (attribute is null)
            return false;
        if (function.Kind != CudaFunctionKind.Global)
        {
            ReportInvalidQualifier(function, "CudaLaunchBounds can be used only on a [CudaGlobal] kernel");
            return true;
        }
        if (attribute.ConstructorArguments.Length is < 1 or > 3)
        {
            ReportInvalidQualifier(function, "CudaLaunchBounds requires 1 to 3 arguments");
            return true;
        }
        var values = ImmutableArray.CreateBuilder<int>(attribute.ConstructorArguments.Length);
        foreach (var argument in attribute.ConstructorArguments)
        {
            if (argument.Value is not int value || value <= 0)
            {
                ReportInvalidQualifier(function, "CudaLaunchBounds arguments must be positive");
                return true;
            }
            values.Add(value);
        }
        function.LaunchBounds = values.ToImmutable();
        return true;
    }

    private bool TryValidateMaxRegisters(CudaFunctionPlan function, AttributeData? attribute)
    {
        if (attribute is null)
            return false;
        if (function.Kind != CudaFunctionKind.Global)
        {
            ReportInvalidQualifier(function, "CudaMaxRegisters can be used only on a [CudaGlobal] kernel");
            return true;
        }
        if (attribute.ConstructorArguments is not [{ Value: int registers }] || registers <= 0)
        {
            ReportInvalidQualifier(function, "CudaMaxRegisters value must be positive");
            return true;
        }
        function.MaxRegisters = registers;
        return true;
    }

    private void ValidateClusterDims(CudaFunctionPlan function, AttributeData? attribute)
    {
        if (attribute is null)
            return;
        if (function.Kind != CudaFunctionKind.Global)
        {
            ReportInvalidQualifier(function, "ClusterDims can be used only on a [CudaGlobal] kernel");
            return;
        }
        if (function.IsTile)
        {
            ReportInvalidQualifier(function, "ClusterDims cannot be used on a tile kernel");
            return;
        }
        if (attribute.ConstructorArguments.IsEmpty)
        {
            function.ClusterDims = new CudaClusterDims(true, 0, 0, 0);
            return;
        }
        if (!TryReadClusterDims(attribute.ConstructorArguments, out var x, out var y, out var z))
        {
            ReportInvalidQualifier(function, "ClusterDims dimensions must be positive");
            return;
        }
        function.ClusterDims = new CudaClusterDims(false, x, y, z);
    }

    private static bool TryReadClusterDims(
        ImmutableArray<TypedConstant> arguments,
        out uint x,
        out uint y,
        out uint z)
    {
        x = y = z = 1;
        return arguments.Length switch
        {
            1 => TryGetPositiveUInt(arguments[0], out x),
            2 => TryGetPositiveUInt(arguments[0], out x) && TryGetPositiveUInt(arguments[1], out y),
            3 => TryGetPositiveUInt(arguments[0], out x) &&
                TryGetPositiveUInt(arguments[1], out y) &&
                TryGetPositiveUInt(arguments[2], out z),
            _ => false
        };
    }

    private static bool TryGetPositiveUInt(TypedConstant constant, out uint value)
    {
        switch (constant.Value)
        {
            case uint unsigned when unsigned > 0:
                value = unsigned;
                return true;
            case int signed when signed > 0:
                value = (uint)signed;
                return true;
            default:
                value = 0;
                return false;
        }
    }

    private void ValidateRemainingQualifiers(CudaFunctionPlan function, in FunctionQualifierAttributes qualifiers)
    {
        if (qualifiers.InlineHint is not null || qualifiers.MethodImpl is not null)
            ValidateInliningQualifiers(function, qualifiers.InlineHint is not null, qualifiers.MethodImpl);
        if (qualifiers.NvPure is not null)
        {
            if (function.Kind != CudaFunctionKind.Device || function.IsExternal)
                ReportInvalidQualifier(function, "CudaNvPure can be used only on a [CudaDevice] method");
            else
                function.IsNvPure = true;
        }
        if (qualifiers.NvAbi is { } nvAbi)
            ValidateNvAbi(function, nvAbi);
        if (qualifiers.MmaThroughput is not null)
        {
            if (function.Kind != CudaFunctionKind.Global)
                ReportInvalidQualifier(function, "CudaMmaThroughput can be used only on a [CudaGlobal] kernel");
            else
                function.IsMmaThroughput = true;
        }
        if (qualifiers.CutileHints is { } cutileHints)
            ValidateCutileHints(function, cutileHints);
    }

    private void ValidateInliningQualifiers(
        CudaFunctionPlan function,
        bool hasInlineHint,
        AttributeData? methodImpl)
    {
        if (hasInlineHint && (function.Kind == CudaFunctionKind.Global || function.IsExternal))
        {
            ReportInvalidQualifier(function, "CudaInlineHint can be used only on a [CudaDevice] method");
            return;
        }
        if (!TryParseMethodImplInlining(function, methodImpl, out var hasNoInlining, out var hasAggressiveInlining))
            return;
        if ((hasNoInlining && hasAggressiveInlining) ||
            (hasInlineHint && (hasNoInlining || hasAggressiveInlining)))
        {
            ReportInvalidQualifier(function, "conflicting inlining attributes");
            return;
        }
        if ((hasNoInlining || hasAggressiveInlining) &&
            (function.Kind == CudaFunctionKind.Global || function.IsExternal))
        {
            ReportInvalidQualifier(function, "MethodImpl inlining options can be used only on a [CudaDevice] method");
            return;
        }
        function.Inlining = hasInlineHint
            ? CudaDeviceInlining.InlineHint
            : hasNoInlining
                ? CudaDeviceInlining.NoInline
                : hasAggressiveInlining
                    ? CudaDeviceInlining.ForceInline
                    : CudaDeviceInlining.None;
    }

    private bool TryParseMethodImplInlining(
        CudaFunctionPlan function,
        AttributeData? methodImpl,
        out bool hasNoInlining,
        out bool hasAggressiveInlining)
    {
        hasNoInlining = false;
        hasAggressiveInlining = false;
        if (methodImpl is null)
            return true;
        if (!TryReadMethodImplOptions(methodImpl, out var optionsValue))
        {
            ReportUnsupportedSyntax(function.Syntax.Node);
            return false;
        }
        const int SupportedBits =
            (int)MethodImplOptions.NoInlining |
            (int)MethodImplOptions.AggressiveInlining |
            (int)MethodImplOptions.NoOptimization |
            (int)MethodImplOptions.AggressiveOptimization;
        if ((optionsValue & ~SupportedBits) != 0)
        {
            ReportUnsupportedSyntax(function.Syntax.Node);
            return false;
        }
        hasNoInlining = (optionsValue & (int)MethodImplOptions.NoInlining) != 0;
        hasAggressiveInlining = (optionsValue & (int)MethodImplOptions.AggressiveInlining) != 0;
        return true;
    }

    private static bool TryReadMethodImplOptions(AttributeData attribute, out int optionsValue)
    {
        optionsValue = 0;
        if (attribute.NamedArguments.Length > 0)
            return false;
        if (attribute.ConstructorArguments.IsEmpty)
            return true;
        if (attribute.ConstructorArguments is not [{ Value: { } raw }])
            return false;
        switch (raw)
        {
            case int intValue:
                optionsValue = intValue;
                return true;
            case short shortValue:
                optionsValue = shortValue;
                return true;
            default:
                return false;
        }
    }

    private void ValidateCutileHints(CudaFunctionPlan function, ImmutableArray<AttributeData>.Builder attributes)
    {
        if (!function.IsTile)
        {
            ReportInvalidQualifier(function, "CutileHint can be used only on a tile function");
            return;
        }
        var hints = ImmutableArray.CreateBuilder<CudaCutileHint>(attributes.Count);
        for (var index = 0; index < attributes.Count; index++)
        {
            if (!TryParseCutileHint(function, attributes[index], out var hint))
                return;
            hints.Add(hint);
        }
        function.CutileHints = hints.ToImmutable();
    }

    private bool TryParseCutileHint(
        CudaFunctionPlan function,
        AttributeData attribute,
        out CudaCutileHint hint)
    {
        hint = default;
        if (attribute.ConstructorArguments is not [{ Value: int arch }] || arch < 0)
        {
            ReportInvalidQualifier(function, "CutileHint arch must be a non-negative integer");
            return false;
        }
        hint = new CudaCutileHint(arch, 0, 0, 0, 0, true, false);
        for (var index = 0; index < attribute.NamedArguments.Length; index++)
        {
            if (!TryApplyCutileHintArgument(function, attribute.NamedArguments[index], ref hint))
                return false;
        }
        return true;
    }

    private bool TryApplyCutileHintArgument(
        CudaFunctionPlan function,
        KeyValuePair<string, TypedConstant> argument,
        ref CudaCutileHint hint)
    {
        switch (argument.Key)
        {
            case "NumCtaInCga" when argument.Value.Value is int cta and (0 or 1 or 2 or 4 or 8 or 16):
                hint = hint with { NumCtaInCga = cta };
                return true;
            case "Occupancy" when argument.Value.Value is int occupancy and >= 0 and <= 32:
                hint = hint with { Occupancy = occupancy };
                return true;
            case "NumWorkerWarpsPerCta" when argument.Value.Value is int warps &&
                (warps == 0 || warps is >= 1 and <= 32 && (warps & (warps - 1)) == 0):
                hint = hint with { NumWorkerWarpsPerCta = warps };
                return true;
            case "Latency" when argument.Value.Value is int latency and >= 0 and <= 10:
                hint = hint with { Latency = latency };
                return true;
            case "AllowTma" when argument.Value.Value is bool allowTma:
                hint = hint with { AllowTma = allowTma, HasAllowTma = true };
                return true;
            default:
                ReportInvalidQualifier(function, $"CutileHint argument '{argument.Key}' is invalid");
                return false;
        }
    }

    private void ValidateNvAbi(CudaFunctionPlan function, AttributeData attribute)
    {
        if (function.Kind != CudaFunctionKind.Device || function.IsExternal)
        {
            ReportInvalidQualifier(function, "CudaNvAbi can be used only on a [CudaDevice] method");
            return;
        }
        var preserveData = GetOptionalNamedInt(attribute, nameof(CudaNvAbiAttribute.PreserveData));
        var preserveControl = GetOptionalNamedInt(attribute, nameof(CudaNvAbiAttribute.PreserveControl));
        if (preserveData is null && preserveControl is null)
        {
            ReportInvalidQualifier(function, "CudaNvAbi requires PreserveData or PreserveControl");
            return;
        }
        if (preserveData is < 0 || preserveControl is < 0)
        {
            ReportInvalidQualifier(function, "CudaNvAbi values cannot be negative");
            return;
        }
        function.NvAbi = new CudaNvAbiPragma(preserveData, preserveControl);
    }

    private void ValidateAsmFunction(CudaFunctionPlan function, AttributeData? attribute)
    {
        if (!function.HasAsmAttribute)
            return;
        if (!function.HasDeviceAttribute || function.HasGlobalAttribute || function.IsExternal)
        {
            ReportInvalidAsm(function, "CudaAsm requires a [CudaDevice] method");
            return;
        }
        if (!function.Symbol.IsStatic)
        {
            ReportInvalidAsm(function, "method must be static");
            return;
        }
        if (!function.Symbol.ReturnsVoid)
        {
            ReportInvalidAsm(function, "method must return void");
            return;
        }
        if (attribute is not { ConstructorArguments: [{ Value: string template }] })
        {
            ReportInvalidAsm(function, "template must be a non-null string");
            return;
        }
        if (!TryGetClobbers(attribute, out var clobbers))
        {
            ReportInvalidAsm(function, "clobbers must be non-null strings");
            return;
        }
        if (!TryBuildAsmOperands(function, out var operands))
            return;

        var isVolatile = GetNamedBoolean(attribute, nameof(CudaAsmAttribute.Volatile), false);
        function.Asm = new CudaAsmPlan(template, isVolatile, clobbers, operands);
    }

    private static bool TryGetClobbers(AttributeData attribute, out ImmutableArray<string> clobbers)
    {
        clobbers = [];
        foreach (var argument in attribute.NamedArguments)
        {
            if (!string.Equals(argument.Key, nameof(CudaAsmAttribute.Clobbers), StringComparison.Ordinal))
                continue;
            if (argument.Value.IsNull)
                return true;
            if (argument.Value.Kind != TypedConstantKind.Array)
                return false;
            var builder = ImmutableArray.CreateBuilder<string>(argument.Value.Values.Length);
            foreach (var item in argument.Value.Values)
            {
                if (item.Value is not string clobber || clobber.Length == 0)
                    return false;
                builder.Add(clobber);
            }
            clobbers = builder.ToImmutable();
            return true;
        }
        return true;
    }

    private bool TryBuildAsmOperands(CudaFunctionPlan function, out ImmutableArray<CudaAsmOperandPlan> operands)
    {
        operands = [];
        var outputs = new List<CudaAsmOperandPlan>();
        var inputs = new List<CudaAsmOperandPlan>();
        foreach (var parameter in function.Symbol.Parameters)
        {
            if (GetAttribute(parameter, AsmOperandAttributeName) is not
                {
                    ConstructorArguments: [{ Value: string constraint }]
                } ||
                string.IsNullOrEmpty(constraint))
            {
                ReportInvalidAsm(function, $"parameter '{parameter.Name}' requires CudaAsmOperand");
                return false;
            }
            var parameterName = GetIdentifier(parameter);
            if (constraint[0] == '=')
            {
                if (parameter.RefKind is not RefKind.Out and not RefKind.Ref)
                {
                    ReportInvalidAsm(function, $"output constraint '{constraint}' on '{parameter.Name}' requires out or ref");
                    return false;
                }
                outputs.Add(new CudaAsmOperandPlan(constraint, parameterName, true));
            }
            else if (constraint[0] == '+')
            {
                if (parameter.RefKind != RefKind.Ref)
                {
                    ReportInvalidAsm(function, $"read-write constraint '{constraint}' on '{parameter.Name}' requires ref");
                    return false;
                }
                outputs.Add(new CudaAsmOperandPlan(constraint, parameterName, true));
            }
            else
            {
                if (parameter.RefKind != RefKind.None)
                {
                    ReportInvalidAsm(function, $"input constraint '{constraint}' on '{parameter.Name}' must be passed by value");
                    return false;
                }
                inputs.Add(new CudaAsmOperandPlan(constraint, parameterName, false));
            }
        }
        operands = [.. outputs, .. inputs];
        return true;
    }

    private static int? GetOptionalNamedInt(AttributeData attribute, string name)
    {
        foreach (var argument in attribute.NamedArguments)
        {
            if (string.Equals(argument.Key, name, StringComparison.Ordinal) && argument.Value.Value is int value)
                return value;
        }
        return null;
    }

    private void ReportInvalidQualifier(CudaFunctionPlan function, string reason) =>
        AddDiagnostic(Diagnostic.Create(
            CudaDiagnostics.InvalidQualifierOrLaunch,
            function.Syntax.Identifier.GetLocation(),
            function.Symbol.Name,
            reason));

    private void ReportInvalidAsm(CudaFunctionPlan function, string reason) =>
        AddDiagnostic(Diagnostic.Create(
            CudaDiagnostics.InvalidAsmMethod,
            function.Syntax.Identifier.GetLocation(),
            function.Symbol.Name,
            reason));

    private void ReportInvalidDeviceVariable(SyntaxNode node, string name, string reason) =>
        AddDiagnostic(Diagnostic.Create(
            CudaDiagnostics.InvalidDeviceVariable,
            node.GetLocation(),
            name,
            reason));

    private struct FunctionQualifierCollector
    {
        public AttributeData? LaunchBounds { get; set; }
        public AttributeData? MaxRegisters { get; set; }
        public AttributeData? ClusterDims { get; set; }
        public AttributeData? InlineHint { get; set; }
        public AttributeData? MethodImpl { get; set; }
        public AttributeData? NvPure { get; set; }
        public AttributeData? NvAbi { get; set; }
        public AttributeData? MmaThroughput { get; set; }
        public AttributeData? Asm { get; set; }
        public ImmutableArray<AttributeData>.Builder? CutileHints { get; set; }

        public readonly FunctionQualifierAttributes ToReadOnly() => new(
            LaunchBounds,
            MaxRegisters,
            ClusterDims,
            InlineHint,
            MethodImpl,
            NvPure,
            NvAbi,
            MmaThroughput,
            Asm,
            CutileHints);
    }

    private readonly struct FunctionQualifierAttributes(
        AttributeData? launchBounds,
        AttributeData? maxRegisters,
        AttributeData? clusterDims,
        AttributeData? inlineHint,
        AttributeData? methodImpl,
        AttributeData? nvPure,
        AttributeData? nvAbi,
        AttributeData? mmaThroughput,
        AttributeData? asm,
        ImmutableArray<AttributeData>.Builder? cutileHints)
    {
        public AttributeData? LaunchBounds { get; } = launchBounds;
        public AttributeData? MaxRegisters { get; } = maxRegisters;
        public AttributeData? ClusterDims { get; } = clusterDims;
        public AttributeData? InlineHint { get; } = inlineHint;
        public AttributeData? MethodImpl { get; } = methodImpl;
        public AttributeData? NvPure { get; } = nvPure;
        public AttributeData? NvAbi { get; } = nvAbi;
        public AttributeData? MmaThroughput { get; } = mmaThroughput;
        public AttributeData? Asm { get; } = asm;
        public ImmutableArray<AttributeData>.Builder? CutileHints { get; } = cutileHints;
    }
}
