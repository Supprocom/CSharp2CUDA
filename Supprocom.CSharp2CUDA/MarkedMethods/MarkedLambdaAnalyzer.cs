using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class MarkedLambdaAnalyzer
{
    internal enum MarkedDelegateTargetKind
    {
        Lambda,
        AnonymousMethod,
        MethodGroup
    }

    internal sealed record MarkedLambdaParameter(
        string Name,
        IParameterSymbol? Symbol,
        ITypeSymbol Type,
        RefKind RefKind);

    internal sealed record MarkedCapturedVariable(
        ISymbol Symbol,
        string Name,
        string CudaParamName,
        ITypeSymbol Type,
        bool IsMutated,
        bool IsPassedByPointer,
        bool IsSequence,
        bool IsLocalList,
        ITypeSymbol? SequenceElementType);

    internal sealed class MarkedLambdaPlan(
        string emittedName,
        string shortTag,
        int ordinal,
        MarkedDelegateTargetKind targetKind,
        MarkedMethodPlan ownerMethod,
        SyntaxNode syntax,
        SemanticModel model,
        IMethodSymbol delegateInvokeMethod,
        IMethodSymbol? targetMethod,
        ImmutableArray<MarkedLambdaParameter> parameters,
        ImmutableArray<MarkedCapturedVariable> captures,
        ITypeSymbol returnType,
        CSharpSyntaxNode? bodySyntax,
        bool canInline,
        bool usesError,
        bool usesMemoryArena)
    {
        public string EmittedName { get; } = emittedName;
        public string ShortTag { get; } = shortTag;
        public int Ordinal { get; } = ordinal;
        public MarkedDelegateTargetKind TargetKind { get; } = targetKind;
        public MarkedMethodPlan OwnerMethod { get; } = ownerMethod;
        public SyntaxNode Syntax { get; } = syntax;
        public SemanticModel Model { get; } = model;
        public IMethodSymbol DelegateInvokeMethod { get; } = delegateInvokeMethod;
        public IMethodSymbol? TargetMethod { get; } = targetMethod;
        public ImmutableArray<MarkedLambdaParameter> Parameters { get; } = parameters;
        public ImmutableArray<MarkedCapturedVariable> Captures { get; } = captures;
        public ITypeSymbol ReturnType { get; } = returnType;
        public bool ReturnsVoid { get; } = returnType.SpecialType == SpecialType.System_Void;
        public CSharpSyntaxNode? BodySyntax { get; } = bodySyntax;
        public bool CanInline { get; } = canInline;
        public bool UsesError { get; set; } = usesError;
        public bool UsesMemoryArena { get; set; } = usesMemoryArena;
        public bool NeedsStaticHelper { get; set; } = targetKind != MarkedDelegateTargetKind.MethodGroup && !canInline;
    }

    internal sealed record MarkedDelegateDispatchTarget(int Tag, MarkedLambdaPlan Lambda);

    internal sealed class MarkedDelegateDispatchPlan(
        ILocalSymbol variable,
        string tagVariableName,
        MarkedMethodPlan ownerMethod,
        INamedTypeSymbol delegateType,
        IMethodSymbol invokeMethod,
        ImmutableArray<MarkedDelegateDispatchTarget> targets,
        ImmutableArray<MarkedCapturedVariable> allCaptures,
        bool mayBeNull,
        Dictionary<SyntaxNode, int> targetTagsBySyntax)
    {
        public ILocalSymbol Variable { get; } = variable;
        public string TagVariableName { get; } = tagVariableName;
        public MarkedMethodPlan OwnerMethod { get; } = ownerMethod;
        public INamedTypeSymbol DelegateType { get; } = delegateType;
        public IMethodSymbol InvokeMethod { get; } = invokeMethod;
        public ImmutableArray<MarkedDelegateDispatchTarget> Targets { get; } = targets;
        public ImmutableArray<MarkedCapturedVariable> AllCaptures { get; } = allCaptures;
        public bool MayBeNull { get; } = mayBeNull;
        public bool IsSingleTarget => Targets.Length == 1 && !MayBeNull;
        public Dictionary<SyntaxNode, int> TargetTagsBySyntax { get; } = targetTagsBySyntax;
    }

    internal sealed record MarkedDelegateParamBinding(
        int ParameterOrdinal,
        string ParameterName,
        MarkedLambdaPlan? SingleLambda,
        MarkedDelegateDispatchPlan? DispatchPlan,
        ImmutableArray<MarkedCapturedVariable> ExtraCaptures);

    internal sealed class MarkedDelegateHelperSpecializationPlan(
        MarkedMethodPlan templateMethod,
        string specializationKey,
        string emittedName,
        ImmutableArray<MarkedDelegateParamBinding> delegateBindings,
        ImmutableArray<MarkedCapturedVariable> allInjectedCaptures,
        bool usesError,
        bool usesMemoryArena)
    {
        public MarkedMethodPlan TemplateMethod { get; } = templateMethod;
        public string SpecializationKey { get; } = specializationKey;
        public string EmittedName { get; } = emittedName;
        public ImmutableArray<MarkedDelegateParamBinding> DelegateBindings { get; } = delegateBindings;
        public ImmutableArray<MarkedCapturedVariable> AllInjectedCaptures { get; } = allInjectedCaptures;
        public bool UsesError { get; set; } = usesError;
        public bool UsesMemoryArena { get; set; } = usesMemoryArena;

        public bool TryGetBinding(IParameterSymbol parameter, out MarkedDelegateParamBinding binding)
        {
            foreach (var item in DelegateBindings)
            {
                if (item.ParameterOrdinal == parameter.Ordinal)
                {
                    binding = item;
                    return true;
                }
            }
            binding = null!;
            return false;
        }
    }

    internal sealed class MarkedLambdaAnalysisResult
    {
        public List<MarkedLambdaPlan> Lambdas { get; } = [];
        public Dictionary<SyntaxNode, MarkedLambdaPlan> LambdasBySyntax { get; } = [];
        public List<MarkedDelegateDispatchPlan> DispatchPlans { get; } = [];
        public Dictionary<ILocalSymbol, MarkedDelegateDispatchPlan> DispatchByLocal { get; } = new(SymbolEqualityComparer.Default);
        public List<MarkedDelegateHelperSpecializationPlan> HelperSpecializations { get; } = [];
        public Dictionary<InvocationExpressionSyntax, MarkedDelegateHelperSpecializationPlan> CallSpecializations { get; } = [];
        public Dictionary<InvocationExpressionSyntax, MarkedDelegateDispatchPlan> LocalDelegateInvocations { get; } = [];
        public Dictionary<InvocationExpressionSyntax, MarkedLambdaPlan> DirectLambdaInvocations { get; } = [];
        public HashSet<IMethodSymbol> UnspecializedDelegateTemplates { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<IMethodSymbol> ReferencedMethodGroups { get; } = new(SymbolEqualityComparer.Default);
    }

    private sealed class LocalDispatchCollector(ILocalSymbol variable, INamedTypeSymbol delegateType, MarkedMethodPlan ownerMethod)
    {
        public ILocalSymbol Variable { get; } = variable;
        public INamedTypeSymbol DelegateType { get; } = delegateType;
        public MarkedMethodPlan OwnerMethod { get; } = ownerMethod;
        public List<MarkedLambdaPlan> Targets { get; } = [];
        public Dictionary<SyntaxNode, MarkedLambdaPlan> TargetsBySyntax { get; } = [];
        public List<ILocalSymbol> AssignedFromLocals { get; } = [];
        public bool MayBeNull { get; set; }
    }

    private sealed class MethodLambdaState(MarkedMethodPlan method)
    {
        public MarkedMethodPlan Method { get; } = method;
        public int NextLambdaOrdinal { get; set; }
        public Dictionary<ILocalSymbol, LocalDispatchCollector> Locals { get; } = new(SymbolEqualityComparer.Default);
        public List<LocalDispatchCollector> OrderedLocals { get; } = [];
    }

    public static bool IsDelegateType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { TypeKind: TypeKind.Delegate, DelegateInvokeMethod: not null };

    public static bool HasDelegateParameter(IMethodSymbol method)
    {
        foreach (var param in method.Parameters)
        {
            if (IsDelegateType(param.Type))
                return true;
        }
        return false;
    }

    public static MarkedLambdaAnalysisResult Analyze(MarkedContext context)
    {
        var result = new MarkedLambdaAnalysisResult();
        ValidateEntryPointDelegates(context);
        var methods = CollectOrderedMethods(context);
        var usedNames = CollectUsedMethodNames(methods);
        var states = new Dictionary<IMethodSymbol, MethodLambdaState>(SymbolEqualityComparer.Default);

        foreach (ref readonly var method in CollectionsMarshal.AsSpan(methods))
        {
            var state = new MethodLambdaState(method);
            states[method.Symbol] = state;
            DiscoverMethodLambdasAndLocals(state, usedNames, result, context);
        }

        foreach (ref readonly var method in CollectionsMarshal.AsSpan(methods))
            FinalizeMethodDispatchPlans(states[method.Symbol], result);

        SpecializeDelegateHelpers(methods, states, usedNames, result, context);
        return result;
    }

    private static void ValidateEntryPointDelegates(MarkedContext context)
    {
        var checkedEntries = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(context.EntryPoints))
        {
            if (checkedEntries.Add(entry.Symbol))
                ValidateSingleEntryPoint(entry, context);
        }
        foreach (var method in context.Methods.Values)
        {
            if (method.IsEntryPoint && checkedEntries.Add(method.Symbol))
                ValidateSingleEntryPoint(method, context);
        }
    }

    private static void ValidateSingleEntryPoint(MarkedMethodPlan entry, MarkedContext context)
    {
        foreach (var param in entry.Symbol.Parameters)
        {
            if (!IsDelegateType(param.Type))
                continue;
            var location = param.Locations.Length > 0
                ? param.Locations[0]
                : entry.Syntax.Identifier.GetLocation();
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                location,
                $"{entry.Symbol.Name}.{param.Name}",
                "A lambda as a marked method's parameter has to be known at build time",
                "Mark a method that calls it with the lambda"));
        }
        if (IsDelegateType(entry.Symbol.ReturnType))
        {
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                entry.Syntax.ReturnType.GetLocation(),
                entry.Symbol.Name,
                "A marked method cannot return a delegate",
                "Invoke the delegate inside the marked method and return its value"));
        }
    }

    private static List<MarkedMethodPlan> CollectOrderedMethods(MarkedContext context)
    {
        var seen = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        var list = new List<MarkedMethodPlan>();
        foreach (var method in context.Methods.Values)
        {
            if (seen.Add(method.Symbol))
                list.Add(method);
        }
        foreach (ref readonly var entry in CollectionsMarshal.AsSpan(context.EntryPoints))
        {
            if (seen.Add(entry.Symbol))
                list.Add(entry);
        }
        list.Sort(static (a, b) =>
        {
            var cmp = string.Compare(a.EmittedName, b.EmittedName, StringComparison.Ordinal);
            return cmp != 0
                ? cmp
                : string.Compare(a.Symbol.ToDisplayString(), b.Symbol.ToDisplayString(), StringComparison.Ordinal);
        });
        return list;
    }

    private static HashSet<string> CollectUsedMethodNames(List<MarkedMethodPlan> methods)
    {
        var used = new HashSet<string>(StringComparer.Ordinal);
        foreach (ref readonly var method in CollectionsMarshal.AsSpan(methods))
            used.Add(method.EmittedName);
        return used;
    }

    private static void DiscoverMethodLambdasAndLocals(
        MethodLambdaState state,
        HashSet<string> usedNames,
        MarkedLambdaAnalysisResult result,
        MarkedContext context)
    {
        var body = GetMethodBody(state.Method);
        if (body is null)
            return;

        foreach (var node in body.DescendantNodesAndSelf())
        {
            switch (node)
            {
                case AnonymousFunctionExpressionSyntax anon:
                    RegisterAnonymousFunction(anon, state, usedNames, result);
                    break;
                case VariableDeclaratorSyntax decl:
                    RegisterDelegateLocalDeclaration(decl, state, usedNames, result);
                    break;
                case AssignmentExpressionSyntax assign:
                    RegisterDelegateAssignment(assign, state, usedNames, result, context);
                    break;
                case InvocationExpressionSyntax inv:
                    CheckMulticastDelegateCall(inv, state.Method, context);
                    break;
            }
        }
    }

    private static SyntaxNode? GetMethodBody(MarkedMethodPlan method) =>
        (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression;

    private static MarkedLambdaPlan? RegisterAnonymousFunction(
        AnonymousFunctionExpressionSyntax anon,
        MethodLambdaState state,
        HashSet<string> usedNames,
        MarkedLambdaAnalysisResult result)
    {
        if (result.LambdasBySyntax.TryGetValue(anon, out var existing))
            return existing;
        var invokeMethod = ResolveDelegateInvokeMethod(anon, state.Method.Model);
        if (invokeMethod is null)
            return null;

        var ordinal = ++state.NextLambdaOrdinal;
        var shortTag = string.Create(CultureInfo.InvariantCulture, $"lambda{ordinal}");
        var emittedName = MakeUnique($"{state.Method.EmittedName}_{shortTag}", usedNames);
        var targetKind = anon is AnonymousMethodExpressionSyntax
            ? MarkedDelegateTargetKind.AnonymousMethod
            : MarkedDelegateTargetKind.Lambda;
        var parameters = ExtractLambdaParameters(anon, state.Method.Model, invokeMethod);
        var captures = AnalyzeCaptures(anon, state.Method.Model, parameters);
        var (usesError, usesArena) = ScanBodyEffects(anon.Body, state.Method.Model);
        var canInline = anon.Body is ExpressionSyntax && !usesArena && !HasRefOrOutParam(parameters);
        var anonMethodSym = state.Method.Model.GetSymbolInfo(anon).Symbol as IMethodSymbol;
        var plan = new MarkedLambdaPlan(
            emittedName,
            shortTag,
            ordinal,
            targetKind,
            state.Method,
            anon,
            state.Method.Model,
            invokeMethod,
            anonMethodSym,
            parameters,
            captures,
            invokeMethod.ReturnType,
            anon.Body,
            canInline,
            usesError,
            usesArena);
        result.Lambdas.Add(plan);
        result.LambdasBySyntax[anon] = plan;
        return plan;
    }

    private static IMethodSymbol? ResolveDelegateInvokeMethod(ExpressionSyntax expr, SemanticModel model)
    {
        var typeInfo = model.GetTypeInfo(expr);
        if (typeInfo.ConvertedType is INamedTypeSymbol { DelegateInvokeMethod: { } convertedInvoke })
            return convertedInvoke;
        if (typeInfo.Type is INamedTypeSymbol { DelegateInvokeMethod: { } naturalInvoke })
            return naturalInvoke;
        return null;
    }

    private static ImmutableArray<MarkedLambdaParameter> ExtractLambdaParameters(
        AnonymousFunctionExpressionSyntax anon,
        SemanticModel model,
        IMethodSymbol invokeMethod)
    {
        var builder = ImmutableArray.CreateBuilder<MarkedLambdaParameter>();
        if (anon is SimpleLambdaExpressionSyntax simple)
        {
            AddSingleLambdaParameter(simple.Parameter, 0, model, invokeMethod, builder);
            return builder.MoveToImmutable();
        }
        var paramList = anon switch
        {
            ParenthesizedLambdaExpressionSyntax paren => paren.ParameterList,
            AnonymousMethodExpressionSyntax method => method.ParameterList,
            _ => null
        };
        if (paramList is null)
        {
            foreach (var invParam in invokeMethod.Parameters)
                builder.Add(new MarkedLambdaParameter(invParam.Name, invParam, invParam.Type, invParam.RefKind));
            return builder.MoveToImmutable();
        }
        var index = 0;
        foreach (var paramSyntax in paramList.Parameters)
        {
            AddSingleLambdaParameter(paramSyntax, index, model, invokeMethod, builder);
            index++;
        }
        return builder.MoveToImmutable();
    }

    private static void AddSingleLambdaParameter(
        ParameterSyntax paramSyntax,
        int index,
        SemanticModel model,
        IMethodSymbol invokeMethod,
        ImmutableArray<MarkedLambdaParameter>.Builder builder)
    {
        var declared = model.GetDeclaredSymbol(paramSyntax);
        var fallback = index < invokeMethod.Parameters.Length ? invokeMethod.Parameters[index] : null;
        var type = declared?.Type ?? fallback?.Type ?? invokeMethod.ContainingType;
        var refKind = declared?.RefKind ?? fallback?.RefKind ?? RefKind.None;
        var name = SanitizeIdentifier(paramSyntax.Identifier.ValueText);
        if (string.IsNullOrEmpty(name))
            name = string.Create(CultureInfo.InvariantCulture, $"arg{index}");
        builder.Add(new MarkedLambdaParameter(name, declared, type, refKind));
    }

    private static ImmutableArray<MarkedCapturedVariable> AnalyzeCaptures(
        AnonymousFunctionExpressionSyntax anon,
        SemanticModel model,
        ImmutableArray<MarkedLambdaParameter> ownParameters)
    {
        if (model.AnalyzeDataFlow(anon) is not { Succeeded: true } dataFlow)
            return [];

        var ownSymbols = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        var reservedNames = new HashSet<string>(StringComparer.Ordinal);
        foreach (var p in ownParameters)
        {
            reservedNames.Add(p.Name);
            if (p.Symbol is not null)
                ownSymbols.Add(p.Symbol);
        }

        var writtenDirect = CollectDirectWrites(anon.Body, model, dataFlow);
        var writtenElements = CollectSequenceElementWrites(anon.Body, model);
        var capturedSymbols = new List<ISymbol>();
        var seen = new HashSet<ISymbol>(SymbolEqualityComparer.Default);

        foreach (var symbol in dataFlow.CapturedInside)
        {
            if (ownSymbols.Contains(symbol) || !seen.Add(symbol))
                continue;
            if (symbol is IParameterSymbol { IsThis: true })
                continue;
            if (symbol is ILocalSymbol or IParameterSymbol)
                capturedSymbols.Add(symbol);
        }

        capturedSymbols.Sort(static (a, b) => string.Compare(a.Name, b.Name, StringComparison.Ordinal));
        var builder = ImmutableArray.CreateBuilder<MarkedCapturedVariable>(capturedSymbols.Count);
        foreach (ref readonly var symbol in CollectionsMarshal.AsSpan(capturedSymbols))
            builder.Add(BuildCapturedVariable(symbol, writtenDirect, writtenElements, reservedNames));
        return builder.MoveToImmutable();
    }

    private static MarkedCapturedVariable BuildCapturedVariable(
        ISymbol symbol,
        HashSet<ISymbol> writtenDirect,
        HashSet<ISymbol> writtenElements,
        HashSet<string> reservedNames)
    {
        var type = symbol is ILocalSymbol local ? local.Type : ((IParameterSymbol)symbol).Type;
        var isLocalList = CudaMarkedMethodTranspiler.IsListType(type);
        var isSequence = !isLocalList && CudaMarkedMethodTranspiler.IsSequenceType(type, out var elemType);
        var isMutated = isSequence
            ? writtenElements.Contains(symbol) || writtenDirect.Contains(symbol)
            : writtenDirect.Contains(symbol) || isLocalList;
        var isPassedByPointer = isLocalList || (isMutated && !isSequence);
        var baseName = SanitizeIdentifier(symbol.Name);
        if (string.IsNullOrEmpty(baseName))
            baseName = "cap";
        var cudaParamName = reservedNames.Contains(baseName)
            ? MakeUnique($"cap_{baseName}", reservedNames)
            : MakeUnique(baseName, reservedNames);
        return new MarkedCapturedVariable(
            symbol,
            symbol.Name,
            cudaParamName,
            type,
            isMutated,
            isPassedByPointer,
            isSequence,
            isLocalList,
            isSequence ? elemType : null);
    }

    private static HashSet<ISymbol> CollectDirectWrites(CSharpSyntaxNode body, SemanticModel model, DataFlowAnalysis dataFlow)
    {
        var written = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        foreach (var sym in dataFlow.WrittenInside)
            written.Add(sym);

        foreach (var node in body.DescendantNodesAndSelf())
        {
            switch (node)
            {
                case AssignmentExpressionSyntax assign:
                    AddRootWriteSymbol(assign.Left, model, written);
                    break;
                case PrefixUnaryExpressionSyntax prefix when prefix.IsKind(SyntaxKind.PreIncrementExpression) || prefix.IsKind(SyntaxKind.PreDecrementExpression):
                    AddRootWriteSymbol(prefix.Operand, model, written);
                    break;
                case PostfixUnaryExpressionSyntax postfix when postfix.IsKind(SyntaxKind.PostIncrementExpression) || postfix.IsKind(SyntaxKind.PostDecrementExpression):
                    AddRootWriteSymbol(postfix.Operand, model, written);
                    break;
                case ArgumentSyntax arg when arg.RefKindKeyword.IsKind(SyntaxKind.RefKeyword) || arg.RefKindKeyword.IsKind(SyntaxKind.OutKeyword):
                    AddRootWriteSymbol(arg.Expression, model, written);
                    break;
            }
        }
        return written;
    }

    private static void AddRootWriteSymbol(ExpressionSyntax expr, SemanticModel model, HashSet<ISymbol> written)
    {
        var current = UnwrapParens(expr);
        while (current is MemberAccessExpressionSyntax ma)
        {
            var ownerType = model.GetTypeInfo(ma.Expression).Type;
            if (ownerType is not null && !ownerType.IsValueType)
                return;
            current = UnwrapParens(ma.Expression);
        }
        if (current is IdentifierNameSyntax && model.GetSymbolInfo(current).Symbol is { } sym)
            written.Add(sym);
    }

    private static HashSet<ISymbol> CollectSequenceElementWrites(CSharpSyntaxNode body, SemanticModel model)
    {
        var written = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        foreach (var node in body.DescendantNodesAndSelf())
        {
            if (node is AssignmentExpressionSyntax { Left: ElementAccessExpressionSyntax elem } &&
                model.GetSymbolInfo(elem.Expression).Symbol is { } sym)
            {
                written.Add(sym);
            }
            else if (node is PrefixUnaryExpressionSyntax { Operand: ElementAccessExpressionSyntax pElem } &&
                model.GetSymbolInfo(pElem.Expression).Symbol is { } pSym)
            {
                written.Add(pSym);
            }
            else if (node is PostfixUnaryExpressionSyntax { Operand: ElementAccessExpressionSyntax postElem } &&
                model.GetSymbolInfo(postElem.Expression).Symbol is { } postSym)
            {
                written.Add(postSym);
            }
        }
        return written;
    }

    private static (bool UsesError, bool UsesMemoryArena) ScanBodyEffects(CSharpSyntaxNode body, SemanticModel model)
    {
        var usesError = false;
        var usesArena = false;
        foreach (var node in body.DescendantNodesAndSelf())
        {
            switch (node)
            {
                case ThrowStatementSyntax:
                case ThrowExpressionSyntax:
                case TryStatementSyntax:
                    usesError = true;
                    break;
                case ArrayCreationExpressionSyntax:
                    usesArena = true;
                    usesError = true;
                    break;
                case BinaryExpressionSyntax bin when bin.Kind() is SyntaxKind.DivideExpression or SyntaxKind.ModuloExpression:
                    if (CudaMarkedMethodTranspiler.IsIntegralType(model.GetTypeInfo(bin).Type))
                        usesError = true;
                    break;
                case BaseObjectCreationExpressionSyntax create:
                    if (CudaMarkedMethodTranspiler.IsListType(model.GetTypeInfo(create).Type))
                    {
                        usesArena = true;
                        usesError = true;
                    }
                    break;
            }
        }
        return (usesError, usesArena);
    }

    private static bool HasRefOrOutParam(ImmutableArray<MarkedLambdaParameter> parameters)
    {
        foreach (var param in parameters)
        {
            if (param.RefKind is RefKind.Ref or RefKind.Out)
                return true;
        }
        return false;
    }

    private static void RegisterDelegateLocalDeclaration(
        VariableDeclaratorSyntax decl,
        MethodLambdaState state,
        HashSet<string> usedNames,
        MarkedLambdaAnalysisResult result)
    {
        if (state.Method.Model.GetDeclaredSymbol(decl) is not ILocalSymbol local ||
            local.Type is not INamedTypeSymbol { TypeKind: TypeKind.Delegate, DelegateInvokeMethod: not null } delType)
        {
            return;
        }
        var collector = GetOrCreateLocalCollector(local, delType, state);
        if (decl.Initializer?.Value is { } initExpr)
            CollectAssignedDelegateTargets(initExpr, collector, state, usedNames, result);
        else
            collector.MayBeNull = true;
    }

    private static void RegisterDelegateAssignment(
        AssignmentExpressionSyntax assign,
        MethodLambdaState state,
        HashSet<string> usedNames,
        MarkedLambdaAnalysisResult result,
        MarkedContext context)
    {
        var lhsType = state.Method.Model.GetTypeInfo(assign.Left).Type;
        if (!IsDelegateType(lhsType))
            return;
        if (assign.Kind() is SyntaxKind.AddAssignmentExpression or SyntaxKind.SubtractAssignmentExpression)
        {
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                assign.GetLocation(),
                assign.Left.ToString(),
                "Multicast delegate combination is not supported in CUDA",
                "Assign a single lambda or call each target explicitly"));
            return;
        }
        if (assign.IsKind(SyntaxKind.SimpleAssignmentExpression) &&
            state.Method.Model.GetSymbolInfo(assign.Left).Symbol is ILocalSymbol local &&
            local.Type is INamedTypeSymbol delType)
        {
            var collector = GetOrCreateLocalCollector(local, delType, state);
            CollectAssignedDelegateTargets(assign.Right, collector, state, usedNames, result);
        }
    }

    private static void CheckMulticastDelegateCall(InvocationExpressionSyntax inv, MarkedMethodPlan method, MarkedContext context)
    {
        if (method.Model.GetSymbolInfo(inv).Symbol is not IMethodSymbol sym)
            return;
        var containing = sym.ContainingType?.ToDisplayString();
        if (string.Equals(containing, "System.Delegate", StringComparison.Ordinal) &&
            sym.Name is "Combine" or "Remove" or "RemoveAll")
        {
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                inv.GetLocation(),
                $"Delegate.{sym.Name}",
                "Multicast delegates are not supported in CUDA",
                "Use a single delegate target or call each method directly"));
        }
    }

    private static LocalDispatchCollector GetOrCreateLocalCollector(
        ILocalSymbol local,
        INamedTypeSymbol delType,
        MethodLambdaState state)
    {
        if (state.Locals.TryGetValue(local, out var existing))
            return existing;
        var collector = new LocalDispatchCollector(local, delType, state.Method);
        state.Locals[local] = collector;
        state.OrderedLocals.Add(collector);
        return collector;
    }

    private static void CollectAssignedDelegateTargets(
        ExpressionSyntax expr,
        LocalDispatchCollector collector,
        MethodLambdaState state,
        HashSet<string> usedNames,
        MarkedLambdaAnalysisResult result)
    {
        var unwrapped = UnwrapDelegateWrapper(expr, state.Method.Model);
        if (unwrapped.IsKind(SyntaxKind.NullLiteralExpression) ||
            unwrapped.IsKind(SyntaxKind.DefaultLiteralExpression) ||
            unwrapped is DefaultExpressionSyntax)
        {
            collector.MayBeNull = true;
            return;
        }
        if (unwrapped is ConditionalExpressionSyntax cond)
        {
            CollectAssignedDelegateTargets(cond.WhenTrue, collector, state, usedNames, result);
            CollectAssignedDelegateTargets(cond.WhenFalse, collector, state, usedNames, result);
            return;
        }
        if (unwrapped is AnonymousFunctionExpressionSyntax anon)
        {
            var plan = RegisterAnonymousFunction(anon, state, usedNames, result);
            if (plan is not null)
                AddCollectorTarget(collector, expr, unwrapped, plan);
            return;
        }
        var sym = state.Method.Model.GetSymbolInfo(unwrapped).Symbol;
        if (sym is ILocalSymbol otherLocal && IsDelegateType(otherLocal.Type))
        {
            if (!collector.AssignedFromLocals.Contains(otherLocal))
                collector.AssignedFromLocals.Add(otherLocal);
            return;
        }
        if (TryResolveMethodGroupPlan(unwrapped, collector.DelegateType, state, usedNames, result, out var mgPlan))
            AddCollectorTarget(collector, expr, unwrapped, mgPlan);
    }

    private static void AddCollectorTarget(
        LocalDispatchCollector collector,
        ExpressionSyntax outerExpr,
        ExpressionSyntax innerExpr,
        MarkedLambdaPlan plan)
    {
        if (!collector.Targets.Contains(plan))
            collector.Targets.Add(plan);
        collector.TargetsBySyntax[innerExpr] = plan;
        collector.TargetsBySyntax[outerExpr] = plan;
    }

    private static bool TryResolveMethodGroupPlan(
        ExpressionSyntax expr,
        INamedTypeSymbol? expectedDelegateType,
        MethodLambdaState state,
        HashSet<string> usedNames,
        MarkedLambdaAnalysisResult result,
        out MarkedLambdaPlan plan)
    {
        if (result.LambdasBySyntax.TryGetValue(expr, out plan!))
            return true;
        var methodSym = ResolveMethodGroupSymbol(expr, state.Method.Model);
        if (methodSym is null)
        {
            plan = null!;
            return false;
        }
        var invokeMethod = expectedDelegateType?.DelegateInvokeMethod ?? ResolveDelegateInvokeMethod(expr, state.Method.Model);
        if (invokeMethod is null)
        {
            plan = null!;
            return false;
        }
        var ordinal = ++state.NextLambdaOrdinal;
        var shortTag = SanitizeIdentifier(methodSym.Name);
        if (string.IsNullOrEmpty(shortTag))
            shortTag = string.Create(CultureInfo.InvariantCulture, $"mg{ordinal}");
        var emittedName = MakeUnique($"{state.Method.EmittedName}_{shortTag}", usedNames);
        var paramBuilder = ImmutableArray.CreateBuilder<MarkedLambdaParameter>(methodSym.Parameters.Length);
        foreach (var p in methodSym.Parameters)
            paramBuilder.Add(new MarkedLambdaParameter(p.Name, p, p.Type, p.RefKind));

        plan = new MarkedLambdaPlan(
            emittedName,
            shortTag,
            ordinal,
            MarkedDelegateTargetKind.MethodGroup,
            state.Method,
            expr,
            state.Method.Model,
            invokeMethod,
            methodSym,
            paramBuilder.MoveToImmutable(),
            [],
            invokeMethod.ReturnType,
            bodySyntax: null,
            canInline: false,
            usesError: false,
            usesMemoryArena: false);
        result.Lambdas.Add(plan);
        result.LambdasBySyntax[expr] = plan;
        result.ReferencedMethodGroups.Add(methodSym);
        return true;
    }

    private static IMethodSymbol? ResolveMethodGroupSymbol(ExpressionSyntax expr, SemanticModel model)
    {
        var op = model.GetOperation(expr);
        if (op is IDelegateCreationOperation { Target: IMethodReferenceOperation mr })
            return mr.Method;
        if (op is IMethodReferenceOperation directMr)
            return directMr.Method;
        var info = model.GetSymbolInfo(expr);
        if (info.Symbol is IMethodSymbol direct)
            return direct;
        if (info.CandidateSymbols.Length == 1 && info.CandidateSymbols[0] is IMethodSymbol candidate)
            return candidate;
        return null;
    }

    private static void FinalizeMethodDispatchPlans(MethodLambdaState state, MarkedLambdaAnalysisResult result)
    {
        PropagateLocalDelegateAliases(state);
        var tagMaps = AssignUnifiedTagMaps(state);
        foreach (ref readonly var collector in CollectionsMarshal.AsSpan(state.OrderedLocals))
            BuildSingleDispatchPlan(collector, tagMaps[collector.Variable], result);
        DiscoverDelegateInvocationsInMethod(state, result);
    }

    private static void PropagateLocalDelegateAliases(MethodLambdaState state)
    {
        var changed = true;
        while (changed)
        {
            changed = false;
            foreach (ref readonly var collector in CollectionsMarshal.AsSpan(state.OrderedLocals))
            {
                foreach (ref readonly var srcLocal in CollectionsMarshal.AsSpan(collector.AssignedFromLocals))
                {
                    if (!state.Locals.TryGetValue(srcLocal, out var src))
                        continue;
                    if (src.MayBeNull && !collector.MayBeNull)
                    {
                        collector.MayBeNull = true;
                        changed = true;
                    }
                    foreach (ref readonly var target in CollectionsMarshal.AsSpan(src.Targets))
                    {
                        if (!collector.Targets.Contains(target))
                        {
                            collector.Targets.Add(target);
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    private static Dictionary<ILocalSymbol, Dictionary<MarkedLambdaPlan, int>> AssignUnifiedTagMaps(MethodLambdaState state)
    {
        var maps = new Dictionary<ILocalSymbol, Dictionary<MarkedLambdaPlan, int>>(SymbolEqualityComparer.Default);
        var visited = new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
        foreach (ref readonly var collector in CollectionsMarshal.AsSpan(state.OrderedLocals))
        {
            if (!visited.Add(collector.Variable))
                continue;
            var group = CollectConnectedLocals(collector.Variable, state, visited);
            var tagMap = new Dictionary<MarkedLambdaPlan, int>();
            var nextTag = 1;
            foreach (ref readonly var member in CollectionsMarshal.AsSpan(group))
            {
                foreach (ref readonly var target in CollectionsMarshal.AsSpan(member.Targets))
                {
                    if (!tagMap.ContainsKey(target))
                        tagMap[target] = nextTag++;
                }
            }
            foreach (ref readonly var member in CollectionsMarshal.AsSpan(group))
                maps[member.Variable] = tagMap;
        }
        return maps;
    }

    private static List<LocalDispatchCollector> CollectConnectedLocals(
        ILocalSymbol seed,
        MethodLambdaState state,
        HashSet<ILocalSymbol> visited)
    {
        var group = new List<LocalDispatchCollector>();
        var queue = new Queue<ILocalSymbol>();
        queue.Enqueue(seed);
        while (queue.Count > 0)
        {
            var cur = queue.Dequeue();
            if (!state.Locals.TryGetValue(cur, out var curCol))
                continue;
            group.Add(curCol);
            foreach (ref readonly var src in CollectionsMarshal.AsSpan(curCol.AssignedFromLocals))
            {
                if (visited.Add(src))
                    queue.Enqueue(src);
            }
            foreach (ref readonly var other in CollectionsMarshal.AsSpan(state.OrderedLocals))
            {
                if (other.AssignedFromLocals.Contains(cur) && visited.Add(other.Variable))
                    queue.Enqueue(other.Variable);
            }
        }
        return group;
    }

    private static void BuildSingleDispatchPlan(
        LocalDispatchCollector collector,
        Dictionary<MarkedLambdaPlan, int> tagMap,
        MarkedLambdaAnalysisResult result)
    {
        var targetBuilder = ImmutableArray.CreateBuilder<MarkedDelegateDispatchTarget>(collector.Targets.Count);
        var requiresSwitch = collector.Targets.Count > 1 || collector.MayBeNull;
        foreach (ref readonly var lambda in CollectionsMarshal.AsSpan(collector.Targets))
        {
            if (requiresSwitch && lambda.TargetKind != MarkedDelegateTargetKind.MethodGroup)
                lambda.NeedsStaticHelper = true;
            targetBuilder.Add(new MarkedDelegateDispatchTarget(tagMap[lambda], lambda));
        }
        var targets = targetBuilder.MoveToImmutable();
        var syntaxTags = new Dictionary<SyntaxNode, int>();
        foreach (var pair in collector.TargetsBySyntax)
        {
            if (tagMap.TryGetValue(pair.Value, out var tag))
                syntaxTags[pair.Key] = tag;
        }
        var tagVarName = SanitizeIdentifier(collector.Variable.Name) + "_tag";
        var plan = new MarkedDelegateDispatchPlan(
            collector.Variable,
            tagVarName,
            collector.OwnerMethod,
            collector.DelegateType,
            collector.DelegateType.DelegateInvokeMethod!,
            targets,
            MergeCaptures(targets),
            collector.MayBeNull,
            syntaxTags);
        result.DispatchPlans.Add(plan);
        result.DispatchByLocal[collector.Variable] = plan;
    }

    private static ImmutableArray<MarkedCapturedVariable> MergeCaptures(ImmutableArray<MarkedDelegateDispatchTarget> targets)
    {
        var bySymbol = new Dictionary<ISymbol, MarkedCapturedVariable>(SymbolEqualityComparer.Default);
        var ordered = new List<ISymbol>();
        foreach (var target in targets)
        {
            foreach (var cap in target.Lambda.Captures)
            {
                if (!bySymbol.TryGetValue(cap.Symbol, out var existing))
                {
                    bySymbol[cap.Symbol] = cap;
                    ordered.Add(cap.Symbol);
                }
                else if (cap.IsMutated && !existing.IsMutated)
                {
                    bySymbol[cap.Symbol] = existing with
                    {
                        IsMutated = true,
                        IsPassedByPointer = existing.IsLocalList || !existing.IsSequence
                    };
                }
            }
        }
        ordered.Sort(static (a, b) => string.Compare(a.Name, b.Name, StringComparison.Ordinal));
        var builder = ImmutableArray.CreateBuilder<MarkedCapturedVariable>(ordered.Count);
        foreach (ref readonly var sym in CollectionsMarshal.AsSpan(ordered))
            builder.Add(bySymbol[sym]);
        return builder.MoveToImmutable();
    }

    private static void DiscoverDelegateInvocationsInMethod(MethodLambdaState state, MarkedLambdaAnalysisResult result)
    {
        var body = GetMethodBody(state.Method);
        if (body is null)
            return;
        foreach (var inv in body.DescendantNodesAndSelf().OfType<InvocationExpressionSyntax>())
        {
            var receiver = UnwrapDelegateInvokeReceiver(inv, state.Method.Model);
            if (receiver is null)
                continue;
            var unwrapped = UnwrapDelegateWrapper(receiver, state.Method.Model);
            if (unwrapped is AnonymousFunctionExpressionSyntax anon &&
                result.LambdasBySyntax.TryGetValue(anon, out var directLambda))
            {
                result.DirectLambdaInvocations[inv] = directLambda;
                continue;
            }
            if (state.Method.Model.GetSymbolInfo(unwrapped).Symbol is ILocalSymbol local &&
                result.DispatchByLocal.TryGetValue(local, out var dispatchPlan))
            {
                result.LocalDelegateInvocations[inv] = dispatchPlan;
            }
        }
    }

    internal static ExpressionSyntax? UnwrapDelegateInvokeReceiver(InvocationExpressionSyntax inv, SemanticModel model)
    {
        if (inv.Expression is MemberAccessExpressionSyntax ma &&
            string.Equals(ma.Name.Identifier.ValueText, "Invoke", StringComparison.Ordinal) &&
            IsDelegateType(model.GetTypeInfo(ma.Expression).Type))
        {
            return ma.Expression;
        }
        if (IsDelegateType(model.GetTypeInfo(inv.Expression).Type))
            return inv.Expression;
        return null;
    }

    private static void SpecializeDelegateHelpers(
        List<MarkedMethodPlan> methods,
        Dictionary<IMethodSymbol, MethodLambdaState> states,
        HashSet<string> usedNames,
        MarkedLambdaAnalysisResult result,
        MarkedContext context)
    {
        var templates = new Dictionary<IMethodSymbol, MarkedMethodPlan>(SymbolEqualityComparer.Default);
        foreach (ref readonly var method in CollectionsMarshal.AsSpan(methods))
        {
            if (!method.IsEntryPoint && HasDelegateParameter(method.Symbol))
            {
                templates[method.Symbol] = method;
                result.UnspecializedDelegateTemplates.Add(method.Symbol);
            }
        }
        if (templates.Count == 0)
            return;

        var specCache = new Dictionary<IMethodSymbol, Dictionary<string, MarkedDelegateHelperSpecializationPlan>>(SymbolEqualityComparer.Default);
        var scannedSpecs = 0;
        var changed = true;
        while (changed)
        {
            changed = false;
            foreach (ref readonly var caller in CollectionsMarshal.AsSpan(methods))
            {
                if (templates.ContainsKey(caller.Symbol))
                    continue;
                if (SpecializeCallsInCaller(caller, callerSpec: null, templates, states[caller.Symbol], specCache, usedNames, result, context))
                    changed = true;
            }
            while (scannedSpecs < result.HelperSpecializations.Count)
            {
                var spec = result.HelperSpecializations[scannedSpecs++];
                if (SpecializeCallsInCaller(spec.TemplateMethod, spec, templates, states[spec.TemplateMethod.Symbol], specCache, usedNames, result, context))
                    changed = true;
            }
        }
    }

    private static bool SpecializeCallsInCaller(
        MarkedMethodPlan caller,
        MarkedDelegateHelperSpecializationPlan? callerSpec,
        Dictionary<IMethodSymbol, MarkedMethodPlan> templates,
        MethodLambdaState callerState,
        Dictionary<IMethodSymbol, Dictionary<string, MarkedDelegateHelperSpecializationPlan>> specCache,
        HashSet<string> usedNames,
        MarkedLambdaAnalysisResult result,
        MarkedContext context)
    {
        var body = GetMethodBody(caller);
        if (body is null)
            return false;
        var added = false;
        foreach (var inv in body.DescendantNodesAndSelf().OfType<InvocationExpressionSyntax>())
        {
            if (caller.Model.GetSymbolInfo(inv).Symbol is not IMethodSymbol targetSym ||
                !templates.TryGetValue(targetSym, out var template))
            {
                continue;
            }
            if (TryBuildHelperSpecialization(inv, caller, callerSpec, template, callerState, specCache, usedNames, result, context, out var specPlan, out var isNew))
            {
                result.CallSpecializations[inv] = specPlan;
                if (isNew)
                    added = true;
            }
        }
        return added;
    }

    private static bool TryBuildHelperSpecialization(
        InvocationExpressionSyntax inv,
        MarkedMethodPlan caller,
        MarkedDelegateHelperSpecializationPlan? callerSpec,
        MarkedMethodPlan template,
        MethodLambdaState callerState,
        Dictionary<IMethodSymbol, Dictionary<string, MarkedDelegateHelperSpecializationPlan>> specCache,
        HashSet<string> usedNames,
        MarkedLambdaAnalysisResult result,
        MarkedContext context,
        out MarkedDelegateHelperSpecializationPlan specPlan,
        out bool isNew)
    {
        var bindings = ImmutableArray.CreateBuilder<MarkedDelegateParamBinding>();
        var keyPieces = new List<string>();
        foreach (var param in template.Symbol.Parameters)
        {
            if (!IsDelegateType(param.Type))
                continue;
            var argExpr = FindArgumentForParameter(inv, param);
            if (argExpr is null ||
                !TryResolveDelegateArgumentBinding(argExpr, param, caller, callerSpec, callerState, usedNames, result, out var binding, out var keyPiece))
            {
                ReportUnresolvableDelegateArgument(template, param, argExpr ?? (SyntaxNode)inv, context);
                specPlan = null!;
                isNew = false;
                return false;
            }
            bindings.Add(binding);
            keyPieces.Add(keyPiece);
        }

        var specKey = string.Join("_", keyPieces);
        if (!specCache.TryGetValue(template.Symbol, out var byKey))
        {
            byKey = new Dictionary<string, MarkedDelegateHelperSpecializationPlan>(StringComparer.Ordinal);
            specCache[template.Symbol] = byKey;
        }
        if (byKey.TryGetValue(specKey, out specPlan!))
        {
            isNew = false;
            return true;
        }

        var (normalizedBindings, injectedCaptures, usesError, usesArena) =
            CollectSpecializationCapturesAndEffects(template, bindings.MoveToImmutable());
        var emittedName = MakeUnique($"{template.EmittedName}_{specKey}", usedNames);
        specPlan = new MarkedDelegateHelperSpecializationPlan(
            template,
            specKey,
            emittedName,
            normalizedBindings,
            injectedCaptures,
            usesError,
            usesArena);
        byKey[specKey] = specPlan;
        result.HelperSpecializations.Add(specPlan);
        if (usesArena)
            context.UsesMemoryArena = true;
        isNew = true;
        return true;
    }

    private static void ReportUnresolvableDelegateArgument(
        MarkedMethodPlan template,
        IParameterSymbol param,
        SyntaxNode site,
        MarkedContext context) =>
        context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            site.GetLocation(),
            $"{template.Symbol.Name}.{param.Name}",
            "The delegate argument is not statically resolvable at build time",
            "Pass a lambda expression, method group, or local delegate variable with statically known targets"));

    private static bool TryResolveDelegateArgumentBinding(
        ExpressionSyntax argExpr,
        IParameterSymbol targetParam,
        MarkedMethodPlan caller,
        MarkedDelegateHelperSpecializationPlan? callerSpec,
        MethodLambdaState callerState,
        HashSet<string> usedNames,
        MarkedLambdaAnalysisResult result,
        out MarkedDelegateParamBinding binding,
        out string keyPiece)
    {
        var unwrapped = UnwrapDelegateWrapper(argExpr, caller.Model);
        if (unwrapped is AnonymousFunctionExpressionSyntax anon)
        {
            var lambda = RegisterAnonymousFunction(anon, callerState, usedNames, result);
            if (lambda is not null)
            {
                binding = new MarkedDelegateParamBinding(targetParam.Ordinal, targetParam.Name, lambda, DispatchPlan: null, lambda.Captures);
                keyPiece = lambda.ShortTag;
                return true;
            }
        }
        var sym = caller.Model.GetSymbolInfo(unwrapped).Symbol;
        if (sym is IParameterSymbol callerParam && callerSpec is not null && callerSpec.TryGetBinding(callerParam, out var forwarded))
        {
            binding = forwarded with { ParameterOrdinal = targetParam.Ordinal, ParameterName = targetParam.Name };
            keyPiece = forwarded.SingleLambda?.ShortTag ?? forwarded.DispatchPlan?.TagVariableName ?? "delegate";
            return true;
        }
        if (sym is ILocalSymbol local && result.DispatchByLocal.TryGetValue(local, out var dispatch))
        {
            if (dispatch.IsSingleTarget)
            {
                var single = dispatch.Targets[0].Lambda;
                binding = new MarkedDelegateParamBinding(targetParam.Ordinal, targetParam.Name, single, DispatchPlan: null, single.Captures);
                keyPiece = single.ShortTag;
                return true;
            }
            binding = new MarkedDelegateParamBinding(targetParam.Ordinal, targetParam.Name, SingleLambda: null, dispatch, dispatch.AllCaptures);
            keyPiece = $"dispatch_{dispatch.TagVariableName}";
            return true;
        }
        var delType = targetParam.Type as INamedTypeSymbol;
        if (TryResolveMethodGroupPlan(unwrapped, delType, callerState, usedNames, result, out var mgPlan))
        {
            binding = new MarkedDelegateParamBinding(targetParam.Ordinal, targetParam.Name, mgPlan, DispatchPlan: null, []);
            keyPiece = mgPlan.ShortTag;
            return true;
        }
        binding = null!;
        keyPiece = string.Empty;
        return false;
    }

    private static (
        ImmutableArray<MarkedDelegateParamBinding> Bindings,
        ImmutableArray<MarkedCapturedVariable> Captures,
        bool UsesError,
        bool UsesArena)
        CollectSpecializationCapturesAndEffects(
            MarkedMethodPlan template,
            ImmutableArray<MarkedDelegateParamBinding> bindings)
    {
        var reserved = new HashSet<string>(StringComparer.Ordinal);
        foreach (var param in template.Parameters)
        {
            if (!IsDelegateType(param.Symbol.Type))
                reserved.Add(param.Name);
        }
        var usesError = template.UsesError;
        var usesArena = template.UsesMemoryArena;
        var mergedBySymbol = new Dictionary<ISymbol, MarkedCapturedVariable>(SymbolEqualityComparer.Default);
        var orderedSymbols = new List<ISymbol>();

        foreach (var binding in bindings)
        {
            AccumulateBindingEffects(binding, ref usesError, ref usesArena);
            foreach (var cap in binding.ExtraCaptures)
                MergeCapturedSymbol(cap, reserved, mergedBySymbol, orderedSymbols);
        }

        var normalizedBindings = ImmutableArray.CreateBuilder<MarkedDelegateParamBinding>(bindings.Length);
        foreach (var binding in bindings)
        {
            var remapped = ImmutableArray.CreateBuilder<MarkedCapturedVariable>(binding.ExtraCaptures.Length);
            foreach (var cap in binding.ExtraCaptures)
                remapped.Add(mergedBySymbol[cap.Symbol]);
            normalizedBindings.Add(binding with { ExtraCaptures = remapped.MoveToImmutable() });
        }

        var allCaptures = ImmutableArray.CreateBuilder<MarkedCapturedVariable>(orderedSymbols.Count);
        foreach (ref readonly var sym in CollectionsMarshal.AsSpan(orderedSymbols))
            allCaptures.Add(mergedBySymbol[sym]);
        return (normalizedBindings.MoveToImmutable(), allCaptures.MoveToImmutable(), usesError, usesArena);
    }

    private static void AccumulateBindingEffects(
        MarkedDelegateParamBinding binding,
        ref bool usesError,
        ref bool usesArena)
    {
        if (binding.SingleLambda is { } single)
        {
            usesError |= single.UsesError;
            usesArena |= single.UsesMemoryArena;
        }
        else if (binding.DispatchPlan is { } dispatch)
        {
            usesError |= dispatch.MayBeNull;
            foreach (var target in dispatch.Targets)
            {
                usesError |= target.Lambda.UsesError;
                usesArena |= target.Lambda.UsesMemoryArena;
            }
        }
    }

    private static void MergeCapturedSymbol(
        MarkedCapturedVariable cap,
        HashSet<string> reserved,
        Dictionary<ISymbol, MarkedCapturedVariable> mergedBySymbol,
        List<ISymbol> orderedSymbols)
    {
        if (!mergedBySymbol.TryGetValue(cap.Symbol, out var existing))
        {
            var name = MakeUnique(cap.CudaParamName, reserved);
            mergedBySymbol[cap.Symbol] = cap with { CudaParamName = name };
            orderedSymbols.Add(cap.Symbol);
            return;
        }
        if (cap.IsMutated && !existing.IsMutated)
        {
            mergedBySymbol[cap.Symbol] = existing with
            {
                IsMutated = true,
                IsPassedByPointer = existing.IsLocalList || !existing.IsSequence
            };
        }
    }

    internal static ExpressionSyntax? FindArgumentForParameter(InvocationExpressionSyntax inv, IParameterSymbol param)
    {
        var args = inv.ArgumentList.Arguments;
        for (var i = 0; i < args.Count; i++)
        {
            if (args[i].NameColon is { } named &&
                string.Equals(named.Name.Identifier.ValueText, param.Name, StringComparison.Ordinal))
            {
                return args[i].Expression;
            }
        }
        return param.Ordinal < args.Count && args[param.Ordinal].NameColon is null
            ? args[param.Ordinal].Expression
            : null;
    }

    internal static ExpressionSyntax UnwrapDelegateWrapper(ExpressionSyntax expr, SemanticModel model)
    {
        var current = expr;
        while (true)
        {
            if (current is ParenthesizedExpressionSyntax paren)
            {
                current = paren.Expression;
                continue;
            }
            if (current is PostfixUnaryExpressionSyntax suppress &&
                suppress.IsKind(SyntaxKind.SuppressNullableWarningExpression))
            {
                current = suppress.Operand;
                continue;
            }
            if (current is CastExpressionSyntax cast && IsDelegateType(model.GetTypeInfo(cast.Type).Type))
            {
                current = cast.Expression;
                continue;
            }
            if (current is BaseObjectCreationExpressionSyntax { ArgumentList.Arguments.Count: 1 } create &&
                IsDelegateType(model.GetTypeInfo(create).Type))
            {
                current = create.ArgumentList.Arguments[0].Expression;
                continue;
            }
            return current;
        }
    }

    private static ExpressionSyntax UnwrapParens(ExpressionSyntax expr)
    {
        while (true)
        {
            if (expr is ParenthesizedExpressionSyntax paren)
            {
                expr = paren.Expression;
                continue;
            }
            if (expr is PostfixUnaryExpressionSyntax suppress &&
                suppress.IsKind(SyntaxKind.SuppressNullableWarningExpression))
            {
                expr = suppress.Operand;
                continue;
            }
            return expr;
        }
    }

    private static string MakeUnique(string candidate, HashSet<string> used)
    {
        var name = candidate;
        var suffix = 2;
        while (!used.Add(name))
            name = string.Create(CultureInfo.InvariantCulture, $"{candidate}_{suffix++}");
        return name;
    }
}
