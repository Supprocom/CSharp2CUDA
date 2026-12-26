using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedObjectLayout;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class MarkedLambdaAnalyzer
{
    internal enum MarkedDelegateTargetKind
    {
        Lambda,
        AnonymousMethod,
        MethodGroup
    }

    internal enum MarkedCapturedKind
    {
        Value,
        MutatedPointer,
        ReadOnlySequence,
        WritableSequence,
        WritableListParam,
        LocalListPointer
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
        MarkedCapturedKind Kind,
        bool IsMutated,
        bool IsPassedByPointer,
        bool IsSequence,
        bool IsLocalList,
        ITypeSymbol? SequenceElementType);

    internal sealed class MarkedLambdaPlan(
        string emittedName,
        string shortTag,
        string uniqueKey,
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
        public string UniqueKey { get; } = uniqueKey;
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
        string uniqueKey,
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
        public string UniqueKey { get; } = uniqueKey;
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
        string cacheKey,
        string emittedName,
        ImmutableArray<MarkedDelegateParamBinding> delegateBindings,
        ImmutableArray<MarkedCapturedVariable> allInjectedCaptures,
        bool usesError,
        bool usesMemoryArena)
    {
        public MarkedMethodPlan TemplateMethod { get; } = templateMethod;
        public string SpecializationKey { get; } = specializationKey;
        public string CacheKey { get; } = cacheKey;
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
        private readonly Dictionary<InvocationExpressionSyntax, Dictionary<string, MarkedDelegateHelperSpecializationPlan>> callSpecMap = [];

        public List<MarkedLambdaPlan> Lambdas { get; } = [];
        public Dictionary<SyntaxNode, MarkedLambdaPlan> LambdasBySyntax { get; } = [];
        public List<MarkedDelegateDispatchPlan> DispatchPlans { get; } = [];
        public Dictionary<ILocalSymbol, MarkedDelegateDispatchPlan> DispatchByLocal { get; } = new(SymbolEqualityComparer.Default);
        public List<MarkedDelegateHelperSpecializationPlan> HelperSpecializations { get; } = [];
        public Dictionary<InvocationExpressionSyntax, MarkedDelegateDispatchPlan> LocalDelegateInvocations { get; } = [];
        public Dictionary<InvocationExpressionSyntax, MarkedLambdaPlan> DirectLambdaInvocations { get; } = [];
        public HashSet<IMethodSymbol> UnspecializedDelegateTemplates { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<IMethodSymbol> ReferencedMethodGroups { get; } = new(SymbolEqualityComparer.Default);

        public void SetCallSpecialization(
            IMethodSymbol caller,
            string? callerCacheKey,
            InvocationExpressionSyntax invocation,
            MarkedDelegateHelperSpecializationPlan target)
        {
            if (!callSpecMap.TryGetValue(invocation, out var perCaller))
            {
                perCaller = new Dictionary<string, MarkedDelegateHelperSpecializationPlan>(StringComparer.Ordinal);
                callSpecMap[invocation] = perCaller;
            }
            perCaller[BuildCallerSiteKey(caller, callerCacheKey)] = target;
        }

        public bool TryGetCallSpecialization(
            IMethodSymbol caller,
            string? callerCacheKey,
            InvocationExpressionSyntax invocation,
            out MarkedDelegateHelperSpecializationPlan target)
        {
            if (callSpecMap.TryGetValue(invocation, out var perCaller) &&
                perCaller.TryGetValue(BuildCallerSiteKey(caller, callerCacheKey), out target!))
            {
                return true;
            }
            target = null!;
            return false;
        }

        private static string BuildCallerSiteKey(IMethodSymbol caller, string? callerCacheKey) =>
            string.IsNullOrEmpty(callerCacheKey)
                ? caller.ToDisplayString()
                : $"{caller.ToDisplayString()}|{callerCacheKey}";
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
        PropagateLambdaEffectsToContext(result, context);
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
                    RegisterAnonymousFunction(anon, state, usedNames, result, context);
                    break;
                case VariableDeclaratorSyntax decl:
                    RegisterDelegateLocalDeclaration(decl, state, usedNames, result, context);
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
        MarkedLambdaAnalysisResult result,
        MarkedContext context)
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
        var captures = AnalyzeCaptures(anon, state.Method, parameters);
        var (usesError, usesArena) = ScanBodyEffects(anon.Body, state.Method.Model, context);
        var canInline = anon.Body is ExpressionSyntax && !usesArena && !HasRefOrOutParam(parameters);
        var anonMethodSym = state.Method.Model.GetSymbolInfo(anon).Symbol as IMethodSymbol;
        var plan = new MarkedLambdaPlan(
            emittedName,
            shortTag,
            emittedName,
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
        ApplyEffectsToMethod(state.Method, usesError, usesArena, context);
        return plan;
    }

    private static void ApplyEffectsToMethod(MarkedMethodPlan method, bool usesError, bool usesArena, MarkedContext context)
    {
        if (usesError)
            method.UsesError = true;
        if (usesArena)
        {
            method.UsesMemoryArena = true;
            context.UsesMemoryArena = true;
        }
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
        MarkedMethodPlan ownerMethod,
        ImmutableArray<MarkedLambdaParameter> ownParameters)
    {
        if (ownerMethod.Model.AnalyzeDataFlow(anon) is not { Succeeded: true } dataFlow)
            return [];

        var ownSymbols = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        var reservedNames = CreateReservedCudaNames();
        foreach (var p in ownParameters)
        {
            ReserveParamNameFamily(p.Name, reservedNames);
            if (p.Symbol is not null)
                ownSymbols.Add(p.Symbol);
        }

        var writtenDirect = CollectDirectWrites(anon.Body, ownerMethod.Model, dataFlow);
        var writtenElements = CollectSequenceElementWrites(anon.Body, ownerMethod.Model);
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
            builder.Add(BuildCapturedVariable(symbol, ownerMethod, writtenDirect, writtenElements, reservedNames));
        return builder.MoveToImmutable();
    }

    private static MarkedCapturedVariable BuildCapturedVariable(
        ISymbol symbol,
        MarkedMethodPlan ownerMethod,
        HashSet<ISymbol> writtenDirect,
        HashSet<ISymbol> writtenElements,
        HashSet<string> reservedNames)
    {
        var type = symbol is ILocalSymbol local ? local.Type : ((IParameterSymbol)symbol).Type;
        var (kind, isMutated, isPtr, isSeq, isLocalList, elemType) =
            ClassifyCapturedVariable(symbol, type, ownerMethod, writtenDirect, writtenElements);
        var cudaParamName = AllocateCaptureParamName(symbol.Name, isSeq || kind == MarkedCapturedKind.WritableListParam, reservedNames);
        return new MarkedCapturedVariable(
            symbol,
            symbol.Name,
            cudaParamName,
            type,
            kind,
            isMutated,
            isPtr,
            isSeq,
            isLocalList,
            elemType);
    }

    private static (
        MarkedCapturedKind Kind,
        bool IsMutated,
        bool IsPassedByPointer,
        bool IsSequence,
        bool IsLocalList,
        ITypeSymbol? ElementType)
        ClassifyCapturedVariable(
            ISymbol symbol,
            ITypeSymbol type,
            MarkedMethodPlan ownerMethod,
            HashSet<ISymbol> writtenDirect,
            HashSet<ISymbol> writtenElements)
    {
        var elemWritten = writtenElements.Contains(symbol);
        var directWritten = writtenDirect.Contains(symbol);
        if (symbol is ILocalSymbol && CudaMarkedMethodTranspiler.IsListType(type))
        {
            var listElem = ((INamedTypeSymbol)type).TypeArguments[0];
            return (MarkedCapturedKind.LocalListPointer, true, true, false, true, listElem);
        }
        if (symbol is IParameterSymbol paramSym)
            return ClassifyCapturedParameter(paramSym, type, ownerMethod, directWritten, elemWritten);
        if (CudaMarkedMethodTranspiler.IsSequenceType(type, out var localElem))
        {
            var seqMutated = elemWritten || directWritten;
            var seqKind = seqMutated ? MarkedCapturedKind.WritableSequence : MarkedCapturedKind.ReadOnlySequence;
            return (seqKind, seqMutated, false, true, false, localElem);
        }
        return directWritten
            ? (MarkedCapturedKind.MutatedPointer, true, true, false, false, null)
            : (MarkedCapturedKind.Value, false, false, false, false, null);
    }

    private static (
        MarkedCapturedKind Kind,
        bool IsMutated,
        bool IsPassedByPointer,
        bool IsSequence,
        bool IsLocalList,
        ITypeSymbol? ElementType)
        ClassifyCapturedParameter(
            IParameterSymbol paramSym,
            ITypeSymbol type,
            MarkedMethodPlan ownerMethod,
            bool directWritten,
            bool elemWritten)
    {
        var ownerParam = FindOwnerParam(ownerMethod, paramSym);
        if (ownerParam is { Kind: MarkedParamKind.LocalListRef })
        {
            var listElem = type is INamedTypeSymbol { TypeArguments.Length: 1 } lt ? lt.TypeArguments[0] : ownerParam.ElementType;
            return (MarkedCapturedKind.LocalListPointer, true, true, false, true, listElem);
        }
        if (CudaMarkedMethodTranspiler.IsListType(type))
        {
            var listElem = ((INamedTypeSymbol)type).TypeArguments[0];
            var writableList = ownerParam is { Kind: MarkedParamKind.WritableList } || elemWritten || directWritten;
            return writableList
                ? (MarkedCapturedKind.WritableListParam, true, false, true, false, listElem)
                : (MarkedCapturedKind.ReadOnlySequence, false, false, true, false, listElem);
        }
        if (CudaMarkedMethodTranspiler.IsSequenceType(type, out var seqElem))
        {
            var seqMutated = elemWritten || directWritten || ownerParam is { IsReadOnly: false };
            var seqKind = seqMutated ? MarkedCapturedKind.WritableSequence : MarkedCapturedKind.ReadOnlySequence;
            return (seqKind, seqMutated, false, true, false, seqElem);
        }
        return directWritten
            ? (MarkedCapturedKind.MutatedPointer, true, true, false, false, null)
            : (MarkedCapturedKind.Value, false, false, false, false, null);
    }

    private static MarkedParam? FindOwnerParam(MarkedMethodPlan ownerMethod, IParameterSymbol paramSym)
    {
        foreach (var p in ownerMethod.Parameters)
        {
            if (SymbolEqualityComparer.Default.Equals(p.Symbol, paramSym))
                return p;
        }
        return null;
    }

    private static string AllocateCaptureParamName(string rawName, bool reserveSequenceSuffixes, HashSet<string> reservedNames)
    {
        var baseName = SanitizeIdentifier(rawName);
        if (string.IsNullOrEmpty(baseName))
            baseName = "cap";
        var needsDisambiguation = reservedNames.Contains(baseName) ||
            baseName.StartsWith("c2c_", StringComparison.Ordinal) ||
            baseName.StartsWith("csharp2cuda_", StringComparison.Ordinal);
        var cudaParamName = needsDisambiguation
            ? MakeUnique($"{baseName}_cap", reservedNames)
            : MakeUnique(baseName, reservedNames);
        if (reserveSequenceSuffixes)
            ReserveParamNameFamily(cudaParamName, reservedNames);
        return cudaParamName;
    }

    private static HashSet<string> CreateReservedCudaNames() => new(StringComparer.Ordinal)
    {
        "error",
        "memory",
        "memory_length",
        "memory_used",
        "c2c_this",
        "c2c_mem_used",
        "result",
        "result_length",
        "result_count"
    };

    private static void ReserveParamNameFamily(string name, HashSet<string> reserved)
    {
        reserved.Add(name);
        reserved.Add($"{name}_length");
        reserved.Add($"{name}_count");
        reserved.Add($"{name}_rows");
        reserved.Add($"{name}_columns");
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
                case PrefixUnaryExpressionSyntax prefix when prefix.Kind() is SyntaxKind.PreIncrementExpression or SyntaxKind.PreDecrementExpression:
                    AddRootWriteSymbol(prefix.Operand, model, written);
                    break;
                case PostfixUnaryExpressionSyntax postfix when postfix.Kind() is SyntaxKind.PostIncrementExpression or SyntaxKind.PostDecrementExpression:
                    AddRootWriteSymbol(postfix.Operand, model, written);
                    break;
                case ArgumentSyntax arg when arg.RefKindKeyword.Kind() is SyntaxKind.RefKeyword or SyntaxKind.OutKeyword:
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
            switch (node)
            {
                case AssignmentExpressionSyntax assign:
                    AddElementWriteOwner(assign.Left, model, written);
                    break;
                case PrefixUnaryExpressionSyntax prefix when prefix.Kind() is SyntaxKind.PreIncrementExpression or SyntaxKind.PreDecrementExpression:
                    AddElementWriteOwner(prefix.Operand, model, written);
                    break;
                case PostfixUnaryExpressionSyntax postfix when postfix.Kind() is SyntaxKind.PostIncrementExpression or SyntaxKind.PostDecrementExpression:
                    AddElementWriteOwner(postfix.Operand, model, written);
                    break;
                case ArgumentSyntax arg when arg.RefKindKeyword.Kind() is SyntaxKind.RefKeyword or SyntaxKind.OutKeyword:
                    AddElementWriteOwner(arg.Expression, model, written);
                    break;
                case RefExpressionSyntax refExpr:
                    AddElementWriteOwner(refExpr.Expression, model, written);
                    break;
                case InvocationExpressionSyntax inv:
                    AddSequenceMutatingCallOwner(inv, model, written);
                    break;
            }
        }
        return written;
    }

    private static void AddElementWriteOwner(ExpressionSyntax target, SemanticModel model, HashSet<ISymbol> written)
    {
        var current = UnwrapParens(target);
        while (current is MemberAccessExpressionSyntax ma)
            current = UnwrapParens(ma.Expression);
        if (current is ElementAccessExpressionSyntax elem &&
            model.GetSymbolInfo(UnwrapParens(elem.Expression)).Symbol is { } sym)
        {
            written.Add(sym);
        }
    }

    private static void AddSequenceMutatingCallOwner(InvocationExpressionSyntax inv, SemanticModel model, HashSet<ISymbol> written)
    {
        if (model.GetSymbolInfo(inv).Symbol is not IMethodSymbol sym)
            return;
        if (sym.ContainingType?.SpecialType == SpecialType.System_Array &&
            sym.Name is "Fill" or "Clear" &&
            inv.ArgumentList.Arguments.Count > 0 &&
            model.GetSymbolInfo(UnwrapParens(inv.ArgumentList.Arguments[0].Expression)).Symbol is { } arrSym)
        {
            written.Add(arrSym);
            return;
        }
        if ((CudaMarkedMethodTranspiler.IsListType(sym.ContainingType) || IsCollectionInterface(sym.ContainingType, out _)) &&
            sym.Name is "Add" or "Clear" &&
            inv.Expression is MemberAccessExpressionSyntax ma &&
            model.GetSymbolInfo(UnwrapParens(ma.Expression)).Symbol is { } listSym)
        {
            written.Add(listSym);
        }
    }

    private static (bool UsesError, bool UsesMemoryArena) ScanBodyEffects(
        CSharpSyntaxNode body,
        SemanticModel model,
        MarkedContext context)
    {
        var usesError = false;
        var usesArena = false;
        foreach (var node in body.DescendantNodesAndSelf())
            ScanSingleEffectNode(node, model, context, ref usesError, ref usesArena);
        return (usesError, usesArena);
    }

    private static void ScanSingleEffectNode(
        SyntaxNode node,
        SemanticModel model,
        MarkedContext context,
        ref bool usesError,
        ref bool usesArena)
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
            case AssignmentExpressionSyntax assign when assign.Kind() is SyntaxKind.DivideAssignmentExpression or SyntaxKind.ModuloAssignmentExpression:
                if (CudaMarkedMethodTranspiler.IsIntegralType(model.GetTypeInfo(assign.Left).Type))
                    usesError = true;
                break;
            case BaseObjectCreationExpressionSyntax create:
                ScanObjectCreationEffects(create, model, context, ref usesError, ref usesArena);
                break;
            case ElementAccessExpressionSyntax elem:
                var elemBase = model.GetTypeInfo(elem.Expression).Type;
                if (elemBase is IArrayTypeSymbol { Rank: 2 } || CudaMarkedMethodTranspiler.IsListType(elemBase))
                    usesError = true;
                break;
            case MemberAccessExpressionSyntax ma:
                ScanMemberAccessEffects(ma, model, context, ref usesError, ref usesArena);
                break;
            case InvocationExpressionSyntax inv:
                ScanInvocationEffects(inv, model, context, ref usesError, ref usesArena);
                break;
        }
    }

    private static void ScanObjectCreationEffects(
        BaseObjectCreationExpressionSyntax create,
        SemanticModel model,
        MarkedContext context,
        ref bool usesError,
        ref bool usesArena)
    {
        var type = model.GetTypeInfo(create).Type;
        if (CudaMarkedMethodTranspiler.IsListType(type))
        {
            usesArena = true;
            usesError = true;
            context.UsesListHelper = true;
        }
        else if (IsHeapClass(type, context))
        {
            usesArena = true;
            usesError = true;
        }
        if (model.GetSymbolInfo(create).Symbol is IMethodSymbol ctorSym &&
            context.ConstructorPlans.TryGetValue(ctorSym, out var ctorPlan))
        {
            usesArena |= ctorPlan.UsesMemoryArena;
            usesError |= ctorPlan.UsesError;
        }
    }

    private static void ScanMemberAccessEffects(
        MemberAccessExpressionSyntax ma,
        SemanticModel model,
        MarkedContext context,
        ref bool usesError,
        ref bool usesArena)
    {
        var recvType = model.GetTypeInfo(ma.Expression).Type;
        if ((CudaMarkedMethodTranspiler.IsNullableType(recvType) && string.Equals(ma.Name.Identifier.ValueText, "Value", StringComparison.Ordinal)) ||
            IsHeapClass(recvType, context))
        {
            usesError = true;
        }
        if (model.GetSymbolInfo(ma).Symbol is IPropertySymbol propSym &&
            context.PropertyPlans.TryGetValue(propSym, out var propPlan))
        {
            usesArena |= propPlan.UsesMemoryArena;
            usesError |= propPlan.UsesError;
        }
    }

    private static void ScanInvocationEffects(
        InvocationExpressionSyntax inv,
        SemanticModel model,
        MarkedContext context,
        ref bool usesError,
        ref bool usesArena)
    {
        if (model.GetSymbolInfo(inv).Symbol is not IMethodSymbol sym)
            return;
        if (CudaMarkedMethodTranspiler.IsListType(sym.ContainingType))
        {
            if (string.Equals(sym.Name, "Add", StringComparison.Ordinal))
            {
                usesError = true;
                usesArena = true;
                context.UsesListHelper = true;
            }
            else if (string.Equals(sym.Name, "ToArray", StringComparison.Ordinal))
            {
                usesError = true;
                usesArena = true;
            }
        }
        var typeName = sym.ContainingType?.ToDisplayString();
        if (typeName is "System.ArgumentNullException" or "System.ArgumentOutOfRangeException" ||
            (sym.ContainingType?.SpecialType == SpecialType.System_Array && sym.Name is "Fill" or "Clear"))
        {
            usesError = true;
        }
        if (context.Methods.TryGetValue(sym, out var callee))
        {
            usesError |= callee.UsesError;
            usesArena |= callee.UsesMemoryArena;
        }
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
        MarkedLambdaAnalysisResult result,
        MarkedContext context)
    {
        if (state.Method.Model.GetDeclaredSymbol(decl) is not ILocalSymbol local ||
            local.Type is not INamedTypeSymbol { TypeKind: TypeKind.Delegate, DelegateInvokeMethod: not null } delType)
        {
            return;
        }
        var collector = GetOrCreateLocalCollector(local, delType, state);
        if (decl.Initializer?.Value is { } initExpr)
            CollectAssignedDelegateTargets(initExpr, collector, state, usedNames, result, context);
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
        if (!assign.IsKind(SyntaxKind.SimpleAssignmentExpression))
            return;
        if (state.Method.Model.GetSymbolInfo(assign.Left).Symbol is ILocalSymbol local &&
            local.Type is INamedTypeSymbol delType)
        {
            var collector = GetOrCreateLocalCollector(local, delType, state);
            CollectAssignedDelegateTargets(assign.Right, collector, state, usedNames, result, context);
            return;
        }
        context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            assign.GetLocation(),
            assign.Left.ToString(),
            "Storing a delegate outside a local variable is not supported in CUDA",
            "Keep the delegate in a local variable or pass it directly to a helper method"));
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
        MarkedLambdaAnalysisResult result,
        MarkedContext context)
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
            CollectAssignedDelegateTargets(cond.WhenTrue, collector, state, usedNames, result, context);
            CollectAssignedDelegateTargets(cond.WhenFalse, collector, state, usedNames, result, context);
            return;
        }
        if (unwrapped is AnonymousFunctionExpressionSyntax anon)
        {
            var plan = RegisterAnonymousFunction(anon, state, usedNames, result, context);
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
        {
            AddCollectorTarget(collector, expr, unwrapped, mgPlan);
            return;
        }
        context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            expr.GetLocation(),
            collector.Variable.Name,
            "The delegate value is not statically resolvable at build time",
            "Assign a lambda expression, method group, or local delegate variable with statically known targets"));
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
        var uniqueKey = BuildMethodGroupSignatureKey(methodSym);
        var emittedName = MakeUnique($"{state.Method.EmittedName}_{shortTag}", usedNames);
        var paramBuilder = ImmutableArray.CreateBuilder<MarkedLambdaParameter>(methodSym.Parameters.Length);
        foreach (var p in methodSym.Parameters)
            paramBuilder.Add(new MarkedLambdaParameter(p.Name, p, p.Type, p.RefKind));

        plan = new MarkedLambdaPlan(
            emittedName,
            shortTag,
            uniqueKey,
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

    private static string BuildMethodGroupSignatureKey(IMethodSymbol methodSym)
    {
        var paramParts = new List<string>(methodSym.Parameters.Length);
        foreach (var p in methodSym.Parameters)
            paramParts.Add(p.Type.ToDisplayString());
        var raw = $"mg_{methodSym.ContainingType?.ToDisplayString()}_{methodSym.Name}_{string.Join("_", paramParts)}";
        return SanitizeIdentifier(raw);
    }

    private static IMethodSymbol? ResolveMethodGroupSymbol(ExpressionSyntax expr, SemanticModel model)
    {
        if (expr is not (NameSyntax or MemberAccessExpressionSyntax))
            return null;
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

    private static void FinalizeMethodDispatchPlans(
        MethodLambdaState state,
        MarkedLambdaAnalysisResult result)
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
        var targetKeys = new List<string>(collector.Targets.Count);
        var requiresSwitch = collector.Targets.Count > 1 || collector.MayBeNull;
        foreach (ref readonly var lambda in CollectionsMarshal.AsSpan(collector.Targets))
        {
            if (requiresSwitch && lambda.TargetKind != MarkedDelegateTargetKind.MethodGroup)
                lambda.NeedsStaticHelper = true;
            targetBuilder.Add(new MarkedDelegateDispatchTarget(tagMap[lambda], lambda));
            targetKeys.Add(lambda.UniqueKey);
        }
        var targets = targetBuilder.MoveToImmutable();
        var syntaxTags = new Dictionary<SyntaxNode, int>();
        foreach (var pair in collector.TargetsBySyntax)
        {
            if (tagMap.TryGetValue(pair.Value, out var tag))
                syntaxTags[pair.Key] = tag;
        }
        var tagVarName = SanitizeIdentifier(collector.Variable.Name) + "_tag";
        var uniqueKey = $"{collector.OwnerMethod.EmittedName}_{tagVarName}_{string.Join("_", targetKeys)}";
        if (collector.MayBeNull)
            collector.OwnerMethod.UsesError = true;
        var plan = new MarkedDelegateDispatchPlan(
            collector.Variable,
            tagVarName,
            uniqueKey,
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
                else
                {
                    bySymbol[cap.Symbol] = MergeSingleCaptured(existing, cap);
                }
            }
        }
        ordered.Sort(static (a, b) => string.Compare(a.Name, b.Name, StringComparison.Ordinal));
        var builder = ImmutableArray.CreateBuilder<MarkedCapturedVariable>(ordered.Count);
        foreach (ref readonly var sym in CollectionsMarshal.AsSpan(ordered))
            builder.Add(bySymbol[sym]);
        return builder.MoveToImmutable();
    }

    private static MarkedCapturedVariable MergeSingleCaptured(MarkedCapturedVariable existing, MarkedCapturedVariable incoming)
    {
        if (!incoming.IsMutated || existing.IsMutated)
            return existing;
        var upgradedKind = existing.Kind switch
        {
            MarkedCapturedKind.Value => MarkedCapturedKind.MutatedPointer,
            MarkedCapturedKind.ReadOnlySequence when CudaMarkedMethodTranspiler.IsListType(existing.Type) => MarkedCapturedKind.WritableListParam,
            MarkedCapturedKind.ReadOnlySequence => MarkedCapturedKind.WritableSequence,
            _ => existing.Kind
        };
        return existing with
        {
            Kind = upgradedKind,
            IsMutated = true,
            IsPassedByPointer = upgradedKind is MarkedCapturedKind.MutatedPointer or MarkedCapturedKind.LocalListPointer
        };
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
                result.SetCallSpecialization(caller.Symbol, callerSpec?.CacheKey, inv, specPlan);
                ApplyEffectsToMethod(caller, specPlan.UsesError, specPlan.UsesMemoryArena, context);
                if (callerSpec is not null)
                {
                    callerSpec.UsesError |= specPlan.UsesError;
                    callerSpec.UsesMemoryArena |= specPlan.UsesMemoryArena;
                }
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
        var shortKeyPieces = new List<string>();
        var cacheKeyPieces = new List<string>();
        foreach (var param in template.Symbol.Parameters)
        {
            if (!IsDelegateType(param.Type))
                continue;
            var argExpr = FindArgumentForParameter(inv, param);
            if (argExpr is null ||
                !TryResolveDelegateArgumentBinding(argExpr, param, caller, callerSpec, callerState, usedNames, result, context, out var binding, out var shortPiece, out var cachePiece))
            {
                ReportUnresolvableDelegateArgument(template, param, argExpr ?? (SyntaxNode)inv, context);
                specPlan = null!;
                isNew = false;
                return false;
            }
            bindings.Add(binding);
            shortKeyPieces.Add(shortPiece);
            cacheKeyPieces.Add(cachePiece);
        }

        var shortKey = string.Join("_", shortKeyPieces);
        var cacheKey = string.Join("__", cacheKeyPieces);
        if (!specCache.TryGetValue(template.Symbol, out var byKey))
        {
            byKey = new Dictionary<string, MarkedDelegateHelperSpecializationPlan>(StringComparer.Ordinal);
            specCache[template.Symbol] = byKey;
        }
        if (byKey.TryGetValue(cacheKey, out specPlan!))
        {
            isNew = false;
            return true;
        }

        var (normalizedBindings, injectedCaptures, usesError, usesArena) =
            CollectSpecializationCapturesAndEffects(template, bindings.MoveToImmutable());
        var emittedName = MakeUnique($"{template.EmittedName}_{shortKey}", usedNames);
        specPlan = new MarkedDelegateHelperSpecializationPlan(
            template,
            shortKey,
            cacheKey,
            emittedName,
            normalizedBindings,
            injectedCaptures,
            usesError,
            usesArena);
        byKey[cacheKey] = specPlan;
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
        MarkedContext context,
        out MarkedDelegateParamBinding binding,
        out string shortPiece,
        out string cachePiece)
    {
        var unwrapped = UnwrapDelegateWrapper(argExpr, caller.Model);
        if (unwrapped is AnonymousFunctionExpressionSyntax anon)
        {
            var lambda = RegisterAnonymousFunction(anon, callerState, usedNames, result, context);
            if (lambda is not null)
            {
                binding = new MarkedDelegateParamBinding(targetParam.Ordinal, targetParam.Name, lambda, DispatchPlan: null, lambda.Captures);
                shortPiece = lambda.ShortTag;
                cachePiece = lambda.UniqueKey;
                return true;
            }
        }
        var sym = caller.Model.GetSymbolInfo(unwrapped).Symbol;
        if (sym is IParameterSymbol callerParam && callerSpec is not null && callerSpec.TryGetBinding(callerParam, out var forwarded))
        {
            binding = forwarded with { ParameterOrdinal = targetParam.Ordinal, ParameterName = targetParam.Name };
            shortPiece = forwarded.SingleLambda?.ShortTag ?? $"dispatch_{forwarded.DispatchPlan?.TagVariableName ?? "delegate"}";
            cachePiece = forwarded.SingleLambda?.UniqueKey ?? forwarded.DispatchPlan?.UniqueKey ?? "delegate";
            return true;
        }
        if (sym is ILocalSymbol local && result.DispatchByLocal.TryGetValue(local, out var dispatch))
        {
            if (dispatch.IsSingleTarget)
            {
                var single = dispatch.Targets[0].Lambda;
                binding = new MarkedDelegateParamBinding(targetParam.Ordinal, targetParam.Name, single, DispatchPlan: null, single.Captures);
                shortPiece = single.ShortTag;
                cachePiece = single.UniqueKey;
                return true;
            }
            binding = new MarkedDelegateParamBinding(targetParam.Ordinal, targetParam.Name, SingleLambda: null, dispatch, dispatch.AllCaptures);
            shortPiece = $"dispatch_{dispatch.TagVariableName}";
            cachePiece = dispatch.UniqueKey;
            return true;
        }
        var delType = targetParam.Type as INamedTypeSymbol;
        if (TryResolveMethodGroupPlan(unwrapped, delType, callerState, usedNames, result, out var mgPlan))
        {
            binding = new MarkedDelegateParamBinding(targetParam.Ordinal, targetParam.Name, mgPlan, DispatchPlan: null, []);
            shortPiece = mgPlan.ShortTag;
            cachePiece = mgPlan.UniqueKey;
            return true;
        }
        binding = null!;
        shortPiece = string.Empty;
        cachePiece = string.Empty;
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
        var reserved = CreateReservedCudaNames();
        foreach (var param in template.Parameters)
        {
            if (!IsDelegateType(param.Symbol.Type))
                ReserveParamNameFamily(param.Name, reserved);
            else
                reserved.Add($"{param.Name}_tag");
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
            var name = AllocateCaptureParamName(cap.CudaParamName, cap.IsSequence || cap.Kind == MarkedCapturedKind.WritableListParam, reserved);
            mergedBySymbol[cap.Symbol] = cap with { CudaParamName = name };
            orderedSymbols.Add(cap.Symbol);
            return;
        }
        mergedBySymbol[cap.Symbol] = MergeSingleCaptured(existing, cap);
    }

    private static void PropagateLambdaEffectsToContext(MarkedLambdaAnalysisResult result, MarkedContext context)
    {
        foreach (ref readonly var lambda in CollectionsMarshal.AsSpan(result.Lambdas))
            ApplyEffectsToMethod(lambda.OwnerMethod, lambda.UsesError, lambda.UsesMemoryArena, context);
        foreach (ref readonly var spec in CollectionsMarshal.AsSpan(result.HelperSpecializations))
        {
            if (spec.UsesMemoryArena)
                context.UsesMemoryArena = true;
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
