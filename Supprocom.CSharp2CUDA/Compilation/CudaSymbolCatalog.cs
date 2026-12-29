using System.Collections;
using System.Collections.Immutable;
using System.Runtime.CompilerServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Supprocom.CSharp2CUDA.Compilation;

internal sealed class CudaSymbolCatalog
{
    private const string PackageAssemblyName = "Supprocom.CSharp2CUDA";
    private const string MemoryAssemblyName = "System.Memory";
    private const string NoSource =
        ".NET has no C# source for it, and CUDA's function differs from it in the last digits";

    private const int CoreTypeSlotCount = 23;
    private const int PackageTypeSlotCount = 21;
    private const int RuntimeMethodBucketCount = 6;
    private const int RefusedMethodBucketCount = 4;
    private const int RuntimeFieldBucketCount = 13;

    private static readonly object MissingMarker = new();

    private static readonly ConditionalWeakTable<IAssemblySymbol, CoreSymbolStore> CoreLibCache = new();
    private static readonly ConditionalWeakTable<IAssemblySymbol, PackageSymbolStore> PackageCache = new();

    private readonly CSharpCompilation compilation;
    private readonly RuntimeMethodDictionary runtimeMethods;
    private readonly RefusedMethodDictionary refusedMethods;
    private readonly RuntimeFieldDictionary runtimeFields;
    private CoreContext? coreContext;
    private PackageContext? packageContext;
    private CoreSymbolStore? localCoreStore;
    private PackageSymbolStore? localPackageStore;
    private object? cachedMemoryAssembly;
    private INamedTypeSymbol? cachedCudaType;
    private INamedTypeSymbol? cachedSpanType;
    private INamedTypeSymbol? cachedReadOnlySpanType;
    private INamedTypeSymbol? cachedIndexType;
    private INamedTypeSymbol? cachedMemoryExtensionsType;

    public CudaSymbolCatalog(CSharpCompilation compilation)
    {
        this.compilation = compilation;
        runtimeMethods = new RuntimeMethodDictionary(this);
        refusedMethods = new RefusedMethodDictionary(this);
        runtimeFields = new RuntimeFieldDictionary(this);
    }

    public INamedTypeSymbol? CudaType => ResolvePackageType(PackageTypeSlot.Cuda);

    public INamedTypeSymbol? TranspileToCUDAAttributeType =>
        ResolvePackageType(PackageTypeSlot.TranspileToCUDAAttribute);

    public INamedTypeSymbol? SpanType => ResolveCoreType(CoreTypeSlot.Span);

    public INamedTypeSymbol? ReadOnlySpanType => ResolveCoreType(CoreTypeSlot.ReadOnlySpan);

    public INamedTypeSymbol? IndexType => ResolveCoreType(CoreTypeSlot.Index);

    public INamedTypeSymbol? MemoryExtensionsType => ResolveCoreType(CoreTypeSlot.MemoryExtensions);

    public INamedTypeSymbol? StructLayoutAttributeType => ResolveCoreType(CoreTypeSlot.StructLayoutAttribute);

    public INamedTypeSymbol? FieldOffsetAttributeType => ResolveCoreType(CoreTypeSlot.FieldOffsetAttribute);

    public INamedTypeSymbol? InlineArrayStructAttributeType => ResolveCoreType(CoreTypeSlot.InlineArrayAttribute);

    public INamedTypeSymbol? MethodImplAttributeType => ResolveCoreType(CoreTypeSlot.MethodImplAttribute);

    public bool IsCudaType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, Arity: 0, ContainingType: null, Name: "Cuda" } named &&
        IsPackageNamespace(named.ContainingNamespace) &&
        IsNamedType(named, Volatile.Read(ref cachedCudaType) ?? CacheType(ref cachedCudaType, CudaType));

    public bool IsSpanType(ITypeSymbol? type, out bool readOnly)
    {
        readOnly = false;
        if (type is not INamedTypeSymbol { Arity: 1, SpecialType: SpecialType.None, ContainingType: null } named)
            return false;
        var name = named.Name;
        if (string.Equals(name, "Span", StringComparison.Ordinal))
        {
            return IsSystemNamespace(named.ContainingNamespace) &&
                IsNamedType(named, Volatile.Read(ref cachedSpanType) ?? CacheType(ref cachedSpanType, SpanType));
        }
        if (string.Equals(name, "ReadOnlySpan", StringComparison.Ordinal))
        {
            readOnly = IsSystemNamespace(named.ContainingNamespace) &&
                IsNamedType(
                    named,
                    Volatile.Read(ref cachedReadOnlySpanType) ?? CacheType(ref cachedReadOnlySpanType, ReadOnlySpanType));
            return readOnly;
        }
        return false;
    }

    public bool IsMemoryExtensionsType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, Arity: 0, ContainingType: null, Name: "MemoryExtensions" } named &&
        IsSystemNamespace(named.ContainingNamespace) &&
        IsNamedType(
            named,
            Volatile.Read(ref cachedMemoryExtensionsType) ?? CacheType(ref cachedMemoryExtensionsType, MemoryExtensionsType));

    public bool IsIndexType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, Arity: 0, ContainingType: null, Name: "Index" } named &&
        IsSystemNamespace(named.ContainingNamespace) &&
        IsNamedType(named, Volatile.Read(ref cachedIndexType) ?? CacheType(ref cachedIndexType, IndexType));

    public bool TryGetRuntimeMethod(IMethodSymbol method, out string name) =>
        runtimeMethods.TryGetValue(method, out name);

    public bool TryGetRefusedMethod(IMethodSymbol method, out CudaRefusedMethod refused) =>
        refusedMethods.TryGetValue(method, out refused);

    public bool TryGetRuntimeField(IFieldSymbol field, out string? code) =>
        runtimeFields.TryGetValue(field, out code);

    public AttributeData? GetAttribute(ISymbol symbol, string metadataName)
    {
        var attributes = symbol.GetAttributes();
        if (attributes.IsDefaultOrEmpty)
            return null;
        if (GetFunctionsLayoutAttributeShortName(metadataName) is { } functionsShortName)
            return FindFunctionsAttribute(attributes, functionsShortName);
        if (GetPackageAttributeInfo(metadataName) is { } packageAttribute)
            return FindPackageAttribute(attributes, packageAttribute.ShortName, packageAttribute.Slot);
        return metadataName switch
        {
            CudaEmissionPlan.MethodImplAttributeName =>
                FindCoreAttribute(attributes, "MethodImplAttribute", CoreTypeSlot.MethodImplAttribute),
            CudaEmissionPlan.InlineArrayStructAttributeName =>
                FindCoreAttribute(attributes, "InlineArrayAttribute", CoreTypeSlot.InlineArrayAttribute),
            CudaEmissionPlan.StructLayoutAttributeName =>
                FindCoreAttribute(attributes, "StructLayoutAttribute", CoreTypeSlot.StructLayoutAttribute),
            CudaEmissionPlan.FieldOffsetAttributeName =>
                FindCoreAttribute(attributes, "FieldOffsetAttribute", CoreTypeSlot.FieldOffsetAttribute),
            _ => CudaFunctionQualifiers.TryGetAttributeByFullName(symbol, metadataName)
        };
    }

    public bool IsAttributeType(ITypeSymbol? type, string metadataName)
    {
        if (type is not INamedTypeSymbol { Arity: 0, ContainingType: null } named)
            return false;
        if (GetPackageAttributeInfo(metadataName) is { } packageAttribute)
        {
            return string.Equals(named.Name, packageAttribute.ShortName, StringComparison.Ordinal) &&
                IsPackageNamespace(named.ContainingNamespace) &&
                IsNamedType(named, ResolvePackageType(packageAttribute.Slot));
        }
        return metadataName switch
        {
            "System.Runtime.InteropServices.StructLayoutAttribute" =>
                string.Equals(named.Name, "StructLayoutAttribute", StringComparison.Ordinal) &&
                IsSystemInteropServicesNamespace(named.ContainingNamespace) &&
                IsNamedType(named, StructLayoutAttributeType),
            "System.Runtime.InteropServices.FieldOffsetAttribute" =>
                string.Equals(named.Name, "FieldOffsetAttribute", StringComparison.Ordinal) &&
                IsSystemInteropServicesNamespace(named.ContainingNamespace) &&
                IsNamedType(named, FieldOffsetAttributeType),
            CudaEmissionPlan.InlineArrayStructAttributeName =>
                string.Equals(named.Name, "InlineArrayAttribute", StringComparison.Ordinal) &&
                IsSystemCompilerServicesNamespace(named.ContainingNamespace) &&
                IsNamedType(named, InlineArrayStructAttributeType),
            CudaEmissionPlan.MethodImplAttributeName =>
                string.Equals(named.Name, "MethodImplAttribute", StringComparison.Ordinal) &&
                IsSystemCompilerServicesNamespace(named.ContainingNamespace) &&
                IsNamedType(named, MethodImplAttributeType),
            CudaEmissionPlan.FunctionsAlignAttributeName =>
                string.Equals(named.Name, "CudaAlignAttribute", StringComparison.Ordinal) &&
                IsFunctionsNamespace(named.ContainingNamespace),
            CudaEmissionPlan.FunctionsNoUniqueAddressAttributeName =>
                string.Equals(named.Name, "CudaNoUniqueAddressAttribute", StringComparison.Ordinal) &&
                IsFunctionsNamespace(named.ContainingNamespace),
            CudaEmissionPlan.FunctionsTemplateArgumentAttributeName =>
                string.Equals(named.Name, "CudaTemplateArgumentAttribute", StringComparison.Ordinal) &&
                IsFunctionsNamespace(named.ContainingNamespace),
            CudaFunctionQualifiers.ClusterDimsAttributeName =>
                string.Equals(named.Name, "ClusterDimsAttribute", StringComparison.Ordinal) &&
                IsFunctionsNamespace(named.ContainingNamespace),
            CudaFunctionQualifiers.CutileHintAttributeName =>
                string.Equals(named.Name, "CutileHintAttribute", StringComparison.Ordinal) &&
                IsFunctionsNamespace(named.ContainingNamespace),
            "System.ObsoleteAttribute" =>
                string.Equals(named.Name, "ObsoleteAttribute", StringComparison.Ordinal) &&
                IsSystemNamespace(named.ContainingNamespace),
            "System.Diagnostics.CodeAnalysis.SuppressMessageAttribute" =>
                string.Equals(named.Name, "SuppressMessageAttribute", StringComparison.Ordinal) &&
                IsSystemDiagnosticsCodeAnalysisNamespace(named.ContainingNamespace),
            _ => false
        };
    }

    public AttributeData? GetStructLayoutAttribute(INamedTypeSymbol type) =>
        GetCoreAttribute(type, "StructLayoutAttribute", CoreTypeSlot.StructLayoutAttribute);

    public AttributeData? GetFieldOffsetAttribute(IFieldSymbol field) =>
        GetCoreAttribute(field, "FieldOffsetAttribute", CoreTypeSlot.FieldOffsetAttribute);

    public AttributeData? GetInlineArrayStructAttribute(INamedTypeSymbol type) =>
        GetCoreAttribute(type, "InlineArrayAttribute", CoreTypeSlot.InlineArrayAttribute);

    private AttributeData? GetCoreAttribute(ISymbol symbol, string shortName, CoreTypeSlot slot)
    {
        var attributes = symbol.GetAttributes();
        return attributes.IsDefaultOrEmpty
            ? null
            : FindCoreAttribute(attributes, shortName, slot);
    }

    private AttributeData? FindCoreAttribute(
        ImmutableArray<AttributeData> attributes,
        string shortName,
        CoreTypeSlot slot)
    {
        INamedTypeSymbol? expected = null;
        var resolved = false;
        foreach (var attribute in attributes)
        {
            if (attribute.AttributeClass is not { Arity: 0, ContainingType: null } attrClass ||
                !string.Equals(attrClass.Name, shortName, StringComparison.Ordinal) ||
                !IsCoreAttributeNamespace(attrClass.ContainingNamespace, slot))
            {
                continue;
            }
            if (!resolved)
            {
                expected = ResolveCoreType(slot);
                resolved = true;
            }
            if (IsNamedType(attrClass, expected))
                return attribute;
        }
        return null;
    }

    private AttributeData? FindPackageAttribute(
        ImmutableArray<AttributeData> attributes,
        string shortName,
        PackageTypeSlot slot)
    {
        INamedTypeSymbol? expected = null;
        var resolved = false;
        foreach (var attribute in attributes)
        {
            if (attribute.AttributeClass is not { Arity: 0, ContainingType: null } attrClass ||
                !string.Equals(attrClass.Name, shortName, StringComparison.Ordinal) ||
                !IsPackageNamespace(attrClass.ContainingNamespace))
            {
                continue;
            }
            if (!resolved)
            {
                expected = ResolvePackageType(slot);
                resolved = true;
            }
            if (IsNamedType(attrClass, expected))
                return attribute;
        }
        return null;
    }

    private static AttributeData? FindFunctionsAttribute(
        ImmutableArray<AttributeData> attributes,
        string shortName)
    {
        foreach (var attribute in attributes)
        {
            if (attribute.AttributeClass is { Arity: 0, ContainingType: null } attrClass &&
                string.Equals(attrClass.Name, shortName, StringComparison.Ordinal) &&
                IsFunctionsNamespace(attrClass.ContainingNamespace))
            {
                return attribute;
            }
        }
        return null;
    }

    private CoreContext EnsureCoreContext()
    {
        var existing = Volatile.Read(ref coreContext);
        if (existing is not null)
            return existing;

        var sourceAssembly = compilation.Assembly;
        var coreLib = compilation.GetSpecialType(SpecialType.System_Object).ContainingAssembly;
        var sourceHasSystem = HasNamespace(sourceAssembly.GlobalNamespace, "System");
        var sharedCore = coreLib is not null &&
            !sourceHasSystem &&
            !SymbolEqualityComparer.Default.Equals(coreLib, sourceAssembly)
            ? CoreLibCache.GetValue(coreLib, static assembly => new CoreSymbolStore(assembly))
            : null;
        var created = new CoreContext(coreLib, sourceHasSystem, sharedCore);
        return Interlocked.CompareExchange(ref coreContext, created, null) ?? created;
    }

    private PackageContext EnsurePackageContext()
    {
        var existing = Volatile.Read(ref packageContext);
        if (existing is not null)
            return existing;

        var sourceAssembly = compilation.Assembly;
        var sourceHasPackageTypes = HasDirectTypeMembers(sourceAssembly.GlobalNamespace, "Supprocom", "CSharp2CUDA");
        var packageAssembly = FindReferencedAssembly(compilation, PackageAssemblyName);
        if (packageAssembly is null && sourceHasPackageTypes)
        {
            packageAssembly = (sourceAssembly.GetTypeByMetadataName(CudaEmissionPlan.GlobalAttributeName) ??
                sourceAssembly.GetTypeByMetadataName(CudaTranspiler.TranspileAttributeName))?.ContainingAssembly;
        }
        packageAssembly ??= compilation.GetTypeByMetadataName(CudaEmissionPlan.GlobalAttributeName)?.ContainingAssembly;
        var sharedPackage = packageAssembly is not null &&
            !sourceHasPackageTypes &&
            !SymbolEqualityComparer.Default.Equals(packageAssembly, sourceAssembly)
            ? PackageCache.GetValue(packageAssembly, static assembly => new PackageSymbolStore(assembly))
            : null;
        var created = new PackageContext(packageAssembly, sourceHasPackageTypes, sharedPackage);
        return Interlocked.CompareExchange(ref packageContext, created, null) ?? created;
    }

    private CoreSymbolStore EnsureLocalCoreStore()
    {
        var existing = Volatile.Read(ref localCoreStore);
        if (existing is not null)
            return existing;
        var created = new CoreSymbolStore(assembly: null);
        return Interlocked.CompareExchange(ref localCoreStore, created, null) ?? created;
    }

    private PackageSymbolStore EnsureLocalPackageStore()
    {
        var existing = Volatile.Read(ref localPackageStore);
        if (existing is not null)
            return existing;
        var created = new PackageSymbolStore(assembly: null);
        return Interlocked.CompareExchange(ref localPackageStore, created, null) ?? created;
    }

    private IAssemblySymbol? GetMemoryAssembly()
    {
        var cached = Volatile.Read(ref cachedMemoryAssembly);
        if (cached is not null)
            return ReferenceEquals(cached, MissingMarker) ? null : (IAssemblySymbol)cached;

        var found = FindReferencedAssembly(compilation, MemoryAssemblyName);
        var published = Interlocked.CompareExchange(
            ref cachedMemoryAssembly,
            (object?)found ?? MissingMarker,
            null);
        if (published is not null)
            return ReferenceEquals(published, MissingMarker) ? null : (IAssemblySymbol)published;
        return found;
    }

    private INamedTypeSymbol? ResolveCoreType(CoreTypeSlot slot)
    {
        var context = EnsureCoreContext();
        if (!context.SourceHasSystem)
        {
            var specialType = GetSpecialTypeForCoreSlot(slot);
            if (specialType != SpecialType.None)
            {
                var special = compilation.GetSpecialType(specialType);
                if (special.TypeKind != TypeKind.Error)
                    return special;
            }
        }
        if (context.SharedCore is { } shared)
        {
            var sharedType = shared.GetType(slot);
            if (sharedType is not null)
                return sharedType;
        }
        return EnsureLocalCoreStore().GetType(slot, this, context);
    }

    private bool IsRuntimeBucketType(INamedTypeSymbol containingType, CoreTypeSlot slot)
    {
        var specialType = GetSpecialTypeForCoreSlot(slot);
        if (specialType != SpecialType.None && containingType.SpecialType == specialType)
        {
            var context = EnsureCoreContext();
            if (!context.SourceHasSystem)
                return true;
        }
        return IsNamedType(containingType, ResolveCoreType(slot));
    }

    private INamedTypeSymbol? ResolvePackageType(PackageTypeSlot slot)
    {
        var context = EnsurePackageContext();
        if (context.SharedPackage is { } shared)
        {
            var sharedType = shared.GetType(slot);
            if (sharedType is not null)
                return sharedType;
        }
        return EnsureLocalPackageStore().GetType(slot, this, context);
    }

    private INamedTypeSymbol? ResolveLocalCoreType(CoreTypeSlot slot, CoreContext context)
    {
        var metadataName = GetCoreTypeMetadataName(slot);
        INamedTypeSymbol? type = null;
        if (context.SourceHasSystem)
            type = compilation.Assembly.GetTypeByMetadataName(metadataName);
        if (context.SharedCore is null)
            type ??= context.CoreLib?.GetTypeByMetadataName(metadataName);
        if (slot is CoreTypeSlot.MemoryExtensions or CoreTypeSlot.Span or CoreTypeSlot.ReadOnlySpan)
            type ??= GetMemoryAssembly()?.GetTypeByMetadataName(metadataName);
        type ??= compilation.GetTypeByMetadataName(metadataName);
        return type;
    }

    private INamedTypeSymbol? ResolveLocalPackageType(PackageTypeSlot slot, PackageContext context)
    {
        var metadataName = GetPackageTypeMetadataName(slot);
        if (context.SourceHasPackageTypes)
        {
            var fromSource = compilation.Assembly.GetTypeByMetadataName(metadataName);
            if (fromSource is not null)
                return fromSource;
        }
        if (context.SharedPackage is null)
        {
            var fromPackage = context.PackageAssembly?.GetTypeByMetadataName(metadataName);
            if (fromPackage is not null)
                return fromPackage;
        }
        return compilation.GetTypeByMetadataName(metadataName);
    }

    private Dictionary<IMethodSymbol, string> MaterializeAllRuntimeMethods()
    {
        var result = new Dictionary<IMethodSymbol, string>(112, SymbolEqualityComparer.Default);
        for (var i = 0; i < RuntimeMethodBucketCount; i++)
        {
            var bucket = (RuntimeMethodBucket)i;
            var type = ResolveCoreType(GetCoreSlotForRuntimeMethodBucket(bucket));
            if (type is null)
                continue;
            foreach (var pair in BuildRuntimeMethodBucket(type, bucket))
                result[pair.Key] = pair.Value;
        }
        return result;
    }

    private Dictionary<IMethodSymbol, CudaRefusedMethod> MaterializeAllRefusedMethods()
    {
        var result = new Dictionary<IMethodSymbol, CudaRefusedMethod>(96, SymbolEqualityComparer.Default);
        for (var i = 0; i < RefusedMethodBucketCount; i++)
        {
            var bucket = (RefusedMethodBucket)i;
            var type = ResolveCoreType(GetCoreSlotForRefusedMethodBucket(bucket));
            if (type is null)
                continue;
            foreach (var pair in BuildRefusedMethodBucket(type, bucket))
                result[pair.Key] = pair.Value;
        }
        return result;
    }

    private Dictionary<IFieldSymbol, string?> MaterializeAllRuntimeFields()
    {
        var result = new Dictionary<IFieldSymbol, string?>(48, SymbolEqualityComparer.Default);
        for (var i = 0; i < RuntimeFieldBucketCount; i++)
        {
            var bucket = (RuntimeFieldBucket)i;
            var type = ResolveCoreType(GetCoreSlotForRuntimeFieldBucket(bucket));
            if (type is null)
                continue;
            foreach (var pair in BuildRuntimeFieldBucket(type, bucket))
                result[pair.Key] = pair.Value;
        }
        return result;
    }

    private static IAssemblySymbol? FindReferencedAssembly(CSharpCompilation compilation, string assemblyName)
    {
        var assemblyNameSpan = assemblyName.AsSpan();
        foreach (var reference in compilation.ExternalReferences)
        {
            if (reference is PortableExecutableReference { FilePath: { Length: > 0 } filePath } &&
                Path.GetFileNameWithoutExtension(filePath.AsSpan()).Equals(
                    assemblyNameSpan,
                    StringComparison.OrdinalIgnoreCase) &&
                compilation.GetAssemblyOrModuleSymbol(reference) is IAssemblySymbol matched &&
                string.Equals(matched.Identity.Name, assemblyName, StringComparison.Ordinal))
            {
                return matched;
            }
            if (reference is CompilationReference { Compilation.AssemblyName: { } refAssemblyName } &&
                string.Equals(refAssemblyName, assemblyName, StringComparison.Ordinal) &&
                compilation.GetAssemblyOrModuleSymbol(reference) is IAssemblySymbol compilationMatched &&
                string.Equals(compilationMatched.Identity.Name, assemblyName, StringComparison.Ordinal))
            {
                return compilationMatched;
            }
        }
        foreach (var assembly in compilation.SourceModule.ReferencedAssemblySymbols)
        {
            if (string.Equals(assembly.Identity.Name, assemblyName, StringComparison.Ordinal))
                return assembly;
        }
        return null;
    }

    private static bool HasNamespace(INamespaceSymbol parent, string name) =>
        FindNamespace(parent, name) is not null;

    private static bool HasDirectTypeMembers(INamespaceSymbol globalNamespace, string root, string child)
    {
        var rootNs = FindNamespace(globalNamespace, root);
        if (rootNs is null)
            return false;
        var childNs = FindNamespace(rootNs, child);
        return childNs is not null && !childNs.GetTypeMembers().IsDefaultOrEmpty;
    }

    private static INamespaceSymbol? FindNamespace(INamespaceSymbol parent, string name)
    {
        foreach (var member in parent.GetMembers(name))
        {
            if (member is INamespaceSymbol ns)
                return ns;
        }
        return null;
    }

    private static (PackageTypeSlot Slot, string ShortName)? GetPackageAttributeInfo(string metadataName) =>
        metadataName switch
        {
            CudaEmissionPlan.ExternalAttributeName => (PackageTypeSlot.ExternalAttribute, "CudaExternalAttribute"),
            CudaEmissionPlan.ExternalDeviceAttributeName => (PackageTypeSlot.ExternalDeviceAttribute, "CudaExternalDeviceAttribute"),
            CudaEmissionPlan.ConstantAttributeName => (PackageTypeSlot.ConstantAttribute, "CudaConstantAttribute"),
            CudaEmissionPlan.ParameterAttributeName => (PackageTypeSlot.ParameterAttribute, "CudaParameterAttribute"),
            CudaEmissionPlan.InlineHintAttributeName => (PackageTypeSlot.InlineHintAttribute, "CudaInlineHintAttribute"),
            CudaEmissionPlan.DeviceAttributeName => (PackageTypeSlot.DeviceAttribute, "CudaDeviceAttribute"),
            CudaEmissionPlan.GlobalAttributeName => (PackageTypeSlot.GlobalAttribute, "CudaGlobalAttribute"),
            CudaEmissionPlan.ReadOnlyAttributeName => (PackageTypeSlot.ReadOnlyAttribute, "CudaReadOnlyAttribute"),
            CudaEmissionPlan.RestrictAttributeName => (PackageTypeSlot.RestrictAttribute, "CudaRestrictAttribute"),
            CudaEmissionPlan.LaunchBoundsAttributeName => (PackageTypeSlot.LaunchBoundsAttribute, "CudaLaunchBoundsAttribute"),
            CudaEmissionPlan.MaxRegistersAttributeName => (PackageTypeSlot.MaxRegistersAttribute, "CudaMaxRegistersAttribute"),
            CudaEmissionPlan.DeviceMemoryAttributeName => (PackageTypeSlot.DeviceMemoryAttribute, "CudaDeviceMemoryAttribute"),
            CudaEmissionPlan.ManagedAttributeName => (PackageTypeSlot.ManagedAttribute, "CudaManagedAttribute"),
            CudaEmissionPlan.TileMemoryAttributeName => (PackageTypeSlot.TileMemoryAttribute, "CudaTileMemoryAttribute"),
            CudaEmissionPlan.NvPureAttributeName => (PackageTypeSlot.NvPureAttribute, "CudaNvPureAttribute"),
            CudaEmissionPlan.NvAbiAttributeName => (PackageTypeSlot.NvAbiAttribute, "CudaNvAbiAttribute"),
            CudaEmissionPlan.MmaThroughputAttributeName => (PackageTypeSlot.MmaThroughputAttribute, "CudaMmaThroughputAttribute"),
            CudaEmissionPlan.AsmAttributeName => (PackageTypeSlot.AsmAttribute, "CudaAsmAttribute"),
            CudaEmissionPlan.AsmOperandAttributeName => (PackageTypeSlot.AsmOperandAttribute, "CudaAsmOperandAttribute"),
            CudaTranspiler.TranspileAttributeName => (PackageTypeSlot.TranspileToCUDAAttribute, "TranspileToCUDAAttribute"),
            _ => null
        };

    private static RuntimeMethodBucket? GetRuntimeMethodBucketId(INamedTypeSymbol containingType) =>
        containingType.SpecialType switch
        {
            SpecialType.System_Double => RuntimeMethodBucket.Double,
            SpecialType.System_Single => RuntimeMethodBucket.Single,
            SpecialType.None => containingType.Name switch
            {
                "Math" when IsSystemNamespace(containingType.ContainingNamespace) => RuntimeMethodBucket.Math,
                "MathF" when IsSystemNamespace(containingType.ContainingNamespace) => RuntimeMethodBucket.MathF,
                "BitConverter" when IsSystemNamespace(containingType.ContainingNamespace) => RuntimeMethodBucket.BitConverter,
                "BitOperations" when IsSystemNumericsNamespace(containingType.ContainingNamespace) => RuntimeMethodBucket.BitOperations,
                "Double" when IsSystemNamespace(containingType.ContainingNamespace) => RuntimeMethodBucket.Double,
                "Single" when IsSystemNamespace(containingType.ContainingNamespace) => RuntimeMethodBucket.Single,
                _ => null
            },
            _ => null
        };

    private static string GetCoreTypeMetadataName(CoreTypeSlot slot) => slot switch
    {
        CoreTypeSlot.Span => "System.Span`1",
        CoreTypeSlot.ReadOnlySpan => "System.ReadOnlySpan`1",
        CoreTypeSlot.Index => "System.Index",
        CoreTypeSlot.MemoryExtensions => "System.MemoryExtensions",
        CoreTypeSlot.StructLayoutAttribute => "System.Runtime.InteropServices.StructLayoutAttribute",
        CoreTypeSlot.FieldOffsetAttribute => "System.Runtime.InteropServices.FieldOffsetAttribute",
        CoreTypeSlot.InlineArrayAttribute => CudaEmissionPlan.InlineArrayStructAttributeName,
        CoreTypeSlot.MethodImplAttribute => CudaEmissionPlan.MethodImplAttributeName,
        CoreTypeSlot.Math => "System.Math",
        CoreTypeSlot.MathF => "System.MathF",
        CoreTypeSlot.Double => "System.Double",
        CoreTypeSlot.Single => "System.Single",
        CoreTypeSlot.BitConverter => "System.BitConverter",
        CoreTypeSlot.BitOperations => "System.Numerics.BitOperations",
        CoreTypeSlot.SByte => "System.SByte",
        CoreTypeSlot.Byte => "System.Byte",
        CoreTypeSlot.Int16 => "System.Int16",
        CoreTypeSlot.UInt16 => "System.UInt16",
        CoreTypeSlot.Char => "System.Char",
        CoreTypeSlot.Int32 => "System.Int32",
        CoreTypeSlot.UInt32 => "System.UInt32",
        CoreTypeSlot.Int64 => "System.Int64",
        _ => "System.UInt64"
    };

    private static SpecialType GetSpecialTypeForCoreSlot(CoreTypeSlot slot) => slot switch
    {
        CoreTypeSlot.Double => SpecialType.System_Double,
        CoreTypeSlot.Single => SpecialType.System_Single,
        CoreTypeSlot.SByte => SpecialType.System_SByte,
        CoreTypeSlot.Byte => SpecialType.System_Byte,
        CoreTypeSlot.Int16 => SpecialType.System_Int16,
        CoreTypeSlot.UInt16 => SpecialType.System_UInt16,
        CoreTypeSlot.Char => SpecialType.System_Char,
        CoreTypeSlot.Int32 => SpecialType.System_Int32,
        CoreTypeSlot.UInt32 => SpecialType.System_UInt32,
        CoreTypeSlot.Int64 => SpecialType.System_Int64,
        CoreTypeSlot.UInt64 => SpecialType.System_UInt64,
        _ => SpecialType.None
    };

    private static string GetPackageTypeMetadataName(PackageTypeSlot slot) => slot switch
    {
        PackageTypeSlot.Cuda => "Supprocom.CSharp2CUDA.Cuda",
        PackageTypeSlot.ExternalAttribute => CudaEmissionPlan.ExternalAttributeName,
        PackageTypeSlot.ExternalDeviceAttribute => CudaEmissionPlan.ExternalDeviceAttributeName,
        PackageTypeSlot.ConstantAttribute => CudaEmissionPlan.ConstantAttributeName,
        PackageTypeSlot.ParameterAttribute => CudaEmissionPlan.ParameterAttributeName,
        PackageTypeSlot.InlineHintAttribute => CudaEmissionPlan.InlineHintAttributeName,
        PackageTypeSlot.DeviceAttribute => CudaEmissionPlan.DeviceAttributeName,
        PackageTypeSlot.GlobalAttribute => CudaEmissionPlan.GlobalAttributeName,
        PackageTypeSlot.ReadOnlyAttribute => CudaEmissionPlan.ReadOnlyAttributeName,
        PackageTypeSlot.RestrictAttribute => CudaEmissionPlan.RestrictAttributeName,
        PackageTypeSlot.LaunchBoundsAttribute => CudaEmissionPlan.LaunchBoundsAttributeName,
        PackageTypeSlot.MaxRegistersAttribute => CudaEmissionPlan.MaxRegistersAttributeName,
        PackageTypeSlot.DeviceMemoryAttribute => CudaEmissionPlan.DeviceMemoryAttributeName,
        PackageTypeSlot.ManagedAttribute => CudaEmissionPlan.ManagedAttributeName,
        PackageTypeSlot.TileMemoryAttribute => CudaEmissionPlan.TileMemoryAttributeName,
        PackageTypeSlot.NvPureAttribute => CudaEmissionPlan.NvPureAttributeName,
        PackageTypeSlot.NvAbiAttribute => CudaEmissionPlan.NvAbiAttributeName,
        PackageTypeSlot.MmaThroughputAttribute => CudaEmissionPlan.MmaThroughputAttributeName,
        PackageTypeSlot.AsmAttribute => CudaEmissionPlan.AsmAttributeName,
        PackageTypeSlot.AsmOperandAttribute => CudaEmissionPlan.AsmOperandAttributeName,
        _ => CudaTranspiler.TranspileAttributeName
    };

    private static bool TryMapRuntimeMethod(RuntimeMethodBucket bucket, IMethodSymbol method, out string name)
    {
        var parameters = method.Parameters;
        var mapped = bucket switch
        {
            RuntimeMethodBucket.Math => MapMathRuntimeMethod(method.Name, parameters),
            RuntimeMethodBucket.MathF => MapMathFRuntimeMethod(method.Name, parameters),
            RuntimeMethodBucket.Double => MapFloatPredicateMethod(method.Name, parameters, SpecialType.System_Double),
            RuntimeMethodBucket.Single => MapFloatPredicateMethod(method.Name, parameters, SpecialType.System_Single),
            RuntimeMethodBucket.BitConverter => MapBitConverterRuntimeMethod(method.Name, parameters),
            _ => MapBitOperationsRuntimeMethod(method.Name, parameters)
        };
        if (mapped is not null)
        {
            name = mapped;
            return true;
        }
        name = null!;
        return false;
    }

    private static string? MapMathRuntimeMethod(string methodName, ImmutableArray<IParameterSymbol> parameters)
    {
        if (parameters.Length == 1)
        {
            var p0 = parameters[0].Type.SpecialType;
            return methodName switch
            {
                "Abs" => MapMathAbs(p0),
                "Sign" => MapMathSign(p0),
                "Ceiling" when p0 == SpecialType.System_Double => "ceil",
                "Floor" when p0 == SpecialType.System_Double => "floor",
                "ILogB" when p0 == SpecialType.System_Double => "csharp2cuda_net_f64_ilogb",
                "Round" when p0 == SpecialType.System_Double => "nearbyint",
                "Sqrt" when p0 == SpecialType.System_Double => "sqrt",
                "Truncate" when p0 == SpecialType.System_Double => "trunc",
                _ => null
            };
        }
        if (parameters.Length == 2)
        {
            var p0 = parameters[0].Type.SpecialType;
            var p1 = parameters[1].Type.SpecialType;
            return methodName switch
            {
                "Min" when p0 == p1 => MapMathMin(p0),
                "Max" when p0 == p1 => MapMathMax(p0),
                "CopySign" when p0 == SpecialType.System_Double && p1 == SpecialType.System_Double => "copysign",
                "IEEERemainder" when p0 == SpecialType.System_Double && p1 == SpecialType.System_Double =>
                    "csharp2cuda_net_f64_ieee_remainder",
                "ScaleB" when p0 == SpecialType.System_Double && p1 == SpecialType.System_Int32 =>
                    "csharp2cuda_net_f64_scale_b",
                _ => null
            };
        }
        if (parameters.Length == 3)
        {
            var p0 = parameters[0].Type.SpecialType;
            var p1 = parameters[1].Type.SpecialType;
            var p2 = parameters[2].Type.SpecialType;
            if (p0 != p1 || p0 != p2)
                return null;
            return methodName switch
            {
                "Clamp" => MapMathClamp(p0),
                "FusedMultiplyAdd" when p0 == SpecialType.System_Double => "fma",
                _ => null
            };
        }
        return null;
    }

    private static string? MapMathFRuntimeMethod(string methodName, ImmutableArray<IParameterSymbol> parameters)
    {
        if (parameters.Length == 1)
        {
            if (parameters[0].Type.SpecialType != SpecialType.System_Single)
                return null;
            return methodName switch
            {
                "Abs" => "fabsf",
                "Ceiling" => "ceilf",
                "Floor" => "floorf",
                "ILogB" => "csharp2cuda_net_f32_ilogb",
                "Round" => "nearbyintf",
                "Sign" => "csharp2cuda_f32_sign",
                "Sqrt" => "sqrtf",
                "Truncate" => "truncf",
                _ => null
            };
        }
        if (parameters.Length == 2)
        {
            if (parameters[0].Type.SpecialType != SpecialType.System_Single)
                return null;
            var p1 = parameters[1].Type.SpecialType;
            return methodName switch
            {
                "CopySign" when p1 == SpecialType.System_Single => "copysignf",
                "IEEERemainder" when p1 == SpecialType.System_Single => "csharp2cuda_net_f32_ieee_remainder",
                "Max" when p1 == SpecialType.System_Single => "csharp2cuda_f32_maximum",
                "Min" when p1 == SpecialType.System_Single => "csharp2cuda_f32_minimum",
                "ScaleB" when p1 == SpecialType.System_Int32 => "csharp2cuda_net_f32_scale_b",
                _ => null
            };
        }
        if (parameters.Length == 3 &&
            string.Equals(methodName, "FusedMultiplyAdd", StringComparison.Ordinal) &&
            parameters[0].Type.SpecialType == SpecialType.System_Single &&
            parameters[1].Type.SpecialType == SpecialType.System_Single &&
            parameters[2].Type.SpecialType == SpecialType.System_Single)
        {
            return "fmaf";
        }
        return null;
    }

    private static string? MapFloatPredicateMethod(
        string methodName,
        ImmutableArray<IParameterSymbol> parameters,
        SpecialType specialType) =>
        parameters.Length == 1 && parameters[0].Type.SpecialType == specialType
            ? methodName switch
            {
                "IsFinite" => "isfinite",
                "IsInfinity" => "isinf",
                "IsNaN" => "isnan",
                _ => null
            }
            : null;

    private static string? MapBitConverterRuntimeMethod(string methodName, ImmutableArray<IParameterSymbol> parameters)
    {
        if (parameters.Length != 1)
            return null;
        var p0 = parameters[0].Type.SpecialType;
        return methodName switch
        {
            "DoubleToInt64Bits" when p0 == SpecialType.System_Double => "__double_as_longlong",
            "Int64BitsToDouble" when p0 == SpecialType.System_Int64 => "__longlong_as_double",
            "SingleToInt32Bits" when p0 == SpecialType.System_Single => "__float_as_int",
            "Int32BitsToSingle" when p0 == SpecialType.System_Int32 => "__int_as_float",
            "SingleToUInt32Bits" when p0 == SpecialType.System_Single => "__float_as_uint",
            "UInt32BitsToSingle" when p0 == SpecialType.System_UInt32 => "__uint_as_float",
            _ => null
        };
    }

    private static string? MapBitOperationsRuntimeMethod(string methodName, ImmutableArray<IParameterSymbol> parameters)
    {
        if (parameters.Length == 1)
        {
            var p0 = parameters[0].Type.SpecialType;
            return methodName switch
            {
                "LeadingZeroCount" => MapLeadingZeroCount(p0),
                "PopCount" => MapPopCount(p0),
                "TrailingZeroCount" => MapTrailingZeroCount(p0),
                "Log2" => MapLog2(p0),
                "IsPow2" => MapIsPow2(p0),
                "RoundUpToPowerOf2" => MapRoundUpToPowerOf2(p0),
                _ => null
            };
        }
        if (parameters.Length == 2 && parameters[1].Type.SpecialType == SpecialType.System_Int32)
        {
            var p0 = parameters[0].Type.SpecialType;
            return methodName switch
            {
                "RotateLeft" when p0 == SpecialType.System_UInt32 => "csharp2cuda_u32_rotate_left",
                "RotateLeft" when p0 == SpecialType.System_UInt64 => "csharp2cuda_u64_rotate_left",
                "RotateRight" when p0 == SpecialType.System_UInt32 => "csharp2cuda_u32_rotate_right",
                "RotateRight" when p0 == SpecialType.System_UInt64 => "csharp2cuda_u64_rotate_right",
                _ => null
            };
        }
        return null;
    }

    private static int GetExpectedRefusedMathParameterCount(string methodName) => methodName switch
    {
        "Atan2" or "Pow" => 2,
        "Acos" or "Acosh" or "Asin" or "Asinh" or "Atan" or "Atanh" or "Cbrt" or
        "Cos" or "Cosh" or "Exp" or "Log" or "Log10" or "Log2" or
        "Sin" or "Sinh" or "Tan" or "Tanh" => 1,
        _ => 0
    };

    private static bool IsRuntimeFieldNameForBucket(RuntimeFieldBucket bucket, string fieldName) => bucket switch
    {
        RuntimeFieldBucket.Math or RuntimeFieldBucket.MathF => fieldName is "E" or "PI" or "Tau",
        RuntimeFieldBucket.Double or RuntimeFieldBucket.Single => fieldName is
            "Epsilon" or "MaxValue" or "MinValue" or "NaN" or
            "NegativeInfinity" or "NegativeZero" or "PositiveInfinity",
        _ => fieldName is "MinValue" or "MaxValue"
    };

    private static RefusedMethodBucket? GetRefusedMethodBucketId(INamedTypeSymbol containingType) =>
        containingType.SpecialType switch
        {
            SpecialType.System_Double => RefusedMethodBucket.Double,
            SpecialType.System_Single => RefusedMethodBucket.Single,
            SpecialType.None => containingType.Name switch
            {
                "Math" when IsSystemNamespace(containingType.ContainingNamespace) => RefusedMethodBucket.Math,
                "MathF" when IsSystemNamespace(containingType.ContainingNamespace) => RefusedMethodBucket.MathF,
                "Double" when IsSystemNamespace(containingType.ContainingNamespace) => RefusedMethodBucket.Double,
                "Single" when IsSystemNamespace(containingType.ContainingNamespace) => RefusedMethodBucket.Single,
                _ => null
            },
            _ => null
        };

    private static RuntimeFieldBucket? GetRuntimeFieldBucketId(INamedTypeSymbol containingType) =>
        containingType.SpecialType switch
        {
            SpecialType.System_Double => RuntimeFieldBucket.Double,
            SpecialType.System_Single => RuntimeFieldBucket.Single,
            SpecialType.System_SByte => RuntimeFieldBucket.SByte,
            SpecialType.System_Byte => RuntimeFieldBucket.Byte,
            SpecialType.System_Int16 => RuntimeFieldBucket.Int16,
            SpecialType.System_UInt16 => RuntimeFieldBucket.UInt16,
            SpecialType.System_Char => RuntimeFieldBucket.Char,
            SpecialType.System_Int32 => RuntimeFieldBucket.Int32,
            SpecialType.System_UInt32 => RuntimeFieldBucket.UInt32,
            SpecialType.System_Int64 => RuntimeFieldBucket.Int64,
            SpecialType.System_UInt64 => RuntimeFieldBucket.UInt64,
            SpecialType.None => GetNamedRuntimeFieldBucketId(containingType),
            _ => null
        };

    private static RuntimeFieldBucket? GetNamedRuntimeFieldBucketId(INamedTypeSymbol containingType) =>
        IsSystemNamespace(containingType.ContainingNamespace)
            ? containingType.Name switch
            {
                "Math" => RuntimeFieldBucket.Math,
                "MathF" => RuntimeFieldBucket.MathF,
                "Double" => RuntimeFieldBucket.Double,
                "Single" => RuntimeFieldBucket.Single,
                "SByte" => RuntimeFieldBucket.SByte,
                "Byte" => RuntimeFieldBucket.Byte,
                "Int16" => RuntimeFieldBucket.Int16,
                "UInt16" => RuntimeFieldBucket.UInt16,
                "Char" => RuntimeFieldBucket.Char,
                "Int32" => RuntimeFieldBucket.Int32,
                "UInt32" => RuntimeFieldBucket.UInt32,
                "Int64" => RuntimeFieldBucket.Int64,
                "UInt64" => RuntimeFieldBucket.UInt64,
                _ => null
            }
            : null;

    private static CoreTypeSlot GetCoreSlotForRuntimeMethodBucket(RuntimeMethodBucket bucket) => bucket switch
    {
        RuntimeMethodBucket.Math => CoreTypeSlot.Math,
        RuntimeMethodBucket.MathF => CoreTypeSlot.MathF,
        RuntimeMethodBucket.Double => CoreTypeSlot.Double,
        RuntimeMethodBucket.Single => CoreTypeSlot.Single,
        RuntimeMethodBucket.BitConverter => CoreTypeSlot.BitConverter,
        _ => CoreTypeSlot.BitOperations
    };

    private static CoreTypeSlot GetCoreSlotForRefusedMethodBucket(RefusedMethodBucket bucket) => bucket switch
    {
        RefusedMethodBucket.Math => CoreTypeSlot.Math,
        RefusedMethodBucket.Double => CoreTypeSlot.Double,
        RefusedMethodBucket.MathF => CoreTypeSlot.MathF,
        _ => CoreTypeSlot.Single
    };

    private static CoreTypeSlot GetCoreSlotForRuntimeFieldBucket(RuntimeFieldBucket bucket) => bucket switch
    {
        RuntimeFieldBucket.Math => CoreTypeSlot.Math,
        RuntimeFieldBucket.MathF => CoreTypeSlot.MathF,
        RuntimeFieldBucket.Double => CoreTypeSlot.Double,
        RuntimeFieldBucket.Single => CoreTypeSlot.Single,
        RuntimeFieldBucket.SByte => CoreTypeSlot.SByte,
        RuntimeFieldBucket.Byte => CoreTypeSlot.Byte,
        RuntimeFieldBucket.Int16 => CoreTypeSlot.Int16,
        RuntimeFieldBucket.UInt16 => CoreTypeSlot.UInt16,
        RuntimeFieldBucket.Char => CoreTypeSlot.Char,
        RuntimeFieldBucket.Int32 => CoreTypeSlot.Int32,
        RuntimeFieldBucket.UInt32 => CoreTypeSlot.UInt32,
        RuntimeFieldBucket.Int64 => CoreTypeSlot.Int64,
        _ => CoreTypeSlot.UInt64
    };

    private static Dictionary<IMethodSymbol, string> BuildRuntimeMethodBucket(
        INamedTypeSymbol type,
        RuntimeMethodBucket bucket)
    {
        var map = new Dictionary<IMethodSymbol, string>(SymbolEqualityComparer.Default);
        switch (bucket)
        {
            case RuntimeMethodBucket.Math:
                RegisterMathMethods(map, type);
                break;
            case RuntimeMethodBucket.MathF:
                RegisterMathFMethods(map, type);
                break;
            case RuntimeMethodBucket.Double:
                RegisterFloatPredicates(map, type, SpecialType.System_Double);
                break;
            case RuntimeMethodBucket.Single:
                RegisterFloatPredicates(map, type, SpecialType.System_Single);
                break;
            case RuntimeMethodBucket.BitConverter:
                RegisterBitConverterMethods(map, type);
                break;
            case RuntimeMethodBucket.BitOperations:
                RegisterBitOperationsMethods(map, type);
                break;
        }
        return map;
    }

    // .NET has no C# source for these, and CUDA's functions of the same names can differ in the last digits.
    private static Dictionary<IMethodSymbol, CudaRefusedMethod> BuildRefusedMethodBucket(
        INamedTypeSymbol type,
        RefusedMethodBucket bucket)
    {
        var map = new Dictionary<IMethodSymbol, CudaRefusedMethod>(24, SymbolEqualityComparer.Default);
        var parameterType = bucket is RefusedMethodBucket.Math or RefusedMethodBucket.Double
            ? SpecialType.System_Double
            : SpecialType.System_Single;
        foreach (var entry in RefusedMathTable.Entries)
        {
            var refused = bucket switch
            {
                RefusedMethodBucket.Math => entry.MathRefused,
                RefusedMethodBucket.Double => entry.DoubleRefused,
                RefusedMethodBucket.MathF => entry.MathFRefused,
                _ => entry.SingleRefused
            };
            AddRefused(map, type, entry.Name, parameterType, entry.ParameterCount, refused);
        }
        return map;
    }

    private static Dictionary<IFieldSymbol, string?> BuildRuntimeFieldBucket(
        INamedTypeSymbol type,
        RuntimeFieldBucket bucket)
    {
        var fieldMap = new Dictionary<IFieldSymbol, string?>(SymbolEqualityComparer.Default);
        switch (bucket)
        {
            case RuntimeFieldBucket.Math:
            case RuntimeFieldBucket.MathF:
                AddRuntimeField(fieldMap, type, "E");
                AddRuntimeField(fieldMap, type, "PI");
                AddRuntimeField(fieldMap, type, "Tau");
                break;
            case RuntimeFieldBucket.Double:
            case RuntimeFieldBucket.Single:
                AddRuntimeField(fieldMap, type, "Epsilon");
                AddRuntimeField(fieldMap, type, "MaxValue");
                AddRuntimeField(fieldMap, type, "MinValue");
                AddRuntimeField(fieldMap, type, "NaN");
                AddRuntimeField(fieldMap, type, "NegativeInfinity");
                AddRuntimeField(fieldMap, type, "NegativeZero");
                AddRuntimeField(fieldMap, type, "PositiveInfinity");
                break;
            default:
                AddRuntimeField(fieldMap, type, "MinValue");
                AddRuntimeField(fieldMap, type, "MaxValue");
                break;
        }
        return fieldMap;
    }

    private static RefusedMathEntry[] CreateRefusedMathEntries()
    {
        (string Name, string Function, string[] Parameters)[] specs =
        [
            ("Acos", "acos", ["x"]), ("Acosh", "acosh", ["x"]), ("Asin", "asin", ["x"]), ("Asinh", "asinh", ["x"]),
            ("Atan", "atan", ["x"]), ("Atan2", "atan2", ["y", "x"]), ("Atanh", "atanh", ["x"]), ("Cbrt", "cbrt", ["x"]),
            ("Cos", "cos", ["x"]), ("Cosh", "cosh", ["x"]), ("Exp", "exp", ["x"]), ("Log", "log", ["x"]),
            ("Log10", "log10", ["x"]), ("Log2", "log2", ["x"]), ("Pow", "pow", ["x", "y"]), ("Sin", "sin", ["x"]),
            ("Sinh", "sinh", ["x"]), ("Tan", "tan", ["x"]), ("Tanh", "tanh", ["x"])
        ];
        var entries = new RefusedMathEntry[specs.Length];
        var index = 0;
        foreach (var (name, function, parameters) in specs)
        {
            var doubleAdvice = DeclareExternal("double", function, parameters);
            var floatAdvice = DeclareExternal("float", function + "f", parameters);
            entries[index++] = new RefusedMathEntry(
                name,
                parameters.Length,
                new CudaRefusedMethod($"Math.{name}", NoSource, doubleAdvice),
                new CudaRefusedMethod($"double.{name}", NoSource, doubleAdvice),
                new CudaRefusedMethod($"MathF.{name}", NoSource, floatAdvice),
                new CudaRefusedMethod($"float.{name}", NoSource, floatAdvice));
        }
        return entries;
    }

    private static string DeclareExternal(string type, string function, string[] parameterNames)
    {
        var formatted = new string[parameterNames.Length];
        var index = 0;
        foreach (var parameterName in parameterNames)
            formatted[index++] = $"{type} {parameterName}";
        var parameters = string.Join(", ", formatted);
        return $"To use CUDA's function, declare '{function}' with [CudaExternal] and call that, as in " +
            $"'[CudaExternal] static {type} {function}({parameters}) => throw new System.NotSupportedException();'";
    }

    private static void AddRefused(
        Dictionary<IMethodSymbol, CudaRefusedMethod> refusedMethods,
        INamedTypeSymbol type,
        string methodName,
        SpecialType parameterType,
        int parameterCount,
        CudaRefusedMethod refused)
    {
        var method = parameterCount == 1
            ? ResolveMethod(type, methodName, parameterType)
            : ResolveMethod(type, methodName, parameterType, parameterType);
        if (method is not null)
            refusedMethods[method.OriginalDefinition] = refused;
    }

    private static void RegisterMathMethods(Dictionary<IMethodSymbol, string> runtimeMethods, INamedTypeSymbol mathType)
    {
        RegisterSameTypeOverloads(runtimeMethods, mathType, "Abs", 1, MapMathAbs);
        RegisterSameTypeOverloads(runtimeMethods, mathType, "Sign", 1, MapMathSign);
        RegisterSameTypeOverloads(runtimeMethods, mathType, "Min", 2, MapMathMin);
        RegisterSameTypeOverloads(runtimeMethods, mathType, "Max", 2, MapMathMax);
        RegisterSameTypeOverloads(runtimeMethods, mathType, "Clamp", 3, MapMathClamp);
        AddRuntime(runtimeMethods, mathType, "Ceiling", "ceil", SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "CopySign", "copysign", SpecialType.System_Double, SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "Floor", "floor", SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "FusedMultiplyAdd", "fma", SpecialType.System_Double, SpecialType.System_Double, SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "IEEERemainder", "csharp2cuda_net_f64_ieee_remainder", SpecialType.System_Double, SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "ILogB", "csharp2cuda_net_f64_ilogb", SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "Round", "nearbyint", SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "ScaleB", "csharp2cuda_net_f64_scale_b", SpecialType.System_Double, SpecialType.System_Int32);
        AddRuntime(runtimeMethods, mathType, "Sqrt", "sqrt", SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "Truncate", "trunc", SpecialType.System_Double);
    }

    private static void RegisterMathFMethods(Dictionary<IMethodSymbol, string> runtimeMethods, INamedTypeSymbol mathFType)
    {
        AddRuntime(runtimeMethods, mathFType, "Abs", "fabsf", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Ceiling", "ceilf", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "CopySign", "copysignf", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Floor", "floorf", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "FusedMultiplyAdd", "fmaf", SpecialType.System_Single, SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "IEEERemainder", "csharp2cuda_net_f32_ieee_remainder", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "ILogB", "csharp2cuda_net_f32_ilogb", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Max", "csharp2cuda_f32_maximum", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Min", "csharp2cuda_f32_minimum", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Round", "nearbyintf", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "ScaleB", "csharp2cuda_net_f32_scale_b", SpecialType.System_Single, SpecialType.System_Int32);
        AddRuntime(runtimeMethods, mathFType, "Sign", "csharp2cuda_f32_sign", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Sqrt", "sqrtf", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Truncate", "truncf", SpecialType.System_Single);
    }

    private static void RegisterFloatPredicates(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol type,
        SpecialType specialType)
    {
        AddRuntime(runtimeMethods, type, "IsFinite", "isfinite", specialType);
        AddRuntime(runtimeMethods, type, "IsInfinity", "isinf", specialType);
        AddRuntime(runtimeMethods, type, "IsNaN", "isnan", specialType);
    }

    private static void RegisterBitConverterMethods(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol bitConverterType)
    {
        AddRuntime(runtimeMethods, bitConverterType, "DoubleToInt64Bits", "__double_as_longlong", SpecialType.System_Double);
        AddRuntime(runtimeMethods, bitConverterType, "Int64BitsToDouble", "__longlong_as_double", SpecialType.System_Int64);
        AddRuntime(runtimeMethods, bitConverterType, "SingleToInt32Bits", "__float_as_int", SpecialType.System_Single);
        AddRuntime(runtimeMethods, bitConverterType, "Int32BitsToSingle", "__int_as_float", SpecialType.System_Int32);
        AddRuntime(runtimeMethods, bitConverterType, "SingleToUInt32Bits", "__float_as_uint", SpecialType.System_Single);
        AddRuntime(runtimeMethods, bitConverterType, "UInt32BitsToSingle", "__uint_as_float", SpecialType.System_UInt32);
    }

    private static void RegisterBitOperationsMethods(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol bitOperationsType)
    {
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "LeadingZeroCount", 1, MapLeadingZeroCount);
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "PopCount", 1, MapPopCount);
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "TrailingZeroCount", 1, MapTrailingZeroCount);
        RegisterRotateOverloads(runtimeMethods, bitOperationsType, "RotateLeft", "csharp2cuda_u32_rotate_left", "csharp2cuda_u64_rotate_left");
        RegisterRotateOverloads(runtimeMethods, bitOperationsType, "RotateRight", "csharp2cuda_u32_rotate_right", "csharp2cuda_u64_rotate_right");
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "Log2", 1, MapLog2);
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "IsPow2", 1, MapIsPow2);
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "RoundUpToPowerOf2", 1, MapRoundUpToPowerOf2);
    }

    private static string? MapMathAbs(SpecialType type) => type switch
    {
        SpecialType.System_Double => "fabs",
        SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64 =>
            "csharp2cuda_integral_abs",
        _ => null
    };

    private static string? MapMathSign(SpecialType type) => type switch
    {
        SpecialType.System_Double => "csharp2cuda_f64_sign",
        SpecialType.System_Single => "csharp2cuda_f32_sign",
        SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64 =>
            "csharp2cuda_integral_sign",
        _ => null
    };

    private static string? MapMathMin(SpecialType type) => type switch
    {
        SpecialType.System_Double => "csharp2cuda_f64_minimum",
        SpecialType.System_SByte or SpecialType.System_Byte or
        SpecialType.System_Int16 or SpecialType.System_UInt16 or
        SpecialType.System_Int32 or SpecialType.System_UInt32 or
        SpecialType.System_Int64 or SpecialType.System_UInt64 =>
            "csharp2cuda_integral_minimum",
        _ => null
    };

    private static string? MapMathMax(SpecialType type) => type switch
    {
        SpecialType.System_Double => "csharp2cuda_f64_maximum",
        SpecialType.System_SByte or SpecialType.System_Byte or
        SpecialType.System_Int16 or SpecialType.System_UInt16 or
        SpecialType.System_Int32 or SpecialType.System_UInt32 or
        SpecialType.System_Int64 or SpecialType.System_UInt64 =>
            "csharp2cuda_integral_maximum",
        _ => null
    };

    private static string? MapMathClamp(SpecialType type) => type switch
    {
        SpecialType.System_Double => "csharp2cuda_f64_clamp",
        SpecialType.System_Single => "csharp2cuda_f32_clamp",
        SpecialType.System_SByte or SpecialType.System_Byte or
        SpecialType.System_Int16 or SpecialType.System_UInt16 or
        SpecialType.System_Int32 or SpecialType.System_UInt32 or
        SpecialType.System_Int64 or SpecialType.System_UInt64 =>
            "csharp2cuda_integral_clamp",
        _ => null
    };

    private static string? MapLeadingZeroCount(SpecialType type) => type switch
    {
        SpecialType.System_UInt32 => "__clz",
        SpecialType.System_UInt64 => "__clzll",
        _ => null
    };

    private static string? MapPopCount(SpecialType type) => type switch
    {
        SpecialType.System_UInt32 => "__popc",
        SpecialType.System_UInt64 => "__popcll",
        _ => null
    };

    private static string? MapTrailingZeroCount(SpecialType type) => type switch
    {
        SpecialType.System_UInt32 => "csharp2cuda_u32_trailing_zero_count",
        SpecialType.System_UInt64 => "csharp2cuda_u64_trailing_zero_count",
        _ => null
    };

    private static string? MapLog2(SpecialType type) => type switch
    {
        SpecialType.System_UInt32 => "csharp2cuda_u32_log2",
        SpecialType.System_UInt64 => "csharp2cuda_u64_log2",
        _ => null
    };

    private static string? MapIsPow2(SpecialType type) => type switch
    {
        SpecialType.System_Int32 or SpecialType.System_Int64 or
        SpecialType.System_UInt32 or SpecialType.System_UInt64 => "csharp2cuda_is_pow2",
        _ => null
    };

    private static string? MapRoundUpToPowerOf2(SpecialType type) => type switch
    {
        SpecialType.System_UInt32 => "csharp2cuda_u32_round_up_to_power_of_two",
        SpecialType.System_UInt64 => "csharp2cuda_u64_round_up_to_power_of_two",
        _ => null
    };

    private static void RegisterSameTypeOverloads(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol type,
        string name,
        int parameterCount,
        Func<SpecialType, string?> mapEmittedName)
    {
        var seenTypes = 0UL;
        foreach (var member in type.GetMembers(name))
        {
            if (member is not IMethodSymbol { IsStatic: true, Arity: 0 } method ||
                method.Parameters.Length != parameterCount)
            {
                continue;
            }
            var firstType = method.Parameters[0].Type.SpecialType;
            if (!AllParametersMatch(method, firstType))
                continue;
            var emittedName = mapEmittedName(firstType);
            if (emittedName is null)
                continue;
            var bit = 1UL << (int)firstType;
            if ((seenTypes & bit) != 0)
                throw CreateDuplicateOverloadException(type, name);
            seenTypes |= bit;
            runtimeMethods[method.OriginalDefinition] = emittedName;
        }
    }

    private static void RegisterRotateOverloads(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol type,
        string name,
        string u32EmittedName,
        string u64EmittedName)
    {
        var seenU32 = false;
        var seenU64 = false;
        foreach (var member in type.GetMembers(name))
        {
            if (member is not IMethodSymbol { IsStatic: true, Arity: 0 } method ||
                method.Parameters.Length != 2 ||
                method.Parameters[1].Type.SpecialType != SpecialType.System_Int32)
            {
                continue;
            }
            var firstType = method.Parameters[0].Type.SpecialType;
            if (firstType == SpecialType.System_UInt32)
            {
                if (seenU32)
                    throw CreateDuplicateOverloadException(type, name);
                seenU32 = true;
                runtimeMethods[method.OriginalDefinition] = u32EmittedName;
            }
            else if (firstType == SpecialType.System_UInt64)
            {
                if (seenU64)
                    throw CreateDuplicateOverloadException(type, name);
                seenU64 = true;
                runtimeMethods[method.OriginalDefinition] = u64EmittedName;
            }
        }
    }

    private static void AddRuntime(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol type,
        string methodName,
        string emittedName,
        SpecialType parameter0)
    {
        if (ResolveMethod(type, methodName, parameter0) is { } method)
            runtimeMethods[method.OriginalDefinition] = emittedName;
    }

    private static void AddRuntime(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol type,
        string methodName,
        string emittedName,
        SpecialType parameter0,
        SpecialType parameter1)
    {
        if (ResolveMethod(type, methodName, parameter0, parameter1) is { } method)
            runtimeMethods[method.OriginalDefinition] = emittedName;
    }

    private static void AddRuntime(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol type,
        string methodName,
        string emittedName,
        SpecialType parameter0,
        SpecialType parameter1,
        SpecialType parameter2)
    {
        if (ResolveMethod(type, methodName, parameter0, parameter1, parameter2) is { } method)
            runtimeMethods[method.OriginalDefinition] = emittedName;
    }

    private static void AddRuntimeField(
        Dictionary<IFieldSymbol, string?> runtimeFields,
        INamedTypeSymbol type,
        string fieldName)
    {
        IFieldSymbol? field = null;
        var matchCount = 0;
        foreach (var member in type.GetMembers(fieldName))
        {
            if (member is not IFieldSymbol { IsStatic: true } candidate)
                continue;
            matchCount++;
            if (matchCount > 1)
                throw new InvalidOperationException($"More than one static field '{fieldName}' found on '{type.ToDisplayString()}'.");
            field = candidate;
        }
        if (field is { HasConstantValue: true })
            runtimeFields[field.OriginalDefinition] = null;
    }

    private static IMethodSymbol? ResolveMethod(
        INamedTypeSymbol type,
        string name,
        SpecialType parameter0)
    {
        IMethodSymbol? match = null;
        var matchCount = 0;
        foreach (var member in type.GetMembers(name))
        {
            if (member is not IMethodSymbol { IsStatic: true, Arity: 0 } method ||
                method.Parameters.Length != 1 ||
                method.Parameters[0].Type.SpecialType != parameter0)
            {
                continue;
            }
            matchCount++;
            if (matchCount > 1)
                throw CreateDuplicateOverloadException(type, name);
            match = method;
        }
        return match;
    }

    private static IMethodSymbol? ResolveMethod(
        INamedTypeSymbol type,
        string name,
        SpecialType parameter0,
        SpecialType parameter1)
    {
        IMethodSymbol? match = null;
        var matchCount = 0;
        foreach (var member in type.GetMembers(name))
        {
            if (member is not IMethodSymbol { IsStatic: true, Arity: 0 } method ||
                method.Parameters.Length != 2 ||
                method.Parameters[0].Type.SpecialType != parameter0 ||
                method.Parameters[1].Type.SpecialType != parameter1)
            {
                continue;
            }
            matchCount++;
            if (matchCount > 1)
                throw CreateDuplicateOverloadException(type, name);
            match = method;
        }
        return match;
    }

    private static IMethodSymbol? ResolveMethod(
        INamedTypeSymbol type,
        string name,
        SpecialType parameter0,
        SpecialType parameter1,
        SpecialType parameter2)
    {
        IMethodSymbol? match = null;
        var matchCount = 0;
        foreach (var member in type.GetMembers(name))
        {
            if (member is not IMethodSymbol { IsStatic: true, Arity: 0 } method ||
                method.Parameters.Length != 3 ||
                method.Parameters[0].Type.SpecialType != parameter0 ||
                method.Parameters[1].Type.SpecialType != parameter1 ||
                method.Parameters[2].Type.SpecialType != parameter2)
            {
                continue;
            }
            matchCount++;
            if (matchCount > 1)
                throw CreateDuplicateOverloadException(type, name);
            match = method;
        }
        return match;
    }

    private static bool AllParametersMatch(IMethodSymbol method, SpecialType expectedType)
    {
        foreach (var parameter in method.Parameters)
        {
            if (parameter.Type.SpecialType != expectedType)
                return false;
        }
        return true;
    }

    private static InvalidOperationException CreateDuplicateOverloadException(INamedTypeSymbol type, string name) =>
        new($"More than one matching overload found for '{type.ToDisplayString()}.{name}'.");

    private static string? GetFunctionsLayoutAttributeShortName(string metadataName) => metadataName switch
    {
        CudaEmissionPlan.FunctionsAlignAttributeName => "CudaAlignAttribute",
        CudaEmissionPlan.FunctionsNoUniqueAddressAttributeName => "CudaNoUniqueAddressAttribute",
        CudaEmissionPlan.FunctionsTemplateArgumentAttributeName => "CudaTemplateArgumentAttribute",
        _ => null
    };

    private static INamedTypeSymbol? CacheType(ref INamedTypeSymbol? slot, INamedTypeSymbol? resolved)
    {
        if (resolved is not null)
            Volatile.Write(ref slot, resolved);
        return resolved;
    }

    private static bool IsNamedType(INamedTypeSymbol candidate, INamedTypeSymbol? expected)
    {
        if (expected is null)
            return false;
        var original = candidate.OriginalDefinition;
        return ReferenceEquals(original, expected) ||
            SymbolEqualityComparer.Default.Equals(original, expected);
    }

    private static bool IsCoreAttributeNamespace(INamespaceSymbol? ns, CoreTypeSlot slot) => slot switch
    {
        CoreTypeSlot.StructLayoutAttribute or CoreTypeSlot.FieldOffsetAttribute =>
            IsSystemInteropServicesNamespace(ns),
        CoreTypeSlot.InlineArrayAttribute or CoreTypeSlot.MethodImplAttribute =>
            IsSystemCompilerServicesNamespace(ns),
        _ => false
    };

    private static bool IsSystemNamespace(INamespaceSymbol? ns) =>
        ns is { Name: "System", ContainingNamespace.IsGlobalNamespace: true };

    private static bool IsSystemNumericsNamespace(INamespaceSymbol? ns) =>
        ns is { Name: "Numerics", ContainingNamespace: { Name: "System", ContainingNamespace.IsGlobalNamespace: true } };

    private static bool IsSystemInteropServicesNamespace(INamespaceSymbol? ns) =>
        ns is
        {
            Name: "InteropServices",
            ContainingNamespace:
            {
                Name: "Runtime",
                ContainingNamespace:
                {
                    Name: "System",
                    ContainingNamespace.IsGlobalNamespace: true
                }
            }
        };

    private static bool IsSystemCompilerServicesNamespace(INamespaceSymbol? ns) =>
        ns is
        {
            Name: "CompilerServices",
            ContainingNamespace:
            {
                Name: "Runtime",
                ContainingNamespace:
                {
                    Name: "System",
                    ContainingNamespace.IsGlobalNamespace: true
                }
            }
        };

    private static bool IsSystemDiagnosticsCodeAnalysisNamespace(INamespaceSymbol? ns) =>
        ns is
        {
            Name: "CodeAnalysis",
            ContainingNamespace:
            {
                Name: "Diagnostics",
                ContainingNamespace:
                {
                    Name: "System",
                    ContainingNamespace.IsGlobalNamespace: true
                }
            }
        };

    private static bool IsPackageNamespace(INamespaceSymbol? ns) =>
        ns is { Name: "CSharp2CUDA", ContainingNamespace: { Name: "Supprocom", ContainingNamespace.IsGlobalNamespace: true } };

    private static bool IsFunctionsNamespace(INamespaceSymbol? ns) =>
        ns is
        {
            Name: "Functions",
            ContainingNamespace:
            {
                Name: "CSharp2CUDA",
                ContainingNamespace:
                {
                    Name: "Supprocom",
                    ContainingNamespace.IsGlobalNamespace: true
                }
            }
        };

    private enum CoreTypeSlot
    {
        Span = 0,
        ReadOnlySpan = 1,
        Index = 2,
        MemoryExtensions = 3,
        StructLayoutAttribute = 4,
        FieldOffsetAttribute = 5,
        InlineArrayAttribute = 6,
        MethodImplAttribute = 7,
        Math = 8,
        MathF = 9,
        Double = 10,
        Single = 11,
        BitConverter = 12,
        BitOperations = 13,
        SByte = 14,
        Byte = 15,
        Int16 = 16,
        UInt16 = 17,
        Char = 18,
        Int32 = 19,
        UInt32 = 20,
        Int64 = 21,
        UInt64 = 22
    }

    private enum PackageTypeSlot
    {
        Cuda = 0,
        ExternalAttribute = 1,
        ExternalDeviceAttribute = 2,
        ConstantAttribute = 3,
        ParameterAttribute = 4,
        InlineHintAttribute = 5,
        DeviceAttribute = 6,
        GlobalAttribute = 7,
        ReadOnlyAttribute = 8,
        RestrictAttribute = 9,
        LaunchBoundsAttribute = 10,
        MaxRegistersAttribute = 11,
        DeviceMemoryAttribute = 12,
        ManagedAttribute = 13,
        TileMemoryAttribute = 14,
        NvPureAttribute = 15,
        NvAbiAttribute = 16,
        MmaThroughputAttribute = 17,
        AsmAttribute = 18,
        AsmOperandAttribute = 19,
        TranspileToCUDAAttribute = 20
    }

    private enum RuntimeMethodBucket
    {
        Math = 0,
        MathF = 1,
        Double = 2,
        Single = 3,
        BitConverter = 4,
        BitOperations = 5
    }

    private enum RefusedMethodBucket
    {
        Math = 0,
        Double = 1,
        MathF = 2,
        Single = 3
    }

    private enum RuntimeFieldBucket
    {
        Math = 0,
        MathF = 1,
        Double = 2,
        Single = 3,
        SByte = 4,
        Byte = 5,
        Int16 = 6,
        UInt16 = 7,
        Char = 8,
        Int32 = 9,
        UInt32 = 10,
        Int64 = 11,
        UInt64 = 12
    }

    private readonly record struct RefusedMathEntry(
        string Name,
        int ParameterCount,
        CudaRefusedMethod MathRefused,
        CudaRefusedMethod DoubleRefused,
        CudaRefusedMethod MathFRefused,
        CudaRefusedMethod SingleRefused);

    private static class RefusedMathTable
    {
        public static readonly RefusedMathEntry[] Entries = CreateRefusedMathEntries();
        private static readonly Dictionary<string, RefusedMathEntry> ByName = CreateByNameMap(Entries);

        public static bool TryGet(string name, RefusedMethodBucket bucket, out CudaRefusedMethod refused)
        {
            if (ByName.TryGetValue(name, out var entry))
            {
                refused = bucket switch
                {
                    RefusedMethodBucket.Math => entry.MathRefused,
                    RefusedMethodBucket.Double => entry.DoubleRefused,
                    RefusedMethodBucket.MathF => entry.MathFRefused,
                    _ => entry.SingleRefused
                };
                return true;
            }
            refused = null!;
            return false;
        }

        private static Dictionary<string, RefusedMathEntry> CreateByNameMap(RefusedMathEntry[] entries)
        {
            var map = new Dictionary<string, RefusedMathEntry>(entries.Length, StringComparer.Ordinal);
            foreach (var entry in entries)
                map[entry.Name] = entry;
            return map;
        }
    }

    private sealed class CoreContext(
        IAssemblySymbol? coreLib,
        bool sourceHasSystem,
        CoreSymbolStore? sharedCore)
    {
        public IAssemblySymbol? CoreLib { get; } = coreLib;

        public bool SourceHasSystem { get; } = sourceHasSystem;

        public CoreSymbolStore? SharedCore { get; } = sharedCore;
    }

    private sealed class PackageContext(
        IAssemblySymbol? packageAssembly,
        bool sourceHasPackageTypes,
        PackageSymbolStore? sharedPackage)
    {
        public IAssemblySymbol? PackageAssembly { get; } = packageAssembly;

        public bool SourceHasPackageTypes { get; } = sourceHasPackageTypes;

        public PackageSymbolStore? SharedPackage { get; } = sharedPackage;
    }

    private sealed class CoreSymbolStore(IAssemblySymbol? assembly)
    {
        private readonly object?[] types = new object?[CoreTypeSlotCount];

        public INamedTypeSymbol? GetType(CoreTypeSlot slot)
        {
            var index = (int)slot;
            var cached = Volatile.Read(ref types[index]);
            if (cached is not null)
                return ReferenceEquals(cached, MissingMarker) ? null : (INamedTypeSymbol)cached;

            var resolved = assembly?.GetTypeByMetadataName(GetCoreTypeMetadataName(slot));
            return PublishType(index, resolved);
        }

        public INamedTypeSymbol? GetType(CoreTypeSlot slot, CudaSymbolCatalog catalog, CoreContext context)
        {
            var index = (int)slot;
            var cached = Volatile.Read(ref types[index]);
            if (cached is not null)
                return ReferenceEquals(cached, MissingMarker) ? null : (INamedTypeSymbol)cached;

            var resolved = catalog.ResolveLocalCoreType(slot, context);
            return PublishType(index, resolved);
        }

        private INamedTypeSymbol? PublishType(int index, INamedTypeSymbol? resolved)
        {
            var published = Interlocked.CompareExchange(
                ref types[index],
                (object?)resolved ?? MissingMarker,
                null);
            if (published is not null)
                return ReferenceEquals(published, MissingMarker) ? null : (INamedTypeSymbol)published;
            return resolved;
        }
    }

    private sealed class PackageSymbolStore(IAssemblySymbol? assembly)
    {
        private readonly object?[] types = new object?[PackageTypeSlotCount];

        public INamedTypeSymbol? GetType(PackageTypeSlot slot)
        {
            var index = (int)slot;
            var cached = Volatile.Read(ref types[index]);
            if (cached is not null)
                return ReferenceEquals(cached, MissingMarker) ? null : (INamedTypeSymbol)cached;

            var resolved = assembly?.GetTypeByMetadataName(GetPackageTypeMetadataName(slot));
            return PublishType(index, resolved);
        }

        public INamedTypeSymbol? GetType(PackageTypeSlot slot, CudaSymbolCatalog catalog, PackageContext context)
        {
            var index = (int)slot;
            var cached = Volatile.Read(ref types[index]);
            if (cached is not null)
                return ReferenceEquals(cached, MissingMarker) ? null : (INamedTypeSymbol)cached;

            var resolved = catalog.ResolveLocalPackageType(slot, context);
            return PublishType(index, resolved);
        }

        private INamedTypeSymbol? PublishType(int index, INamedTypeSymbol? resolved)
        {
            var published = Interlocked.CompareExchange(
                ref types[index],
                (object?)resolved ?? MissingMarker,
                null);
            if (published is not null)
                return ReferenceEquals(published, MissingMarker) ? null : (INamedTypeSymbol)published;
            return resolved;
        }
    }

    private abstract class LazyCatalogDictionary<TKey, TValue> : IDictionary
        where TKey : notnull
    {
        protected abstract Dictionary<TKey, TValue> MaterializeAll();

        object? IDictionary.this[object key]
        {
            get => ((IDictionary)MaterializeAll())[key];
            set => throw new NotSupportedException();
        }

        bool IDictionary.IsFixedSize => true;

        bool IDictionary.IsReadOnly => true;

        ICollection IDictionary.Keys => ((IDictionary)MaterializeAll()).Keys;

        ICollection IDictionary.Values => ((IDictionary)MaterializeAll()).Values;

        int ICollection.Count => MaterializeAll().Count;

        bool ICollection.IsSynchronized => false;

        object ICollection.SyncRoot => ((ICollection)MaterializeAll()).SyncRoot;

        void IDictionary.Add(object key, object? value) => throw new NotSupportedException();

        void IDictionary.Clear() => throw new NotSupportedException();

        bool IDictionary.Contains(object key) => ((IDictionary)MaterializeAll()).Contains(key);

        void ICollection.CopyTo(Array array, int index) => ((ICollection)MaterializeAll()).CopyTo(array, index);

        IDictionaryEnumerator IDictionary.GetEnumerator() => ((IDictionary)MaterializeAll()).GetEnumerator();

        void IDictionary.Remove(object key) => throw new NotSupportedException();

        IEnumerator IEnumerable.GetEnumerator() => ((IEnumerable)MaterializeAll()).GetEnumerator();
    }

    private sealed class RuntimeMethodDictionary(CudaSymbolCatalog owner)
        : LazyCatalogDictionary<IMethodSymbol, string>
    {
        public bool TryGetValue(IMethodSymbol method, out string name)
        {
            if (method.IsStatic &&
                method.Arity == 0 &&
                method.MethodKind == MethodKind.Ordinary &&
                method.ContainingType is { Arity: 0, ContainingType: null } containingType &&
                GetRuntimeMethodBucketId(containingType) is { } bucketId &&
                TryMapRuntimeMethod(bucketId, method, out var mapped) &&
                owner.IsRuntimeBucketType(containingType, GetCoreSlotForRuntimeMethodBucket(bucketId)))
            {
                name = mapped;
                return true;
            }
            name = null!;
            return false;
        }

        protected override Dictionary<IMethodSymbol, string> MaterializeAll() =>
            owner.MaterializeAllRuntimeMethods();
    }

    private sealed class RefusedMethodDictionary(CudaSymbolCatalog owner)
        : LazyCatalogDictionary<IMethodSymbol, CudaRefusedMethod>
    {
        public bool TryGetValue(IMethodSymbol method, out CudaRefusedMethod refused)
        {
            if (method.IsStatic &&
                method.Arity == 0 &&
                method.MethodKind == MethodKind.Ordinary &&
                method.ContainingType is { Arity: 0, ContainingType: null } containingType &&
                GetRefusedMethodBucketId(containingType) is { } bucketId)
            {
                var expectedParamCount = GetExpectedRefusedMathParameterCount(method.Name);
                var parameters = method.Parameters;
                if (expectedParamCount > 0 && parameters.Length == expectedParamCount)
                {
                    var expectedType = bucketId is RefusedMethodBucket.Math or RefusedMethodBucket.Double
                        ? SpecialType.System_Double
                        : SpecialType.System_Single;
                    if (parameters[0].Type.SpecialType == expectedType &&
                        (expectedParamCount == 1 || parameters[1].Type.SpecialType == expectedType) &&
                        owner.IsRuntimeBucketType(containingType, GetCoreSlotForRefusedMethodBucket(bucketId)) &&
                        RefusedMathTable.TryGet(method.Name, bucketId, out refused))
                    {
                        return true;
                    }
                }
            }
            refused = null!;
            return false;
        }

        protected override Dictionary<IMethodSymbol, CudaRefusedMethod> MaterializeAll() =>
            owner.MaterializeAllRefusedMethods();
    }

    private sealed class RuntimeFieldDictionary(CudaSymbolCatalog owner)
        : LazyCatalogDictionary<IFieldSymbol, string?>
    {
        public bool TryGetValue(IFieldSymbol field, out string? code)
        {
            if (field.IsStatic &&
                field.HasConstantValue &&
                field.ContainingType is { Arity: 0, ContainingType: null } containingType &&
                GetRuntimeFieldBucketId(containingType) is { } bucketId &&
                IsRuntimeFieldNameForBucket(bucketId, field.Name) &&
                owner.IsRuntimeBucketType(containingType, GetCoreSlotForRuntimeFieldBucket(bucketId)))
            {
                code = null;
                return true;
            }
            code = null;
            return false;
        }

        protected override Dictionary<IFieldSymbol, string?> MaterializeAll() =>
            owner.MaterializeAllRuntimeFields();
    }
}
