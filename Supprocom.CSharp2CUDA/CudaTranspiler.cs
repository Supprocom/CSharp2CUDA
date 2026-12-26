using System.Collections.Immutable;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Text;

namespace Supprocom.CSharp2CUDA;

public static class CudaTranspiler
{
    private static readonly Lazy<ImmutableArray<MetadataReference>> DefaultReferences =
        new(CreateDefaultReferences, LazyThreadSafetyMode.ExecutionAndPublication);

    private const string TranspileAttributeName =
        "Supprocom.CSharp2CUDA.TranspileToCUDAAttribute";

    public static CudaTranspilationResult TranspileFile(
        string sourcePath,
        CudaFileCompilationOptions? compilationOptions = null,
        CudaTranspilationOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath);
        return TranspileFiles([sourcePath], compilationOptions, options);
    }

    public static CudaTranspilationResult TranspileFiles(
        IEnumerable<string> sourcePaths,
        CudaFileCompilationOptions? compilationOptions = null,
        CudaTranspilationOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(sourcePaths);
        compilationOptions ??= new CudaFileCompilationOptions();
        ValidateFileCompilationOptions(compilationOptions);

        var paths = ResolveSourcePaths(sourcePaths);
        var parseOptions = CreateParseOptions(compilationOptions);
        var syntaxTrees = paths.Select(path =>
        {
            using var stream = File.OpenRead(path);
            var text = SourceText.From(
                stream,
                encoding: null,
                checksumAlgorithm: SourceHashAlgorithm.Sha256);
            return CSharpSyntaxTree.ParseText(text, parseOptions, path);
        });

        return TranspileSyntaxTrees(syntaxTrees, compilationOptions, options);
    }

    public static CudaTranspilationResult TranspileSources(
        IEnumerable<CudaSourceText> sources,
        CudaFileCompilationOptions? compilationOptions = null,
        CudaTranspilationOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(sources);
        compilationOptions ??= new CudaFileCompilationOptions();
        ValidateFileCompilationOptions(compilationOptions);

        var pathComparer = OperatingSystem.IsWindows()
            ? StringComparer.OrdinalIgnoreCase
            : StringComparer.Ordinal;
        var uniquePaths = new HashSet<string>(pathComparer);
        var validated = new List<CudaSourceText>();
        foreach (var source in sources)
        {
            ArgumentNullException.ThrowIfNull(source, nameof(sources));
            ArgumentNullException.ThrowIfNull(source.Text, nameof(sources));
            ArgumentException.ThrowIfNullOrWhiteSpace(source.Path, nameof(sources));
            if (!string.Equals(Path.GetExtension(source.Path), ".cs", StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException(
                    $"Source path '{source.Path}' must identify a .cs file.",
                    nameof(sources));
            }
            if (!uniquePaths.Add(source.Path))
            {
                throw new ArgumentException(
                    $"Source path '{source.Path}' is specified more than once.",
                    nameof(sources));
            }
            validated.Add(source);
        }

        if (validated.Count == 0)
            throw new ArgumentException("At least one C# source is required.", nameof(sources));

        var parseOptions = CreateParseOptions(compilationOptions);
        var syntaxTrees = validated.Select(source => CSharpSyntaxTree.ParseText(
            SourceText.From(source.Text, Encoding.UTF8, SourceHashAlgorithm.Sha256),
            parseOptions,
            source.Path));
        return TranspileSyntaxTrees(syntaxTrees, compilationOptions, options);
    }

    private static CudaTranspilationResult TranspileSyntaxTrees(
        IEnumerable<SyntaxTree> syntaxTrees,
        CudaFileCompilationOptions compilationOptions,
        CudaTranspilationOptions? options)
    {
        var references = CreateReferences(compilationOptions);
        var compilation = CSharpCompilation.Create(
            compilationOptions.AssemblyName,
            syntaxTrees,
            references,
            new CSharpCompilationOptions(
                compilationOptions.OutputKind,
                optimizationLevel: compilationOptions.Optimize
                    ? OptimizationLevel.Release
                    : OptimizationLevel.Debug,
                checkOverflow: compilationOptions.CheckOverflow,
                allowUnsafe: compilationOptions.AllowUnsafe,
                nullableContextOptions: ParseNullableContext(compilationOptions.Nullable),
                mainTypeName: compilationOptions.MainTypeName));

        return Transpile(compilation, options);
    }

    private static List<string> ResolveSourcePaths(IEnumerable<string> sourcePaths)
    {
        var pathComparer = OperatingSystem.IsWindows()
            ? StringComparer.OrdinalIgnoreCase
            : StringComparer.Ordinal;
        var paths = new List<string>();
        var uniquePaths = new HashSet<string>(pathComparer);
        foreach (var sourcePath in sourcePaths)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath, nameof(sourcePaths));
            var path = Path.GetFullPath(sourcePath);
            if (!string.Equals(Path.GetExtension(path), ".cs", StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException(
                    $"Source path '{path}' must identify a .cs file.",
                    nameof(sourcePaths));
            }
            if (!uniquePaths.Add(path))
            {
                throw new ArgumentException(
                    $"Source path '{path}' is specified more than once.",
                    nameof(sourcePaths));
            }
            if (!File.Exists(path))
                throw new FileNotFoundException("The C# source file does not exist.", path);
            paths.Add(path);
        }

        if (paths.Count == 0)
            throw new ArgumentException("At least one C# source file is required.", nameof(sourcePaths));
        return paths;
    }

    private static CSharpParseOptions CreateParseOptions(CudaFileCompilationOptions compilationOptions)
    {
        if (!LanguageVersionFacts.TryParse(
                compilationOptions.LanguageVersion,
                out var languageVersion))
        {
            throw new ArgumentException(
                $"Language version '{compilationOptions.LanguageVersion}' is invalid.",
                nameof(compilationOptions));
        }
        return new CSharpParseOptions(
            languageVersion,
            preprocessorSymbols: compilationOptions.PreprocessorSymbols);
    }

    public static CudaTranspilationResult Transpile(
        CSharpCompilation compilation,
        CudaTranspilationOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(compilation);
        options ??= new CudaTranspilationOptions();
        ValidateOptions(options);

        var diagnostics = compilation.GetDiagnostics().ToBuilder();
        if (compilation.Options.CheckOverflow)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.CheckedOverflowCompilation,
                Location.None));
        }
        if (diagnostics.Any(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error))
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());

        var attribute = compilation.GetTypeByMetadataName(TranspileAttributeName);
        var markedMethods = MarkedMethods.CudaMarkedMethodTranspiler.FindMarkedMethods(
            compilation,
            attribute,
            validateInvalidTargets: true,
            diagnostics);
        if (TryHandleMarkedMethods(compilation, markedMethods, attribute, options, diagnostics) is { } markedResult)
            return markedResult;
        var selection = FindTranslationUnits(
            compilation,
            attribute,
            options.TranspileAttributedClassesOnly,
            diagnostics);
        if (selection.Units.Count == 0)
            return EmptyUnitsResult(options, diagnostics);
        return EmitClassUnits(compilation, selection, options, diagnostics);
    }

    private static CudaTranspilationResult EmptyUnitsResult(
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        if (diagnostics.Any(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error))
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());
        if (options.TranspileAttributedClassesOnly)
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());
        diagnostics.Add(Diagnostic.Create(CudaDiagnostics.MissingTranslationUnit, Location.None));
        return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());
    }

    private static CudaTranspilationResult EmitClassUnits(
        CSharpCompilation compilation,
        TranslationUnitSelection selection,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var plan = CudaEmissionPlan.Create(compilation, selection.Units, selection.Structures, options, diagnostics);
        if (diagnostics.Any(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error))
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());

        var emitter = new CudaModuleEmitter(plan, options);
        var emission = emitter.Emit();

        var completedDiagnostics = diagnostics.ToImmutable();
        var failed = completedDiagnostics.Any(static diagnostic =>
            diagnostic.Severity == DiagnosticSeverity.Error);
        return new CudaTranspilationResult(
            failed ? string.Empty : emission.Source,
            completedDiagnostics,
            selection.RequestedOutputPath,
            failed ? [] : emission.EntryPoints,
            failed ? [] : emission.SourceMap,
            failed ? CudaModuleManifest.Empty : emission.Manifest);
    }

    private static CudaTranspilationResult? TryHandleMarkedMethods(
        CSharpCompilation compilation,
        List<MethodDeclarationSyntax> markedMethods,
        INamedTypeSymbol? attribute,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        if (markedMethods.Count == 0)
            return null;
        if (HasAttributedClass(compilation, attribute))
        {
            foreach (ref readonly var markedMethod in CollectionsMarshal.AsSpan(markedMethods))
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.InvalidTranslationUnit,
                    markedMethod.Identifier.GetLocation(),
                    markedMethod.Identifier.ValueText));
            }
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());
        }
        if (diagnostics.Any(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error))
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());
        return MarkedMethods.CudaMarkedMethodTranspiler.Transpile(
            compilation,
            markedMethods,
            options,
            diagnostics);
    }

    private static bool HasAttributedClass(CSharpCompilation compilation, INamedTypeSymbol? attribute)
    {
        if (attribute is null)
            return false;
        foreach (var tree in compilation.SyntaxTrees)
        {
            var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
            foreach (var candidate in tree.GetRoot().DescendantNodes().OfType<ClassDeclarationSyntax>())
            {
                if (model.GetDeclaredSymbol(candidate) is ISymbol symbol &&
                    GetMarker(symbol, attribute) is not null)
                {
                    return true;
                }
            }
        }
        return false;
    }

    internal static bool HasAttributedTranslationUnit(CSharpCompilation compilation)
    {
        var attribute = compilation.GetTypeByMetadataName(TranspileAttributeName);
        if (attribute is null)
            return false;

        foreach (var tree in compilation.SyntaxTrees)
        {
            var root = tree.GetRoot();
            var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
            foreach (var candidate in root.DescendantNodes().OfType<TypeDeclarationSyntax>())
            {
                if (model.GetDeclaredSymbol(candidate) is ISymbol symbol &&
                    GetMarker(symbol, attribute) is not null)
                {
                    return true;
                }
            }
            foreach (var candidate in root.DescendantNodes().OfType<MethodDeclarationSyntax>())
            {
                if (model.GetDeclaredSymbol(candidate) is ISymbol symbol &&
                    GetMarker(symbol, attribute) is not null)
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static void ValidateOptions(CudaTranspilationOptions options)
    {
        if (options.NewLine is not "\n" and not "\r\n")
        {
            throw new ArgumentException(
                "NewLine must be either a line feed or a carriage return followed by a line feed.",
                nameof(options));
        }
        if (options.SourceRoot is not null &&
            (string.IsNullOrWhiteSpace(options.SourceRoot) ||
             !Path.IsPathFullyQualified(options.SourceRoot)))
        {
            throw new ArgumentException(
                "SourceRoot must be a fully qualified path when it is specified.",
                nameof(options));
        }
        if (options.Specializations is null)
        {
            throw new ArgumentException("Specializations must not be null.", nameof(options));
        }
        if (options.RuntimeParameters is null)
        {
            throw new ArgumentException("RuntimeParameters must not be null.", nameof(options));
        }
        if (options.EntryPointNames is null)
        {
            throw new ArgumentException("EntryPointNames must not be null.", nameof(options));
        }
        if (options.MaxInlineArrayLength <= 0)
        {
            throw new ArgumentException(
                "MaxInlineArrayLength must be greater than zero.",
                nameof(options));
        }
    }

    private static void ReportNonClassMember(
        MemberDeclarationSyntax member,
        SemanticModel model,
        INamedTypeSymbol? attribute,
        bool attributedClassesOnly,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var declaredSymbol = model.GetDeclaredSymbol(member);
        var nonClassMarker = declaredSymbol is null
            ? null
            : GetMarker(declaredSymbol, attribute);
        if (!attributedClassesOnly)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                member.GetLocation(),
                member.Kind().ToString()));
        }
        else if (nonClassMarker is not null)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidTranslationUnit,
                member.GetLocation(),
                declaredSymbol!.Name));
        }
    }

    private static TranslationUnitSelection FindTranslationUnits(
        CSharpCompilation compilation,
        INamedTypeSymbol? attribute,
        bool attributedClassesOnly,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var units = new List<ClassDeclarationSyntax>();
        var structures = new List<TypeDeclarationSyntax>();
        string? requestedOutputPath = null;

        foreach (var tree in compilation.SyntaxTrees)
        {
            var root = tree.GetRoot();
            var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
            if (attributedClassesOnly)
                ValidateNestedTranslationUnitMarkers(root, model, attribute, diagnostics);

            foreach (var member in EnumerateTopLevelMembers(root))
            {
                if (!attributedClassesOnly && TryGetStructDeclaration(member, out var structure))
                {
                    structures.Add(structure);
                    continue;
                }

                if (member is not ClassDeclarationSyntax candidate)
                {
                    ReportNonClassMember(member, model, attribute, attributedClassesOnly, diagnostics);
                    continue;
                }

                if (model.GetDeclaredSymbol(candidate) is not INamedTypeSymbol symbol)
                    continue;
                if (!attributedClassesOnly)
                {
                    units.Add(candidate);
                    continue;
                }

                var marker = GetMarker(symbol, attribute);
                if (marker is null)
                    continue;
                units.Add(candidate);
                ValidateRequestedOutputPath(
                    marker,
                    candidate,
                    diagnostics,
                    ref requestedOutputPath);
            }
        }

        return new TranslationUnitSelection(units, structures, requestedOutputPath);
    }

    private static bool TryGetStructDeclaration(
        MemberDeclarationSyntax member,
        out TypeDeclarationSyntax structure)
    {
        if (member is TypeDeclarationSyntax
            {
                RawKind: (int)SyntaxKind.StructDeclaration or (int)SyntaxKind.RecordStructDeclaration
            } declaration)
        {
            structure = declaration;
            return true;
        }
        structure = null!;
        return false;
    }

    private static void ValidateNestedTranslationUnitMarkers(
        SyntaxNode root,
        SemanticModel model,
        INamedTypeSymbol? attribute,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        foreach (var candidate in root.DescendantNodes().OfType<ClassDeclarationSyntax>()
                     .Where(candidate => candidate.Ancestors()
                         .OfType<TypeDeclarationSyntax>()
                         .Any()))
        {
            if (model.GetDeclaredSymbol(candidate) is not INamedTypeSymbol nestedSymbol)
                continue;
            if (GetMarker(nestedSymbol, attribute) is null)
                continue;

            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidTranslationUnit,
                candidate.Identifier.GetLocation(),
                candidate.Identifier.ValueText));
        }
    }

    private static AttributeData? GetMarker(ISymbol symbol, INamedTypeSymbol? attribute) =>
        attribute is null
            ? null
            : symbol.GetAttributes().FirstOrDefault(item =>
                SymbolEqualityComparer.Default.Equals(item.AttributeClass, attribute));

    private static IEnumerable<MemberDeclarationSyntax> EnumerateTopLevelMembers(
        SyntaxNode root)
    {
        if (root is not CompilationUnitSyntax compilationUnit)
            yield break;

        foreach (var member in EnumerateMembers(compilationUnit.Members))
            yield return member;
    }

    private static IEnumerable<MemberDeclarationSyntax> EnumerateMembers(
        SyntaxList<MemberDeclarationSyntax> members)
    {
        foreach (var member in members)
        {
            if (member is BaseNamespaceDeclarationSyntax namespaceDeclaration)
            {
                foreach (var nested in EnumerateMembers(namespaceDeclaration.Members))
                    yield return nested;
            }
            else
            {
                yield return member;
            }
        }
    }

    private static void ValidateRequestedOutputPath(
        AttributeData marker,
        ClassDeclarationSyntax candidate,
        ImmutableArray<Diagnostic>.Builder diagnostics,
        ref string? requestedOutputPath)
    {
        if (marker.ConstructorArguments.Length == 0)
            return;

        var argument = marker.ConstructorArguments[0];
        var path = argument.Value as string;
        var location = marker.ApplicationSyntaxReference?.GetSyntax().GetLocation() ??
            candidate.Identifier.GetLocation();
        if (argument.IsNull)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidOutputPath,
                location,
                "null"));
            return;
        }
        if (string.IsNullOrEmpty(path))
            return;
        if (!CudaOutputPath.TryNormalize(path, out var normalizedPath))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidOutputPath,
                location,
                path));
            return;
        }

        if (requestedOutputPath is null)
        {
            requestedOutputPath = normalizedPath;
        }
        else if (!StringComparer.OrdinalIgnoreCase.Equals(
            requestedOutputPath,
            normalizedPath))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ConflictingOutputPaths,
                location,
                normalizedPath,
                requestedOutputPath));
        }
    }

    private static void ValidateFileCompilationOptions(CudaFileCompilationOptions options)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(options.AssemblyName, nameof(options));
        ArgumentException.ThrowIfNullOrWhiteSpace(options.LanguageVersion, nameof(options));
        ArgumentException.ThrowIfNullOrWhiteSpace(options.Nullable, nameof(options));
        if (options.MainTypeName is not null)
            ArgumentException.ThrowIfNullOrWhiteSpace(options.MainTypeName, nameof(options));
        ArgumentNullException.ThrowIfNull(options.MetadataReferencePaths, nameof(options));
        ArgumentNullException.ThrowIfNull(options.PreprocessorSymbols, nameof(options));
        if (!Enum.IsDefined(options.OutputKind))
        {
            throw new ArgumentException(
                $"Output kind '{options.OutputKind}' is invalid.",
                nameof(options));
        }
    }

    private static NullableContextOptions ParseNullableContext(string value) =>
        value.Trim().ToUpperInvariant() switch
        {
            "DISABLE" => NullableContextOptions.Disable,
            "ENABLE" => NullableContextOptions.Enable,
            "WARNINGS" => NullableContextOptions.Warnings,
            "ANNOTATIONS" => NullableContextOptions.Annotations,
            _ => throw new ArgumentException(
                $"Nullable context '{value}' is invalid.",
                nameof(value))
        };

    private static ImmutableArray<MetadataReference> CreateReferences(
        CudaFileCompilationOptions options)
    {
        var comparer = OperatingSystem.IsWindows()
            ? StringComparer.OrdinalIgnoreCase
            : StringComparer.Ordinal;
        var references = new Dictionary<string, MetadataReference>(comparer);
        if (options.UseDefaultReferences)
        {
            foreach (var reference in DefaultReferences.Value)
            {
                if (reference.Display is not null)
                    references[reference.Display] = reference;
            }
        }

        var productPath = typeof(TranspileToCUDAAttribute).Assembly.Location;
        var productFileName = Path.GetFileName(productPath);
        foreach (var referencePath in options.MetadataReferencePaths)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(referencePath, nameof(options));
            var path = Path.GetFullPath(referencePath);
            if (!File.Exists(path))
                throw new FileNotFoundException("The metadata reference does not exist.", path);
            if (string.Equals(
                    Path.GetFileName(path),
                    productFileName,
                    StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            references[path] = MetadataReference.CreateFromFile(path);
        }

        references[productPath] = MetadataReference.CreateFromFile(productPath);
        return references.Values.ToImmutableArray();
    }

    private static ImmutableArray<MetadataReference> CreateDefaultReferences()
    {
        var references = new Dictionary<string, MetadataReference>(StringComparer.OrdinalIgnoreCase);
        var runtimeDirectory = Path.GetDirectoryName(typeof(object).Assembly.Location)!;
        if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
            {
                if (string.Equals(
                        Path.GetDirectoryName(path),
                        runtimeDirectory,
                        OperatingSystem.IsWindows()
                            ? StringComparison.OrdinalIgnoreCase
                            : StringComparison.Ordinal))
                {
                    references[path] = MetadataReference.CreateFromFile(path);
                }
            }
        }

        var assemblyPath = typeof(TranspileToCUDAAttribute).Assembly.Location;
        references[assemblyPath] = MetadataReference.CreateFromFile(assemblyPath);
        return references.Values.ToImmutableArray();
    }

    private sealed record TranslationUnitSelection(
        List<ClassDeclarationSyntax> Units,
        List<TypeDeclarationSyntax> Structures,
        string? RequestedOutputPath);
}
