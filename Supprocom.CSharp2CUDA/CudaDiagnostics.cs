using System.Collections.Immutable;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA;

internal static class CudaDiagnostics
{
    private const string Category = "Supprocom.CSharp2CUDA";

    public static readonly DiagnosticDescriptor MissingTranslationUnit = new(
        "CS2CUDA001",
        "Translation unit is missing",
        "The selected source does not contain a top-level class",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidTranslationUnit = new(
        "CS2CUDA002",
        "Translation unit is invalid",
        "Translation unit '{0}' must be a static class without type parameters",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UnsupportedMember = new(
        "CS2CUDA003",
        "Member is not supported",
        "Translation unit member '{0}' does not have a CUDA translation",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor MissingFunctionKind = new(
        "CS2CUDA004",
        "CUDA function kind is missing",
        "Method '{0}' must have CudaDeviceAttribute or CudaGlobalAttribute",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UnsupportedSyntax = new(
        "CS2CUDA005",
        "Syntax is not supported",
        "C# syntax '{0}' does not have a CUDA translation",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UnsupportedCall = new(
        "CS2CUDA006",
        "Method call is not supported",
        "Method call '{0}' does not have a CUDA translation",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UnsupportedType = new(
        "CS2CUDA007",
        "Type is not supported",
        "Type '{0}' does not have a CUDA translation",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor ConflictingFunctionKinds = new(
        "CS2CUDA008",
        "CUDA function kind is not unique",
        "Method '{0}' cannot have both CudaDeviceAttribute and CudaGlobalAttribute",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidReadOnlyParameter = new(
        "CS2CUDA009",
        "Read-only parameter is invalid",
        "Parameter '{0}' can use CudaReadOnlyAttribute only with a pointer type",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidIdentifier = new(
        "CS2CUDA010",
        "CUDA identifier is invalid",
        "CUDA identifier '{0}' is not valid",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor DeclarationCollision = new(
        "CS2CUDA011",
        "CUDA declaration is not unique",
        "CUDA declaration '{0}' conflicts with another declaration",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor CheckedOverflowCompilation = new(
        "CS2CUDA012",
        "Checked integer overflow is not supported",
        "The compilation option for checked integer overflow does not have a CUDA translation",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidStorage = new(
        "CS2CUDA013",
        "CUDA storage declaration is invalid",
        "CUDA storage declaration '{0}' is invalid",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidStorageType = new(
        "CS2CUDA014",
        "CUDA storage element type is invalid",
        "Type '{0}' is not valid for CUDA storage '{1}'",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidAlignment = new(
        "CS2CUDA015",
        "CUDA storage alignment is invalid",
        "Alignment '{0}' is not valid for CUDA storage '{1}'",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidConstantInitializer = new(
        "CS2CUDA016",
        "CUDA constant initializer is invalid",
        "CUDA constant array '{0}' requires a nonempty compile-time initializer",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidWarpMask = new(
        "CS2CUDA017",
        "CUDA warp mask is invalid",
        "CUDA warp mask must be a nonzero compile-time uint value",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidWarpWidth = new(
        "CS2CUDA018",
        "CUDA warp width is invalid",
        "CUDA warp width must be a compile-time power of two from 1 through 32",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidAtomicType = new(
        "CS2CUDA019",
        "CUDA atomic type is invalid",
        "Type '{0}' is not valid for CUDA atomic operation '{1}'",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor ConstantWrite = new(
        "CS2CUDA020",
        "CUDA constant storage is read-only",
        "CUDA constant array '{0}' is read-only",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidOutputPath = new(
        "CS2CUDA021",
        "CUDA output path is invalid",
        "CUDA output path '{0}' must be a relative .cu file path below the assembly output directory",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor ConflictingOutputPaths = new(
        "CS2CUDA022",
        "CUDA output path is not unique",
        "CUDA output path '{0}' conflicts with output path '{1}'",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor BuildFailure = new(
        "CS2CUDA023",
        "CUDA build transpilation failed",
        "CUDA build transpilation failed: {0}",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidInlineArray = new(
        "CS2CUDA024",
        "CUDA inline array is invalid",
        "Field '{0}' must use a pointer to a supported primitive or emitted structure and a positive inline-array length",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UnsupportedReachableMethod = new(
        "CS2CUDA025",
        "Reachable method is not supported",
        "Method '{0}' is not GPU-portable. Call path: {1}. Reason: {2}.",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor MissingReachableBody = new(
        "CS2CUDA026",
        "Reachable method body is missing",
        "Method '{0}' has no source body or supported mapping. Call path: {1}.",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor RecursiveCall = new(
        "CS2CUDA027",
        "Recursive CUDA call is not supported",
        "Recursive CUDA call path '{0}' is not supported",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidKernelParameter = new(
        "CS2CUDA028",
        "Kernel parameter cannot use the CUDA launch ABI",
        "Kernel parameter '{0}' has type '{1}', which cannot use the CUDA launch ABI",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidGenericConstruction = new(
        "CS2CUDA029",
        "Generic construction is not supported",
        "Generic symbol '{0}' must be a closed construction with supported unmanaged type arguments",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor ManagedAllocation = new(
        "CS2CUDA030",
        "Managed allocation is not supported",
        "Reachable operation '{0}' requires managed allocation or object storage",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor ViewEscape = new(
        "CS2CUDA031",
        "CUDA view access is invalid",
        "Read-only CUDA view '{0}' cannot flow to writable storage",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor ReadOnlyArgument = new(
        "CS2CUDA031",
        "CUDA view access is invalid",
        "Read-only pointer '{0}' is passed to parameter '{1}', which is not [CudaReadOnly]; put [CudaReadOnly] on that parameter",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidStructureLayout = new(
        "CS2CUDA032",
        "Structure layout cannot be preserved",
        "Structure '{0}' cannot preserve its declared CUDA ABI layout: {1}",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor LocalStorageEscape = new(
        "CS2CUDA033",
        "Fixed local storage escapes",
        "Fixed local storage '{0}' cannot escape its declaring CUDA function; keep every alias local and pass it only to nonescaping source helpers",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor ClosureEscape = new(
        "CS2CUDA034",
        "Closure cannot be lowered",
        "Anonymous function or local function '{0}' escapes its statically known invocation and would require a managed delegate or closure",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidReferenceEscape = new(
        "CS2CUDA035",
        "Reference lifetime cannot be preserved",
        "Reference '{0}' cannot be emitted because its source is read-only or has a shorter CUDA lifetime",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidPortableAbiType = new(
        "CS2CUDA036",
        "Device-internal type cannot cross the CUDA ABI",
        "Type '{0}' is device-internal in CSharp2CUDA 0.3.1 and cannot be used at a global or external CUDA boundary",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UnsupportedPattern = new(
        "CS2CUDA037",
        "Pattern is outside the portable subset",
        "Pattern '{0}' is not portable; use constants, relational/logical patterns, discard, or var bindings",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UnsupportedOperator = new(
        "CS2CUDA038",
        "User-defined operator cannot be lowered",
        "Operator or conversion '{0}' does not have a reachable portable source body",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UnsupportedRangeOperation = new(
        "CS2CUDA039",
        "Range or Span operation cannot be lowered",
        "Range or Span operation '{0}' cannot preserve the required bounds, overlap, or mutability semantics",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor FixedLocalStorageLimit = new(
        "CS2CUDA040",
        "Fixed local storage is too large",
        "Fixed local storage '{0}' has {1} elements; the portable limit is {2} elements per declaration",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidInlineArrayElement = new(
        "CS2CUDA041",
        "Inline array element type is not supported",
        "Inline array '{0}' has element type '{1}', which is not a supported primitive, enumeration, or emitted structure",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidInlineArrayLength = new(
        "CS2CUDA042",
        "Inline array length is not positive",
        "Inline array '{0}' has length {1}; the length must be greater than zero",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InlineArrayLengthLimit = new(
        "CS2CUDA043",
        "Inline array is too long",
        "Inline array '{0}' has {1} elements; the configured limit is {2} elements (MaxInlineArrayLength)",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidInlineArrayLayout = new(
        "CS2CUDA044",
        "Inline array layout is not supported",
        "Inline array structure '{0}' uses {1} layout; only sequential layout is supported",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InlineArraySpanConversion = new(
        "CS2CUDA045",
        "Inline array to span conversion is not supported",
        "Inline array expression '{0}' cannot be converted to Span or ReadOnlySpan; this conversion is not supported",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor ExternalDeclarationMismatch = new(
        "CS2CUDA046",
        "External declaration does not match its definition",
        "External declaration '{0}' does not match its definition",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor MissingExternalDefinition = new(
        "CS2CUDA047",
        "External has no definition in the module set",
        "External '{0}' has no definition in this module set",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor BakedParameterWithoutValue = new(
        "CS2CUDA048",
        "Baked parameter has no value",
        "Baked parameter '{0}' has no value",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidSpecialization = new(
        "CS2CUDA049",
        "Specialization does not match a parameter",
        "Specialization '{0}' does not match a parameter: {1}",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor RuntimeParameterInShape = new(
        "CS2CUDA050",
        "Runtime parameter used as a compile-time constant",
        "Runtime parameter '{0}' is used where a compile-time constant is required; bake it",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UnreadEntireProjectValue = new(
        "CS2CUDA051",
        "TranspileToCUDA is not a boolean",
        "TranspileToCUDA is '{0}', which is not a boolean. It is read as false: only classes with [TranspileToCUDA] are translated.",
        Category,
        DiagnosticSeverity.Warning,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor LoopNotProvenIndependent = new(
        "CS2CUDA052",
        "Loop is not proven independent",
        "The loop over '{0}' runs in order, because {1}. Give each step its own place, or add [CudaLoop(\"{0}\", CudaLoopOrder.Any)] when the steps do not conflict. To keep the order without this finding, use CudaLoopOrder.AsWritten.",
        Category,
        DiagnosticSeverity.Info,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor LoopCarriedDependency = new(
        "CS2CUDA053",
        "Loop step depends on an earlier step",
        "The loop over '{0}' runs in order, because '{1}' needs its value from the step before (line {2}). It can become threads if each step calculates independently.",
        Category,
        DiagnosticSeverity.Info,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor LoopOrderAnyConflict = new(
        "CS2CUDA054",
        "Loop cannot run in any order",
        "'{0}' needs its value from the step before (line {1}), so the loop over '{2}' can't run in any order. Remove [CudaLoop(\"{2}\", CudaLoopOrder.Any)].",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor OutOfBoundsAccess = new(
        "CS2CUDA055",
        "Access is outside the storage bounds",
        "'{0}' has {1} elements, and this {2} element {3}. In CUDA this {4} other memory without an error. Use an index from 0 to {5}.",
        Category,
        DiagnosticSeverity.Warning,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UninitializedRead = new(
        "CS2CUDA056",
        "Memory may be read before it is written",
        "'{0}' may be read before any value is written to it. {1}.",
        Category,
        DiagnosticSeverity.Warning,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor DanglingLocalPointer = new(
        "CS2CUDA057",
        "Pointer to a local variable escapes its lifetime",
        "Pointer to local '{0}' is used after '{0}' goes out of scope or escapes '{1}'. In CUDA that memory can be reused, causing silent corruption. Keep the value in a wider scope or write to a caller buffer instead.",
        Category,
        DiagnosticSeverity.Warning,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor KernelDataRace = new(
        "CS2CUDA058",
        "Every thread writes the same location",
        "Every thread writes '{0}', and which value stays is chance. {1}.",
        Category,
        DiagnosticSeverity.Warning,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor MisalignedPointerCast = new(
        "CS2CUDA059",
        "Pointer cast may be misaligned",
        "Casting '{0}' to '{1}' requires {2}-byte alignment, but this address has byte offset {3} from a base aligned to {4} bytes. In CUDA a misaligned access traps. Copy byte by byte or use an aligned offset.",
        Category,
        DiagnosticSeverity.Warning,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor ExcessiveLocalStorage = new(
        "CS2CUDA060",
        "Per-thread local storage exceeds safe limit",
        "Function '{0}' allocates {1} bytes ({2} elements) of per-thread local storage, which exceeds the {3} and can overflow CUDA's per-thread stack. Reduce local array sizes or use global or shared memory.",
        Category,
        DiagnosticSeverity.Warning,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor NoTranslation = new(
        "CS2CUDA061",
        "Method has no CUDA translation",
        "'{0}' has no CUDA translation: {1}. {2}.",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor ExactOrderSumLoop = new(
        "CS2CUDA062",
        "Exact-order sum loop",
        "The loop over '{0}' adds '{1}' in C#'s order, which is slower than a free order. [CudaLoop(\"{0}\", CudaLoopOrder.Any)] allows a free order: the last digits can then differ from C#. CudaLoopOrder.AsWritten keeps C#'s order without this finding.",
        Category,
        DiagnosticSeverity.Info,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UnusedProjectOutputPath = new(
        "CS2CUDA063",
        "TranspileToCUDAOutputPath is not used",
        "TranspileToCUDAOutputPath is '{0}', but TranspileToCUDA is not true. The path is not used: a [TranspileToCUDA] path, or else the assembly name, names the output.",
        Category,
        DiagnosticSeverity.Warning,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor MisalignedAddress = new(
        "CS2CUDA064",
        "Member is not aligned",
        "'{0}' is not aligned to its size in its packed layout, so CUDA cannot use an address of it. Use a local copy and assign it back: 'var copy = {0};', pass 'ref copy' or use the copy, then '{0} = copy;'.",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidRestrictParameter = new(
        "CS2CUDA065",
        "Restrict parameter is invalid",
        "'{0}' is not a pointer, so it cannot use [CudaRestrict]",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidUnroll = new(
        "CS2CUDA066",
        "Cuda.Unroll call is invalid",
        "Cuda.Unroll must stand directly before a loop, once, and take no argument or a constant of 0 or more",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidQualifierOrLaunch = new(
        "CS2CUDA067",
        "Qualifier or launch is invalid",
        "Qualifier or launch on '{0}' is invalid: {1}",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidGridConstant = new(
        "CS2CUDA068",
        "Grid constant parameter is invalid",
        "'{0}' cannot use [CudaGridConstant]: it needs an 'in' parameter of a [CudaGlobal] method",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidDeviceVariable = new(
        "CS2CUDA069",
        "Device variable is invalid",
        "Device variable '{0}' is invalid: {1}",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidAsmMethod = new(
        "CS2CUDA070",
        "asm method is invalid",
        "asm method '{0}' is invalid: {1}",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidStringArgument = new(
        "CS2CUDA071",
        "String argument must be constant",
        "Argument of '{0}' must be a constant string",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor InvalidTemplateArgument = new(
        "CS2CUDA072",
        "Template argument must be constant",
        "Argument of '{0}' must be a compile-time constant",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor UnsupportedBarrierCompletion = new(
        "CS2CUDA073",
        "Barrier completion handler is not supported",
        "Barrier completion handler is not supported: the C++ type of '{0}' names the completion function's type",
        Category,
        DiagnosticSeverity.Error,
        isEnabledByDefault: true);

    public static readonly DiagnosticDescriptor CacheUnavailable = new(
        "CS2CUDA074",
        "Cache directory cannot be used",
        "The cache directory '{0}' cannot be used: {1}",
        Category,
        DiagnosticSeverity.Warning,
        isEnabledByDefault: true);

    public static ImmutableArray<DiagnosticDescriptor> All { get; } =
    [
        MissingTranslationUnit,
        InvalidTranslationUnit,
        UnsupportedMember,
        MissingFunctionKind,
        UnsupportedSyntax,
        UnsupportedCall,
        UnsupportedType,
        ConflictingFunctionKinds,
        InvalidReadOnlyParameter,
        InvalidIdentifier,
        DeclarationCollision,
        CheckedOverflowCompilation,
        InvalidStorage,
        InvalidStorageType,
        InvalidAlignment,
        InvalidConstantInitializer,
        InvalidWarpMask,
        InvalidWarpWidth,
        InvalidAtomicType,
        ConstantWrite,
        InvalidOutputPath,
        ConflictingOutputPaths,
        BuildFailure,
        InvalidInlineArray,
        UnsupportedReachableMethod,
        MissingReachableBody,
        RecursiveCall,
        InvalidKernelParameter,
        InvalidGenericConstruction,
        ManagedAllocation,
        ViewEscape,
        InvalidStructureLayout,
        LocalStorageEscape,
        ClosureEscape,
        InvalidReferenceEscape,
        InvalidPortableAbiType,
        UnsupportedPattern,
        UnsupportedOperator,
        UnsupportedRangeOperation,
        FixedLocalStorageLimit,
        InvalidInlineArrayElement,
        InvalidInlineArrayLength,
        InlineArrayLengthLimit,
        InvalidInlineArrayLayout,
        InlineArraySpanConversion,
        ExternalDeclarationMismatch,
        MissingExternalDefinition,
        BakedParameterWithoutValue,
        InvalidSpecialization,
        RuntimeParameterInShape,
        UnreadEntireProjectValue,
        LoopNotProvenIndependent,
        LoopCarriedDependency,
        LoopOrderAnyConflict,
        OutOfBoundsAccess,
        UninitializedRead,
        DanglingLocalPointer,
        KernelDataRace,
        MisalignedPointerCast,
        ExcessiveLocalStorage,
        NoTranslation,
        ExactOrderSumLoop,
        UnusedProjectOutputPath,
        MisalignedAddress,
        InvalidRestrictParameter,
        InvalidUnroll,
        InvalidQualifierOrLaunch,
        InvalidGridConstant,
        InvalidDeviceVariable,
        InvalidAsmMethod,
        InvalidStringArgument,
        InvalidTemplateArgument,
        UnsupportedBarrierCompletion,
        CacheUnavailable
    ];
}
