; Shipped diagnostic releases

## Release 0.3.0

### New Rules

Rule ID | Category | Severity | Notes
--------|----------|----------|------
CS2CUDA001 | Supprocom.CSharp2CUDA | Error | Reports a missing translation unit.
CS2CUDA002 | Supprocom.CSharp2CUDA | Error | Reports an invalid translation unit.
CS2CUDA003 | Supprocom.CSharp2CUDA | Error | Reports a member without a CUDA translation.
CS2CUDA004 | Supprocom.CSharp2CUDA | Error | Reports a method without a CUDA function kind.
CS2CUDA005 | Supprocom.CSharp2CUDA | Error | Reports syntax without a CUDA translation.
CS2CUDA006 | Supprocom.CSharp2CUDA | Error | Reports a call without a CUDA translation.
CS2CUDA007 | Supprocom.CSharp2CUDA | Error | Reports a type without a CUDA translation.
CS2CUDA008 | Supprocom.CSharp2CUDA | Error | Reports conflicting CUDA function kinds.
CS2CUDA009 | Supprocom.CSharp2CUDA | Error | Reports an invalid read-only parameter.
CS2CUDA010 | Supprocom.CSharp2CUDA | Error | Reports an invalid CUDA identifier.
CS2CUDA011 | Supprocom.CSharp2CUDA | Error | Reports conflicting CUDA declarations.
CS2CUDA012 | Supprocom.CSharp2CUDA | Error | Reports a compilation that enables checked integer overflow.
CS2CUDA013 | Supprocom.CSharp2CUDA | Error | Reports an invalid CUDA storage declaration.
CS2CUDA014 | Supprocom.CSharp2CUDA | Error | Reports an invalid CUDA storage element type.
CS2CUDA015 | Supprocom.CSharp2CUDA | Error | Reports an invalid CUDA storage alignment.
CS2CUDA016 | Supprocom.CSharp2CUDA | Error | Reports an invalid CUDA constant initializer.
CS2CUDA017 | Supprocom.CSharp2CUDA | Error | Reports an invalid CUDA warp mask.
CS2CUDA018 | Supprocom.CSharp2CUDA | Error | Reports an invalid CUDA warp width.
CS2CUDA019 | Supprocom.CSharp2CUDA | Error | Reports an invalid CUDA atomic type.
CS2CUDA020 | Supprocom.CSharp2CUDA | Error | Reports a write to CUDA constant storage.
CS2CUDA021 | Supprocom.CSharp2CUDA | Error | Reports an invalid CUDA output path.
CS2CUDA022 | Supprocom.CSharp2CUDA | Error | Reports conflicting CUDA output paths.
CS2CUDA023 | Supprocom.CSharp2CUDA | Error | Reports an automatic build transpilation failure.
CS2CUDA024 | Supprocom.CSharp2CUDA | Error | Reports an invalid CUDA inline array.
CS2CUDA025 | Supprocom.CSharp2CUDA | Error | Reports a reachable method that is not GPU-portable.
CS2CUDA026 | Supprocom.CSharp2CUDA | Error | Reports a reachable method without a source body or supported mapping.
CS2CUDA027 | Supprocom.CSharp2CUDA | Error | Reports a recursive CUDA call path.
CS2CUDA028 | Supprocom.CSharp2CUDA | Error | Reports a kernel parameter that cannot use the CUDA launch ABI.
CS2CUDA029 | Supprocom.CSharp2CUDA | Error | Reports an open or unsupported generic construction.
CS2CUDA030 | Supprocom.CSharp2CUDA | Error | Reports managed allocation or object storage in reachable code.
CS2CUDA031 | Supprocom.CSharp2CUDA | Error | Reports an invalid writable use of a read-only CUDA view.
CS2CUDA032 | Supprocom.CSharp2CUDA | Error | Reports a structure layout that cannot preserve its CUDA ABI.

## Release 0.3.10

### New Rules

Rule ID | Category | Severity | Notes
--------|----------|----------|------
CS2CUDA033 | Supprocom.CSharp2CUDA | Error | Reports fixed local storage whose identity or lifetime escapes.
CS2CUDA034 | Supprocom.CSharp2CUDA | Error | Reports a closure that would require a managed delegate or escaping environment.
CS2CUDA035 | Supprocom.CSharp2CUDA | Error | Reports a reference whose lifetime or mutability cannot be preserved.
CS2CUDA036 | Supprocom.CSharp2CUDA | Error | Reports a device-internal tuple or record at an external CUDA ABI boundary.
CS2CUDA037 | Supprocom.CSharp2CUDA | Error | Reports a pattern outside the portable subset.
CS2CUDA038 | Supprocom.CSharp2CUDA | Error | Reports a user-defined operator or conversion without a portable reachable body.
CS2CUDA039 | Supprocom.CSharp2CUDA | Error | Reports a range or Span operation whose required semantics cannot be preserved.
CS2CUDA040 | Supprocom.CSharp2CUDA | Error | Reports fixed local storage that exceeds the deterministic per-declaration element limit.
CS2CUDA041 | Supprocom.CSharp2CUDA | Error | Reports an inline array whose element type is not a supported primitive, enumeration, or emitted structure.
CS2CUDA042 | Supprocom.CSharp2CUDA | Error | Reports an inline array whose length is not positive.
CS2CUDA044 | Supprocom.CSharp2CUDA | Error | Reports an inline array structure whose layout is not sequential.
CS2CUDA045 | Supprocom.CSharp2CUDA | Error | Reports an inline array conversion to Span or ReadOnlySpan.
CS2CUDA046 | Supprocom.CSharp2CUDA | Error | Reports a plain external declaration whose signature differs from the definition of the same name.
CS2CUDA048 | Supprocom.CSharp2CUDA | Error | Reports a baked [CudaParameter] with neither a specialization value nor a constant initializer.
CS2CUDA049 | Supprocom.CSharp2CUDA | Error | Reports a specialization option that does not match a [CudaParameter] field, or whose value has the wrong type.
CS2CUDA051 | Supprocom.CSharp2CUDA | Warning | Reports a TranspileToCUDA value that is not a boolean and is read as false.
CS2CUDA052 | Supprocom.CSharp2CUDA | Info | Reports a loop that is not proven independent and runs in order.
CS2CUDA053 | Supprocom.CSharp2CUDA | Info | Reports a loop with a loop-carried dependency that runs in order.
CS2CUDA054 | Supprocom.CSharp2CUDA | Error | Reports Cuda.AnyOrder() placed on a loop with a loop-carried dependency.
CS2CUDA055 | Supprocom.CSharp2CUDA | Warning | Reports an out-of-bounds access on pointer, stackalloc, or shared array storage with a known length.
CS2CUDA056 | Supprocom.CSharp2CUDA | Warning | Reports reading [SkipLocalsInit] local storage or shared memory before any value is written to it.
CS2CUDA057 | Supprocom.CSharp2CUDA | Warning | Reports a pointer to a local variable used after its scope ends or escaping its declaring function.
CS2CUDA058 | Supprocom.CSharp2CUDA | Warning | Reports a non-atomic, unguarded write to the same thread-invariant global or shared location in a [CudaGlobal] kernel.
CS2CUDA059 | Supprocom.CSharp2CUDA | Warning | Reports a pointer cast with a known unaligned byte offset to a stricter-alignment pointer type.
CS2CUDA060 | Supprocom.CSharp2CUDA | Warning | Reports per-thread local or stack allocations exceeding the safe byte or element limit.
CS2CUDA061 | Supprocom.CSharp2CUDA | Error | Reports a method that has no CUDA translation.
CS2CUDA062 | Supprocom.CSharp2CUDA | Info | Reports a floating-point sum loop that keeps C#'s order because Cuda.AnyOrder() is not specified.
CS2CUDA063 | Supprocom.CSharp2CUDA | Warning | Reports a TranspileToCUDAOutputPath that is not used.
CS2CUDA064 | Supprocom.CSharp2CUDA | Error | Reports an address of a member that is not aligned for CUDA.
CS2CUDA065 | Supprocom.CSharp2CUDA | Error | Reports CudaRestrict used on a parameter that is not a pointer.
CS2CUDA066 | Supprocom.CSharp2CUDA | Error | Reports Cuda.Unroll or Cuda.AnyOrder that does not stand directly before a loop, is duplicated, has a factor below 1, or uses Cuda.AnyOrder outside [TranspileToCUDA].
CS2CUDA067 | Supprocom.CSharp2CUDA | Error | Reports an invalid kernel or device function qualifier or launch attribute.
CS2CUDA069 | Supprocom.CSharp2CUDA | Error | Reports an invalid CudaDeviceMemory, CudaManaged, CudaConstant, or CudaTileMemory field.
CS2CUDA070 | Supprocom.CSharp2CUDA | Error | Reports an invalid CudaAsm method or CudaAsmOperand parameter.
CS2CUDA071 | Supprocom.CSharp2CUDA | Error | Reports a non-constant string argument or string with embedded null character passed to a device function.
CS2CUDA072 | Supprocom.CSharp2CUDA | Error | Reports a non-constant argument passed to a template argument parameter.
CS2CUDA073 | Supprocom.CSharp2CUDA | Error | Reports a barrier init call with a completion delegate whose C++ type depends on the completion function's type.
CS2CUDA074 | Supprocom.CSharp2CUDA | Warning | Reports that the configured disk cache could not be used and transpilation continued without updating it.
