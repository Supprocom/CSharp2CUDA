# Third-party dependency notices

This document records the dependency identities reviewed for CSharp2CUDA on
August 11, 2026. It does not replace applicable license text.

The `AGPL-3.0-only` license applies to CSharp2CUDA source. It does not change
any third-party license.

## Production project

[`Microsoft.CodeAnalysis.CSharp` 5.6.0][roslyn-csharp] is the direct production
dependency. It resolves [`Microsoft.CodeAnalysis.Common` 5.6.0][roslyn-common].
Both packages use the MIT expression.

[`Microsoft.CodeAnalysis.Analyzers` 5.3.0][roslyn-analyzers] is a resolved build
dependency. Its package metadata uses the MIT expression.

The CSharp2CUDA package declares its production dependencies. It also includes
`Microsoft.CodeAnalysis.dll` and `Microsoft.CodeAnalysis.CSharp.dll` beside its
MSBuild task. These copies let the .NET 10 task use the reviewed Roslyn version.

The build task uses `Microsoft.Build.Framework` and
`Microsoft.Build.Utilities.Core` from the installed .NET SDK. The package does
not include those MSBuild assemblies.

## .NET Compiler Platform license

The MIT License (MIT)

Copyright (c) .NET Foundation and Contributors All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Code translated from .NET

`Supprocom.CSharp2CUDA/DotNet` holds the C# source of `ScaleB`, `IEEERemainder`,
`ILogB`, `IsNegative` and `IsNormal` from
[.NET 10.0.0](https://github.com/dotnet/runtime/tree/v10.0.0), which uses the
MIT license. CSharp2CUDA translates that source into CUDA helpers and writes
them into the generated CUDA source of a program that calls `ScaleB`,
`IEEERemainder` or `ILogB`.

The .NET `ScaleB` methods are based on [musl](https://musl.libc.org/) `scalbln`
and `scalblnf`, which use the MIT license. The .NET `ILogB` methods are based on
`ilogb` and `ilogbf` from
[amd/aocl-libm-ose](https://github.com/amd/aocl-libm-ose), which uses the
BSD-3-Clause license.

### .NET runtime and musl license

The MIT License (MIT)

Copyright (c) .NET Foundation and Contributors All rights reserved.

Copyright (c) 2005-2020 Rich Felker, et al.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### amd/aocl-libm-ose license

Copyright (C) 2008-2022 Advanced Micro Devices, Inc. All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA,
OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

## Test project

[`Microsoft.NET.Test.Sdk` 17.14.1](https://www.nuget.org/packages/Microsoft.NET.Test.Sdk/17.14.1)
resolves Microsoft.CodeCoverage, Microsoft.TestPlatform.ObjectModel, and
Microsoft.TestPlatform.TestHost at version 17.14.1. These Microsoft packages
use the MIT expression.

[`Newtonsoft.Json` 13.0.3](https://www.nuget.org/packages/Newtonsoft.Json/13.0.3)
is a resolved test dependency. It uses the MIT expression.

[`xunit` 2.9.3](https://www.nuget.org/packages/xunit/2.9.3) resolves its core,
assertion, abstraction, analyzer, and execution packages. These packages use
Apache-2.0 terms.

[`xunit.runner.visualstudio` 3.1.5](https://www.nuget.org/packages/xunit.runner.visualstudio/3.1.5)
is a direct test dependency. It uses the Apache-2.0 expression.

## Dependency acquisition

NuGet downloads the declared packages into the user's package cache. The Git
repository does not contain or redistribute these package archives. The built
CSharp2CUDA package includes the two Roslyn task binaries identified above.

A user who distributes resolved dependencies must review each applicable
third-party license. NuGet metadata does not replace notices inside dependency
archives.

[roslyn-csharp]: https://www.nuget.org/packages/Microsoft.CodeAnalysis.CSharp/5.6.0
[roslyn-common]: https://www.nuget.org/packages/Microsoft.CodeAnalysis.Common/5.6.0
[roslyn-analyzers]: https://www.nuget.org/packages/Microsoft.CodeAnalysis.Analyzers/5.3.0
