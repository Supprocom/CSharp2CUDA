param(
    [Parameter(Mandatory = $true)]
    [string] $PackageDirectory,

    [Parameter(Mandatory = $true)]
    [string] $RunDirectory,

    [Parameter(Mandatory = $true)]
    [string] $PackageVersion,

    [string] $ExpectedCommit,

    [string] $ExpectedBranch
)

$ErrorActionPreference = 'Stop'
$packageRoot = [System.IO.Path]::GetFullPath($PackageDirectory)
$package = Get-Item -LiteralPath (
    Join-Path $packageRoot "Supprocom.CSharp2CUDA.$PackageVersion.nupkg")
$testsRoot = $PSScriptRoot
$repositoryRoot = Split-Path -Parent $testsRoot
if ([string]::IsNullOrWhiteSpace($ExpectedCommit)) {
    $ExpectedCommit = (& git -C $repositoryRoot rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw 'Cannot read the repository commit.'
    }
}
if ($ExpectedCommit -notmatch '^[0-9a-fA-F]{40}$') {
    throw 'The expected repository commit is invalid.'
}
if ([string]::IsNullOrWhiteSpace($ExpectedBranch)) {
    $ExpectedBranch = (& git -C $repositoryRoot branch --show-current).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($ExpectedBranch)) {
        throw 'Cannot read the repository branch.'
    }
}
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $package.FullName).Hash
$runBase = [System.IO.Path]::GetFullPath($RunDirectory)
$repositoryPrefix = [System.IO.Path]::GetFullPath($repositoryRoot) +
    [System.IO.Path]::DirectorySeparatorChar
if ($runBase.StartsWith(
        $repositoryPrefix,
        [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'The package test directory must be outside the source checkout.'
}
$runRoot = Join-Path $runBase ('package-tests/' + $hash.Substring(0, 16))
$evidenceRoot = Join-Path $runRoot 'evidence'
$packagesRoot = Join-Path $runRoot 'packages'
New-Item -ItemType Directory -Force -Path $evidenceRoot | Out-Null
$env:DOTNET_CLI_HOME = Join-Path $runRoot 'dotnet-home'
$env:NUGET_PACKAGES = $packagesRoot
$env:NUGET_HTTP_CACHE_PATH = Join-Path $runRoot 'nuget-http-cache'
$env:TEMP = Join-Path $runRoot 'temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:DOTNET_CLI_HOME | Out-Null
New-Item -ItemType Directory -Force -Path $env:NUGET_HTTP_CACHE_PATH | Out-Null
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

$escapedPackageRoot = [System.Security.SecurityElement]::Escape($packageRoot)
$nugetConfiguration = @"
<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <packageSources>
    <clear />
    <add key="candidate" value="$escapedPackageRoot" />
    <add key="nuget.org" value="https://api.nuget.org/v3/index.json" />
  </packageSources>
  <packageSourceMapping>
    <packageSource key="candidate">
      <package pattern="Supprocom.CSharp2CUDA" />
    </packageSource>
    <packageSource key="nuget.org">
      <package pattern="Microsoft.*" />
      <package pattern="System.*" />
      <package pattern="Meziantou.Analyzer" />
      <package pattern="Roslynator.Analyzers" />
      <package pattern="NetFabric.Hyperlinq.Analyzer" />
    </packageSource>
  </packageSourceMapping>
</configuration>
"@
$nugetPath = Join-Path $runRoot 'NuGet.config'
[System.IO.File]::WriteAllText($nugetPath, $nugetConfiguration)

function Invoke-DotNet {
    param(
        [string] $Name,
        [string[]] $Arguments,
        [int] $ExpectedExitCode
    )

    $script:currentStep = $Name
    $standardOutputPath = Join-Path $evidenceRoot ($Name + '.stdout.txt')
    $standardErrorPath = Join-Path $evidenceRoot ($Name + '.stderr.txt')
    $exitPath = Join-Path $evidenceRoot ($Name + '.exit.txt')
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = 'dotnet'
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    if ($null -ne $startInfo.ArgumentList) {
        foreach ($argument in $Arguments) {
            $startInfo.ArgumentList.Add($argument)
        }
    }
    else {
        $quotedArguments = foreach ($argument in $Arguments) {
            if ($argument -match '[\s"]') {
                '"' + $argument.Replace('"', '\"') + '"'
            }
            else {
                $argument
            }
        }
        $startInfo.Arguments = $quotedArguments -join ' '
    }

    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    if (-not $process.Start()) {
        throw "Cannot start dotnet for $Name."
    }

    $standardOutputTask = $process.StandardOutput.ReadToEndAsync()
    $standardErrorTask = $process.StandardError.ReadToEndAsync()
    # No time limit: a loaded machine makes a valid check slow. The wait is in steps so that Ctrl+C
    # can stop it.
    try {
        while (-not $process.WaitForExit(1000)) {
        }
    }
    finally {
        if (-not $process.HasExited) {
            $process.Kill($true)
        }
    }

    $standardOutput = $standardOutputTask.GetAwaiter().GetResult()
    $standardError = $standardErrorTask.GetAwaiter().GetResult()
    [System.IO.File]::WriteAllText($standardOutputPath, $standardOutput)
    [System.IO.File]::WriteAllText($standardErrorPath, $standardError)
    [System.IO.File]::WriteAllText($exitPath, $process.ExitCode.ToString())
    if ($process.ExitCode -ne $ExpectedExitCode) {
        throw "dotnet returned $($process.ExitCode) for $Name."
    }

    return $standardOutput + $standardError
}

# The restored package must be the one in the given package directory, byte for byte.
function Assert-CandidatePackage {
    $restored = Join-Path $packagesRoot (
        "supprocom.csharp2cuda/$PackageVersion/" +
        "supprocom.csharp2cuda.$PackageVersion.nupkg")
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $restored).Hash -ne $hash) {
        throw 'The restored package is not the candidate package.'
    }
}

function Invoke-Case {
    param(
        [string] $Name,
        [bool] $ExpectSuccess,
        [string] $ProjectName,
        [string[]] $BuildArguments = @()
    )

    if ([string]::IsNullOrWhiteSpace($ProjectName)) {
        $ProjectName = $Name
    }
    $project = Join-Path $testsRoot "$ProjectName/$ProjectName.csproj"
    $caseRoot = Join-Path $runRoot $Name
    $casePath = [System.IO.Path]::GetFullPath($caseRoot)
    $runPrefix = [System.IO.Path]::GetFullPath($runRoot) +
        [System.IO.Path]::DirectorySeparatorChar
    if (-not $casePath.StartsWith(
            $runPrefix,
            [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'The package test path is outside the test output directory.'
    }
    if (Test-Path -LiteralPath $casePath) {
        Remove-Item -LiteralPath $casePath -Recurse -Force
    }
    $baseOutput = Join-Path $caseRoot 'bin/'
    $baseIntermediate = Join-Path $caseRoot 'obj/'
    $common = @(
        "-p:BaseOutputPath=$baseOutput",
        "-p:BaseIntermediateOutputPath=$baseIntermediate",
        "-p:CSharp2CUDAPackageVersion=$PackageVersion",
        "-p:CSharp2CUDAGeneratorAssembly=$generatorAssembly",
        "-p:CSharp2CUDALookalikeAssembly=$lookalikeAssembly"
    )
    Invoke-DotNet -Name "$Name-restore" -ExpectedExitCode 0 -Arguments (@(
        'restore',
        $project,
        '--configfile',
        $nugetPath,
        '--packages',
        $packagesRoot,
        '--force',
        '--no-cache'
    ) + $common) | Out-Null
    Assert-CandidatePackage
    $expectedCode = if ($ExpectSuccess) { 0 } else { 1 }
    $output = Invoke-DotNet -Name "$Name-build" -ExpectedExitCode $expectedCode -Arguments (@(
        'build',
        $project,
        '--configuration',
        'Release',
        '--no-restore'
    ) + $BuildArguments + $common)
    return [pscustomobject]@{
        Root = Join-Path $baseOutput 'Release/net10.0'
        IntermediateRoot = $baseIntermediate
        Output = $output
        Project = $project
        Common = $common
    }
}

function Assert-NoCompilerPayload {
    param([object] $Case)

    if (Get-ChildItem -LiteralPath $Case.IntermediateRoot -Recurse -File -Filter (
            'Supprocom.CSharp2CUDA.payload')) {
        throw 'The build kept an intermediate CUDA compiler payload.'
    }
}

function Assert-NoAutomaticState {
    param([object] $Case)

    Assert-NoCompilerPayload -Case $Case
    if (Get-ChildItem -LiteralPath $Case.IntermediateRoot -Recurse -File -Filter (
            'Supprocom.CSharp2CUDA.outputs')) {
        throw 'The build kept an automatic output manifest.'
    }
}

function Invoke-RepeatCase {
    param(
        [string] $Name,
        [object] $Case
    )

    Invoke-DotNet -Name "$Name-repeat-build" -ExpectedExitCode 0 -Arguments (@(
        'build',
        $Case.Project,
        '--configuration',
        'Release',
        '--no-restore'
    ) + $Case.Common) | Out-Null
    Assert-NoCompilerPayload -Case $Case
}

function Test-AuditChain {
    $auditProject = Join-Path (Split-Path -Parent $testsRoot) `
        'Supprocom.CSharp2CUDA.PackageTests.Audit/Supprocom.CSharp2CUDA.PackageTests.Audit.csproj'
    $auditOutput = Join-Path $runRoot 'Audit/bin/'
    $auditIntermediate = Join-Path $runRoot 'Audit/obj/'
    $auditCommon = @(
        "-p:BaseOutputPath=$auditOutput",
        "-p:BaseIntermediateOutputPath=$auditIntermediate"
    )
    Invoke-DotNet -Name 'Audit-restore' -ExpectedExitCode 0 -Arguments (@(
        'restore',
        $auditProject,
        '--configfile',
        $nugetPath,
        '--packages',
        $packagesRoot,
        '--force',
        '--no-cache'
    ) + $auditCommon) | Out-Null
    Invoke-DotNet -Name 'Audit-run' -ExpectedExitCode 0 -Arguments (@(
        'run',
        '--project',
        $auditProject,
        '--configuration',
        'Release',
        '--no-restore'
    ) + $auditCommon + @(
        '--',
        $packageRoot,
        $repositoryRoot,
        $ExpectedCommit,
        $ExpectedBranch,
        $PackageVersion
    )) | Out-Null
}

function Test-GeneratorChain {
    $generatorProject = Join-Path $repositoryRoot (
        'Supprocom.CSharp2CUDA.PackageTests.Generator/' +
        'Supprocom.CSharp2CUDA.PackageTests.Generator.csproj')
    $generatorIntermediate = Join-Path $runRoot 'Generator/obj/'
    $generatorCommon = @(
        "-p:BaseOutputPath=$generatorOutput",
        "-p:BaseIntermediateOutputPath=$generatorIntermediate"
    )
    Invoke-DotNet -Name 'Generator-restore' -ExpectedExitCode 0 -Arguments (@(
        'restore',
        $generatorProject,
        '--configfile',
        $nugetPath,
        '--packages',
        $packagesRoot,
        '--force',
        '--no-cache'
    ) + $generatorCommon) | Out-Null
    Invoke-DotNet -Name 'Generator-build' -ExpectedExitCode 0 -Arguments (@(
        'build',
        $generatorProject,
        '--configuration',
        'Release',
        '--no-restore'
    ) + $generatorCommon) | Out-Null
    if (-not (Test-Path -LiteralPath $generatorAssembly)) {
        throw 'The package-test source generator is missing.'
    }
}

function Test-LookalikeChain {
    $lookalikeProject = Join-Path $repositoryRoot (
        'Supprocom.CSharp2CUDA.PackageTests.Lookalike/' +
        'Supprocom.CSharp2CUDA.PackageTests.Lookalike.csproj')
    $lookalikeIntermediate = Join-Path $runRoot 'Lookalike/obj/'
    $lookalikeCommon = @(
        "-p:BaseOutputPath=$lookalikeOutput",
        "-p:BaseIntermediateOutputPath=$lookalikeIntermediate"
    )
    Invoke-DotNet -Name 'Lookalike-restore' -ExpectedExitCode 0 -Arguments (@(
        'restore',
        $lookalikeProject,
        '--configfile',
        $nugetPath,
        '--packages',
        $packagesRoot,
        '--force',
        '--no-cache'
    ) + $lookalikeCommon) | Out-Null
    Invoke-DotNet -Name 'Lookalike-build' -ExpectedExitCode 0 -Arguments (@(
        'build',
        $lookalikeProject,
        '--configuration',
        'Release',
        '--no-restore'
    ) + $lookalikeCommon) | Out-Null
    if (-not (Test-Path -LiteralPath $lookalikeAssembly)) {
        throw 'The package-test lookalike assembly is missing.'
    }
}

function Test-LookalikeAttributedChain {
    $lookalikeAttributed = Invoke-Case `
        -Name 'LookalikeAttributed' `
        -ExpectSuccess $true `
        -BuildArguments @('-p:RunAnalyzers=false')
    Assert-NoAutomaticState -Case $lookalikeAttributed
    if (-not (Test-Path -LiteralPath (
            Join-Path $lookalikeAttributed.Root 'LookalikeAttributed.dll'))) {
        throw 'The lookalike-marker project did not create its managed assembly.'
    }
    if (Get-ChildItem -LiteralPath $lookalikeAttributed.Root -Recurse -File -Filter '*.cu') {
        throw 'The lookalike-marker project created CUDA source.'
    }
}

function Test-AttributedChain {
    $disabledAttributed = Invoke-Case `
        -Name 'AttributedDisabledFirst' `
        -ProjectName 'Attributed' `
        -ExpectSuccess $false `
        -BuildArguments @('-p:RunAnalyzers=false')
    if ($disabledAttributed.Output -notmatch 'CS2CUDA023') {
        throw 'The first disabled class-marker build did not report CS2CUDA023.'
    }
    Assert-NoAutomaticState -Case $disabledAttributed
    if (Get-ChildItem -LiteralPath $disabledAttributed.Root -Recurse -File -Filter '*.cu') {
        throw 'The first disabled class-marker build created CUDA source.'
    }

    $attributed = Invoke-Case -Name 'Attributed' -ExpectSuccess $true
    Assert-NoCompilerPayload -Case $attributed
    $attributedCuda = Join-Path $attributed.Root 'cuda/Attributed.cu'
    if (-not (Test-Path -LiteralPath $attributedCuda)) {
        throw 'The attributed project did not create CUDA source.'
    }
    if (-not (Test-Path -LiteralPath (Join-Path $attributed.Root 'Attributed.dll'))) {
        throw 'The attributed project did not keep its managed assembly.'
    }
    Invoke-RepeatCase -Name 'Attributed' -Case $attributed
    if (-not (Test-Path -LiteralPath $attributedCuda)) {
        throw 'The repeated attributed build did not create CUDA source.'
    }
    $disabledAttributedOutput = Invoke-DotNet `
        -Name 'Attributed-analyzers-disabled-build' `
        -ExpectedExitCode 1 `
        -Arguments (@(
            'build',
            $attributed.Project,
            '--configuration',
            'Release',
            '--no-restore',
            '-t:Rebuild',
            '-p:RunAnalyzers=false'
        ) + $attributed.Common)
    if ($disabledAttributedOutput -notmatch 'CS2CUDA023') {
        throw 'The repeated disabled class-marker build did not report CS2CUDA023.'
    }
    Assert-NoAutomaticState -Case $attributed
    if (Test-Path -LiteralPath $attributedCuda) {
        throw 'The repeated disabled class-marker build kept stale CUDA source.'
    }
}

function Test-AttributedDefaultChain {
    $attributedDefault = Invoke-Case -Name 'AttributedDefault' -ExpectSuccess $true
    Assert-NoCompilerPayload -Case $attributedDefault
    $attributedDefaultCuda = Join-Path $attributedDefault.Root 'AttributedDefault.cu'
    if (-not (Test-Path -LiteralPath $attributedDefaultCuda)) {
        throw 'The empty attribute path did not select the default CUDA output.'
    }
    Invoke-RepeatCase -Name 'AttributedDefault' -Case $attributedDefault
    if (-not (Test-Path -LiteralPath $attributedDefaultCuda)) {
        throw 'The repeated default-path build did not create CUDA source.'
    }
}

function Test-MaintenanceContractsChain {
    $maintenanceContracts = Invoke-Case -Name 'MaintenanceContracts' -ExpectSuccess $true
    Assert-NoCompilerPayload -Case $maintenanceContracts
    $maintenanceContractsCuda = Join-Path (
        $maintenanceContracts.Root) 'cuda/MaintenanceContracts.cu'
    if (-not (Test-Path -LiteralPath $maintenanceContractsCuda)) {
        throw 'The maintenance-contract project did not create CUDA source.'
    }
    $maintenanceContractsSource = Get-Content -Raw -LiteralPath $maintenanceContractsCuda
    if ($maintenanceContractsSource -notmatch 'int values\[3\];' -or
        $maintenanceContractsSource -notmatch 'const volatile int' -or
        $maintenanceContractsSource -notmatch 'volatile int\*' -or
        $maintenanceContractsSource -notmatch 'mov\.u64 %0, %%globaltimer;' -or
        $maintenanceContractsSource -notmatch 'csharp2cuda_global_timer\(\)') {
        throw 'The automatic compiler payload omitted a maintenance contract.'
    }
    Invoke-RepeatCase -Name 'MaintenanceContracts' -Case $maintenanceContracts
    if (-not (Test-Path -LiteralPath $maintenanceContractsCuda)) {
        throw 'The repeated maintenance-contract build did not create CUDA source.'
    }
}

function Test-ManualChain {
    $manual = Invoke-Case -Name 'Manual' -ExpectSuccess $true
    Assert-NoCompilerPayload -Case $manual
    $manualAssembly = Join-Path $manual.Root 'Manual.dll'
    $taskAssembly = Join-Path $packagesRoot (
        "supprocom.csharp2cuda/$PackageVersion/build/task/Supprocom.CSharp2CUDA.Build.dll")
    $compilerAssembly = Join-Path $packagesRoot (
        "supprocom.csharp2cuda/$PackageVersion/build/compiler/" +
        'Supprocom.CSharp2CUDA.Compiler.dll')
    Invoke-DotNet -Name 'Manual-run' -ExpectedExitCode 0 -Arguments @(
        $manualAssembly,
        $taskAssembly,
        $compilerAssembly,
        $evidenceRoot,
        $PackageVersion
    ) | Out-Null
    if (Get-ChildItem -LiteralPath $manual.Root -Recurse -File -Filter '*.cu') {
        throw 'The manual API project created automatic CUDA source.'
    }
    Invoke-RepeatCase -Name 'Manual' -Case $manual
    if (Get-ChildItem -LiteralPath $manual.Root -Recurse -File -Filter '*.cu') {
        throw 'The repeated manual build created automatic CUDA source.'
    }
    Invoke-DotNet `
        -Name 'Manual-analyzers-disabled-build' `
        -ExpectedExitCode 0 `
        -Arguments (@(
            'build',
            $manual.Project,
            '--configuration',
            'Release',
            '--no-restore',
            '-t:Rebuild',
            '-p:RunAnalyzers=false'
        ) + $manual.Common) | Out-Null
    Assert-NoCompilerPayload -Case $manual
    Invoke-DotNet -Name 'Manual-analyzers-disabled-run' -ExpectedExitCode 0 -Arguments @(
        $manualAssembly,
        $taskAssembly,
        $compilerAssembly,
        $evidenceRoot,
        $PackageVersion
    ) | Out-Null
    if (Get-ChildItem -LiteralPath $manual.Root -Recurse -File -Filter '*.cu') {
        throw 'The manual project created CUDA source when analyzers were disabled.'
    }
}

function Test-DedicatedChain {
    $dedicated = Invoke-Case -Name 'Dedicated' -ExpectSuccess $true
    Assert-NoCompilerPayload -Case $dedicated
    $dedicatedCuda = Join-Path $dedicated.Root 'cuda/Dedicated.cu'
    if (-not (Test-Path -LiteralPath $dedicatedCuda)) {
        throw 'The dedicated project did not create CUDA source.'
    }
    if (Test-Path -LiteralPath (Join-Path $dedicated.Root 'Dedicated.dll')) {
        throw 'The dedicated project created a managed assembly.'
    }
    $managedPatterns = @('*.dll', '*.pdb', '*.deps.json', '*.runtimeconfig.json')
    foreach ($pattern in $managedPatterns) {
        if (Get-ChildItem -LiteralPath $dedicated.Root -File -Filter $pattern) {
            throw "The dedicated project created managed output that matches $pattern."
        }
    }
    Invoke-RepeatCase -Name 'Dedicated' -Case $dedicated
    if (-not (Test-Path -LiteralPath $dedicatedCuda)) {
        throw 'The repeated dedicated build did not create CUDA source.'
    }
    foreach ($pattern in $managedPatterns) {
        if (Get-ChildItem -LiteralPath $dedicated.Root -File -Filter $pattern) {
            throw "The repeated dedicated build created managed output that matches $pattern."
        }
    }
}

function Test-NoMarkerChain {
    $noMarker = Invoke-Case -Name 'NoMarker' -ExpectSuccess $true
    Assert-NoCompilerPayload -Case $noMarker
    if (Get-ChildItem -LiteralPath $noMarker.Root -Recurse -File -Filter '*.cu') {
        throw 'The unmarked project created CUDA source.'
    }
    if (-not (Test-Path -LiteralPath (Join-Path $noMarker.Root 'NoMarker.dll'))) {
        throw 'The unmarked project did not create its managed assembly.'
    }
    Invoke-DotNet -Name 'NoMarker-run' -ExpectedExitCode 0 -Arguments @(
        (Join-Path $noMarker.Root 'NoMarker.dll')
    ) | Out-Null
    Invoke-RepeatCase -Name 'NoMarker' -Case $noMarker
    if (Get-ChildItem -LiteralPath $noMarker.Root -Recurse -File -Filter '*.cu') {
        throw 'The repeated unmarked build created CUDA source.'
    }
    Invoke-DotNet `
        -Name 'NoMarker-analyzers-disabled-build' `
        -ExpectedExitCode 0 `
        -Arguments (@(
            'build',
            $noMarker.Project,
            '--configuration',
            'Release',
            '--no-restore',
            '-t:Rebuild',
            '-p:RunAnalyzers=false'
        ) + $noMarker.Common) | Out-Null
    Assert-NoCompilerPayload -Case $noMarker
    Invoke-DotNet -Name 'NoMarker-analyzers-disabled-run' -ExpectedExitCode 0 -Arguments @(
        (Join-Path $noMarker.Root 'NoMarker.dll')
    ) | Out-Null
    if (Get-ChildItem -LiteralPath $noMarker.Root -Recurse -File -Filter '*.cu') {
        throw 'The unmarked project created CUDA source when analyzers were disabled.'
    }
}

function Test-GeneratedAttributedChain {
    $generatedAttributed = Invoke-Case -Name 'GeneratedAttributed' -ExpectSuccess $true
    Assert-NoCompilerPayload -Case $generatedAttributed
    $generatedAttributedCuda = Join-Path (
        $generatedAttributed.Root) 'cuda/GeneratedAttributed.cu'
    if (-not (Test-Path -LiteralPath $generatedAttributedCuda)) {
        throw 'The generated attributed project did not create CUDA source.'
    }
    $generatedAttributedSource = Get-Content -Raw -LiteralPath $generatedAttributedCuda
    if ($generatedAttributedSource -notmatch '__device__ int Increment\(int value\)' -or
        $generatedAttributedSource -notmatch 'return Increment\(value\);') {
        throw 'The attributed CUDA source does not contain the generated dependency.'
    }
    if (-not (Test-Path -LiteralPath (
            Join-Path $generatedAttributed.Root 'GeneratedAttributed.dll'))) {
        throw 'The generated attributed project did not keep its managed assembly.'
    }
    Invoke-RepeatCase -Name 'GeneratedAttributed' -Case $generatedAttributed
    if (-not (Test-Path -LiteralPath $generatedAttributedCuda)) {
        throw 'The repeated generated attributed build did not create CUDA source.'
    }
    $disabledGeneratedOutput = Invoke-DotNet `
        -Name 'GeneratedAttributed-analyzers-disabled-build' `
        -ExpectedExitCode 1 `
        -Arguments (@(
            'build',
            $generatedAttributed.Project,
            '--configuration',
            'Release',
            '--no-restore',
            '-t:Rebuild',
            '-p:RunAnalyzers=false'
        ) + $generatedAttributed.Common)
    if ($disabledGeneratedOutput -notmatch 'CS2CUDA023') {
        throw 'The disabled generated class-marker build did not report CS2CUDA023.'
    }
    Assert-NoAutomaticState -Case $generatedAttributed
    if (Test-Path -LiteralPath $generatedAttributedCuda) {
        throw 'The disabled generated class-marker build kept stale CUDA source.'
    }
}

function Test-GeneratedProjectChain {
    $generatedProject = Invoke-Case -Name 'GeneratedProject' -ExpectSuccess $true
    Assert-NoCompilerPayload -Case $generatedProject
    $generatedProjectCuda = Join-Path $generatedProject.Root 'cuda/GeneratedProject.cu'
    if (-not (Test-Path -LiteralPath $generatedProjectCuda)) {
        throw 'The generated complete project did not create CUDA source.'
    }
    $generatedProjectSource = Get-Content -Raw -LiteralPath $generatedProjectCuda
    if ($generatedProjectSource -notmatch '__device__ int Increment\(int value\)' -or
        $generatedProjectSource -notmatch 'return Increment\(value\);') {
        throw 'The complete-project CUDA source does not contain the generated dependency.'
    }
    if (Test-Path -LiteralPath (Join-Path $generatedProject.Root 'GeneratedProject.dll')) {
        throw 'The generated complete project created a managed assembly.'
    }
    Invoke-RepeatCase -Name 'GeneratedProject' -Case $generatedProject
    if (-not (Test-Path -LiteralPath $generatedProjectCuda)) {
        throw 'The repeated generated project build did not create CUDA source.'
    }
    if (Test-Path -LiteralPath (Join-Path $generatedProject.Root 'GeneratedProject.dll')) {
        throw 'The repeated generated project build created a managed assembly.'
    }
    $disabledProjectOutput = Invoke-DotNet `
        -Name 'GeneratedProject-analyzers-disabled-build' `
        -ExpectedExitCode 1 `
        -Arguments (@(
            'build',
            $generatedProject.Project,
            '--configuration',
            'Release',
            '--no-restore',
            '-t:Rebuild',
            '-p:RunAnalyzers=false'
        ) + $generatedProject.Common)
    if ($disabledProjectOutput -notmatch 'CS2CUDA023') {
        throw 'The disabled automatic analyzer did not report CS2CUDA023.'
    }
    Assert-NoCompilerPayload -Case $generatedProject
    if (Test-Path -LiteralPath $generatedProjectCuda) {
        throw 'The disabled automatic analyzer kept stale CUDA source.'
    }
}

function Test-InvalidProjectPathChain {
    $invalidProject = Invoke-Case -Name 'InvalidProjectPath' -ExpectSuccess $false
    Assert-NoCompilerPayload -Case $invalidProject
    if ($invalidProject.Output -notmatch 'CS2CUDA021') {
        throw 'The invalid project path did not report CS2CUDA021.'
    }
}

function Test-InvalidClassPathChain {
    $invalidClass = Invoke-Case -Name 'InvalidClassPath' -ExpectSuccess $false
    Assert-NoCompilerPayload -Case $invalidClass
    if ($invalidClass.Output -notmatch 'CS2CUDA021') {
        throw 'The invalid class path did not report CS2CUDA021.'
    }
}

function Test-CompileFailureChain {
    $compileFailure = Invoke-Case -Name 'CompileFailure' -ExpectSuccess $false
    Assert-NoCompilerPayload -Case $compileFailure
    if ($compileFailure.Output -notmatch 'CS0103') {
        throw 'The compile failure did not report the C# compiler error.'
    }
    if (Test-Path -LiteralPath (Join-Path $compileFailure.Root 'CompileFailure.cu')) {
        throw 'The failed C# compilation created CUDA source.'
    }
}

function Test-StaleOutputChain {
    $staleOutput = Invoke-Case -Name 'StaleOutput' -ExpectSuccess $true
    Assert-NoCompilerPayload -Case $staleOutput
    $staleCuda = Join-Path $staleOutput.Root 'StaleOutput.cu'
    if (-not (Test-Path -LiteralPath $staleCuda)) {
        throw 'The stale-output probe did not create its initial CUDA source.'
    }
    # An output of an earlier build outside the new output directory stays, and the build says so.
    $movedDirectory = (Join-Path $staleOutput.Root 'moved') + [System.IO.Path]::DirectorySeparatorChar
    $movedOutput = Invoke-DotNet -Name 'StaleOutput-moved-build' -ExpectedExitCode 0 -Arguments (@(
        'build',
        $staleOutput.Project,
        '--configuration',
        'Release',
        '--no-restore',
        ('-p:OutDir=' + $movedDirectory)
    ) + $staleOutput.Common)
    if (($movedOutput | Out-String) -notmatch 'was left in place') {
        throw 'The build did not report the CUDA output it left in the earlier output directory.'
    }
    if (-not (Test-Path -LiteralPath $staleCuda)) {
        throw 'The build deleted a file outside its output directory.'
    }
    $rebuildArguments = @(
        'build',
        $staleOutput.Project,
        '--configuration',
        'Release',
        '--no-restore'
    ) + $staleOutput.Common
    Invoke-DotNet -Name 'StaleOutput-repeat-build' -ExpectedExitCode 0 -Arguments $rebuildArguments | Out-Null

    # A tracked output that cannot be removed safely fails every build until it is gone.
    $linkTarget = $staleCuda + '.target'
    Move-Item -LiteralPath $staleCuda -Destination $linkTarget -Force
    New-Item -ItemType SymbolicLink -Path $staleCuda -Target $linkTarget | Out-Null
    foreach ($step in 'StaleOutput-linked-build', 'StaleOutput-linked-repeat-build') {
        $linkedOutput = Invoke-DotNet -Name $step -ExpectedExitCode 1 -Arguments $rebuildArguments
        if (($linkedOutput | Out-String) -notmatch 'was not removed') {
            throw 'The build did not report the stale CUDA output behind a link.'
        }
    }
    Remove-Item -LiteralPath $staleCuda
    Move-Item -LiteralPath $linkTarget -Destination $staleCuda

    Invoke-DotNet -Name 'StaleOutput-failed-build' -ExpectedExitCode 1 -Arguments (@(
        'build',
        $staleOutput.Project,
        '--configuration',
        'Release',
        '--no-restore',
        '-p:DefineConstants=FAIL'
    ) + $staleOutput.Common) | Out-Null
    Assert-NoCompilerPayload -Case $staleOutput
    if (Test-Path -LiteralPath $staleCuda) {
        throw 'A failed C# compilation kept stale CUDA source.'
    }
}

$generatorOutput = Join-Path $runRoot 'Generator/bin/'
$generatorAssembly = Join-Path $generatorOutput (
    'Release/net10.0/Supprocom.CSharp2CUDA.PackageTests.Generator.dll')
$lookalikeOutput = Join-Path $runRoot 'Lookalike/bin/'
$lookalikeAssembly = Join-Path $lookalikeOutput (
    'Release/net10.0/Supprocom.CSharp2CUDA.PackageTests.Lookalike.dll')
# Chains run at the same time, and the steps of one chain run in order. The value of an entry names
# the chains that must pass first. Attributed holds AttributedDisabledFirst, which builds the same
# project and must run before it.
$chains = [ordered]@{
    NoMarker = @()
    Manual = @()
    Generator = @()
    Attributed = @()
    Lookalike = @()
    GeneratedProject = @('Generator')
    GeneratedAttributed = @('Generator')
    Audit = @()
    MaintenanceContracts = @()
    AttributedDefault = @()
    Dedicated = @()
    StaleOutput = @()
    LookalikeAttributed = @('Lookalike')
    InvalidProjectPath = @()
    InvalidClassPath = @()
    CompileFailure = @()
}
$functions = @{}
foreach ($function in Get-ChildItem -Path 'function:' | Where-Object {
        $_.Name -match '^(Invoke|Assert)-|^Test-.+Chain$' }) {
    $functions[$function.Name] = $function.Definition
}
$variables = @{}
foreach ($name in @(
        'ExpectedBranch', 'ExpectedCommit', 'PackageVersion', 'evidenceRoot',
        'generatorAssembly', 'generatorOutput', 'hash', 'lookalikeAssembly', 'lookalikeOutput',
        'nugetPath', 'packageRoot', 'packagesRoot', 'repositoryRoot', 'runRoot', 'testsRoot')) {
    $variables[$name] = Get-Variable -Name $name -ValueOnly
}

$jobs = [ordered]@{}
$passed = @{}
$failures = [ordered]@{}
$throttle = 2 * [System.Environment]::ProcessorCount
try {
    while ($passed.Count + $failures.Count -lt $chains.Count) {
        foreach ($chain in $chains.Keys) {
            if ($jobs.Contains($chain) -or $failures.Contains($chain)) {
                continue
            }
            $failedNeed = @($chains[$chain] | Where-Object { $failures.Contains($_) })
            if ($failedNeed.Count -gt 0) {
                $failures[$chain] = "Case $chain did not run because $failedNeed failed."
                Write-Host $failures[$chain]
                continue
            }
            if (@($chains[$chain] | Where-Object { -not $passed.ContainsKey($_) }).Count) {
                continue
            }
            $jobs[$chain] = Start-ThreadJob -Name $chain -ThrottleLimit $throttle -ArgumentList @(
                $chain, $functions, $variables) -ScriptBlock {
                param($chain, $functions, $variables)

                $ErrorActionPreference = 'Stop'
                foreach ($entry in $functions.GetEnumerator()) {
                    Set-Item -Path "function:$($entry.Key)" -Value $entry.Value
                }
                foreach ($entry in $variables.GetEnumerator()) {
                    Set-Variable -Name $entry.Key -Value $entry.Value
                }
                $script:currentStep = 'setup'
                try {
                    & "Test-${chain}Chain"
                }
                catch {
                    throw "Case $chain, step ${script:currentStep}: $($_.Exception.Message)"
                }
            }
        }
        foreach ($chain in @($jobs.Keys)) {
            $job = $jobs[$chain]
            if ($passed.ContainsKey($chain) -or $failures.Contains($chain) -or
                $job.State -notin @('Completed', 'Failed', 'Stopped')) {
                continue
            }
            if ($job.State -eq 'Completed') {
                $passed[$chain] = $true
            }
            else {
                $failures[$chain] = $job.JobStateInfo.Reason.Message
                Write-Host $failures[$chain]
            }
        }
        Start-Sleep -Milliseconds 500
    }
}
finally {
    # Stopping a job ends the process that it started. This also runs on Ctrl+C.
    foreach ($job in $jobs.Values) {
        Stop-Job -Job $job
        Remove-Job -Job $job -Force
    }
}
if ($failures.Count -gt 0) {
    throw "Package build-integration checks failed:`n$($failures.Values -join "`n")"
}

$summaryPath = Join-Path $evidenceRoot 'summary.txt'
$summary = "Package SHA-256: $hash`nAll package build-integration checks passed.`n"
[System.IO.File]::WriteAllText($summaryPath, $summary)
Write-Output $summary.TrimEnd()
