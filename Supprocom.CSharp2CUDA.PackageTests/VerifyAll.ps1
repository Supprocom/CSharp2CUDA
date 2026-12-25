# Runs Verify.ps1, VerifyTool.ps1 and VerifySourceSuite.ps1 at the same time, each in its own
# process because each sets its own environment.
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
$common = @(
    '-PackageDirectory', $PackageDirectory,
    '-RunDirectory', $RunDirectory,
    '-PackageVersion', $PackageVersion
)
$checks = [ordered]@{
    'Verify.ps1' = @(
        '-ExpectedCommit', $ExpectedCommit,
        '-ExpectedBranch', $ExpectedBranch
    )
    'VerifyTool.ps1' = @()
    'VerifySourceSuite.ps1' = @(
        '-ResultsDirectory', (Join-Path $RunDirectory 'package-source-tests/trx')
    )
}

# This PowerShell, which may be running as pwsh or as "dotnet pwsh.dll".
$shell = (Get-Process -Id $PID).Path
$shellArguments = @()
if ([System.IO.Path]::GetFileNameWithoutExtension($shell) -eq 'dotnet') {
    $shellArguments = @(Join-Path $PSHOME 'pwsh.dll')
}
$running = [ordered]@{}
$failed = @()
try {
    foreach ($check in $checks.Keys) {
        $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
        $startInfo.FileName = $shell
        $startInfo.WorkingDirectory = (Get-Location).Path
        $startInfo.UseShellExecute = $false
        $startInfo.RedirectStandardOutput = $true
        $startInfo.RedirectStandardError = $true
        foreach ($argument in $shellArguments +
            @('-NoProfile', '-File', (Join-Path $PSScriptRoot $check)) + $common + $checks[$check]) {
            $startInfo.ArgumentList.Add($argument)
        }
        $process = [System.Diagnostics.Process]::Start($startInfo)
        $running[$check] = @{
            Process = $process
            Output = $process.StandardOutput.ReadToEndAsync()
            Error = $process.StandardError.ReadToEndAsync()
            Clock = [System.Diagnostics.Stopwatch]::StartNew()
        }
    }

    $waiting = @($running.Keys)
    while ($waiting.Count -gt 0) {
        Start-Sleep -Milliseconds 500
        foreach ($check in $waiting) {
            $run = $running[$check]
            if (-not $run.Process.HasExited) {
                continue
            }
            $run.Process.WaitForExit()
            Write-Host $run.Output.GetAwaiter().GetResult().TrimEnd()
            Write-Host $run.Error.GetAwaiter().GetResult().TrimEnd()
            Write-Host ('{0} returned {1} after {2:n0} seconds.' -f
                $check, $run.Process.ExitCode, $run.Clock.Elapsed.TotalSeconds)
            if ($run.Process.ExitCode -ne 0) {
                $failed += $check
            }
            $waiting = @($waiting | Where-Object { $_ -ne $check })
        }
    }
}
finally {
    foreach ($run in $running.Values) {
        if (-not $run.Process.HasExited) {
            $run.Process.Kill($true)
        }
    }
}
if ($failed.Count -gt 0) {
    throw "These package checks failed: $($failed -join ', ')."
}
