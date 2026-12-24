<#
.SYNOPSIS
    Installs vram-orchestrator as a hidden interactive-session Windows Scheduled Task.
.DESCRIPTION
    Copies the release binary and config into InstallDir, creates a zero-console launcher
    with log rotation, and registers an AtLogOn Scheduled Task (LogonType Interactive) so
    NVML accurately sees desktop WDDM graphics processes.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\vram-orchestrator",
    [string]$ConfigSource = ".\config.toml",
    [string]$TaskName = "VramOrchestrator",
    [switch]$ForceConfig,
    [switch]$StartNow
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Get-ConfigPort {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        return 8080
    }
    $inServer = $false
    foreach ($rawLine in (Get-Content -LiteralPath $Path -ErrorAction SilentlyContinue)) {
        $line = ($rawLine -replace '#.*$', '').Trim()
        if (-not $line) { continue }
        if ($line -match '^\[([^\]]+)\]$') {
            $inServer = $Matches[1].Trim().Equals("server", [System.StringComparison]::OrdinalIgnoreCase)
            continue
        }
        if ($inServer -and $line -match '^port\s*=\s*(\d+)$') {
            return [int]$Matches[1]
        }
    }
    return 8080
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BinarySource = Join-Path $RepoRoot "target\release\vram-orchestrator.exe"
$ExampleConfig = Join-Path $RepoRoot "config.example.toml"

if (-not (Test-Path -LiteralPath $BinarySource)) {
    throw "Release binary not found at '$BinarySource'. Run 'cargo build --release' first."
}

$ResolvedConfigSource = $null
$UsingExampleConfig = $false
if (Test-Path -LiteralPath $ConfigSource) {
    $ResolvedConfigSource = (Resolve-Path -LiteralPath $ConfigSource).Path
} elseif (Test-Path -LiteralPath $ExampleConfig) {
    $ResolvedConfigSource = $ExampleConfig
    $UsingExampleConfig = $true
} else {
    throw "Neither '$ConfigSource' nor '$ExampleConfig' was found."
}

$LogsDir = Join-Path $InstallDir "logs"
$InstalledExe = Join-Path $InstallDir "vram-orchestrator.exe"
$InstalledConfig = Join-Path $InstallDir "config.toml"
$LauncherPs1 = Join-Path $InstallDir "run.ps1"
$LauncherVbs = Join-Path $InstallDir "run-hidden.vbs"
$Port = Get-ConfigPort -Path $(if (Test-Path -LiteralPath $InstalledConfig) { $InstalledConfig } else { $ResolvedConfigSource })

Write-Host "Installing vram-orchestrator:"
Write-Host "  Source exe:  $BinarySource"
Write-Host "  InstallDir:  $InstallDir"
Write-Host "  TaskName:    $TaskName"
Write-Host "  ConfigPort:  $Port"

# 1. Stop existing task/process gently so the executable is not locked.
$existingTask = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existingTask -and $existingTask.State -eq "Running") {
    if ($PSCmdlet.ShouldProcess($TaskName, "Unload model and stop running scheduled task")) {
        try {
            Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port/admin/unload?force=true" -TimeoutSec 3 | Out-Null
            Write-Host "Sent graceful unload request to active instance."
        } catch {
            $statusCode = $null
            if ($_.Exception.Response -and $_.Exception.Response.StatusCode) {
                $statusCode = [int]$_.Exception.Response.StatusCode
            }
            if ($statusCode -eq 401) {
                Write-Host "/admin/unload returned 401 Unauthorized (api_key is configured); falling back to graceful task stop."
            } else {
                Write-Verbose "Could not reach /admin/unload before stopping: $_"
            }
        }
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 700
    }
}

$runningProcs = Get-Process -Name "vram-orchestrator" -ErrorAction SilentlyContinue |
    Where-Object {
        try { $_.Path -and $_.Path.Equals($InstalledExe, [System.StringComparison]::OrdinalIgnoreCase) }
        catch { $false }
    }
if ($runningProcs) {
    if ($PSCmdlet.ShouldProcess($InstalledExe, "Stop existing vram-orchestrator process")) {
        foreach ($proc in $runningProcs) {
            try {
                $proc | Stop-Process -Force -ErrorAction SilentlyContinue
                $null = $proc.WaitForExit(5000)
            } catch {
                Write-Verbose "WaitForExit skipped: $_"
            }
        }
        # Verify executable file lock is released before overwriting.
        for ($i = 0; $i -lt 10; $i++) {
            try {
                $fs = [System.IO.File]::Open($InstalledExe, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
                $fs.Close()
                break
            } catch {
                Start-Sleep -Milliseconds 200
            }
        }
    }
}

# 2. Create directories and copy binary/config.
if ($PSCmdlet.ShouldProcess($InstallDir, "Create installation and logs directories")) {
    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
}

if ($PSCmdlet.ShouldProcess($InstalledExe, "Copy release binary")) {
    Copy-Item -LiteralPath $BinarySource -Destination $InstalledExe -Force
}

$ShouldCopyConfig = (-not (Test-Path -LiteralPath $InstalledConfig)) -or $ForceConfig
if ($ShouldCopyConfig) {
    if ($PSCmdlet.ShouldProcess($InstalledConfig, "Copy configuration from '$ResolvedConfigSource'")) {
        Copy-Item -LiteralPath $ResolvedConfigSource -Destination $InstalledConfig -Force
        if ($UsingExampleConfig) {
            Write-Warning "Copied config.example.toml because '$ConfigSource' was not found. Edit '$InstalledConfig' with real paths to llama-server.exe and your .gguf models."
        }
    }
} else {
    Write-Host "Keeping existing config: $InstalledConfig (use -ForceConfig to overwrite)."
}

# 3. Write hidden launcher scripts (log rotation + stdout/stderr capture, zero console flash).
$RunPs1Content = @'
$ErrorActionPreference = "Continue"
$InstallDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogsDir = Join-Path $InstallDir "logs"
$Exe = Join-Path $InstallDir "vram-orchestrator.exe"
$Cfg = Join-Path $InstallDir "config.toml"
$LogFile = Join-Path $LogsDir "vram-orchestrator.log"
$PrevLog = Join-Path $LogsDir "vram-orchestrator.prev.log"
$CrashLog = Join-Path $LogsDir "vram-orchestrator.crash.log"

New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
if (Test-Path -LiteralPath $LogFile) {
    Move-Item -LiteralPath $LogFile -Destination $PrevLog -Force -ErrorAction SilentlyContinue
}

$env:RUST_LOG = if ($env:RUST_LOG) { $env:RUST_LOG } else { "info" }
Set-Location -LiteralPath $InstallDir
& $Exe --config $Cfg serve --tray --log-file $LogFile 2>> $CrashLog
exit $LASTEXITCODE
'@

$RunVbsContent = @'
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
psScript = scriptDir & "\run.ps1"
psExe = shell.ExpandEnvironmentStrings("%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe")
cmd = """" & psExe & """ -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File """ & psScript & """"
exitCode = shell.Run(cmd, 0, True)
WScript.Quit exitCode
'@

if ($PSCmdlet.ShouldProcess($LauncherPs1, "Write hidden launcher with log rotation")) {
    Set-Content -LiteralPath $LauncherPs1 -Value $RunPs1Content -Encoding UTF8
    Set-Content -LiteralPath $LauncherVbs -Value $RunVbsContent -Encoding ASCII
}

# 4. Register interactive-session Scheduled Task at user logon (10s delay).
$CurrentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$WscriptExe = Join-Path $env:SystemRoot "System32\wscript.exe"
$Action = New-ScheduledTaskAction -Execute $WscriptExe -Argument "//B //Nologo `"$LauncherVbs`"" -WorkingDirectory $InstallDir
$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $CurrentUser
$Trigger.Delay = "PT10S"
$Principal = New-ScheduledTaskPrincipal -UserId $CurrentUser -LogonType Interactive -RunLevel Limited
$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew

if ($PSCmdlet.ShouldProcess($TaskName, "Register interactive Scheduled Task (AtLogOn + 10s delay)")) {
    Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Principal $Principal -Settings $Settings -Force | Out-Null
    Write-Host "Registered Scheduled Task '$TaskName' for user '$CurrentUser'."
}

# 5. Optional immediate start and /health check.
if ($StartNow) {
    $FinalPort = Get-ConfigPort -Path $InstalledConfig
    if ($PSCmdlet.ShouldProcess($TaskName, "Start Scheduled Task and verify /health on port $FinalPort")) {
        Start-ScheduledTask -TaskName $TaskName
        $Healthy = $false
        for ($i = 0; $i -lt 20; $i++) {
            Start-Sleep -Milliseconds 500
            try {
                $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$FinalPort/health" -TimeoutSec 2
                if ($resp.status -eq "ok") {
                    Write-Host "Health check OK: http://127.0.0.1:$FinalPort/health"
                    $Healthy = $true
                    break
                }
            } catch {
                # Still starting up.
            }
        }
        if (-not $Healthy) {
            Write-Warning "Task started, but /health did not respond within 10s. Check '$LogsDir\vram-orchestrator.log'."
        }
    }
}

Write-Host "Installation complete."
