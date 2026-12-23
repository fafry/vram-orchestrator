<#
.SYNOPSIS
    Uninstalls vram-orchestrator Scheduled Task and binary.
.DESCRIPTION
    Gracefully unloads any active model, stops and removes the Scheduled Task,
    and deletes the binary and launcher scripts. Preserves config.toml,
    vram_calibration.json, and logs unless -Purge is specified.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\vram-orchestrator",
    [string]$TaskName = "VramOrchestrator",
    [switch]$Purge
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Get-ConfigPort {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        return 8080
    }
    $content = Get-Content -LiteralPath $Path -Raw -ErrorAction SilentlyContinue
    if ($content -match '(?ms)\[server\].*?^\s*port\s*=\s*(\d+)') {
        return [int]$Matches[1]
    }
    return 8080
}

$InstalledExe = Join-Path $InstallDir "vram-orchestrator.exe"
$InstalledConfig = Join-Path $InstallDir "config.toml"
$Port = Get-ConfigPort -Path $InstalledConfig

Write-Host "Uninstalling vram-orchestrator:"
Write-Host "  InstallDir:  $InstallDir"
Write-Host "  TaskName:    $TaskName"
Write-Host "  Purge:       $Purge"

# 1. Gracefully request unload so GPU memory is released cleanly.
if ($PSCmdlet.ShouldProcess("http://127.0.0.1:$Port/admin/unload?force=true", "Request model unload")) {
    try {
        Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port/admin/unload?force=true" -TimeoutSec 3 | Out-Null
        Write-Host "Requested model unload."
    } catch {
        Write-Verbose "Orchestrator not responding on port $Port (already stopped?)."
    }
}

# 2. Stop and unregister Scheduled Task.
$existingTask = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existingTask) {
    if ($existingTask.State -eq "Running" -and $PSCmdlet.ShouldProcess($TaskName, "Stop Scheduled Task")) {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 500
    }
    if ($PSCmdlet.ShouldProcess($TaskName, "Unregister Scheduled Task")) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Removed Scheduled Task '$TaskName'."
    }
} else {
    Write-Host "Scheduled Task '$TaskName' not found."
}

# 3. Ensure orchestrator process from InstallDir is stopped (Job Object closes child llama-server.exe).
$procs = Get-Process -Name "vram-orchestrator" -ErrorAction SilentlyContinue |
    Where-Object {
        try { $_.Path -and $_.Path.Equals($InstalledExe, [System.StringComparison]::OrdinalIgnoreCase) }
        catch { $false }
    }
if ($procs) {
    if ($PSCmdlet.ShouldProcess($InstalledExe, "Stop running vram-orchestrator process")) {
        $procs | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 500
    }
}

# 4. Remove binary and launcher scripts (or whole directory with -Purge).
if ($Purge) {
    if (Test-Path -LiteralPath $InstallDir) {
        if ($PSCmdlet.ShouldProcess($InstallDir, "Delete entire installation directory including config and logs")) {
            Remove-Item -LiteralPath $InstallDir -Recurse -Force
            Write-Host "Purged '$InstallDir'."
        }
    }
} else {
    foreach ($file in @("vram-orchestrator.exe", "run.ps1", "run-hidden.vbs")) {
        $target = Join-Path $InstallDir $file
        if (Test-Path -LiteralPath $target) {
            if ($PSCmdlet.ShouldProcess($target, "Delete file")) {
                Remove-Item -LiteralPath $target -Force
            }
        }
    }
    Write-Host "Removed binary and launcher scripts. Preserved config.toml, vram_calibration.json, and logs in '$InstallDir'."
}

Write-Host "Uninstall complete."
