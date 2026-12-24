<#
.SYNOPSIS
    Installs vram-orchestrator from GitHub Releases (no Rust toolchain required).
.DESCRIPTION
    Downloads the latest (or specified) Windows x64 release binary and SHA256SUMS.txt
    from GitHub Releases, verifies the SHA-256 checksum, gracefully stops any running
    instance, installs the executable into InstallDir, initializes config.toml from
    config.example.toml if missing, and optionally registers an interactive-session
    Scheduled Task for auto-start.

    Supports both remote execution:
      irm https://raw.githubusercontent.com/fafry/vram-orchestrator/main/scripts/install-release.ps1 | iex
    and local execution with parameters:
      .\scripts\install-release.ps1 -Version latest -InstallDir "$env:LOCALAPPDATA\vram-orchestrator" -NoAutoStart
#>
[CmdletBinding()]
param(
    [string]$Version = "latest",
    [string]$InstallDir = "",
    [switch]$NoAutoStart,
    [string]$TaskName = "VramOrchestrator"
)

& {
    Set-StrictMode -Version Latest
    $ErrorActionPreference = "Stop"

    $Repo = "fafry/vram-orchestrator"
    $AssetName = "vram-orchestrator-windows-x64.exe"
    $ChecksumsName = "SHA256SUMS.txt"

    if ([string]::IsNullOrWhiteSpace($InstallDir)) {
        $InstallDir = Join-Path $env:LOCALAPPDATA "vram-orchestrator"
    }

    # Ensure TLS 1.2 on older Windows PowerShell 5.1 hosts.
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    } catch {
        Write-Verbose "Could not update SecurityProtocol: $_"
    }

    if ($Version -ne "latest" -and $Version -notmatch '^v?\d+\.\d+\.\d+([\-+][A-Za-z0-9\.\-]+)?$') {
        throw "Invalid -Version format '$Version'. Expected 'latest' or semver (e.g. '0.9.3' or 'v0.9.3')."
    }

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

    function Get-ReleaseApiUrl {
        param(
            [string]$Repository,
            [string]$RequestedVersion
        )
        if ([string]::IsNullOrWhiteSpace($RequestedVersion) -or $RequestedVersion -eq "latest") {
            return "https://api.github.com/repos/$Repository/releases/latest"
        }
        $normalizedTag = if ($RequestedVersion.StartsWith("v")) { $RequestedVersion } else { "v$RequestedVersion" }
        return "https://api.github.com/repos/$Repository/releases/tags/$normalizedTag"
    }

    function Get-ExpectedSha256 {
        param(
            [string]$SumsFilePath,
            [string]$TargetAssetName
        )
        $lines = Get-Content -LiteralPath $SumsFilePath -Encoding ASCII
        foreach ($line in $lines) {
            if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
                $hash = $Matches[1].ToLowerInvariant()
                $file = $Matches[2].Trim()
                $leaf = [System.IO.Path]::GetFileName($file)
                if ($file.Equals($TargetAssetName, [System.StringComparison]::OrdinalIgnoreCase) -or
                    $leaf.Equals($TargetAssetName, [System.StringComparison]::OrdinalIgnoreCase)) {
                    return $hash
                }
            }
        }
        return $null
    }

    $apiHeaders = @{
        "User-Agent" = "vram-orchestrator-installer"
        "Accept"     = "application/vnd.github+json"
    }

    $apiUrl = Get-ReleaseApiUrl -Repository $Repo -RequestedVersion $Version
    Write-Host "Fetching release metadata from $apiUrl ..."
    $release = Invoke-RestMethod -Uri $apiUrl -Headers $apiHeaders -UseBasicParsing

    if (-not $release -or -not $release.tag_name) {
        throw "Failed to parse release metadata from '$apiUrl'."
    }
    $tag = [string]$release.tag_name

    $exeAsset = $release.assets | Where-Object { $_.name -eq $AssetName } | Select-Object -First 1
    $sumsAsset = $release.assets | Where-Object { $_.name -eq $ChecksumsName } | Select-Object -First 1

    if (-not $exeAsset -or -not $exeAsset.browser_download_url) {
        throw "Release '$tag' does not contain expected asset '$AssetName'."
    }
    if (-not $sumsAsset -or -not $sumsAsset.browser_download_url) {
        throw "Release '$tag' does not contain expected checksum file '$ChecksumsName'."
    }

    $TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vram-orchestrator-install-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $TempDir -Force | Out-Null

    try {
        $tmpExe = Join-Path $TempDir $AssetName
        $tmpSums = Join-Path $TempDir $ChecksumsName

        Write-Host "Downloading $AssetName ($tag) ..."
        Invoke-WebRequest -Uri $exeAsset.browser_download_url -OutFile $tmpExe -Headers @{ "User-Agent" = "vram-orchestrator-installer" } -UseBasicParsing

        Write-Host "Downloading $ChecksumsName ($tag) ..."
        Invoke-WebRequest -Uri $sumsAsset.browser_download_url -OutFile $tmpSums -Headers @{ "User-Agent" = "vram-orchestrator-installer" } -UseBasicParsing

        $expectedHash = Get-ExpectedSha256 -SumsFilePath $tmpSums -TargetAssetName $AssetName
        if (-not $expectedHash) {
            throw "Entry for '$AssetName' was not found in '$ChecksumsName'. Installation aborted."
        }

        $actualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $tmpExe).Hash.ToLowerInvariant()
        if ($actualHash -ne $expectedHash) {
            throw "SHA-256 verification FAILED for '$AssetName'. Expected: $expectedHash, Actual: $actualHash. Installation aborted."
        }
        Write-Host "SHA-256 verified OK: $actualHash"

        $LogsDir = Join-Path $InstallDir "logs"
        $InstalledExe = Join-Path $InstallDir "vram-orchestrator.exe"
        $InstalledConfig = Join-Path $InstallDir "config.toml"
        $LauncherPs1 = Join-Path $InstallDir "run.ps1"
        $LauncherVbs = Join-Path $InstallDir "run-hidden.vbs"
        $Port = Get-ConfigPort -Path $InstalledConfig

        # Gracefully stop any running orchestrator instance before replacing the binary.
        $existingTask = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        $runningProcs = @(Get-Process -Name "vram-orchestrator" -ErrorAction SilentlyContinue |
            Where-Object {
                try { $_.Path -and $_.Path.Equals($InstalledExe, [System.StringComparison]::OrdinalIgnoreCase) }
                catch { $false }
            })

        $wasRunning = ($existingTask -and $existingTask.State -eq "Running") -or $runningProcs.Count -gt 0
        if ($wasRunning) {
            Write-Host "Stopping running vram-orchestrator instance on port $Port ..."
            try {
                Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port/admin/unload?force=true" -TimeoutSec 3 -UseBasicParsing | Out-Null
                Write-Host "Sent graceful unload request to active instance."
            } catch {
                $statusCode = $null
                if ($_.Exception.Response -and $_.Exception.Response.StatusCode) {
                    $statusCode = [int]$_.Exception.Response.StatusCode
                }
                if ($statusCode -eq 401) {
                    Write-Host "/admin/unload returned 401 Unauthorized (api_key is configured); falling back to graceful task/process stop."
                } else {
                    Write-Verbose "Could not reach /admin/unload before stopping: $_"
                }
            }

            if ($existingTask -and $existingTask.State -eq "Running") {
                Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
                Start-Sleep -Milliseconds 700
            }

            $remainingProcs = @(Get-Process -Name "vram-orchestrator" -ErrorAction SilentlyContinue |
                Where-Object {
                    try { $_.Path -and $_.Path.Equals($InstalledExe, [System.StringComparison]::OrdinalIgnoreCase) }
                    catch { $false }
                })
            foreach ($proc in $remainingProcs) {
                try {
                    if ($proc.MainWindowHandle -ne [IntPtr]::Zero) {
                        $null = $proc.CloseMainWindow()
                    }
                } catch {
                    Write-Verbose "CloseMainWindow skipped: $_"
                }
            }
            if ($remainingProcs.Count -gt 0) {
                Start-Sleep -Milliseconds 800
                $stillRunning = @(Get-Process -Name "vram-orchestrator" -ErrorAction SilentlyContinue |
                    Where-Object {
                        try { $_.Path -and $_.Path.Equals($InstalledExe, [System.StringComparison]::OrdinalIgnoreCase) }
                        catch { $false }
                    })
                if ($stillRunning.Count -gt 0) {
                    $stillRunning | Stop-Process -Force -ErrorAction SilentlyContinue
                    Start-Sleep -Milliseconds 500
                }
            }
        }

        New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
        New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null

        Copy-Item -LiteralPath $tmpExe -Destination $InstalledExe -Force
        Write-Host "Installed binary: $InstalledExe ($tag)"

        $configCreated = $false
        if (-not (Test-Path -LiteralPath $InstalledConfig)) {
            $tmpConfig = Join-Path $TempDir "config.example.toml"
            $configUrls = @(
                "https://raw.githubusercontent.com/$Repo/$tag/config.example.toml",
                "https://raw.githubusercontent.com/$Repo/main/config.example.toml"
            )
            $downloadedConfig = $false
            foreach ($cfgUrl in $configUrls) {
                try {
                    Invoke-WebRequest -Uri $cfgUrl -OutFile $tmpConfig -Headers @{ "User-Agent" = "vram-orchestrator-installer" } -UseBasicParsing
                    $downloadedConfig = $true
                    break
                } catch {
                    Write-Verbose "Could not download config template from '$cfgUrl': $_"
                }
            }
            if ($downloadedConfig) {
                Copy-Item -LiteralPath $tmpConfig -Destination $InstalledConfig -Force
                $configCreated = $true
                Write-Host "Created starter config: $InstalledConfig"
            } else {
                Write-Warning "Could not download config.example.toml. Create '$InstalledConfig' manually from the repository."
            }
        } else {
            Write-Host "Keeping existing config: $InstalledConfig"
        }

        if (-not $NoAutoStart) {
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

            Set-Content -LiteralPath $LauncherPs1 -Value $RunPs1Content -Encoding UTF8
            Set-Content -LiteralPath $LauncherVbs -Value $RunVbsContent -Encoding ASCII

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

            Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Principal $Principal -Settings $Settings -Force | Out-Null
            Write-Host "Registered Scheduled Task '$TaskName' for user '$CurrentUser' (AtLogOn + 10s delay)."
            if ($wasRunning) {
                Start-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
                Write-Host "Restarted Scheduled Task '$TaskName' after upgrade."
            }
        } else {
            Write-Host "Skipping Scheduled Task registration (-NoAutoStart specified)."
        }

        Write-Host ""
        Write-Host "Installation complete ($tag)!"
        if ($configCreated) {
            Write-Host "Next step — edit these 2 lines in '$InstalledConfig':"
            Write-Host '  1) [backends] llama_cpp = "C:\\path\\to\\llama-server.exe"'
            Write-Host '  2) [[models]] path = "C:\\path\\to\\model.gguf"'
            Write-Host ""
        }
        Write-Host "Verify your setup with:"
        Write-Host "  `"$InstalledExe`" --config `"$InstalledConfig`" doctor"
        Write-Host "  (or 'vram-orchestrator doctor' if '$InstallDir' is in PATH)"
        if (-not $NoAutoStart) {
            Write-Host ""
            Write-Host "Start in the background now with:"
            Write-Host "  Start-ScheduledTask -TaskName `"$TaskName`""
        }
    } finally {
        if (Test-Path -LiteralPath $TempDir) {
            Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}
