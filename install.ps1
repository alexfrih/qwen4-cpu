# qwen4-cpu zero-friction native Windows x86_64 installer (pure CPU, 0 GPU, 0 Docker/WSL2 required)
# Usage:
#   irm https://raw.githubusercontent.com/alexfrih/qwen4-cpu/main/install.ps1 | iex
# Optional env vars:
#   $env:QWEN4_DIR, $env:QWEN4_PORT, $env:QWEN4_API_KEY, $env:QWEN4_VARIANT="base|swift", $env:QWEN4_LOW_RAM="1",
#   $env:QWEN4_FULL_VOCAB="1", $env:QWEN4_CODE_VOCAB="1", $env:QWEN4_PARALLEL="4", $env:QWEN4_DRAFT_MODEL="...",
#   $env:QWEN4_SPEC_AUTOTUNE="1", $env:QWEN4_ISA="avx2|avx2-vnni|avx512", $env:QWEN4_NO_START="1", $env:QWEN4_SKIP_WEIGHTS="1"
& {
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$RepoSlug    = if ($env:QWEN4_REPO)         { $env:QWEN4_REPO }         else { "alexfrih/qwen4-cpu" }
$ReleaseTag  = if ($env:QWEN4_RELEASE)      { $env:QWEN4_RELEASE }      else { "v1.2.0" }
$HfModelRepo = if ($env:QWEN4_HF_REPO)      { $env:QWEN4_HF_REPO }      else { "alexfrih/Qwen4-35B-A3B-GSQ3-CPU-GGUF" }
$HfNgramRepo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"

$InstallDir  = if ($env:QWEN4_DIR)          { $env:QWEN4_DIR }          else { Join-Path $env:LOCALAPPDATA "qwen4-cpu" }
$HostAddr    = if ($env:QWEN4_HOST)         { $env:QWEN4_HOST }         else { "127.0.0.1" }
$Port        = if ($env:QWEN4_PORT)         { $env:QWEN4_PORT }         else { "8080" }
$BackendPort = if ($env:QWEN4_BACKEND_PORT) { $env:QWEN4_BACKEND_PORT } else { "8081" }
$ApiKey      = if ($env:QWEN4_API_KEY)      { $env:QWEN4_API_KEY }      else { "" }
$Variant     = if ($env:QWEN4_VARIANT)      { $env:QWEN4_VARIANT.ToLowerInvariant() } else { "base" }
if ($Variant -ne "base" -and $Variant -ne "swift") {
    throw "[qwen4] Unknown QWEN4_VARIANT '$Variant' (expected: base or swift)."
}
$ModelPrefix = if ($Variant -eq "swift") { "Swift-Qwen4" } else { "Qwen4" }
$Shard1Name  = "$ModelPrefix-GSQ3-HCQ5-F32R-00001-of-00002.gguf"
$Shard2Name  = "$ModelPrefix-GSQ3-HCQ5-F32R-00002-of-00002.gguf"
$Shard1MinBytes = if ($Variant -eq "swift") { [int64]14133780704 } else { [int64]14133780768 }
$FullVocab    = if ($env:QWEN4_FULL_VOCAB -eq "1")    { $true } else { $false }
$CodeVocab    = if ($env:QWEN4_CODE_VOCAB -eq "1")    { $true } else { $false }
$Parallel     = if ($env:QWEN4_PARALLEL)              { $env:QWEN4_PARALLEL } else { "1" }
if ($Parallel -notmatch "^[1-9][0-9]*$") {
    throw "[qwen4] QWEN4_PARALLEL must be a positive integer (got '$Parallel')."
}
$DraftModel   = if ($env:QWEN4_DRAFT_MODEL)           { $env:QWEN4_DRAFT_MODEL } else { "" }
$SpecAutotune = if ($env:QWEN4_SPEC_AUTOTUNE -eq "1") { $true } else { $false }
$NoStart      = if ($env:QWEN4_NO_START -eq "1")      { $true } else { $false }
$SkipWeights  = if ($env:QWEN4_SKIP_WEIGHTS -eq "1")  { $true } else { $false }

if ([Environment]::Is64BitOperatingSystem -eq $false) {
    throw "[qwen4] 64-bit Windows (x86_64) is required."
}
if ($env:PROCESSOR_ARCHITECTURE -ne "AMD64" -and $env:PROCESSOR_ARCHITEW6432 -ne "AMD64") {
    throw "[qwen4] Prebuilt Windows binaries target x86_64 (detected $env:PROCESSOR_ARCHITECTURE)."
}

foreach ($tool in @("curl.exe", "tar.exe")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "[qwen4] Required Windows built-in tool '$tool' not found (Windows 10 1803+ / Windows 11 required)."
    }
}

# Detect RAM (GiB), CPU name, and safe ISA selection (AVX-512 VNNI+VBMI vs universal AVX2)
$RamBytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
$RamGb    = [int][Math]::Floor($RamBytes / 1GB)
$CpuInfo  = Get-CimInstance Win32_Processor | Select-Object -First 1
$CpuName  = ($CpuInfo.Name -replace "\s+", " ").Trim()
$Threads  = [Environment]::ProcessorCount

Add-Type -TypeDefinition @"
using System.Runtime.InteropServices;
public static class Qwen4CpuCheck {
    [DllImport("kernel32.dll")]
    public static extern bool IsProcessorFeaturePresent(int feature);
}
"@ -ErrorAction SilentlyContinue

$HasAvx512F = $false
try { $HasAvx512F = [Qwen4CpuCheck]::IsProcessorFeaturePresent(41) } catch {}

# Default to universal avx2.exe on Windows (works on all x86_64 CPUs 2014-2026 and outperformed
# avx512 under Win64 ABI on Intel Ice Lake in live tests; opt-in via $env:QWEN4_ISA="avx2-vnni" or "avx512").
$Isa = "avx2"
if ($env:QWEN4_ISA) {
    $ReqIsa = $env:QWEN4_ISA.ToLowerInvariant()
    if ($ReqIsa -eq "avx2" -or $ReqIsa -eq "avx2-vnni" -or $ReqIsa -eq "avx512") {
        $Isa = $ReqIsa
    } else {
        throw "[qwen4] Unknown QWEN4_ISA '$env:QWEN4_ISA' (expected: avx2, avx2-vnni, or avx512)."
    }
}
if ($Isa -eq "avx2-vnni" -and ($ReleaseTag -eq "v1.0.0" -or $ReleaseTag -eq "v1.1.0")) {
    $Isa = "avx2"
}

$LowRam = $false
if ($env:QWEN4_LOW_RAM -eq "1") {
    $LowRam = $true
} elseif ($env:QWEN4_LOW_RAM -ne "0" -and $RamGb -lt 15) {
    $LowRam = $true
}

New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir "bin"), (Join-Path $InstallDir "models"), (Join-Path $InstallDir "webui"), (Join-Path $InstallDir "assets"), (Join-Path $InstallDir "scripts") | Out-Null

Write-Host ""
Write-Host "  qwen4-cpu . Zero-Friction Native Windows Installer (0 GPU)"
Write-Host "  ---------------------------------------------------------"
Write-Host "  CPU / ISA   : $CpuName ($Threads threads, $Isa)"
Write-Host "  RAM         : $RamGb GiB"
Write-Host "  Install dir : $InstallDir"
Write-Host "  Variant     : $Variant ($Shard1Name)"
Write-Host "  Mode        : $(if ($LowRam) { 'Low-RAM (mmap experts + NVMe n-gram)' } else { 'Full RAM (GSQ3-HCQ5-F32R, 13.2 GiB)' })"
Write-Host "  ---------------------------------------------------------"
Write-Host ""

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("qwen4-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

function Invoke-CurlDownload($Url, $OutFile, [switch]$Resume, [hashtable]$Headers) {
    $argsList = @("-fsSL", "--retry", "3", "--retry-delay", "2")
    if ($Resume) { $argsList += @("-C", "-") }
    if ($Headers) {
        foreach ($k in $Headers.Keys) {
            $argsList += @("-H", "${k}: $($Headers[$k])")
        }
    }
    $argsList += @($Url, "-o", $OutFile)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & curl.exe @argsList
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($rc -ne 0) {
        throw "[qwen4] Download failed ($rc): $Url"
    }
}

function Verify-Sha256($FilePath, $ExpectedHash, $Label) {
    if (-not $ExpectedHash) { return }
    $actual = (Get-FileHash -Path $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $ExpectedHash.ToLowerInvariant()) {
        Remove-Item -Force -ErrorAction SilentlyContinue $FilePath
        throw "[qwen4] SHA-256 mismatch for $Label (got $actual, expected $ExpectedHash)"
    }
}

$ExpectedHashes = @{
    "v1.2.0:qwen4-server-windows-x86_64-avx2.exe"      = "ecbfcf1b341e8df63472e83dc867cebf5006a18bdeb69d8b49a0e699c13564e5"
    "v1.2.0:qwen4-server-windows-x86_64-avx2-vnni.exe" = "a4970225e889065964386104c09c585878802fbf805892b845704d4f8ad51bb5"
    "v1.2.0:qwen4-server-windows-x86_64-avx512.exe"    = "467e97ce0f0c55b35c5da452089c18c6967f02e77e571d9597dbf53ed4ab2d0f"
    "v1.1.0:qwen4-server-windows-x86_64-avx2.exe"      = "7a1fdeed7a49091c4734c88f6b051cf0282e353ac8ba02c97a841072d8edea88"
    "v1.1.0:qwen4-server-windows-x86_64-avx512.exe"    = "b8693a3de3b0e9e0034e7b8efc02159a905d30b026fbb2dba6f3298270c8a4e0"
    "v1.0.0:qwen4-server-windows-x86_64-avx2.exe"      = "859e621133893be10c6e35b159a598160e15b5cea6863a45ee1bff78c6bba139"
    "v1.0.0:qwen4-server-windows-x86_64-avx512.exe"    = "bef1d09820f9c544b0bc8ebf094db8944a2a61acdd8dcf52f20eda09164874ab"
    "python-3.12.8-embed-amd64.zip"                    = "8d3f33be9eb810f23c102f08475af2854e50484b8e4e06275e937be61ce3d2fb"
}

try {
    # 1. Fetch Web Chat, CLI, and assets from GitHub tarball (or QWEN4_LOCAL_REPO for offline testing)
    Write-Host "[1/4] Downloading qwen4-cpu app bundle..."
    $RepoSrc = ""
    if ($env:QWEN4_LOCAL_REPO -and (Test-Path $env:QWEN4_LOCAL_REPO)) {
        $RepoSrc = $env:QWEN4_LOCAL_REPO
    } else {
        $TarPath = Join-Path $TmpDir "repo.tar.gz"
        $ExtDir  = Join-Path $TmpDir "repo"
        New-Item -ItemType Directory -Force -Path $ExtDir | Out-Null
        if ($env:GITHUB_TOKEN) {
            Invoke-CurlDownload "https://api.github.com/repos/$RepoSlug/tarball/main" $TarPath -Headers @{
                "Authorization" = "Bearer $($env:GITHUB_TOKEN)"
                "Accept"        = "application/vnd.github+json"
            }
        } else {
            Invoke-CurlDownload "https://github.com/$RepoSlug/archive/refs/heads/main.tar.gz" $TarPath
        }
        & tar.exe -xzf $TarPath --strip-components=1 -C $ExtDir
        if ($LASTEXITCODE -ne 0) { throw "[qwen4] Failed to extract app bundle." }
        $RepoSrc = $ExtDir
    }
    Copy-Item -Recurse -Force (Join-Path $RepoSrc "webui\*") (Join-Path $InstallDir "webui")
    Copy-Item -Force (Join-Path $RepoSrc "assets\qwen4-cpu-mark.svg") (Join-Path $InstallDir "assets\")
    Copy-Item -Force (Join-Path $RepoSrc "assets\how-it-works.png") (Join-Path $InstallDir "assets\")
    Copy-Item -Force (Join-Path $RepoSrc "scripts\make_shortlist.py") (Join-Path $InstallDir "scripts\make_shortlist.py")
    Copy-Item -Force (Join-Path $RepoSrc "qwen4") (Join-Path $InstallDir "qwen4.py")

    # Ensure a real Python 3.9+ runtime (skip Windows Store stub; bundle 11 MB embeddable Python if needed)
    $PyExe = ""
    foreach ($cand in @("python.exe", "python3.exe")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -notmatch "WindowsApps") {
            $ver = & $cmd.Source -c "import sys; print(sys.version_info >= (3,9))" 2>$null
            if ($ver -eq "True") { $PyExe = $cmd.Source; break }
        }
    }
    if (-not $PyExe) {
        $LocalPy = Join-Path $InstallDir "py\python.exe"
        if (-not (Test-Path $LocalPy)) {
            Write-Host "[1/4] Installing portable Python 3.12 runtime (~11 MB)..."
            $PyZip = Join-Path $TmpDir "python-3.12.8-embed-amd64.zip"
            Invoke-CurlDownload "https://www.python.org/ftp/python/3.12.8/python-3.12.8-embed-amd64.zip" $PyZip
            Verify-Sha256 $PyZip $ExpectedHashes["python-3.12.8-embed-amd64.zip"] "python-3.12.8-embed-amd64.zip"
            $PyTmp = Join-Path $TmpDir "py"
            New-Item -ItemType Directory -Force -Path $PyTmp | Out-Null
            & tar.exe -xf $PyZip -C $PyTmp
            if ($LASTEXITCODE -ne 0) { throw "[qwen4] Failed to extract embeddable Python." }
            # Configure embeddable ._pth so sibling webui/ and root modules always import cleanly
            $PthFile = Get-ChildItem -Path $PyTmp -Filter "python*._pth" | Select-Object -First 1
            if ($PthFile) {
                Add-Content -Path $PthFile.FullName -Value "`r`n..`r`n..\webui" -Encoding Ascii
            }
            $PyDst = Join-Path $InstallDir "py"
            if (Test-Path $PyDst) { Remove-Item -Recurse -Force $PyDst }
            Move-Item $PyTmp $PyDst
        }
        $PyExe = $LocalPy
    }

    # 2. Download standalone zero-DLL Windows inference binary (SHA-256 verified + atomic swap)
    Write-Host "[2/4] Installing standalone Windows pure-CPU engine ($Isa, 0 DLLs)..."
    $AssetName = "qwen4-server-windows-x86_64-$Isa.exe"
    $SrvTmp    = Join-Path $InstallDir "bin\llama-server.new.$PID.exe"
    $SrvDst    = Join-Path $InstallDir "bin\llama-server.exe"

    if ($env:QWEN4_LOCAL_BINS -and (Test-Path (Join-Path $env:QWEN4_LOCAL_BINS $AssetName))) {
        Copy-Item -Force (Join-Path $env:QWEN4_LOCAL_BINS $AssetName) $SrvTmp
    } elseif ($env:GITHUB_TOKEN) {
        $rel = Invoke-RestMethod "https://api.github.com/repos/$RepoSlug/releases/tags/$ReleaseTag" -Headers @{
            "Authorization" = "Bearer $($env:GITHUB_TOKEN)"
            "Accept"        = "application/vnd.github+json"
        }
        $asset = $rel.assets | Where-Object { $_.name -eq $AssetName } | Select-Object -First 1
        if (-not $asset) { throw "[qwen4] Release asset $AssetName not found in $ReleaseTag." }
        Invoke-CurlDownload $asset.url $SrvTmp -Headers @{
            "Authorization" = "Bearer $($env:GITHUB_TOKEN)"
            "Accept"        = "application/octet-stream"
        }
    } else {
        Invoke-CurlDownload "https://github.com/$RepoSlug/releases/download/$ReleaseTag/$AssetName" $SrvTmp
    }

    $HashKey = "${ReleaseTag}:${AssetName}"
    if ($ExpectedHashes.ContainsKey($HashKey)) {
        Verify-Sha256 $SrvTmp $ExpectedHashes[$HashKey] $AssetName
    }
    $verProc = Start-Process -FilePath $SrvTmp -ArgumentList "--version" -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput (Join-Path $TmpDir "ver.out") `
        -RedirectStandardError  (Join-Path $TmpDir "ver.err")
    if ($verProc.ExitCode -ne 0) {
        Remove-Item -Force -ErrorAction SilentlyContinue $SrvTmp
        throw "[qwen4] Binary health check failed on this CPU ($Isa). Try: `$env:QWEN4_ISA='avx2'; irm ... | iex"
    }
    Move-Item -Force $SrvTmp $SrvDst

    # 3. Download pre-converted GSQ3-HCQ5-F32R (13.16 GiB) + n-gram table (20.27 GiB) + shortlists (zero symlinks)
    if ($SkipWeights) {
        Write-Host "[3/4] Skipping weight download (QWEN4_SKIP_WEIGHTS=1)."
    } else {
        Write-Host "[3/4] Downloading pre-converted GSQ3-HCQ5-F32R (13.2 GiB) + n-gram table (20.3 GiB)..."
        foreach ($sl in @(
            @{ Name = "qwen4_sl_16k.bin";        Min = 65540;  Url = "https://huggingface.co/$HfModelRepo/resolve/main/qwen4_sl_16k.bin" },
            @{ Name = "qwen4_sl_latin_pure.bin"; Min = 568836; Url = "https://huggingface.co/$HfModelRepo/resolve/main/qwen4_sl_latin_pure.bin" }
        )) {
            $dst = Join-Path $InstallDir $sl.Name
            if ((Test-Path $dst) -and ((Get-Item $dst).Length -ge $sl.Min)) { continue }
            $part = "$dst.part"
            Invoke-CurlDownload $sl.Url $part
            if ((Get-Item $part).Length -lt $sl.Min) { throw "[qwen4] Short read for $($sl.Name)" }
            Move-Item -Force $part $dst
        }

        $Shard2Dst = Join-Path $InstallDir ("models\" + $Shard2Name)
        if (-not (Test-Path $Shard2Dst)) {
            foreach ($sib in @("Qwen4-GSQ3-HCQ5-F32R-00002-of-00002.gguf", "Swift-Qwen4-GSQ3-HCQ5-F32R-00002-of-00002.gguf", "Qwen4-35B-A3B-ngram-Q8_0.gguf")) {
                $cand = Join-Path $InstallDir ("models\" + $sib)
                if ($cand -ne $Shard2Dst -and (Test-Path $cand) -and ((Get-Item $cand).Length -ge [int64]21760487616)) {
                    try {
                        New-Item -ItemType HardLink -Path $Shard2Dst -Target $cand | Out-Null
                        Write-Host "  [reused] linked $Shard2Name -> $sib (0 GiB re-download)"
                    } catch {}
                    break
                }
            }
        }

        foreach ($f in @(
            @{ Name = $Shard1Name; MinBytes = $Shard1MinBytes; Url = "https://huggingface.co/$HfModelRepo/resolve/main/$Shard1Name" },
            @{ Name = $Shard2Name; MinBytes = [int64]21760487616; Url = "https://huggingface.co/$HfNgramRepo/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" }
        )) {
            $dst = Join-Path $InstallDir ("models\" + $f.Name)
            if ((Test-Path $dst) -and ((Get-Item $dst).Length -ge $f.MinBytes)) {
                $gib = [Math]::Round((Get-Item $dst).Length / 1GB, 2)
                Write-Host "  [cached] $($f.Name) ($gib GiB)"
                continue
            }
            $part = "$dst.part"
            Write-Host "  [dl] $($f.Name) (resumable via curl.exe)..."
            $prevEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            & curl.exe -fSL --retry 5 --retry-delay 3 -C - --progress-bar $f.Url -o $part
            $rc = $LASTEXITCODE
            $ErrorActionPreference = $prevEap
            if ($rc -ne 0) { throw "[qwen4] Download failed for $($f.Name)" }
            Move-Item -Force $part $dst
        }
    }

    # 4. Install qwen4.cmd wrapper & add %LOCALAPPDATA%\qwen4-cpu to User PATH
    Write-Host "[4/4] Installing 'qwen4' command..."
    $CmdPath = Join-Path $InstallDir "qwen4.cmd"
    $CmdBody = "@echo off`r`n`"$PyExe`" `"%~dp0qwen4.py`" %*`r`n"
    Set-Content -Path $CmdPath -Value $CmdBody -Encoding Ascii

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $UserPath) { $UserPath = "" }
    $PathParts = $UserPath -split ";" | Where-Object { $_ }
    if ($PathParts -notcontains $InstallDir) {
        [Environment]::SetEnvironmentVariable("Path", (($PathParts + $InstallDir) -join ";"), "User")
    }
    if (($env:Path -split ";") -notcontains $InstallDir) {
        $env:Path = "$InstallDir;$env:Path"
    }
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpDir
}

Write-Host ""
Write-Host "[qwen4] Installed cleanly to $InstallDir!"
if ($NoStart) {
    Write-Host "[qwen4] Launch anytime with: qwen4 start --variant $Variant --open"
    return
}

$StartArgs = @((Join-Path $InstallDir "qwen4.py"), "start", "--variant", $Variant, "--host", $HostAddr, "--port", $Port, "--backend-port", $BackendPort, "--open")
if ($ApiKey)       { $StartArgs += @("--api-key", $ApiKey) }
if ($LowRam)       { $StartArgs += "--low-ram" }
if ($FullVocab)    { $StartArgs += "--full-vocab" }
if ($CodeVocab)    { $StartArgs += "--code-vocab" }
if ([int]$Parallel -gt 1) { $StartArgs += @("--parallel", $Parallel) }
if ($DraftModel)   { $StartArgs += @("--draft-model", $DraftModel) }
if ($SpecAutotune) { $StartArgs += "--spec-autotune" }
& $PyExe @StartArgs
}
