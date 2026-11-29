<#
.SYNOPSIS
    Sync LexSC raw data from the public Indian Supreme Court judgments bucket.

.DESCRIPTION
    For each configured year, mirrors into data\raw\:
      tar\year=YYYY\english\*.tar + *.index.json       (judgment PDFs, in tars)
      metadata\parquet\year=YYYY\metadata.parquet      (case metadata)
    Years / bucket / region / raw_dir come from configs\settings.yaml via
    lexsc.config (single source of truth); parameters override per run.
    Idempotent: `aws s3 sync` skips files already present with the same size
    and timestamp, so re-runs and interrupted runs are cheap.

    Data: CC-BY-4.0, public bucket, anonymous access (--no-sign-request).

.EXAMPLE
    .\scripts\download_data.ps1 -DryRun                     # show the plan only
    .\scripts\download_data.ps1                             # years from config
    .\scripts\download_data.ps1 -YearStart 2010 -YearEnd 2025
#>
[CmdletBinding()]
param(
    [int]$YearStart,
    [int]$YearEnd,
    [switch]$DryRun,        # print what would be transferred, download nothing
    [switch]$SkipMetadata   # judgments only
)

Set-StrictMode -Version Latest      # typo'd variables become errors
$ErrorActionPreference = "Stop"     # PowerShell errors are fatal
# NOTE: native programs (aws, uv) don't throw — we check $LASTEXITCODE.

function Write-Step([string]$Message) {
    Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Message)
}

# --- 0. Preflight -----------------------------------------------------------
foreach ($tool in "aws", "uv") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "'$tool' not found on PATH."
    }
}

$ProjectRoot = Split-Path -Parent $PSScriptRoot   # scripts\ -> project root
Push-Location $ProjectRoot
$exitCode = 0
try {
    # --- 1. Read config from Python (no duplicated values in this script) ---
    $py = "from lexsc.config import settings as s; d = s.data; " +
          "print('\t'.join(map(str, [d.s3_bucket, d.s3_region, d.year_start, d.year_end, d.raw_dir])))"
    $cfgOut = uv run python -c $py
    if ($LASTEXITCODE -ne 0) { throw "Could not load lexsc config (see error above)." }
    $bucket, $region, $cfgStart, $cfgEnd, $rawDir = ($cfgOut | Select-Object -Last 1) -split "`t"

    # Parameters override config for this run only.
    $ys = if ($PSBoundParameters.ContainsKey("YearStart")) { $YearStart } else { [int]$cfgStart }
    $ye = if ($PSBoundParameters.ContainsKey("YearEnd"))   { $YearEnd }   else { [int]$cfgEnd }
    if ($ye -lt $ys) { throw "YearEnd ($ye) < YearStart ($ys)." }

    $S3 = "s3://$bucket"
    $awsArgs = @("--no-sign-request", "--region", $region)
    if ($DryRun) { $awsArgs += "--dryrun" }

    Write-Step "Bucket  : $S3 ($region)"
    Write-Step "Years   : $ys..$ye"
    Write-Step "Raw dir : $rawDir"
    if ($DryRun) { Write-Step "DRY RUN - nothing will be downloaded" }

    $failures = New-Object System.Collections.Generic.List[string]

    # --- 2. Sync per year -----------------------------------------------------
    foreach ($y in $ys..$ye) {
        # ${y} braces: "$y:" would be parsed as a scope-qualified variable.
        Write-Step "Year ${y}: judgments (english)"
        $tarDir = Join-Path $rawDir "tar\year=$y\english"
        # *.tar (not just english.tar): the bucket splits big tars into
        # part-*.tar (seen in regional/), so be robust if english ever is.
        aws s3 sync "$S3/data/tar/year=$y/english/" $tarDir `
            --exclude "*" --include "*.tar" --include "*.index.json" @awsArgs
        if ($LASTEXITCODE -ne 0) {
            $failures.Add("tar ${y}: aws exit code $LASTEXITCODE")
        }
        elseif (-not $DryRun -and -not (Get-ChildItem $tarDir -Filter *.tar -ErrorAction SilentlyContinue)) {
            # sync on a missing prefix "succeeds" with nothing — catch that.
            $failures.Add("tar ${y}: no .tar files found after sync")
        }

        if (-not $SkipMetadata) {
            Write-Step "Year ${y}: metadata (parquet)"
            $metaDir = Join-Path $rawDir "metadata\parquet\year=$y"
            aws s3 sync "$S3/metadata/parquet/year=$y/" $metaDir `
                --exclude "*" --include "metadata.parquet" @awsArgs
            if ($LASTEXITCODE -ne 0) {
                $failures.Add("metadata ${y}: aws exit code $LASTEXITCODE")
            }
        }
    }

    # --- 3. Summary: what is on disk now --------------------------------------
    # @(...) forces an array even for 0 or 1 files (StrictMode-safe .Count).
    $files = @(
        Get-ChildItem $rawDir -Recurse -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Extension -in ".tar", ".json", ".parquet" } |
            Sort-Object FullName
    )
    if ($files.Count -gt 0) {
        $files | Format-Table -AutoSize `
            @{ Name = "File"; Expression = { $_.FullName.Substring($rawDir.Length).TrimStart("\", "/") } },
            @{ Name = "MiB";  Expression = { [math]::Round($_.Length / 1MB, 1) }; Align = "Right" }
        $totalGiB = [math]::Round((($files | Measure-Object Length -Sum).Sum) / 1GB, 2)
        Write-Step "Local raw data: $($files.Count) files, $totalGiB GiB"
    }
    else {
        Write-Step "Local raw data: no files yet"
    }
}
finally {
    Pop-Location   # always restore the caller's directory, even on error
}
exit $exitCode