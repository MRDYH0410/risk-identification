Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$expectedRoot = "C:\MRDYH\paper\risk identification\code\pythonProject - Copy\long_horizon_comparsion"
$expectedArchiveDir = "C:\MRDYH\paper\risk identification\code\document\codex third round"
$expectedSnapshot = "C:\MRDYH\paper\risk identification\code\pythonProject - Copy\_frozen_snapshots\RQ2_FROZEN_20260725.zip"

$root = (Resolve-Path -LiteralPath $expectedRoot).Path
$archiveDir = (Resolve-Path -LiteralPath $expectedArchiveDir).Path
$snapshot = (Resolve-Path -LiteralPath $expectedSnapshot).Path
if (-not $root.Equals($expectedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Resolved RQ2 root does not match the expected package."
}
if (-not $archiveDir.Equals($expectedArchiveDir, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Resolved archive directory does not match the expected directory."
}

$legacyCodeNames = @(
    "build_call_finbert_embeddings.py",
    "build_landmark_panel.py",
    "build_reports.py",
    "evaluate_lead_time.py",
    "make_splits.py",
    "plot_complementarity_results.py",
    "plot_coverage_aware_results.py",
    "plot_results.py",
    "run_complementarity_pipeline.py",
    "run_complementarity_test.py",
    "run_coverage_aware_models.py",
    "run_coverage_aware_pipeline.py",
    "run_models.py",
    "run_pipeline.py",
    "smoke_test.py",
    "smoke_test_complementarity.py",
    "smoke_test_coverage_aware.py"
)

$targetFiles = [System.Collections.Generic.List[System.IO.FileInfo]]::new()
$targetCategories = @{}

function Add-TargetFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Category
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return
    }
    $file = Get-Item -LiteralPath $Path
    if (-not $file.FullName.StartsWith(
        $root + [System.IO.Path]::DirectorySeparatorChar,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw "Refusing target outside the RQ2 package: $($file.FullName)"
    }
    if (-not $targetCategories.ContainsKey($file.FullName)) {
        $targetFiles.Add($file)
        $targetCategories[$file.FullName] = $Category
    }
}

foreach ($name in $legacyCodeNames) {
    Add-TargetFile -Path (Join-Path $root $name) -Category "legacy_code"
}

$reportsDir = Join-Path $root "reports"
if (Test-Path -LiteralPath $reportsDir -PathType Container) {
    Get-ChildItem -LiteralPath $reportsDir -File |
        Where-Object { $_.Name -ne "RQ2_FactSet_Supplement_Search_Manifest.xlsx" } |
        ForEach-Object {
            Add-TargetFile -Path $_.FullName -Category "legacy_report"
        }
}

$figuresRoot = Join-Path $root "figures_output"
Get-ChildItem -LiteralPath $figuresRoot -File | ForEach-Object {
    Add-TargetFile -Path $_.FullName -Category "legacy_figure"
}
$legacyFigureDirs = @(
    (Join-Path $figuresRoot "_obsolete_previous"),
    (Join-Path $figuresRoot "coverage_aware"),
    (Join-Path $figuresRoot "complementarity")
)
foreach ($directory in $legacyFigureDirs) {
    if (Test-Path -LiteralPath $directory -PathType Container) {
        Get-ChildItem -LiteralPath $directory -Recurse -File | ForEach-Object {
            Add-TargetFile -Path $_.FullName -Category "legacy_figure"
        }
    }
}

$intermediateRoot = Join-Path $root "output\intermediate"
$legacyIntermediateNames = @(
    "call_finbert_embeddings.csv.gz",
    "call_finbert_embeddings.csv.summary.json",
    "company_grouped_splits.csv",
    "company_grouped_splits.summary.json",
    "landmark_panel.csv.gz",
    "landmark_panel.csv.summary.json",
    "split_summary.csv"
)
foreach ($name in $legacyIntermediateNames) {
    Add-TargetFile -Path (Join-Path $intermediateRoot $name) -Category "legacy_intermediate"
}

Add-TargetFile `
    -Path (Join-Path $root "output\predictions_outer_validation.csv.gz") `
    -Category "legacy_prediction"

$coverageRoot = Join-Path $root "output\coverage_aware"
$legacyCoverageNames = @(
    "coverage_aware_conclusion.json",
    "coverage_aware_run.json",
    "predictions_company_held_out.csv.gz"
)
foreach ($name in $legacyCoverageNames) {
    Add-TargetFile -Path (Join-Path $coverageRoot $name) -Category "legacy_coverage_output"
}
$complementarityOutputDir = Join-Path $coverageRoot "complementarity"
if (Test-Path -LiteralPath $complementarityOutputDir -PathType Container) {
    Get-ChildItem -LiteralPath $complementarityOutputDir -Recurse -File |
        ForEach-Object {
            Add-TargetFile -Path $_.FullName -Category "legacy_complementarity_output"
        }
}

$tablesRoot = Join-Path $root "output\tables"
Get-ChildItem -LiteralPath $tablesRoot -File |
    Where-Object { -not $_.Name.StartsWith("factset_", [System.StringComparison]::OrdinalIgnoreCase) } |
    ForEach-Object {
        Add-TargetFile -Path $_.FullName -Category "legacy_table"
    }

Add-Type -AssemblyName System.IO.Compression.FileSystem
$snapshotZip = [System.IO.Compression.ZipFile]::OpenRead($snapshot)
try {
    $snapshotEntries = [System.Collections.Generic.HashSet[string]]::new(
        [System.StringComparer]::OrdinalIgnoreCase
    )
    foreach ($entry in $snapshotZip.Entries) {
        [void]$snapshotEntries.Add($entry.FullName)
    }
    foreach ($file in $targetFiles) {
        if ($file.Length -gt 25MB) {
            $relative = $file.FullName.Substring($root.Length + 1)
            $snapshotEntry = "long_horizon_comparsion\$relative"
            if (-not $snapshotEntries.Contains($snapshotEntry)) {
                throw "Large target is absent from the frozen recovery snapshot: $relative"
            }
        }
    }
}
finally {
    $snapshotZip.Dispose()
}

$manifestPath = Join-Path $archiveDir "RQ2_Legacy_Deletion_Manifest_20260726.csv"
$zipPath = Join-Path $archiveDir "RQ2_Legacy_Code_Reports_Outputs_20260726.zip"
if (Test-Path -LiteralPath $manifestPath) {
    throw "Manifest already exists; refusing to overwrite: $manifestPath"
}
if (Test-Path -LiteralPath $zipPath) {
    throw "Archive already exists; refusing to overwrite: $zipPath"
}

$records = foreach ($file in $targetFiles | Sort-Object FullName) {
    $relative = $file.FullName.Substring($root.Length + 1)
    [PSCustomObject]@{
        relative_path = $relative
        category = $targetCategories[$file.FullName]
        bytes = $file.Length
        sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
        archived_in_lightweight_zip = ($file.Length -le 25MB)
        recovery_snapshot = $snapshot
    }
}
$records | Export-Csv -LiteralPath $manifestPath -NoTypeInformation -Encoding UTF8

$zipStream = [System.IO.File]::Open(
    $zipPath,
    [System.IO.FileMode]::CreateNew,
    [System.IO.FileAccess]::ReadWrite,
    [System.IO.FileShare]::None
)
$archive = [System.IO.Compression.ZipArchive]::new(
    $zipStream,
    [System.IO.Compression.ZipArchiveMode]::Create,
    $false
)
try {
    foreach ($file in $targetFiles | Where-Object { $_.Length -le 25MB }) {
        $relative = $file.FullName.Substring($root.Length + 1).Replace("\", "/")
        $entry = $archive.CreateEntry(
            $relative,
            [System.IO.Compression.CompressionLevel]::Optimal
        )
        $sourceStream = $file.OpenRead()
        $entryStream = $entry.Open()
        try {
            $sourceStream.CopyTo($entryStream)
        }
        finally {
            $entryStream.Dispose()
            $sourceStream.Dispose()
        }
    }
}
finally {
    $archive.Dispose()
    $zipStream.Dispose()
}

foreach ($file in $targetFiles | Sort-Object FullName -Descending) {
    Remove-Item -LiteralPath $file.FullName -Force
}

$directoriesToRemove = @(
    $complementarityOutputDir,
    $legacyFigureDirs[0],
    $legacyFigureDirs[1],
    $legacyFigureDirs[2],
    (Join-Path $root "__pycache__")
)
foreach ($directory in $directoriesToRemove) {
    if (Test-Path -LiteralPath $directory -PathType Container) {
        $resolvedDirectory = (Resolve-Path -LiteralPath $directory).Path
        if (-not $resolvedDirectory.StartsWith(
            $root + [System.IO.Path]::DirectorySeparatorChar,
            [System.StringComparison]::OrdinalIgnoreCase
        )) {
            throw "Refusing directory removal outside the RQ2 package: $resolvedDirectory"
        }
        Remove-Item -LiteralPath $resolvedDirectory -Recurse -Force
    }
}

[PSCustomObject]@{
    deleted_files = $targetFiles.Count
    deleted_bytes = ($records | Measure-Object -Property bytes -Sum).Sum
    manifest = $manifestPath
    lightweight_archive = $zipPath
    lightweight_archive_sha256 = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash
    frozen_snapshot = $snapshot
    frozen_snapshot_sha256 = (Get-FileHash -LiteralPath $snapshot -Algorithm SHA256).Hash
}
