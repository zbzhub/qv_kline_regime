param(
    [Parameter(Mandatory = $true)]
    [string]$InputDir,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [string]$Config = "",

    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
if (-not $Config) {
    $ProjectRoot = Split-Path -Parent $PSScriptRoot
    $Config = Join-Path $ProjectRoot "configs\default.toml"
}

$Arguments = @(
    "-m", "environment_features", "--config", $Config,
    "calculate",
    "--input-dir", $InputDir,
    "--output-dir", $OutputDir
)

& $Python @Arguments
exit $LASTEXITCODE
