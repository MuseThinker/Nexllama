param(
    # llama.cpp release to fetch. The vendored `llama-cpp-sys-4` crate builds
    # this tree; it is not committed because it is third-party C/C++ source.
    [string]$Tag = "v1.1.1",
    [string]$Dest = (Join-Path (Split-Path -Parent $PSScriptRoot) "vendor\llama-cpp-sys-4\llama.cpp")
)

$ErrorActionPreference = "Stop"

if (Test-Path -LiteralPath (Join-Path $Dest "CMakeLists.txt")) {
    Write-Host "llama.cpp already present at $Dest"
    exit 0
}

$archive = Join-Path $env:TEMP "llama.cpp-$Tag.tar.gz"
if (-not (Test-Path -LiteralPath $archive)) {
    Write-Host "fetching llama.cpp $Tag"
    curl.exe -L --retry 5 --retry-delay 5 -o $archive "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$Tag"
    if ($LASTEXITCODE -ne 0) { throw "could not download llama.cpp $Tag" }
}

New-Item -ItemType Directory -Force -Path $Dest | Out-Null
tar.exe -xzf $archive -C $Dest --strip-components=1
if ($LASTEXITCODE -ne 0) { throw "could not extract llama.cpp $Tag" }

$cmake = Get-Content -LiteralPath (Join-Path $Dest "CMakeLists.txt") -Raw
$version = [regex]::Match($cmake, "LLAMA_VERSION_MAJOR (\d+)\)\s*set\(LLAMA_VERSION_MINOR (\d+)\)\s*set\(LLAMA_VERSION_PATCH (\d+)\)")
if (-not $version.Success) { throw "extracted tree has no LLAMA_VERSION in its CMakeLists.txt" }
Write-Host ("llama.cpp {0}.{1}.{2} at {3}" -f $version.Groups[1].Value, $version.Groups[2].Value, $version.Groups[3].Value, $Dest)
