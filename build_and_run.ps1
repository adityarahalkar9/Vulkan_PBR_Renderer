[CmdletBinding()]
param(
    [ValidateSet("Debug","Release","RelWithDebInfo")] [string]$Config = "Release",
    [string]$VcpkgRoot = $env:VCPKG_ROOT,
    [string[]]$RendererArgs = @()
)
$ErrorActionPreference = "Stop"
if (!$VcpkgRoot) {
    $command = Get-Command vcpkg -ErrorAction Stop
    $VcpkgRoot = Split-Path $command.Source
}
$toolchain = Join-Path $VcpkgRoot "scripts/buildsystems/vcpkg.cmake"
if (!(Test-Path $toolchain)) { throw "Set VCPKG_ROOT to the directory containing scripts/buildsystems/vcpkg.cmake" }
$build = Join-Path $PSScriptRoot "out/native/$Config"
cmake -S $PSScriptRoot -B $build "-DCMAKE_TOOLCHAIN_FILE=$toolchain" "-DCMAKE_BUILD_TYPE=$Config"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
cmake --build $build --config $Config
if ($LASTEXITCODE) { exit $LASTEXITCODE }
ctest --test-dir $build -C $Config --output-on-failure
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& (Join-Path $build "bin/$Config/VulkanPBR.exe") @RendererArgs
exit $LASTEXITCODE
