#Requires -Version 7.2
# Package the CPU runtime beside the application, before signing or creating
# its installer. This build-time step never runs inside an installed Plugin.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Destination,
    [string]$Archive
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$version = '1.31.1'
$architecture = [System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture
if ($IsWindows -and $architecture -eq 'X64') {
    $platform = 'win-x64'
    $library = 'onnxruntime.dll'
    $digest = '5869e26bb25314375f2d5ef1877e3ea06b1543d6c710e6e4a1ec2f7177ab4b2c'
} elseif ($IsLinux -and $architecture -eq 'X64') {
    $platform = 'linux-x64'
    $library = 'libonnxruntime.so'
    $digest = 'c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9'
} elseif ($IsMacOS -and $architecture -eq 'Arm64') {
    $platform = 'osx-arm64'
    $library = 'libonnxruntime.dylib'
    $digest = '2e1344a1926ee50eb25b38153cb6992c3567515aef0e677a1a520a1798896d6f'
} else {
    throw "No tested ONNX Runtime archive for this OS and architecture ($architecture)"
}

$name = "onnxruntime-$platform-$version"
$file = if ($IsWindows) { "$name.zip" } else { "$name.tgz" }
$tempRoot = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath())
$temp = Join-Path $tempRoot ([System.IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $temp | Out-Null
try {
    if (-not $Archive) {
        $Archive = Join-Path $temp $file
        $uri = "https://github.com/microsoft/onnxruntime/releases/download/v$version/$file"
        Invoke-WebRequest -Uri $uri -OutFile $Archive -MaximumRetryCount 2
    }
    if ((Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash -ne $digest) {
        throw "ONNX Runtime archive failed SHA-256 verification for $file"
    }
    if ($IsWindows) {
        Expand-Archive -LiteralPath $Archive -DestinationPath $temp -Force
    } else {
        tar -xzf $Archive -C $temp
        if ($LASTEXITCODE -ne 0) { throw "Unable to unpack $file" }
    }
    $source = Join-Path $temp $name
    $out = New-Item -ItemType Directory -Path $Destination -Force
    $runtime = Join-Path $out.FullName $library
    # Follow the shared-library symlink in the Linux and macOS archives.
    [System.IO.File]::Copy((Join-Path $source "lib/$library"), $runtime, $true)
    foreach ($notice in 'LICENSE', 'ThirdPartyNotices.txt') {
        Copy-Item -LiteralPath (Join-Path $source $notice) -Destination (Join-Path $out.FullName "onnxruntime-$notice")
    }
    Write-Output $runtime
} finally {
    $resolved = (Resolve-Path -LiteralPath $temp).ProviderPath
    if ([System.IO.Path]::TrimEndingDirectorySeparator($tempRoot) -eq [System.IO.Path]::GetDirectoryName($resolved)) {
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
