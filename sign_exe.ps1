# Sign Local Forge binaries with a local code-signing certificate.
#
# For public releases use a real Authenticode certificate from a CA.
# A self-signed certificate is trusted only on machines where its public
# part is imported into Trusted Root / Trusted Publishers.

param(
    [string]$Subject = "CN=Local Forge Dev",
    [switch]$Trust,
    [switch]$TrustMachine,
    [switch]$Create
)

$ErrorActionPreference = "Stop"

if ($Create -or -not (Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert |
        Where-Object { $_.Subject -eq $Subject })) {
    Write-Host "[sign] creating self-signed code-signing certificate: $Subject"
    $cert = New-SelfSignedCertificate `
        -Type CodeSigningCert `
        -Subject $Subject `
        -KeyUsage DigitalSignature `
        -FriendlyName "Local Forge dev signing" `
        -CertStoreLocation Cert:\CurrentUser\My `
        -NotAfter (Get-Date).AddYears(5)
} else {
    $cert = Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert |
        Where-Object { $_.Subject -eq $Subject } |
        Sort-Object NotAfter -Descending |
        Select-Object -First 1
}

Write-Host "[sign] certificate: $($cert.Thumbprint) $($cert.Subject)"

if ($Trust) {
    $tmp = Join-Path $env:TEMP "local-forge-signing.cer"
    Export-Certificate -Cert $cert -FilePath $tmp | Out-Null
    Import-Certificate -CertStoreLocation Cert:\CurrentUser\Root -FilePath $tmp | Out-Null
    Import-Certificate -CertStoreLocation Cert:\CurrentUser\TrustedPublisher -FilePath $tmp | Out-Null
    Remove-Item $tmp -Force
    Write-Host "[sign] public certificate imported into CurrentUser Root/TrustedPublisher"
}

if ($TrustMachine) {
    $tmp = Join-Path $env:TEMP "local-forge-signing.cer"
    Export-Certificate -Cert $cert -FilePath $tmp | Out-Null
    certutil -addstore -f Root $tmp | Out-Null
    certutil -addstore -f TrustedPublisher $tmp | Out-Null
    Remove-Item $tmp -Force
    Write-Host "[sign] public certificate imported into LocalMachine Root/TrustedPublisher"
}

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$files = @(
    (Join-Path $root "Learning on CPU\local-forge.exe"),
    (Join-Path $root "Learning on CPU\target\release\local-forge.exe"),
    (Join-Path $root "llama_bin\llama-server.exe")
)

foreach ($f in $files) {
    if (-not (Test-Path $f)) {
        Write-Host "[sign] skip missing: $f"
        continue
    }
    try {
        $sig = Set-AuthenticodeSignature -FilePath $f -Certificate $cert `
            -HashAlgorithm SHA256 `
            -TimestampServer "http://timestamp.digicert.com"
        Write-Host "[sign] $f -> $($sig.Status)"
    } catch {
        Write-Host "[sign] failed: $f ($($_.Exception.Message))"
    }
}

foreach ($f in $files) {
    if (Test-Path $f) {
        Get-AuthenticodeSignature $f |
            Select-Object @{n = "File"; e = { Split-Path $_.Path -Leaf } }, Status, StatusMessage |
            Format-Table -AutoSize
    }
}
