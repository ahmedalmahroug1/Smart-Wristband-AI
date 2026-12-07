<# Windows USB serial bridge using .NET, without installing pyserial.
   The connected device must send newline-delimited JSON as defined in docs/HARDWARE_INTEGRATION.md.
#>
param(
    [Parameter(Mandatory=$true)][string]$Port,
    [int]$Baud = 460800,
    [int]$Fs = 125,
    [string]$Python = (Join-Path $PSScriptRoot '.venv\Scripts\python.exe'),
    [string]$Calibration,
    [ValidateSet('v2','v3')][string]$Ecg = 'v2',
    [ValidateSet('v2','v3','v4','v4_hybrid','v4_selected')][string]$Bp = 'v2'
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { $Python = 'python' }
elseif (Test-Path -LiteralPath $Python) { $Python = (Resolve-Path -LiteralPath $Python).Path }
if ($Ecg -eq 'v2' -and $Bp -eq 'v2') {
    $streamArgs = @((Join-Path $PSScriptRoot 'wristband_stream.py'), '--fs', $Fs)
} else {
    $streamArgs = @('-m', 'experiments_v3.wristband_v3', '--fs', $Fs, '--ecg', $Ecg, '--bp', $Bp)
}
if ($Calibration) { $streamArgs += @('--calibration', (Resolve-Path -LiteralPath $Calibration).Path) }
$connection = [System.IO.Ports.SerialPort]::new($Port, $Baud, 'None', 8, 'One')
$connection.Encoding = [System.Text.Encoding]::ASCII
Push-Location -LiteralPath $PSScriptRoot
try {
    $connection.Open()
    & {
        $pending = ''
        while ($connection.IsOpen) {
            $pending += $connection.ReadExisting()
            if ($pending.Length -gt 8000000) { throw 'Serial input line exceeds size limit' }
            while (($newline = $pending.IndexOf("`n")) -ge 0) {
                $pending.Substring(0, $newline).TrimEnd("`r")
                $pending = $pending.Substring($newline + 1)
            }
            Start-Sleep -Milliseconds 20
        }
    } | & $Python -u @streamArgs
} finally {
    if ($connection.IsOpen) { $connection.Close() }
    $connection.Dispose()
    Pop-Location
}
