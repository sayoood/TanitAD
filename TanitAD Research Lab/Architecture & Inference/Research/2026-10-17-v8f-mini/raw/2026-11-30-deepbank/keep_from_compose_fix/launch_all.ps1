$ErrorActionPreference = 'Stop'
$logs = 'F:\TanitAD-scratch\compose_fix\logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
foreach ($p in @('pipe_suites.sh', 'pipe_mut.sh', 'pipe_final.sh')) {
    $q = '"'
    $cmd = 'cmd.exe /c ' + $q + $q + 'C:\Program Files\Git\bin\bash.exe' + $q + ' F:/TanitAD-scratch/compose_fix/tmp/' + $p + ' < NUL > ' + $logs + '\' + $p + '.out 2>&1' + $q
    $si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ CreateFlags = [uint32]0x08000200 }
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; ProcessStartupInformation = $si }
    "$p -> pid $($r.ProcessId) rc $($r.ReturnValue)"
    Start-Sleep -Seconds 2
}
