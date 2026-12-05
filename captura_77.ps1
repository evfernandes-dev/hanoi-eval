# Prepara a tela para a captura da execucao #77.
# Somente leitura: nao roda experimentos e nao altera o banco.

Clear-Host

function global:prompt { "PS> " }

try {
    $largura = 60
    $altura = 40
    $buffer = $Host.UI.RawUI.BufferSize
    $alturaBuffer = [Math]::Max($buffer.Height, $altura)
    if ($buffer.Width -ne $largura -or $buffer.Height -lt $altura) {
        $Host.UI.RawUI.BufferSize = New-Object System.Management.Automation.Host.Size($largura, $alturaBuffer)
    }
    $Host.UI.RawUI.WindowSize = New-Object System.Management.Automation.Host.Size($largura, $altura)
} catch {
}

$raiz = $PSScriptRoot
$python = Join-Path $raiz ".venv\Scripts\python.exe"
$visualizador = Join-Path $raiz "show_execucao.py"

& $python $visualizador 77
