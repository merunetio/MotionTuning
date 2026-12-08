# MotionTuning.exe のマルチ環境ビルド (Windows / PowerShell)
# 使い方:
#   .\build_exe_V1_1.ps1                    # 既定: lite (コンパイラ不要・軽量単一exe。AIエンジンは初回GUIから1クリック導入)
#   .\build_exe_V1_1.ps1 -Profile avx2      # llama-cpp-python をソースビルド (要 VS Build Tools)
#   .\build_exe_V1_1.ps1 -Profile vulkan    # Radeon Pro 5500M / Intel / NVIDIA 共通GPU (要 Vulkan SDK + VS Build Tools)
#   .\build_exe_V1_1.ps1 -Profile cuda      # NVIDIA GPU 向け (要 CUDA Toolkit + VS Build Tools)
#   .\build_exe_V1_1.ps1 -Profile legacy    # AVX2非対応の古いCPU向け (要 VS Build Tools)
#   .\build_exe_V1_1.ps1 -Profile prebuilt  # コンパイラ不要のプリビルドwheel使用
#   .\build_exe_V1_1.ps1 -BuildAll          # avx2 / legacy / vulkan を別名exeで一括ビルド
#   .\build_exe_V1_1.ps1 -UltraLight        # 超軽量モデル(SmolLM2-135M・約105MB)を内蔵
#   .\build_exe_V1_1.ps1 -Dist              # 配布用: モデル未同梱の軽量単一exe (初回起動時に環境別DL)
#   .\build_exe_V1_1.ps1 -External          # モデルはexe隣の models\ フォルダに置く
param(
    [ValidateSet("lite", "avx2", "vulkan", "cuda", "legacy", "prebuilt")]
    [string]$Profile = "lite",
    [switch]$BuildAll,
    [switch]$External,
    [switch]$UltraLight,
    [switch]$Dist
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
# Windows 260文字パス上限(MAX_PATH)回避のため短い一時フォルダを使用
$shortTmp = Join-Path (Split-Path -Qualifier $PSScriptRoot) "t"
New-Item -ItemType Directory -Force $shortTmp | Out-Null
$env:TEMP = $shortTmp
$env:TMP  = $shortTmp
foreach ($f in @("MotionTuning_Beta_V1_1.py", "MotionTuning_gui_Beta_V1_1.py", "MotionTuning_viewer_Beta_V1_1.py", "MotionTuning_gl_Beta_V1_1.py")) {
    if (-not (Test-Path $f)) { throw "必要なファイルが見つかりません: $f" }
}

if ($UltraLight) {
    $ModelUrl  = "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"
    $ModelPath = "models\SmolLM2-135M-Instruct-Q4_K_M.gguf"
} else {
    $ModelUrl  = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    $ModelPath = "models\qwen2.5-0.5b-instruct-q4_k_m.gguf"
}

New-Item -ItemType Directory -Force models | Out-Null
if (-not $Dist -and $Profile -ne "lite" -and -not (Test-Path $ModelPath)) {
    Write-Host "モデルをダウンロード中: $ModelUrl"
    Invoke-WebRequest -Uri $ModelUrl -OutFile $ModelPath
}

function Build-One([string]$Prof, [string]$OutName) {
    Write-Host "=== プロファイル [$Prof] -> $OutName.exe をビルドします ==="
    $venvDir = ".venv_$Prof"
    $py = Join-Path $venvDir "Scripts\python.exe"
    $needVenv = -not (Test-Path $py)
    if (-not $needVenv) {
        try {
            & $py -c "import sys; print(sys.executable)" *> $null
            if ($LASTEXITCODE -ne 0) { $needVenv = $true }
        } catch { $needVenv = $true }
    }
    if ($needVenv) {
        if (Test-Path $venvDir) {
            Write-Host "壊れた仮想環境($venvDir)を削除して作り直します..."
            Remove-Item -Recurse -Force $venvDir
        }
        python -m venv $venvDir
    }
    & $py -m pip install --upgrade pip
    & $py -m pip install numpy scipy pyinstaller pyglet

    $env:CMAKE_ARGS = $null
    switch ($Prof) {
        "lite" {
            Write-Host "コンパイラ不要の軽量ビルド (AIエンジンは公式llama-serverをGUIから1クリック導入)"
        }
        "avx2" {
            # Core i9-9980HK など AVX2 対応・AVX-512 非対応CPU向け (0xc000001d 回避)
            $env:CMAKE_ARGS = "-DGGML_AVX2=ON -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_NATIVE=OFF"
            & $py -m pip install --force-reinstall --no-cache-dir --no-binary llama-cpp-python llama-cpp-python
        }
        "vulkan" {
            # Radeon Pro 5500M / Intel / NVIDIA 共通GPU向け
            $env:CMAKE_ARGS = "-DGGML_VULKAN=ON -DGGML_AVX2=ON -DGGML_AVX512=OFF -DGGML_NATIVE=OFF"
            & $py -m pip install --force-reinstall --no-cache-dir --no-binary llama-cpp-python llama-cpp-python
        }
        "cuda" {
            # NVIDIA GPU 向け
            $env:CMAKE_ARGS = "-DGGML_CUDA=ON -DGGML_AVX2=ON -DGGML_AVX512=OFF -DGGML_NATIVE=OFF"
            & $py -m pip install --force-reinstall --no-cache-dir --no-binary llama-cpp-python llama-cpp-python
        }
        "legacy" {
            # AVX2 非対応の古いCPU向け (全SIMD拡張を無効化)
            $env:CMAKE_ARGS = "-DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_NATIVE=OFF"
            & $py -m pip install --force-reinstall --no-cache-dir --no-binary llama-cpp-python llama-cpp-python
        }
        "prebuilt" {
            & $py -m pip install llama-cpp-python --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
        }
    }

    Remove-Item -Force -ErrorAction SilentlyContinue "$OutName.spec"
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue "build\$OutName"
    $piArgs = @("--clean", "--onefile", "--noconsole", "--name", $OutName, "--distpath", $PSScriptRoot, "--paths", $PSScriptRoot,
                "--hidden-import", "scipy.ndimage",
                "--hidden-import", "MotionTuning_Beta_V1_1", "--hidden-import", "MotionTuning_viewer_Beta_V1_1", "--hidden-import", "MotionTuning_gl_Beta_V1_1", "--hidden-import", "pyglet")
    if ($Prof -ne "lite") { $piArgs += @("--collect-all", "llama_cpp") }
    if (-not $External -and -not $Dist -and $Prof -ne "lite") { $piArgs += @("--add-data", "models;models") }
    & $py -m PyInstaller @piArgs MotionTuning_gui_Beta_V1_1.py
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller が失敗しました ($Prof)" }
    Write-Host "完了: $(Join-Path $PSScriptRoot "$OutName.exe")"
}

if ($BuildAll) {
    foreach ($p in @("avx2", "legacy", "vulkan")) {
        Build-One $p "MotionTuning Beta V.1.1_$p"
    }
} else {
    $name = if ($Profile -eq "lite") { "MotionTuning Beta V.1.1" } else { "MotionTuning Beta V.1.1_$Profile" }
    Build-One $Profile $name
}
