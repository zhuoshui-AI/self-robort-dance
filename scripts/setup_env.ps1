# 安装依赖（Windows PowerShell，项目根目录执行）
# 用法: powershell -ExecutionPolicy Bypass -File scripts/setup_env.ps1
$ErrorActionPreference = 'Stop'

$mirror = 'https://mirrors.aliyun.com/pypi/simple'
Write-Host "[setup] 安装依赖 (index: $mirror)"
python -m pip install --disable-pip-version-check -i $mirror -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "依赖安装失败" }

Write-Host "[setup] 校验 MuJoCo 环境"
python -c "import gymnasium as gym; e=gym.make('Humanoid-v5'); print('MuJoCo OK:', e.observation_space.shape); e.close()"

Write-Host "[setup] 完成。下一步："
Write-Host "  python scripts/download_musicbench.py            # 下载标注"
Write-Host "  python scripts/check_env.py                      # 环境自检"
Write-Host "  python src/rl/train_ppo.py --config configs/dance.yaml"
