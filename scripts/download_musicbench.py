"""MusicBench 下载脚本（支持断点续传、镜像、校验、解压）。

用法（在项目根目录执行）：
    python scripts/download_musicbench.py                    # 只下载标注 JSON（约 87 MB）
    python scripts/download_musicbench.py --with-audio       # 追加下载音频包（约 15.6 GiB）
    python scripts/download_musicbench.py --with-audio --extract
    python scripts/download_musicbench.py --verify           # 仅校验本地文件大小

环境变量：
    DATA_ROOT     数据根目录，默认服务器 /HUBU-AI027/data，其他环境 ~/data
    HF_ENDPOINT   下载端点，默认 https://hf-mirror.com（huggingface.co 直连不可用）
"""

from __future__ import annotations

import argparse
import os
import sys
import tarfile
import time
from pathlib import Path

# 必须在导入 huggingface_hub 之前设置端点
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MUSICBENCH_DIR, REPO_ID  # noqa: E402

METADATA_FILES = ["MusicBench_train.json", "MusicBench_test_A.json", "MusicBench_test_B.json"]
AUDIO_FILES = ["MusicBench.tar.gz"]
EXTRA_FILES = ["FMACaps_eval_set.tar.gz"]

# 官方仓库文件大小（字节），用于校验
EXPECTED_SIZES = {
    "MusicBench.tar.gz": 16_757_993_240,
    "MusicBench_train.json": 85_670_037,
    "MusicBench_test_A.json": 517_999,
    "MusicBench_test_B.json": 590_781,
    "FMACaps_eval_set.tar.gz": 298_277_922,
}


def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def check_free_space(required_bytes: int, root: Path) -> bool:
    import shutil

    # 目录可能还不存在，向上找到最近一个已存在的目录再查磁盘
    probe = root
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        print(f"[disk] 无法检测 {root} 的磁盘空间，跳过检查")
        return True
    print(f"[disk] 目标目录 {root}（所在磁盘 {probe}）可用 {human(free)}，本次需要约 {human(required_bytes)}")
    return free >= required_bytes


def _file_url(name: str, endpoint: str) -> str:
    return f"{endpoint.rstrip('/')}/datasets/{REPO_ID}/resolve/main/{name}"


def _stream_download(url: str, target: Path, expected_size: int | None) -> Path:
    """HTTP 流式下载，支持通过 Range 断点续传（hf-mirror 会 302 到 Xet CDN）。"""
    import requests
    from tqdm import tqdm

    target.parent.mkdir(parents=True, exist_ok=True)
    existing = target.stat().st_size if target.is_file() else 0
    if expected_size and existing == expected_size:
        return target

    headers = {"User-Agent": "musicbench-downloader/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"

    with requests.get(url, headers=headers, stream=True, timeout=(30, 300), allow_redirects=True) as resp:
        if resp.status_code == 416:
            print("  服务器判定文件已完整")
            return target
        resp.raise_for_status()
        resumed = resp.status_code == 206 and existing > 0
        start_bytes = existing if resumed else 0
        total = expected_size or int(resp.headers.get("Content-Length", 0)) + start_bytes
        if resumed:
            print(f"  从 {human(start_bytes)} 处续传")
        with open(target, "ab" if resumed else "wb") as f, tqdm(
            total=total,
            initial=start_bytes,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=target.name,
            dynamic_ncols=True,
        ) as bar:
            for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    return target


def _download_with_retry(url: str, target: Path, expected_size: int | None, retries: int, delay: float) -> Path:
    """CDN 偶发读超时，失败后按 Range 续传重试。"""
    import requests

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return _stream_download(url, target, expected_size)
        except (requests.exceptions.RequestException, OSError) as exc:
            last_exc = exc
            done = target.stat().st_size if target.is_file() else 0
            print(f"  第 {attempt}/{retries} 次传输中断（{type(exc).__name__}），已下载 {human(done)}，{delay:.0f}s 后续传")
            if expected_size is not None and done >= expected_size:
                return target
            time.sleep(delay)
    raise RuntimeError(f"下载失败：{target.name}（已重试 {retries} 次）") from last_exc


def download(
    filenames: list[str],
    root: Path,
    endpoint: str,
    force: bool = False,
    retries: int = 10,
    delay: float = 5.0,
) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for idx, name in enumerate(filenames, 1):
        target = root / name
        print(f"\n[{idx}/{len(filenames)}] {name}  ({human(EXPECTED_SIZES.get(name, 0))})")
        if target.is_file() and not force and target.stat().st_size == EXPECTED_SIZES.get(name, -1):
            print(f"  已存在且大小正确，跳过：{target}")
            paths.append(target)
            continue
        start = time.time()
        path = _download_with_retry(_file_url(name, endpoint), target, EXPECTED_SIZES.get(name), retries, delay)
        cost = time.time() - start
        size = path.stat().st_size
        print(f"  完成：{path}  {human(size)}  用时 {cost:.0f}s（{human(size / max(cost, 1e-6))}/s）")
        paths.append(path)
    return paths


def verify(root: Path, names: list[str]) -> bool:
    ok = True
    print(f"\n校验目录：{root}")
    for name in names:
        path = root / name
        if not path.is_file():
            print(f"  [缺失] {name}")
            ok = False
            continue
        actual, expected = path.stat().st_size, EXPECTED_SIZES.get(name)
        if expected is None:
            print(f"  [未知] {name}  {human(actual)}")
        elif actual == expected:
            print(f"  [OK]   {name}  {human(actual)}")
        else:
            print(f"  [不匹配] {name}  本地 {human(actual)} / 期望 {human(expected)}（可能未下完，重跑即可续传）")
            ok = False
    return ok


def extract(archive: Path, dest: Path) -> None:
    import tarfile

    dest.mkdir(parents=True, exist_ok=True)
    print(f"\n解压 {archive.name} -> {dest}")
    start = time.time()
    with tarfile.open(archive, "r:gz") as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)
    wavs = list(dest.rglob("*.wav"))
    print(f"解压完成，用时 {time.time() - start:.0f}s，共 {len(wavs)} 个 wav 文件")
    if wavs:
        print(f"示例音频：{wavs[0].relative_to(dest)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 MusicBench 数据集到 DATA_ROOT/MusicBench")
    parser.add_argument("--root", type=Path, default=MUSICBENCH_DIR, help="保存目录，默认 DATA_ROOT/MusicBench")
    parser.add_argument("--with-audio", action="store_true", help="同时下载 15.6 GiB 音频压缩包")
    parser.add_argument("--extract", action="store_true", help="下载后解压音频到 audio/")
    parser.add_argument("--fma-eval", action="store_true", help="额外下载 FMACaps 评估集（约 284 MB）")
    parser.add_argument("--verify", action="store_true", help="只校验本地文件")
    parser.add_argument("--force", action="store_true", help="强制重新下载")
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--retries", type=int, default=10, help="单个文件传输中断后的重试次数（断点续传）")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()

    planned = list(METADATA_FILES)
    if args.with_audio:
        planned += AUDIO_FILES
    if args.fma_eval:
        planned += EXTRA_FILES

    if args.verify:
        return 0 if verify(root, planned) else 1

    need = sum(EXPECTED_SIZES.get(n, 0) for n in planned)
    if args.with_audio and not args.extract:
        need = int(need * 1.05)
    if args.extract:
        need += EXPECTED_SIZES["MusicBench.tar.gz"]  # 解压后额外占用
    if not check_free_space(need, root):
        print("磁盘空间不足，已终止。可用 --root 指定其他目录，或先不下音频（去掉 --with-audio）。")
        return 1

    download(planned, root, endpoint=args.endpoint, force=args.force, retries=args.retries)
    if not verify(root, planned):
        return 1

    if args.extract:
        archive = root / "MusicBench.tar.gz"
        if not archive.is_file():
            print("未找到 MusicBench.tar.gz，无法解压。")
            return 1
        extract(archive, root / "audio")

    print("\n全部完成。数据目录：", root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
