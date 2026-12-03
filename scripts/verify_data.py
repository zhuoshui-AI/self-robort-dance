"""数据自检：校验下载文件、读取标注、抽样生成 log-Mel 特征。

用法：
    python scripts/verify_data.py                # 校验全部已下载文件
    python scripts/verify_data.py --split test_A --datasets
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from download_musicbench import EXPECTED_SIZES, verify  # noqa: E402
from src.config import AUDIO_DIR, MUSICBENCH_DIR, split_path  # noqa: E402
from src.data.audio import load_audio, log_mel_spectrogram  # noqa: E402
from src.data.musicbench import MusicBenchDataset, load_annotations, record_beats, record_bpm  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="MusicBench 数据与特征自检")
    parser.add_argument("--split", default="train")
    parser.add_argument("--datasets", action="store_true", help="额外用 datasets 库加载一次标注")
    args = parser.parse_args()

    print(f"数据目录：{MUSICBENCH_DIR}")
    if not MUSICBENCH_DIR.is_dir():
        print("目录不存在，请先运行：python scripts/download_musicbench.py")
        return 1

    names = sorted(EXPECTED_SIZES)
    verify(MUSICBENCH_DIR, names)

    json_path = split_path(args.split)
    if not json_path.is_file():
        print(f"标注文件缺失：{json_path}")
        return 1

    records = load_annotations(json_path)
    print(f"\n[{args.split}] 标注条数：{len(records)}")
    sample = records[0]
    print("字段：", ", ".join(sample.keys()))
    print(f"  main_caption: {str(sample.get('main_caption'))[:80]}")
    print(f"  bpm={record_bpm(sample)}  beats={record_beats(sample)[:8]} ...")

    if args.datasets:
        try:
            from datasets import load_dataset

            ds = load_dataset("json", data_files=str(json_path), split="train")
            print(f"\n[datasets] 加载成功：{ds}\n[datasets] 第一条 location={ds[0].get('location')}")
        except Exception as exc:  # noqa: BLE001
            print(f"[datasets] 加载失败（不影响主流程）：{exc}")

    audio_files = list(AUDIO_DIR.rglob("*.wav")) if AUDIO_DIR.is_dir() else []
    print(f"\n音频文件数：{len(audio_files)}（{AUDIO_DIR}）")
    if not audio_files:
        print("尚未解压音频。需要时执行：python scripts/download_musicbench.py --with-audio --extract")
        return 0

    ds = MusicBenchDataset(split=args.split, require_audio=True, subset=1, max_seconds=5.0)
    if len(ds) == 0:
        print("标注与本地音频未能匹配，请检查解压目录结构。")
        return 1
    item = ds[0]
    print(f"\n样本：{item['audio_path']}")
    print(f"  mel 形状 {tuple(item['mel'].shape)}  bpm={float(item['bpm']):.2f}  节拍数={item['beats'].numel()}")
    wav = load_audio(item["audio_path"], sample_rate=22050)
    print(f"  音频时长 {wav.numel() / 22050:.2f}s  特征均值 {item['mel'].mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
