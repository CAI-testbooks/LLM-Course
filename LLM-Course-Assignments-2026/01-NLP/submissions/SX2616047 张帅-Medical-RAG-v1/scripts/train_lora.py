"""本地 Qwen3-4B MLX LoRA/QLoRA 微调启动脚本（对应 T14）。

使用方式（conda activate agent 后）：
1. 构造 SFT 数据：
   python scripts/prepare_sft_data.py
2. 执行 LoRA 微调（默认读取 configs/config_local_qwen3.yaml）：
   python scripts/train_lora.py
3. 仅预览命令不实际运行：
   python scripts/train_lora.py --dry-run
4. 训练后挂载 LoRA 推理：
   python scripts/serve_local_llm.py --adapter-path checkpoints/lora_qwen3_4b
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config

DEFAULT_LOCAL_CONFIG = PROJECT_ROOT / "configs" / "config_local_qwen3.yaml"


def build_mlx_lora_command(
    model: str,
    data_dir: Path,
    adapter_path: Path,
    fine_tune_type: str = "lora",
    num_layers: int = 16,
    batch_size: int = 1,
    grad_accumulation_steps: int = 4,
    learning_rate: float = 1e-4,
    iters: int = 500,
    steps_per_eval: int = 50,
    val_batches: int = 25,
    save_every: int = 100,
    max_seq_length: int = 2048,
    grad_checkpoint: bool = True,
    mask_prompt: bool = True,
    seed: int = 42,
    python_executable: str = sys.executable,
) -> List[str]:
    """构建 mlx_lm.lora 训练命令（纯函数，便于测试与复现记录）。"""
    cmd = [
        python_executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        model,
        "--train",
        "--data",
        str(data_dir),
        "--fine-tune-type",
        fine_tune_type,
        "--num-layers",
        str(num_layers),
        "--batch-size",
        str(batch_size),
        "--grad-accumulation-steps",
        str(grad_accumulation_steps),
        "--learning-rate",
        str(learning_rate),
        "--iters",
        str(iters),
        "--steps-per-eval",
        str(steps_per_eval),
        "--val-batches",
        str(val_batches),
        "--save-every",
        str(save_every),
        "--max-seq-length",
        str(max_seq_length),
        "--adapter-path",
        str(adapter_path),
        "--seed",
        str(seed),
    ]
    if grad_checkpoint:
        cmd.append("--grad-checkpoint")
    if mask_prompt:
        cmd.append("--mask-prompt")
    return cmd


def build_mlx_fuse_command(
    model: str,
    adapter_path: Path,
    save_path: Path,
    python_executable: str = sys.executable,
) -> List[str]:
    """构建 mlx_lm.fuse 权重融合命令。"""
    return [
        python_executable,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        model,
        "--adapter-path",
        str(adapter_path),
        "--save-path",
        str(save_path),
    ]


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 mlx-lm 对本地 Qwen3-4B 执行医疗 RAG LoRA 微调（T14）")
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_LOCAL_CONFIG),
        help="本地模型与微调配置文件路径（默认 configs/config_local_qwen3.yaml）",
    )
    parser.add_argument("--model", type=str, default=None, help="覆盖基座模型 ID 或本地路径")
    parser.add_argument("--data", type=str, default=None, help="SFT 数据目录（含 train.jsonl / valid.jsonl）")
    parser.add_argument("--adapter-path", type=str, default=None, help="LoRA adapter 输出目录")
    parser.add_argument("--iters", type=int, default=None, help="训练迭代步数")
    parser.add_argument("--batch-size", type=int, default=None, help="单步 batch size")
    parser.add_argument("--grad-accumulation-steps", type=int, default=None, help="梯度累积步数")
    parser.add_argument("--learning-rate", type=float, default=None, help="学习率")
    parser.add_argument("--max-seq-length", type=int, default=None, help="最大训练序列长度")
    parser.add_argument("--num-layers", type=int, default=None, help="参与 LoRA 微调的层数（-1 为全层）")
    parser.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="是否开启 HF_HUB_OFFLINE=1 强制走本地缓存",
    )
    parser.add_argument("--fuse", action="store_true", help="训练完成后顺带将 LoRA 权重融合导出")
    parser.add_argument("--fuse-save-path", type=str, default="models/qwen3-4b-medical-lora", help="融合模型导出路径")
    parser.add_argument("--dry-run", action="store_true", help="仅打印训练命令与配置而不实际训练")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    ft_cfg: Dict[str, Any] = cfg.get("finetune", {})
    seed = int(cfg.get("project", {}).get("seed", 42))

    model = args.model or ft_cfg.get("base_model") or cfg.get("llm", {}).get("model")
    if not model:
        raise ValueError("未指定基座模型，请在 config 的 finetune.base_model 或 --model 中设置。")

    data_dir = _resolve_path(args.data or ft_cfg.get("sft_data_dir", "data/processed/sft"))
    adapter_path = _resolve_path(args.adapter_path or ft_cfg.get("adapter_path", "checkpoints/lora_qwen3_4b"))

    train_file = data_dir / "train.jsonl"
    valid_file = data_dir / "valid.jsonl"
    if not args.dry_run and (not train_file.exists() or not valid_file.exists()):
        raise FileNotFoundError(
            f"未在 {data_dir} 找到 train.jsonl / valid.jsonl，请先运行：\n"
            f"  python scripts/prepare_sft_data.py"
        )

    iters = args.iters if args.iters is not None else int(ft_cfg.get("iters", 500))
    batch_size = args.batch_size if args.batch_size is not None else int(ft_cfg.get("batch_size", 1))
    grad_accum = (
        args.grad_accumulation_steps
        if args.grad_accumulation_steps is not None
        else int(ft_cfg.get("grad_accumulation_steps", 4))
    )
    lr = args.learning_rate if args.learning_rate is not None else float(ft_cfg.get("learning_rate", 1e-4))
    max_seq_len = (
        args.max_seq_length if args.max_seq_length is not None else int(ft_cfg.get("max_seq_length", 2048))
    )
    num_layers = args.num_layers if args.num_layers is not None else int(ft_cfg.get("num_layers", 16))
    offline = args.offline if args.offline is not None else bool(ft_cfg.get("hf_offline", True))

    cmd = build_mlx_lora_command(
        model=model,
        data_dir=data_dir,
        adapter_path=adapter_path,
        fine_tune_type=str(ft_cfg.get("fine_tune_type", "lora")),
        num_layers=num_layers,
        batch_size=batch_size,
        grad_accumulation_steps=grad_accum,
        learning_rate=lr,
        iters=iters,
        steps_per_eval=int(ft_cfg.get("steps_per_eval", 50)),
        val_batches=int(ft_cfg.get("val_batches", 25)),
        save_every=int(ft_cfg.get("save_every", 100)),
        max_seq_length=max_seq_len,
        grad_checkpoint=bool(ft_cfg.get("grad_checkpoint", True)),
        mask_prompt=bool(ft_cfg.get("mask_prompt", True)),
        seed=seed,
    )

    env = os.environ.copy()
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

    print(f"[LoRA 微调] 基座模型: {model}")
    print(f"[LoRA 微调] 数据目录: {data_dir} (train={_count_jsonl_lines(train_file)}, valid={_count_jsonl_lines(valid_file)})")
    print(f"[LoRA 微调] 输出目录: {adapter_path}")
    print(f"[LoRA 微调] 执行命令: {' '.join(cmd)}")

    if args.dry_run:
        return

    adapter_path.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    try:
        subprocess.run(cmd, env=env, check=True)
    except FileNotFoundError as err:
        raise SystemExit(f"执行失败，请确认已激活安装 mlx-lm 的 conda 环境：{err}") from err

    elapsed_sec = round(time.perf_counter() - start, 2)
    meta = {
        "backend": "mlx-lm",
        "model": model,
        "data_dir": str(data_dir),
        "train_samples": _count_jsonl_lines(train_file),
        "valid_samples": _count_jsonl_lines(valid_file),
        "adapter_path": str(adapter_path),
        "iters": iters,
        "batch_size": batch_size,
        "grad_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "max_seq_length": max_seq_len,
        "num_layers": num_layers,
        "elapsed_seconds": elapsed_sec,
        "command": cmd,
    }
    (adapter_path / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[LoRA 微调完成] 耗时 {elapsed_sec}s，元信息已保存至: {adapter_path / 'train_meta.json'}")

    if args.fuse:
        fuse_path = _resolve_path(args.fuse_save_path)
        fuse_cmd = build_mlx_fuse_command(model=model, adapter_path=adapter_path, save_path=fuse_path)
        print(f"[LoRA 融合] 执行命令: {' '.join(fuse_cmd)}")
        subprocess.run(fuse_cmd, env=env, check=True)
        print(f"[LoRA 融合完成] 已导出至: {fuse_path}")


if __name__ == "__main__":
    main()
