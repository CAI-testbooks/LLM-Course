"""一键启动本地 MLX OpenAI 兼容推理服务（对应 T13 / T14）。

使用方式（conda activate agent 后）：
1. 启动未微调基座（T13 基线）：
   python scripts/serve_local_llm.py
2. 挂载微调后的 LoRA 权重（T14 对比）：
   python scripts/serve_local_llm.py --adapter-path checkpoints/lora_qwen3_4b
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config

DEFAULT_LOCAL_CONFIG = PROJECT_ROOT / "configs" / "config_local_qwen3.yaml"


def build_mlx_server_command(
    model: str,
    host: str = "127.0.0.1",
    port: int = 8001,
    adapter_path: str | None = None,
    max_tokens: int = 1024,
    python_executable: str = sys.executable,
) -> list[str]:
    """构建 mlx_lm.server 启动命令（纯函数，便于单元测试）。"""
    cmd = [
        python_executable,
        "-m",
        "mlx_lm",
        "server",
        "--model",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "--max-tokens",
        str(max_tokens),
    ]
    if adapter_path:
        cmd.extend(["--adapter-path", str(adapter_path)])
    return cmd


def _parse_host_port(base_url: str) -> tuple[str, int]:
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8001
    return host, port


def main() -> None:
    parser = argparse.ArgumentParser(description="启动本地 MLX OpenAI 兼容推理服务（Qwen3-4B）")
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_LOCAL_CONFIG),
        help="本地模型配置文件路径（默认 configs/config_local_qwen3.yaml）",
    )
    parser.add_argument("--model", type=str, default=None, help="覆盖模型 ID 或本地路径")
    parser.add_argument("--adapter-path", type=str, default=None, help="LoRA Adapter 目录路径（可选）")
    parser.add_argument("--host", type=str, default=None, help="监听地址（默认从 config base_url 解析）")
    parser.add_argument("--port", type=int, default=None, help="监听端口（默认 8001，避开 FastAPI 8000）")
    parser.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="设置 HF_HUB_OFFLINE=1 强制走本地 HuggingFace 缓存（默认开启）",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅打印将要执行的命令而不实际启动")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    llm_cfg = cfg.get("llm", {})
    ft_cfg = cfg.get("finetune", {})

    llm_model = llm_cfg.get("model")
    if llm_model == "default_model":
        llm_model = None
    model = args.model or ft_cfg.get("base_model") or llm_model
    if not model:
        raise ValueError("未在配置或参数中找到模型名称/路径。")

    default_host, default_port = _parse_host_port(
        str(llm_cfg.get("base_url", "http://127.0.0.1:8001/v1"))
    )
    host = args.host or default_host
    port = args.port or default_port
    max_tokens = int(llm_cfg.get("max_output_tokens", 1024))

    adapter_path = args.adapter_path
    if adapter_path:
        resolved_adapter = Path(adapter_path)
        if not resolved_adapter.is_absolute():
            resolved_adapter = PROJECT_ROOT / resolved_adapter
        if not resolved_adapter.exists() and not args.dry_run:
            raise FileNotFoundError(f"未找到 LoRA adapter 目录: {resolved_adapter}")
        adapter_path = str(resolved_adapter)

    cmd = build_mlx_server_command(
        model=model,
        host=host,
        port=port,
        adapter_path=adapter_path,
        max_tokens=max_tokens,
    )

    env = os.environ.copy()
    if args.offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

    print(f"[Local LLM] 模型: {model}")
    if adapter_path:
        print(f"[Local LLM] 挂载 LoRA Adapter: {adapter_path}")
    print(f"[Local LLM] OpenAI 兼容端点: http://{host}:{port}/v1")
    print(f"[Local LLM] 启动命令: {' '.join(cmd)}")

    if args.dry_run:
        return

    try:
        subprocess.run(cmd, env=env, check=True)
    except FileNotFoundError as err:
        raise SystemExit(f"启动失败，请确认当前处于安装了 mlx-lm 的 conda 环境：{err}") from err
    except KeyboardInterrupt:
        print("\n[Local LLM] 服务已停止。")


if __name__ == "__main__":
    main()
