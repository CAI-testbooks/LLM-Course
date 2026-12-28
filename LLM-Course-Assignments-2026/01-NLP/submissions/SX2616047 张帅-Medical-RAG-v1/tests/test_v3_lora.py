"""V3 本地 Qwen3-4B (MLX) 接入与 LoRA/SFT 数据及训练脚本单元测试（对应 T13-T14）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from scripts.prepare_sft_data import build_sft_dataset, filter_leakage_free_kb, write_mlx_jsonl
from scripts.serve_local_llm import build_mlx_server_command
from scripts.train_lora import build_mlx_fuse_command, build_mlx_lora_command
from src.config import PROJECT_ROOT, load_config
from src.llm.client import LLMClient


class TestV3LocalLLMClient(unittest.TestCase):
    def test_local_qwen3_config_loads(self) -> None:
        cfg = load_config(PROJECT_ROOT / "configs" / "config_local_qwen3.yaml")
        client = LLMClient.from_config(cfg)
        self.assertEqual(client.provider, "local")
        self.assertEqual(client.model, "default_model")
        self.assertEqual(cfg["finetune"]["base_model"], "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        self.assertEqual(client.base_url, "http://127.0.0.1:8001/v1")
        self.assertIsNone(client.enable_thinking)
        self.assertTrue(client.strip_thinking)

    def test_chat_passes_enable_thinking_and_strips_think_tags(self) -> None:
        client = LLMClient(
            provider="local",
            model="mlx-community/Qwen3-4B-Instruct-2507-4bit",
            base_url="http://127.0.0.1:8001/v1",
            enable_thinking=False,
            strip_thinking=True,
        )
        mock_choice = MagicMock()
        mock_choice.message.content = "<think>先分析一下症状和证据</think>\n[REFUSE] 当前资料不足。"
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        mock_resp.model = client.model
        mock_resp.usage.prompt_tokens = 100
        mock_resp.usage.completion_tokens = 20
        mock_resp.usage.total_tokens = 120

        client._client.chat.completions.create = MagicMock(return_value=mock_resp)
        resp = client.chat([{"role": "user", "content": "测试问题"}])

        self.assertTrue(resp.content.startswith("[REFUSE]"))
        self.assertNotIn("<think>", resp.content)
        call_kwargs = client._client.chat.completions.create.call_args.kwargs
        self.assertEqual(
            call_kwargs["extra_body"],
            {"chat_template_kwargs": {"enable_thinking": False}},
        )

    def test_stream_chat_strips_cross_chunk_think_tags(self) -> None:
        client = LLMClient(
            provider="local",
            model="mlx-community/Qwen3-4B-Instruct-2507-4bit",
            enable_thinking=False,
            strip_thinking=True,
        )

        def _make_chunk(text: str) -> MagicMock:
            c = MagicMock()
            c.choices = [MagicMock()]
            c.choices[0].delta.content = text
            return c

        pieces = ["<thi", "nk>内部推理", "过程</th", "ink>\n建议及时", "就医[1]。"]
        client._client.chat.completions.create = MagicMock(
            return_value=iter([_make_chunk(p) for p in pieces])
        )

        output = "".join(client.stream_chat([{"role": "user", "content": "发烧怎么办？"}]))
        self.assertEqual(output, "建议及时就医[1]。")


class TestV3SFTAndLoRAScripts(unittest.TestCase):
    def _dummy_kb(self, n: int = 30) -> list[dict]:
        return [
            {
                "doc_id": f"cmedqa_{1000 + i}",
                "question_id": str(1000 + i),
                "question": f"持续咳嗽伴低热第{i}天怎么办？",
                "answer": f"第{i}例建议先观察体温并多喝温水。如持续超过三天需及时前往呼吸内科就诊检查。",
                "source": "cMedQA2",
            }
            for i in range(n)
        ]

    def test_filter_leakage_free_kb_blocks_overlap(self) -> None:
        kb = self._dummy_kb(10)
        eval_in = [{"question_id": "1001", "question": "其他问题"}]
        eval_ood = [{"question": "持续咳嗽伴低热第2天怎么办？"}]

        safe = filter_leakage_free_kb(kb, eval_in, eval_ood)
        safe_qids = {r["question_id"] for r in safe}
        self.assertNotIn("1001", safe_qids)
        self.assertNotIn("1002", safe_qids)
        self.assertEqual(len(safe), 8)

    def test_build_sft_dataset_and_write_jsonl(self) -> None:
        kb = self._dummy_kb(40)
        eval_in = [{"question_id": "1000", "question": "评测问题"}]
        eval_ood = [{"question": "非医疗评测问题"}]

        train_s, valid_s, stats = build_sft_dataset(
            kb_records=kb,
            eval_in_domain=eval_in,
            eval_ood=eval_ood,
            total_samples=20,
            valid_ratio=0.1,
            seed=42,
        )
        self.assertTrue(stats["leakage_verified"])
        self.assertGreater(len(train_s), 0)
        self.assertGreater(len(valid_s), 0)
        self.assertEqual(len(train_s) + len(valid_s), stats["total_samples"])

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "train.jsonl"
            write_mlx_jsonl(train_s, out_file)
            lines = out_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), len(train_s))
            first = json.loads(lines[0])
            self.assertIn("messages", first)
            self.assertEqual(first["messages"][0]["role"], "system")
            self.assertEqual(first["messages"][-1]["role"], "assistant")

    def test_command_builders(self) -> None:
        srv_cmd = build_mlx_server_command(
            model="mlx-community/Qwen3-4B-Instruct-2507-4bit",
            port=8001,
            adapter_path="checkpoints/lora_qwen3_4b",
        )
        self.assertEqual(srv_cmd[1:4], ["-m", "mlx_lm", "server"])
        self.assertIn("--adapter-path", srv_cmd)

        lora_cmd = build_mlx_lora_command(
            model="mlx-community/Qwen3-4B-Instruct-2507-4bit",
            data_dir=Path("data/processed/sft"),
            adapter_path=Path("checkpoints/lora_qwen3_4b"),
            iters=400,
        )
        self.assertEqual(lora_cmd[1:4], ["-m", "mlx_lm", "lora"])
        self.assertIn("--grad-checkpoint", lora_cmd)
        self.assertIn("--mask-prompt", lora_cmd)

        fuse_cmd = build_mlx_fuse_command(
            model="mlx-community/Qwen3-4B-Instruct-2507-4bit",
            adapter_path=Path("checkpoints/lora_qwen3_4b"),
            save_path=Path("models/qwen3-4b-medical-lora"),
        )
        self.assertEqual(fuse_cmd[1:4], ["-m", "mlx_lm", "fuse"])


if __name__ == "__main__":
    unittest.main()
