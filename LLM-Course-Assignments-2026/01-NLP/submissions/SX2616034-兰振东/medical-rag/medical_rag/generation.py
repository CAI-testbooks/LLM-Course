from __future__ import annotations

import os
import re
import json

import requests

from .config import GenerationConfig


class BackendUnavailable(RuntimeError):
    pass


class ExtractiveBackend:
    counter_name = "conservative UTF-8 byte upper bound; not a measured model token count"

    def __init__(self, config: GenerationConfig):
        self.config = config

    def count_tokens(self, messages: list[dict]) -> int:
        return sum(len(message["content"].encode("utf-8")) + 32 for message in messages) + 16

    def generate(self, messages: list[dict], hits: list[dict]) -> dict:
        selected = hits[:2]
        answer = "\n\n".join(
            f"《{hit['title']}》{hit['article']}载明：{hit['text']} [C{i}]"
            for i, hit in enumerate(selected, 1)
        )
        return {
            "text": answer,
            "usage": {},
            "model": "extractive diagnostic (no LLM)",
            "finish_reason": "stop",
        }


class HttpBackend:
    def __init__(self, config: GenerationConfig):
        self.config = config
        self.session = requests.Session()
        if os.getenv("RAG_API_KEY"):
            self.session.headers["Authorization"] = "Bearer " + os.environ["RAG_API_KEY"]
        self.counter_name = (
            "llama.cpp /apply-template + /tokenize"
            if config.backend == "llama_cpp"
            else "local model tokenizer"
        )
        self.tokenizer = None
        if config.backend == "openai_compatible":
            if not config.tokenizer_path:
                raise ValueError(
                    "OpenAI-compatible backend requires tokenizer_path; do not guess context capacity"
                )
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                config.tokenizer_path, trust_remote_code=False
            )

    def request(self, endpoint: str, payload: dict) -> dict:
        try:
            response = self.session.post(
                self.config.base_url.rstrip("/") + endpoint,
                json=payload,
                timeout=(10, self.config.request_timeout),
            )
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as e:
            raise BackendUnavailable(
                f"本地模型服务请求失败：{type(e).__name__}。检查模型服务地址和日志。"
            ) from e

    def count_tokens(self, messages: list[dict]) -> int:
        if self.tokenizer:
            return len(
                self.tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True
                )
            )
        prompt = self.request("/apply-template", {"messages": messages})["prompt"]
        result = self.request(
            "/tokenize", {"content": prompt, "add_special": False, "parse_special": True}
        )
        return len(result["tokens"])

    def generate(self, messages: list[dict], hits: list[dict]) -> dict:
        body = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_output_tokens,
            "temperature": self.config.temperature,
            "seed": 42,
            "stream": False,
        }
        if self.config.prompt_version.startswith("source_selection"):
            labels = [f"C{i}" for i in range(1, len(hits) + 1)]
            allowed_labels = labels + ["NONE"] if self.config.prompt_version == "source_selection_v3" else labels
            properties = {
                "sources": {
                    "type": "array",
                    "items": {"type": "string", "enum": allowed_labels},
                    "maxItems": 2,
                }
            }
            required = ["sources"]
            if self.config.prompt_version == "source_selection_v3":
                properties["sources"]["minItems"] = 1
            if self.config.prompt_version == "source_selection":
                properties["abstain"] = {"type": "boolean"}
                required.append("abstain")
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "evidence_selection",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                        "additionalProperties": False,
                    },
                },
            }
        result = self.request("/v1/chat/completions", body)
        choice = result["choices"][0]
        text = choice["message"].get("content") or ""
        generated = {
            "text": text,
            "usage": result.get("usage", {}),
            "model": result.get("model", self.config.model),
            "finish_reason": choice.get("finish_reason"),
        }
        if self.config.prompt_version.startswith("source_selection"):
            try:
                selection = json.loads(text)
                selected = list(dict.fromkeys(selection["sources"]))
                if (
                    not isinstance(selection.get("abstain", False), bool)
                    or any(label not in allowed_labels for label in selected)
                    or len(selected) > 2
                ):
                    raise ValueError("Invalid evidence selection")
            except (ValueError, KeyError, TypeError) as e:
                raise BackendUnavailable("模型证据选择未通过结构校验。") from e
            if "NONE" in selected:
                selected = []
            generated["raw_text"] = text
            generated["selection"] = selection
            if selection.get("abstain", False) or not selected:
                generated["text"] = "依据现有资料无法确定。"
            else:
                generated["text"] = "\n\n".join(
                    f"依据《{hits[int(label[1:]) - 1]['title']}》原文：\n{hits[int(label[1:]) - 1]['text']} [{label}]"
                    for label in selected
                )
                generated["verbatim_source_supported"] = True
        return generated


class TransformersBackend:
    counter_name = "transformers model chat tokenizer"

    def __init__(self, config: GenerationConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.config = torch, config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model, trust_remote_code=False, torch_dtype="auto", device_map="auto"
        )
        self.model.eval()
        native = self.model.config.max_position_embeddings
        if config.max_context_tokens > native and not getattr(
            self.model.config, "rope_scaling", None
        ):
            raise ValueError(
                f"Model advertises {native} tokens; configure a supported extension before requesting {config.max_context_tokens}"
            )

    def count_tokens(self, messages: list[dict]) -> int:
        return len(
            self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        )

    def generate(self, messages: list[dict], hits: list[dict]) -> dict:
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        with self.torch.inference_mode():
            result = self.model.generate(
                ids,
                max_new_tokens=self.config.max_output_tokens,
                do_sample=self.config.temperature > 0,
                **({"temperature": self.config.temperature} if self.config.temperature > 0 else {}),
            )
        output = result[0, ids.shape[-1] :]
        return {
            "text": self.tokenizer.decode(output, skip_special_tokens=True),
            "usage": {"prompt_tokens": ids.shape[-1], "completion_tokens": len(output)},
            "model": self.config.model,
            "finish_reason": "length" if len(output) >= self.config.max_output_tokens else "stop",
        }


def create_backend(config: GenerationConfig):
    if config.backend == "extractive":
        return ExtractiveBackend(config)
    if config.backend in {"llama_cpp", "openai_compatible"}:
        return HttpBackend(config)
    return TransformersBackend(config)


def validate_citations(answer: str, evidence: list[dict]) -> dict:
    labels = list(dict.fromkeys(re.findall(r"\[C(\d+)\]", answer)))
    invalid = [label for label in labels if int(label) < 1 or int(label) > len(evidence)]
    cited = [
        {**evidence[int(label) - 1], "label": f"C{label}"}
        for label in labels
        if label not in invalid
    ]
    # This checks citation existence and numeric conflicts; it is NOT entailment verification.
    numeric_unsupported = []
    for sentence in re.findall(r"[^。！？]+[。！？]?(?:\s*\[C\d+\])*", answer):
        sentence_labels = re.findall(r"\[C(\d+)\]", sentence)
        if not sentence_labels:
            continue
        support = " ".join(
            evidence[int(label) - 1]["text"] for label in sentence_labels if label not in invalid
        )
        for number in re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?(?:天|日|月|年|元|%|倍)", sentence):
            if number not in support:
                numeric_unsupported.append(number)
    return {
        "labels": labels,
        "invalid_labels": invalid,
        "cited": cited,
        "numeric_unsupported": numeric_unsupported,
        "has_citations": bool(labels),
    }
