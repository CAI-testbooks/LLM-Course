# Adapted from the supplied 知医 project, app/engine.py. See SOURCES.md.
import hashlib
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/semantic"
DB = CACHE / "knowledge.sqlite"
RAW = CACHE / "medical.json"
CURATED = ROOT / "disease/authority.json"
COMMIT = "643eccb0dc53635cc14a9a9f3cdb39372a80af62"
SOURCE = f"https://github.com/liuhuanyong/QASystemOnMedicalKG/blob/{COMMIT}/data/medical.json"
MODEL = CACHE / "bge-small-zh.onnx"
VOCAB = CACHE / "tokenizer.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def grams(text):
    return [w[i:i + 2] for w in re.findall(r"[\u3400-\u9fff0-9a-z]+", text.lower())
            for i in range(max(1, len(w) - 1))]


class Encoder:
    """BGE-small-zh-v1.5 INT8, normalized CLS vectors."""
    def __init__(self, threads=2):
        config = ort.SessionOptions()
        config.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(MODEL), config, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(VOCAB))
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tok.enable_truncation(max_length=128)

    def encode(self, texts):
        batch = self.tok.encode_batch(texts)
        ids = np.asarray([item.ids for item in batch], dtype=np.int64)
        mask = np.asarray([item.attention_mask for item in batch], dtype=np.int64)
        hidden = self.net.run(None, {"input_ids": ids, "attention_mask": mask,
                                    "token_type_ids": np.zeros_like(ids)})[0]
        cls = hidden[:, 0, :]
        return cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-9)

    def query(self, question):
        return self.encode(["为这个句子生成表示以用于检索相关文章：" + question])[0]
