from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np

from .config import EmbeddingConfig
from .io import resolve_path, sha256_file


def normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


class LsaEmbedder:
    """CPU-only lexical semantic baseline. This is explicitly not a neural model."""

    def __init__(self, config: EmbeddingConfig, state_dir: Path):
        self.config, self.state_dir = config, state_dir
        self.vectorizer = self.svd = None
        self.dimension = config.dimension

    def fit(self, texts: list[str]) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 3),
            max_features=60000,
            min_df=2,
            sublinear_tf=True,
            dtype=np.float32,
        )
        stride = max(1, len(texts) // self.config.fit_sample_size)
        training = texts[::stride][: self.config.fit_sample_size]
        sparse = self.vectorizer.fit_transform(training)
        self.dimension = min(self.config.dimension, sparse.shape[0] - 1, sparse.shape[1] - 1)
        if self.dimension < 2:
            raise ValueError("Need at least 3 distinct documents for the LSA baseline")
        self.svd = TruncatedSVD(n_components=self.dimension, n_iter=4, random_state=42)
        self.svd.fit(sparse)

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        if self.svd is None:
            raise RuntimeError("LSA embedder must be fitted or loaded")
        return normalize(self.svd.transform(self.vectorizer.transform(texts)))

    def save(self) -> dict:
        path = self.state_dir / "lsa.joblib"
        joblib.dump(
            {"vectorizer": self.vectorizer, "svd": self.svd, "dimension": self.dimension}, path
        )
        return {
            "kind": "lsa",
            "dimension": self.dimension,
            "state_sha256": sha256_file(path),
            "neural": False,
        }

    def load(self, metadata: dict) -> None:
        path = self.state_dir / "lsa.joblib"
        if sha256_file(path) != metadata["state_sha256"]:
            raise ValueError("Index embedding state checksum mismatch")
        # This pickle is produced locally and checksum-bound to this index.
        # Never load an index/metadata pair received from an untrusted party.
        state = joblib.load(path)
        self.vectorizer, self.svd, self.dimension = (
            state["vectorizer"],
            state["svd"],
            state["dimension"],
        )


class OnnxEmbedder:
    def __init__(self, config: EmbeddingConfig, state_dir: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.config = config
        folder = resolve_path(config.model_path)
        self.model_file = folder / "onnx/model_quantized.onnx"
        self.tokenizer_file = folder / "tokenizer.json"
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_file), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_file))
        self.tokenizer.enable_truncation(max_length=config.token_limit)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.dimension = 512
        self.provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))

    def fit(self, texts: list[str]) -> None:
        pass

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        if query:
            texts = [self.config.query_instruction + text for text in texts]
        outputs = []
        for start in range(0, len(texts), self.config.batch_size):
            encoded = self.tokenizer.encode_batch(texts[start : start + self.config.batch_size])
            inputs = {
                "input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encoded], dtype=np.int64),
                "token_type_ids": np.asarray([e.type_ids for e in encoded], dtype=np.int64),
            }
            result = self.session.run(
                None, {k: v for k, v in inputs.items() if k in self.input_names}
            )[0]
            vector = result[:, 0, :] if result.ndim == 3 else result
            outputs.append(vector)
        return (
            normalize(np.concatenate(outputs, axis=0))
            if outputs
            else np.empty((0, self.dimension), dtype=np.float32)
        )

    def save(self) -> dict:
        return {
            "kind": "onnx",
            "dimension": self.dimension,
            "model_sha256": sha256_file(self.model_file),
            "tokenizer_sha256": sha256_file(self.tokenizer_file),
            "provenance": self.provenance,
            "neural": True,
            "token_limit": self.config.token_limit,
        }

    def load(self, metadata: dict) -> None:
        if (
            sha256_file(self.model_file) != metadata["model_sha256"]
            or sha256_file(self.tokenizer_file) != metadata["tokenizer_sha256"]
        ):
            raise ValueError(
                "Embedding model changed. Rebuild the index with a new versioned path."
            )


class SentenceTransformerEmbedder:
    def __init__(self, config: EmbeddingConfig, state_dir: Path):
        from sentence_transformers import SentenceTransformer

        self.config = config
        self.model = SentenceTransformer(
            config.model_path, revision=config.model_revision, trust_remote_code=False
        )
        self.model.max_seq_length = config.token_limit
        self.dimension = self.model.get_sentence_embedding_dimension()

    def fit(self, texts: list[str]) -> None:
        pass

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        if query:
            texts = [self.config.query_instruction + text for text in texts]
        return self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

    def save(self) -> dict:
        return {
            "kind": "sentence_transformer",
            "model_path": self.config.model_path,
            "model_revision": self.config.model_revision,
            "dimension": self.dimension,
            "neural": True,
            "token_limit": self.config.token_limit,
        }

    def load(self, metadata: dict) -> None:
        if (
            metadata["model_path"] != self.config.model_path
            or metadata.get("model_revision") != self.config.model_revision
            or metadata["dimension"] != self.dimension
        ):
            raise ValueError("Embedding config differs from index; rebuild it")


def create_embedder(config: EmbeddingConfig, state_dir: Path):
    return {
        "lsa": LsaEmbedder,
        "onnx": OnnxEmbedder,
        "sentence_transformer": SentenceTransformerEmbedder,
    }[config.kind](config, state_dir)
