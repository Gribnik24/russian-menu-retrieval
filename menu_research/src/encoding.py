"""Pinned offline encoders. Importing this module never imports Torch or model code"""

import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path

from . import ROOT, downloads


def offline_environment() -> None:
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[key] = "1"
    os.environ["HF_HOME"] = str(ROOT / "cache" / "runtime_hf")
    os.environ["HF_MODULES_CACHE"] = str(ROOT / "cache" / "runtime_modules")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def model_spec(model_id: str) -> dict:
    specs = {s["id"]: s for s in downloads.load_registry(ROOT)}
    if model_id not in specs:
        raise ValueError(f"Unknown model: {model_id}")
    spec = specs[model_id]
    sha = downloads.load_manifest(downloads.Layout(ROOT), spec)["commit_sha"]
    model_root = Path(os.environ.get("MENU_RESEARCH_MODELS", ROOT / "models"))
    path = model_root / model_id / sha
    downloads.guard_local_links(path)
    return {**spec, "path": path, "commit_sha": sha}


def verify_model_files(spec: dict, *, weights: bool = False) -> dict:
    base_spec = {k: v for k, v in spec.items() if k not in ("path", "commit_sha")}
    manifest = downloads.load_manifest(downloads.Layout(ROOT), base_spec)
    if manifest["commit_sha"] != spec["commit_sha"]:
        raise ValueError("Model revision changed since the encoder was configured")
    expected = {record["path"] for record in manifest["files"]}
    present = {
        p.relative_to(spec["path"]).as_posix()
        for p in spec["path"].rglob("*")
        if p.is_file() and p.relative_to(spec["path"]).parts[0] != ".cache"
    }
    if present != expected:
        raise ValueError("Unexpected or missing local model files")
    for record in manifest["files"]:
        path = downloads.child(spec["path"], record["path"])
        if path.stat().st_size != record["size"]:
            raise ValueError(f"Missing or changed model file: {record['path']}")
        if weights or (spec["remote_code"]["required"] and path.suffix != ".safetensors"):
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError(f"Model checksum mismatch: {record['path']}")
    return manifest


def format_input(spec: dict, text: str, kind: str) -> str:
    if kind not in ("query", "document") or not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty query or document")
    return spec["encoding"][kind + "_template"].format(text=text)


def load_tokenizer(spec: dict):
    offline_environment()
    verify_model_files(spec)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(spec["path"]), use_fast=True, local_files_only=True, trust_remote_code=False
    )
    if spec["id"] == "qwen":
        tokenizer.padding_side = "left"
    if spec["encoding"]["pooling"] == "latent_attention_native":
        # Same padding token/side as the native model's add_pad_token(). No model code runs here.
        tokenizer.pad_token_id = 0
        tokenizer.padding_side = "right"
    return tokenizer


def token_count(tokenizer, spec: dict, text: str, kind: str = "document") -> int:
    return len(
        tokenizer(format_input(spec, text, kind), add_special_tokens=True, truncation=False)[
            "input_ids"
        ]
    )


def available_memory() -> int:
    import psutil

    return psutil.virtual_memory().available


def model_memory_estimate(spec: dict, dtype: str = "float32") -> int:
    config = json.loads((spec["path"] / "config.json").read_text(encoding="utf-8"))
    source_bytes = (
        2 if config.get("dtype", config.get("torch_dtype")) in ("bfloat16", "float16") else 4
    )
    target_bytes = 4 if dtype == "float32" else 2
    weights = sum(p.stat().st_size for p in spec["path"].glob("*.safetensors"))
    return int(weights * target_bytes / source_bytes) + 1536 * 1024**2


def mean_pool(hidden, attention_mask):
    mask = attention_mask.bool()
    if not mask.any(dim=1).all():
        raise ValueError("Empty attention mask")
    return hidden.masked_fill(~mask[..., None], 0).float().sum(dim=1) / mask.sum(
        dim=1, keepdim=True
    )


def last_token_pool(hidden, attention_mask):
    import torch

    mask = attention_mask.bool()
    if not mask.any(dim=1).all():
        raise ValueError("Empty attention mask")
    positions = (
        torch.arange(mask.shape[1], device=mask.device)
        .expand_as(mask)
        .masked_fill(~mask, -1)
        .max(dim=1)
        .values
    )
    return hidden[torch.arange(mask.shape[0], device=mask.device), positions]


class ModelAdapter:
    def __init__(
        self, model_id: str, *, device="cpu", dtype="float32", threads=4, allow_reviewed_code=False
    ):
        self.spec = model_spec(model_id)
        if device not in ("cpu", "cuda") or dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError("Explicit cpu/cuda device and float dtype required")
        if dtype == "float16" and device == "cpu":
            raise ValueError("CPU float16 is not an approved execution profile")
        if type(threads) is not int or threads < 1:
            raise ValueError("Invalid thread count")
        self.device, self.dtype, self.threads = device, dtype, threads
        self.allow_reviewed_code = allow_reviewed_code
        self.tokenizer = self.model = None

    def load(self):
        if self.model is not None:
            return self
        remote = self.spec["remote_code"]["required"]
        if remote and not (
            self.spec["remote_code"]["execution_approved"] or self.allow_reviewed_code
        ):
            raise ValueError("Giga requires explicit consent to execute the reviewed pinned code")
        if self.device == "cpu" and available_memory() < model_memory_estimate(
            self.spec, self.dtype
        ):
            raise MemoryError(
                "Insufficient available memory for model weights plus execution reserve"
            )
        self.tokenizer = load_tokenizer(self.spec)
        import torch
        from transformers import AutoModel

        torch.set_num_threads(self.threads)
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        if self.device == "cuda" and torch.cuda.mem_get_info()[0] < model_memory_estimate(
            self.spec, self.dtype
        ):
            raise MemoryError("Insufficient available CUDA memory")
        self.model = AutoModel.from_pretrained(
            str(self.spec["path"]),
            local_files_only=True,
            trust_remote_code=remote,
            use_safetensors=True,
            torch_dtype=getattr(torch, self.dtype),
            low_cpu_mem_usage=True,
            device_map={"": self.device},
            attn_implementation="eager",
        )
        self.model.eval()
        return self

    def encode(self, texts: list[str], *, kind="document", batch_size=1):
        import numpy as np

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Invalid batch size")
        if kind not in ("document", "query"):
            raise ValueError("Unknown encoding role")
        if not texts:
            return np.empty((0, self.spec["embedding_dimension"]), dtype=np.float32)
        self.load()
        import torch

        vectors = []
        for start in range(0, len(texts), batch_size):
            raw = texts[start : start + batch_size]
            lengths = [token_count(self.tokenizer, self.spec, text, kind) for text in raw]
            if max(lengths) > self.spec["encoding"]["max_sequence_length"]:
                raise ValueError(
                    "Input exceeds context; prepare shared fact blocks, never truncate"
                )
            batch = self.tokenizer(
                [format_input(self.spec, text, kind) for text in raw],
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.inference_mode():
                if self.spec["encoding"]["pooling"] == "latent_attention_native":
                    pooled = self.model(**batch, return_embeddings=True)
                else:
                    hidden = (
                        self.model(**batch, use_cache=False).last_hidden_state
                        if self.spec["id"] == "qwen"
                        else self.model(**batch).last_hidden_state
                    )
                    pool = (
                        last_token_pool
                        if self.spec["encoding"]["pooling"] == "last_non_padding_token"
                        else mean_pool
                    )
                    pooled = pool(hidden, batch["attention_mask"])
                norms = pooled.float().norm(dim=1, keepdim=True)
                if not torch.isfinite(pooled).all() or (norms <= 0).any():
                    raise ValueError("Nonfinite or zero model vector")
                vectors.append((pooled.float() / norms).cpu().numpy())
        result = np.concatenate(vectors)
        if result.shape != (len(texts), self.spec["embedding_dimension"]):
            raise ValueError("Unexpected embedding dimension")
        return result


def environment_info() -> dict:
    packages = {}
    for name in (
        "torch",
        "transformers",
        "tokenizers",
        "numpy",
        "accelerate",
        "ipykernel",
        "nbclient",
        "nbformat",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "logical_cores": os.cpu_count(),
        "available_memory_bytes": available_memory(),
        "packages": packages,
    }
