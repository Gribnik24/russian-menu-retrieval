"""Загрузка и локальная проверка версий моделей, использованных в статье"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from . import ROOT

MODELS = {
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "e5_base": "intfloat/multilingual-e5-base",
    "giga": "ai-sage/Giga-Embeddings-instruct-480M-0826",
    "qwen": "Qwen/Qwen3-Embedding-0.6B",
}
DIMENSIONS = {"minilm": 384, "e5_base": 768, "giga": 1024, "qwen": 1024}
COMMON_REQUIRED_FILES = {
    "README.md",
    "config.json",
    "modules.json",
    "1_Pooling/config.json",
    "tokenizer.json",
    "tokenizer_config.json",
}
SHA40 = re.compile(r"^[0-9a-f]{40}$")
SHA64 = re.compile(r"^[0-9a-f]{64}$")
WEIGHT = re.compile(r"^model(?:-(\d+)-of-(\d+))?\.safetensors$")
EXCLUDED_DIRS = {"onnx", "openvino", "tf", "flax", "gguf", "mlx", "quantized", ".eval_results"}


class DownloadError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Hub(Protocol):
    def snapshot(
        self, repo_id: str, revision: str, names: list[str], target: Path, *, force_download: bool
    ) -> None: ...


def read_json(path: Path) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise DownloadError("duplicate_json_key", f"Повтор ключа {key} в {path.name}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def json_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def read_object(path: Path) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise DownloadError("invalid_json_object", f"Файл {path.name} должен содержать JSON-объект")
    return value


def relative_name(name: str) -> str:
    if not isinstance(name, str) or not name or any(c in name for c in "\\:\0*?[]"):
        raise DownloadError("unsafe_path", "Недопустимое имя файла в метаданных")
    path = PurePosixPath(name)
    if path.is_absolute() or any(p in {"", ".", ".."} for p in name.split("/")):
        raise DownloadError("unsafe_path", "Путь файла выходит за каталог модели")
    if any(p.startswith(".") for p in path.parts):
        raise DownloadError("unsafe_path", "Скрытые пути не входят в комплект модели")
    return name


def child(base: Path, name: str) -> Path:
    relative_name(name)
    candidate = base / name
    if candidate.resolve() != candidate or not candidate.resolve().is_relative_to(base.resolve()):
        raise DownloadError("unsafe_path", "Ссылка выходит за каталог модели")
    return candidate


class Layout:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.config = self.root / "config"
        self.models = self.root / "models"
        self.cache = self.root / "cache"
        self.busy = self.config / ".model_download.lock"
        for path in [self.config, self.models, self.cache]:
            if path.resolve() != path or not path.resolve().is_relative_to(self.root):
                raise DownloadError(
                    "unsafe_path", "Каталог хранения выходит за исследовательский проект"
                )

    def target(self, key: str, sha: str) -> Path:
        return child(self.models, f"{key}/{sha}")

    def manifest(self, key: str) -> Path:
        return child(self.config, f"model_manifests/{key}.json")


def load_registry(root: Path) -> list[dict[str, Any]]:
    registry = read_object(root / "config/model_registry.json")
    if not isinstance(registry.get("models"), list):
        raise DownloadError("invalid_registry", "В реестре нужен список моделей")
    specs = registry["models"]
    if not all(isinstance(spec, dict) for spec in specs):
        raise DownloadError("invalid_registry", "Запись модели должна быть JSON-объектом")
    if [s.get("id") for s in specs] != list(MODELS):
        raise DownloadError(
            "invalid_registry", "В реестре должны быть ровно четыре согласованные модели"
        )
    for spec in specs:
        key = spec["id"]
        if spec["repo_id"] != MODELS[key] or spec["embedding_dimension"] != DIMENSIONS[key]:
            raise DownloadError(
                "invalid_registry", "Репозиторий или размерность не соответствуют протоколу"
            )
        if spec["model_card"] != "https://huggingface.co/" + spec["repo_id"]:
            raise DownloadError("invalid_registry", "Неверная ссылка на карточку модели")
        if not isinstance(spec["requested_revision"], str) or not spec["requested_revision"]:
            raise DownloadError("invalid_registry", "Не задана исходная ревизия")
        if spec["remote_code"] != {"required": key == "giga", "execution_approved": False}:
            raise DownloadError(
                "invalid_registry", "Загрузчик не разрешает исполнение кода моделей"
            )
        if (
            spec["encoding"]["quantization"] is not None
            or not spec["encoding"]["normalize_embeddings"]
        ):
            raise DownloadError(
                "invalid_registry", "Основное сравнение требует нормирования без квантования"
            )
        for name in spec.get("required_files", []):
            relative_name(name)
    return specs


def select_files(spec: dict[str, Any], files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(files, list) or not all(isinstance(entry, dict) for entry in files):
        raise DownloadError("invalid_inventory", "Перечень файлов должен быть списком объектов")
    chosen = []
    seen = set()
    for entry in files:
        name = entry["path"]
        if (
            not isinstance(name, str)
            or any(p in {"", ".", ".."} for p in name.split("/"))
            or any(c in name for c in "\\:\0*?[]")
        ):
            relative_name(name)
        # .gitattributes и служебные оценки не нужны; не передаём их SDK.
        parts = PurePosixPath(name).parts
        if any(p.startswith(".") or p.lower() in EXCLUDED_DIRS for p in parts):
            continue
        relative_name(name)
        if name.casefold() in seen:
            raise DownloadError("duplicate_path", "Дублирующиеся имена файлов в дереве репозитория")
        seen.add(name.casefold())
        leaf = PurePosixPath(name).name
        suffix = PurePosixPath(name).suffix.lower()
        include = bool(WEIGHT.fullmatch(leaf)) or leaf == "model.safetensors.index.json"
        include |= suffix in {".json", ".txt", ".model", ".spm", ".vocab", ".tiktoken", ".jinja"}
        include |= leaf.lower().startswith(("readme", "license", "licence", "notice"))
        include |= suffix == ".py" and spec["remote_code"]["required"]
        if leaf.endswith(".bin.index.json"):
            include = False
        if not include:
            continue
        size = entry.get("size")
        sha256, git_sha = entry.get("sha256"), entry.get("git_blob_sha1")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise DownloadError("missing_file_size", f"Нет размера выбранного файла {name}")
        if not (
            (isinstance(sha256, str) and SHA64.fullmatch(sha256))
            or (isinstance(git_sha, str) and SHA40.fullmatch(git_sha))
        ):
            raise DownloadError(
                "missing_remote_digest", f"Нет контрольной суммы выбранного файла {name}"
            )
        chosen.append({"path": name, "size": size, "sha256": sha256, "git_blob_sha1": git_sha})
    by_name = {f["path"]: f for f in chosen}
    missing = COMMON_REQUIRED_FILES.union(spec.get("required_files", [])) - by_name.keys()
    if missing:
        raise DownloadError(
            "missing_required_files", f"В ревизии нет обязательных файлов: {sorted(missing)}"
        )
    weights = [f for f in chosen if WEIGHT.fullmatch(PurePosixPath(f["path"]).name)]
    if not any(PurePosixPath(f["path"]).parent == PurePosixPath(".") for f in weights):
        raise DownloadError("missing_native_weights", "В ревизии нет штатных Safetensors")
    shard_groups: dict[tuple[str, int], set[int]] = {}
    families: dict[str, set[str]] = {}
    for entry in weights:
        path = PurePosixPath(entry["path"])
        match = WEIGHT.fullmatch(path.name)
        family = str(int(match[2])) if match and match[1] else "single"
        families.setdefault(str(path.parent), set()).add(family)
        if match and match[1]:
            total = int(match[2])
            shard_groups.setdefault((str(path.parent), total), set()).add(int(match[1]))
            index = (path.parent / "model.safetensors.index.json").as_posix()
            if index not in by_name:
                raise DownloadError("incomplete_shards", "У шардированных весов отсутствует индекс")
    for (_, total), indices in shard_groups.items():
        if total < 1 or total > len(weights) or indices != set(range(1, total + 1)):
            raise DownloadError("incomplete_shards", "Неполный набор шардов весов")
    if any(len(family) != 1 for family in families.values()):
        raise DownloadError(
            "ambiguous_native_weights", "В одном модуле найдено несколько комплектов штатных весов"
        )
    return sorted(chosen, key=lambda f: f["path"])


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def now() -> str:
    return datetime.now(UTC).isoformat()


def cache_environment(layout: Layout) -> dict[str, str]:
    guard_local_links(layout.cache)
    paths = {
        name: str(layout.cache / relative)
        for name, relative in {
            "HF_HOME": "huggingface",
            "HF_HUB_CACHE": "huggingface/hub",
            "HF_XET_CACHE": "huggingface/xet",
            "HF_ASSETS_CACHE": "huggingface/assets",
            "TRANSFORMERS_CACHE": "transformers",
            "HF_MODULES_CACHE": "modules",
            "SENTENCE_TRANSFORMERS_HOME": "sentence_transformers",
        }.items()
    }
    if any(
        Path(path).resolve() != Path(path) or not Path(path).resolve().is_relative_to(layout.root)
        for path in paths.values()
    ):
        raise DownloadError(
            "unsafe_path", "Вложенный каталог кэша выходит за исследовательский проект"
        )
    return paths


class HuggingFaceHub:
    """Клиент для скачивания недостающих или повреждённых файлов модели"""

    def __init__(self, layout: Layout):
        if "huggingface_hub" in sys.modules:
            raise DownloadError(
                "sdk_already_imported", "Запустите загрузчик отдельным процессом для изоляции кэша"
            )
        cache_paths = cache_environment(layout)
        os.environ.update(cache_paths)
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        for directory in cache_paths.values():
            Path(directory).mkdir(parents=True, exist_ok=True)
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise DownloadError(
                "missing_dependency", "Установите зависимости из requirements-download.txt"
            ) from exc
        self.token = os.environ.get("HF_TOKEN") or False
        self.download = snapshot_download

    def snapshot(
        self, repo_id: str, revision: str, names: list[str], target: Path, *, force_download: bool
    ) -> None:
        self.download(
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            local_dir=str(target),
            allow_patterns=names,
            force_download=force_download,
            max_workers=1,
            endpoint="https://huggingface.co",
            token=self.token,
        )


def load_manifest(layout: Layout, spec: dict[str, Any]) -> dict[str, Any]:
    path = layout.manifest(spec["id"])
    if not path.is_file():
        raise DownloadError("missing_manifest", f"Нет манифеста модели {spec['id']}")
    manifest = read_object(path)
    if (
        manifest.get("schema_version") != 1
        or manifest.get("status") != "complete"
        or manifest.get("model_id") != spec["id"]
    ):
        raise DownloadError("invalid_manifest", "Неверный манифест модели")
    if manifest.get("repo_id") != spec["repo_id"] or manifest.get("spec_sha256") != json_hash(spec):
        raise DownloadError(
            "registry_changed", "Параметры модели в реестре расходятся с опубликованным манифестом"
        )
    sha = manifest.get("commit_sha")
    if not isinstance(sha, str) or not SHA40.fullmatch(sha):
        raise DownloadError("invalid_commit", "Нужен полный 40-символьный commit SHA")
    if manifest.get("code_revision") != (sha if spec["remote_code"]["required"] else None):
        raise DownloadError("invalid_commit", "Версия кода не совпадает с версией модели")
    expected = manifest["expected_files"]
    if select_files(spec, expected) != expected:
        raise DownloadError("invalid_inventory", "Некорректный перечень закреплённых файлов")
    files = manifest["files"]
    if [f["path"] for f in files] != [f["path"] for f in expected] or any(
        f["size"] != pin["size"] or not SHA64.fullmatch(f["sha256"])
        or (pin["sha256"] is not None and pin["sha256"] != f["sha256"])
        for f, pin in zip(files, expected)
    ):
        raise DownloadError("invalid_inventory", "Перечень проверенных файлов не совпадает с ожидаемым")
    return manifest


def hashes(path: Path) -> tuple[str, str]:
    sha256 = hashlib.sha256()
    git_sha = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha256.update(chunk)
            git_sha.update(chunk)
    return sha256.hexdigest(), git_sha.hexdigest()


def inspect_files(
    target: Path, files: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    verified, missing, corrupt = [], [], []
    for entry in files:
        path = child(target, entry["path"])
        if not path.exists():
            missing.append(entry["path"])
            continue
        if not path.is_file() or path.stat().st_size != entry["size"]:
            corrupt.append(entry["path"])
            continue
        sha256, git_sha = hashes(path)
        if (entry.get("sha256") and sha256 != entry["sha256"]) or (
            entry.get("git_blob_sha1") and git_sha != entry["git_blob_sha1"]
        ):
            corrupt.append(entry["path"])
            continue
        verified.append({"path": entry["path"], "size": entry["size"], "sha256": sha256})
    return verified, missing, corrupt


def validate_code_reference(reference: Any, expected: set[str]) -> None:
    if reference is None:
        return
    if not isinstance(reference, str) or "." not in reference:
        raise DownloadError(
            "invalid_code_reference", "Некорректная ссылка на пользовательский Python-модуль"
        )
    if "--" in reference:
        raise DownloadError(
            "external_code_dependency", "Конфигурация требует кода другого репозитория"
        )
    module = reference.rsplit(".", 1)[0].replace(".", "/")
    relative_name(module)
    if module + ".py" not in expected and module + "/__init__.py" not in expected:
        raise DownloadError("missing_code_file", f"В комплекте нет Python-модуля {module}")


def validate_auto_maps(value: Any, expected: set[str]) -> None:
    if isinstance(value, dict):
        auto_map = value.get("auto_map")
        if auto_map is not None:
            if not isinstance(auto_map, dict):
                raise DownloadError("invalid_auto_map", "auto_map должен быть объектом")
            for reference in auto_map.values():
                references = reference if isinstance(reference, list) else [reference]
                for item in references:
                    validate_code_reference(item, expected)
        for key, child_value in value.items():
            if key != "auto_map":
                validate_auto_maps(child_value, expected)
    elif isinstance(value, list):
        for item in value:
            validate_auto_maps(item, expected)


def guard_local_links(target: Path) -> None:
    if target.is_symlink() or target.is_junction():
        raise DownloadError("unexpected_link", "Ссылка вместо каталога модели")
    for path in target.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise DownloadError(
                "unexpected_link", "Ссылки в каталоге модели и его кэше не поддерживаются"
            )


def validate_artifacts(target: Path, files: list[dict[str, Any]]) -> None:
    guard_local_links(target)
    expected = {f["path"] for f in files}
    for path in target.rglob("*"):
        relative = path.relative_to(target)
        if relative.parts[0] == ".cache":
            continue
        if path.is_file() and relative.as_posix() not in expected:
            raise DownloadError(
                "unexpected_file", f"Лишний файл в комплекте: {relative.as_posix()}"
            )
    for entry in files:
        leaf = PurePosixPath(entry["path"]).name
        if leaf.endswith("config.json") or (leaf.startswith("config_") and leaf.endswith(".json")):
            validate_auto_maps(read_object(child(target, entry["path"])), expected)
        if entry["path"].endswith("model.safetensors.index.json"):
            index = read_object(child(target, entry["path"]))
            base = PurePosixPath(entry["path"]).parent
            referenced = {
                (base / relative_name(name)).as_posix() for name in index["weight_map"].values()
            }
            native = {
                name
                for name in expected
                if PurePosixPath(name).parent == base and WEIGHT.fullmatch(PurePosixPath(name).name)
            }
            if not referenced or referenced != native:
                raise DownloadError("incomplete_shards", "Индекс ссылается на отсутствующие шарды")
    modules = read_json(target / "modules.json")
    if not isinstance(modules, list) or not modules:
        raise DownloadError("invalid_modules", "Не задан состав модулей Sentence Transformers")
    for module in modules:
        if (
            not isinstance(module, dict)
            or not isinstance(module.get("path"), str)
            or not isinstance(module.get("type"), str)
            or not module["type"]
        ):
            raise DownloadError("invalid_modules", "Модуль должен содержать путь и тип")
        if not module["type"].startswith("sentence_transformers."):
            validate_code_reference(module["type"], expected)
        directory = module.get("path", "")
        if directory:
            relative_name(directory)
            if not any(name.startswith(directory + "/") for name in expected):
                if module.get("type") != "sentence_transformers.models.Normalize":
                    raise DownloadError("missing_module", f"Нет файлов модуля {directory}")


def verify_one(layout: Layout, spec: dict[str, Any]) -> dict[str, Any]:
    manifest = load_manifest(layout, spec)
    sha = manifest["commit_sha"]
    target = layout.target(spec["id"], sha)
    verified, missing, corrupt = inspect_files(target, manifest["expected_files"])
    if missing or corrupt or verified != manifest.get("files"):
        raise DownloadError(
            "local_integrity_error", "Не хватает файлов либо не совпадают размеры/контрольные суммы"
        )
    validate_artifacts(target, manifest["expected_files"])
    return {
        "id": spec["id"],
        "repo_id": spec["repo_id"],
        "commit_sha": sha,
        "status": "complete",
        "verified_bytes": sum(f["size"] for f in verified),
        "manifest": str(layout.manifest(spec["id"])),
    }


@contextmanager
def exclusive_download(layout: Layout) -> Iterator[None]:
    layout.config.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(layout.busy, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise DownloadError(
            "download_in_progress", "Другой запуск уже скачивает модели; проверьте файл блокировки"
        ) from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps({"pid": os.getpid(), "started_at": now()}))
        yield
    finally:
        layout.busy.unlink(missing_ok=True)


def download_models(
    layout: Layout, specs: list[dict[str, Any]], factory: Callable[[Layout], Hub]
) -> list[dict[str, Any]]:
    results = []
    client: Hub | None = None

    with exclusive_download(layout):
        for spec in specs:
            key = spec["id"]
            try:
                manifest = load_manifest(layout, spec)
                sha = manifest["commit_sha"]
                expected = manifest["expected_files"]
                target = layout.target(key, sha)
                guard_local_links(target)  # Включая .cache, до любых записей SDK.
                verified, missing, corrupt = inspect_files(target, expected)
                pending = set(missing + corrupt)
                required_bytes = sum(f["size"] for f in expected if f["path"] in pending)
                free = shutil.disk_usage(layout.root).free
                print(
                    json.dumps(
                        {
                            "event": "preflight",
                            "id": key,
                            "commit_sha": sha,
                            "expected_bytes": sum(f["size"] for f in expected),
                            "pending_bytes": required_bytes,
                            "free_bytes": free,
                            "space_estimate_scope": "payload_only",
                            "target": str(target),
                        },
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                if required_bytes > free:
                    raise DownloadError(
                        "insufficient_disk_space",
                        "Недостаточно свободного места для выбранных файлов",
                    )
                if missing or corrupt:
                    target.mkdir(parents=True, exist_ok=True)
                    if client is None:
                        client = factory(layout)
                    if missing:
                        client.snapshot(spec["repo_id"], sha, missing, target, force_download=False)
                    if corrupt:
                        client.snapshot(spec["repo_id"], sha, corrupt, target, force_download=True)
                    verified, missing, corrupt = inspect_files(target, expected)
                if missing or corrupt or verified != manifest["files"]:
                    raise DownloadError(
                        "download_integrity_error", "После скачивания комплект не прошёл проверку"
                    )
                validate_artifacts(target, expected)
                results.append(
                    {
                        "id": key,
                        "repo_id": spec["repo_id"],
                        "commit_sha": sha,
                        "status": "complete",
                        "verified_bytes": sum(f["size"] for f in verified),
                        "manifest": str(layout.manifest(key)),
                    }
                )
            except Exception as exc:
                error = {
                    "code": exc.code
                    if isinstance(exc, DownloadError)
                    else "model_operation_failed",
                    "message": str(exc)
                    if isinstance(exc, DownloadError)
                    else f"Операция модели не завершена ({type(exc).__name__})",
                }
                results.append(
                    {"id": key, "repo_id": spec["repo_id"], "status": "failed", "error": error}
                )
        atomic_json(
            layout.config / "model_download_report.json", {"schema_version": 1, "models": results}
        )
    return results


def main(
    argv: list[str] | None = None,
    *,
    root: Path = ROOT,
    hub_factory: Callable[[Layout], Hub] = HuggingFaceHub,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="Локальный план без сети (по умолчанию)")
    modes.add_argument("--download", action="store_true", help="Явно разрешить скачивание файлов")
    modes.add_argument(
        "--verify-local", action="store_true", help="Проверить манифесты и файлы без сети"
    )
    parser.add_argument("--model", choices=list(MODELS), help="Одна модель; иначе все четыре")
    args = parser.parse_args(argv)
    mode = "download" if args.download else "verify-local" if args.verify_local else "plan"
    try:
        layout = Layout(root)
        specs = [
            s for s in load_registry(layout.root) if args.model is None or s["id"] == args.model
        ]
        if args.download:
            results = download_models(layout, specs, hub_factory)
        else:
            results = []
            for spec in specs:
                if mode == "plan":
                    manifest = load_manifest(layout, spec)
                    sha = manifest["commit_sha"]
                    results.append(
                        {
                            "id": spec["id"],
                            "repo_id": spec["repo_id"],
                            "embedding_dimension": spec["embedding_dimension"],
                            "commit_sha": sha,
                            "expected_bytes": sum(f["size"] for f in manifest["expected_files"]),
                            "target": str(layout.target(spec["id"], sha)),
                            "state": "pinned",
                        }
                    )
                else:
                    try:
                        if layout.busy.exists():
                            raise DownloadError(
                                "download_in_progress", "Во время скачивания проверка недоступна"
                            )
                        results.append(verify_one(layout, spec))
                    except (DownloadError, OSError, ValueError, KeyError, TypeError) as exc:
                        results.append(
                            {
                                "id": spec["id"],
                                "status": "failed",
                                "error": {
                                    "code": exc.code
                                    if isinstance(exc, DownloadError)
                                    else "invalid_local_artifact"
                                },
                            }
                        )
        print(
            json.dumps(
                {"schema_version": 1, "mode": mode, "models": results}, ensure_ascii=False, indent=2
            )
        )
        return int(any(m.get("status") == "failed" for m in results))
    except (DownloadError, OSError, ValueError, KeyError, TypeError) as exc:
        print(
            json.dumps(
                {
                    "mode": mode,
                    "status": "failed",
                    "error": {
                        "code": exc.code
                        if isinstance(exc, DownloadError)
                        else "invalid_configuration",
                        "message": str(exc)
                        if isinstance(exc, DownloadError)
                        else f"Не удалось обработать конфигурацию ({type(exc).__name__})",
                    },
                },
                ensure_ascii=False,
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
