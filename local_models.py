from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_ROOT = PROJECT_ROOT / "models" / "sd"


def ensure_model_root() -> Path:
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    return MODEL_ROOT


def discover_local_models() -> list[dict[str, str]]:
    root = ensure_model_root()
    found: list[dict[str, str]] = []
    seen: set[str] = set()

    for index_file in root.rglob("model_index.json"):
        model_dir = index_file.parent.resolve()
        model_path = str(model_dir)
        if model_path in seen:
            continue
        seen.add(model_path)
        found.append(
            {
                "label": model_dir.relative_to(root).as_posix(),
                "value": model_path,
            }
        )

    return sorted(found, key=lambda item: item["label"].lower())


def infer_model_bias(model_path: str) -> str:
    name = Path(model_path).name.lower()
    anime_keywords = (
        "anime",
        "anything",
        "counterfeit",
        "meina",
        "mistoon",
        "abyssorange",
        "pastel",
        "toon",
        "manga",
        "ghibli",
    )
    realistic_keywords = (
        "realistic",
        "realism",
        "photo",
        "photoreal",
        "juggernaut",
    )

    if any(keyword in name for keyword in anime_keywords):
        return "anime"
    if any(keyword in name for keyword in realistic_keywords):
        return "realistic"
    return "general"
