from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import InferenceClient

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}
HF_MODEL_ID = "Salesforce/blip-image-captioning-base"
HF_INFERENCE_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL_ID}"


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _hf_headers() -> dict[str, str]:
    token = os.getenv("HF_API_TOKEN", "").strip()
    if not token:
        raise SystemExit("HF_API_TOKEN is not set")
    return {"Authorization": f"Bearer {token}"}


def _extract_caption_from_hf_output(output: Any) -> str | None:
    if isinstance(output, str):
        caption = output.strip()
        return caption or None

    if isinstance(output, dict):
        for key in ("generated_text", "caption", "text"):
            value = output.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    if isinstance(output, list) and output:
        first = output[0]
        if isinstance(first, dict):
            value = first.get("generated_text")
            if isinstance(value, str) and value.strip():
                return value.strip()
        if isinstance(first, str) and first.strip():
            return first.strip()

    return None


def generate_caption_via_hf(image_bytes: bytes) -> str:
    token = os.getenv("HF_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_API_TOKEN is not set")

    try:
        client = InferenceClient(model=HF_MODEL_ID, token=token, timeout=60)
        output = client.image_to_text(image_bytes)
        caption = _extract_caption_from_hf_output(output)
        if caption:
            return caption
        raise RuntimeError("Unexpected Hugging Face response from InferenceClient")
    except Exception:
        # Legacy fallback
        pass

    resp = requests.post(
        HF_INFERENCE_URL,
        headers=_hf_headers(),
        data=image_bytes,
        timeout=60,
    )
    try:
        payload: Any = resp.json()
    except Exception:
        payload = None

    if resp.status_code >= 400:
        msg = None
        if isinstance(payload, dict):
            msg = payload.get("error")
        if resp.status_code == 410:
            raise RuntimeError(
                (msg or "Hugging Face returned 410 Gone")
                + ". This token/model likely requires Inference Providers routing."
            )
        raise RuntimeError(msg or f"Hugging Face API error ({resp.status_code})")

    caption = _extract_caption_from_hf_output(payload)
    if caption:
        return caption

    raise RuntimeError("Unexpected Hugging Face response")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    uploads_root = (repo_root / "uploads").resolve()
    out_dir = repo_root / "prediction_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, str]] = {}

    if not uploads_root.exists():
        raise SystemExit(f"uploads folder not found: {uploads_root}")

    for album_dir in sorted([p for p in uploads_root.iterdir() if p.is_dir() and not p.name.startswith(".")]):
        album = album_dir.name
        album_results: dict[str, str] = {}
        for img_path in sorted([p for p in album_dir.iterdir() if p.is_file() and _allowed_file(p.name)]):
            caption = generate_caption_via_hf(img_path.read_bytes())
            album_results[img_path.name] = caption
        if album_results:
            results[album] = album_results

    out_path = out_dir / "captions.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
