from __future__ import annotations

from flask import Flask, jsonify, redirect, render_template, request, send_from_directory, url_for
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import InferenceClient
from werkzeug.utils import secure_filename

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

HF_MODEL_ID = "Salesforce/blip-image-captioning-base"
HF_INFERENCE_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL_ID}"

UPLOAD_ROOT = Path(app.config['UPLOAD_FOLDER']).resolve()
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)


def _safe_album_name(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return ""

    # Keep it human-ish but safe for directories.
    name = re.sub(r"\s+", "-", name)
    name = re.sub(r"[^a-zA-Z0-9_-]", "", name)
    name = name.strip("-_")
    return name[:64]


def _album_dir(album: str) -> Path:
    # Album in URLs is expected to already be safe.
    album_safe = _safe_album_name(album)
    if not album_safe:
        raise ValueError("Invalid album name")
    album_path = (UPLOAD_ROOT / album_safe).resolve()
    if UPLOAD_ROOT not in album_path.parents:
        raise ValueError("Invalid album path")
    album_path.mkdir(parents=True, exist_ok=True)
    return album_path


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _list_albums() -> list[str]:
    albums: list[str] = []
    for p in UPLOAD_ROOT.iterdir():
        if p.is_dir() and not p.name.startswith("."):
            albums.append(p.name)
    return sorted(albums, key=str.lower)


def _list_images(album: str) -> list[str]:
    album_path = _album_dir(album)
    images: list[str] = []
    for p in album_path.iterdir():
        if p.is_file() and _allowed_file(p.name):
            images.append(p.name)
    return sorted(images, key=str.lower)


def _captions_path(album: str) -> Path:
    return _album_dir(album) / ".captions.json"


def _read_captions(album: str) -> dict[str, str]:
    path = _captions_path(album)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except Exception:
        logger.exception("Failed to read captions cache")
    return {}


def _write_captions(album: str, captions: dict[str, str]) -> None:
    path = _captions_path(album)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(captions, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _hf_headers() -> dict[str, str]:
    token = os.getenv("HF_API_TOKEN", "").strip()
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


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
    """Generate a caption using Hugging Face.

    Prefer the modern `huggingface_hub.InferenceClient` (Inference Providers routing).
    Fall back to the legacy `api-inference` endpoint if needed.
    """

    token = os.getenv("HF_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_API_TOKEN is not set")

    # Primary: Inference Providers via huggingface_hub (recommended by HF docs).
    try:
        client = InferenceClient(model=HF_MODEL_ID, token=token, timeout=60)
        output = client.image_to_text(image_bytes)
        caption = _extract_caption_from_hf_output(output)
        if caption:
            return caption
        raise RuntimeError("Unexpected Hugging Face response from InferenceClient")
    except Exception as e:
        # Secondary: legacy endpoint (some accounts/models may still work here).
        logger.warning("InferenceClient captioning failed; falling back to legacy endpoint: %s", e)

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
                + ". Your account/model likely requires the new Inference Providers route. "
                + "Ensure your token has permission to make Inference Provider calls."
            )
        raise RuntimeError(msg or f"Hugging Face API error ({resp.status_code})")

    caption = _extract_caption_from_hf_output(payload)
    if caption:
        return caption

    raise RuntimeError("Unexpected Hugging Face response")

@app.get("/")
def index():
    return render_template("index.html", albums=_list_albums())

@app.post("/albums")
def create_album():
    album = _safe_album_name(request.form.get("album", ""))
    if not album:
        return redirect(url_for("index"))
    _album_dir(album)
    return redirect(url_for("view_album", album=album))


@app.get("/albums/<album>")
def view_album(album: str):
    album_safe = _safe_album_name(album)
    images = _list_images(album_safe)
    return render_template("album.html", album=album_safe, images=images)


@app.post("/albums/<album>/upload")
def upload_images(album: str):
    album_safe = _safe_album_name(album)
    album_path = _album_dir(album_safe)
    files = request.files.getlist("files")
    if not files:
        return redirect(url_for("view_album", album=album_safe))

    for f in files:
        if not f or not f.filename:
            continue
        if not _allowed_file(f.filename):
            continue

        filename = secure_filename(f.filename)
        if not filename:
            continue

        dest = (album_path / filename).resolve()
        if album_path not in dest.parents:
            continue
        f.save(dest)

    return redirect(url_for("view_album", album=album_safe))


@app.get("/uploads/<album>/<path:filename>")
def uploaded_file(album: str, filename: str):
    album_safe = _safe_album_name(album)
    album_path = _album_dir(album_safe)
    return send_from_directory(album_path, filename)


@app.get("/api/caption/<album>/<path:filename>")
def api_caption(album: str, filename: str):
    album_safe = _safe_album_name(album)
    filename_safe = secure_filename(filename)
    if not filename_safe or not _allowed_file(filename_safe):
        return jsonify({"error": "Invalid file"}), 400

    album_path = _album_dir(album_safe)
    image_path = (album_path / filename_safe).resolve()
    if album_path not in image_path.parents or not image_path.exists():
        return jsonify({"error": "Not found"}), 404

    captions = _read_captions(album_safe)
    if filename_safe in captions:
        return jsonify({"caption": captions[filename_safe], "cached": True})

    if not os.getenv("HF_API_TOKEN"):
        return (
            jsonify({"error": "HF_API_TOKEN is not set; cannot generate captions."}),
            503,
        )

    try:
        caption = generate_caption_via_hf(image_path.read_bytes())
        captions[filename_safe] = caption
        _write_captions(album_safe, captions)
        return jsonify({"caption": caption, "cached": False})
    except Exception as e:
        logger.exception("Caption generation failed")
        return jsonify({"error": str(e)}), 502

@app.get("/health")
def health_check():
    return jsonify(
        {
            "status": "healthy",
            "hf_model": HF_MODEL_ID,
            "hf_token_configured": bool(os.getenv("HF_API_TOKEN")),
        }
    )

if __name__ == '__main__':
    print("Starting Flask gallery...")
    print("Open http://localhost:5001 in your browser")
    if not os.getenv("HF_API_TOKEN"):
        print("NOTE: HF_API_TOKEN is not set; captions will be unavailable.")
    app.run(debug=True, host='0.0.0.0', port=5001)