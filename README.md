# Web-Based Personal Gallery + Image Captioning (Flask + Hugging Face)

This project is a simple personal gallery where you can:

- Create **albums**
- Upload **multiple images** into an album
- Browse images and fetch **AI captions on demand** using Hugging Face Inference API:
  - Model: `Salesforce/blip-image-captioning-base`

## Requirements

- Python 3.10+ recommended
- A Hugging Face access token (optional but required for captions)
  - Token should be allowed to make inference calls (Inference Providers)

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-ml.txt
```

## Run the Flask app

Set an optional Hugging Face token (captions will be unavailable without it):

```bash
export HF_API_TOKEN="your token"
```

Start the server:

```bash
python app.py
```

Open:

- http://localhost:5001

### How to test it

1. On the home page, create a new album.
2. Open the album.
3. Upload **multiple images** at once.
4. While browsing the album, the page calls the caption endpoint and fills captions in.

Health check:

- http://localhost:5001/health

## Where images and captions are stored

- Uploaded images are saved under `uploads/<album>/...`
- Captions are cached per-album in `uploads/<album>/.captions.json`

## Generate prediction samples (captions JSON)

If you need a file of sample predictions to commit, run:

```bash
export HF_API_TOKEN="YOUR_HF_TOKEN"
python scripts/generate_prediction_samples.py
```

This writes:

- `prediction_samples/captions.json`

## Notes

- The UI theme uses a **pastel pink + pastel blue** palette.
- If Hugging Face returns “model loading” or rate-limits, refresh and try again.
# gallery_generate
