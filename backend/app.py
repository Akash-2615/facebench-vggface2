"""
FastAPI backend for the VGGFace2 face recognition system.

Endpoints:
  POST   /api/detect            — detect faces in one image
  POST   /api/verify            — compare two images (same person?)
  POST   /api/enroll            — enroll a named identity from 1+ images
  POST   /api/identify          — identify all faces against the gallery
  GET    /api/gallery           — list enrolled identities (+ photo URLs)
  GET    /api/gallery/{name}/photo/{idx} — enrolled face crop
  DELETE /api/gallery/{name}    — remove an identity
  GET    /api/status            — model/device/gallery info

The frontend (frontend/index.html) is served at "/".
Gallery state persists to backend/gallery.pkl across restarts.
Face crops are stored under backend/media/<identity>/.

Run:  uvicorn app:app --reload --port 8000   (from the backend/ folder)
"""

import base64
import io
import logging
import re
import shutil
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw

from face_system import FaceRecognitionSystem

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("facebench")

BASE_DIR = Path(__file__).resolve().parent
GALLERY_PATH = BASE_DIR / "gallery.pkl"
MEDIA_DIR = BASE_DIR / "media"
FRONTEND_DIR = BASE_DIR.parent / "frontend"
MEDIA_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Face Recognition API", version="1.2")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

log.info("Loading VGGFace2 models (first run downloads ~110 MB)…")
system = FaceRecognitionSystem()
lock = threading.Lock()
log.info(
    "Models ready — embedder=%s detector=%s",
    system.device,
    system.detect_device,
)

if GALLERY_PATH.exists():
    try:
        system.load(GALLERY_PATH)
        log.info("Loaded gallery with %d identities", len(system.gallery))
    except Exception as exc:
        log.warning("Could not load gallery.pkl (%s) — starting fresh", exc)


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE).strip("_")
    return (cleaned or "identity")[:64]


def _media_dir(name: str) -> Path:
    return MEDIA_DIR / _safe_name(name)


def _clear_media(name: str) -> None:
    folder = _media_dir(name)
    if folder.exists():
        shutil.rmtree(folder)


def _sync_media(name: str) -> None:
    """Rewrite on-disk crops from in-memory gallery_crops."""
    _clear_media(name)
    crops = system.gallery_crops.get(name) or []
    if not crops:
        return
    folder = _media_dir(name)
    folder.mkdir(parents=True, exist_ok=True)
    for i, data in enumerate(crops):
        (folder / f"face_{i:03d}.jpg").write_bytes(data)


def _list_photos(name: str) -> list[str]:
    crops = system.gallery_crops.get(name) or []
    if crops:
        return [f"/api/gallery/{name}/photo/{i}" for i in range(len(crops))]
    folder = _media_dir(name)
    if not folder.exists():
        return []
    files = sorted(folder.glob("face_*.jpg"))
    return [f"/api/gallery/{name}/photo/{i}" for i in range(len(files))]


def _read_image(upload: UploadFile) -> Image.Image:
    try:
        data = upload.file.read()
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, f"'{upload.filename}' is not a readable image.")


def _annotated_b64(img: Image.Image, boxes_labels) -> str:
    """Draw viewfinder-style corner brackets + labels, return base64 PNG."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    for box, label, color in boxes_labels:
        x1, y1, x2, y2 = [int(v) for v in box]
        w = max(2, int(min(img.size) * 0.004))
        arm = max(12, int(min(x2 - x1, y2 - y1) * 0.25))
        for cx, cy, dx, dy in [
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ]:
            draw.line([(cx, cy), (cx + dx * arm, cy)], fill=color, width=w)
            draw.line([(cx, cy), (cx, cy + dy * arm)], fill=color, width=w)
        if label:
            tw = draw.textlength(label)
            pad = 4
            ty = y1 - 22 if y1 - 22 > 0 else y2 + 4
            draw.rectangle([x1, ty, x1 + tw + pad * 2, ty + 18], fill=color)
            draw.text((x1 + pad, ty + 2), label, fill="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


GREEN = (30, 158, 106)
BLUE = (45, 91, 255)
RED = (228, 87, 46)


# --------------------------------------------------------------------------- #
#  Endpoints
# --------------------------------------------------------------------------- #
@app.get("/api/status")
def status():
    return {
        "device": str(system.device),
        "verification_threshold": system.verification_threshold,
        "min_face_prob": system.min_face_prob,
        "identities": {k: len(v) for k, v in system.gallery.items()},
        "classifier_trained": system.classifier is not None,
    }


@app.post("/api/detect")
def detect(image: UploadFile = File(...)):
    img = _read_image(image)
    with lock:
        faces = system.detect_faces(img)
    boxes = [
        {"box": [round(float(v), 1) for v in f.box], "prob": round(f.prob, 4)}
        for f in faces
    ]
    annotated = _annotated_b64(
        img, [(f.box, f"{f.prob:.2f}", BLUE) for f in faces]
    )
    return {"count": len(faces), "faces": boxes, "annotated": annotated}


@app.post("/api/verify")
def verify(
    image_a: UploadFile = File(...),
    image_b: UploadFile = File(...),
    threshold: float = Form(0.60),
):
    if not 0.0 <= threshold <= 1.0:
        raise HTTPException(400, "Threshold must be between 0 and 1.")
    img_a, img_b = _read_image(image_a), _read_image(image_b)
    with lock:
        result = system.verify(img_a, img_b, threshold=threshold)
    if result is None:
        raise HTTPException(422, "No face detected in one or both images.")
    return {
        "same_person": result.same_person,
        "similarity": round(result.similarity, 4),
        "threshold": result.threshold,
    }


@app.post("/api/enroll")
def enroll(
    name: str = Form(...),
    images: list[UploadFile] = File(...),
    replace: bool = Form(False),
):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Name cannot be empty.")
    pil_images = [_read_image(u) for u in images]
    try:
        with lock:
            added, _crops = system.enroll(name, pil_images, replace=replace)
            if added == 0:
                raise HTTPException(422, "No usable face found in the uploaded images.")
            _sync_media(name)
            photos = _list_photos(name)
            system.train_classifier()
            system.save(GALLERY_PATH)
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("Enroll failed")
        raise HTTPException(500, f"Enroll failed: {exc}") from exc
    return {
        "name": name,
        "faces_added": added,
        "photos": photos,
        "identities": {k: len(v) for k, v in system.gallery.items()},
    }


@app.post("/api/identify")
def identify(image: UploadFile = File(...), unknown_threshold: float = Form(0.50)):
    if not 0.0 <= unknown_threshold <= 1.0:
        raise HTTPException(400, "Unknown threshold must be between 0 and 1.")
    if not system.gallery:
        raise HTTPException(409, "Gallery is empty — enroll at least one person first.")
    img = _read_image(image)
    with lock:
        results = system.identify(img, unknown_threshold=unknown_threshold)
    payload = [
        {
            "label": r.label,
            "confidence": round(r.confidence, 4),
            "box": [round(float(v), 1) for v in r.box],
            "all_probs": {k: round(v, 4) for k, v in r.all_probs.items()},
        }
        for r in results
    ]
    annotated = _annotated_b64(
        img,
        [
            (
                r.box,
                f"{r.label} {r.confidence:.2f}",
                RED if r.label == "unknown" else GREEN,
            )
            for r in results
        ],
    )
    return {"count": len(results), "results": payload, "annotated": annotated}


@app.delete("/api/gallery/{name}")
def delete_identity(name: str):
    with lock:
        if not system.delete_identity(name):
            raise HTTPException(404, f"'{name}' is not enrolled.")
        _clear_media(name)
        system.train_classifier()
        system.save(GALLERY_PATH)
    return {"deleted": name, "identities": {k: len(v) for k, v in system.gallery.items()}}


@app.patch("/api/gallery/{name}")
def rename_identity(name: str, new_name: str = Form(...)):
    new_name = new_name.strip()
    if not new_name:
        raise HTTPException(400, "Name cannot be empty.")
    with lock:
        if name not in system.gallery:
            raise HTTPException(404, f"'{name}' is not enrolled.")
        try:
            system.rename_identity(name, new_name)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if name != new_name:
            old_dir, new_dir = _media_dir(name), _media_dir(new_name)
            if old_dir.exists():
                if new_dir.exists():
                    shutil.rmtree(new_dir)
                old_dir.rename(new_dir)
        system.train_classifier()
        system.save(GALLERY_PATH)
    return {
        "old_name": name,
        "new_name": new_name,
        "identities": {
            n: {"count": len(v), "photos": _list_photos(n)}
            for n, v in system.gallery.items()
        },
    }


@app.delete("/api/gallery/{name}/photo/{idx}")
def delete_photo(name: str, idx: int):
    with lock:
        if name not in system.gallery:
            raise HTTPException(404, f"'{name}' is not enrolled.")
        try:
            remaining = system.remove_crop(name, idx)
        except IndexError:
            raise HTTPException(404, "Photo not found.") from None
        if remaining > 0:
            _sync_media(name)
        else:
            _clear_media(name)
        system.train_classifier()
        system.save(GALLERY_PATH)
    return {
        "name": name,
        "remaining": remaining,
        "deleted_index": idx,
        "photos": _list_photos(name) if remaining else [],
    }


@app.post("/api/gallery/{name}/photos")
def add_photos(
    name: str,
    images: list[UploadFile] = File(...),
    replace: bool = Form(False),
):
    """Add photos to an identity, or replace all faces when replace=true."""
    if name not in system.gallery and not replace:
        raise HTTPException(404, f"'{name}' is not enrolled.")
    pil_images = [_read_image(u) for u in images]
    try:
        with lock:
            added, _crops = system.enroll(name, pil_images, replace=replace)
            if added == 0:
                raise HTTPException(422, "No usable face found in the uploaded images.")
            _sync_media(name)
            system.train_classifier()
            system.save(GALLERY_PATH)
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("Gallery photo update failed")
        raise HTTPException(500, f"Update failed: {exc}") from exc
    return {
        "name": name,
        "faces_added": added,
        "photos": _list_photos(name),
        "count": len(system.gallery.get(name, [])),
    }


@app.get("/api/gallery")
def gallery():
    return {
        "identities": {
            name: {
                "count": len(vecs),
                "photos": _list_photos(name),
            }
            for name, vecs in system.gallery.items()
        }
    }


@app.get("/api/gallery/{name}/photo/{idx}")
def gallery_photo(name: str, idx: int):
    data = system.get_crop_bytes(name, idx)
    if data is not None:
        return Response(content=data, media_type="image/jpeg")
    folder = _media_dir(name)
    path = folder / f"face_{idx:03d}.jpg"
    if not path.exists():
        files = sorted(folder.glob("face_*.jpg")) if folder.exists() else []
        if idx < 0 or idx >= len(files):
            raise HTTPException(404, "Photo not found.")
        path = files[idx]
    return FileResponse(path, media_type="image/jpeg")

# --------------------------------------------------------------------------- #
#  Frontend
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return FileResponse(
        FRONTEND_DIR / "index.html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
