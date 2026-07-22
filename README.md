# FaceBench — Full-Stack Face Recognition App (VGGFace2)

A web app for face **detection**, **verification (1:1)**, and **identification (1:N)** using embeddings from a network pretrained on **VGGFace2**.

## How to run

Requires Python 3.10+.

```bash
# 1. Enter the project folder
cd "EX 9"

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies (torch is large; first install takes a few minutes)
pip install -r requirements.txt

# 4. Start the server from the backend folder
cd backend
uvicorn app:app --port 8000

# 5. Open the app
#    http://127.0.0.1:8000
```

On startup, pretrained VGGFace2 weights (~110 MB) download automatically (first run only) and are cached.

**Device selection**
- Embeddings: CUDA → Apple MPS → CPU
- Face detection (MTCNN): CPU on Apple Silicon (MPS has incomplete adaptive-pool support); GPU/CPU elsewhere

Interactive API docs (Swagger): http://127.0.0.1:8000/docs

Hard-refresh the browser (`⌘⇧R` / `Ctrl+Shift+R`) after updates so you are not viewing a cached UI.

## Using the app

| Tab | What it does |
|-----|----------------|
| **Detect** | MTCNN finds faces with confidence scores and viewfinder brackets |
| **Verify** | 1:1 check — cosine similarity of two embeddings vs a threshold |
| **Enroll** | Register a person with multiple photos; crops are saved to the gallery |
| **Identify** | 1:N match against the gallery; weak scores → `unknown` |
| **Gallery** | Photo album of enrolled people — edit, rename, add/remove faces, delete |

### Image inputs (all tabs)

- **Browse / Upload** — pick files from disk  
- **Camera** — live capture with scan overlay  
- **Paste** — `⌘V` / `Ctrl+V` or the Paste button (copied screenshot/image)  
- **Drop** — drag images onto the drop zone  
- **Clear** — reset the current tab and try new inputs  
- **Save** — download a camera capture as a JPEG  

### Enroll — multiple photos

1. Browse and multi-select images (`⌘`/`Ctrl`+click), or add them one by one.  
2. Use **Add more photos**, camera, or paste to append.  
3. Photos appear under **Selected photos (in order)** as `#1`, `#2`, `#3`…  
4. Click **×** on a thumbnail to remove that photo.  
5. Enter a name (optional: **Replace existing**) → **Enroll**.  

Aim for **3–5 varied** photos per person (angles, lighting).

### Thresholds

| Control | Meaning |
|---------|---------|
| **Verify threshold** (default `0.60`) | Minimum cosine similarity to decide **same person**. Higher = stricter. |
| **Identify unknown threshold** (default `0.50`) | If the best match score is **below** this, the face is labeled **unknown**. Higher = more unknowns. |

Typical verify range: about `0.55`–`0.70`.

### Gallery editing

On each identity card:

- **Edit** — rename, remove individual face crops, add photos / camera / paste, replace all photos, or delete the identity  
- **Remove** — delete the whole identity  

Click a face to enlarge. Enrollments persist in `backend/gallery.pkl` (embeddings + face crops). Optional disk backup under `backend/media/`.

## Suggested demo flow

1. **Detect** — drop any photo → see boxes.  
2. **Enroll** — register at least **two** people (3–5 photos each).  
3. **Verify** — same person vs different people; watch the similarity scale.  
4. **Identify** — new photo or group shot → names / `unknown`.  
5. **Gallery** — confirm crops; try Edit / rename / remove a face.  

## Tech stack

**ML engine** — PyTorch + `facenet-pytorch`:
- **MTCNN** — detection and alignment  
- **InceptionResnetV1 (`pretrained="vggface2"`)** — 512-d L2-normalized embeddings  
- **Verification** — cosine similarity threshold  
- **Identification** — max cosine match to enrolled embeddings; linear SVM when ≥2 identities (cosine preferred if SVM is weaker)

**Backend** — FastAPI + Uvicorn, multipart uploads, base64 annotated PNGs, threading lock around shared model state, gallery pickle persistence.

**Frontend** — single HTML/CSS/JS page (no build step): tabs, camera modal, clipboard paste, multi-photo enroll strip, gallery editor, CV-style animations, responsive layout.

## API overview

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/api/status` | Device, thresholds, identities |
| `POST` | `/api/detect` | Detect faces |
| `POST` | `/api/verify` | Compare two images |
| `POST` | `/api/enroll` | Enroll identity (+ optional replace) |
| `POST` | `/api/identify` | Identify faces in an image |
| `GET` | `/api/gallery` | List identities and photo URLs |
| `GET` | `/api/gallery/{name}/photo/{idx}` | Face crop JPEG |
| `PATCH` | `/api/gallery/{name}` | Rename identity |
| `POST` | `/api/gallery/{name}/photos` | Add or replace photos |
| `DELETE` | `/api/gallery/{name}/photo/{idx}` | Remove one face |
| `DELETE` | `/api/gallery/{name}` | Delete identity |

## Project structure

```
EX 9/
├── requirements.txt
├── README.md
├── .gitignore
├── backend/
│   ├── app.py            # FastAPI server + API endpoints
│   ├── face_system.py    # ML engine (detect / embed / verify / identify)
│   ├── gallery.pkl       # created after first enrollment (embeddings + crops)
│   └── media/            # optional on-disk face crop backup
└── frontend/
    └── index.html        # complete single-page UI
```

## Responsible use

Face recognition is regulated in many places (e.g. GDPR biometric rules, Illinois BIPA). Only enroll people with their consent, protect `gallery.pkl`, and do not use this to recognize people who have not agreed.
