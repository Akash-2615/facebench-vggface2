"""
Face Recognition System built on VGGFace2.

Pipeline:
  1. Detection    — MTCNN locates and aligns faces in an image.
  2. Embedding    — InceptionResnetV1 (pretrained on VGGFace2) maps each
                    aligned face to a 512-d embedding vector.
  3. Verification — Cosine similarity between two embeddings decides whether
                    two faces belong to the same person.
  4. Identification — Cosine match against enrolled gallery embeddings
                    (SVM available when >= 2 identities).

Dependencies: facenet-pytorch, torch, torchvision, scikit-learn, pillow, numpy
"""

from __future__ import annotations

import io
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.preprocessing import LabelEncoder, Normalizer
from sklearn.svm import SVC


# --------------------------------------------------------------------------- #
#  Data containers
# --------------------------------------------------------------------------- #
@dataclass
class DetectedFace:
    """A single detected face."""
    box: np.ndarray                 # [x1, y1, x2, y2]
    prob: float                     # detection confidence
    tensor: torch.Tensor            # aligned 160x160 face tensor (3,160,160)
    embedding: Optional[np.ndarray] = None  # 512-d L2-normalised embedding


@dataclass
class IdentificationResult:
    label: str
    confidence: float
    box: np.ndarray
    all_probs: dict = field(default_factory=dict)


@dataclass
class VerificationResult:
    same_person: bool
    similarity: float
    threshold: float


def _pick_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
#  Main system
# --------------------------------------------------------------------------- #
class FaceRecognitionSystem:
    """Detection + identification + verification using VGGFace2 embeddings."""

    def __init__(
        self,
        device: Optional[str] = None,
        verification_threshold: float = 0.60,
        min_face_prob: float = 0.85,
        image_size: int = 160,
        use_svm: bool = True,
    ):
        self.device = _pick_device(device)
        self.verification_threshold = verification_threshold
        self.min_face_prob = min_face_prob
        self.use_svm = use_svm

        # MTCNN uses adaptive avg-pool resize paths that are incomplete on MPS
        # (PyTorch #96056). Keep detection on CPU; embeddings can still use GPU/MPS.
        detect_device = (
            torch.device("cpu") if self.device.type == "mps" else self.device
        )
        self.detect_device = detect_device

        # Face detector (MTCNN) — keep_all so we can handle group photos.
        self.detector = MTCNN(
            image_size=image_size,
            margin=20,
            keep_all=True,
            post_process=True,
            device=detect_device,
        )

        # Embedding network pretrained on VGGFace2.
        self.embedder = (
            InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        )

        # Identification model state.
        self.classifier: Optional[SVC] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.normalizer = Normalizer(norm="l2")
        self.gallery: dict[str, list[np.ndarray]] = {}  # name -> embeddings
        self.gallery_crops: dict[str, list[bytes]] = {}  # name -> JPEG face crops

    # ------------------------------------------------------------------ #
    #  1. Detection
    # ------------------------------------------------------------------ #
    def detect_faces(self, image: str | Path | Image.Image) -> list[DetectedFace]:
        """Detect and align all faces in an image."""
        img = self._load_image(image)
        boxes, probs = self.detector.detect(img)
        if boxes is None:
            return []

        faces: list[DetectedFace] = []
        # extract() aligns each detected face to a 160x160 tensor
        tensors = self.detector.extract(img, boxes, save_path=None)
        if tensors is None:
            return []
        if tensors.ndim == 3:  # single face
            tensors = tensors.unsqueeze(0)

        for box, prob, tensor in zip(boxes, probs, tensors):
            if prob is not None and prob >= self.min_face_prob:
                faces.append(DetectedFace(box=box, prob=float(prob), tensor=tensor))
        return faces

    # ------------------------------------------------------------------ #
    #  2. Embedding
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def embed_faces(self, faces: list[DetectedFace]) -> list[DetectedFace]:
        """Compute 512-d embeddings for detected faces (in one batch)."""
        if not faces:
            return faces
        batch = torch.stack([f.tensor for f in faces]).to(self.device)
        embeddings = self.embedder(batch).cpu().numpy()
        embeddings = self.normalizer.transform(embeddings)
        for face, emb in zip(faces, embeddings):
            face.embedding = emb
        return faces

    def embed_image(self, image) -> Optional[np.ndarray]:
        """Convenience: return embedding of the most confident face in an image."""
        faces = self.detect_faces(image)
        if not faces:
            return None
        best = max(faces, key=lambda f: f.prob)
        self.embed_faces([best])
        return best.embedding

    # ------------------------------------------------------------------ #
    #  3. Verification (1:1)
    # ------------------------------------------------------------------ #
    def verify(
        self,
        image_a,
        image_b,
        threshold: Optional[float] = None,
    ) -> Optional[VerificationResult]:
        """Are the (primary) faces in two images the same person?"""
        thr = self.verification_threshold if threshold is None else float(threshold)
        emb_a = self.embed_image(image_a)
        emb_b = self.embed_image(image_b)
        if emb_a is None or emb_b is None:
            return None
        similarity = float(np.dot(emb_a, emb_b))  # cosine (embeddings are L2-normed)
        return VerificationResult(
            same_person=similarity >= thr,
            similarity=similarity,
            threshold=thr,
        )

    # ------------------------------------------------------------------ #
    #  4. Enrollment + Identification (1:N)
    # ------------------------------------------------------------------ #
    def enroll(self, name: str, images: list, replace: bool = False) -> tuple[int, list[Image.Image]]:
        """
        Add one identity to the gallery from a list of images.
        Returns (count_added, list of aligned face crops as PIL images).
        Crops are also stored as JPEG bytes in gallery_crops for the Gallery UI.
        """
        name = name.strip()
        if not name:
            return 0, []
        if replace:
            self.gallery.pop(name, None)
            self.gallery_crops.pop(name, None)
        added = 0
        crops: list[Image.Image] = []
        for img in images:
            faces = self.detect_faces(img)
            if not faces:
                continue
            best = max(faces, key=lambda f: f.prob)
            self.embed_faces([best])
            if best.embedding is None:
                continue
            crop = self._tensor_to_pil(best.tensor)
            self.gallery.setdefault(name, []).append(best.embedding)
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=92)
            self.gallery_crops.setdefault(name, []).append(buf.getvalue())
            crops.append(crop)
            added += 1
        return added, crops

    @staticmethod
    def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
        """Convert MTCNN post-processed face tensor back to a displayable RGB image."""
        # post_process=True → (pixel - 127.5) / 128.0
        arr = tensor.detach().cpu().permute(1, 2, 0).numpy()
        arr = (arr * 128.0 + 127.5).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    def get_crop_bytes(self, name: str, idx: int) -> Optional[bytes]:
        crops = self.gallery_crops.get(name) or []
        if idx < 0 or idx >= len(crops):
            return None
        return crops[idx]

    def delete_identity(self, name: str) -> bool:
        if name not in self.gallery:
            return False
        del self.gallery[name]
        self.gallery_crops.pop(name, None)
        return True

    def rename_identity(self, old_name: str, new_name: str) -> None:
        new_name = new_name.strip()
        if not new_name:
            raise ValueError("Name cannot be empty.")
        if old_name not in self.gallery:
            raise KeyError(old_name)
        if new_name == old_name:
            return
        if new_name in self.gallery:
            raise ValueError(f"'{new_name}' already exists.")
        self.gallery[new_name] = self.gallery.pop(old_name)
        self.gallery_crops[new_name] = self.gallery_crops.pop(old_name, [])

    def remove_crop(self, name: str, idx: int) -> int:
        """Remove one enrolled face (embedding + crop). Returns remaining count."""
        if name not in self.gallery:
            raise KeyError(name)
        embs = self.gallery[name]
        crops = self.gallery_crops.get(name, [])
        if idx < 0 or idx >= len(embs):
            raise IndexError(idx)
        del embs[idx]
        if idx < len(crops):
            del crops[idx]
        self.gallery_crops[name] = crops
        if not embs:
            self.delete_identity(name)
            return 0
        return len(embs)

    def enroll_from_directory(self, root: str | Path) -> dict[str, int]:
        """
        Enroll identities from a directory laid out as:
            root/
              person_a/ img1.jpg img2.jpg ...
              person_b/ ...
        """
        root = Path(root)
        counts = {}
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            images = [p for p in person_dir.iterdir() if p.suffix.lower() in exts]
            counts[person_dir.name] = self.enroll(person_dir.name, images)[0]
        return counts

    def train_classifier(self) -> None:
        """Fit an SVM on the enrolled gallery embeddings (needs >= 2 identities)."""
        names, embs = [], []
        for name, vectors in self.gallery.items():
            names.extend([name] * len(vectors))
            embs.extend(vectors)
        if len(set(names)) < 2:
            # SVM needs >= 2 classes; cosine matching handles 1 class.
            self.classifier = None
            self.label_encoder = None
            return
        X = np.vstack(embs)
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(names)
        self.classifier = SVC(kernel="linear", probability=True)
        self.classifier.fit(X, y)

    def identify(self, image, unknown_threshold: float = 0.50) -> list[IdentificationResult]:
        """Identify every face in an image against the enrolled gallery."""
        if not self.gallery:
            raise RuntimeError("Gallery is empty — enroll identities first.")
        faces = self.embed_faces(self.detect_faces(image))
        results = []
        for face in faces:
            if face.embedding is None:
                continue
            # Cosine matching is the standard approach for face embeddings and
            # stays reliable with small galleries. SVM is used when trained and
            # requested, but cosine scores are still exposed for transparency.
            cosine_label, cosine_conf, cosine_scores = self._max_cosine(face.embedding)

            if self.use_svm and self.classifier is not None:
                probs = self.classifier.predict_proba(face.embedding.reshape(1, -1))[0]
                idx = int(np.argmax(probs))
                label = self.label_encoder.inverse_transform([idx])[0]
                conf = float(probs[idx])
                all_probs = {
                    self.label_encoder.inverse_transform([i])[0]: float(p)
                    for i, p in enumerate(probs)
                }
                # Prefer cosine when SVM confidence is weak / poorly calibrated.
                if conf < cosine_conf:
                    label, conf, all_probs = cosine_label, cosine_conf, cosine_scores
            else:
                label, conf, all_probs = cosine_label, cosine_conf, cosine_scores

            if conf < unknown_threshold:
                label = "unknown"
            results.append(
                IdentificationResult(
                    label=label,
                    confidence=conf,
                    box=face.box,
                    all_probs=all_probs,
                )
            )
        return results

    def _max_cosine(self, embedding: np.ndarray):
        """Best identity by max cosine similarity to any enrolled embedding."""
        sims: dict[str, float] = {}
        for name, vecs in self.gallery.items():
            stacked = np.vstack(vecs)
            # embeddings are L2-normalised → max dot product == max cosine
            sims[name] = float(np.max(stacked @ embedding))
        label = max(sims, key=sims.get)
        return label, sims[label], sims

    # ------------------------------------------------------------------ #
    #  Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        state = {
            "gallery": self.gallery,
            "gallery_crops": self.gallery_crops,
            "classifier": self.classifier,
            "label_encoder": self.label_encoder,
            "verification_threshold": self.verification_threshold,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    def load(self, path: str | Path) -> None:
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.gallery = state["gallery"]
        self.gallery_crops = state.get("gallery_crops", {})
        self.classifier = state["classifier"]
        self.label_encoder = state["label_encoder"]
        self.verification_threshold = state.get(
            "verification_threshold", self.verification_threshold
        )

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _load_image(image) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        return Image.open(image).convert("RGB")
