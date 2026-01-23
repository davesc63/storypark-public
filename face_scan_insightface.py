#!/usr/bin/env python
"""
Face recognition scanner using InsightFace (more accurate than face_recognition).

Install:
    pip install insightface onnxruntime-gpu numpy opencv-python

Usage:
    python face_scan_insightface.py --folder "FolderName"
    python face_scan_insightface.py --rescan
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

DOWNLOAD_ROOT = Path("downloads")
REFERENCE_DIR = Path("reference")
DATA_DIR = Path("data")
CACHE_FILE = DATA_DIR / "face_matches.json"

# Similarity threshold (higher = stricter, 0.4-0.5 is typical)
THRESHOLD = 0.4

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}

# Global model instance
face_app = None


def init_model():
    """Initialize InsightFace model."""
    global face_app
    if face_app is not None:
        return face_app

    from insightface.app import FaceAnalysis

    # buffalo_l is the most accurate model
    face_app = FaceAnalysis(
        name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    face_app.prepare(ctx_id=0, det_size=(640, 640))

    print("Model loaded.\n")
    return face_app


def load_image(path: Path) -> Optional[np.ndarray]:
    """Load image as BGR numpy array."""
    try:
        img = cv2.imread(str(path))
        if img is None:
            return None
        return img
    except Exception:
        return None


def get_face_embedding(img: np.ndarray) -> Optional[np.ndarray]:
    """Get face embedding from image. Returns None if no face found."""
    app = init_model()
    faces = app.get(img)
    if not faces:
        return None
    # Return embedding of largest face
    largest = max(
        faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    )
    return largest.embedding


def get_all_face_embeddings(img: np.ndarray) -> list[np.ndarray]:
    """Get all face embeddings from image."""
    app = init_model()
    faces = app.get(img)
    return [f.embedding for f in faces]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two embeddings."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def load_reference_embeddings() -> list[np.ndarray]:
    """Load face embeddings from reference photos."""
    if not REFERENCE_DIR.exists():
        print(f"Error: Reference folder '{REFERENCE_DIR}' not found.")
        print("Create it and add 3-5 clear photos of your child's face.")
        sys.exit(1)

    reference_files = [
        f
        for f in REFERENCE_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not reference_files:
        print(f"Error: No images found in '{REFERENCE_DIR}'")
        sys.exit(1)

    print(f"Loading {len(reference_files)} reference photos...")
    embeddings = []

    for ref_file in reference_files:
        img = load_image(ref_file)
        if img is None:
            print(f"  ✗ {ref_file.name} - failed to load")
            continue

        emb = get_face_embedding(img)
        if emb is not None:
            embeddings.append(emb)
            print(f"  ✓ {ref_file.name} - face found")
        else:
            print(f"  ✗ {ref_file.name} - no face detected")

    if not embeddings:
        print("Error: No faces found in any reference photos.")
        sys.exit(1)

    print(f"Loaded {len(embeddings)} reference face(s)\n")
    return embeddings


def check_image_for_match(
    image_path: Path,
    reference_embeddings: list[np.ndarray],
    threshold: float = THRESHOLD,
) -> Optional[bool]:
    """Check if image contains a matching face."""
    img = load_image(image_path)
    if img is None:
        return None

    face_embeddings = get_all_face_embeddings(img)
    if not face_embeddings:
        return False

    for face_emb in face_embeddings:
        for ref_emb in reference_embeddings:
            sim = cosine_similarity(face_emb, ref_emb)
            if sim >= threshold:
                return True

    return False


def get_all_images(folder_filter: str = None) -> list[Path]:
    """Get all image files from downloads folder."""
    if not DOWNLOAD_ROOT.exists():
        print(f"Error: Downloads folder '{DOWNLOAD_ROOT}' not found.")
        sys.exit(1)

    search_root = DOWNLOAD_ROOT
    if folder_filter:
        matching = [
            d
            for d in DOWNLOAD_ROOT.rglob("*")
            if d.is_dir() and folder_filter.lower() in d.name.lower()
        ]
        if not matching:
            print(f"Error: No folder matching '{folder_filter}' found.")
            sys.exit(1)
        search_root = matching[0]
        print(f"Filtering to folder: {search_root}\n")

    images = []
    for ext in IMAGE_EXTENSIONS:
        images.extend(search_root.rglob(f"*{ext}"))
        images.extend(search_root.rglob(f"*{ext.upper()}"))

    return sorted(set(images))


def load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"scanned": {}, "matches": []}


def save_cache(cache: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def scan_images(
    reference_embeddings: list,
    rescan: bool = False,
    folder_filter: str = None,
    threshold: float = THRESHOLD,
) -> dict:
    """Scan all images and find matches."""
    images = get_all_images(folder_filter)
    cache = load_cache() if not rescan else {"scanned": {}, "matches": []}
    scanned = cache.get("scanned", {})

    print(f"Found {len(images)} images to process")

    to_scan = [img for img in images if str(img) not in scanned]
    already_scanned = len(images) - len(to_scan)

    if already_scanned > 0 and not rescan:
        print(f"Skipping {already_scanned} already scanned images")

    if not to_scan:
        print("All images already scanned!")
        return cache

    print(f"Scanning {len(to_scan)} new images...\n")

    matches_found = 0
    for i, image_path in enumerate(to_scan, 1):
        rel_path = str(image_path)

        if i % 10 == 0 or i == len(to_scan):
            print(f"Progress: {i}/{len(to_scan)} ({matches_found} matches found)")

        result = check_image_for_match(image_path, reference_embeddings, threshold)

        if result is True:
            scanned[rel_path] = "match"
            matches_found += 1
            print(f"  ✓ Match: {image_path.name}")
        elif result is False:
            scanned[rel_path] = "no_match"
        else:
            scanned[rel_path] = "error"

        if i % 50 == 0:
            cache["scanned"] = scanned
            cache["matches"] = [p for p, v in scanned.items() if v == "match"]
            save_cache(cache)

    cache["scanned"] = scanned
    cache["matches"] = [p for p, v in scanned.items() if v == "match"]
    save_cache(cache)

    return cache


def print_summary(cache: dict) -> None:
    scanned = cache.get("scanned", {})
    matches = cache.get("matches", [])

    print("\n" + "=" * 50)
    print("SCAN COMPLETE")
    print("=" * 50)
    print(f"Total images scanned: {len(scanned)}")
    print(f"Photos with your child: {len(matches)}")
    print(
        f"Photos without match: {sum(1 for v in scanned.values() if v == 'no_match')}"
    )
    print(f"\nResults saved to: {CACHE_FILE}")


def main():
    parser = argparse.ArgumentParser(
        description="Scan photos for face matches (InsightFace)"
    )
    parser.add_argument(
        "--rescan", action="store_true", help="Ignore cache and rescan all images"
    )
    parser.add_argument(
        "--folder", type=str, help="Only scan images in folders matching this name"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD,
        help=f"Similarity threshold (default: {THRESHOLD})",
    )
    args = parser.parse_args()

    print("=" * 50)
    print("STORYPARK FACE SCANNER (InsightFace)")
    print("=" * 50 + "\n")

    threshold = args.threshold

    reference_embeddings = load_reference_embeddings()
    cache = scan_images(
        reference_embeddings,
        rescan=args.rescan,
        folder_filter=args.folder,
        threshold=threshold,
    )
    print_summary(cache)


if __name__ == "__main__":
    main()
