import os, json, uuid, time, math
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import numpy as np
import cv2
import io
import base64

app = Flask(__name__)
CORS(app)

DB_FILE = Path("db/subjects.json")
UPLOAD_DIR = Path("uploads")
DB_FILE.parent.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

# ── Database helpers ────────────────────────────────────────────────────────

def load_db():
    if DB_FILE.exists():
        return json.loads(DB_FILE.read_text())
    return []

def save_db(data):
    DB_FILE.write_text(json.dumps(data, indent=2))

# ── Fingerprint processing ──────────────────────────────────────────────────

def load_image_gray(file_bytes: bytes) -> np.ndarray:
    """Load image from bytes and convert to grayscale numpy array."""
    img = Image.open(io.BytesIO(file_bytes)).convert("L")
    return np.array(img)

def enhance_image(gray: np.ndarray) -> np.ndarray:
    """Apply CLAHE enhancement to improve ridge visibility."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return enhanced

def extract_minutiae(gray: np.ndarray) -> list:
    """
    Extract minutiae (ridge endings and bifurcations) from a fingerprint image.
    Returns list of (x, y, angle, type) tuples.
    """
    enhanced = enhance_image(gray)

    # Binarize
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Thin to single-pixel ridges (skeleton)
    binary_norm = (binary // 255).astype(np.uint8)
    skeleton = cv2.ximgproc.thinning(binary_norm * 255) if hasattr(cv2, 'ximgproc') else _manual_thin(binary_norm)

    minutiae = []
    h, w = skeleton.shape

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if skeleton[y, x] == 0:
                continue
            # 3x3 neighbourhood
            p = [
                skeleton[y-1, x],   skeleton[y-1, x+1],
                skeleton[y,   x+1], skeleton[y+1, x+1],
                skeleton[y+1, x],   skeleton[y+1, x-1],
                skeleton[y,   x-1], skeleton[y-1, x-1],
            ]
            p = [1 if v > 0 else 0 for v in p]
            cn = sum(abs(p[i] - p[(i+1) % 8]) for i in range(8)) // 2

            if cn == 1:  # Ridge ending
                angle = _ridge_angle(skeleton, x, y)
                minutiae.append((x, y, angle, 'ending'))
            elif cn == 3:  # Bifurcation
                angle = _ridge_angle(skeleton, x, y)
                minutiae.append((x, y, angle, 'bifurcation'))

    return minutiae

def _manual_thin(binary_norm: np.ndarray) -> np.ndarray:
    """Fallback skeletonization using iterative morphological thinning."""
    from skimage.morphology import skeletonize
    skel = skeletonize(binary_norm > 0)
    return (skel.astype(np.uint8) * 255)

def _ridge_angle(skeleton: np.ndarray, x: int, y: int) -> float:
    """Estimate local ridge angle at a minutia point."""
    h, w = skeleton.shape
    dx, dy = 0.0, 0.0
    for ny in range(max(0, y-3), min(h, y+4)):
        for nx in range(max(0, x-3), min(w, x+4)):
            if skeleton[ny, nx] > 0 and (nx != x or ny != y):
                dx += nx - x
                dy += ny - y
    return math.atan2(dy, dx) if (dx or dy) else 0.0

def match_minutiae(m1: list, m2: list, dist_tol=20, angle_tol=0.5) -> float:
    """
    Compare two minutiae sets using a spatial matching approach.
    Returns a similarity score (0-100).
    """
    if not m1 or not m2:
        return 0.0

    matched = 0
    used = set()

    for x1, y1, a1, t1 in m1:
        for idx, (x2, y2, a2, t2) in enumerate(m2):
            if idx in used:
                continue
            dist = math.hypot(x1 - x2, y1 - y2)
            angle_diff = abs(a1 - a2) % math.pi
            angle_diff = min(angle_diff, math.pi - angle_diff)
            if dist <= dist_tol and angle_diff <= angle_tol:
                matched += 1
                used.add(idx)
                break

    # Score: ratio of matched to geometric mean of both sets
    score = matched / math.sqrt(len(m1) * len(m2)) * 100
    return round(score, 2)

def template_to_dict(minutiae: list) -> dict:
    """Serialize minutiae list to JSON-safe dict."""
    return {"minutiae": [{"x": m[0], "y": m[1], "angle": m[2], "type": m[3]} for m in minutiae]}

def dict_to_template(d: dict) -> list:
    """Deserialize minutiae from dict."""
    return [(m["x"], m["y"], m["angle"], m["type"]) for m in d["minutiae"]]

# ── Routes ──────────────────────────────────────────────────────────────────

@app.route("/api/enroll", methods=["POST"])
def enroll():
    name = request.form.get("name", "").strip()
    if not name:
        return jsonify({"error": "Name is required"}), 400

    file = request.files.get("image")
    if not file:
        return jsonify({"error": "Image is required"}), 400

    try:
        file_bytes = file.read()
        gray = load_image_gray(file_bytes)
        minutiae = extract_minutiae(gray)

        if len(minutiae) < 5:
            return jsonify({"error": "Could not extract enough features. Use a proper fingerprint sensor image (e.g. FVC2002 dataset)."}), 400

        db = load_db()

        # Check for duplicate name
        existing = next((s for s in db if s["name"].lower() == name.lower()), None)
        if existing:
            return jsonify({"error": f"'{name}' is already enrolled. Use a different name."}), 400

        subject = {
            "id": str(uuid.uuid4())[:8],
            "name": name,
            "template": template_to_dict(minutiae),
            "minutiae_count": len(minutiae),
            "enrolled_at": int(time.time())
        }

        db.append(subject)
        save_db(db)

        return jsonify({
            "success": True,
            "message": f"Enrolled {name} with {len(minutiae)} minutiae.",
            "id": subject["id"],
            "minutiae_count": len(minutiae)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/verify", methods=["POST"])
def verify():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "Image is required"}), 400

    try:
        file_bytes = file.read()
        gray = load_image_gray(file_bytes)
        probe_minutiae = extract_minutiae(gray)

        if len(probe_minutiae) < 5:
            return jsonify({"error": "Could not extract enough features from probe image."}), 400

        db = load_db()
        if not db:
            return jsonify({"error": "No subjects enrolled yet."}), 400

        THRESHOLD = 10.0
        results = []

        for subject in db:
            candidate_minutiae = dict_to_template(subject["template"])
            score = match_minutiae(probe_minutiae, candidate_minutiae)
            results.append({
                "id": subject["id"],
                "name": subject["name"],
                "score": score,
                "match": score >= THRESHOLD
            })

        results.sort(key=lambda r: r["score"], reverse=True)
        best = results[0]

        return jsonify({
            "success": True,
            "match": best["match"],
            "best_match": best if best["match"] else None,
            "score": best["score"],
            "threshold": THRESHOLD,
            "probe_minutiae": len(probe_minutiae),
            "all_results": results
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/subjects", methods=["GET"])
def list_subjects():
    db = load_db()
    return jsonify([{
        "id": s["id"],
        "name": s["name"],
        "minutiae_count": s["minutiae_count"],
        "enrolled_at": s["enrolled_at"]
    } for s in db])


@app.route("/api/subjects/<subject_id>", methods=["DELETE"])
def delete_subject(subject_id):
    db = load_db()
    new_db = [s for s in db if s["id"] != subject_id]
    if len(new_db) == len(db):
        return jsonify({"error": "Subject not found"}), 404
    save_db(new_db)
    return jsonify({"success": True})


@app.route("/api/health", methods=["GET"])
def health():
    db = load_db()
    return jsonify({"status": "ok", "enrolled": len(db)})


if __name__ == "__main__":
    print("Starting Fingerprint API server on http://localhost:5000")
    app.run(debug=True, port=5000)
