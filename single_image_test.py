"""Run one image through the exact same per-frame code as openface_extraction.py.

It imports process_frame() from your extraction script, so the descriptors are
identical to what lands in features/frames/*.csv during a real run.

Put this file in the same folder as openface_extraction.py and weights/.

Usage:
    python single_image_test.py "C:\\path\\to\\image.jpg"

Output:
    - prints every per-frame descriptor to the console
    - saves annotated_single.jpg: the photo with the face box and gaze arrow, plus a
      side panel showing emotion probabilities, gaze, action units, and the model features
    - saves single_image_result.csv
    Both files go in this folder (NOT features/, so they can't leak into dataset.csv).
"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
img_arg = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None

# Importing this switches into the project folder (os.chdir) so OpenFace can find ./weights/...
import openface_extraction as ex  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from openface.face_detection import FaceDetector  # noqa: E402
from openface.multitask_model import MultitaskPredictor  # noqa: E402

# Same feature list as FEATS in openface_build_dataset.py
MODEL_FEATS = (
    [f"emo_p{i}" for i in range(8)]
    + ["gaze_yaw", "gaze_pitch"]
    + [f"au_{i}" for i in range(8)]
    + ["head_move", "size_change"]
)

LABELS = [n.replace("suprise", "surprise") for n in ex.EMOTIONS]  # fixes the typo in the display only
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GRAY, GREEN, CYAN, YELLOW = (255, 255, 255), (150, 150, 150), (80, 220, 80), (230, 200, 60), (60, 220, 255)
PANEL_W, ROW_H, MAX_IMG_H = 460, 22, 800


def put(canvas, text, x, y, color=WHITE, scale=0.5, thick=1):
    cv2.putText(canvas, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def bar(canvas, x, y, value, color, width=170):
    cv2.rectangle(canvas, (x, y - 11), (x + width, y + 1), (70, 70, 70), 1)
    w = int(width * float(np.clip(value, 0, 1)))
    if w > 0:
        cv2.rectangle(canvas, (x, y - 11), (x + w, y + 1), color, -1)


def render(frame, row, au_cols):
    """Draw the box + gaze arrow on the photo and a descriptor panel beside it."""
    s = MAX_IMG_H / frame.shape[0] if frame.shape[0] > MAX_IMG_H else 1.0
    img = cv2.resize(frame, None, fx=s, fy=s) if s != 1.0 else frame.copy()
    x1, y1, x2, y2 = [int(row[k] * s) for k in ("x1", "y1", "x2", "y2")]

    probs = [row[f"emo_p{i}"] for i in range(8)]
    top_i = int(np.argmax(probs))

    # Face box and top-emotion label
    cv2.rectangle(img, (x1, y1), (x2, y2), GREEN, 2)
    put(img, f"{LABELS[top_i]} {probs[top_i]:.2f}", x1, max(y1 - 8, 18), GREEN, 0.7, 2)

    # Gaze arrow from the face center (approximate; sign convention depends on the model)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    length = (x2 - x1) * 0.8
    dx = int(length * np.sin(row["gaze_yaw"]))
    dy = int(length * np.sin(row["gaze_pitch"]))
    cv2.arrowedLine(img, (cx, cy), (cx + dx, cy - dy), YELLOW, 3, tipLength=0.25)

    # ---- Side panel ----
    n_rows = 4 + 9 + 3 + 1 + len(au_cols) + 4
    h = max(img.shape[0], n_rows * ROW_H + 30)
    panel = np.full((h, PANEL_W, 3), 30, np.uint8)
    y = 28
    put(panel, "OpenFace descriptors (single frame)", 12, y, WHITE, 0.6, 2); y += ROW_H + 4
    put(panel, f"det_conf {row['det_conf']:.3f}   face box {row['x2'] - row['x1']:.0f}x{row['y2'] - row['y1']:.0f}px", 12, y, GRAY)
    y += ROW_H + 6

    put(panel, "Emotion probabilities (emo_p0-7)", 12, y, CYAN, 0.55, 1); y += ROW_H
    for i, name in enumerate(LABELS):
        col = GREEN if i == top_i else (190, 190, 190)
        put(panel, f"emo_p{i} {name}", 12, y, col)
        bar(panel, 215, y, probs[i], col)
        put(panel, f"{probs[i]:.3f}", 395, y, col)
        y += ROW_H
    y += 6

    put(panel, "Gaze", 12, y, CYAN, 0.55, 1); y += ROW_H
    put(panel, f"gaze_yaw {row['gaze_yaw']:+.3f}    gaze_pitch {row['gaze_pitch']:+.3f}", 12, y); y += ROW_H + 6

    put(panel, "Action units  (* = used as model feature)", 12, y, CYAN, 0.55, 1); y += ROW_H
    for c in au_cols:
        used = c in MODEL_FEATS
        col = GREEN if used else GRAY
        put(panel, f"{'*' if used else ' '} {c}", 12, y, col)
        bar(panel, 215, y, row[c], col)
        put(panel, f"{row[c]:.3f}", 395, y, col)
        y += ROW_H
    y += 6

    put(panel, "Needs more than one frame (blank here):", 12, y, CYAN, 0.55, 1); y += ROW_H
    put(panel, "head_move, size_change, per-video stats", 12, y, GRAY)

    # Pad the photo to the panel height and join them
    if img.shape[0] < h:
        pad = np.full((h - img.shape[0], img.shape[1], 3), 30, np.uint8)
        img = np.vstack([img, pad])
    return np.hstack([img, panel])


def main():
    if img_arg is None:
        print('Usage: python single_image_test.py "C:\\path\\to\\image.jpg"')
        return
    if not img_arg.exists():
        print(f"Image not found: {img_arg}")
        return

    frame = cv2.imread(str(img_arg))
    if frame is None:
        print("OpenCV could not read that image.")
        return

    detector = FaceDetector(model_path="./weights/Alignment_RetinaFace.pth", device=ex.DEVICE)
    mtl = MultitaskPredictor(model_path="./weights//MTL_backbone.pth")

    tmp_path = str(PROJECT / "_tmp_single.jpg")
    # Exact same function the video pipeline calls on every sampled frame (frame 0, fps 1)
    row = ex.process_frame(frame, 0, 1.0, detector, mtl, tmp_path)
    if Path(tmp_path).exists():
        Path(tmp_path).unlink()

    if not row.get("face_found"):
        print("No face found in the image.")
        return

    # The extraction script writes emotion columns as "e,o_p{i}" but the dataset builder
    # reads "emo_p{i}". Add the emo_p names so you can see what the model would actually get.
    for i in range(8):
        if f"e,o_p{i}" in row:
            row[f"emo_p{i}"] = row[f"e,o_p{i}"]

    # head_move / size_change are frame-to-frame differences, so a single image has none
    row["head_move"] = np.nan
    row["size_change"] = np.nan

    au_cols = sorted((c for c in row if c.startswith("au_")), key=lambda c: int(c.split("_")[1]))

    # ---- Console output ----
    print("\n=== Per-frame descriptors (same as features/frames CSV) ===")
    print(f"face_found {row['face_found']}  det_conf {row['det_conf']:.3f}")
    print(f"box x1={row['x1']:.0f} y1={row['y1']:.0f} x2={row['x2']:.0f} y2={row['y2']:.0f}")
    for i, name in enumerate(LABELS):
        print(f"  emo_p{i} ({name}): {row[f'emo_p{i}']:.4f}")
    print(f"  gaze_yaw {row['gaze_yaw']:.4f}   gaze_pitch {row['gaze_pitch']:.4f}")
    for c in au_cols:
        print(f"  {'*' if c in MODEL_FEATS else ' '} {c}: {row[c]:.4f}")

    # ---- Temporary outputs (kept out of features/) ----
    pd.DataFrame([row]).to_csv(PROJECT / "single_image_result.csv", index=False)
    out = PROJECT / "annotated_single.jpg"
    cv2.imwrite(str(out), render(frame, row, au_cols))
    print(f"\nSaved: {out}\n       {PROJECT / 'single_image_result.csv'}")


if __name__ == "__main__":
    main()
