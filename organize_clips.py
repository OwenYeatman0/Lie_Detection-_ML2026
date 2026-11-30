import os
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

RAW_DIR = Path("raw_clips")
OUT_DIR = Path("videos")
DRY_RUN = False
MOVE = False
MERGE_BASELINE_PIECES = True
EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

PATTERNS = {
    "lie": r"(?<![a-z])lies?(?![a-z])",
    "truth": r"(?<![a-z])truths?(?![a-z])",
    "baseline": r"(?<![a-z])(baselines?|controls?|benchmarks?)(?![a-z])",
}

DEFAULT_EXPECTED = (10, 10, 1)
EXPECTED = {
    1: (11, 9, 1),
    2: (10, 10, 4),
    3: (11, 9, 1),
    7: (9, 11, 1),
}


def natural_key(path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(path))]


def find_subject(rel):
    folders = rel.parts[:-1]
    for part in folders:
        m = re.search(r"trial[\s_-]*0*(\d+)", part, re.I)
        if m:
            return int(m.group(1))
    for part in folders:
        m = re.search(r"(\d+)", part)
        if m:
            return int(m.group(1))
    return None


def find_label(rel):
    found = set()
    for part in list(rel.parts[:-1]) + [rel.stem]:
        for label, pattern in PATTERNS.items():
            if re.search(pattern, part.lower()):
                found.add(label)
    return found.pop() if len(found) == 1 else None


def get_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg")


def merge_clips(ffmpeg, pieces, dst):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for p in pieces:
            f.write("file '" + str(p.resolve()).replace("'", "'\\''") + "'\n")
        list_path = f.name
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", list_path,
           "-c:v", "libx264", "-c:a", "aac", str(dst)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    os.remove(list_path)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or "ffmpeg failed")


def place(src, dst):
    if dst.exists():
        print("    already exists, skipped")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    (shutil.move if MOVE else shutil.copy2)(str(src), str(dst))


def main():
    if not RAW_DIR.exists():
        print(f"Folder not found: {RAW_DIR.resolve()}")
        return
    files = sorted((p for p in RAW_DIR.rglob("*") if p.suffix.lower() in EXTS), key=natural_key)
    if not files:
        print(f"No video files found in {RAW_DIR}")
        return

    plan = defaultdict(lambda: defaultdict(list))
    unresolved = []
    for p in files:
        rel = p.relative_to(RAW_DIR)
        subject, label = find_subject(rel), find_label(rel)
        if subject is None or label is None:
            unresolved.append((rel, "no trial number" if subject is None else "label unclear"))
            continue
        plan[subject][label].append(p)

    print("clips found per person (lie / truth / baseline):")
    for subject in sorted(plan):
        exp = EXPECTED.get(subject, DEFAULT_EXPECTED)
        got = (len(plan[subject]["lie"]), len(plan[subject]["truth"]), len(plan[subject]["baseline"]))
        flag = "" if got == exp else f"   <-- expected {exp[0]} / {exp[1]} / {exp[2]}"
        print(f"  s{subject:02d}: {got[0]} / {got[1]} / {got[2]}{flag}")
        if MERGE_BASELINE_PIECES and got[2] > 1:
            print(f"        the {got[2]} baseline pieces will be joined into one baseline clip")

    if unresolved:
        print("\ncould not place these clips (rename them or move them into the right folder):")
        for rel, why in unresolved:
            print(f"  {rel}  ({why})")

    ffmpeg = None
    if not DRY_RUN and MERGE_BASELINE_PIECES:
        ffmpeg = get_ffmpeg()
        if ffmpeg is None and any(len(plan[s]["baseline"]) > 1 for s in plan):
            print("\nffmpeg not found (pip install imageio-ffmpeg); baseline pieces will be copied separately instead of joined")

    print("\nplan:")
    for subject in sorted(plan):
        dest_dir = OUT_DIR / f"s{subject:02d}"
        for label in ("baseline", "lie", "truth"):
            srcs = plan[subject][label]
            if label == "baseline" and MERGE_BASELINE_PIECES and len(srcs) > 1:
                dst = dest_dir / "baseline_01.mp4"
                for i, src in enumerate(srcs, 1):
                    print(f"  {src.relative_to(RAW_DIR)}  ->  {dst}  (piece {i} of {len(srcs)})")
                if DRY_RUN:
                    continue
                if dst.exists():
                    print("    already exists, skipped")
                    continue
                dest_dir.mkdir(parents=True, exist_ok=True)
                try:
                    if ffmpeg is None:
                        raise RuntimeError("ffmpeg not available")
                    merge_clips(ffmpeg, srcs, dst)
                    if MOVE:
                        for src in srcs:
                            src.unlink()
                except Exception as e:
                    print(f"    could not join the pieces ({e}); copying them separately instead")
                    if dst.exists():
                        dst.unlink()
                    for i, src in enumerate(srcs, 1):
                        place(src, dest_dir / f"baseline_{i:02d}{src.suffix.lower()}")
                continue
            for i, src in enumerate(srcs, 1):
                dst = dest_dir / f"{label}_{i:02d}{src.suffix.lower()}"
                print(f"  {src.relative_to(RAW_DIR)}  ->  {dst}")
                if not DRY_RUN:
                    place(src, dst)

    if DRY_RUN:
        print("\nDRY RUN: nothing was copied. Check the plan above, then set DRY_RUN = False and run again.")
    else:
        print(f"\nDone. {'Moved' if MOVE else 'Copied'} clips into {OUT_DIR}/")


if __name__ == "__main__":
    main()