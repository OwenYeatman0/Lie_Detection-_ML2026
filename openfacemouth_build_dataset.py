from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

try:
    PROJECT = Path(__file__).resolve().parent
except NameError:
    PROJECT = Path.cwd()


FRAMES_DIR = PROJECT / "features" / "frames"
AUDIO_DIR = PROJECT / "features" / "audio"
OUT_CSV = PROJECT / "features" / "dataset.csv"

USE_BASELINE = True
USE_AUDIO = True
MIN_FACE_RATIO = 0.5   # the face must be found in at least 50% of sampled frames

# what we expect to find for each person (used only for a warning check)
BASELINES_PER_PERSON = 1
CLIPS_PER_PERSON = 10   # lies + truths together; the split is usually 5/5 but can be 6/4 or 4/6


# per-frame face features that get summarised for each clip
FEATS = (
    [f"emo_p{i}" for i in range(8)] +
    ["gaze_yaw", "gaze_pitch"] +
    [f"au_{i}" for i in range(8)] +
    ["head_move", "size_change"]
)

# Audio features that are NOT baseline-subtracted. The baseline clip holds 5
# statements back to back, so its counts and totals depend on how long it is,
# and its pause / latency numbers include the breaks BETWEEN statements. Those
# would not be comparable with a single lie or truth clip.
AUDIO_NO_BASELINE = {
    "aud_t_n_words", "aud_t_n_pauses", "aud_t_n_long_pauses",
    "aud_t_n_fillers", "aud_t_speech_span",
    "aud_t_response_latency", "aud_t_mean_pause", "aud_t_max_pause",
}


def label_from_name(video_name):
    """
    Work out what a clip is from the start of its file name.

    returns: "truth", "lie", "baseline", or None if the name does not match
    """
    name = video_name.lower()
    for lab in ("truth", "lie", "baseline"):
        if name.startswith(lab):
            return lab
    return None


def load_video(csv_path):
    """
    Load one clip's per-frame CSV and add two head-motion columns.

    returns: subject, clip name, dataframe
    """
    subject, video = csv_path.stem.split("__", 1)
    df = pd.read_csv(csv_path)
    for col in ["x1", "x2", "y1", "y2"]:
        if col not in df:
            df[col] = np.nan
    w = df["x2"] - df["x1"]                                   # face box width
    cx, cy = (df["x1"] + df["x2"]) / 2, (df["y1"] + df["y2"]) / 2
    df["head_move"] = np.hypot(cx.diff(), cy.diff()) / w      # how far the face moved
    df["size_change"] = w.diff().abs() / w                    # how much the box size changed

    for f in FEATS:
        if f not in df:
            df[f] = np.nan
    return subject, video, df


def aggregate(df):
    """
    Summarise each per-frame feature over the whole clip
    (mean, std, min, max, slope over time, average frame-to-frame change).

    returns: dict of <feature>_<statistic> -> value
    """
    out = {}
    t = df["time_s"].to_numpy(float)
    for f in FEATS:
        v = df[f].to_numpy(float)
        m = ~np.isnan(v)
        if m.sum() < 3:
            continue
        vv, tt = v[m], t[m]
        out[f + "_mean"] = vv.mean()
        out[f + "_std"] = vv.std()
        out[f + "_min"] = vv.min()
        out[f + "_max"] = vv.max()
        out[f + "_slope"] = np.polyfit(tt, vv, 1)[0] if np.ptp(tt) > 0 else 0.0
        out[f + "_absdiff"] = np.abs(np.diff(vv)).mean()
    return out


def load_audio():
    """
    Read every audio feature CSV made by opensmile_build_features.py.

    returns: dict mapping (subject, clip name) -> Series of audio features
    """
    feats = {}
    if not USE_AUDIO or not AUDIO_DIR.exists():
        return feats
    for c in sorted(AUDIO_DIR.glob("*.csv")):
        df = pd.read_csv(c, dtype={"subject": str, "video": str})
        if df.empty:
            continue
        row = df.iloc[0]
        cols = [k for k in df.columns if k.startswith("aud_")]
        feats[(str(row["subject"]), str(row["video"]))] = row[cols].astype(float)
    return feats


def check_clip_counts(videos):
    """
    Warn if a person is missing clips (not 1 baseline + 10 lie/truth clips).
    Just note, without warning, anyone whose lie/truth split is uneven.
    """
    counts = {}
    for v in videos:
        counts.setdefault(v["subject"], Counter())[v["label"]] += 1
    for subj in sorted(counts):
        c = counts[subj]
        if c["baseline"] != BASELINES_PER_PERSON or c["lie"] + c["truth"] != CLIPS_PER_PERSON:
            print(f"WARNING {subj}: found {c['baseline']} baseline, {c['lie']} lie, "
                  f"{c['truth']} truth clips (expected {BASELINES_PER_PERSON} baseline "
                  f"and {CLIPS_PER_PERSON} lie/truth clips in total)")
        elif c["lie"] != c["truth"]:
            print(f"note {subj}: uneven split, {c['lie']} lies / {c['truth']} truths")


def main():
    """
    Build the table of statistics the models train and test on.
    """
    csvs = sorted(FRAMES_DIR.glob("*.csv"))
    if not csvs:
        print(f"No frame CSVs in {FRAMES_DIR}. Run openface_extraction.py first")
        return

    audio = load_audio()
    print(f"audio features found for {len(audio)} clips" if audio else "no audio features (face only)")

    videos = []
    for c in csvs:
        subject, video, df = load_video(c)
        lab = label_from_name(video)
        if lab is None:
            print(f"skip (name must start with truth/lie/baseline): {video}")
            continue
        videos.append({"subject": subject, "video": video, "label": lab, "df": df})

    check_clip_counts(videos)
    subjects = {v["subject"] for v in videos}

    # each person's baseline = the average of their baseline clip
    face_base, audio_base = {}, {}
    for subj in subjects:
        base = [v for v in videos if v["subject"] == subj and v["label"] == "baseline"]
        if base:
            face_base[subj] = pd.concat([b["df"] for b in base])[FEATS].mean()
        a = [audio[(subj, b["video"])] for b in base if (subj, b["video"]) in audio]
        if a:
            audio_base[subj] = pd.concat(a, axis=1).mean(axis=1)

    rows = []
    for v in videos:
        if v["label"] == "baseline":
            continue                      # the baseline is a reference, not a row
        subj = v["subject"]
        df = v["df"].copy()
        ratio = df["face_found"].mean() if len(df) else 0.0
        if ratio < MIN_FACE_RATIO:
            print(f"drop (face in only {ratio:.0%} of frames): {subj}/{v['video']}")
            continue
        if USE_BASELINE:
            if subj not in face_base:
                print(f"drop (subject has no baseline clip): {subj}/{v['video']}")
                continue
            df[FEATS] = df[FEATS] - face_base[subj]

        row = {
            "subject": subj,
            "video": v["video"],
            "label": v["label"],
            "y": 1 if v["label"] == "lie" else 0,
            "n_frames": len(df),
            "face_ratio": ratio,
            "has_audio": 0,
        }
        row.update(aggregate(df))

        a = audio.get((subj, v["video"]))
        if a is not None:
            a = a.copy()
            if USE_BASELINE:
                norm_cols = [k for k in a.index if k not in AUDIO_NO_BASELINE]
                if subj in audio_base:
                    a[norm_cols] = a[norm_cols] - audio_base[subj][norm_cols]
                else:
                    a[norm_cols] = np.nan
            row.update(a.to_dict())
            row["has_audio"] = 1
        rows.append(row)

    if not rows:
        print("No usable clips, nothing saved.")
        return

    data = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}")
    print(f"{len(data)} clips, {data['subject'].nunique()} subjects, "
          f"{int(data['y'].sum())} lies / {int((1 - data['y']).sum())} truths, "
          f"{int(data['has_audio'].sum())} with audio")
    if audio and USE_BASELINE:
        missing = sorted(s for s in subjects if s not in audio_base)
        if missing:
            print(f"note: no audio baseline for subjects {missing}; their audio features were left empty")
    print("Next: run openface_evaluate.py")


if __name__ == "__main__":
    main()