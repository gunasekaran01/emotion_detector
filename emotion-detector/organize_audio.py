"""
Sort the raw dataset in training_audio/data/ into the class folders that
train.py reads.

    ang -> abnormal-angry       fea -> abnormal-fear
    sad -> abnormal-sad         hap -> normal-happy
    neu -> normal-conv
    dis -> abnormal-disgust     sur -> abnormal-surprise   (only if such files exist)

The emotion is taken from metadata.csv (column "emotion") and cross-checked
against the filename suffix (01_01_ang.wav -> "ang"). Files where the two
disagree, or whose emotion is unknown, are skipped and listed.

Usage (run from the project folder):
    python organize_audio.py                 # dry run: only shows what would happen
    python organize_audio.py --apply         # copy files into the class folders
    python organize_audio.py --apply --move  # move them instead of copying

Copying is the default so training_audio/data/ stays intact as your raw backup.
train.py only reads the class folders, so the copies are not counted twice.
"""

import os
import csv
import shutil
import argparse
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "training_audio")
SOURCE_DIR = os.path.join(TRAIN_DIR, "data")
METADATA_PATH = os.path.join(SOURCE_DIR, "metadata.csv")

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

# First three letters of the emotion -> class folder
CODE_TO_CLASS = {
    "ang": "abnormal-angry",
    "fea": "abnormal-fear",
    "sad": "abnormal-sad",
    "neu": "normal-conv",
    "hap": "normal-happy",
}
ALL_CLASSES = sorted(CODE_TO_CLASS.values())


def code_from_filename(name):
    stem = os.path.splitext(name)[0]
    return stem.split("_")[-1].strip().lower()[:3]


def speaker_from_filename(name):
    first = name.split("_")[0]
    return first if first.isdigit() else "unknown"


def load_metadata():
    meta = {}
    if not os.path.isfile(METADATA_PATH):
        print("metadata.csv not found - using filename suffixes only.")
        return meta
    with open(METADATA_PATH, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            meta[row["file_name"].strip()] = row
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true",
                        help="actually copy/move files (default is a dry run)")
    parser.add_argument("--move", action="store_true",
                        help="move instead of copy (needs --apply)")
    args = parser.parse_args()

    if not os.path.isdir(SOURCE_DIR):
        raise SystemExit(f"Folder not found: {SOURCE_DIR}")

    meta = load_metadata()
    names = sorted(n for n in os.listdir(SOURCE_DIR)
                   if n.lower().endswith(AUDIO_EXTENSIONS))
    if not names:
        raise SystemExit("No audio files found in training_audio/data/.")

    plan = []                      # (name, class)
    conflicts, unknown = [], []
    for name in names:
        file_code = code_from_filename(name)
        row = meta.get(name)
        meta_code = row["emotion"].strip().lower()[:3] if row and row.get("emotion") else None

        if meta_code and meta_code != file_code:
            conflicts.append((name, file_code, meta_code))
            continue
        code = meta_code or file_code
        if code not in CODE_TO_CLASS:
            unknown.append((name, code))
            continue
        plan.append((name, CODE_TO_CLASS[code]))

    missing_on_disk = sorted(set(meta) - set(names))

    # ---- summary ---------------------------------------------------------
    per_class = defaultdict(list)
    for name, cls in plan:
        per_class[cls].append(name)

    print(f"\n{'class':20s} {'files':>6s} {'speakers':>9s}")
    print("-" * 38)
    for cls in ALL_CLASSES:
        files = per_class.get(cls, [])
        speakers = {speaker_from_filename(n) for n in files}
        note = "" if files else "   <-- no recordings"
        print(f"{cls:20s} {len(files):6d} {len(speakers):9d}{note}")
    print("-" * 38)
    print(f"{'total':20s} {len(plan):6d}")

    if conflicts:
        print(f"\nSKIPPED {len(conflicts)} file(s): filename and metadata.csv disagree")
        for name, f_code, m_code in conflicts[:20]:
            print(f"  {name}: filename says '{f_code}', metadata says '{m_code}'")
    if unknown:
        print(f"\nSKIPPED {len(unknown)} file(s): unknown emotion code")
        for name, code in unknown[:20]:
            print(f"  {name}: '{code}'")
    if missing_on_disk:
        print(f"\n{len(missing_on_disk)} row(s) in metadata.csv have no audio file, e.g. {missing_on_disk[:5]}")

    empty = [c for c in ALL_CLASSES if not per_class.get(c)]
    if empty:
        print("\nNo recordings for: " + ", ".join(empty) +
              "\n  train.py will train without these classes until you add audio to them.")

    if not args.apply:
        print("\nDry run only. Re-run with --apply to copy the files.")
        return

    # ---- copy / move -----------------------------------------------------
    done = skipped = 0
    for name, cls in plan:
        src = os.path.join(SOURCE_DIR, name)
        dst_dir = os.path.join(TRAIN_DIR, cls)
        dst = os.path.join(dst_dir, name)
        os.makedirs(dst_dir, exist_ok=True)

        if os.path.exists(dst):
            if os.path.getsize(dst) == os.path.getsize(src):
                skipped += 1
                if args.move:
                    os.remove(src)       # identical copy already in place
                continue
            print(f"  EXISTS with different size, left alone: {dst}")
            skipped += 1
            continue

        if args.move:
            shutil.move(src, dst)
        else:
            shutil.copy2(src, dst)
        done += 1

    verb = "Moved" if args.move else "Copied"
    print(f"\n{verb} {done} file(s); {skipped} already in place.")
    print("Next:  python train.py --augment")


if __name__ == "__main__":
    main()
