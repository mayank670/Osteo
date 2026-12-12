"""Pack code + cleaned data into ONE zip to upload to Kaggle (as a Dataset) or Colab.

    python prepare_data.py      # once
    python prepare_knees.py     # once
    python make_bundle.py       # -> osteo_bundle.zip
"""
import os
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "osteo_bundle.zip")
INCLUDE = ["osteo", "data_clean", "data_knees"]

if not os.path.isfile(os.path.join(ROOT, "data_knees", "manifest.csv")):
    raise SystemExit("data_knees/manifest.csv not found - run `python prepare_data.py` then `python prepare_knees.py` first.")

n = 0
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for top in INCLUDE:
        for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, top)):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for f in sorted(filenames):
                if f.endswith(".pyc"):
                    continue
                full = os.path.join(dirpath, f)
                arc = os.path.relpath(full, ROOT).replace(os.sep, "/")
                z.write(full, arc)
                n += 1
print(f"Wrote {OUT} ({n} files, {os.path.getsize(OUT) / 1e6:.1f} MB)")
