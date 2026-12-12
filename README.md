# Osteoporosis Detection from Knee X-rays (Deep Learning)

A 3-class image classifier: **Normal / Osteopenia / Osteoporosis**.
It uses transfer learning (ImageNet-pretrained EfficientNet-B0, PyTorch). **Training runs on Kaggle (or Colab), not on your laptop.**

## How to run it on Kaggle (step by step)

1. **(Already done)** Clean the dataset and build the upload file on your laptop. This is light work with no training:
   ```
   python prepare_data.py     # OS Collected Data/ -> data_clean/   (dedup + leak-free split, ~1 min)
   python prepare_knees.py    # data_clean/ -> data_knees/  (one knee per image, ~1 min)
   python make_bundle.py      # -> osteo_bundle.zip (~61 MB)
   ```
2. On kaggle.com choose **Create → New Dataset**, drag in `osteo_bundle.zip`, give it a title such as `osteo-bundle`, and click **Create**.
3. Choose **Create → New Notebook → File → Import Notebook** and upload `Osteoporosis_Kaggle.ipynb`.
4. In the right panel of the notebook:
   - **+ Add Input** → your `osteo-bundle` dataset.
   - **Accelerator → GPU T4 x2.** Not P100, which current PyTorch doesn't support.
   - **Internet → On.** Your Kaggle account must be phone-verified for this.
5. Click **Run All**. Training takes about 5–10 minutes.
6. The results are in `/kaggle/working/outputs/`: **`report.html`** (the results page for presenting), `best_model.pt`, metrics, plots and Grad-CAM. All of it is also packed into `osteo_results.zip`. The report step shows download links.
   - For a permanent, shareable record, choose **Save Version → Save & Run All (Commit)**. Kaggle keeps the outputs and plots with that version.

The notebook ends with a live web demo: a public link where you drag in an X-ray and see the prediction and heat-map.

**Colab instead?** Use `Osteoporosis_Colab.ipynb`: drag `osteo_bundle.zip` into Colab's Files panel, choose a T4 GPU, and Run all.

## Two modes (`MODE` in the notebook)

| Mode | Input | Test accuracy | Use |
|---|---|---|---|
| `whole` (default) | the whole X-ray, 448×448 | **76.3%** (AUC 0.855) | main model, live demo |
| `knee` | one joint-centred knee crop, 512×256 | about 48% | bone-only experiment, which measures how much the main model relies on clues outside the bone |

The report for the main model includes an "Explainability finding" section that explains this result.

## Why the dataset is cleaned first (important)

The raw folder has 1,947 files, but only **513 are unique, consistently-labelled X-rays**:

| Problem found | Files affected | What we do |
|---|---|---|
| Exact or re-encoded duplicates (same X-ray saved as .jpg/.png/.JPEG) | 1,042 extra copies | Keep one copy (the highest resolution) |
| 128×256 thumbnails, all down-scaled copies of large X-rays, found only in Normal/Osteoporosis | included above | Removed, so the model can't use "small image = not osteopenia" as a shortcut |
| The same X-ray filed under two different classes | 392 files | Dropped, because the true label is unknown |

If duplicates were left in, copies of the same X-ray would end up in both the training and test sets, and the reported accuracy would be inflated by memorisation.
`prepare_data.py` also re-encodes every image the same way (grayscale JPEG, longest side 1024 px), so file format can't reveal the class. It splits the data 70/15/15 (train/val/test), stratified by class, keeping near-identical images in the same split, and asserts that no near-duplicate crosses splits.
Details: `data_clean/summary.json` (counts) and `data_clean/removed.csv` (every dropped file and why).

## One knee per input (removing a layout shortcut)

Grad-CAM on the first model showed it sometimes looked at the gap *between* the legs instead of the bone. The reason: **57% of Osteopenia X-rays show both knees side by side, versus 14–20% in the other classes**. The model partly learned "two knees in the picture means Osteopenia".

`prepare_knees.py`, using `osteo/knee_crop.py`, fixes this:
- It detects two-knee X-rays automatically: 176 of them (17 Normal, 136 Osteopenia, 23 Osteoporosis). Every detection and every non-detection was checked visually.
- It splits each two-knee X-ray into left and right knees, trims edge bars (black padding, plate edges), and crops a window **centred on the knee joint**, sized relative to the knee width. A second model run showed Grad-CAM hitting such edge bars, so every input now shows the same anatomy at the same scale. The 513 X-rays become 689 single-knee images.
- Both knees of an X-ray stay in the same split (checked automatically).
- The same cropping runs at prediction time, so any X-ray you upload, with one knee or two, is handled identically.

Results are reported **per X-ray** (the predictions for both knees are averaged; this is the headline, comparable to the first run) and **per knee**.

## Model and training

- EfficientNet-B0 (ImageNet weights). Switch to `convnext_tiny`, `efficientnet_v2_s` or `resnet50` with one config line.
- Input is one knee at 512×256 (height × width), a tall format that fits a single leg. It is letterboxed (padded, never stretched), and grayscale is copied to 3 channels.
- Augmentation: small rotation, shift and scale, horizontal flip, brightness and contrast.
- Optimiser: AdamW with warmup and cosine LR, label smoothing 0.1, class-weighted loss, mixed precision.
- Early stopping on validation macro-F1. The best checkpoint is saved after every improvement.
- Test-time augmentation (horizontal flip) during evaluation.
- Reported on the untouched test set: accuracy (with a bootstrap 95% CI), macro-F1, per-class precision and recall, confusion matrix, and ROC-AUC.
- Grad-CAM heat-maps show where the model looks, so you can check that it focuses on bone rather than text markers.

## What to expect

After cleaning there are about 500 images, and the test set has 76. The test accuracy will be honest but noisy (roughly ±10 points), so look at the 95% CI.
Osteopenia sits between Normal and Osteoporosis, so most errors will be Osteopenia confused with a neighbouring class.
Clinically, osteoporosis is diagnosed by DXA bone-density (T-score). This project is a **research and education prototype, not a diagnostic device**.

## Web frontend (demo)

`frontend/` is a web page that runs the trained model in the browser, with no server-side AI and no GPU. You upload, drop or paste a knee X-ray, or click a test-set sample. The page shows the predicted class, the three probabilities, a position on a Normal to Osteoporosis scale and a Grad-CAM heat-map. The heat-map has Original, Heat-map and draggable Compare views, and you can choose which class it explains. The page flags uncertain results and colour images that are not X-rays, and can save the result as a PNG. Below that are the test results and the limitations.

**Start it locally:** double-click `run_frontend.bat`. You can also run `python -m http.server 8000` inside `frontend/` and open http://localhost:8000. Opening `index.html` directly from disk does not work, because browsers block loading the model from `file://`. The first load takes a few seconds while about 31 MB loads (the model plus the ONNX Runtime engine). After that, one X-ray takes about 1–3 s on a laptop CPU. This is inference only, not training.

How it stays faithful to the Python code:
- `export_onnx.py` (project root) turns `results_run/best_model.pt` into `model.onnx`. The graph includes normalisation, flip-TTA and Grad-CAM. For EfficientNet, Grad-CAM equals class-weighted activations, so no backward pass is needed. The `--verify` flag compares the output with `osteo.predict` and `osteo.gradcam`.
- `preprocess.js` is a port of Pillow's letterbox and bilinear resize. On all 76 test X-rays it gave **0 differing pixels** against `letterbox_resize`, and the **same predicted class as PyTorch for all 76**.
- In the browser the model runs in full precision and scores **56/76 (73.7%)**. The official 58/76 (76.3%) came from Kaggle's GPU in half precision (AMP). Two borderline X-rays, decided by 2–4 points, tip the other way.

**Host it on Render (free static site):**
1. Put this project on GitHub. `.gitignore` already leaves out the raw and cleaned datasets and the zips; the hosted page needs only `frontend/` (about 31 MB, every file under GitHub's 100 MB limit).
2. On Render: New → Blueprint, then pick the repo. `render.yaml` creates a static site named `osteoscan` that publishes `frontend/`. There is no build step. It also sets the `.wasm` content type and cache headers.
   To do it by hand instead: New → Static Site, with Build command `true` and Publish directory `frontend`.
3. Open the `https://osteoscan-….onrender.com` address Render gives you. The model runs in each visitor's browser, so the free plan is enough.

To re-export after retraining (CPU is fine), run:
`python export_onnx.py --ckpt results_run/best_model.pt --out frontend/model.onnx --verify frontend/samples/*.jpg`
This needs torch, torchvision, onnx, onnxruntime and matplotlib.

## Project layout

```
prepare_data.py            dataset cleaning, dedup and leak-free split (run once, CPU)
prepare_knees.py           splits two-knee X-rays and crops each knee -> data_knees/ (run once, CPU)
make_bundle.py             zips osteo/ + data_knees/ into osteo_bundle.zip
Osteoporosis_Kaggle.ipynb  the notebook to run on Kaggle (main)
Osteoporosis_Colab.ipynb   same pipeline for Google Colab
osteo/
  config.py                all hyper-parameters
  data.py                  dataset, letterbox, augmentations
  model.py                 backbone factory
  train.py                 training loop  (python -m osteo.train)
  evaluate.py              test metrics and plots (python -m osteo.evaluate --ckpt ...)
  predict.py               inference on new images (python -m osteo.predict --ckpt ... img.jpg)
  knee_crop.py             two-knee detection and knee cropping (numpy + PIL)
  gradcam.py               explainability heat-maps
  report.py                builds the self-contained report.html
frontend/                  browser demo: index.html, app.js, preprocess.js, model.onnx, ort/ (ONNX Runtime Web 1.31.1), samples/
export_onnx.py             best_model.pt -> frontend/model.onnx (with --verify against PyTorch)
run_frontend.bat           runs the demo locally at http://localhost:8000
render.yaml                Render static-site config for frontend/
OS Collected Data/         original raw dataset (never modified)
```

If you change the code in `osteo/`, re-run `python make_bundle.py` and upload the new zip. On Kaggle: open your dataset → New Version.
