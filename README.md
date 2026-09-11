# Walk / Run Activity Classifier

A wearable-sensor dashboard styled web app that classifies a single
accelerometer + gyroscope reading as Walking or Running, trained on 88,588
labeled sensor samples (Random Forest Classifier, 100 trees, test accuracy
99.14%). See `Walk-Run_Classification.ipynb` for the full EDA, model
comparison, and business report.

The sensor panel loads pre-filled with a real, confidently-classified
**Running** sample, so a visitor can click **Classify Activity**
immediately for a lively demo — the stick figure starts running in a
looping animation. A **Walk sample** button swaps in a real walking
reading instead.

## The animated figure

The walking/running figure is a small pre-rendered **looping GIF**
(`walk.gif` ~13KB, `run.gif` ~15KB, transparent background) — not a live
CSS/SVG animation computed in the browser. That's a deliberate design
choice: an earlier CSS/SVG version was drawn front-on with mirrored
left/right leg rotation, which looked like a symmetric jumping-jack
motion rather than walking from any viewing angle, and I had no way to
preview a live browser animation before shipping it. `generate_gait_gifs.py`
instead renders an explicit **side-view walk-cycle model** frame by frame
with PIL — figure facing right, one leg forward and one trailing with a
bent knee, visible feet, forward lean, arms swinging opposite the near
leg — the same convention used by every walking pictogram (crosswalk
signs, fitness icons). Each frame was inspected before the GIFs were
finalized. The app swaps between `walk.gif` and `run.gif` based on the
model's prediction.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit frontend and inference logic |
| `walk.gif` / `run.gif` | The two looping gait animations the app displays — pre-rendered, not computed live |
| `generate_gait_gifs.py` | Produces the two GIFs above from an explicit walk-cycle model. Not needed to deploy — included for transparency, and to regenerate/restyle the animation if you ever want to |
| `walkrun_pipeline.joblib` | Frozen Random Forest model + display metadata — produced once by `train_pipeline.py` |
| `train_pipeline.py` | Reproduces the notebook's preprocessing and refits the model. Not needed to deploy — included for transparency |
| `requirements.txt` | Python dependencies |

The app never re-trains on startup — it only loads the frozen `.joblib`
file (3.3MB, well under GitHub's 25MB web-upload limit — no size
workaround was needed for this project).

---

## Deploy to Streamlit Community Cloud (step by step)

Same free host used for the previous two projects.

### Part 1 — put the files on GitHub

1. If you don't already have one, create a free account at
   **github.com/join**.
2. Click the **+** icon (top right) → **New repository**. Name it e.g.
   `walk-run-classifier`. Set it **Public**. Skip the
   README/gitignore/license checkboxes (already included here). Click
   **Create repository**.
3. On the empty repo page, click **uploading an existing file** and drag
   in:
   - `app.py`
   - `walk.gif`
   - `run.gif`
   - `walkrun_pipeline.joblib`
   - `requirements.txt`
   - `README.md`

   Click **Commit changes**.

   (`train_pipeline.py`, `generate_gait_gifs.py`, and `.gitignore` are
   optional extras for transparency.)

### Part 2 — deploy

4. Go to **share.streamlit.io**, sign in with **Continue with GitHub**.
5. Click **Create app** → **Deploy a public app from GitHub**.
6. Fill in:
   - **Repository**: `<your-username>/walk-run-classifier`
   - **Branch**: `main`
   - **Main file path**: `app.py`
7. Optional: choose a custom subdomain under the URL field.
8. Click **Deploy**. It installs dependencies and opens automatically in
   1–2 minutes.

### Your link
`https://<your-chosen-subdomain>.streamlit.app`

### Updating later
Push a new commit to the GitHub repo — Community Cloud redeploys
automatically.

---

## Running locally (optional, to preview first)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Methodology summary

- **Features (7):** wrist position (left/right) + 3-axis accelerometer +
  3-axis gyroscope. `date`, `time`, and `username` were dropped —
  `username` had a single constant value across all 88,588 records.
- **Models compared:** Logistic Regression (86.39%), Decision Tree
  (98.60%), Random Forest (99.14%, selected), K-Nearest Neighbors (99.13%).
- **Tuning:** GridSearchCV confirmed the default Random Forest
  configuration (100 trees, unlimited depth, `min_samples_split=2`) was
  already near-optimal (best CV score 99.14%, matching the untuned model).
- **Top drivers:** `acceleration_y` (48.2% importance), `acceleration_z`
  (21.3%), `acceleration_x` (17.0%) — the accelerometer axes dominate;
  gyroscope and wrist position are minor contributors.

Full EDA, boxplot/correlation analysis, and the business write-up are in
the notebook.
