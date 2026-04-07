# How to run the app and set up your API

## 1. Install dependencies

From the `python` folder:

```bash
cd python
pip install -r requirements.txt
```

The list above includes **Google Drive API** packages so the app can **auto-download** GEE export CSVs after each tile finishes. If you skip Drive setup (below), the app still runs; you can add CSVs manually via “Add CSVs from Drive”.

---

## 2. Earth Engine API (required for Country scan)

Country scan uses the **Earth Engine Python API** to run the same scan as `gee/03_scan_aoi.js` per tile. You need a Google account with Earth Engine access and local credentials.

### Option A: Interactive login (easiest)

1. **Sign up for Earth Engine** (if needed): https://signup.earthengine.google.com/
2. **Authenticate from the command line:**
   ```bash
   earthengine authenticate
   ```
   This opens a browser; sign in with your Google account and approve. Credentials are stored (e.g. under `~/.config/earthengine/` or in your home directory).

### Option B: Service account (for servers / automation)

1. In Google Cloud Console, create a project and enable the **Earth Engine API**.
2. Create a **service account**, download its JSON key file.
3. In the [Earth Engine signup page](https://signup.earthengine.google.com/), register the service account email and approve it for Earth Engine.
4. Set the environment variable before running the app:
   ```bash
   set GOOGLE_APPLICATION_CREDENTIALS=C:\path\to\your\service-account-key.json
   ```
   (On Windows use `set`; on macOS/Linux use `export`.)

The Flask app calls `ee.Initialize(project=...)` when you run a country scan. You must supply a **Google Cloud project ID**: either enter it in the Country scan page in the "Earth Engine project" field, or set the environment variable **`EARTHENGINE_PROJECT`** (or **`GOOGLE_CLOUD_PROJECT`**) before starting the app. Credentials come from the steps above.

---

## 3. Google Drive (optional, for auto-download)

GEE exports tables to **Google Drive** (folder **GEEFinal**). To have the app **auto-download** those CSVs when each tile finishes:

1. Use the **same Google account** as for Earth Engine.
2. **Application Default Credentials** for that account:
   ```bash
   gcloud auth application-default login
   ```
   (Install [Google Cloud SDK](https://cloud.google.com/sdk/docs/install) if needed. Sign in with the same account that receives the GEE exports in Drive.)
3. If you use a **service account** (e.g. `GOOGLE_APPLICATION_CREDENTIALS`), enable the **Google Drive API** for that project in [Google Cloud Console](https://console.cloud.google.com/) → APIs & Services → Enable APIs.

If you skip this, the app still runs the GEE export; the log will explain why download failed (e.g. “No Drive credentials”, “Drive folder ‘GEEFinal’ not found”). You can then open Drive → **GEEFinal**, download the CSV, and use **Add CSVs from Drive** in the Country scan UI to upload and run score & merge.

---

## 4. Train a model first

Country scan **scores** each tile with your existing model. You need a trained model and feature list:

- Either use the main app: **Train model** → upload your training CSV → run train.
- Or from the command line:
  ```bash
  python 02_train_model.py --csv path/to/your_training.csv
  ```

This creates `outputs/random_forest_model.joblib`, `outputs/feature_columns.json`, and `outputs/feature_importances.csv`. Country scan uses these by default.

---

## 5. Run the web app

From the `python` folder:

```bash
python app.py
```

Then open in your browser: **http://localhost:5000**

- **Train & Score**: upload training CSV, train; upload scan CSV, score (single AOI).
- **Country scan**: click the link, select tiles on the South Sudan map, then **Run scan + score for selected tiles**. The app will run GEE export per tile, wait, optionally download, run `03_score_aoi.py` on each CSV, and merge results. Download **combined_results.csv** (and GeoJSON) when the run finishes.

---

## Quick checklist

| Step | What to do |
|------|------------|
| 1 | `pip install -r requirements.txt` |
| 2 | `earthengine authenticate` (or set `GOOGLE_APPLICATION_CREDENTIALS` for a service account) |
| 3 | (Optional) `gcloud auth application-default login` for Drive auto-download |
| 4 | Train a model once (web UI or `02_train_model.py --csv ...`) |
| 5 | `python app.py` → open http://localhost:5000 → use **Country scan** |

No API keys go in the code; Earth Engine and Drive use the credentials from the commands above (and/or the service account JSON path in the environment variable).

**Finding your project ID:** In the [Earth Engine Code Editor](https://code.earthengine.google.com/), look at the top of the script editor (it often shows the project). Or in [Google Cloud Console](https://console.cloud.google.com/) → select your project → the **Project ID** is on the dashboard. Use that exact value (e.g. `my-project-123`) in the Country scan "Project ID" field or in `EARTHENGINE_PROJECT`.
