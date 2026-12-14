# EEG Based Brain Activity Analysis Using Artificial Intelligence

Modular, CPU-friendly EEG seizure screening pipeline designed around the CHB-MIT Scalp EEG dataset (`256 Hz` `.edf` recordings) with a decoupled preprocessing, feature extraction, and inference architecture ready for multi-model screening panels and live EEG headset streams.

## Team Setup

### 1. Clone and activate the virtual environment

```bash
git clone <repo-url>
cd "EEG Brain Signal Analyser (AG)"
python -m venv venv
```

Activate `venv`:

- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

Install runtime and dev dependencies:

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
```

### 2. Verify with the synthetic smoke test (no dataset required)

```bash
python main.py --generate-sample --train --evaluate --simulate-live
ruff check .
python -m pytest -v
```

### 3. Download the CHB-MIT 5-subject seizure subset

Downloads only `chbXX-summary.txt` and seizure-containing `.edf` files for `chb01`, `chb02`, `chb03`, `chb05`, and `chb08` into `data/raw/chbmit/` (resumable via `.part` files):

```bash
python scripts/download_chbmit.py
```

Then run the streaming pipeline one `.edf` file at a time:

```bash
python main.py --preprocess --train --evaluate
```

## 4-Command Feature-Branch Workflow

```bash
git checkout -b feat/your-feature-name
git add .
git commit -m "Describe your change"
git push -u origin feat/your-feature-name
```
