# Face Enrollment Fraud Detection

This project implements the enrollment-fraud pipeline:

```text
Enrollment Attempt
  -> RetinaFace-style face detection
  -> Face alignment
  -> Image quality assessment
  -> ArcFace 512-D embedding
  -> HDBSCAN clustering
  -> Compare claimed identity
  -> Normal / Possible identity fraud
```

The dataset in this folder is expected to be arranged as identity folders inside
archives or extracted directories, for example:

```text
train.zip
  n000002/0001_01.jpg
  n000002/0002_01.jpg

val.zip
  n000001/0001_01.jpg
```

Each top-level folder name is treated as the claimed identity.

## Quick Start

Install any missing dependencies:

```powershell
pip install -r requirements.txt
```

Run a small validation pass first:

```powershell
python -m src.fraud_pipeline.cli run --input val.zip --output runs/val_sample --max-images-per-identity 25
```

Run the full validation archive:

```powershell
python -m src.fraud_pipeline.cli run --input val.zip --output runs/val_full
```

Run training archive with a cap per identity:

```powershell
python -m src.fraud_pipeline.cli run --input train.zip --output runs/train_sample --max-images-per-identity 50
```

## Outputs

The run directory contains:

- `enrollments.csv`: every processed enrollment attempt with quality and cluster fields.
- `clusters.csv`: one row per HDBSCAN cluster.
- `fraud_alerts.csv`: clusters where the same face cluster contains different claimed names.
- `summary.json`: counts and configuration for the run.

## Notes

- The default backend uses `insightface` because it is already available in this
  environment and provides ArcFace-compatible 512-D embeddings.
- The pipeline keeps the detector stage isolated as `RetinaFaceDetector`, so a
  dedicated RetinaFace package can be wired in later without changing clustering
  or reporting code.
- Start with small samples. Full `train.zip` has more than 176k images and will
  take time on CPU.
