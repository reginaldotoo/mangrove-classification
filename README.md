# Mangrove Classification Pipeline

Multi-classifier land cover classification of mangrove ecosystems in Greater Accra, Ghana using Sentinel-2 and Landsat 9 feature stacks.

Compares Random Forest, SVM-RBF, and XGBoost on four sensor/processing combinations (L9 SR, L9 TOA, S2 SR, S2 TOA) with polygon-based stratified splitting, post-processing, and full experiment tracking via Weights & Biases.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
│  GEE Export  │────▶│  Feature     │────▶│   Classification │
│  (JS script) │     │  Stacks      │     │   (RF/SVM/XGB)   │
└──────────────┘     │  .tif files  │     └────────┬─────────┘
                     └──────────────┘              │
┌──────────────┐                          ┌────────▼─────────┐
│  Training    │─────────────────────────▶│  Post-processing │
│  Polygons    │  polygon-based split     │  small patch     │
│  (.shp)      │  per-polygon sampling    │  removal + focal │
└──────────────┘                          │  mode smoothing  │
                                          └────────┬─────────┘
                     ┌──────────────┐              │
                     │  W&B         │◀─────────────┤
                     │  Dashboard   │     ┌────────▼─────────┐
                     └──────────────┘     │  Outputs         │
                                          │  • GeoTIFFs      │
                                          │  • JSON reports  │
                                          │  • Importance    │
                                          │    plots         │
                                          └──────────────────┘
```

## Quick Start

```bash
# Clone
git clone https://github.com/reginaldotoo/mangrove-classification.git
cd mangrove-classification

# Install
pip install -r requirements.txt

# Run all datasets and classifiers
python classify_mangroves.py --config config.yaml

# Run a single dataset
python classify_mangroves.py --config config.yaml --run L9_SR

# Run without W&B tracking
python classify_mangroves.py --config config.yaml --no-wandb

# Docker
docker build -t mangrove-classification .
docker run -v /path/to/data:/data mangrove-classification
```

## Data layout

`config.yaml` expects this layout in the folder you mount at `/data` (unzip `Training.zip` there; export the feature stacks with `Export_All_Feature_Stacks_2024.js` in Google Earth Engine):

```
data/
├── Training/Training 2024.shp
└── Images/
    ├── L9_SR_Feature_Stack_2024.tif
    ├── L9_TOA_Feature_Stack_2024.tif
    ├── S2_SR_Feature_Stack_2024.tif
    └── S2_TOA_Feature_Stack_2024.tif
```

To run without Docker, copy `config.yaml` and change the paths to your local folders.

## Configuration

All parameters are in `config.yaml`: file paths, sampling, classifier hyperparameters, post-processing and W&B settings.

## Experiment Tracking

Training runs log to [Weights & Biases](https://wandb.ai):

- Overall accuracy and kappa per classifier per dataset
- Per-class F1, precision, recall
- Feature importance plots
- Full config for reproducibility

```bash
wandb login
python classify_mangroves.py --config config.yaml
```


## Classes

| ID | Class | Color |
|----|-------|-------|
| 1  | Built-Up / Bareland | Grey |
| 2  | Other Vegetation | Green |
| 3  | Water | Blue |
| 4  | Mangroves | Red |


## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests build a small synthetic feature stack and training polygons, run the full pipeline (all three classifiers, post-processing and reports) and check the outputs. They also check that `config.yaml` contains every section the script reads. GitHub Actions runs them on every push, then builds the Docker image.

## Files

| File | Description |
|------|-------------|
| `classify_mangroves.py` | Full classification pipeline |
| `config.yaml` | All parameters and file paths |
| `Export_All_Feature_Stacks_2024.js` | Google Earth Engine export script |
| `Training.zip` | Training polygon shapefiles |
| `Dockerfile` | Containerized execution |
| `tests/` | End-to-end test on synthetic data |
| `.github/workflows/` | CI: tests, then Docker build |


