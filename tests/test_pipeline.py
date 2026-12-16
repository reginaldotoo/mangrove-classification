"""End-to-end check on a small synthetic scene, so the pipeline is tested without real data."""
import json
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import yaml
from rasterio.transform import from_origin
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'classify_mangroves.py'
N_BANDS = 16            # same band count as the Landsat 9 stacks
SIZE = 60               # pixels per side
PIXEL = 30              # metres


def make_scene(tmp_path):
    """Four horizontal strips, one per class, each with its own spectral signature."""
    rng = np.random.default_rng(0)
    data = np.empty((N_BANDS, SIZE, SIZE), np.float32)
    for cls in range(4):
        rows = slice(cls * 15, (cls + 1) * 15)
        data[:, rows, :] = (cls + 1) * 0.1 + rng.normal(0, 0.01, (N_BANDS, 15, SIZE))
    data[:, :2, :2] = np.nan                                     # a nodata corner
    transform = from_origin(800000, 620000, PIXEL, PIXEL)
    tif = tmp_path / 'L9_SR_Feature_Stack_test.tif'
    with rasterio.open(tif, 'w', driver='GTiff', height=SIZE, width=SIZE, count=N_BANDS,
                       dtype='float32', crs='EPSG:32630', transform=transform) as dst:
        dst.write(data)

    polys, classes = [], []
    for cls in range(4):
        for i in range(5):                                       # 5 small polygons per class
            x0 = 800000 + (2 + i * 11) * PIXEL
            y0 = 620000 - (cls * 15 + 4) * PIXEL
            polys.append(box(x0, y0 - 6 * PIXEL, x0 + 6 * PIXEL, y0))
            classes.append(cls + 1)
    shp = tmp_path / 'training.shp'
    gpd.GeoDataFrame({'Class': classes}, geometry=polys, crs='EPSG:32630').to_file(shp)
    return tif, shp


def test_shipped_config_has_every_section_the_script_reads():
    cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
    for key in ('data', 'runs', 'classifiers', 'postprocessing', 'wandb'):
        assert key in cfg, f'config.yaml is missing "{key}"'
    for key in ('seed', 'n_estimators', 'rf', 'svm', 'xgb'):
        assert key in cfg['classifiers']
    assert {'min_connected', 'focal_size'} <= set(cfg['postprocessing'])


def test_pipeline_runs_end_to_end(tmp_path):
    tif, shp = make_scene(tmp_path)
    cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
    cfg['data']['training_polygons'] = str(shp)
    cfg['classifiers']['n_estimators'] = 20                      # keep the test fast
    cfg['runs'] = [{'name': 'L9_SR', 'feature_stack': str(tif), 'output_dir': str(tmp_path / 'out')}]
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg))

    result = subprocess.run([sys.executable, str(SCRIPT), '--config', str(cfg_path), '--no-wandb'],
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]

    out = tmp_path / 'out'
    for clf in ('RF', 'SVM', 'XGB'):
        assert (out / f'classified_{clf}.tif').exists()
        assert (out / f'classified_postprocessed_{clf}.tif').exists()
        report = json.loads((out / f'accuracy_report_{clf}.json').read_text())
        assert report['overall_accuracy'] > 0.9                  # classes are easy to separate
        with rasterio.open(out / f'classified_{clf}.tif') as src:
            assert src.read(1)[0, 0] == 255                       # nodata corner stays nodata
