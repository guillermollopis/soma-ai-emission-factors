"""Copy the dataset CSVs from the repo root into src/saef/data so the package ships them.
The repo-root CSVs stay the source of truth. Run before every build: python scripts/sync_data.py"""
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEST = ROOT / "src" / "saef" / "data"
FILES = [
    "token_basis_constants.csv",
    "cache_weight_by_workload.csv",
    "model_factors.csv",
    "model_class_mapping.csv",
    "region_grid_crosswalk.csv",
    "grid_intensity_all.csv",
    "cloud_region_factors.csv",
    "factors_v3_lifecycle.csv",
    "reserved_capacity_factors.csv",
    "region_water_factors.csv",
    "modality_factors.csv",
    "modality_sources.csv",
]

DEST.mkdir(parents=True, exist_ok=True)
for name in FILES:
    shutil.copyfile(ROOT / name, DEST / name)
    print(f"synced {name}")
