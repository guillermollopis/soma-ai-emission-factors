import csv
import pathlib

import pytest

import saef

ROOT = pathlib.Path(__file__).resolve().parents[1]


def rows(name):
    with open(ROOT / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


CROSSWALK = rows("region_grid_crosswalk.csv")
RESERVED = rows("reserved_capacity_factors.csv")
GRIDS = {r["grid_id"]: r for r in rows("grid_intensity_all.csv")}


def test_crosswalk_has_one_default_per_kind_and_unique_regions():
    ids = [r["region_id"] for r in CROSSWALK]
    assert len(ids) == len(set(ids))
    assert sum(r["is_unknown_region_default"] == "yes" for r in CROSSWALK) == 1
    assert sum(r["is_eu_only_processing_default"] == "yes" for r in CROSSWALK) == 1


@pytest.mark.parametrize("row", CROSSWALK, ids=lambda r: r["region_id"])
def test_crosswalk_region_resolves(row):
    f = saef.factor("B", row["region_id"])
    assert f["region_id"] == row["region_id"]
    assert f["grid_id"] == row["grid_id"]
    assert f["grid_kg_co2e_per_kwh"] == pytest.approx(float(row["grid_kg_co2e_per_kwh_factors_v3_lifecycle"]), rel=1e-9)
    assert f["kg_co2e_per_1m_billed_tokens"] > 0
    e = saef.estimate(tokens=1e6, model_class="B", region=row["region_id"])
    assert e.kg_co2e > 0 and e.kg_co2e_high_case > e.kg_co2e


@pytest.mark.parametrize("row", CROSSWALK, ids=lambda r: r["region_id"])
def test_crosswalk_row_is_consistent_with_grid_table(row):
    lifecycle = float(row["grid_kg_co2e_per_kwh_factors_v3_lifecycle"])
    assert 0 < lifecycle < 1.0
    assert row["grid_id_present_in_grid_intensity_all"] == "yes"
    assert row["grid_id"] in GRIDS
    assert float(row["grid_kg_co2e_per_kwh_grid_intensity_all"]) == pytest.approx(lifecycle, abs=1e-4)


def test_crosswalk_grid_range_matches_data():
    vals = [float(r["grid_kg_co2e_per_kwh_factors_v3_lifecycle"]) for r in CROSSWALK]
    assert 0.03 < min(vals) < 0.05
    assert 0.45 < max(vals) < 0.55
    assert float(next(r for r in CROSSWALK if r["is_unknown_region_default"] == "yes")["grid_kg_co2e_per_kwh_factors_v3_lifecycle"]) == pytest.approx(0.4832, abs=1e-4)


def test_every_cloud_region_grid_is_in_crosswalk_or_grid_table():
    for r in rows("cloud_region_factors.csv"):
        assert r["grid_id"] in GRIDS


def test_reserved_has_one_row_per_class():
    assert [r["model_class"] for r in RESERVED] == ["A", "B", "C"]


@pytest.mark.parametrize("row", RESERVED, ids=lambda r: r["model_class"])
def test_reserved_factors_positive_and_internally_consistent(row):
    num = {k: float(v) for k, v in row.items() if k not in {"model_class", "gpu", "class_members", "units", "basis", "source", "operating_regime", "idle_included", "boundary", "service_tier"} and v != ""}
    for k, v in num.items():
        assert v > 0, k
    assert num["server_kwh_per_gpu_hour"] == pytest.approx(num["avg_gpu_power_w_per_gpu"] * num["h_host_uplift"] / 1000, abs=2e-4)
    assert num["facility_kwh_per_gpu_hour"] == pytest.approx(num["server_kwh_per_gpu_hour"] * num["pue"], abs=2e-4)
    assert num["total_kg_per_gpu_hour_global_average"] == pytest.approx(
        num["electricity_kg_per_gpu_hour_global_average"] + num["embodied_kg_per_gpu_hour"] + num["construction_kg_per_gpu_hour"], abs=2e-4
    )
    assert num["electricity_kg_per_gpu_hour_global_average"] == pytest.approx(num["facility_kwh_per_gpu_hour"] * 0.4832, abs=2e-4)
    assert num["total_high_case_kg_per_gpu_hour_global_average"] > num["total_kg_per_gpu_hour_global_average"]
    assert num["pue_high_case"] > num["pue"] and num["h_host_uplift_high_case"] > num["h_host_uplift"]
    assert 400 < num["avg_gpu_power_w_per_gpu"] < 700
    assert 0.3 < num["total_kg_per_gpu_hour_global_average"] < 0.7
    assert 0.0005 < num["training_kg_co2e_per_m_billed_tokens"] < 0.02


def test_reserved_classes_order_by_power():
    p = {r["model_class"]: float(r["avg_gpu_power_w_per_gpu"]) for r in RESERVED}
    assert p["A"] > p["B"] > p["C"]
