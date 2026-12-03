"""Freeze the reference calculator's outputs into tests/fixtures/reference_parity.json.

Usage: python scripts/gen_reference_parity_fixture.py /path/to/deposit_dir
The deposit dir holds ai_inference_emissions.py and the CSVs of the Zenodo deposit (v3.6.0). The fixture lets
tests/test_saef.py check the package against the reference calculator in CI without network or the deposit."""
import csv
import hashlib
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "reference_parity.json"
CLASSES = ("A", "B", "C")
MIXES = (
    {"input_tokens": 10e6, "output_tokens": 2e6},
    {"input_tokens": 0.0, "output_tokens": 1e6},
    {"input_tokens": 5e6, "cached_input_tokens": 20e6, "output_tokens": 1e6},
    {"billed_tokens": 50e6},
)
EXTRA_REGIONS = [None, "eu-27", "DEU", "CAF", "SGP", "FRA", "USA", "SRVC", "NWPP", "ERCT", "global-average"]
NAMED = [(None, "eu-west-1"), ("azure", "swedencentral"), (None, "ap-southeast-1"), (None, "eu-south-2"), (None, "DEU"),
         (None, None), ("azure", "canadaeast"), ("gcp", "northamerica-northeast1"), (None, "CAF")]
MODELS = ("gpt-4o", "gpt-4o-mini", "o3", "llama-3.1-70b", "claude-sonnet-4-5", "gemini-2.5-flash")


def main(folder):
    folder = pathlib.Path(folder).resolve()
    spec = importlib.util.spec_from_file_location("ai_inference_emissions", folder / "ai_inference_emissions.py")
    off = importlib.util.module_from_spec(spec)
    sys.modules["ai_inference_emissions"] = off
    spec.loader.exec_module(off)

    with open(folder / "cloud_region_factors.csv", encoding="utf-8", newline="") as f:
        cloud = [(r["provider"], r["region_id"]) for r in csv.DictReader(f)]
    targets = [(p, r) for p, r in cloud] + [(None, r) for r in EXTRA_REGIONS]

    specs = []
    for prov, reg in targets:
        for cl in CLASSES:
            for mix in MIXES:
                specs.append({"model": None, "model_class": cl, "provider": prov, "region": reg, **mix})
    for prov, reg in NAMED:
        for model in MODELS:
            specs.append({"model": model, "model_class": None, "provider": prov, "region": reg,
                          "input_tokens": 10e6, "output_tokens": 2e6})

    cases = []
    for s in specs:
        kw = {k: v for k, v in s.items() if v is not None or k in ("provider", "region")}
        o = off.emissions(**kw)
        w = off.water(o["effective_tokens"], o["model_class"], s["provider"], s["region"])
        litres = w["litres_total_reig"]
        cases.append({
            "args": s,
            "kg_co2e": o["kg_co2e"],
            "kg_co2e_high_case": o["kg_co2e_high_case"],
            "effective_tokens": o["effective_tokens"],
            "model_class": o["model_class"],
            "water_ml": None if litres is None else litres * 1000,
        })

    doc = {
        "generator": "scripts/gen_reference_parity_fixture.py",
        "reference": "ai_inference_emissions.py from Zenodo 10.5281/zenodo.24653736 (dataset v3.6.0)",
        "reference_sha256": hashlib.sha256((folder / "ai_inference_emissions.py").read_bytes()).hexdigest(),
        "n_cases": len(cases),
        "cases": cases,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(cases)} cases)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
