"""Sum estimated carbon, energy and water for a CSV of calls, per model and per region. Runs offline."""
import csv
from collections import defaultdict
from pathlib import Path

import saef

rows = list(csv.DictReader(open(Path(__file__).with_name("calls.csv"), encoding="utf-8")))
by_model, by_region = defaultdict(lambda: [0, 0.0, 0.0, 0.0]), defaultdict(lambda: [0, 0.0, 0.0, 0.0])
estimates = []
for r in rows:
    e = saef.estimate(
        model=r["model"], region=r["region"], input_tokens=int(r["input_tokens"]),
        cached_input_tokens=int(r["cached_input_tokens"]), output_tokens=int(r["output_tokens"]),
    )
    estimates.append(e)
    wh = e.terms_kg_co2e["electricity"] / e.grid_kg_co2e_per_kwh * 1000
    for acc in (by_model[r["model"]], by_region[r["region"]]):
        acc[0] += 1
        acc[1] += e.kg_co2e * 1000
        acc[2] += wh
        acc[3] += e.water_ml or 0.0

print(f"{len(rows)} calls, factors v{saef.DATASET_VERSION}")
for title, table in (("model", by_model), ("region", by_region)):
    print(f"\n{title:<28}{'calls':>6}{'g CO2e':>10}{'Wh':>9}{'mL water':>10}")
    for key, (n, g, wh, ml) in sorted(table.items()):
        print(f"{key:<28}{n:>6}{g:>10.4f}{wh:>9.3f}{ml:>10.3f}")
total = saef.summarize(estimates)
print(f"\ntotal {total['kg_co2e'] * 1000:.4f} g CO2e, {total['water_ml']:.3f} mL water")
