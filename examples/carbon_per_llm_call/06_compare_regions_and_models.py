"""The same call in three regions and three model classes, as estimates. Runs offline."""
import saef

MODELS = ["gpt-4o-mini", "gpt-4o", "claude-opus-4"]
REGIONS = ["eu-north-1", "eu-west-1", "us-east-1"]

print(f"1000 input tokens, 300 output tokens per call, factors v{saef.DATASET_VERSION}")
grams = []
print(f"{'model':<16}{'class':>6}{'region':>12}{'g CO2e':>10}{'high g':>10}{'Wh':>9}{'mL water':>10}")
for model in MODELS:
    for region in REGIONS:
        e = saef.estimate(model=model, region=region, input_tokens=1000, output_tokens=300)
        grams.append(e.kg_co2e * 1000)
        wh = e.terms_kg_co2e["electricity"] / e.grid_kg_co2e_per_kwh * 1000
        print(f"{model:<16}{e.model_class:>6}{region:>12}{e.kg_co2e * 1000:>10.4f}{e.kg_co2e_high_case * 1000:>10.4f}{wh:>9.3f}{e.water_ml:>10.3f}")
print(f"estimated range across the {len(grams)} rows: {min(grams):.4f} g to {max(grams):.4f} g CO2e per call")
