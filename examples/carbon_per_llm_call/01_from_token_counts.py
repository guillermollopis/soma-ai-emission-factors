"""Estimated carbon, energy and water of one LLM call from plain token counts. Runs offline."""
import saef

e = saef.estimate(model="gpt-4o", input_tokens=1000, output_tokens=300, region="eu-west-1")
wh = e.terms_kg_co2e["electricity"] / e.grid_kg_co2e_per_kwh * 1000

print(f"model {e.model} (class {e.model_class}), region {e.region_id}, factors v{e.version}")
print(f"CO2e   {e.kg_co2e * 1000:.4f} g (high case {e.kg_co2e_high_case * 1000:.4f} g)")
print(f"energy {wh:.3f} Wh")
print(f"water  {e.water_ml:.3f} mL")
