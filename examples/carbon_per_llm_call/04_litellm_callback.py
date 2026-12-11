"""Per-call estimates through the LiteLLM callback. Falls back to the same tracker when litellm is not installed."""
import time

import saef

try:
    import litellm
    from saef.integrations.litellm import SaefLogger
except ImportError:
    litellm = None

if litellm:
    logger = SaefLogger(region="eu-west-1")
    litellm.callbacks = [logger]
    resp = litellm.completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "Hello"}], mock_response="Hi there")
    time.sleep(1)
    rec = resp._hidden_params["saef"]
else:
    print("litellm is not installed. To enable the callback: pip install litellm saef")
    print("then: litellm.callbacks = [SaefLogger(region='eu-west-1')] with SaefLogger from saef.integrations.litellm")
    e = saef.estimate(model="gpt-4o-mini", input_tokens=10, output_tokens=20, region="eu-west-1")
    rec = {
        "model": e.model, "model_class": e.model_class, "region_id": e.region_id, "dataset_version": e.version,
        "kg_co2e": e.kg_co2e, "kg_co2e_high_case": e.kg_co2e_high_case, "water_ml": e.water_ml,
        "energy_kwh": e.terms_kg_co2e["electricity"] / e.grid_kg_co2e_per_kwh,
    }

print(f"model {rec['model']} (class {rec['model_class']}), region {rec['region_id']}, factors v{rec['dataset_version']}")
print(f"CO2e   {rec['kg_co2e'] * 1000:.6f} g (high case {rec['kg_co2e_high_case'] * 1000:.6f} g)")
print(f"energy {rec['energy_kwh'] * 1000:.4f} Wh")
print(f"water  {rec['water_ml']:.4f} mL")
