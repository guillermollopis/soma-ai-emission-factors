"""Per-call estimates through the LiteLLM callback. Falls back to the same tracker when litellm is not installed."""
import time

from saef.integrations._base import Tracker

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
    rec = Tracker(region="eu-west-1").record("gpt-4o-mini", input_tokens=10, output_tokens=20)

print(f"model {rec['model']} (class {rec['model_class']}), region {rec['region_id']}, factors v{rec['dataset_version']}")
print(f"CO2e   {rec['kg_co2e'] * 1000:.6f} g (high case {rec['kg_co2e_high_case'] * 1000:.6f} g)")
print(f"energy {rec['energy_kwh'] * 1000:.4f} Wh")
print(f"water  {rec['water_ml']:.4f} mL")
