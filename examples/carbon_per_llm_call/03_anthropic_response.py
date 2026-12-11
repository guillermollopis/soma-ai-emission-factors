"""Estimate one Anthropic Messages call from its usage block, cache reads included. Runs offline."""
from types import SimpleNamespace as NS

from saef.integrations.openai import estimate_from_response, usage_from_response

resp = NS(
    type="message",
    model="claude-3-5-sonnet-20241022",
    usage=NS(input_tokens=100, output_tokens=400, cache_read_input_tokens=3000, cache_creation_input_tokens=500),
)
model, uncached, cached, out = usage_from_response(resp)
e = estimate_from_response(resp, region="eu-west-1")
wh = e.terms_kg_co2e["electricity"] / e.grid_kg_co2e_per_kwh * 1000

print(f"tokens: {uncached} uncached input (cache writes count here), {cached} cache read, {out} output")
print(f"model {model} (class {e.model_class}), region {e.region_id}, factors v{e.version}")
print(f"CO2e   {e.kg_co2e * 1000:.4f} g (high case {e.kg_co2e_high_case * 1000:.4f} g)")
print(f"energy {wh:.3f} Wh")
print(f"water  {e.water_ml:.3f} mL")
print("With the real SDK, pass the object returned by client.messages.create(...) in place of resp.")
