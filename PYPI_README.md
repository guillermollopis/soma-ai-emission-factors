# saef

Python access to SAEF, the SOMA AI Emission Factors. SAEF is a versioned dataset of estimated carbon and water factors for AI inference, by model class and region, built for Scope 3 Category 1 reporting under the GHG Protocol and CSRD. This package bundles the CSV files and gives you a small API and command line on top of them. It has no dependencies beyond the standard library.

Use it to track the estimated carbon and water footprint of OpenAI, Anthropic and other LLM API calls from the token usage each response already reports, with a LiteLLM callback, a LangChain handler, an MCP server, or one function call on a response object. The method is peer reviewed, published in Sustainable Production and Consumption 70 (2026) 320-347 (https://doi.org/10.1016/j.spc.2026.11.003).

Every number comes with the file, column and row it was read from, so you can trace an estimate back to the dataset.

## Install

```bash
pip install saef
```

For pandas users, `pip install "saef[pandas]"` adds the optional extra. The framework integrations below use `saef[litellm]`, `saef[langchain]`, `saef[llamaindex]` and `saef[haystack]`.

## Track OpenAI and Anthropic API calls

```python
from saef.integrations.openai import estimate_from_response

resp = client.chat.completions.create(model="gpt-4o-mini", messages=[...])  # or client.messages.create(...) with Anthropic
e = estimate_from_response(resp, region="eu-west-1")
print(e.kg_co2e, e.kg_co2e_high_case, e.water_ml)  # kg CO2e central and high case, water in mL
```

No SDK import is needed, so the same call works on OpenAI Chat Completions and Responses, Anthropic Messages, Google Gemini, AWS Bedrock Converse, Mistral and Cohere v2 chat responses, or the same shapes as dicts. Running totals per model and a JSON lines log are covered under Integrations below.

## Example

```python
import saef

print(saef.model_class_for("gpt-4o"))             # B
print(saef.factor("B", "eu-west-1")["kg_co2e_per_1m_billed_tokens"])

r = saef.estimate(tokens=1_000_000, model="gpt-4o-mini", region="eu-west-1")
print(r.kg_co2e, r.kg_co2e_high_case)             # central and conservative high case, kg CO2e
print(r.water_ml)                                 # mL, or None where the region has no water factor
for s in r.provenance[:3]:
    print(s["file"], s["line"], s["column"])      # the file, line and column behind each number
print(len(saef.regions()), saef.__version__, saef.DATASET_VERSION)  # 143 cloud regions, 3.14.0, 3.8.0
print(saef.citation())
```

Command line:

```bash
saef estimate --tokens 1000000 --model gpt-4o-mini --region eu-west-1
saef estimate --output-tokens 2e6 --input-tokens 10e6 --model gpt-4o --provider azure --region swedencentral
saef factor --model-class B --region us-east-1
saef modality --model whisper-1 --unit audio_minutes --count 60 --region eu-west-1
saef regions --provider aws
saef cite
```

## Integrations

The core package has no dependencies. The integrations below estimate carbon and water for each call from the token usage your framework already reports. The region comes from the `region` argument, then from the `SAEF_REGION` environment variable, then falls back to the global average. All of them keep running totals and can append one JSON line per call with `log_path=`.

LiteLLM, installed with `pip install "saef[litellm]"`. The estimate is also attached to `response._hidden_params["saef"]`.

```python
import time
import litellm
from saef.integrations.litellm import SaefLogger

logger = SaefLogger(region="eu-west-1")
litellm.callbacks = [logger]
resp = litellm.completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "Hello"}], mock_response="Hi there")
time.sleep(1)  # LiteLLM runs success callbacks in a background thread
t = logger.totals()
print(t["calls"], t["input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case, {t['water_ml']:.4f} mL")
```

```text
1 10 20
3.761e-07 kg CO2e, 6.015e-07 high case, 0.0018 mL
```

LangChain, installed with `pip install "saef[langchain]"`. This example uses a fake chat model so it runs offline. With a real model you pass the same handler in `callbacks`.

```python
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from saef.integrations.langchain import SaefCallbackHandler

handler = SaefCallbackHandler(region="eu-west-1")
reply = AIMessage(
    content="Hi there",
    response_metadata={"model_name": "gpt-4o"},
    usage_metadata={"input_tokens": 1200, "output_tokens": 300, "total_tokens": 1500, "input_token_details": {"cache_read": 800}},
)
llm = GenericFakeChatModel(messages=iter([reply]))
llm.invoke("Hello", config={"callbacks": [handler]})
t = handler.totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
```

```text
1 400 800 300
3.068e-05 kg CO2e, 4.717e-05 high case
```

LangChain v1 agents can use middleware instead of a callback. `SaefMiddleware` hooks `wrap_model_call` and `awrap_model_call`, records one estimate per model call, and with `attach=True` also writes the estimate to `AIMessage.response_metadata["saef"]`. It needs the `langchain` package, which the `langchain` extra installs. The example again uses a fake chat model.

```python
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from saef.integrations.langchain import SaefMiddleware

reply = AIMessage(
    content="Hi there",
    response_metadata={"model_name": "gpt-4o"},
    usage_metadata={"input_tokens": 1200, "output_tokens": 300, "total_tokens": 1500, "input_token_details": {"cache_read": 800}},
)
llm = GenericFakeChatModel(messages=iter([reply]))
mw = SaefMiddleware(region="eu-west-1", attach=True)
agent = create_agent(llm, tools=[], middleware=[mw])
out = agent.invoke({"messages": [("user", "Hello")]})
t = mw.totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
print(out["messages"][-1].response_metadata["saef"]["kg_co2e"])
```

```text
1 400 800 300
3.068e-05 kg CO2e, 4.717e-05 high case
3.068465686785111e-05
```

LlamaIndex, installed with `pip install "saef[llamaindex]"`. `SaefEventHandler` listens to LlamaIndex's instrumentation events and records one estimate per finished chat or completion call, reading token usage from the provider's raw response. The model name comes from the raw response, then from the call's start event. Streaming calls count only if the last chunk carries usage. This example uses a fake LLM so it runs offline. With a real LLM you register the handler once and call it as usual.

```python
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, LLMMetadata
from llama_index.core.llms import CustomLLM
from llama_index.core.llms.callbacks import llm_chat_callback
from saef.integrations.llamaindex import SaefEventHandler


class FakeLLM(CustomLLM):
    @property
    def metadata(self):
        return LLMMetadata(model_name="gpt-4o")

    @llm_chat_callback()
    def chat(self, messages, **kwargs):
        raw = {"model": "gpt-4o", "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "prompt_tokens_details": {"cached_tokens": 800}}}
        return ChatResponse(message=ChatMessage(role="assistant", content="Hi there"), raw=raw)

    def complete(self, prompt, formatted=False, **kwargs): ...
    def stream_complete(self, prompt, formatted=False, **kwargs): ...


handler = SaefEventHandler(region="eu-west-1").register()
FakeLLM().chat([ChatMessage(role="user", content="Hello")])
t = handler.totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
```

```text
1 400 800 300
3.068e-05 kg CO2e, 4.717e-05 high case
```

Haystack 2.x, installed with `pip install "saef[haystack]"`. `SaefTracker` is a pass-through component. Connect `replies` from a ChatGenerator, which carries the model and usage in each reply's `meta`. For a text Generator such as `OpenAIGenerator`, also connect its `meta` output to `meta`. It outputs the replies unchanged plus `saef`, one estimate dict per model call with a model name and token usage (a call with n > 1 returns several replies and one dict), and keeps running totals. This example uses a fake generator so it runs offline. With a real one you add, for example, `OpenAIChatGenerator` in its place.

```python
from typing import List
from haystack import Pipeline, component
from haystack.dataclasses import ChatMessage
from saef.integrations.haystack import SaefTracker


@component
class FakeChatGenerator:
    @component.output_types(replies=List[ChatMessage])
    def run(self, prompt: str):
        meta = {"model": "gpt-4o", "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "prompt_tokens_details": {"cached_tokens": 800}}}
        return {"replies": [ChatMessage.from_assistant("Hi there", meta=meta)]}


pipe = Pipeline()
pipe.add_component("llm", FakeChatGenerator())
pipe.add_component("saef", SaefTracker(region="eu-west-1"))
pipe.connect("llm.replies", "saef.replies")
result = pipe.run({"llm": {"prompt": "Hello"}})
print(result["saef"]["saef"][0]["kg_co2e"])
t = pipe.get_component("saef").totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
```

```text
3.068465686785111e-05
1 400 800 300
3.068e-05 kg CO2e, 4.717e-05 high case
```

Observability tools: OpenTelemetry (OpenLIT, OpenLLMetry), Langfuse and Helicone. These put CO2e, energy and water next to the token and cost fields your observability tool already shows. Every per-call record from the integrations now also has `energy_kwh` (facility electricity, including cooling and overhead) and `totals()` sums it. The numbers are estimates from published benchmarks and grid data, never measurements, and each one is labelled as such.

OpenTelemetry, installed with `pip install "saef[otel]"`. `SaefSpanExporter` wraps the span exporter you already use and works with any instrumentation that writes the GenAI token attributes: OpenLIT, OpenLLMetry (Traceloop), the `opentelemetry-instrumentation-openai-v2` family, or spans you send to Langfuse's OTel endpoint. A finished span cannot be changed in `SpanProcessor.on_end`, so the exporter copies each span that carries a model and token usage, adds the attributes below, and passes the copy on. Other spans pass through unchanged. This example keeps the spans in memory so it runs offline. In production you wrap `OTLPSpanExporter()` and use a `BatchSpanProcessor`.

```python
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from saef.integrations.otel import SaefSpanExporter

memory = InMemorySpanExporter()  # in production: OTLPSpanExporter() or your current exporter
exporter = SaefSpanExporter(memory, region="eu-west-1")
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))
tracer = provider.get_tracer("demo")

# What OpenLIT, OpenLLMetry or opentelemetry-instrumentation-openai-v2 record for one chat call
with tracer.start_as_current_span("chat gpt-4o", attributes={
    "gen_ai.operation.name": "chat", "gen_ai.request.model": "gpt-4o",
    "gen_ai.usage.input_tokens": 1200, "gen_ai.usage.output_tokens": 300, "gen_ai.usage.cache_read.input_tokens": 800,
}):
    pass

span, = memory.get_finished_spans()
for k, v in span.attributes.items():
    if k.startswith("saef."):
        print(k, f"{v:.3e}" if isinstance(v, float) else v)
```

```text
saef.co2e_g 3.068e-02
saef.co2e_g_high 4.717e-02
saef.energy_kwh 8.672e-05
saef.water_l 1.290e-04
saef.region eu-west-1
saef.model_class B
saef.version 3.8.0
saef.estimated True
```

What is read: `gen_ai.response.model`, then `gen_ai.request.model`; `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens`, or the older `gen_ai.usage.prompt_tokens` and `gen_ai.usage.completion_tokens` that older instrumentation versions write; `gen_ai.usage.cache_read.input_tokens` (or the underscore form `gen_ai.usage.cache_read_input_tokens`). The conventions count cached tokens inside the input total, so cache reads are subtracted from it to get the cache credit. OpenLIT's Anthropic instrumentation passes Anthropic's own input count through, which excludes the cache, so for those spans cache reads are added instead, and cache writes (`gen_ai.usage.cache_creation.input_tokens` or `cache_write`) count as ordinary input. Pass `input_includes_cache=` a function of the span to override the rule. A span's own `cloud.region` is used when SAEF knows it, with the cloud taken from `gen_ai.provider.name` (for example `aws.bedrock`). The resource's `cloud.region` is not used, because it says where your service runs, not where the model runs.

| attribute | type | meaning |
|---|---|---|
| `saef.co2e_g` | double | central estimate, grams CO2e, location-based |
| `saef.co2e_g_high` | double | conservative high case, grams CO2e |
| `saef.energy_kwh` | double | facility electricity, kWh |
| `saef.water_l` | double | water consumption, litres (absent where the region has no water factor) |
| `saef.region` | string | region whose grid was applied |
| `saef.model_class` | string | SAEF model class (A, B, C, or a modality class) |
| `saef.version` | string | SAEF dataset version |
| `saef.estimated` | boolean | always `true`: an estimate, not a measurement |

The names sit in a vendor namespace because OpenTelemetry has no energy or carbon attribute for GenAI yet. If one is adopted, `saef.energy_kwh` and `saef.co2e_g` map to it with a unit conversion (energy in joules is kWh times 3.6e6). Spans that already carry `saef.co2e_g` are not estimated again. If your instrumentations put usage on both a parent and a child span, both are counted.

Langfuse, installed with `pip install "saef[langfuse]"` (Langfuse Python SDK v3 or later). `SaefLangfuse` creates the numeric scores `saef_co2e_g`, `saef_co2e_g_high`, `saef_energy_kwh` and `saef_water_l` with `create_score` on a given `trace_id` (and optionally `observation_id`), or with `score_current_span` on the active observation when no trace id is passed. Each score has a comment and metadata saying it is an estimate, with the region, model class and dataset version. Scores can be charted and filtered in Langfuse, which plain span attributes sent over OTel cannot (Langfuse stores unmapped attributes under `metadata.attributes`). The client defaults to `langfuse.get_client()`. This example passes a stand-in client so it runs offline.

```python
from types import SimpleNamespace
from saef.integrations.langfuse import SaefLangfuse


class PrintClient:  # stands in for langfuse.get_client() so the example runs offline
    def create_score(self, **kw):
        print(kw["name"], f"{kw['value']:.3e}", kw["trace_id"], kw["data_type"])


saef_lf = SaefLangfuse(client=PrintClient(), region="eu-west-1")
resp = SimpleNamespace(model="gpt-4o", usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=300, prompt_tokens_details=SimpleNamespace(cached_tokens=800)))
saef_lf.score_response(resp, trace_id="0af7651916cd43dd8448eb211c80319c")
```

```text
saef_co2e_g 3.068e-02 0af7651916cd43dd8448eb211c80319c NUMERIC
saef_co2e_g_high 4.717e-02 0af7651916cd43dd8448eb211c80319c NUMERIC
saef_energy_kwh 8.672e-05 0af7651916cd43dd8448eb211c80319c NUMERIC
saef_water_l 1.290e-04 0af7651916cd43dd8448eb211c80319c NUMERIC
```

With a real client, call `saef_lf.score_response(resp)` inside `with get_client().start_as_current_observation(as_type="generation", ...)` to score that generation, or `saef_lf.score(model, input_tokens, output_tokens, cached_input_tokens, trace_id=...)` from token counts.

Helicone, with no extra install (standard library only). `Helicone-Property-*` headers are sent with the request, before the token counts exist, so `SaefHelicone` adds the estimate afterwards through Helicone's REST API: one `PUT /v1/request/{id}/property` per figure. Helicone stores property values as strings, so the numbers are sent as text. With `scores=True` it also posts `saef_co2e_ug`, `saef_energy_uwh` and `saef_water_ul` to `POST /v1/request/{id}/score`, in micro units because Helicone accepts integer scores only. The request id is the `helicone-id` response header, which `request_id_from_headers` reads. The API key comes from `api_key=` or `HELICONE_API_KEY`, and `base_url=saef.integrations.helicone.EU` selects the EU API. HTTP errors are raised. If Helicone has not logged the request yet when you call it, the HTTP error carries the estimate as `err.saef_record`: retry after a short wait with `saef_hc.attach(request_id, err.saef_record)`, which does not count the call again. This example replaces the HTTP call with a print so it runs offline.

```python
from saef.integrations.helicone import SaefHelicone


def show(method, url, body, api_key, timeout):  # the default sends the request with urllib
    print(method, url.split("/v1/")[1], body)


saef_hc = SaefHelicone(api_key="sk-helicone-...", region="eu-west-1", send=show)
saef_hc.record("8f1c2a5e-0000-4000-8000-000000000000", "gpt-4o", 400, 300, cached_input_tokens=800)
```

```text
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_co2e_g', 'value': '0.030684656867851108'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_co2e_g_high', 'value': '0.04717207505109863'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_energy_kwh', 'value': '8.672307991455507e-05'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_water_l', 'value': '0.00012896440043015607'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_region', 'value': 'eu-west-1'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_model_class', 'value': 'B'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_version', 'value': '3.8.0'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_estimated', 'value': 'true'}
```

With the OpenAI client pointed at the Helicone gateway, `raw = client.chat.completions.with_raw_response.create(...)` gives both parts: `saef_hc.record_response(raw.parse(), request_id_from_headers(raw.headers))`.

All figures are estimates from token counts, not measurements.

Response objects, with no extra install and no SDK import. `estimate_from_response` reads OpenAI Chat Completions and Responses, Anthropic Messages, Google Gemini (the `google-genai` `GenerateContentResponse` or the REST and Vertex AI JSON), AWS Bedrock Converse, Mistral and Cohere v2 chat responses, or the same shapes as dicts. Cache reads get the cache credit and cache writes count as ordinary input. Gemini thinking tokens count as output and Gemini tool-use prompt tokens as input, because Gemini reports both outside its prompt and candidate counts. Cohere is read from `usage.tokens`, the tokens the model processed, which can be far more than `usage.billed_units`. Cohere cached tokens get no cache credit, because the API does not say which count they sit in. Bedrock Converse and Cohere responses carry no model id, so pass it as `model=`.

Streams. Pass the one event that carries the usage of the whole call. For OpenAI Chat Completions that is the last chunk of a stream created with `stream_options={"include_usage": True}`. For the OpenAI Responses API pass `event.response` from the `response.completed` event. For Gemini pass the last chunk. For Bedrock ConverseStream pass the `metadata` event with `model=`. For Anthropic pass `stream.get_final_message()`, or the last `message_delta` event with `model=` when its usage has `input_tokens`.

```python
from types import SimpleNamespace
from saef.integrations.openai import estimate_from_response

resp = SimpleNamespace(
    type="message", model="claude-sonnet-4-5",
    usage=SimpleNamespace(input_tokens=200, output_tokens=150, cache_read_input_tokens=1800, cache_creation_input_tokens=0),
)
e = estimate_from_response(resp, region="eu-west-1")
print(e.model_class, f"{e.kg_co2e:.3e}", f"{e.kg_co2e_high_case:.3e}", f"{e.water_ml:.4f}")
```

```text
B 2.867e-05 4.269e-05 0.1097
```

Every figure is an estimate. Models the dataset treats as out of scope, such as music generation, and calls whose usage does not fit the model type, are skipped and counted in `totals()["skipped_calls"]`.

## Cost and carbon side by side

Cost and carbon side by side. If your team optimises AI cost as well as carbon, saef can put both on the same record. saef does not price tokens and has no price table. It takes the cost the framework already reports. With LiteLLM that is `response_cost`, in USD, and the logger stores it as `cost` and `cost_currency` next to the estimate. Calls where LiteLLM reports no cost simply have no cost fields.

```python
import time
import litellm
from saef.integrations.litellm import SaefLogger

logger = SaefLogger(region="eu-west-1")
litellm.callbacks = [logger]
resp = litellm.completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "Hello"}], mock_response="Hi there")
time.sleep(1)
rec = resp._hidden_params["saef"]
print(rec["kg_co2e"], rec["cost"], rec["cost_currency"])
t = logger.totals()
print(f"{t['cost']:.6f} {t['cost_currency']}, {t['g_co2e_per_usd']:.4f} g CO2e per USD")
```

`g_co2e_per_usd` is the central estimate in grams divided by the cost, over the calls that have a cost, and is `None` when the total cost is zero. To total records you logged or stored yourself, use `saef.summarize(records)`, which accepts the per-call dicts or `Estimate` objects and returns the same cost fields.

## MCP server

SAEF ships an MCP server so an AI agent can estimate the carbon, energy and water of AI usage on request. It runs locally over stdio and needs the optional `mcp` extra. The core package stays dependency-free.

```bash
pip install "saef[mcp]"
```

Claude Code.

```bash
claude mcp add saef -- saef-mcp
```

Claude Desktop, in `claude_desktop_config.json`.

```json
{
  "mcpServers": {
    "saef": { "command": "saef-mcp" }
  }
}
```

Cursor, in `.cursor/mcp.json`.

```json
{
  "mcpServers": {
    "saef": { "command": "saef-mcp" }
  }
}
```

If `saef-mcp` is not on your PATH, use `uvx --from "saef[mcp]" saef-mcp` as the command instead.

Tools.

- `estimate_footprint(tokens, model, region="global")` returns carbon in kg and g CO2e with a central and a high case, facility energy in Wh, water in mL where the region has a water factor, the model class, the region used, the dataset version and a provenance trail.
- `estimate_chat_usage(messages, model, region="global")` returns the same for chat exchanges, using the dataset's short-chat default of 1,210 tokens per exchange (928 input, 282 output).
- `estimate_modality(unit_count, unit, model, region="global", megapixels=None)` returns the same, with low and high, for embeddings, reranking, moderation, images, transcription, speech, voice and video.
- `model_class(model)` returns the class letter (A small, B mid-size, C large) and a description.
- `list_regions()` returns the accepted region codes, with names for cloud regions and countries.
- `compare_regions(tokens, model, regions)` returns carbon and water per region, sorted from lowest to highest carbon.

The server also exposes the resource `saef://about` with the licence, DOI and method paper. Every figure is an estimate, not a measurement.

Example prompt, "Using SAEF, what is the carbon and water footprint of 2 million gpt-4o tokens a month in eu-north-1 compared with us-east-1?"

## What the numbers are

The factors follow the v3 lifecycle boundary. An estimate has four terms: electricity, embodied hardware and data-centre construction (charged on effective tokens) and amortised training (charged on billed tokens).

- Effective tokens are output tokens plus weighted input tokens, divided by a reference-mix normaliser. Pass `tokens` for a billed total, which applies the default input share of 85% and no cache credit. Pass `output_tokens`, `input_tokens` and `cached_input_tokens` when your billing export gives the split. From dataset v3.8.0 the cached-input weight depends on the workload, W_cache = 0.30 x max(0.10, O / (512 + O)) with O the output tokens per request: pass `use_case` (`chat`, `document`, `inline` or `agentic`), or `requests`, or `output_tokens_per_request`. With none of them the conservative agentic weight applies (0.1316). It is derived, pending a direct test. The integrations pass `requests=1` for a single model call (a LiteLLM, LangChain, LlamaIndex or Haystack call, an OpenTelemetry chat or completion span, a response object, a Helicone request, a Langfuse generation), so cached input is weighted with that call's own output count. Records that can sum several calls (a Langfuse trace or current span, an OpenTelemetry `invoke_agent` or other non-call span, or counts passed to `Tracker.record`) keep the agentic default unless you pass `requests=`.
- Never multiply a billed token count by a per-effective-token footprint yourself. Use `estimate`, or the `kg_co2e_per_1m_billed_tokens` value from `factor`.
- A model maps to class A, B or C through the text rows of 680 identifier patterns, including AWS Bedrock, Azure and Vertex AI spellings. Closed models are class proxies by pricing tier, and the result says so in `warnings`. An unmapped identifier is assigned the conservative class C and flagged. Embeddings, reranking, moderation, images, transcription, speech, voice and video have their own model types, see below. Audio chat, music and OCR models are out of scope and raise an error.
- `region` can be a cloud region id (143 AWS, Azure and Google Cloud regions), an ISO-3 country code (210 countries and economies), a US eGRID subregion, `eu-27`, or `None` for the global average. A region that matches nothing raises `saef.SaefError` with suggestions.
- Water covers 18 regions, under two hydropower conventions (`water_ml` and `water_ml_excl_hydro`). Elsewhere `water_ml` is `None`, by design.
- `kg_co2e_high_case` is a conservative bound. The development line is reported separately and is never added to `kg_co2e`.

## Model types other than text (since dataset v3.4.0, speech, voice and video since v3.5.0)

Text models are charged on tokens by class A, B or C. Eleven more model types have their own unit and class, in `modality_factors.csv`. Every value there is an estimate, labelled `derived` (arithmetic on published benchmark results and documented facts) or `assumption` (an author judgement with a stated range). No provider publishes energy for these services.

| Model type | Class | Unit | Facility Wh, central (low to high) | g CO2e, eu-west-1 | g CO2e, us-east-1 |
|---|---|---|---|---|---|
| Text embeddings | E-small | 1,000 input tokens | 0.00055 (9e-05 to 0.052) | 0.00017 (2.7e-05 to 0.016) | 0.00018 (2.9e-05 to 0.017) |
|  | E-large | 1,000 input tokens | 0.016 (0.0019 to 0.45) | 0.0047 (0.00057 to 0.14) | 0.005 (0.00061 to 0.15) |
| Image embeddings | E-small | image | 0.00014 (2.3e-05 to 0.0023) | 4.3e-05 (7e-06 to 0.00069) | 4.6e-05 (7.5e-06 to 0.00074) |
|  | E-large | image | 0.016 (0.00048 to 0.45) | 0.0047 (0.00015 to 0.14) | 0.005 (0.00016 to 0.15) |
| Reranking | R-small | search unit | 0.028 (0.00075 to 0.58) | 0.0083 (0.00023 to 0.17) | 0.0089 (0.00024 to 0.19) |
|  | R-large | search unit | 0.47 (0.0094 to 23) | 0.14 (0.0028 to 6.8) | 0.15 (0.003 to 7.3) |
| Moderation | M-A | call | 0.0078 (0.00019 to 0.056) | 0.0023 (5.6e-05 to 0.017) | 0.0025 (6e-05 to 0.018) |
|  | M-B | call | 0.025 (0.00033 to 0.15) | 0.0075 (9.8e-05 to 0.046) | 0.008 (0.0001 to 0.049) |
| Token-billed images | IMG-TOK-B | 1024x1024 image, high quality | 0.69 (0.42 to 2.6) | 0.21 (0.13 to 0.78) | 0.22 (0.14 to 0.83) |
|  | IMG-TOK-A | image, size and quality unknown | 0.54 (0.23 to 2.6) | 0.16 (0.069 to 0.78) | 0.17 (0.074 to 0.83) |
| Per-image diffusion | D-small | image up to 1.05 MP | 0.54 (0.23 to 0.87) | 0.16 (0.069 to 0.26) | 0.17 (0.074 to 0.28) |
|  | D-large | image up to 1.05 MP | 3.2 (2.4 to 4.4) | 0.97 (0.73 to 1.3) | 1 (0.78 to 1.4) |
| Transcription | STT-ENC | audio minute | 0.06 (0.01 to 0.34) | 0.018 (0.0031 to 0.1) | 0.019 (0.0033 to 0.11) |
|  | STT-LLM-A | audio minute | 0.026 (0.011 to 0.051) | 0.0078 (0.0034 to 0.015) | 0.0083 (0.0036 to 0.016) |
|  | STT-LLM-B | audio minute | 0.083 (0.039 to 0.14) | 0.025 (0.012 to 0.042) | 0.027 (0.012 to 0.045) |
| Text-to-speech | TTS-B | 1,000 characters | 0.08 (0.036 to 0.51) | 0.024 (0.011 to 0.15) | 0.026 (0.011 to 0.16) |
|  | TTS-B | audio minute | 0.072 (0.037 to 0.38) | 0.022 (0.011 to 0.12) | 0.023 (0.012 to 0.12) |
| Realtime voice, turn-based | RT-A | 1,000 audio output tokens | 0.057 (0.03 to 0.11) | 0.017 (0.0089 to 0.034) | 0.018 (0.0095 to 0.036) |
|  | RT-B | 1,000 audio output tokens | 0.18 (0.1 to 0.3) | 0.055 (0.031 to 0.092) | 0.059 (0.033 to 0.098) |
|  | RT-A | conversation minute (fallback) | 0.12 (0.017 to 1.3) | 0.035 (0.0051 to 0.39) | 0.037 (0.0055 to 0.41) |
|  | RT-B | conversation minute (fallback) | 0.37 (0.059 to 3.5) | 0.11 (0.018 to 1) | 0.12 (0.019 to 1.1) |
|  | RT-C | conversation minute (fallback) | 1.4 (0.12 to 16) | 0.42 (0.035 to 4.9) | 0.44 (0.038 to 5.3) |
| Realtime voice, full-duplex | FD-A | active session minute | 0.081 (0.024 to 0.18) | 0.024 (0.0073 to 0.054) | 0.026 (0.0079 to 0.058) |
| Video | V-A | second at 720p | 24 (4.8 to 77) | 7.1 (1.4 to 23) | 7.6 (1.5 to 25) |
|  | V-B | second at 720p | 83 (22 to 338) | 25 (6.5 to 102) | 27 (7 to 109) |
|  | V-B | second at 1080p | 186 (26 to 1452) | 56 (7.8 to 437) | 60 (8.4 to 468) |
|  | V-C | second at 720p | 206 (83 to 844) | 62 (25 to 254) | 67 (27 to 272) |

How to map provider usage to a unit.

- **Text embeddings** turn text into vectors. Use OpenAI `usage.prompt_tokens`, Bedrock Titan `inputTokenCount`, Cohere `meta.billed_units.input_tokens` or the Google token count, as `input_tokens`. Class E-small covers list prices of USD 0.05 per million tokens or less and disclosed sizes up to 1B. Everything else is E-large.
- **Image embeddings** use `images`. Where the provider bills image tokens (Cohere Embed 4), pass them as `input_tokens`.
- **Reranking** scores documents against a query. Pass the tokens scored, summed over all query and document pairs, as `input_tokens`, or billed `search_units` when tokens are unknown (30,000 tokens per unit is assumed, 5,000 to 50,000).
- **Moderation** uses `input_tokens`, or `calls` when text length is unknown (500 tokens per call is assumed, 21 to 2,500). OpenAI moderation is free and absent from billing exports, so count calls in your own logs.
- **Token-billed image generation** (gpt-image, Gemini image). Pass `usage.output_tokens` or `candidatesTokenCount` as `image_output_tokens`, input text and image tokens as `input_tokens`, and the number of `images`. An image token is charged as one output token of the model's text class, and a closed model is never charged below an open diffusion model: the central value is the higher of token parity and the D-small value (0.45 Wh per 1024x1024 image at server level), and the low value never falls below the smallest model ML.ENERGY measured. The high value reaches class C. Without an image count, the floor assumes 1,056 tokens per image and at least one image. Count-only units are `images`, `images_1024_low`, `images_1024_medium`, `images_1024_high` and `images_4k`.
- **Per-image diffusion** (DALL-E, Imagen, Titan Image, Nova Canvas, Stable Diffusion, FLUX) uses `images`, with `megapixels=` above 1024x1024 (linear scaling, an assumption). Closed models with no disclosed size are D-large.
- **Transcription.** Whisper and managed services use `audio_minutes` or `audio_seconds`. For gpt-4o-transcribe models pass the reported audio `input_tokens` and text `output_tokens`. Minutes are a fallback that assumes 1,000 audio tokens per minute.
- **Text-to-speech.** Pass reported `audio_output_tokens` (gpt-4o-mini-tts, Gemini TTS) with text `input_tokens`, else billed `characters`, else `audio_minutes` (900 characters per minute is assumed, English). ElevenLabs credits convert to characters first. There is one class, TTS-B: no open-licence source supports a lower class for compact voices.
- **Realtime voice, turn-based** (gpt-realtime, Gemini Live, Nova Sonic, ChatGPT Advanced Voice). Use tokens: `input_tokens` (audio and text), `cached_input_tokens`, `text_output_tokens` and `audio_output_tokens`. The conversation is re-sent on every response, and only the token counts show it. Without tokens, `conversation_minutes` is an order-of-magnitude fallback, and `user_audio_minutes`, `assistant_audio_minutes` and `context_minutes` are its parts. Per-minute rows use OpenAI token rates.
- **Realtime voice, full-duplex** (gpt-live, advanced-voice-bidi). Use `active_session_minutes`. Standby minutes are zero. Backend model tokens (for example a codex model) are billed separately: estimate them under the backend model name.
- **Video (indicative).** Use `video_seconds` (720p) or `video_seconds_480p`, `video_seconds_1080p`, `video_seconds_2160p`, or `video_clips` (8 seconds at 720p is assumed). Classes follow the price per second at 720p: V-A up to USD 0.12, V-B to 0.30, V-C above and for unmapped names. The serving factor of 0.5 (0.2 to 1.0) is an assumption that moves every video value, and so are the resolution multipliers (480p 0.4, 1080p 2.25, 2160p 3.0). `gemini-omni-flash` billed in video seconds is video, billed in tokens it is text class B. Treat video values as indicative: every result carries a warning saying so, and Veo 2 (USD 0.50 per second) is V-C.

```python
import saef

saef.model_type_for("text-embedding-3-small")                                 # ('embedding_text', 'E-small')
e = saef.estimate_modality("whisper-1", 60, "audio_minutes", region="eu-west-1")
e.energy_wh, e.kg_co2e_low, e.kg_co2e, e.kg_co2e_high, e.water_ml             # facility Wh, kg CO2e, mL
saef.estimate_modality("veo-3.1-fast", 8, "video_seconds_1080p", region="us-east-1")
saef.estimate(model="gpt-image-1.5", region="eu-west-1",
              usage={"input_tokens": 50, "image_output_tokens": 4160, "images": 1})
```

```bash
saef modality --model dall-e-3 --unit images --count 100 --region eu-west-1
```

- **Routing.** A billing unit that names a model type (images, audio minutes, search units, video seconds) decides before the model name. If the name does not fit the unit, the conservative default class of the unit is used and flagged in `warnings`.
- **Energy chain.** Values are stored at GPU level and carried through the text chain unchanged: x 1.5 host x 1.1 idle = server, x 1.2 PUE = facility, then grid and water per region.
- **Lifecycle.** Construction and embodied hardware are charged per server kWh at the class A ratio. **Training is excluded** for every model type in this section, because there is no basis for it. Disclose it as excluded.
- **Ranges.** `low` and `high` are the class range of the energy at central overhead. `kg_co2e_high_case` is the central energy at the conservative overhead, as for text. The two are not combined. Ranges span two orders of magnitude for embeddings and Whisper, so report them with the central value.
- **Excluded.** Audio chat completion models (gpt-audio), music, OCR and fine-tuning have no factor and raise an error. Long video clips (20 seconds and more) are understated, because energy grows faster than length. Free or failed generations that no export lists are not counted.

## Estimates, not measurements

These figures are modelled estimates built from published benchmarks, grid averages and lifecycle studies. They are not measurements of any provider's infrastructure. The tables carry six significant figures as arithmetic, but the inputs support about two. Report the central value with the high case, and read the methodology before quoting them.

This package bundles the SAEF v3.8.0 tables (text per-token values and the non-text model types) and covers the H100 central case. Reserved accelerator-hour factors, the B200 sensitivity and the Tier 2b seat-based estimates in the full deposit are not exposed by this API.

## Licence

The dataset is licensed under the SOMA AI Emission Factors Data Licence 1.0 (Non-Commercial), see `LICENSE`, from dataset v3.3.0. The Python code is licensed under PolyForm Noncommercial 1.0.0, see `LICENSE-CODE`. Free for personal use, academic and non-profit research, journalism, charities and government. Any use by a company or freelancer, including internal ESG/CSRD reporting, needs a commercial licence: https://somaai.earth/licensing (guillermollopis@somaai.earth). Versions up to v3.2.0 (package 3.6.0 and earlier) remain under CC BY 4.0 (data) and MIT (code). Attribution for the data is required, see the citation below.

## Citation

Dataset (concept DOI, always the latest version): https://doi.org/10.5281/zenodo.20443585

```bibtex
@misc{llopis2026somafactors,
  author    = {Llopis-Garcia, Guillermo},
  title     = {{SOMA AI Emission Factors (SAEF)}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20443585}
}
```

Method paper: Llopis-Garcia, G. (2026), Accounting for Purchased Artificial Intelligence Inference in Corporate Greenhouse Gas Inventories, a Token-Based Method. Sustainable Production and Consumption 70 (2026) 320-347. https://doi.org/10.1016/j.spc.2026.11.003

## Links

- Homepage: https://somaai.earth/ai-footprint
- Docs: https://somaai.earth/ai-footprint/how-to/track-ai-api-emissions
- Repository: https://github.com/guillermollopis/soma-ai-emission-factors
- Paper: https://doi.org/10.1016/j.spc.2026.11.003 (preprint https://arxiv.org/abs/2606.10660)

mcp-name: io.github.guillermollopis/saef
