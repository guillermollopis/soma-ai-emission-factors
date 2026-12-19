# SOMA AI Emission Factors (SAEF)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20443585.svg)](https://doi.org/10.5281/zenodo.20443585)
[![Paper DOI](https://img.shields.io/badge/DOI-10.1016/j.spc.2026.11.003-blue.svg)](https://doi.org/10.1016/j.spc.2026.11.003)
[![arXiv](https://img.shields.io/badge/arXiv-2606.10660-b31b1b.svg)](https://arxiv.org/abs/2606.10660)
[![License: Non-Commercial](https://img.shields.io/badge/License-Non--Commercial-lightgrey.svg)](https://somaai.earth/licensing)
[![SAEF MCP server on Glama](https://glama.ai/mcp/servers/guillermollopis/soma-ai-emission-factors/badges/score.svg)](https://glama.ai/mcp/servers/guillermollopis/soma-ai-emission-factors)
[![Verified reproducible](https://github.com/guillermollopis/soma-ai-emission-factors/actions/workflows/verify.yml/badge.svg)](https://github.com/guillermollopis/soma-ai-emission-factors/blob/main/VERIFICATION.md)

The published dataset is re-checked automatically every week by a public workflow, see [VERIFICATION.md](VERIFICATION.md).

SOMA AI Emission Factors (SAEF) is a versioned dataset of estimated carbon and water factors for AI inference, by model class and by region, built for Scope 3 Category 1 reporting under the GHG Protocol and CSRD. It covers 210 countries and economies, 27 US eGRID subregions and 143 AWS, Azure and Google Cloud regions. Every factor traces to a file and a source, and the calculator returns the file, line and column behind each number. Published by [SOMA AI](https://somaai.earth), Barcelona, under a non-commercial licence, see the Licence section. The method is published in Sustainable Production and Consumption 70 (2026) 320-347, https://doi.org/10.1016/j.spc.2026.11.003 (free preprint arXiv 2606.10660).

This repository holds the v3.8.3 tables (lifecycle boundary; v3.8.1 to v3.8.3 change only the model mapping, which grows from 680 to 810 rows; v3.8.3 version DOI [10.5281/zenodo.25235660](https://doi.org/10.5281/zenodo.25235660); v3.8.2 version DOI [10.5281/zenodo.25012694](https://doi.org/10.5281/zenodo.25012694); v3.8.0 changes the method: the cached-input weight now depends on the workload, class factors move by up to 6.2%, the model mapping grows from 299 to 680 rows, Alberta gets its own grid row and AWS Spain (eu-south-2) is the 18th region with water factors; v3.8.0 version DOI [10.5281/zenodo.24873588](https://doi.org/10.5281/zenodo.24873588); v3.7.0 changes only the model mapping, with 11 new rows and the Nova multimodal embeddings now in scope; v3.7.0 version DOI [10.5281/zenodo.24785467](https://doi.org/10.5281/zenodo.24785467); v3.6.0 changes only the Tier 2b reasoning multiplier of the full deposit, from 25 to 3, which the Python package does not use; v3.6.0 version DOI [10.5281/zenodo.24653736](https://doi.org/10.5281/zenodo.24653736); v3.5.0 version DOI [10.5281/zenodo.24596349](https://doi.org/10.5281/zenodo.24596349); v3.4.0 ([10.5281/zenodo.24591290](https://doi.org/10.5281/zenodo.24591290)) adds embeddings, reranking, moderation, image generation and transcription, and v3.5.0 adds text-to-speech, realtime voice and video) and the source of the `saef` Python package. The complete deposit, with the reference calculator, the generator scripts and the supplementary documents, is on [Zenodo](https://doi.org/10.5281/zenodo.20443585).

## Frugal AI

Frugal AI means getting the same result from AI with less compute, so a lower bill and lower emissions. SAEF is the carbon half of that measurement. SOMA AI uses it, together with list prices, in the [Frugal LLM Index](https://somaai.earth/ai-footprint/most-frugal-llms), which ranks commercial LLMs by cost and estimated carbon per task. For the definition, the French AFNOR Spec 2314 and how to measure frugal AI in a company, see [What is frugal AI?](https://somaai.earth/ai-footprint/frugal-ai) ([en français](https://somaai.earth/ai-footprint/ia-frugale), [en español](https://somaai.earth/ai-footprint/ia-frugal)).

## How can I measure the environmental impact of the AI I use?

AI that runs on hardware you control can be metered, with a power meter or with tools such as CodeCarbon that read hardware energy counters. AI you buy as a service (ChatGPT, Copilot, Claude, Gemini, API calls to a provider) cannot be metered by the customer, because providers do not publish energy for the requests you send. It can only be estimated from usage (tokens, messages or spend), an energy factor for the model size and the grid where it runs. That estimate is what SAEF is for.

| Your AI use | Fits | What you get |
|---|---|---|
| Training or inference on your own GPUs | CodeCarbon, Green Algorithms | Estimated energy and emissions of your own hardware |
| API calls made from your code | `saef` (this package, LiteLLM, LangChain, LlamaIndex and Haystack integrations) or EcoLogits | Per-call estimates |
| ChatGPT, Copilot or Claude seats across a company | SAEF factors applied to seats x messages, or the free [SOMA AI calculator](https://somaai.earth/ai-footprint/calculator) (also as a [Hugging Face Space](https://huggingface.co/spaces/soma-ai/saef-ai-footprint-estimator)) | An organisation-wide estimate for Scope 3 category 1 |
| Cloud infrastructure you rent | Your cloud provider's carbon dashboard | Emissions of your cloud account |

Full answer with a worked 250-seat Copilot example and published per-query figures: [How can I measure the environmental impact of the AI I use?](https://somaai.earth/ai-footprint/answers/how-to-measure-environmental-impact-of-ai-you-use) (Spanish: [¿Cómo puedo medir el impacto ambiental de la IA que uso?](https://somaai.earth/ai-footprint/respuestas/como-medir-impacto-ambiental-ia)). All SAEF figures are estimates, not measurements.

## Questions this dataset answers

### How can I estimate the carbon footprint of the AI tools my company uses (ChatGPT, Copilot, Claude)?

Count usage per tool, such as seats, messages or tokens, and multiply by a per-query or per-token factor for the model class and the grid region. SAEF (SOMA AI Emission Factors) publishes those factors, and the free [SOMA AI calculator](https://somaai.earth/ai-footprint/calculator) applies them to company seats. The result is an estimate with a range, not a meter reading.

### How do I calculate CO2e from LLM API token usage?

Divide billed tokens by one million and multiply by the SAEF factor F (kg CO2e per million tokens) for the model class and region: `kg CO2e = T_billed / 1e6 x F`. This one-line form assumes the dataset's default mix of input and output tokens and gives no cache credit. For a different mix, use the full form on the [formula page](https://somaai.earth/ai-footprint/how-to/llm-token-co2e-formula). For a mid-size model, F is 0.00688 kg per million tokens in EU North (Sweden) and 0.0246 kg in US East (N. Virginia).

### Which tool fits which kind of AI use?

CodeCarbon or Green Algorithms fit your own GPUs. EcoLogits or the `saef` package fit API calls made from code. The SOMA AI calculator or SAEF factors fit company seats. Your cloud provider's carbon dashboard fits infrastructure you rent.

### Can CodeCarbon track API calls to OpenAI, Anthropic or Gemini?

No. CodeCarbon reads the power of hardware you run, and its own README points users of remote APIs to EcoLogits. For API-based LLM usage you need an estimate from token counts. EcoLogits does that per call by wrapping the provider SDKs. The `saef` package does it from the response object or from billing totals (`pip install saef`, then `saef.estimate(...)` or `estimate_from_response(resp)`), with a LiteLLM callback and LangChain middleware. The two draw the boundary differently (SAEF adds amortised training), so pick one and state which.

### Where does purchased AI go in a GHG inventory?

Under Scope 3 category 1 (purchased goods and services). Label the figure as an estimate, show a low-to-high band, and name the factor version used, for example SAEF v3.8.3.

### Can the energy use of a provider's AI be measured directly?

No. Providers do not publish per-customer energy for the requests you send, so a customer can only estimate it from usage, model size and grid. SAEF is an estimation dataset built on published benchmarks, and its figures are not measurements.

### How much electricity does one AI prompt use?

SAEF estimates 0.03 to 0.35 Wh at facility level for a 1,210-token chat exchange, from a small (class A) to a large (class C) model, and 0.093 Wh for a mid-size (class B) model. Published figures for comparison are 0.24 Wh for the median Gemini Apps text prompt (Google, August 2025) and about 0.3 Wh for a GPT-4o query (Epoch AI). Long documents, coding agents and reasoning modes process far more tokens and use far more.

### How much water does ChatGPT or another AI chatbot use per prompt?

SAEF estimates 0.14 to 0.89 mL for a mid-size chat exchange, depending on the cloud region, because the region changes the water, not the watt-hours. Google reports 0.26 mL for its median Gemini Apps text prompt. The viral bottle-of-water-per-email figure (about 519 mL, Washington Post and UC Riverside, 2024) counted the water behind the electricity with mid-2024 assumptions. Details on the [water page](https://somaai.earth/ai-footprint/guides/ai-water-footprint).

### How do I measure the carbon footprint of my own AI use, as one person?

Count your messages, pick a model class and apply the grid of the region. With a mid-size model, a reasoning uplift and a US East grid, 20 chat messages a day for a year come to about 0.26 kg CO2e (band 0.13 to 0.59 kg), and about 0.07 kg on a Swedish grid. Coding agents, long documents and image or video generation add much more per request. A step-by-step answer is on [How can I measure the environmental impact of the AI I use?](https://somaai.earth/ai-footprint/answers/how-to-measure-environmental-impact-of-ai-you-use)

### Which AI model has the lowest footprint?

Model size class and serving region decide most of the estimate, more than the brand. Smaller models and low-carbon grids give the lowest carbon per exchange, but low-carbon grids are not always the lowest-water ones. Per-model estimates are on the [models compared page](https://somaai.earth/ai-footprint/answers/ai-models-carbon-footprint-compared).

Cite the dataset as [10.5281/zenodo.20443585](https://doi.org/10.5281/zenodo.20443585).

## Install

```bash
pip install saef
```

```python
import saef

saef.model_class_for("gpt-4o")                                   # B
r = saef.estimate(tokens=1_000_000, model="gpt-4o-mini", region="eu-west-1")
r.kg_co2e, r.kg_co2e_high_case, r.water_ml                      # estimates, with provenance in r.provenance
```

```bash
saef estimate --tokens 1000000 --model gpt-4o-mini --region eu-west-1
```

The package bundles the twelve CSV files below (all but `term_constants.csv`) and has no dependencies. It is built from this repository with `python scripts/sync_data.py && python -m build`.

## Carbon per LLM call in Python

Estimated carbon, energy and water of one LLM API call, from token counts, a model and a cloud region. No API key needed.

```python
import saef

e = saef.estimate(model="gpt-4o", input_tokens=1000, output_tokens=300, region="eu-west-1")
wh = e.terms_kg_co2e["electricity"] / e.grid_kg_co2e_per_kwh * 1000
print(f"model {e.model} (class {e.model_class}), region {e.region_id}, factors v{e.version}")
print(f"CO2e   {e.kg_co2e * 1000:.4f} g (high case {e.kg_co2e_high_case * 1000:.4f} g)")
print(f"energy {wh:.3f} Wh")
print(f"water  {e.water_ml:.3f} mL")
```

```text
model gpt-4o (class B), region eu-west-1, factors v3.8.3
CO2e   0.0338 g (high case 0.0527 g)
energy 0.099 Wh
water  0.147 mL
```

More runnable scripts (OpenAI and Anthropic responses, the LiteLLM callback, a CSV of calls, region and model comparison) are in [examples/carbon_per_llm_call](examples/carbon_per_llm_call). Two further folders take a whole feature rather than one call: an SCI for AI consumer-boundary score per functional unit, with the billed-to-effective token conversion written out, in [examples/sci_for_ai_score](examples/sci_for_ai_score), and the cost and estimated footprint of embedding a corpus plus its monthly queries, with prices passed in as arguments, in [examples/embedding_a_corpus](examples/embedding_a_corpus).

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

On the LiteLLM proxy, list the ready-made instance in config.yaml. It takes the region from `SAEF_REGION` and writes one JSON line per call (estimate, `call_id`, and the cost LiteLLM reports) to the file in `SAEF_LOG_PATH`.

```yaml
litellm_settings:
  callbacks: ["saef.integrations.litellm.proxy_handler_instance"]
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
2.985e-05 kg CO2e, 4.582e-05 high case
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
2.985e-05 kg CO2e, 4.582e-05 high case
2.9854360788232524e-05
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
2.985e-05 kg CO2e, 4.582e-05 high case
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
2.9854360788232524e-05
1 400 800 300
2.985e-05 kg CO2e, 4.582e-05 high case
```

Agent frameworks: Pydantic AI, the OpenAI Agents SDK, DSPy, CrewAI, smolagents, AutoGen, Strands Agents and Google ADK. Each records one estimate per model call, with that call's own model name, so a run that calls several models, or one model several times, gets one record per call.

Pydantic AI, installed with `pip install "saef[pydantic-ai]"`. Pydantic AI already writes one OpenTelemetry span per model request with the GenAI token attributes, so it needs no module of its own: wrap your span exporter in `SaefSpanExporter` (see OpenTelemetry below) and pass its tracer provider to `Agent.instrument_all`, or to the `Instrumentation` capability of one agent. This example uses Pydantic AI's `FunctionModel` so it runs offline.

```python
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai import Agent, InstrumentationSettings
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage
from saef.integrations.otel import SaefSpanExporter

exporter = SaefSpanExporter(InMemorySpanExporter(), region="eu-west-1")  # in production: wrap OTLPSpanExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))
Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))


def reply(messages, info):  # stands in for a real model so the example runs offline
    usage = RequestUsage(input_tokens=1200, cache_read_tokens=800, output_tokens=300)
    return ModelResponse(parts=[TextPart("Hi there")], model_name="gpt-4o", usage=usage)


agent = Agent(FunctionModel(reply, model_name="gpt-4o"))
agent.run_sync("Hello")
t = exporter.totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
```

```text
1 400 800 300
2.985e-05 kg CO2e, 4.582e-05 high case
```

What is read: each model request span carries `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` and `gen_ai.usage.cache_read.input_tokens`. Pydantic AI counts cache reads and cache writes inside `input_tokens` on every provider, Anthropic and Bedrock included, and reasoning tokens inside `output_tokens` (`RequestUsage` in `pydantic_ai/usage.py`). Cache reads get the cache credit, and cache writes and reasoning count as ordinary input and output. The agent run span carries the run totals under `gen_ai.aggregated_usage.*`, which the exporter does not read, so no call is counted twice. Keep `use_aggregated_usage_attribute_names` at its default for that reason.

OpenAI Agents SDK, installed with `pip install "saef[openai-agents]"`. `SaefTraceProcessor` is a trace processor that records one estimate per generation span (Chat Completions and LiteLLM models) and per response span (Responses API models). Before you register it, know what the SDK already does: its default trace processor uploads every trace to OpenAI's Traces dashboard whenever it finds an OpenAI API key, for example `OPENAI_API_KEY`, with or without saef. `add_trace_processor(processor)` adds saef next to that processor and leaves the upload as it was. `set_trace_processors([processor])` makes saef the only processor, which stops the upload and also removes any other processor you registered. The example uses `set_trace_processors`, so it uploads nothing, and it answers through a mock HTTP transport so it runs offline.

```python
import httpx
from agents import Agent, OpenAIResponsesModel, Runner, set_trace_processors
from openai import AsyncOpenAI
from saef.integrations.openai_agents import SaefTraceProcessor

processor = SaefTraceProcessor(region="eu-west-1")
set_trace_processors([processor])  # replaces the default exporter, use add_trace_processor to keep it


def api(request):  # stands in for the OpenAI API so the example runs offline
    return httpx.Response(200, json={
        "id": "resp_1", "object": "response", "created_at": 0, "status": "completed", "model": "gpt-4o-2024-08-06",
        "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hi there", "annotations": []}]}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 1200, "output_tokens": 300, "total_tokens": 1500,
                  "input_tokens_details": {"cached_tokens": 800}, "output_tokens_details": {"reasoning_tokens": 0}},
    })


client = AsyncOpenAI(api_key="sk-offline", http_client=httpx.AsyncClient(transport=httpx.MockTransport(api)))
agent = Agent(name="Assistant", model=OpenAIResponsesModel("gpt-4o", client))
Runner.run_sync(agent, "Hello")
t = processor.totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
```

```text
1 400 800 300
2.985e-05 kg CO2e, 4.582e-05 high case
```

What is read: `input_tokens`, `output_tokens` and `input_tokens_details.cached_tokens` from the span's usage. The SDK copies the Responses API usage as it comes and maps Chat Completions `prompt_tokens` and `completion_tokens` to the same names (`agents/models/openai_responses.py`, `agents/models/openai_chatcompletions.py`), so `input_tokens` includes the cached tokens, which get the cache credit, and `output_tokens` includes reasoning tokens. For Responses API models the model is the served model id, for example `gpt-4o-2024-08-06`, and for Chat Completions and LiteLLM models it is the configured model name. The SDK attaches the response to its span only while `trace_include_sensitive_data` is on (the default), so with it off, Responses API calls have no model, are not estimated, and are counted in `totals()["skipped_calls"]`. Chat Completions and LiteLLM models keep the model on their span either way. `RunHooks.on_llm_end` is no way around this: it receives the `ModelResponse` without a model name, and the agent it receives does not show a model set with `RunConfig(model=...)`. Nothing is counted while tracing is disabled. Each model call has its own span, so calls that ask for a tool, hand off to another agent, run inside a nested agent or stream are each counted once. If you run agents through `LitellmModel` and also register the LiteLLM callback above, use only one of the two so no call is counted twice.

DSPy, installed with `pip install "saef[dspy]"`. `SaefUsageTracker` is a DSPy usage tracker. DSPy adds one usage entry to it per LM call, with any retried attempts that reported usage merged into that entry, and it records one estimate per entry. Each entry is weighted as one request (`requests=1`). An entry that sums several requests (a retried attempt, or a direct `lm(prompt, n=3)` call, which DSPy sends as three requests) therefore gets a higher cached-input weight than separate requests would: 6% to 28% more CO2e for that entry in our checks when it has cached input, no change without. `dspy.Predict` with `n` adds one entry per request and is not affected. Set it for a block with `dspy.context(usage_tracker=tracker)`, or for the whole process with `dspy.configure(usage_tracker=tracker)`. Each call is counted once with either, with `track_usage=True` as well, inside a nested `dspy.track_usage()` block (whose usage DSPy rolls up into the tracker), and in `dspy.Parallel` worker threads, which share the tracker. Calls answered from DSPy's cache add no usage and are not counted. An error while estimating is logged and never fails the LM call. This example gives `dspy.BaseLM` an offline engine. With a real model you use `dspy.LM("openai/gpt-4o")`.

```python
import dspy
from dspy.lm15 import Message, Response, TextPart, Usage
from saef.integrations.dspy import SaefUsageTracker


class OfflineEngine:  # stands in for the provider so the example runs offline
    def complete(self, request):
        usage = Usage(input_tokens=1200, cache_read_tokens=800, output_tokens=300)
        return Response(id=None, model="gpt-4o", message=Message.assistant([TextPart("<answer>Hi there</answer>")]),
                        finish_reason="stop", usage=usage)


lm = dspy.BaseLM("openai/gpt-4o", engine=OfflineEngine(), cache=False)  # with a real model: dspy.LM("openai/gpt-4o")
tracker = SaefUsageTracker(region="eu-west-1")
with dspy.context(lm=lm, usage_tracker=tracker):
    print(dspy.Predict("question -> answer")(question="Hello").answer)
t = tracker.totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
```

```text
Hi there
1 400 800 300
2.985e-05 kg CO2e, 4.582e-05 high case
```

What is read: DSPy reports usage in the OpenAI shape, `prompt_tokens`, `completion_tokens` and `prompt_tokens_details.cached_tokens`. From DSPy 3.5, `prompt_tokens` includes cache reads and cache writes and `completion_tokens` includes reasoning, on every provider (`usage_dict` in `dspy/clients/call_result.py`). The model is the LM's model string, for example `openai/gpt-4o`. DSPy sends some models through LiteLLM, so if you also register the LiteLLM callback above, use only one of the two.

CrewAI, installed with `pip install "saef[crewai]"`. `SaefEventListener` listens on CrewAI's event bus and records one estimate per `LLMCallCompletedEvent`, which carries the model and usage of one LLM call. Creating the listener registers it. CrewAI runs event handlers in a thread pool, so call `crewai_event_bus.flush()` before reading the totals. This example points CrewAI's native OpenAI provider at a small server on localhost through the public `base_url` argument, so it runs offline. Set `CREWAI_DISABLE_TELEMETRY=true` as well, otherwise CrewAI tries to send its own anonymous telemetry.

```python
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from crewai import LLM, Agent, Crew, Task
from crewai.events import crewai_event_bus
from saef.integrations.crewai import SaefEventListener

listener = SaefEventListener(region="eu-west-1")


class FakeOpenAI(BaseHTTPRequestHandler):  # stands in for the OpenAI API on localhost so the example runs offline
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({
            "id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": "gpt-4o-2024-08-06",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "Thought: done\nFinal Answer: Hi there"}}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500,
                      "prompt_tokens_details": {"cached_tokens": 800}},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


server = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
threading.Thread(target=server.serve_forever, daemon=True).start()

llm = LLM(model="gpt-4o", base_url=f"http://127.0.0.1:{server.server_port}/v1", api_key="sk-offline")
agent = Agent(role="Greeter", goal="Greet the user", backstory="Friendly", llm=llm)
crew = Crew(agents=[agent], tasks=[Task(description="Say hello", expected_output="A greeting", agent=agent)])
print(crew.kickoff().raw)
crewai_event_bus.flush()
t = listener.totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
```

```text
Hi there
1 400 800 300
2.985e-05 kg CO2e, 4.582e-05 high case
```

What is read: the event's `model` and `usage`, normalized with `UsageMetrics.from_provider_dict` (`crewai/types/usage_metrics.py`), the function CrewAI uses for its own token totals. It puts cache reads and cache writes inside `prompt_tokens` on every provider, adding them back for Anthropic and Bedrock, which report them beside the input count. `completion_tokens` includes reasoning, Gemini thinking included. `cached_prompt_tokens` (cache reads) get the cache credit. CrewAI's own OpenTelemetry span handler reads only `prompt_tokens` or `input_tokens` (`crewai/telemetry/tracing/handlers.py`), so its spans for Gemini and Bedrock calls carry no input count, which is why saef reads the event instead. When CrewAI runs a tool itself inside `LLM.call`, which it does when it is given `available_functions` (agent reasoning does this), it emits that call's completed event without usage, so that call is not counted, although CrewAI's own `usage_metrics` count it. Tool-call events without usage and streaming chunk events are not counted. If CrewAI sends a model through LiteLLM and you also register the LiteLLM callback above, use only one of the two.

smolagents (Hugging Face), installed with `pip install "saef[smolagents]"`. `SaefStepCallback` is a step callback. smolagents stores one model call's usage on each action step and each planning step, and a run's own totals are the sum over those steps, so one record per step is one record per model call. Register it under `MemoryStep` and it covers both kinds of step, because smolagents walks the step class's MRO when it looks callbacks up; a plain list, `step_callbacks=[callback]`, registers it for action steps only, and planning calls would be missed. A managed agent is a separate agent with its own `step_callbacks`, so pass the same callback to each agent you want counted. An error while estimating is logged and never ends the run. This example answers through a mock HTTP transport, so it runs offline.

```python
import json

import httpx
from openai import OpenAI
from saef.integrations.smolagents import SaefStepCallback
from smolagents import OpenAIModel, ToolCallingAgent
from smolagents.memory import MemoryStep

callback = SaefStepCallback(region="eu-west-1")


def api(request):  # stands in for the OpenAI API so the example runs offline
    return httpx.Response(200, json={
        "id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": "gpt-4o-2024-08-06",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "call_1", "type": "function",
                            "function": {"name": "final_answer", "arguments": json.dumps({"answer": "Hi there"})}}]}}],
        "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500,
                  "prompt_tokens_details": {"cached_tokens": 800}},
    })


client = OpenAI(api_key="sk-offline", http_client=httpx.Client(transport=httpx.MockTransport(api)))
agent = ToolCallingAgent(tools=[], model=OpenAIModel("gpt-4o", client=client),
                         step_callbacks={MemoryStep: callback}, verbosity_level=-1)
print(agent.run("Say hello"))
t = callback.totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
```

```text
Hi there
1 400 800 300
2.985e-05 kg CO2e, 4.582e-05 high case
```

What is read: the provider's own response first, then smolagents' token counts. smolagents' `TokenUsage` holds only `input_tokens` and `output_tokens`, with no cache count (`smolagents/monitoring.py`), and each model keeps the provider's semantics: `OpenAIModel`, `LiteLLMModel` and `InferenceClientModel` put `usage.prompt_tokens` there, which includes cache reads, while `AmazonBedrockModel` puts `usage["inputTokens"]` there, which excludes both cache reads and cache writes (`smolagents/models.py`). Taken on its own that count would over-charge the first and under-charge the second, so a step whose `model_output_message` carries the raw provider response, which is every API model that is not streamed, is read with the same reader saef uses for a bare API response: cache reads get the cache credit, Bedrock cache writes are added back to the input, and the model is the served model id, for example `gpt-4o-2024-08-06`. The step's `TokenUsage` is the fallback for local models (`TransformersModel`, `VLLMModel`, `MLXModel`) and for streamed calls, where smolagents builds the message itself and keeps no raw response; those get no cache credit, and the model name is the agent's `model_id`. Task steps, final answer steps and an action step whose model call failed are not counted. A planning step, or an action step with a model output, whose call reported no tokens (a model that sets no `token_usage`, a stream without a usage chunk), and a step with usage and no model name anywhere, are counted in `totals()["skipped_calls"]`. If you run smolagents through `LiteLLMModel` and also register the LiteLLM callback above, use only one of the two so no call is counted twice.

AutoGen (Microsoft), installed with `pip install "saef[autogen]"`. `SaefLogHandler` is a logging handler for AutoGen's structured event logger. Every model client AutoGen ships logs one `LLMCallEvent` there per call to the provider, so attaching the handler counts every client, agent and team without wrapping anything, and a call answered by `ChatCompletionCache` logs no event and is not counted. This example answers through a mock HTTP transport, so it runs offline.

```python
import asyncio
import logging

import httpx
from autogen_agentchat.agents import AssistantAgent
from autogen_core import EVENT_LOGGER_NAME
from autogen_ext.models.openai import OpenAIChatCompletionClient
from saef.integrations.autogen import SaefLogHandler

handler = SaefLogHandler(region="eu-west-1")
events = logging.getLogger(EVENT_LOGGER_NAME)
events.addHandler(handler)
events.setLevel(logging.INFO)


def api(request):  # stands in for the OpenAI API so the example runs offline
    return httpx.Response(200, json={
        "id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": "gpt-4o-2024-08-06",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi there"}}],
        "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500,
                  "prompt_tokens_details": {"cached_tokens": 800}},
    })


client = OpenAIChatCompletionClient(model="gpt-4o", api_key="sk-offline",
                                   http_client=httpx.AsyncClient(transport=httpx.MockTransport(api)))
agent = AssistantAgent("assistant", model_client=client)
print(asyncio.run(agent.run(task="Say hello")).messages[-1].content)
t = handler.totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
```

```text
Hi there
1 400 800 300
2.985e-05 kg CO2e, 4.582e-05 high case
```

What is read: the provider's own response, which the event carries whole. AutoGen's `RequestUsage` holds only `prompt_tokens` and `completion_tokens` (`autogen_core/models/_types.py`) and no client reads a cache field into it, so on its own it would over-charge OpenAI and Azure, whose `prompt_tokens` includes cache reads, and lose Anthropic's cache reads entirely, because its `input_tokens` excludes them (`_openai_client.py`, `_anthropic_client.py` in `autogen_ext/models/`). A non-streamed call logs `response=result.model_dump()`, the provider object itself, so saef reads it with the same reader it uses for a bare API response: cache reads get the cache credit, Anthropic and Bedrock cache writes are added back to the input, and the model is the served model id. The event's own counts are the fallback for a client whose response has no usage block, such as Ollama. A streamed call logs an `LLMStreamEndEvent` whose response is AutoGen's own `CreateResult`, which has no model field, and the event does not carry the model either, so streamed calls are counted in `totals()["skipped_calls"]` rather than guessed; `AssistantAgent` streams only with `model_client_stream=True`. Each event is one call to the provider, so an event with no tokens, which is what an OpenAI stream reports unless `include_usage` is set, is counted in `skipped_calls` too. AutoGen's own OpenTelemetry spans (`create_agent`, `invoke_agent`, `execute_tool`) carry no token counts, so `SaefSpanExporter` neither helps nor double counts here; if you would rather instrument the provider SDK, an instrumentation that writes GenAI or OpenInference LLM spans works with the exporter, and AutoGen adds no competing usage-bearing parent span. An error while estimating is logged and never fails the model call.

Strands Agents (AWS), installed with `pip install "saef[strands]"`. `SaefHooks` is a Strands hook provider. Strands fires one `AfterModelCallEvent` per call to the model, a retried attempt included, because that attempt was billed too, so one record per event is one record per call. Pass it in `Agent(hooks=[...])`, or register `hooks.record` on an agent you already built with `agent.add_hook(hooks.record, AfterModelCallEvent)`. In a `Swarm` or a `Graph`, pass it to each `Agent`: Strands fires model call events on the agents, so given to the orchestrator it counts nothing, and logs a warning saying so. Use this or the OpenTelemetry exporter below, not both, or every call is counted twice. This example gives Strands an offline model, which is all a model provider has to be: a `Model` that yields the stream events the event loop reads.

```python
from saef.integrations.strands import SaefHooks
from strands import Agent
from strands.models.model import Model

hooks = SaefHooks(region="eu-west-1")


class OfflineModel(Model):  # stands in for a provider so the example runs offline
    config = {"model_id": "gpt-4o"}

    def update_config(self, **model_config):
        self.config.update(model_config)

    def get_config(self):
        return self.config

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise NotImplementedError

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockDelta": {"delta": {"text": "Hi there"}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 1200, "outputTokens": 300, "totalTokens": 1500,
                                      "cacheReadInputTokens": 800},
                            "metrics": {"latencyMs": 1}}}


agent = Agent(model=OfflineModel(), hooks=[hooks], callback_handler=None)
print(str(agent("Say hello")).strip())
t = hooks.totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
```

```text
Hi there
1 400 800 300
2.985e-05 kg CO2e, 4.582e-05 high case
```

What is read: the `Usage` that Strands attaches to the assistant message it hands the hook. Strands passes each provider's counts through unchanged, so whether `inputTokens` already holds the cache counts differs by provider, and the totals say which: `inputTokens + outputTokens == totalTokens` means they are already inside it, as for OpenAI, Gemini, LiteLLM and llama.cpp, otherwise they are added to it, as for Bedrock and Anthropic, which report them beside the input count. That is Strands' own rule, the one it applies before writing its span attributes (`_total_prompt_tokens` in `strands/telemetry/metrics.py`, and the `Usage` docstring in `strands/types/event_loop.py`), and `saef.integrations.strands.total_prompt_tokens` is tested against it. Cache reads then get the cache credit, cache writes count as ordinary uncached input, and reasoning is inside `outputTokens`. The model is the model's own `model_id`, so a model without one, such as a SageMaker endpoint, is counted in `totals()["skipped_calls"]`. A failed call and a call that a `BeforeModelCallEvent` hook cancelled are not counted; a call whose stream reported no usage is counted in `totals()["skipped_calls"]`. `Agent.structured_output()`, conversation compression and `Model.summarize()` do not fire the event, so their calls are not counted at all; and under a `ModelRouter`, `agent.model` names the first candidate rather than the model that ran, which is a known limitation of Strands' own routing. Strands' OpenTelemetry spans are an alternative: its `chat` span carries the cache-inclusive input count under the GenAI names, so `SaefSpanExporter` reads it correctly, and the exporter now skips the `invoke_agent`, `invoke_swarm`, `invoke_graph` and `bidi_session` spans, whose usage is the Agent's running total across every invocation of that Agent object and would otherwise be counted as extra calls.

Google ADK, installed with `pip install "saef[google-adk]"`. `SaefPlugin` is an ADK plugin, which is application-wide, so one instance records every model call of every agent in the tree; an `LlmAgent(after_model_callback=...)` would have to be repeated on each agent. This example gives ADK an offline model, so it runs with no credentials and no network.

```python
import asyncio

from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import App
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from saef.integrations.google_adk import SaefPlugin

plugin = SaefPlugin(region="eu-west-1")


class OfflineLlm(BaseLlm):  # stands in for Gemini so the example runs offline
    model: str = "gemini-2.5-flash"

    async def generate_content_async(self, llm_request, stream=False):
        yield LlmResponse(
            content=types.ModelContent(parts=[types.Part.from_text(text="Hi there")]),
            model_version="gemini-2.5-flash",
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=1200, cached_content_token_count=800,
                candidates_token_count=300, total_token_count=1500),
        )


app = App(name="greeter", root_agent=LlmAgent(name="assistant", model=OfflineLlm()), plugins=[plugin])
runner = Runner(app=app, session_service=InMemorySessionService())


async def main():
    session = await runner.session_service.create_session(app_name="greeter", user_id="u1")
    message = types.Content(role="user", parts=[types.Part.from_text(text="Say hello")])
    async for event in runner.run_async(user_id="u1", session_id=session.id, new_message=message):
        if event.content and event.content.parts:
            print(event.content.parts[0].text)


asyncio.run(main())
t = plugin.totals()
print(t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"])
print(f"{t['kg_co2e']:.3e} kg CO2e, {t['kg_co2e_high_case']:.3e} high case")
```

```text
Hi there
1 400 800 300
8.824e-06 kg CO2e, 1.381e-05 high case
```

What is read: the `usage_metadata` on the `LlmResponse` ADK hands `after_model_callback`, read as ADK's own telemetry reads it (`TokenUsage.from_usage_metadata` in `google/adk/telemetry/_token_usage.py`). ADK normalizes every backend into the Gemini usage shape, Anthropic's separate cache counts folded into the prompt count and its thinking moved out of the output count (`_prompt_token_count` in `google/adk/models/anthropic_llm.py`), so one reading covers Gemini, Anthropic, LiteLLM and OpenAI, with one exception below. Input is `prompt_token_count` plus `tool_use_prompt_token_count`, the tokens of server-side tool results that Gemini reports outside the prompt count; output is `candidates_token_count` plus `thoughts_token_count`, except from ADK's OpenAI and LiteLLM backends, which put OpenAI's `completion_tokens`, reasoning included, in `candidates_token_count` and the reasoning count again in `thoughts_token_count` (`google/adk/integrations/openai/_openai_llm.py` says so); `total_token_count` tells the two shapes apart, and where it equals input plus candidates the reasoning is not added a second time; and `cached_content_token_count` is a breakdown of the prompt count, so it gets the cache credit and is not added on top. Cache writes are inside the prompt count too and count as ordinary uncached input. The model is the response's `model_version`, or the model the request named when the backend sets none, as ADK's OpenAI chat backend does. Each model call is counted once. A streamed fragment (`partial`) is never counted, and since a call can hand over more than one complete response, each with the call's usage so far (ADK's LiteLLM backend splits text and tool calls into two, and with `ADK_DISABLE_PROGRESSIVE_SSE_STREAMING` a Gemini stream gives one per text run and function call), only the first complete response with usage is counted. A call that ends with no usage at all, and a response with no `model_version`, are counted in `totals()["skipped_calls"]`, the former when the run ends. On a live (bidi) connection every response that carries usage is counted. A call answered by a `before_model_callback` never reaches the plugin and is not counted. An error while estimating is logged, which matters here because ADK re-raises a plugin error as a `RuntimeError` and would otherwise fail the model call. `SaefSpanExporter` is an alternative: ADK's `generate_content {model}` span carries the same counts under the GenAI names, except that for its OpenAI and LiteLLM backends ADK's own output count includes the reasoning tokens twice, so prefer the plugin for reasoning models there; and under ADK's default telemetry schema it is the only span per call that carries usage, the `invoke_agent` and `invoke_workflow` totals going to metrics rather than span attributes. Do not combine the two. `ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN=1` makes ADK write each call's usage on a `call_llm` span as well, and on that span alone when a `before_model_callback` answered without calling the model; the exporter skips `call_llm` spans, so each call is still counted once.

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
saef.co2e_g 2.985e-02
saef.co2e_g_high 4.582e-02
saef.energy_kwh 8.398e-05
saef.water_l 1.249e-04
saef.region eu-west-1
saef.model_class B
saef.version 3.8.3
saef.estimated True
```

What is read: `gen_ai.response.model`, then `gen_ai.request.model`; `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens`, or the older `gen_ai.usage.prompt_tokens` and `gen_ai.usage.completion_tokens` that older instrumentation versions write; `gen_ai.usage.cache_read.input_tokens` (or the underscore form `gen_ai.usage.cache_read_input_tokens`). The conventions count cached tokens inside the input total, so cache reads are subtracted from it to get the cache credit. OpenLIT's Anthropic instrumentation passes Anthropic's own input count through, which excludes the cache, so for those spans cache reads are added instead, and cache writes (`gen_ai.usage.cache_creation.input_tokens` or `cache_write`) count as ordinary input. Pass `input_includes_cache=` a function of the span to override the rule. A span's own `cloud.region` is used when SAEF knows it, with the cloud taken from `gen_ai.provider.name` (for example `aws.bedrock`). The resource's `cloud.region` is not used, because it says where your service runs, not where the model runs.

Arize Phoenix and OpenInference, installed with `pip install "saef[otel]" arize-phoenix-otel openinference-instrumentation-openai`. The same exporter reads spans written with the OpenInference conventions, so the estimate shows up per trace in Phoenix. Wrap the OTLP exporter that Phoenix uses and register it yourself:

```python
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from openinference.instrumentation.openai import OpenAIInstrumentor
from saef.integrations.otel import SaefSpanExporter

provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(SaefSpanExporter(OTLPSpanExporter("http://localhost:6006/v1/traces"), region="eu-west-1")))
OpenAIInstrumentor().instrument(tracer_provider=provider)
```

Only spans with `openinference.span.kind` set to `LLM` are estimated, from `llm.response.model_name`, `llm.model_name` or `llm.request.model_name`, `llm.token_count.prompt`, `llm.token_count.completion` and `llm.token_count.prompt_details.cache_read` (`cache_write` is added as ordinary input only when the prompt count excludes the cache). The OpenInference spec counts cache tokens inside `llm.token_count.prompt`, so cache reads are subtracted from it, as for the GenAI names. `llm.provider` (for example `aws`) selects the cloud for a span's `cloud.region`. When a span has both conventions the GenAI attributes are used. EMBEDDING, CHAIN, TOOL and other span kinds pass through unchanged. The `saef.*` attributes are estimates, never measurements.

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

The names sit in a vendor namespace because OpenTelemetry has no energy or carbon attribute for GenAI yet. If one is adopted, `saef.energy_kwh` and `saef.co2e_g` map to it with a unit conversion (energy in joules is kWh times 3.6e6). Spans that already carry `saef.co2e_g` are not estimated again. Spans that only repeat the usage of the model calls below them are skipped: Strands Agents' `invoke_agent`, `invoke_swarm`, `invoke_graph` and `bidi_session` spans, and the `call_llm` span of Google ADK's legacy telemetry schema (`saef.integrations.otel.AGGREGATING_SPANS`). If any other instrumentation puts usage on both a parent and a child span, both are counted.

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
saef_co2e_g 2.985e-02 0af7651916cd43dd8448eb211c80319c NUMERIC
saef_co2e_g_high 4.582e-02 0af7651916cd43dd8448eb211c80319c NUMERIC
saef_energy_kwh 8.398e-05 0af7651916cd43dd8448eb211c80319c NUMERIC
saef_water_l 1.249e-04 0af7651916cd43dd8448eb211c80319c NUMERIC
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
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_co2e_g', 'value': '0.029854360788232524'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_co2e_g_high', 'value': '0.04582093691113875'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_energy_kwh', 'value': '8.398347404541207e-05'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_water_l', 'value': '0.00012489037966570594'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_region', 'value': 'eu-west-1'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_model_class', 'value': 'B'}
PUT request/8f1c2a5e-0000-4000-8000-000000000000/property {'key': 'saef_version', 'value': '3.8.3'}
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
B 2.294e-05 3.337e-05 0.0816
```

Every figure is an estimate. Models the dataset treats as out of scope, such as music generation, and calls whose usage does not fit the model type, are skipped and counted in `totals()["skipped_calls"]`.

Example notebooks: [`examples/quickstart.ipynb`](examples/quickstart.ipynb), and a runnable copy on Kaggle, [Estimate the carbon footprint of your LLM API calls](https://www.kaggle.com/code/guillermollopis/estimate-the-carbon-footprint-of-your-llm-api-call).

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

## Files

| File | Rows | What it contains |
|---|---|---|
| `cloud_region_factors.csv` | 143 | Class A, B and C factors for each AWS, Azure and Google Cloud region, resolved to a grid, with the confidence of the region mapping |
| `grid_intensity_all.csv` | 241 | Grid carbon intensity (kg CO2e per kWh) for 210 countries and economies, 27 US eGRID subregions, EU-27, the world average and two subnational rows (Quebec and Alberta), with the class factors at each grid |
| `factors_v3_lifecycle.csv` | 108 | Class factors by class, GPU (H100 central, B200 sensitivity) and printed region, with the energy and the four terms |
| `model_factors.csv` | 32 | Factors for the 18 measured open-weight models on H100 and B200, from the ML.ENERGY Leaderboard v3 |
| `model_class_mapping.csv` | 810 | Identifier patterns, including AWS Bedrock, Azure and Vertex AI spellings, mapped to a model type (`model_type`, default `text`) and its class, plus the class C default for unmapped names |
| `modality_factors.csv` | 101 | GPU, server and facility energy, lifecycle terms, and CO2e and water at reference regions per functional unit of the non-text model types, with low, central and high |
| `modality_sources.csv` | 35 | Sources of `modality_factors.csv`, with licence and role |
| `region_water_factors.csv` | 18 | On-site and off-site water factors under both hydropower conventions, with AWARE 2.0 scarcity weighting |
| `region_grid_crosswalk.csv` | 18 | Printed region ids mapped to grids |
| `token_basis_constants.csv` | 9 | Weights that convert billed tokens to effective tokens, with the cached-input rule constants |
| `cache_weight_by_workload.csv` | 6 | Cached-input weight by workload (chat, document-heavy, inline completion, agentic, the unstated default and the benchmark runs) |
| `term_constants.csv` | 3 | Class energy and lifecycle constants (H100) read by `scripts/build_modality_factors.py`; not bundled in the package |
| `reserved_capacity_factors.csv` | 3 | Factors per accelerator-hour for provisioned capacity |
| `src/saef/` | n/a | The Python package: a standard-library calculator over these files |

Three model classes are used: A (small, about 8B to 30B), B (standard, about 70B) and C (frontier). Every closed commercial model is class-only, assigned by the provider's pricing tier, and must be disclosed as an assumption.

## Method

An estimate has four terms. Electricity, embodied hardware and data-centre construction are charged on effective tokens. Amortised training is charged on billed tokens.

```
kg CO2e = T_eff / 1e6 x inference footprint  +  T_billed / 1e6 x training term
T_eff   = (T_out + 0.30 x T_in_uncached + W_cache x T_in_cached) / 1.339
W_cache = 0.30 x max(0.10, O / (512 + O)),  O = output tokens per request
```

From v3.8.0 the cached-input weight depends on the workload. A cache hit skips prefill, but each decode step still reads the cached blocks, so the weight grows with the output length of the request. Pass `use_case` (`chat`, `document`, `inline` or `agentic`), or `requests` with the output count, or `output_tokens_per_request`. With none of them the agentic weight applies (O = 400, W_cache 0.1316), which is the conservative choice. The weight is derived, pending a direct test (paper 2 extension H3). The provider cache-read price ratio, 0.10, is its lower bound. `cache_weight_by_workload.csv` lists every value. The integrations pass `requests=1` for a single model call (a LiteLLM, LangChain, LlamaIndex or Haystack call, a CrewAI, DSPy, OpenAI Agents SDK, smolagents, AutoGen, Strands Agents or Google ADK model call, an OpenTelemetry chat or completion span, a response object, a Helicone request, a Langfuse generation), so cached input is weighted with that call's own output count. Records that can sum several calls (a Langfuse trace or current span, an OpenTelemetry `invoke_agent` or other non-call span, or counts passed to `Tracker.record`) keep the agentic default unless you pass `requests=`.

Never multiply a billed token count by an inference footprint. At the default mix that overstates the result by about 3.1 times. Where only a billed total is known, use the default-mix factor per billed token, which already carries the conversion (0.302465 effective tokens per billed token at an 85% input share with no cache credit).

- An unmapped identifier is assigned class C and flagged. Embeddings, reranking, moderation, images, transcription, speech, voice and video have their own model types, see below. Audio chat, music, OCR and fine-tuning jobs are out of scope.
- Non-text and out-of-scope rows win over any text-model row that also matches, so a name like `gpt-4o-mini-transcribe` never receives a text class. Bedrock camelCase names such as `TitanEmbeddingV2-Text` are split at case boundaries before matching.
- Token basis. Cache-write tokens (Anthropic `cache_creation_input_tokens`, Bedrock `cacheWriteInputTokens`) count as uncached input, weight W_in. Reasoning and thinking tokens count as output. OpenAI, Anthropic and Bedrock already include them in billed output, so add nothing. Gemini reports `thoughtsTokenCount` separately from `candidatesTokenCount`, so add it to output. Gemini counts cached content inside `promptTokenCount` (`cachedContentTokenCount` is that part) and reports `toolUsePromptTokenCount` outside it, so add the tool-use prompt tokens to uncached input. Bedrock `inputTokens` excludes both cache reads and cache writes.
- Unknown or global regions use the global-average grid. Water has no fallback, and covers 18 regions only.
- Each result carries a conservative high case. A development line is reported separately and never added to a total.
- Six significant figures are arithmetic, not evidence. The inputs support about two. Report the central value with the high case.

The numbers are estimates, not measurements.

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

## Citation

```bibtex
@misc{llopis2026somafactors,
  author       = {Llopis-Garcia, Guillermo},
  title        = {{SOMA AI Emission Factors (SAEF)}},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v3.8.3},
  doi          = {10.5281/zenodo.20443585},
  url          = {https://doi.org/10.5281/zenodo.20443585}
}

@article{llopis2026accounting,
  author        = {Llopis-Garcia, Guillermo},
  title         = {Accounting for purchased artificial intelligence inference in corporate greenhouse gas inventories: A token-based method},
  journal       = {Sustainable Production and Consumption},
  volume        = {70},
  pages         = {320--347},
  year          = {2026},
  publisher     = {Elsevier},
  doi           = {10.1016/j.spc.2026.11.003},
  url           = {https://doi.org/10.1016/j.spc.2026.11.003},
  eprint        = {2606.10660},
  archivePrefix = {arXiv}
}
```

Pin a dataset in an inventory by the version DOI. The concept DOI always resolves to the latest version.

## Links

- Kaggle notebook: https://www.kaggle.com/code/guillermollopis/estimate-the-carbon-footprint-of-your-llm-api-call
- Hugging Face Space, try the estimator in the browser: https://huggingface.co/spaces/soma-ai/saef-ai-footprint-estimator

- Zenodo (concept DOI, always latest version): https://doi.org/10.5281/zenodo.20443585
- Zenodo v3.2.0 record: https://zenodo.org/records/24460344
- Zenodo v3.0.0 record: https://zenodo.org/records/23371447
- Website: https://somaai.earth/ai-footprint/factors
- Paper (Sustainable Production and Consumption, 2026): https://doi.org/10.1016/j.spc.2026.11.003
- Paper preprint (free, arXiv): https://arxiv.org/abs/2606.10660
- Methodology: https://somaai.earth/ai-footprint/methodology
- Developer docs / API: https://somaai.earth/ai-footprint/data
- Free AI carbon footprint calculator for organisations: https://somaai.earth/ai-footprint/calculator
- How to calculate a company's AI carbon footprint (Scope 3 method): https://somaai.earth/ai-footprint/guides/ai-usage-csrd-scope-3
- Why published AI footprint figures differ: https://somaai.earth/ai-footprint/guides/why-ai-footprint-estimates-differ
- AI carbon footprint tools compared: https://somaai.earth/ai-footprint/guides/ai-carbon-footprint-tools-compared
- AI environmental impact statistics, with sources: https://somaai.earth/ai-footprint/answers/ai-environmental-impact-statistics
- Guía en español: https://somaai.earth/ai-footprint/guias/huella-de-carbono-ia-empresa
- How-to: calculate your company's AI carbon footprint, step by step: https://somaai.earth/ai-footprint/how-to/calculate-company-ai-carbon-footprint
- How-to: formula to estimate CO2e from LLM token usage: https://somaai.earth/ai-footprint/how-to/llm-token-co2e-formula
- How-to: track emissions from AI API calls (Python and JS examples using this dataset): https://somaai.earth/ai-footprint/how-to/track-ai-api-emissions
- AI carbon footprint by country and cloud region (209 countries ranked): https://somaai.earth/ai-footprint/answers/ai-carbon-footprint-by-country
- AI water footprint by cloud region: https://somaai.earth/ai-footprint/answers/ai-water-footprint-by-region
- Policy note, why AI providers should disclose where prompts run: https://somaai.earth/ai-footprint/answers/why-ai-providers-should-disclose-where-prompts-run
- Contact: guillermollopis@somaai.earth

## License

The data (v3.3.0 onward) is licensed under the SOMA AI Emission Factors Data Licence 1.0 (Non-Commercial), see [LICENSE](LICENSE). The code in `src/` and `js/` is licensed under PolyForm Noncommercial 1.0.0, see [LICENSE-CODE](LICENSE-CODE). Free for personal use, academic and non-profit research, journalism, charities and government. Any use by a company or freelancer, including internal ESG/CSRD reporting, needs a commercial licence: https://somaai.earth/licensing (guillermollopis@somaai.earth). Versions up to v3.2.0 stay under CC BY 4.0 (data) and MIT (code). Each later data release also becomes CC BY 4.0 six months after its Zenodo publication (v3.3.0 on 2027-05-24), see [OPEN-RELEASE.md](OPEN-RELEASE.md), so open-source projects can always ship a recent version. Attribution: Llopis-Garcia, G. (2026), SOMA AI Emission Factors (SAEF), https://doi.org/10.5281/zenodo.20443585.
