# Changelog

## Unreleased

- New `saef.integrations.strands.SaefHooks`, a Strands Agents hook provider that records one estimate per `AfterModelCallEvent`, which Strands fires once per call to the model, a retried attempt that reported usage included. Strands passes each provider's counts through unchanged, so whether `inputTokens` already holds the cache counts differs by provider, and saef applies Strands' own rule, `inputTokens + outputTokens == totalTokens` means the cache counts are inside `inputTokens`, otherwise they are added to it (`_total_prompt_tokens` in `strands/telemetry/metrics.py`); `saef.integrations.strands.total_prompt_tokens` is tested against that function. A model without a `model_id` goes to `skipped_calls`, and an error while estimating is logged instead of surfacing as a model error. `Agent.structured_output()`, conversation compression and `Model.summarize()` do not fire the event, so their calls are not counted.
- `saef.integrations.otel.SaefSpanExporter` no longer counts a container span that repeats the usage of the model calls below it. The first entries in the new `saef.integrations.otel.AGGREGATING_SPANS` are Strands Agents' `invoke_agent`, `invoke_swarm`, `invoke_graph` and `bidi_session` spans, whose usage is the Agent's running total across every invocation of that Agent object, so a second call to the same agent used to be counted as a 3rd and 4th call. Strands' per-call `chat` span is read as before, and its input count is cache-inclusive for every provider, so no `input_includes_cache` exception is needed. New optional extra `strands`. Checked against `strands-agents` 1.69.0 with a real `Agent` and an offline model provider.
- New `saef.integrations.autogen.SaefLogHandler`, a logging handler for AutoGen's structured event logger (`autogen_core.EVENT_LOGGER_NAME`), which records one estimate per `LLMCallEvent`, the event every AutoGen model client logs once per call to the provider. A call answered by `ChatCompletionCache` logs no event and is not counted. AutoGen's `RequestUsage` has only `prompt_tokens` and `completion_tokens` and no client reads a cache field into it (`autogen_core/models/_types.py`, `autogen_ext/models/openai/_openai_client.py`, `autogen_ext/models/anthropic/_anthropic_client.py`), so the provider's own response, which a non-streamed call puts on the event whole as `result.model_dump()`, is read instead, with the event's counts as the fallback for a client whose response has no usage block, such as Ollama. A streamed call logs an `LLMStreamEndEvent` carrying AutoGen's own `CreateResult`, which has no model field, so streamed calls go to `skipped_calls` rather than being guessed. AutoGen's own OpenTelemetry spans carry no token counts, so the span exporter neither helps nor double counts. An error while estimating is logged and never fails the model call. New optional extra `autogen`. Checked against `autogen-core` and `autogen-agentchat` 0.7.5 with `autogen-ext[openai]` 0.7.5 and a real `AssistantAgent` on a mock HTTP transport.
- New `saef.integrations.smolagents.SaefStepCallback`, a smolagents step callback that records one estimate per model call. smolagents keeps one model call's usage on each action step and each planning step, and a run's own totals are the sum over those steps, so nothing aggregates them again; registered under `MemoryStep` the callback sees both kinds of step. smolagents' `TokenUsage` has no cache count and each model passes the provider's own number through (`usage.prompt_tokens`, which includes cache reads, for `OpenAIModel`, `LiteLLMModel` and `InferenceClientModel`; `usage["inputTokens"]`, which excludes cache reads and writes, for `AmazonBedrockModel`, `smolagents/models.py`), so the raw provider response on the step is read first, with `TokenUsage` as the fallback for local models and streamed calls, which get no cache credit. A step with usage but no model name is counted in `skipped_calls`, and an error while estimating is logged and never ends the run. New optional extra `smolagents`. Checked against `smolagents` 1.26.0 with a real `ToolCallingAgent` on a mock HTTP transport.
- Pydantic AI: no new module, because its model request spans already carry the GenAI token attributes that `SaefSpanExporter` reads. Pydantic AI counts cache reads and writes inside `input_tokens` and reasoning inside `output_tokens` on every provider (`RequestUsage` in `pydantic_ai/usage.py`), and puts run totals under `gen_ai.aggregated_usage.*`, which the exporter skips, so each model request is counted once. A test runs a real agent with `FunctionModel` through the exporter. New optional extra `pydantic-ai` (`pydantic-ai-slim` and `opentelemetry-sdk`). Checked against `pydantic-ai-slim` 2.78.0.
- New `saef.integrations.openai_agents.SaefTraceProcessor`, an OpenAI Agents SDK trace processor that records one estimate per generation span and response span, from the span's model, `input_tokens`, `output_tokens` and `input_tokens_details.cached_tokens`. Cached tokens are inside `input_tokens` and get the cache credit, and reasoning is inside `output_tokens`. Response spans carry the model only while `trace_include_sensitive_data` is on, so with it off Responses API calls are not estimated and are counted in `skipped_calls`. The SDK's default processor, which uploads traces to OpenAI when it finds an API key, stays active with `add_trace_processor` and is removed by `set_trace_processors`, and the README says so. New optional extra `openai-agents`. Checked against `openai-agents` 0.26.2 with the real Responses and Chat Completions models on a mock HTTP transport.
- New `saef.integrations.dspy.SaefUsageTracker`, a DSPy usage tracker that records one estimate per usage entry DSPy adds, which is one per LM call, retried attempts that reported usage included in it. Usage that a nested `dspy.track_usage()` block rolls up into the tracker is counted once, and `dspy.Parallel` shares the tracker with its worker threads instead of deep-copying it. DSPy's own cache hits add no usage and are not counted. An error while estimating is logged and never fails the LM call. DSPy 3.5 reports `prompt_tokens` with cache reads and writes inside and `completion_tokens` with reasoning inside (`dspy/clients/call_result.py`). New optional extra `dspy`. Checked against `dspy` 3.5.0.
- New `saef.integrations.crewai.SaefEventListener`, which records one estimate per CrewAI `LLMCallCompletedEvent`, with the usage normalized by CrewAI's own `UsageMetrics.from_provider_dict`, so Anthropic and Bedrock cache tokens are added back to the input count and Gemini thinking counts as output. New optional extra `crewai`, which needs `crewai>=1.15.46`, because older releases leave Anthropic or Bedrock cache tokens out of the input count. A call whose tool CrewAI runs inside `LLM.call` (with `available_functions`) has no usage on its event and is not counted. Checked against `crewai` 1.15.48 with a real crew on a mock HTTP transport. CrewAI's own OpenTelemetry spans are not used, because its span handler leaves the input count out for Gemini and Bedrock.
- `saef[mcp]` allows `mcp` 1.30 again (`mcp>=1.2,<2`). The 3.4.0 pin `<1.30` made `saef[mcp]` impossible to install next to `saef[openai-agents]` or `saef[crewai]`, which both need `mcp>=1.30`, and in an existing environment it downgraded `mcp` under them. The `import mcp` failure that led to the pin no longer reproduces: the MCP server tests pass on a fresh install of `mcp` 1.30.0, with each `mcp-types` release from 2.0.0 to 2.3.0 installed beside it, and after a downgrade from `mcp` 2.3.0.
## 3.13.0 (dataset SAEF v3.7.0, 2026-12-03, DOI 10.5281/zenodo.24785467)

- Mapping-only dataset release. `model_class_mapping.csv` grows from 288 to 299 rows. No factor, constant, grid row, cloud region or modality value changes, so every estimate for an identifier that already matched a row is identical to 3.12.0.
- New AWS Bedrock billing display names (Cost Explorer, CUR product names): `Cohere Embed 4 Model` (E-large, embedding_text and embedding_image), `Cohere Embed Model 3 - English` and `- Multilingual` (E-large, embedding_text), `GPT-OSS-Safeguard-120B` (class B) and `-20B` (class A) as text models, `Mistral7B` (A), `Mixtral8x7B` (A), `Mixtral8x22B` (B), `moonshotai.kimi-k*` (C), `Nova2.0Lite` (A), `Nova2.0Pro` (B), `Nova2.0Sonic` (RT-A, realtime_turn_based).
- `nova-multimodal-embeddings` is no longer out of scope: text and image inputs take E-large through `embedding_text` and `embedding_image`. FLAGGED: audio and video inputs (billed per second) still have no factor, disclose them as excluded with the spend involved.
- Behaviour change: `img-1p-p-ev3`, the ChatGPT usage export name for image generation, maps to `IMG-TOK-B` (`image_generation_token_billed`) and is no longer the flagged class C default. Other unmapped image style ids still fall to the default and are flagged.
- `saef.DATASET_VERSION` and `factorVersion` read 3.7.0.

## 3.12.0 (2026-12-03)

- `saef.integrations.otel.SaefSpanExporter` now also reads spans written with the OpenInference conventions (Arize Phoenix, `openinference-instrumentation-*`): spans with `openinference.span.kind` `LLM` are estimated from `llm.model_name` (or `llm.response.model_name`, `llm.request.model_name`), `llm.token_count.prompt`, `llm.token_count.completion` and `llm.token_count.prompt_details.cache_read`. GenAI attributes still win when both are present, and other span kinds are left unchanged.
- `estimate_from_response` and `usage_from_response` (and `estimateFromResponse`, `usageFromResponse` and `Tracker.addResponse` in the JavaScript package) read more providers. Google Gemini `GenerateContentResponse` and the REST and Vertex AI JSON: cached content is inside `promptTokenCount` and gets the cache credit, `thoughtsTokenCount` is added to output and `toolUsePromptTokenCount` to input, because `totalTokenCount` is prompt plus tool-use prompt plus thoughts plus candidates (https://aistudio.google.com/api-reference/generate-content, checked against `google-genai` 3.7.0). The model is read from `modelVersion`. AWS Bedrock Converse: `inputTokens` excludes cache reads and cache writes (https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html), so `cacheWriteInputTokens` is added to uncached input and `cacheReadInputTokens` gets the cache credit. Cohere v2 chat: read from `usage.tokens`, the tokens the model processed, with `usage.billed_units` as the fallback (https://docs.cohere.com/reference/chat). Cohere `cached_tokens` gets no cache credit, because the docs do not say which count it is part of. Bedrock and Cohere responses carry no model id, so `model=` is required and the error says so. Mistral (`mistralai` 3.11.0) already had the OpenAI shape in Python, and the JavaScript package now also reads the camelCase objects of the Mistral and Cohere TypeScript SDKs.
- Streams: the OpenAI Chat Completions chunk sent with `stream_options` `include_usage`, the last Gemini chunk, the Bedrock ConverseStream `metadata` event and the Anthropic `message_delta` event (with `model=`, when its usage has `input_tokens`. Its counts are cumulative, and the streaming docs show events with and without `input_tokens`, https://platform.claude.com/docs/en/build-with-claude/streaming) are read as one call. A `message_delta` without `input_tokens` raises an error that asks for the final message instead.
- A Vercel AI SDK usage object (`cachedInputTokens`, `inputTokenDetails` or nested `inputTokens`) raises an error instead of being read as Bedrock Converse, because its `inputTokens` include cache reads. In JavaScript use `saefMiddleware`.
- The LlamaIndex handler reads `response.raw` with the same function, so it now also reads a Gemini or Bedrock Converse object there.
- No new dependency, the readers stay duck-typed. Estimates for responses already supported are unchanged.

## 3.11.0 (2026-11-30)

- New `saef.integrations.otel.SaefSpanExporter`, a span exporter that wraps the one you already use and adds `saef.co2e_g`, `saef.co2e_g_high`, `saef.energy_kwh`, `saef.water_l`, `saef.region`, `saef.model_class`, `saef.version` and `saef.estimated` to every GenAI span with a model and token usage. It reads the GenAI semantic conventions (`gen_ai.usage.input_tokens`, `output_tokens`, `cache_read.input_tokens`, `gen_ai.response.model`, `gen_ai.request.model`), the older `prompt_tokens`/`completion_tokens` names, and a span's own `cloud.region`, so it works with OpenLIT, OpenLLMetry, the opentelemetry-python-contrib GenAI instrumentations and Langfuse's OTel endpoint. A finished span is read-only, so spans are copied with the attributes added on export. New optional extra `otel`.
- New `saef.integrations.langfuse.SaefLangfuse`, which attaches the estimate to a Langfuse trace or observation as the numeric scores `saef_co2e_g`, `saef_co2e_g_high`, `saef_energy_kwh` and `saef_water_l` (Langfuse Python SDK v3 or later, imported lazily). New optional extra `langfuse`.
- New `saef.integrations.helicone.SaefHelicone`, which adds the estimate to a logged Helicone request after the response, as string properties through `PUT /v1/request/{id}/property` and, with `scores=True`, as integer scores in micro units through `POST /v1/request/{id}/score`. Standard library only.
- LiteLLM proxy: `saef.integrations.litellm.proxy_handler_instance` can be listed under `litellm_settings.callbacks` in the proxy config.yaml. It reads the region from `SAEF_REGION` and appends one JSON line per call to the file in `SAEF_LOG_PATH`, with LiteLLM's `litellm_call_id` and reported cost next to the estimate. Checked against LiteLLM 1.111.1.
- Every per-call record from the integrations now has `energy_kwh` (facility electricity), and `totals()` adds `energy_kwh`.
- A per-call region that SAEF does not know now falls back to the configured region without the per-call cloud provider.
- Dataset unchanged, still v3.6.0.

## 3.10.0 (dataset SAEF v3.6.0, 2026-11-29, DOI 10.5281/zenodo.24653736)

- Dataset v3.6.0 changes one value in the full deposit: the Tier 2b reasoning token multiplier is now 3 (range 2 to 7), derived from token counts in open reasoning traces, where it was an author assumption of 25 (range 10 to 50). This changes Tier 2b seat estimates, for example 20 chat messages a day for a year with a mid-size model on a US East grid fall from about 0.4 to about 0.27 kg CO2e.
- The Python and JavaScript packages do not expose Tier 2b, so no estimate they return changes. Every factor, constant, grid row, cloud region and modality value is identical to 3.9.0.
- `model_class_mapping.csv`: the notes of the o1, o3 and o3-mini rows quote the new multiplier, so the o-series class-proxy warning text changes. `saef.DATASET_VERSION` and `factorVersion` read 3.6.0.

## 3.9.0 (dataset SAEF v3.5.0, 2026-11-27, DOI 10.5281/zenodo.24596349)

- New model types. `modality_factors.csv` grows to 101 rows with text-to-speech, realtime voice (turn-based with a token path and a per-minute fallback, and full-duplex per active minute) and video per second with resolution tiers. Same chain, lifecycle rule and training exclusion as 3.8.0.
- `model_class_mapping.csv` has a new column `match_rule`. A row marked `billing-unit-only` applies only when the usage unit belongs to its model type, so `gemini-omni-flash` is video when billed in seconds and text class B when billed in tokens. 288 rows.
- New units: `characters`, `audio_output_tokens`, `user_audio_minutes`, `assistant_audio_minutes`, `context_minutes`, `conversation_minutes`, `active_session_minutes`, `video_seconds` (and `_480p`, `_720p`, `_1080p`, `_2160p`), `video_clips`.
- Video values are labelled indicative. Every video row carries the label in `notes`, and `estimate_modality` adds it to `warnings`, because the serving factor and resolution multipliers are assumptions and commercial models are classed by price tier only.
- Veo 2 (USD 0.50 per second) is class V-C. Veo prices, Titan embedding prices and Cohere Rerank 5 prices were rechecked on the providers' pages on 2026-11-26.
- No text row, text factor or 3.8.0 modality value changed.

## 3.8.0 (dataset SAEF v3.4.0, 2026-11-27, DOI 10.5281/zenodo.24591290)

- New model types. `modality_factors.csv` (with `modality_sources.csv`) adds text and image embeddings, reranking, moderation, token-billed and per-image image generation, and transcription, per functional unit with low, central and high. Values are stored at GPU level and use the text chain unchanged. Construction and embodied are charged per server kWh at the class A ratio. Training is excluded for these types.
- `model_class_mapping.csv` has a new column `model_type` (default `text`), and rows that were out of scope now point to a model type and class where one exists (254 rows). Text-to-speech, realtime voice and video stay out of scope. No text row and no text factor changed.
- New `saef.estimate_modality(model, unit_count, unit, region)`, `saef.model_type_for(model)`, `ModalityEstimate`, CLI `saef modality` and MCP tool `estimate_modality`. `saef.estimate(usage={...})` routes a usage record by billing unit before name, and `saef.estimate(tokens=...)` on an embedding model now returns an estimate instead of an error. `estimate_from_response` reads image responses (with the image count) and transcription durations.
- Behaviour change: the integrations now count embedding calls instead of skipping them.
- Closed image models are never charged below open diffusion models. An image output token counts 1/D effective tokens, as a text output token does.
- Out-of-scope rows now win whenever they match, instead of competing on literal prefix length. `gpt-4o-mini-transcribe-*` used to get Class A through `gpt-4o-mini`. Same fix for `gpt-4o-mini-audio-*`, `gpt-4o-mini-realtime-*`, `gpt-4o-mini-image`, `gemini-*-flash-live`, `gemini-*-flash-*-tts` and `gemini-*-transcribe`.
- Identifiers are also tried with camelCase split into hyphens, so Bedrock names like `TitanEmbeddingV2-Text` and `TitanEmbeddingsG1-Image` match the Titan embedding and image rows instead of the class C default.
- New out-of-scope patterns: `advanced-voice` (ChatGPT voice mode), `gpt-*-tts`, `gpt-*-audio`, `gpt-*-realtime`, `gpt-*-transcribe`, `gpt-*-image`, `gemini-*-native-audio`. No factor changed.
- Documented the token basis for cache-write tokens (uncached input) and reasoning tokens (output, with Gemini `thoughtsTokenCount` added separately).

## 3.7.0 (2026-11-24)

- Licence change. Package code is now PolyForm Noncommercial 1.0.0 and the bundled dataset v3.3.0 is under the SOMA AI Emission Factors Data Licence 1.0 (Non-Commercial). Free for personal use, academic and non-profit research, journalism, charities and government. Any use by a company or freelancer, including internal ESG/CSRD reporting, needs a commercial licence: https://somaai.earth/licensing (guillermollopis@somaai.earth).
- Dataset v3.3.0 has the same values as v3.2.0, only the version label and licence changed.
- Versions up to 3.6.0 (dataset v3.2.0 and earlier) stay under CC BY 4.0 (data) and MIT (code).

## 3.6.0 (2026-11-23)

- Bundles SAEF dataset v3.2.0 (version DOI 10.5281/zenodo.24460344). The model class mapping grows from 187 to 220 patterns. The 33 new patterns cover 17 more providers, among them IBM Granite, ByteDance Seed, StepFun, Upstage Solar, Sarvam, Liquid AI, Inception Mercury and Sakana, so these ids now resolve to a named row instead of the class C default. No existing row and no factor changed.

## 3.5.0 (2026-11-21)

- Cost beside carbon. When the framework already reports the price of a call, saef records it next to the estimate and never prices tokens itself. `saef.integrations.litellm.SaefLogger` reads LiteLLM's `response_cost` (from the callback kwargs, then from the standard logging object) and adds `cost` and `cost_currency` ("USD") to the per-call record, the `response._hidden_params["saef"]` dict and the `log_path` lines. `totals()` adds `cost`, `cost_currency`, `calls_with_cost` and `g_co2e_per_usd` (grams CO2e per USD, over the calls that have a cost; None when total cost is zero). Calls without a reported cost are unchanged.
- `Tracker.record()` takes optional `cost` and `cost_currency`.
- Added `saef.summarize(records)`, totals over Estimate objects or the per-call dicts, with the same cost fields.
- Dataset unchanged, still v3.1.0.

## 3.4.0 (2026-11-20)

- `saef[mcp]` now pins `mcp<1.30`: mcp 1.30 with the separate `mcp-types` package fails on `import mcp`, which broke fresh installs of the MCP server.

- Added `saef.integrations.llamaindex.SaefEventHandler`, a LlamaIndex instrumentation event handler. It records one estimate per finished chat or completion call from the provider's raw response, exposes `totals()` and `reset()`, and `register()` adds it to the LlamaIndex root dispatcher. New optional extra `llamaindex`.
- Added `saef.integrations.haystack.SaefTracker`, a Haystack 2.x pass-through component to place after a Generator or ChatGenerator. It reads `model` and `usage` from reply metadata, outputs the replies and a `saef` list of estimates, and keeps running totals. New optional extra `haystack`.
- Dataset unchanged, still v3.1.0.

## 3.3.2 (2026-11-18)

- The method paper is published: Sustainable Production and Consumption 70 (2026) 320-347, doi 10.1016/j.spc.2026.11.003. `saef.citation()` now returns an `@article` entry with the DOI, and the MCP server cites the journal version.
- PyPI description and keywords now say what the package is used for, tracking the footprint of OpenAI, Anthropic, LiteLLM and LangChain calls. README opens with the response-object example.
- Dataset unchanged, still v3.1.0.

## 3.3.1 (2026-11-17)

- Pin the `mcp` extra to `mcp>=1.2,<2`. mcp 2.x renamed FastMCP, so `saef-mcp` failed to start on a fresh install of 3.3.0.

## 3.3.0

- Added an MCP server, `saef-mcp` (module `saef.mcp_server`), so AI agents in Claude Desktop, Claude Code, Cursor and other MCP clients can estimate carbon, energy and water. Tools are `estimate_footprint`, `estimate_chat_usage`, `model_class`, `list_regions` and `compare_regions`, plus the resource `saef://about`.
- New optional extra `mcp` (`pip install "saef[mcp]"`). The core package is still dependency-free and imports `mcp` only inside `saef.mcp_server`.
- Dataset unchanged, still v3.1.0.

## 3.2.0

- Added `saef.integrations.langchain.SaefMiddleware` for LangChain v1 agents. It hooks `wrap_model_call` and `awrap_model_call`, records one estimate per model call, exposes `totals()` and `reset()`, and with `attach=True` writes the estimate to `AIMessage.response_metadata["saef"]`. The existing `SaefCallbackHandler` is unchanged.
- The `langchain` extra now installs `langchain>=1.0` (which includes `langchain-core`).
- Added `examples/quickstart.ipynb` and `examples/kaggle_notebook.ipynb`, executed notebooks that estimate a call, compare regions, use the LiteLLM callback and show how to cite.
- Dataset unchanged, still v3.1.0.

## 3.1.0

- Added LiteLLM, LangChain callback and response-object integrations.
- Dataset v3.1.0, a corrective release of v3.0.0 (Quebec regions mapped to the Quebec grid, zero-grid fallback for the Central African Republic).
