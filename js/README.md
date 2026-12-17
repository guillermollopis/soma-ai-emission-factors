# saef

JavaScript and TypeScript access to SAEF, the SOMA AI Emission Factors. SAEF is a versioned dataset of estimated carbon and water factors for AI inference, by model class and region, built for Scope 3 Category 1 reporting under the GHG Protocol and CSRD. This package bundles the factor tables and gives you a small API on top of them. It is a port of the [Python package](https://pypi.org/project/saef/) and gives the same numbers. It has no runtime dependencies.

Use it to estimate the carbon (kg CO2e), energy (kWh) and water (L) of OpenAI, Anthropic and other LLM API calls from the token usage each response already reports, with one function call on a response object or a Vercel AI SDK middleware. The method is published in Sustainable Production and Consumption 70 (2026) 320-347 (https://doi.org/10.1016/j.spc.2026.11.003).

## Install

```bash
npm install https://github.com/guillermollopis/soma-ai-emission-factors/releases/download/v3.15.0/somaai-saef-3.15.0.tgz
```

The package is attached to each GitHub release until it is listed on npm as `somaai-saef`.

Node 18 or later. ESM and CommonJS are both supported, with types. The Vercel AI SDK middleware needs the `ai` package, which is an optional peer dependency.

## Example

```ts
import { estimate, modelClassFor, factor, citation } from "somaai-saef";

console.log(modelClassFor("gpt-4o")); // "B"

const e = estimate({ model: "gpt-4o-mini", inputTokens: 1200, outputTokens: 300, region: "eu-west-1" });
console.log(e.kgCo2e, e.kgCo2eHighCase); // central and conservative high case, kg CO2e
console.log(e.kwh);                      // facility energy, kWh
console.log(e.litres);                   // water in litres, or null where the region has no water factor
console.log(e.modelClass, e.region, e.factorVersion); // "A" "eu-west-1" "3.8.3"

estimate({ model: "gpt-4o", tokens: 1_000_000, region: "eu-west-1" }); // a billed total with no split
console.log(factor("B", "eu-west-1").kgCo2ePer1mBilledTokens);
console.log(citation());
```

`inputTokens` is the uncached input. Pass cache reads separately as `cachedInputTokens`. Pass `tokens` (the billed total) instead of `outputTokens` when your invoice gives no split, which applies the default input share of 85% and no cache credit.

## Track OpenAI and Anthropic API calls

```ts
import { estimateFromResponse } from "somaai-saef";

const resp = await openai.chat.completions.create({ model: "gpt-4o-mini", messages });
const e = estimateFromResponse(resp, { region: "eu-west-1" });
console.log(e.kgCo2e, e.kgCo2eHighCase, e.litres);
```

No SDK import is needed, so the same call works on OpenAI Chat Completions and Responses, Anthropic Messages, Google Gemini (`@google/genai` or the REST and Vertex AI JSON), AWS Bedrock Converse, Mistral and Cohere v2 chat responses, or the same shapes as plain objects. Both the snake_case JSON and the camelCase objects of the Mistral and Cohere TypeScript SDKs are read. OpenAI, Mistral and Gemini count cached tokens inside the prompt total. Anthropic and Bedrock report cache reads and cache writes beside the input count. Cache reads get the cache credit and cache writes count as ordinary input. Gemini thinking tokens count as output and Gemini tool-use prompt tokens as input, because Gemini reports both outside its prompt and candidate counts. Cohere is read from `usage.tokens`, the tokens the model processed, and its cached tokens get no cache credit, because the API does not say which count they sit in. Bedrock Converse and Cohere responses carry no model id, so pass it as `model`.

```ts
const msg = await anthropic.messages.create({ model: "claude-sonnet-4-5", max_tokens: 512, messages });
const e = estimateFromResponse(msg, { region: "eu-west-1" });

const out = await bedrock.send(new ConverseCommand({ modelId, messages }));
const b = estimateFromResponse(out, { model: modelId, region: "eu-west-1" });
```

Streams. Pass the one event that carries the usage of the whole call. For OpenAI Chat Completions that is the last chunk of a stream created with `stream_options: { include_usage: true }`. For the OpenAI Responses API pass `event.response` from the `response.completed` event. For Gemini pass the last chunk. For Bedrock ConverseStream pass the `metadata` event with `model`. For Anthropic pass `await stream.finalMessage()`, or the last `message_delta` event with `model` when its usage has `input_tokens`.

Running totals per model:

```ts
import { Tracker } from "somaai-saef";

const tracker = new Tracker({ region: "eu-west-1" });
tracker.addResponse(resp);
tracker.add({ model: "gpt-4o", inputTokens: 900, cachedInputTokens: 300, outputTokens: 200 });
const t = tracker.totals();
console.log(t.calls, t.kgCo2e, t.kgCo2eHighCase, t.kwh, t.litres, t.byModel);
tracker.reset();
```

Non-text models, such as embeddings, images and audio, are skipped and counted in `totals().skippedCalls`. A per-call region that SAEF does not know falls back to the tracker's region.

## Vercel AI SDK

```ts
import { generateText, wrapLanguageModel } from "ai";
import { openai } from "@ai-sdk/openai";
import { Tracker } from "somaai-saef";
import { saefMiddleware } from "somaai-saef/ai-sdk";

const tracker = new Tracker({ region: "eu-west-1" });
const model = wrapLanguageModel({
  model: openai("gpt-4o"),
  middleware: saefMiddleware({
    region: "eu-west-1",
    tracker,
    onEstimate: (e, ctx) => console.log(ctx.modelId, e.kgCo2e, e.litres),
  }),
});

await generateText({ model, prompt: "Hello" });
console.log(tracker.totals());
```

The middleware wraps `doGenerate` and `doStream`. For streams the estimate is computed on the `finish` part. It never changes the result or throws into your call. A call that cannot be estimated, for example an embedding model, is reported to `onError` and skipped. It reads the usage of AI SDK language model specification V2, V3 and V4, including the older `promptTokens` and `completionTokens` names, and takes cache reads from `cachedInputTokens` (or `inputTokens.cacheRead`). Tested against `ai` 7.0.177.

## OpenTelemetry (Vercel AI SDK telemetry, Langfuse, any OTLP backend)

```bash
npm install somaai-saef @opentelemetry/sdk-trace-base @opentelemetry/sdk-trace-node @opentelemetry/exporter-trace-otlp-http @ai-sdk/otel
```

`SaefSpanExporter` wraps the span exporter you already use and adds an estimate to every span that carries a model and token usage. The spans can come from the AI SDK telemetry or from any instrumentation that writes the GenAI semantic conventions, and go to Langfuse, OpenLIT or any OTLP backend.

```ts
import { generateText, registerTelemetry } from "ai";
import { OpenTelemetry } from "@ai-sdk/otel";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { BatchSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-http";
import { SaefSpanExporter } from "somaai-saef/otel";

const exporter = new SaefSpanExporter(new OTLPTraceExporter(), { region: "eu-west-1" });
new NodeTracerProvider({ spanProcessors: [new BatchSpanProcessor(exporter)] }).register();
registerTelemetry(new OpenTelemetry());

await generateText({
  model: "anthropic/claude-sonnet-5.5",
  prompt: "Hello",
  telemetry: { functionId: "greeting" },
});
console.log(exporter.totals());
```

This is `ai` 7. On `ai` 4, 5 and 6 the spans are built in: leave out `@ai-sdk/otel` and `registerTelemetry`, and pass `experimental_telemetry: { isEnabled: true }` on each call.

Each enriched span gets `saef.co2e_g`, `saef.co2e_g_high` (grams CO2e, central and high case), `saef.energy_kwh`, `saef.water_l` (left out where the region has no water factor), `saef.region`, `saef.model_class`, `saef.version` and `saef.estimated` (always `true`). They are estimates, not measurements. The original span is not modified, a copy with the extra attributes is exported. Spans without a model and usage, spans for models out of scope, and spans that already carry `saef.co2e_g` pass through unchanged.

- Attributes read, in this order: `gen_ai.response.model`, `gen_ai.request.model`, `gen_ai.usage.input_tokens` and `output_tokens` (older `prompt_tokens`, `completion_tokens`), `gen_ai.usage.cache_read.input_tokens` and the cache write names, then the AI SDK attributes `ai.response.model`, `ai.model.id`, `ai.usage.inputTokens`, `ai.usage.outputTokens`, `ai.usage.cachedInputTokens` (`ai` 5 and later, and `LegacyOpenTelemetry` in `ai` 7), `ai.usage.inputTokenDetails.cacheReadTokens` and `cacheWriteTokens` (`ai` 6 and later), and `ai.usage.promptTokens`, `ai.usage.completionTokens` (`ai` 4, and some `ai` 5 and 6 spans). Embedding spans are out of scope and pass through.
- Input counts include cached tokens, as in the semantic conventions and the AI SDK from `ai` 6, so cache reads are subtracted from the input count and charged at the cached rate. The input count is taken as excluding the cache for `ai` 5 spans from the Anthropic and Amazon Bedrock providers (no `ai.usage.inputTokenDetails.noCacheTokens`), for OpenLIT's Anthropic instrumentation, and whenever a span's cache-read count is larger than its input count. `ai` 5 does not put cache writes on its spans, and `ai.generateText.doGenerate` spans in `ai` 5 carry no cache reads either, so those are not counted. Override with the `inputIncludesCache(span)` option.
- Counted once per model call. The AI SDK writes usage on the span that wraps a whole generation (`invoke_agent {model}`, or `ai.generateText`, `ai.streamText`, `ai.generateObject`, `ai.streamObject`, `ai.workflowAgent.stream` in the legacy format) as well as on each model call inside it (`chat {model}`, `ai.generateText.doGenerate`, `ai.streamText.doStream`). Only the model call spans are enriched, so summing `saef.co2e_g` over a trace does not count a call twice, and a sampler or filter that exports the wrapping span without its model call spans yields no estimate. If another instrumentation writes usage on both a parent and a child span, both are counted.
- Region: `region`, then `SAEF_REGION`, then the global average. A span's own `cloud.region` attribute is used when SAEF knows it. The resource's `cloud.region` is not used, because it says where your service runs, not where the model runs.
- `exporter.totals()` and `exporter.reset()` give running totals, as for `Tracker`.

## Embeddings, images, reranking, moderation, transcription, speech, voice and video

`estimateModality(unitCount, unit, model, { region, provider, megapixels })` estimates non-text usage by billing unit, with low, central and high values. `estimateModalityUsage({ input_tokens: 1200, images: 2 }, model, opts)` combines several units of one call. Pass `{ modelType, modelClass }` instead of a model to pick a class directly. No training term is charged.

```ts
import { estimateModality } from "somaai-saef";

const e = estimateModality(2_000_000, "input_tokens", "text-embedding-3-small", { region: "eu-west-1" });
console.log(e.kgCo2e, e.kgCo2eLow, e.kgCo2eHigh, e.waterMl, e.modelType, e.warnings);

estimateModality(4500, "characters", "tts-1");
estimateModality(12, "conversation_minutes", "gpt-realtime");
estimateModality(8, "video_seconds_1080p", "veo-3.1");
```

Units are `input_tokens`, `cached_input_tokens`, `text_output_tokens`, `image_output_tokens`, `images`, `images_1024_low|medium|high`, `images_4k`, `search_units`, `calls`, `audio_minutes`, `audio_seconds`, `characters` (text-to-speech), `audio_output_tokens`, `user_audio_minutes`, `assistant_audio_minutes`, `context_minutes` and `conversation_minutes` (turn-based realtime voice), `active_session_minutes` (full-duplex voice), `video_seconds` (720p), `video_seconds_480p|720p|1080p|2160p` and `video_clips`. The functional units of `modality_factors.csv`, such as `1k_characters` or `video_second_1080p`, also work. `conversation_minutes` covers the whole call and cannot be combined with other units. A unit that names a model type decides before the model name does, and the estimate says so in `warnings`. A name such as `gemini-omni-flash` maps to text class B, but billed in video seconds it is charged as video. Video values are indicative, and every video estimate carries a warning that says so.

## Regions

`region` can be a cloud region id (AWS, Azure and Google Cloud, see `regions()`), an ISO-3 country code, a US eGRID subregion, `eu-27`, or omitted for the global average. A region that matches nothing throws `SaefError` with suggestions. The default comes from the `SAEF_REGION` environment variable in `estimateFromResponse`, `Tracker` and the middleware, then falls back to the global average. If you know where your provider serves your calls, pass it, because the grid mix changes the result a lot.

Water is available for 18 regions, under two hydropower conventions (`litres` and `litresExclHydro`). Elsewhere `litres` is `null`, by design.

## What the numbers are

The factors follow the v3 lifecycle boundary. An estimate has four terms: electricity, embodied hardware and data-centre construction (charged on effective tokens) and amortised training (charged on billed tokens), in `termsKgCo2e`.

- Effective tokens are output tokens plus weighted input tokens, divided by a reference-mix normaliser.
- Never multiply a billed token count by a per-effective-token footprint yourself. Use `estimate`, or `factor(...).kgCo2ePer1mBilledTokens`.
- A model maps to class A, B or C through identifier patterns, including AWS Bedrock, Azure and Vertex AI spellings. Closed models are class proxies by pricing tier, and the result says so in `warnings`. An unmapped identifier is assigned the conservative class C and flagged. Embeddings, image, audio and video models are out of scope and throw `SaefError`.
- `kgCo2eHighCase` is a conservative bound. The development line (`developmentLineKgCo2e`) is reported separately and is never added to `kgCo2e`.
- `kwh` is the facility energy, the electricity term divided by the grid intensity.

## Estimates, not measurements

These figures are modelled estimates built from published benchmarks, grid averages and lifecycle studies. They are not measurements of any provider's infrastructure. The tables carry six significant figures as arithmetic, but the inputs support about two. Report the central value with the high case, and read the methodology before quoting them.

This package bundles the text tables of SAEF v3.8.3. From v3.8.0 the cached-input weight depends on the workload, W_cache = W_in x max(0.10, O / (512 + O)) with O the output tokens per request: pass `useCase` ('chat', 'document', 'inline' or 'agentic'), `requests` or `outputTokensPerRequest`. With none of them the conservative agentic weight applies (0.1316). It is derived, pending a direct test. `estimateFromResponse`, `Tracker.addResponse`, `saefMiddleware` and `SaefSpanExporter` (on model-call spans: AI SDK `do*` spans, and GenAI `chat`, `text_completion`, `generate_content` or no operation name) pass `requests: 1`, so a single call's cached input is weighted with its own output count; `Tracker.add` keeps the default unless you pass `requests`. The non-text model types of v3.4.0 and v3.5.0 (embeddings, reranking, moderation, image generation, transcription, text-to-speech, realtime voice, video) are estimated with `estimateModality`. It covers the H100 central case. Reserved accelerator-hour factors, the B200 sensitivity and the Tier 2b seat-based estimates in the full deposit are not exposed by this API.

## EcoLogits and saef

CodeCarbon reads the power of hardware you run, so it does not fit remote APIs. For API-based LLM usage you need an estimate from token counts. EcoLogits does that per call by wrapping the provider SDKs, in Python. The `saef` package does it from the response object or from billing totals. The two draw the boundary differently (SAEF adds amortised training), so pick one and state which.

## Regenerating the data and parity tests

The factor tables in `data/saef-data.json` are generated from the Python package's CSV files with `python scripts/build-data.py <path to saef/src/saef>`. The parity tests compare this package with the Python package on 1,800 model, region and token cases. Regenerate their expected values with `PYTHONPATH=<path to saef/src> python scripts/dump-parity.py`, then run `npm test`. The non-text cases come from `scripts/dump-modality-parity.py` the same way.

## Licence

The dataset (v3.3.0 onward) is licensed under the SOMA AI Emission Factors Data Licence 1.0 (Non-Commercial), see `LICENSE`. The code is licensed under PolyForm Noncommercial 1.0.0, see `LICENSE-CODE`. Free for personal use, academic and non-profit research, journalism, charities and government. Any use by a company or freelancer, including internal ESG/CSRD reporting, needs a commercial licence: https://somaai.earth/licensing (guillermollopis@somaai.earth). Versions up to v3.2.0 stay under CC BY 4.0 (data) and MIT (code). Attribution for the data is required, see the citation below.

## Citation

Dataset (concept DOI, always the latest version): https://doi.org/10.5281/zenodo.20443585. Dataset values as in v3.2.0: https://doi.org/10.5281/zenodo.24460344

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

- Homepage: https://github.com/guillermollopis/soma-ai-emission-factors
- SOMA: https://somaai.earth/ai-footprint
- Paper: https://doi.org/10.1016/j.spc.2026.11.003 (preprint https://arxiv.org/abs/2606.10660)
