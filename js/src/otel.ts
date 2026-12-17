import type { ReadableSpan, SpanExporter } from "@opentelemetry/sdk-trace-base";
import { Tracker, type TrackerTotals } from "./index.js";

const INPUT_KEYS = ["gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens", "ai.usage.inputTokens", "ai.usage.promptTokens"];
const OUTPUT_KEYS = ["gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens", "ai.usage.outputTokens", "ai.usage.completionTokens"];
const CACHE_READ_KEYS = [
  "gen_ai.usage.cache_read.input_tokens",
  "gen_ai.usage.cache_read_input_tokens",
  "ai.usage.cachedInputTokens",
  "ai.usage.inputTokenDetails.cacheReadTokens",
];
const CACHE_WRITE_KEYS = [
  "gen_ai.usage.cache_write.input_tokens",
  "gen_ai.usage.cache_creation.input_tokens",
  "gen_ai.usage.cache_creation_input_tokens",
  "ai.usage.inputTokenDetails.cacheWriteTokens",
];
const MODEL_KEYS = ["gen_ai.response.model", "gen_ai.request.model", "ai.response.model", "ai.model.id"];
const PROVIDER_KEYS = ["gen_ai.provider.name", "gen_ai.system"];
const CLOUD_PROVIDERS = ["aws", "azure", "gcp"];
const AI_SDK_MODEL_CALL = /\.do[A-Z]\w*$/;
const AI_SDK_PROVIDER_KEYS = ["gen_ai.system", "ai.model.provider"];
const AI_SDK_INPUT_EXCLUDES_CACHE = /anthropic|bedrock/;
const MARKER = "saef.co2e_g";
const SINGLE_CALL_OPERATIONS = ["chat", "text_completion", "generate_content"];

type Attrs = ReadableSpan["attributes"];
type ExportCallback = Parameters<SpanExporter["export"]>[1];

const first = (attrs: Attrs, keys: string[]): unknown => {
  for (const k of keys) {
    const v = attrs[k];
    if (v !== undefined && v !== null) return v;
  }
  return undefined;
};

const count = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : 0);

export interface SpanUsage {
  model: string;
  inputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
}

/**
 * Model and token usage of a span, or undefined without a model or tokens. The GenAI semantic conventions are read
 * first, then the AI SDK attributes. Cache reads are inside the input count and are subtracted from it. With
 * inputIncludesCache false the input count is taken as uncached and cache writes are added to it.
 */
export function usageFromAttributes(attrs: Attrs, inputIncludesCache = true): SpanUsage | undefined {
  const model = first(attrs, MODEL_KEYS);
  let inp = count(first(attrs, INPUT_KEYS));
  const out = count(first(attrs, OUTPUT_KEYS));
  let read = count(first(attrs, CACHE_READ_KEYS));
  if (inputIncludesCache) {
    read = Math.min(read, inp);
    inp -= read;
  } else {
    inp += count(first(attrs, CACHE_WRITE_KEYS));
  }
  if (typeof model !== "string" || !model || inp + read + out <= 0) return undefined;
  return { model, inputTokens: inp, cachedInputTokens: read, outputTokens: out };
}

/**
 * Whether a span's input token count includes cached tokens, as the semantic conventions say it should. OpenLIT's
 * Anthropic instrumentation passes Anthropic's input_tokens through, which excludes cache reads and writes. So do
 * the AI SDK 5 Anthropic and Amazon Bedrock providers, whose spans have no ai.usage.inputTokenDetails.noCacheTokens;
 * from AI SDK 6 the input count includes the cache. A cache read count above the input count also means the input
 * count excludes the cache.
 */
export function inputIncludesCache(span: ReadableSpan): boolean {
  const attrs = span.attributes;
  if (span.instrumentationScope?.name.startsWith("openlit") && first(attrs, PROVIDER_KEYS) === "anthropic") return false;
  if (
    typeof attrs["ai.operationId"] === "string" &&
    attrs["ai.usage.inputTokenDetails.noCacheTokens"] === undefined &&
    AI_SDK_INPUT_EXCLUDES_CACHE.test(String(first(attrs, AI_SDK_PROVIDER_KEYS)))
  ) {
    return false;
  }
  return count(first(attrs, CACHE_READ_KEYS)) <= count(first(attrs, INPUT_KEYS));
}

/**
 * The AI SDK writes usage on the call that wraps a whole generation (the invoke_agent span, or ai.generateText,
 * ai.workflowAgent.stream and their siblings) as well as on each model call inside it (ai.generateText.doGenerate,
 * ai.streamText.doStream and the other do* operations). Only the per-call spans are estimated, so summing
 * saef.co2e_g over a trace counts each model call once.
 */
export function isAiSdkAggregateSpan(attrs: Attrs): boolean {
  const op = attrs["ai.operationId"];
  return attrs["gen_ai.operation.name"] === "invoke_agent" || (typeof op === "string" && !AI_SDK_MODEL_CALL.test(op));
}

/** 1 when the span is one model call, otherwise undefined, so the default cached-input weight applies. */
export function requestsFor(attrs: Attrs): number | undefined {
  const sdkOp = attrs["ai.operationId"];
  if (typeof sdkOp === "string") return AI_SDK_MODEL_CALL.test(sdkOp) ? 1 : undefined;
  const op = attrs["gen_ai.operation.name"];
  return op === undefined || (typeof op === "string" && SINGLE_CALL_OPERATIONS.includes(op)) ? 1 : undefined;
}

function cloudProvider(attrs: Attrs): string | undefined {
  const name = first(attrs, PROVIDER_KEYS);
  if (typeof name !== "string") return undefined;
  const head = name.split(".")[0].toLowerCase();
  return CLOUD_PROVIDERS.includes(head) ? head : undefined;
}

export interface SaefSpanExporterOptions {
  /** Cloud region id, ISO-3 country code, eGRID subregion or 'eu-27'. Defaults to SAEF_REGION, then the global average. */
  region?: string;
  /** Says whether a span's input token count includes cached tokens. The default is exported as inputIncludesCache. */
  inputIncludesCache?: (span: ReadableSpan) => boolean;
  /** Running totals. Each estimated span is added to it. */
  tracker?: Tracker;
}

/**
 * Wraps a span exporter and adds saef.* estimate attributes to every span with a model and token usage.
 *
 * A span's own cloud.region attribute is used when SAEF knows it (the cloud provider is taken from
 * gen_ai.provider.name, for example aws.bedrock), otherwise the default region. The resource's cloud.region is not
 * used, because it says where your service runs, not where the model runs. Spans without usage, or for models out of
 * scope, pass through unchanged, as do spans that already carry saef.co2e_g. The original span is never modified.
 */
export class SaefSpanExporter implements SpanExporter {
  private readonly tracker: Tracker;
  private readonly includesCache: (span: ReadableSpan) => boolean;

  constructor(
    private readonly exporter: SpanExporter,
    options: SaefSpanExporterOptions = {},
  ) {
    this.tracker = options.tracker ?? new Tracker({ region: options.region });
    this.includesCache = options.inputIncludesCache ?? inputIncludesCache;
  }

  totals(): TrackerTotals {
    return this.tracker.totals();
  }

  reset(): void {
    this.tracker.reset();
  }

  private enrich(span: ReadableSpan): ReadableSpan {
    const attrs = span.attributes;
    if (MARKER in attrs || isAiSdkAggregateSpan(attrs)) return span;
    const u = usageFromAttributes(attrs, this.includesCache(span));
    if (!u) return span;
    const region = attrs["cloud.region"];
    const hasRegion = typeof region === "string" && region !== "";
    const e = this.tracker.add({
      model: u.model,
      inputTokens: u.inputTokens,
      cachedInputTokens: u.cachedInputTokens,
      outputTokens: u.outputTokens,
      region: hasRegion ? region : undefined,
      provider: hasRegion ? cloudProvider(attrs) : undefined,
      requests: requestsFor(attrs),
    });
    if (!e) return span;
    const extra: Attrs = {
      "saef.co2e_g": e.kgCo2e * 1000,
      "saef.co2e_g_high": e.kgCo2eHighCase * 1000,
      ...(e.kwh !== null && { "saef.energy_kwh": e.kwh }),
      ...(e.litres !== null && { "saef.water_l": e.litres }),
      "saef.region": e.region,
      "saef.model_class": e.modelClass,
      "saef.version": e.factorVersion,
      "saef.estimated": true,
    };
    return copyWithAttributes(span, { ...attrs, ...extra });
  }

  private safeEnrich(span: ReadableSpan): ReadableSpan {
    try {
      return this.enrich(span);
    } catch (error) {
      console.error(`saef: could not estimate span ${JSON.stringify(span.name)}, exported unchanged`, error);
      return span;
    }
  }

  export(spans: ReadableSpan[], resultCallback: ExportCallback): void {
    this.exporter.export(spans.map((s) => this.safeEnrich(s)), resultCallback);
  }

  shutdown(): Promise<void> {
    return this.exporter.shutdown();
  }

  forceFlush(): Promise<void> {
    return this.exporter.forceFlush?.() ?? Promise.resolve();
  }
}

function copyWithAttributes(span: ReadableSpan, attributes: Attrs): ReadableSpan {
  return {
    name: span.name,
    kind: span.kind,
    spanContext: () => span.spanContext(),
    parentSpanContext: span.parentSpanContext,
    startTime: span.startTime,
    endTime: span.endTime,
    status: span.status,
    attributes,
    links: span.links,
    events: span.events,
    duration: span.duration,
    ended: span.ended,
    resource: span.resource,
    instrumentationScope: span.instrumentationScope,
    droppedAttributesCount: span.droppedAttributesCount,
    droppedEventsCount: span.droppedEventsCount,
    droppedLinksCount: span.droppedLinksCount,
  };
}
