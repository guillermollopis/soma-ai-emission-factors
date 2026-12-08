import { describe, expect, it } from "vitest";
import { mapModel } from "../src/calc.js";
import { SaefError, Tracker, estimate, estimateFromResponse, usageFromResponse } from "../src/index.js";

describe("api", () => {
  it("rejects bad input", () => {
    expect(() => estimate({ model: "gpt-4o" })).toThrow(SaefError);
    expect(() => estimate({ model: "gpt-4o", tokens: 1, outputTokens: 1 })).toThrow(SaefError);
    expect(() => estimate({ model: "gpt-4o", outputTokens: -1 })).toThrow(SaefError);
    expect(() => estimate({ model: "gpt-4o", outputTokens: 1, region: "nope-region-9" })).toThrow(/Unknown region/);
  });

  it("returns water in litres only where the region has a factor", () => {
    const eu = estimate({ model: "gpt-4o", inputTokens: 1000, outputTokens: 500, region: "eu-north-1" });
    expect(eu.litres).toBeGreaterThan(0);
    expect(eu.litres).toBeCloseTo((eu.waterMl as number) / 1000, 15);
    expect(eu.kwh).toBeGreaterThan(0);
    const world = estimate({ model: "gpt-4o", inputTokens: 1000, outputTokens: 500 });
    expect(world.litres).toBeNull();
    expect(world.region).toBe("global-average");
  });

  it("reads usage shapes", () => {
    expect(usageFromResponse({ model: "m", usage: { prompt_tokens: 10, completion_tokens: 5, prompt_tokens_details: { cached_tokens: 4 } } })).toEqual({
      model: "m", inputTokens: 6, cachedInputTokens: 4, outputTokens: 5,
    });
    expect(usageFromResponse({ model: "m", usage: { input_tokens: 10, output_tokens: 5, cache_read_input_tokens: 3, cache_creation_input_tokens: 2 } })).toEqual({
      model: "m", inputTokens: 12, cachedInputTokens: 3, outputTokens: 5,
    });
    expect(() => usageFromResponse({ model: "m" })).toThrow(SaefError);
    expect(() => estimateFromResponse({ usage: { prompt_tokens: 1, completion_tokens: 1 } })).toThrow(/no model/);
  });

  it("Tracker adds, skips out-of-scope models, falls back on unknown per-call region, resets", () => {
    const t = new Tracker({ region: "eu-west-1" });
    const a = t.add({ model: "gpt-4o", inputTokens: 100, outputTokens: 50 });
    t.add({ model: "gpt-4o", inputTokens: 100, outputTokens: 50, cachedInputTokens: 10, region: "mars-1" });
    expect(t.add({ model: "text-embedding-3-small", inputTokens: 5, outputTokens: 0 })).toBeNull();
    const tot = t.totals();
    expect(tot.calls).toBe(2);
    expect(tot.skippedCalls).toBe(1);
    expect(tot.inputTokens).toBe(200);
    expect(tot.cachedInputTokens).toBe(10);
    expect(tot.byModel["gpt-4o"].calls).toBe(2);
    expect(tot.kgCo2e).toBeGreaterThan((a as { kgCo2e: number }).kgCo2e);
    t.reset();
    expect(t.totals().calls).toBe(0);
  });
});

describe("model mapping", () => {
  it("non-text and out-of-scope rows win over longer text prefixes, camelCase ids are split", () => {
    expect(mapModel("gpt-4o-mini-transcribe-2025-12-15").modelType).toBe("speech_to_text");
    expect(mapModel("gpt-4o-mini-tts").modelType).toBe("tts");
    expect(mapModel("gemini-omni-flash").modelClass).toBe("B");
    expect(mapModel("TitanEmbeddingV2-Text").modelType).toBe("embedding_text");
    expect(mapModel("TitanEmbeddingsG1-Image").modelClass).toBe("E-large");
    expect(mapModel("advanced-voice-4o").modelType).toBe("realtime_turn_based");
    expect(mapModel("gpt-4o-audio-preview").outOfScope).toBe(true);
    expect(mapModel("DeepSeekV3").modelClass).toBe("C");
    expect(mapModel("img-1p-p-ev3").modelClass).toBe("IMG-TOK-B");
    expect(mapModel("img-unknown-xyz").isDefaultFallback).toBe(true);
    expect(mapModel("Cohere Embed 4 Model").modelClass).toBe("E-large");
    expect(mapModel("Cohere Embed Model 3 - Multilingual").modelType).toBe("embedding_text");
    expect(mapModel("GPT-OSS-Safeguard-120B").modelClass).toBe("B");
    expect(mapModel("Mistral7B").modelClass).toBe("A");
    expect(mapModel("Mixtral8x7B").modelClass).toBe("A");
    expect(mapModel("moonshotai.kimi-k2.5").modelClass).toBe("C");
    expect(mapModel("Nova2.0Lite").modelClass).toBe("A");
    expect(mapModel("NovaMultiModalEmbeddings").modelType).toBe("embedding_text;embedding_image");
    expect(() => estimate({ model: "gpt-image-2", outputTokens: 10 })).toThrow(/estimateModality/);
    expect(() => estimate({ model: "gpt-4o-audio-preview", outputTokens: 10 })).toThrow(/out of scope/);
  });
});

const optional = async (name: string): Promise<any> => {
  try {
    return await import(name);
  } catch {
    return null;
  }
};
const genai = await optional("@google/genai");
const mistral = await optional("@mistralai/mistralai/models/components/index.js");

const GEMINI_REST = {
  modelVersion: "gemini-2.5-flash",
  usageMetadata: { promptTokenCount: 1000, cachedContentTokenCount: 600, candidatesTokenCount: 200, thoughtsTokenCount: 300, toolUsePromptTokenCount: 50, totalTokenCount: 1550 },
};
const BEDROCK_USAGE = { inputTokens: 100, outputTokens: 40, totalTokens: 1140, cacheReadInputTokens: 800, cacheWriteInputTokens: 200 };

describe("response shapes of other providers", () => {
  it("Gemini: cached content is inside promptTokenCount, thoughts and tool-use prompt tokens are added", () => {
    expect(usageFromResponse(GEMINI_REST)).toEqual({ model: "gemini-2.5-flash", inputTokens: 450, cachedInputTokens: 600, outputTokens: 500 });
    expect(usageFromResponse({ model_version: "gemini-2.5-flash", usage_metadata: { prompt_token_count: 8, candidates_token_count: 3 } })).toEqual({
      model: "gemini-2.5-flash", inputTokens: 8, cachedInputTokens: 0, outputTokens: 3,
    });
    const e = estimateFromResponse(GEMINI_REST, { region: "eu-west-1" });
    const d = estimate({ model: "gemini-2.5-flash", region: "eu-west-1", inputTokens: 450, cachedInputTokens: 600, outputTokens: 500, requests: 1 });
    expect(e.kgCo2e).toBe(d.kgCo2e);
    expect(() => usageFromResponse({ model: "m", usage_metadata: { input_tokens: 5, output_tokens: 1 } })).toThrow(/no usage block/);
  });

  it.skipIf(!genai)("Gemini: real @google/genai GenerateContentResponse", () => {
    const r = new genai.GenerateContentResponse();
    r.modelVersion = GEMINI_REST.modelVersion;
    r.usageMetadata = GEMINI_REST.usageMetadata;
    expect(usageFromResponse(r)).toEqual({ model: "gemini-2.5-flash", inputTokens: 450, cachedInputTokens: 600, outputTokens: 500 });
  });

  it("Bedrock Converse: inputTokens excludes cache reads and writes, the model is passed", () => {
    const resp = { output: { message: { role: "assistant", content: [{ text: "hi" }] } }, stopReason: "end_turn", usage: BEDROCK_USAGE, metrics: { latencyMs: 900 }, $metadata: {} };
    expect(usageFromResponse(resp)).toEqual({ model: null, inputTokens: 300, cachedInputTokens: 800, outputTokens: 40 });
    expect(usageFromResponse({ metadata: { usage: BEDROCK_USAGE, metrics: { latencyMs: 900 } } })).toEqual({
      model: null, inputTokens: 300, cachedInputTokens: 800, outputTokens: 40,
    });
    expect(() => estimateFromResponse(resp)).toThrow(/pass model/);
    const model = "anthropic.claude-sonnet-4-5-20250929-v1:0";
    const d = estimate({ model, inputTokens: 300, cachedInputTokens: 800, outputTokens: 40, requests: 1 });
    expect(estimateFromResponse(resp, { model }).kgCo2e).toBe(d.kgCo2e);
  });

  it("AI SDK usage objects are not read as Bedrock, their inputTokens include cache reads", () => {
    const usages = [
      { inputTokens: 1000, outputTokens: 50, totalTokens: 1050, cachedInputTokens: 800 },
      { inputTokens: 1000, inputTokenDetails: { noCacheTokens: 200, cacheReadTokens: 800, cacheWriteTokens: 0 }, outputTokens: 50, outputTokenDetails: { textTokens: 50, reasoningTokens: 0 }, totalTokens: 1050 },
      { inputTokens: { total: 1000, noCache: 200, cacheRead: 800 }, outputTokens: { total: 50 } },
    ];
    for (const usage of usages) expect(() => estimateFromResponse({ usage }, { model: "gpt-4o" })).toThrow(/AI SDK/);
  });

  it("Mistral: snake_case REST JSON and the camelCase objects of the TypeScript SDK", () => {
    const json = { id: "x", object: "chat.completion", model: "mistral-small-latest", created: 0, choices: [], usage: { prompt_tokens: 120, completion_tokens: 30, total_tokens: 150, prompt_tokens_details: { cached_tokens: 20 } } };
    const want = { model: "mistral-small-latest", inputTokens: 100, cachedInputTokens: 20, outputTokens: 30 };
    expect(usageFromResponse(json)).toEqual(want);
    expect(usageFromResponse({ ...json, usage: { promptTokens: 120, completionTokens: 30, totalTokens: 150, promptTokensDetails: { cachedTokens: 20 } } })).toEqual(want);
  });

  it.skipIf(!mistral)("Mistral: real @mistralai/mistralai ChatCompletionResponse", () => {
    const json = { id: "x", object: "chat.completion", model: "mistral-small-latest", created: 0, choices: [], usage: { prompt_tokens: 120, completion_tokens: 30, total_tokens: 150, prompt_tokens_details: { cached_tokens: 20 } } };
    expect(usageFromResponse(mistral.ChatCompletionResponse$inboundSchema.parse(json))).toEqual({
      model: "mistral-small-latest", inputTokens: 100, cachedInputTokens: 20, outputTokens: 30,
    });
  });

  it("Cohere v2: usage.tokens first, billed units as fallback, the model is passed", () => {
    const rest = { id: "c", finish_reason: "COMPLETE", usage: { billed_units: { input_tokens: 5, output_tokens: 418 }, tokens: { input_tokens: 71, output_tokens: 418 } } };
    const sdk = { id: "c", finishReason: "COMPLETE", usage: { billedUnits: { inputTokens: 5, outputTokens: 418 }, tokens: { inputTokens: 71, outputTokens: 418 }, cachedTokens: 0 } };
    const want = { model: null, inputTokens: 71, cachedInputTokens: 0, outputTokens: 418 };
    expect(usageFromResponse(rest)).toEqual(want);
    expect(usageFromResponse(sdk)).toEqual(want);
    expect(usageFromResponse({ usage: { billedUnits: { inputTokens: 5, outputTokens: 9 } } })).toEqual({ model: null, inputTokens: 5, cachedInputTokens: 0, outputTokens: 9 });
    expect(() => estimateFromResponse(rest)).toThrow(/pass model/);
    expect(estimateFromResponse(rest, { model: "command-a-03-2025" }).modelClass).toBe("C");
  });

  it("Cohere: empty usage.tokens falls back to billed units instead of zero", () => {
    expect(usageFromResponse({ usage: { tokens: {}, billed_units: { input_tokens: 5, output_tokens: 9 } } })).toEqual({ model: null, inputTokens: 5, cachedInputTokens: 0, outputTokens: 9 });
    expect(() => usageFromResponse({ usage: { tokens: {}, billedUnits: { searchUnits: 1 } } })).toThrow(/neither/);
  });

  it("stream events: OpenAI include_usage chunk, Anthropic message_delta", () => {
    const chunk = { id: "x", object: "chat.completion.chunk", created: 0, model: "gpt-4o-mini-2024-07-18", choices: [], usage: { prompt_tokens: 900, completion_tokens: 100, total_tokens: 1000, prompt_tokens_details: { cached_tokens: 512 } } };
    expect(usageFromResponse(chunk)).toEqual({ model: "gpt-4o-mini-2024-07-18", inputTokens: 388, cachedInputTokens: 512, outputTokens: 100 });
    const delta = { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { input_tokens: 10682, cache_creation_input_tokens: 0, cache_read_input_tokens: 0, output_tokens: 510 } };
    expect(usageFromResponse(delta)).toEqual({ model: null, inputTokens: 10682, cachedInputTokens: 0, outputTokens: 510 });
    expect(() => estimateFromResponse(delta)).toThrow(/pass model/);
    expect(estimateFromResponse(delta, { model: "claude-sonnet-4-5" }).kgCo2e).toBeGreaterThan(0);
    expect(() => usageFromResponse({ type: "message_delta", usage: { output_tokens: 15 } })).toThrow(/final message/);
  });
});

describe("cached-input weight by workload", () => {
  const base = { modelClass: "B", region: "eu-west-1", inputTokens: 0, cachedInputTokens: 1e6, outputTokens: 0 };
  it("defaults to the agentic weight and follows useCase and requests", () => {
    const d = estimate(base);
    expect(d.effectiveTokens).toBeCloseTo((1e6 * 0.3 * 400) / 912 / 1.339, 6);
    expect(estimate({ ...base, useCase: "agentic" }).kgCo2e).toBe(d.kgCo2e);
    expect(estimate({ ...base, useCase: "inline" }).effectiveTokens).toBeCloseTo((1e6 * 0.03) / 1.339, 6);
    const chat = estimate({ ...base, useCase: "chat" }).effectiveTokens;
    expect(chat).toBeCloseTo((1e6 * 0.3 * 282) / 794 / 1.339, 6);
    expect(estimate({ ...base, outputTokens: 2820, requests: 10 }).effectiveTokens).toBeCloseTo(chat + 2820 / 1.339, 6);
    expect(d.warnings.some((w) => w.includes("agentic default"))).toBe(true);
    expect(() => estimate({ ...base, useCase: "poetry" })).toThrow(/useCase/);
  });
});

describe("requests on per-call helpers", () => {
  const resp = { model: "gpt-4o", usage: { prompt_tokens: 1000, completion_tokens: 2000, prompt_tokens_details: { cached_tokens: 400 } } };
  const noCache = { model: "gpt-4o", usage: { prompt_tokens: 1000, completion_tokens: 2000 } };
  const base = { model: "gpt-4o", region: "eu-west-1", outputTokens: 2000 };
  const one = estimate({ ...base, inputTokens: 600, cachedInputTokens: 400, requests: 1 });
  const dflt = estimate({ ...base, inputTokens: 600, cachedInputTokens: 400 });

  it("estimateFromResponse and addResponse treat one response as one request", () => {
    expect(one.kgCo2e).not.toBe(dflt.kgCo2e);
    expect(estimateFromResponse(resp, { region: "eu-west-1" })).toEqual(one);
    const t = new Tracker({ region: "eu-west-1" });
    expect(t.addResponse(resp)?.kgCo2e).toBe(one.kgCo2e);
  });

  it("Tracker.add keeps the default weight unless requests is given", () => {
    const t = new Tracker({ region: "eu-west-1" });
    const c = { model: "gpt-4o", inputTokens: 600, cachedInputTokens: 400, outputTokens: 2000 };
    expect(t.add(c)?.kgCo2e).toBe(dflt.kgCo2e);
    expect(t.add({ ...c, requests: 1 })?.kgCo2e).toBe(one.kgCo2e);
  });

  it("records without cached input are unchanged", () => {
    expect(estimateFromResponse(noCache, { region: "eu-west-1" })).toEqual(estimate({ ...base, inputTokens: 1000 }));
  });
});
