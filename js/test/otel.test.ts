import { describe, expect, it } from "vitest";
import { BasicTracerProvider, InMemorySpanExporter, SimpleSpanProcessor, type ReadableSpan, type SpanExporter } from "@opentelemetry/sdk-trace-base";
import { context, trace, type Attributes, type Span } from "@opentelemetry/api";
import { estimate } from "../src/index.js";
import { SaefSpanExporter, usageFromAttributes } from "../src/otel.js";

const childOf = (parent: Span) => trace.setSpan(context.active(), parent);

function setup(options: ConstructorParameters<typeof SaefSpanExporter>[1] = { region: "eu-west-1" }) {
  const mem = new InMemorySpanExporter();
  const exporter = new SaefSpanExporter(mem, options);
  const provider = new BasicTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] });
  const tracer = provider.getTracer("test");
  const span = (name: string, attributes: Attributes, children: Array<[string, Attributes]> = []) => {
    const parent = tracer.startSpan(name, { attributes });
    for (const [childName, childAttrs] of children) tracer.startSpan(childName, { attributes: childAttrs }, childOf(parent)).end();
    parent.end();
  };
  return { mem, exporter, span, tracer };
}

const byName = (mem: InMemorySpanExporter, name: string): ReadableSpan => mem.getFinishedSpans().find((s) => s.name === name) as ReadableSpan;
const saefKeys = (s: ReadableSpan) => Object.keys(s.attributes).filter((k) => k.startsWith("saef."));

describe("SaefSpanExporter", () => {
  it("enriches a GenAI span and matches estimate()", () => {
    const { mem, exporter, span } = setup();
    span("chat gpt-4o", {
      "gen_ai.provider.name": "openai",
      "gen_ai.request.model": "gpt-4o",
      "gen_ai.response.model": "gpt-4o-2024-08-06",
      "gen_ai.usage.input_tokens": 1200,
      "gen_ai.usage.output_tokens": 300,
      "gen_ai.usage.cache_read.input_tokens": 800,
    });
    const d = estimate({ model: "gpt-4o-2024-08-06", region: "eu-west-1", inputTokens: 400, cachedInputTokens: 800, outputTokens: 300, requests: 1 });
    const a = byName(mem, "chat gpt-4o").attributes;
    expect(a["saef.co2e_g"]).toBeCloseTo(d.kgCo2e * 1000, 12);
    expect(a["saef.co2e_g_high"]).toBeCloseTo(d.kgCo2eHighCase * 1000, 12);
    expect(a["saef.energy_kwh"]).toBeCloseTo(d.kwh as number, 12);
    expect(a["saef.water_l"]).toBeCloseTo(d.litres as number, 12);
    expect(a["saef.region"]).toBe("eu-west-1");
    expect(a["saef.model_class"]).toBe(d.modelClass);
    expect(a["saef.version"]).toBe(d.factorVersion);
    expect(a["saef.estimated"]).toBe(true);
    expect(a["gen_ai.usage.input_tokens"]).toBe(1200);
    const t = exporter.totals();
    expect(t.calls).toBe(1);
    expect(t.inputTokens).toBe(400);
    expect(t.cachedInputTokens).toBe(800);
  });

  it("reads AI SDK v7 legacy spans (inputTokens, cachedInputTokens) and enriches only the model call", () => {
    const { mem, exporter, span } = setup();
    const usage = {
      "ai.usage.inputTokens": 2000,
      "ai.usage.outputTokens": 150,
      "ai.usage.cachedInputTokens": 1800,
      "ai.usage.inputTokenDetails.noCacheTokens": 200,
      "ai.usage.inputTokenDetails.cacheReadTokens": 1800,
    };
    span("ai.generateText", { "ai.operationId": "ai.generateText", "ai.model.id": "claude-sonnet-4-5", "ai.model.provider": "anthropic.messages", ...usage }, [
      ["ai.generateText.doGenerate", { "ai.operationId": "ai.generateText.doGenerate", "ai.model.id": "claude-sonnet-4-5", "ai.response.model": "claude-sonnet-4-5", ...usage }],
    ]);
    const d = estimate({ model: "claude-sonnet-4-5", region: "eu-west-1", inputTokens: 200, cachedInputTokens: 1800, outputTokens: 150, requests: 1 });
    expect(byName(mem, "ai.generateText.doGenerate").attributes["saef.co2e_g"]).toBeCloseTo(d.kgCo2e * 1000, 12);
    expect(saefKeys(byName(mem, "ai.generateText"))).toEqual([]);
    expect(exporter.totals().calls).toBe(1);
  });

  it("skips any AI SDK operation span that is not a do* model call, such as ai.workflowAgent.stream", () => {
    const { mem, exporter, span } = setup();
    const usage = { "ai.model.id": "gpt-4o", "ai.usage.inputTokens": 300, "ai.usage.outputTokens": 60 };
    span("ai.workflowAgent.stream", { "ai.operationId": "ai.workflowAgent.stream", ...usage }, [
      ["ai.generateText.doGenerate", { "ai.operationId": "ai.generateText.doGenerate", ...usage }],
    ]);
    expect(saefKeys(byName(mem, "ai.workflowAgent.stream"))).toEqual([]);
    expect(byName(mem, "ai.generateText.doGenerate").attributes["saef.co2e_g"]).toBeGreaterThan(0);
    expect(exporter.totals().calls).toBe(1);
  });

  it("reads AI SDK v4 and v5 spans (promptTokens, completionTokens)", () => {
    const { mem, span } = setup();
    span("ai.streamText.doStream", {
      "ai.operationId": "ai.streamText.doStream",
      "ai.model.id": "gpt-4o",
      "ai.usage.promptTokens": 500,
      "ai.usage.completionTokens": 100,
    });
    const d = estimate({ model: "gpt-4o", region: "eu-west-1", inputTokens: 500, outputTokens: 100 });
    expect(byName(mem, "ai.streamText.doStream").attributes["saef.co2e_g"]).toBeCloseTo(d.kgCo2e * 1000, 12);
  });

  it("counts a trace once with the modern gen_ai spans: invoke_agent and step spans pass through, chat is enriched", () => {
    const { mem, exporter, tracer } = setup();
    const usage = { "gen_ai.usage.input_tokens": 300, "gen_ai.usage.output_tokens": 60 };
    const root = tracer.startSpan("invoke_agent gpt-4o", { attributes: { "gen_ai.operation.name": "invoke_agent", "gen_ai.request.model": "gpt-4o", ...usage } });
    const step = tracer.startSpan("step 1", { attributes: { "gen_ai.operation.name": "agent_step" } }, childOf(root));
    const chat = tracer.startSpan("chat gpt-4o", { attributes: { "gen_ai.operation.name": "chat", "gen_ai.request.model": "gpt-4o", "gen_ai.response.model": "gpt-4o", ...usage } }, childOf(step));
    chat.end();
    step.end();
    root.end();
    expect(saefKeys(byName(mem, "invoke_agent gpt-4o"))).toEqual([]);
    expect(saefKeys(byName(mem, "step 1"))).toEqual([]);
    expect(byName(mem, "chat gpt-4o").attributes["saef.co2e_g"]).toBeGreaterThan(0);
    expect(exporter.totals().calls).toBe(1);
  });

  it("weights cached input as one request on model-call spans and keeps the default weight on other operations", () => {
    const attrs = { "gen_ai.request.model": "gpt-4o", "gen_ai.usage.input_tokens": 1000, "gen_ai.usage.output_tokens": 2000, "gen_ai.usage.cache_read.input_tokens": 400 };
    const tokens = { model: "gpt-4o", region: "eu-west-1", inputTokens: 600, cachedInputTokens: 400, outputTokens: 2000 };
    const one = estimate({ ...tokens, requests: 1 }).kgCo2e * 1000;
    const fallback = estimate(tokens).kgCo2e * 1000;
    expect(one).not.toBeCloseTo(fallback, 6);
    const { mem, span } = setup();
    for (const op of ["chat", "text_completion", "generate_content", "some_future_op"]) span(op, { ...attrs, "gen_ai.operation.name": op });
    span("no operation", attrs);
    for (const name of ["chat", "text_completion", "generate_content", "no operation"]) {
      expect(byName(mem, name).attributes["saef.co2e_g"]).toBeCloseTo(one, 12);
    }
    expect(byName(mem, "some_future_op").attributes["saef.co2e_g"]).toBeCloseTo(fallback, 12);
  });

  it("subtracts cache reads from the input count, or treats it as uncached when the span says so", () => {
    const attrs = { "gen_ai.request.model": "claude-sonnet-4-5", "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 40, "gen_ai.usage.cache_read.input_tokens": 300, "gen_ai.usage.cache_creation.input_tokens": 50 };
    expect(usageFromAttributes(attrs)).toEqual({ model: "claude-sonnet-4-5", inputTokens: 0, cachedInputTokens: 100, outputTokens: 40 });
    expect(usageFromAttributes(attrs, false)).toEqual({ model: "claude-sonnet-4-5", inputTokens: 150, cachedInputTokens: 300, outputTokens: 40 });

    const { mem, exporter, span } = setup();
    span("anthropic raw", { ...attrs });
    span("anthropic inclusive", { ...attrs, "gen_ai.usage.input_tokens": 500 });
    const t = exporter.totals();
    expect(t.inputTokens).toBe(150 + 200);
    expect(t.cachedInputTokens).toBe(300 + 300);
    expect(byName(mem, "anthropic raw").attributes["saef.co2e_g"]).toBeCloseTo(
      estimate({ model: "claude-sonnet-4-5", region: "eu-west-1", inputTokens: 150, cachedInputTokens: 300, outputTokens: 40, requests: 1 }).kgCo2e * 1000,
      12,
    );
  });

  it("takes the AI SDK 5 Anthropic and Bedrock input count as uncached, and AI SDK 6 and other providers as inclusive", () => {
    const { exporter, span } = setup();
    const doStream = { "ai.operationId": "ai.streamText.doStream", "ai.model.id": "claude-sonnet-4-5", "ai.usage.outputTokens": 40 };
    span("v5 anthropic", { ...doStream, "ai.model.provider": "anthropic.messages", "gen_ai.system": "anthropic.messages", "ai.usage.inputTokens": 200, "ai.usage.cachedInputTokens": 1800 });
    span("v5 bedrock", { ...doStream, "ai.model.provider": "amazon-bedrock", "ai.usage.inputTokens": 200, "ai.usage.cachedInputTokens": 100 });
    span("v6 anthropic", {
      ...doStream,
      "ai.model.provider": "anthropic.messages",
      "ai.usage.inputTokens": 2000,
      "ai.usage.cachedInputTokens": 1800,
      "ai.usage.inputTokenDetails.noCacheTokens": 200,
    });
    span("v5 openai", { ...doStream, "ai.model.id": "gpt-4o", "ai.model.provider": "openai.responses", "ai.usage.inputTokens": 2000, "ai.usage.cachedInputTokens": 1800 });
    const t = exporter.totals();
    expect(t.inputTokens).toBe(200 + 200 + 200 + 200);
    expect(t.cachedInputTokens).toBe(1800 + 100 + 1800 + 1800);
  });

  it("uses a span's own cloud.region, falls back to the default for an unknown one", () => {
    const { mem, span } = setup();
    const base = { "gen_ai.request.model": "gpt-4o", "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 50 };
    span("bedrock", { ...base, "gen_ai.provider.name": "aws.bedrock", "cloud.region": "eu-north-1" });
    span("unknown region", { ...base, "cloud.region": "not-a-region" });
    expect(byName(mem, "bedrock").attributes["saef.region"]).toBe("eu-north-1");
    expect(byName(mem, "unknown region").attributes["saef.region"]).toBe("eu-west-1");
  });

  it("passes spans without usage, without a model, already estimated or out of scope through unchanged", () => {
    const { mem, exporter, span } = setup();
    span("no usage", { "gen_ai.request.model": "gpt-4o" });
    span("no model", { "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5 });
    span("already", { "gen_ai.request.model": "gpt-4o", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5, "saef.co2e_g": 1 });
    span("out of scope", { "gen_ai.request.model": "gpt-4o-mini-audio-preview", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5 });
    span("plain", {});
    expect(byName(mem, "already").attributes["saef.co2e_g"]).toBe(1);
    for (const n of ["no usage", "no model", "out of scope", "plain"]) expect(saefKeys(byName(mem, n))).toEqual([]);
    expect(exporter.totals().calls).toBe(0);
    expect(exporter.totals().skippedCalls).toBe(1);
  });

  it("estimates an unmapped model as class C, as the package does", () => {
    const { mem, span } = setup();
    span("mystery", { "gen_ai.request.model": "totally-unknown-model-x", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5 });
    const d = estimate({ model: "totally-unknown-model-x", region: "eu-west-1", inputTokens: 10, outputTokens: 5 });
    expect(d.modelClass).toBe("C");
    expect(byName(mem, "mystery").attributes["saef.co2e_g"]).toBeCloseTo(d.kgCo2e * 1000, 12);
    expect(byName(mem, "mystery").attributes["saef.model_class"]).toBe("C");
  });

  it("does not mutate the original span and keeps its other fields", () => {
    const seen: ReadableSpan[] = [];
    const inner: SpanExporter = { export: (spans, cb) => { seen.push(...spans); cb({ code: 0 }); }, shutdown: async () => {} };
    const exporter = new SaefSpanExporter(inner, { region: "eu-west-1" });
    const originals: ReadableSpan[] = [];
    const provider = new BasicTracerProvider({ spanProcessors: [{ onStart() {}, onEnd: (s) => originals.push(s), forceFlush: async () => {}, shutdown: async () => {} }] });
    const s = provider.getTracer("t").startSpan("chat", { attributes: { "gen_ai.request.model": "gpt-4o", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5 } });
    s.end();
    const [orig] = originals;
    const before = { ...orig.attributes };
    exporter.export([orig], () => {});
    expect(orig.attributes).toEqual(before);
    const [out] = seen;
    expect(out).not.toBe(orig);
    expect(out.attributes["saef.co2e_g"]).toBeGreaterThan(0);
    expect(out.attributes["gen_ai.usage.input_tokens"]).toBe(10);
    expect(out.spanContext()).toEqual(orig.spanContext());
    expect(out.name).toBe(orig.name);
    expect(out.startTime).toEqual(orig.startTime);
    expect(out.endTime).toEqual(orig.endTime);
    expect(out.resource).toBe(orig.resource);
    expect(out.instrumentationScope).toBe(orig.instrumentationScope);
  });

  it("delegates export, forceFlush and shutdown to the wrapped exporter", async () => {
    const calls: string[] = [];
    const inner: SpanExporter = {
      export: (spans, cb) => { calls.push(`export:${spans.length}`); cb({ code: 1 }); },
      forceFlush: async () => { calls.push("flush"); },
      shutdown: async () => { calls.push("shutdown"); },
    };
    const exporter = new SaefSpanExporter(inner);
    let result: unknown;
    exporter.export([], (r) => { result = r; });
    await exporter.forceFlush();
    await exporter.shutdown();
    expect(result).toEqual({ code: 1 });
    expect(calls).toEqual(["export:0", "flush", "shutdown"]);
    const noFlush = new SaefSpanExporter({ export: () => {}, shutdown: async () => {} });
    await expect(noFlush.forceFlush()).resolves.toBeUndefined();
  });
});
