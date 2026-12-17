"""OpenTelemetry span exporter that adds SAEF carbon, energy and water estimates to GenAI spans.

Works with any instrumentation that writes the GenAI token attributes (OpenLIT, OpenLLMetry, the opentelemetry-python
contrib GenAI instrumentations) or the OpenInference ones (Arize Phoenix, openinference-instrumentation-*), wherever the spans go (Langfuse, OpenLIT, any OTLP backend). Wrap the exporter you
already use:

    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from saef.integrations.otel import SaefSpanExporter

    exporter = SaefSpanExporter(OTLPSpanExporter(), region="eu-west-1")
    provider.add_span_processor(BatchSpanProcessor(exporter))
    ...
    exporter.totals()

A finished span is read-only in SpanProcessor.on_end, so the estimate is added on the way out: each span that carries
token usage is copied with the saef.* attributes added and the copy is passed to the wrapped exporter.
"""
import logging

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter

from ._base import Tracker, headline

INPUT_KEYS = ("gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens")
OUTPUT_KEYS = ("gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens")
CACHE_READ_KEYS = ("gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.cache_read_input_tokens")
CACHE_WRITE_KEYS = (
    "gen_ai.usage.cache_write.input_tokens", "gen_ai.usage.cache_creation.input_tokens",
    "gen_ai.usage.cache_creation_input_tokens",
)
MODEL_KEYS = ("gen_ai.response.model", "gen_ai.request.model")
PROVIDER_KEYS = ("gen_ai.provider.name", "gen_ai.system", "llm.provider", "llm.system")
OI_KIND_KEY = "openinference.span.kind"
OI_INPUT_KEYS = ("llm.token_count.prompt",)
OI_OUTPUT_KEYS = ("llm.token_count.completion",)
OI_CACHE_READ_KEYS = ("llm.token_count.prompt_details.cache_read",)
OI_CACHE_WRITE_KEYS = ("llm.token_count.prompt_details.cache_write",)
OI_MODEL_KEYS = ("llm.response.model_name", "llm.model_name", "llm.request.model_name")
CLOUD_PROVIDERS = ("aws", "azure", "gcp")
OPERATION_KEY = "gen_ai.operation.name"
# Operations whose span is one model call. Others (invoke_agent, invoke_workflow, unknown names) may sum several calls.
SINGLE_CALL_OPERATIONS = ("chat", "text_completion", "generate_content")
MARKER = "saef.co2e_g"
# Spans that repeat the token usage of the model calls below them, so counting them would count those calls twice,
# as (provider, gen_ai.operation.name), or the span name for a span without an operation name.
# Strands Agents puts its Agent's accumulated usage, which grows with every invocation of the same Agent, on the
# container span as well as each call's own usage on the chat span (end_agent_span in strands/telemetry/tracer.py).
# Google ADK's legacy telemetry schema (ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN=1) writes each call's usage on its
# call_llm span as well as on the generate_content span below it, and on call_llm alone when a before_model_callback
# answered without calling the model (trace_call_llm in google/adk/telemetry/tracing.py).
AGGREGATING_SPANS = {
    ("strands-agents", op) for op in ("invoke_agent", "invoke_swarm", "invoke_graph", "bidi_session")
} | {("gcp.vertex.agent", "call_llm")}

logger = logging.getLogger(__name__)


def _first(attrs, keys):
    for k in keys:
        v = attrs.get(k)
        if v is not None:
            return v
    return None


def _count(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0


# OpenInference spec/spans/llm.md lines 98-101: prompt_details.* are sub-counts of llm.token_count.prompt, and
# instrumentations fold cache tokens into it, so cached input is handled as for the GenAI conventions.
def _keys(attrs):
    if attrs.get(OI_KIND_KEY) == "LLM" and _first(attrs, MODEL_KEYS) is None:
        return OI_MODEL_KEYS, OI_INPUT_KEYS, OI_OUTPUT_KEYS, OI_CACHE_READ_KEYS, OI_CACHE_WRITE_KEYS
    return MODEL_KEYS, INPUT_KEYS, OUTPUT_KEYS, CACHE_READ_KEYS, CACHE_WRITE_KEYS


def usage_from_attributes(attrs, input_includes_cache=True):
    """(model, uncached_input, cached_input, output) from span attributes, or None without a model or tokens.

    GenAI names are read first: the current names, then the older prompt/completion names that some instrumentations
    still write. A span without a GenAI model whose openinference.span.kind is LLM is read with the OpenInference
    names instead. Both conventions count cache reads and writes inside the input total, so cache reads are
    subtracted from it. With input_includes_cache=False the input total is taken as uncached and cache writes are
    added to it."""
    model_keys, input_keys, output_keys, read_keys, write_keys = _keys(attrs)
    model = _first(attrs, model_keys)
    inp, out = _count(_first(attrs, input_keys)), _count(_first(attrs, output_keys))
    read = _count(_first(attrs, read_keys))
    if input_includes_cache:
        read = min(read, inp)
        inp -= read
    else:
        inp += _count(_first(attrs, write_keys))
    if not isinstance(model, str) or not model or inp + read + out <= 0:
        return None
    return model, inp, read, out


def requests_for(attrs):
    """1 when the span is one model call, else None so the default cached-input weight applies."""
    if attrs.get(OI_KIND_KEY) not in (None, "LLM"):
        return None
    op = attrs.get(OPERATION_KEY)
    return 1 if op is None or op in SINGLE_CALL_OPERATIONS else None


def aggregates_child_usage(attrs, name=None):
    """Whether the span's usage repeats that of the model calls below it rather than being one call's own."""
    return (_first(attrs, PROVIDER_KEYS), attrs.get(OPERATION_KEY) or name) in AGGREGATING_SPANS


def input_includes_cache(span):
    """Whether the span's input token count includes cached tokens, as the semantic conventions say it should.

    OpenLIT's Anthropic instrumentation passes Anthropic's input_tokens through, which excludes cache reads and
    writes, so those spans are read the other way. A cache-read count above the input count also means the input
    count excludes the cache."""
    attrs = span.attributes or {}
    scope = span.instrumentation_scope
    if scope is not None and scope.name.startswith("openlit") and _first(attrs, PROVIDER_KEYS) == "anthropic":
        return False
    _, input_keys, _, read_keys, _ = _keys(attrs)
    return _count(_first(attrs, read_keys)) <= _count(_first(attrs, input_keys))


def _cloud_provider(attrs):
    name = _first(attrs, PROVIDER_KEYS)
    if isinstance(name, str):
        head = name.split(".")[0].lower()
        if head in CLOUD_PROVIDERS:
            return head
    return None


def span_attributes(rec):
    """The saef.* attributes for one per-call record from the tracker."""
    attrs = {"saef." + k: v for k, v in headline(rec).items()}
    attrs.update({
        "saef.region": rec["region_id"],
        "saef.model_class": rec["model_class"],
        "saef.version": rec["dataset_version"],
        "saef.estimated": True,
    })
    return attrs


class _EnrichedSpan(ReadableSpan):
    def __init__(self, span, extra):
        super().__init__(
            name=span.name, context=span.context, parent=span.parent, resource=span.resource,
            attributes={**(span.attributes or {}), **extra}, events=span.events, links=span.links, kind=span.kind,
            status=span.status, start_time=span.start_time, end_time=span.end_time,
            instrumentation_scope=span.instrumentation_scope,
        )
        self._dropped = tuple(getattr(span, k, 0) for k in ("dropped_attributes", "dropped_events", "dropped_links"))

    @property
    def dropped_attributes(self):
        return self._dropped[0]

    @property
    def dropped_events(self):
        return self._dropped[1]

    @property
    def dropped_links(self):
        return self._dropped[2]


class SaefSpanExporter(SpanExporter):
    """Wraps a SpanExporter and adds saef.* estimate attributes to every span with a model and token usage.

    Spans written with the OpenInference conventions are read when openinference.span.kind is LLM and no GenAI model
    is present; GenAI attributes win when both are on a span. Other OpenInference span kinds pass through.

    region defaults to env SAEF_REGION, then 'global-average'. A span's own cloud.region attribute is used when SAEF
    knows it (the cloud provider is taken from gen_ai.provider.name, for example aws.bedrock), otherwise the default.
    The resource's cloud.region is not used, because it says where your service runs, not where the model runs.
    Spans without usage, or for models out of scope, pass through unchanged. Spans that already carry saef.co2e_g are
    not estimated again. The spans in saef.integrations.otel.AGGREGATING_SPANS, which repeat the usage of the model
    calls below them (Strands Agents' invoke_agent, Google ADK's legacy call_llm), are skipped. Any other parent span that your instrumentations give usage of its own
    is counted as well as its children.

    input_includes_cache(span) says whether a span's input token count includes cached tokens. The default follows the
    semantic conventions, with the exceptions in saef.integrations.otel.input_includes_cache.

    A model-call span (gen_ai.operation.name chat, text_completion or generate_content, none, or OpenInference kind LLM)
    is one request, so its cached input is weighted with O = the span's own output tokens (requests=1). A span with
    another operation, for example invoke_agent, can sum several calls and keeps the default cached-input weight."""

    def __init__(self, exporter, region=None, log_path=None, input_includes_cache=input_includes_cache):
        self._exporter = exporter
        self._includes_cache = input_includes_cache
        self._tracker = Tracker(region=region, log_path=log_path)

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()

    def _enrich(self, span):
        attrs = span.attributes or {}
        if MARKER in attrs or aggregates_child_usage(attrs, span.name):
            return span
        usage = usage_from_attributes(attrs, self._includes_cache(span))
        if usage is None:
            return span
        model, inp, cached, out = usage
        region = attrs.get("cloud.region")
        region = region if isinstance(region, str) and region else None
        ctx = span.context
        rec = self._tracker.record(
            model, inp, out, cached, region=region, provider=_cloud_provider(attrs) if region else None,
            requests=requests_for(attrs),
            extra={"trace_id": format(ctx.trace_id, "032x"), "span_id": format(ctx.span_id, "016x")} if ctx else None,
        )
        if rec is None:
            return span
        return _EnrichedSpan(span, span_attributes(rec))

    def _safe_enrich(self, span):
        try:
            return self._enrich(span)
        except Exception:
            logger.exception("saef: could not estimate span %r, exported unchanged", getattr(span, "name", None))
            return span

    def export(self, spans):
        return self._exporter.export([self._safe_enrich(s) for s in spans])

    def shutdown(self):
        self._exporter.shutdown()

    def force_flush(self, timeout_millis=30000):
        return self._exporter.force_flush(timeout_millis)
