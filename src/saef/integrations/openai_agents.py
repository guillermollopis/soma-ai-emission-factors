"""OpenAI Agents SDK trace processor that estimates carbon and water for every model call.

    from agents import add_trace_processor
    from saef.integrations.openai_agents import SaefTraceProcessor

    processor = SaefTraceProcessor(region="eu-west-1")
    add_trace_processor(processor)
    ...
    processor.totals()
"""
from agents.tracing import TracingProcessor
from agents.tracing.span_data import GenerationSpanData, ResponseSpanData

from ._base import Tracker


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


def _model(data):
    if isinstance(data, GenerationSpanData):
        return data.model
    return getattr(data.response, "model", None)


class SaefTraceProcessor(TracingProcessor):
    """Records one estimate per generation span (Chat Completions and LiteLLM models) and per response span
    (Responses API models), from the span's model and usage.

    region defaults to env SAEF_REGION, then 'global-average'. Usage follows the Responses API: input_tokens
    includes input_tokens_details.cached_tokens, which get the cache credit, and output_tokens includes reasoning
    tokens. Response spans carry the model only when the run keeps trace_include_sensitive_data on (the default), so
    with it off Responses API calls are not estimated and are counted in totals()["skipped_calls"]. Spans without
    token usage are not counted, and nothing is counted when tracing is disabled."""

    def __init__(self, region=None, log_path=None):
        self._tracker = Tracker(region=region, log_path=log_path)

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()

    def on_span_end(self, span):
        data = span.span_data
        if not isinstance(data, (GenerationSpanData, ResponseSpanData)):
            return
        model, usage = _model(data), getattr(data, "usage", None) or {}
        inp, out = _num(usage.get("input_tokens")), _num(usage.get("output_tokens"))
        cached = min(_num((usage.get("input_tokens_details") or {}).get("cached_tokens")), inp)
        if inp + out <= 0:
            return
        if not isinstance(model, str) or not model:
            self._tracker.skip()
            return
        self._tracker.record(
            model, inp - cached, out, cached, extra={"trace_id": span.trace_id, "span_id": span.span_id}, requests=1,
        )

    def on_trace_start(self, trace):
        pass

    def on_trace_end(self, trace):
        pass

    def on_span_start(self, span):
        pass

    def shutdown(self):
        pass

    def force_flush(self):
        pass
