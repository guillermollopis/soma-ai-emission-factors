"""Strands Agents hook that estimates carbon and water for every model call.

    from saef.integrations.strands import SaefHooks
    from strands import Agent

    hooks = SaefHooks(region="eu-west-1")
    agent = Agent(model=BedrockModel(model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0"), hooks=[hooks])
    agent("...")
    hooks.totals()

agent.add_hook(hooks.record, AfterModelCallEvent) registers it on an agent you already built. In a Swarm or a Graph,
pass it to each Agent: Strands fires model call events on the agents, never on the orchestrator.

Use this or saef.integrations.otel.SaefSpanExporter, not both, or every call is counted twice. The exporter does
read Strands' chat spans correctly, and skips the invoke_agent span, whose usage is the Agent's accumulated total.
"""
import logging

from strands.hooks import AfterModelCallEvent, MultiAgentInitializedEvent

from ._base import Tracker

logger = logging.getLogger(__name__)


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0


def total_prompt_tokens(usage):
    """Every input token the model processed, cached ones included, by Strands' own rule.

    Providers differ on whether inputTokens already holds the cache counts, and Strands passes each provider's
    numbers through unchanged, so the totals say which: inputTokens + outputTokens == totalTokens means the cache
    counts are already inside inputTokens, otherwise they are added to it (`_total_prompt_tokens` in
    strands/telemetry/metrics.py, and the Usage docstring in strands/types/event_loop.py)."""
    inp, out = _num(usage.get("inputTokens")), _num(usage.get("outputTokens"))
    if inp + out == _num(usage.get("totalTokens")):
        return inp
    return inp + _num(usage.get("cacheReadInputTokens")) + _num(usage.get("cacheWriteInputTokens"))


def _model_id(model):
    try:
        config = model.get_config()
    except Exception:
        return None
    model_id = config.get("model_id") if isinstance(config, dict) else getattr(config, "model_id", None)
    return model_id if isinstance(model_id, str) and model_id else None


class SaefHooks:
    """A Strands HookProvider that records one estimate per AfterModelCallEvent, which Strands fires once per call
    to the model, a retried attempt that reported usage included, because that attempt was billed.

    region defaults to env SAEF_REGION, then 'global-average'. The usage is the one Strands attaches to the
    assistant message it hands the hook, in the provider's own shape, so the cache counts are added to the input
    total only when they are not already inside it. Cache reads get the cache credit, cache writes count as ordinary
    uncached input, and reasoning is inside outputTokens. The model is the model's own model_id.

    A call that failed and a call a BeforeModelCallEvent hook cancelled are not counted. A call that reported no
    token usage, and a call whose model has no model_id, such as a SageMaker endpoint, are counted in
    totals()["skipped_calls"]. Registered on a Swarm or a Graph it counts nothing and logs a warning saying so. Agent.structured_output(),
    conversation compression and Model.summarize() do not fire the event, so their calls are not counted at all; and
    with a ModelRouter, agent.model names the first candidate rather than the model that ran."""

    def __init__(self, region=None, log_path=None):
        self._tracker = Tracker(region=region, log_path=log_path)

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()

    def register_hooks(self, registry, **kwargs):
        registry.add_callback(AfterModelCallEvent, self.record)
        registry.add_callback(MultiAgentInitializedEvent, self._on_orchestrator)

    def _on_orchestrator(self, event):
        logger.warning("saef: SaefHooks on a %s counts nothing, because Strands fires model call events on each "
                       "Agent; pass it in hooks=[...] of every Agent instead", type(event.source).__name__)

    # Strands awaits the hooks inside the model call's own try, so an error here would look like a model error.
    def record(self, event: AfterModelCallEvent) -> None:
        try:
            self._record(event)
        except Exception:
            logger.exception("saef: could not estimate a Strands model call")

    def _record(self, event):
        if event.stop_response is None:
            return
        usage = (event.stop_response.message.get("metadata") or {}).get("usage")
        if not usage:
            return
        inp, out = total_prompt_tokens(usage), _num(usage.get("outputTokens"))
        cached = min(_num(usage.get("cacheReadInputTokens")), inp)
        model = _model_id(getattr(event.agent, "model", None))
        if inp + out <= 0 or model is None:
            self._tracker.skip()
            return
        self._tracker.record(model, inp - cached, out, cached, requests=1)
