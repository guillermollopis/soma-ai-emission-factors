"""CrewAI event listener that estimates carbon and water for every LLM call.

    from crewai.events import crewai_event_bus
    from saef.integrations.crewai import SaefEventListener

    listener = SaefEventListener(region="eu-west-1")
    crew.kickoff()
    crewai_event_bus.flush()
    listener.totals()

CrewAI runs event handlers in a thread pool, so flush the event bus before reading the totals.
"""
from crewai.events import BaseEventListener, LLMCallCompletedEvent
from crewai.types.usage_metrics import UsageMetrics

from ._base import Tracker


class SaefEventListener(BaseEventListener):
    """Records one estimate per LLMCallCompletedEvent, from the event's model and usage. Creating the listener
    registers it on the CrewAI event bus.

    region defaults to env SAEF_REGION, then 'global-average'. Usage is normalized with CrewAI's own
    UsageMetrics.from_provider_dict, which puts cache reads and cache writes inside prompt_tokens for every provider
    and reasoning inside completion_tokens. cached_prompt_tokens (cache reads) get the cache credit. Calls without a
    model or without token usage are not counted."""

    def __init__(self, region=None, log_path=None):
        self._tracker = Tracker(region=region, log_path=log_path)
        super().__init__()

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()

    def setup_listeners(self, crewai_event_bus):
        @crewai_event_bus.on(LLMCallCompletedEvent)
        def _record(source, event):
            self._record(event)

    def _record(self, event):
        usage = UsageMetrics.from_provider_dict(event.usage)
        if not event.model or usage is None:
            return
        inp, out = usage.prompt_tokens, usage.completion_tokens
        cached = min(usage.cached_prompt_tokens, inp)
        if inp + out <= 0:
            return
        self._tracker.record(event.model, inp - cached, out, cached, extra={"call_id": event.call_id}, requests=1)
