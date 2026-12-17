"""AutoGen log handler that estimates carbon and water for every model call.

    import logging

    from autogen_core import EVENT_LOGGER_NAME
    from saef.integrations.autogen import SaefLogHandler

    handler = SaefLogHandler(region="eu-west-1")
    events = logging.getLogger(EVENT_LOGGER_NAME)
    events.addHandler(handler)
    events.setLevel(logging.INFO)
    ...
    handler.totals()

AutoGen's model clients log one LLMCallEvent per call on that logger, so the handler counts every client, every
agent and every team without wrapping anything.
"""
import logging

from autogen_core.logging import LLMCallEvent, LLMStreamEndEvent

from .. import SaefError
from ._base import Tracker
from .openai import usage_from_response

logger = logging.getLogger(__name__)


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0


class SaefLogHandler(logging.Handler):
    """Records one estimate per AutoGen LLMCallEvent or LLMStreamEndEvent, which the model clients log once per
    call to the provider. A call answered by ChatCompletionCache logs no event and is not counted.

    region defaults to env SAEF_REGION, then 'global-average'. AutoGen's own RequestUsage holds only prompt_tokens
    and completion_tokens, with no cache count and the provider's own semantics (OpenAI's prompt_tokens includes
    cache reads, Anthropic's input_tokens excludes them), so the provider's response, which a non-streamed call puts
    on the event whole, is read instead: cache reads get the cache credit, Anthropic and Bedrock cache writes are
    added back to the input, and the model is the served model id. The event's own counts are the fallback, for a
    client whose response carries no usage block of its own, such as Ollama, and they get no cache credit.

    A streamed call logs an LLMStreamEndEvent whose response is AutoGen's own CreateResult, which has no model
    field, and AutoGen does not pass the model to the event either, so streamed calls are counted in
    totals()["skipped_calls"] rather than guessed. AssistantAgent streams only with model_client_stream=True. Each
    event is one call to the provider, so an event without token usage, which is what an OpenAI stream reports
    unless include_usage is set, is counted in totals()["skipped_calls"] too."""

    def __init__(self, region=None, log_path=None):
        super().__init__(level=logging.INFO)
        self._tracker = Tracker(region=region, log_path=log_path)

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()

    # A handler runs inside logger.info() inside the model client, so an error here would fail the user's call.
    def emit(self, record):
        event = record.msg
        if not isinstance(event, (LLMCallEvent, LLMStreamEndEvent)):
            return
        try:
            self._record(event)
        except Exception:
            logger.exception("saef: could not estimate AutoGen %r event", type(event).__name__)

    def _record(self, event):
        response = event.kwargs.get("response")
        model, inp, cached, out = None, _num(event.prompt_tokens), 0, _num(event.completion_tokens)
        try:
            model, inp, cached, out = usage_from_response(response)
        except SaefError:
            if isinstance(response, dict):
                model = response.get("model")
        if inp + cached + out <= 0 or not isinstance(model, str) or not model:
            self._tracker.skip()
            return
        agent_id = event.kwargs.get("agent_id")
        self._tracker.record(model, inp, out, cached, extra={"agent_id": agent_id} if agent_id else None, requests=1)
