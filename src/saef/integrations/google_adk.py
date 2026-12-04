"""Google ADK plugin that estimates carbon and water for every model call.

    from google.adk.apps.app import App
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from saef.integrations.google_adk import SaefPlugin

    plugin = SaefPlugin(region="eu-west-1")
    app = App(name="my-app", root_agent=agent, plugins=[plugin])
    runner = Runner(app=app, session_service=InMemorySessionService())
    ...
    plugin.totals()

A plugin is application-wide, so one instance counts every agent in the tree. LlmAgent(after_model_callback=...)
would have to be repeated on each agent.
"""
import logging

from google.adk.plugins.base_plugin import BasePlugin

from ._base import Tracker

logger = logging.getLogger(__name__)


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0


class SaefPlugin(BasePlugin):
    """Records one estimate per completed model call, from the LlmResponse that ADK hands after_model_callback.

    region defaults to env SAEF_REGION, then 'global-average'. ADK normalizes every backend, Gemini, Anthropic,
    LiteLLM and OpenAI, into the Gemini usage shape, and reads it as ADK's own telemetry does
    (`TokenUsage.from_usage_metadata` in google/adk/telemetry/_token_usage.py): input is
    prompt_token_count plus tool_use_prompt_token_count, output is candidates_token_count plus
    thoughts_token_count, and cached_content_token_count is a breakdown of prompt_token_count, so it gets the cache
    credit and is not added on top. Cache writes are part of prompt_token_count too and count as ordinary uncached
    input. total_token_count is never used, because it is the model's own sum.

    A streamed fragment (partial) and a response without usage are not counted, so a streamed call is counted once,
    on the complete response that carries the whole call's usage. A response without model_version is counted in
    totals()["skipped_calls"]. A call answered by a before_model_callback never reaches this plugin and is not
    counted. An error while estimating is logged and never fails the model call, which it otherwise would: ADK
    re-raises a plugin error as a RuntimeError."""

    def __init__(self, region=None, log_path=None, name="saef"):
        super().__init__(name=name)
        self._tracker = Tracker(region=region, log_path=log_path)

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()

    async def after_model_callback(self, *, callback_context, llm_response):
        try:
            self._record(llm_response)
        except Exception:
            logger.exception("saef: could not estimate a Google ADK model call")
        return None

    def _record(self, llm_response):
        if llm_response.partial:
            return
        usage = llm_response.usage_metadata
        if usage is None:
            return
        inp = _num(usage.prompt_token_count) + _num(usage.tool_use_prompt_token_count)
        out = _num(usage.candidates_token_count) + _num(usage.thoughts_token_count)
        cached = min(_num(usage.cached_content_token_count), inp)
        if inp + out <= 0:
            return
        model = llm_response.model_version
        if not isinstance(model, str) or not model:
            self._tracker.skip()
            return
        self._tracker.record(model, inp - cached, out, cached)
