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


def usage_split(usage):
    """(uncached_input, cached_input, output) from ADK's usage metadata.

    Input is prompt_token_count plus tool_use_prompt_token_count, and cached_content_token_count is a breakdown of
    the prompt count. Gemini and ADK's Anthropic backend keep thoughts_token_count apart from candidates_token_count,
    but ADK's OpenAI and LiteLLM backends put the reasoning count there while candidates_token_count, OpenAI's
    completion_tokens, already includes it (google/adk/integrations/openai/_openai_llm.py says so); total_token_count
    tells the two apart, as Strands' rule does for cache counts."""
    inp = _num(usage.prompt_token_count) + _num(usage.tool_use_prompt_token_count)
    candidates, thoughts = _num(usage.candidates_token_count), _num(usage.thoughts_token_count)
    out = candidates if thoughts and _num(usage.total_token_count) == inp + candidates else candidates + thoughts
    cached = min(_num(usage.cached_content_token_count), inp)
    return inp - cached, cached, out


class SaefPlugin(BasePlugin):
    """Records one estimate per completed model call, from the LlmResponse that ADK hands after_model_callback.

    region defaults to env SAEF_REGION, then 'global-average'. ADK normalizes every backend, Gemini, Anthropic,
    LiteLLM and OpenAI, into the Gemini usage shape, read as in usage_split: input is prompt_token_count plus
    tool_use_prompt_token_count, cached_content_token_count is a breakdown of the prompt count, so it gets the cache
    credit and is not added on top, and cache writes are part of the prompt count and count as ordinary uncached
    input. Output is candidates_token_count plus thoughts_token_count, except where total_token_count shows that the
    reasoning is already inside candidates_token_count, as from ADK's OpenAI and LiteLLM backends. The model is the
    response's model_version, else the model the request named (ADK's OpenAI chat backend sets no model_version).

    One model call is counted once. Streamed fragments (partial) are never counted. Usage is cumulative within a call,
    and a call can hand over more than one complete response (with ADK_DISABLE_PROGRESSIVE_SSE_STREAMING each text
    run and each function call is a complete response carrying the call's usage so far, and LiteLLM splits text and
    tool calls into two), so the first complete response with usage is counted and the call's later ones are not.
    A call that ends with no usage at all is counted in totals()["skipped_calls"] when the run ends, as is a call
    with no model name. On a live (bidi) connection every response that carries usage is counted. A call answered
    by a before_model_callback never reaches this plugin and is not counted. An error while estimating is logged and
    never fails the model call, which it otherwise would: ADK re-raises a plugin error as a RuntimeError."""

    def __init__(self, region=None, log_path=None, name="saef"):
        super().__init__(name=name)
        self._tracker = Tracker(region=region, log_path=log_path)
        # invocation id -> {id(event actions): [event actions, state, requested model]}, where state is None before
        # a response, False after one without usage and True once counted. ADK gives the callbacks of one model call
        # the same EventActions object, which is held here so its id is not reused before the run ends.
        self._calls = {}

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()

    def _call(self, callback_context):
        actions = callback_context.actions
        calls = self._calls.setdefault(callback_context.invocation_id, {})
        return calls.setdefault(id(actions), [actions, None, None])

    async def before_model_callback(self, *, callback_context, llm_request):
        try:
            self._call(callback_context)[2] = llm_request.model
        except Exception:
            logger.exception("saef: could not read a Google ADK model request")
        return None

    async def after_model_callback(self, *, callback_context, llm_response):
        try:
            self._record(callback_context, llm_response)
        except Exception:
            logger.exception("saef: could not estimate a Google ADK model call")
        return None

    async def after_run_callback(self, *, invocation_context):
        self._finish(invocation_context)

    async def on_run_error_callback(self, *, invocation_context, error):
        self._finish(invocation_context)

    def _finish(self, invocation_context):
        try:
            calls = self._calls.pop(invocation_context.invocation_id, {})
            for _ in range(sum(state is False for _, state, _ in calls.values())):
                self._tracker.skip()
        except Exception:
            logger.exception("saef: could not close a Google ADK run")

    def _record(self, callback_context, llm_response):
        if llm_response.partial:
            return
        usage = llm_response.usage_metadata
        inp, cached, out = usage_split(usage) if usage is not None else (0, 0, 0)
        requested = None
        if not llm_response.live_session_id:
            call = self._call(callback_context)
            if call[1]:
                return
            call[1] = inp + cached + out > 0
            requested = call[2]
        if inp + cached + out <= 0:
            return
        model = llm_response.model_version or requested
        if not isinstance(model, str) or not model:
            self._tracker.skip()
            return
        self._tracker.record(model, inp, out, cached, requests=1)
