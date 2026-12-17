"""smolagents step callback that estimates carbon and water for every model call.

    from saef.integrations.smolagents import SaefStepCallback
    from smolagents import CodeAgent, OpenAIModel
    from smolagents.memory import MemoryStep

    callback = SaefStepCallback(region="eu-west-1")
    agent = CodeAgent(tools=[], model=OpenAIModel("gpt-4o"), step_callbacks={MemoryStep: callback})
    agent.run("...")
    callback.totals()

Registering under MemoryStep covers action steps and planning steps, because smolagents walks the step class's MRO
when it looks callbacks up. A managed agent is a separate agent with its own step_callbacks, so pass the same
callback to each agent you want counted.
"""
import logging

from smolagents.memory import ActionStep, PlanningStep
from smolagents.utils import AgentMaxStepsError

from .. import SaefError
from ._base import Tracker
from .openai import usage_from_response

logger = logging.getLogger(__name__)


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0


class SaefStepCallback:
    """Records one estimate per model call: smolagents stores one model call's usage on each action step and each
    planning step, and a run's totals are the sum over those steps, so nothing aggregates them again.

    region defaults to env SAEF_REGION, then 'global-average'. smolagents' own TokenUsage has only input_tokens and
    output_tokens, with no cache count, so the provider's own response is read first: a step whose
    model_output_message carries the raw response (every API model that is not streamed) is read with
    saef.integrations.openai.usage_from_response, which knows for each provider whether the input count includes
    cache reads. The step's TokenUsage is the fallback, and it gets no cache credit. The model is the served model id
    from the raw response, falling back to the agent's model_id. Task steps, final answer steps and an action step
    whose model call failed made no completed model call and are not counted. A planning step, or an action step
    with a model output, whose call reported no tokens, as a model that sets no token_usage or a stream without a
    usage chunk does, is counted in totals()["skipped_calls"], as is a step with usage but no model name anywhere."""

    def __init__(self, region=None, log_path=None):
        self._tracker = Tracker(region=region, log_path=log_path)

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()

    # smolagents calls step callbacks inside the agent run, so an error here would end the user's run.
    def __call__(self, memory_step, agent=None, **kwargs):
        try:
            self._record(memory_step, agent)
        except Exception:
            logger.exception("saef: could not estimate smolagents step %r", type(memory_step).__name__)

    def _record(self, step, agent):
        if not isinstance(step, (ActionStep, PlanningStep)):
            return
        usage = step.token_usage
        called = (isinstance(step, PlanningStep) or step.model_output_message is not None
                  or isinstance(step.error, AgentMaxStepsError))
        if usage is None and not called:
            return
        model_id = getattr(getattr(agent, "model", None), "model_id", None)
        raw = getattr(step.model_output_message, "raw", None)
        model, inp, cached, out = None, _num(getattr(usage, "input_tokens", 0)), 0, _num(getattr(usage, "output_tokens", 0))
        if raw is not None:
            try:
                model, inp, cached, out = usage_from_response(raw)
            except SaefError:
                pass
        model = model or model_id
        if inp + cached + out <= 0 or not isinstance(model, str) or not model:
            self._tracker.skip()
            return
        extra = {"step_number": step.step_number} if isinstance(step, ActionStep) else None
        self._tracker.record(model, inp, out, cached, extra=extra, requests=1)
