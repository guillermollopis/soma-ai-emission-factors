"""DSPy usage tracker that estimates carbon and water for every LM call.

    import dspy
    from saef.integrations.dspy import SaefUsageTracker

    tracker = SaefUsageTracker(region="eu-west-1")
    with dspy.context(usage_tracker=tracker):
        program(question="...")
    tracker.totals()

dspy.configure(usage_tracker=tracker) sets it for the whole process instead.
"""
from dspy.utils.usage_tracker import UsageTracker

from .. import SaefError
from ._base import Tracker
from .openai import usage_from_response


class SaefUsageTracker(UsageTracker):
    """A dspy UsageTracker that also records one SAEF estimate per usage entry DSPy adds, which is one per provider
    call. Calls answered from DSPy's cache add no usage and are not counted.

    region defaults to env SAEF_REGION, then 'global-average'. The model is the LM's model string, for example
    "openai/gpt-4o-mini". DSPy reports usage in the OpenAI shape: prompt_tokens includes
    prompt_tokens_details.cached_tokens, which get the cache credit, and completion_tokens includes reasoning
    tokens. Entries without token usage are not counted."""

    def __init__(self, region=None, log_path=None):
        super().__init__()
        self._tracker = Tracker(region=region, log_path=log_path)

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()
        self.usage_data.clear()

    # dspy.Parallel deep-copies the context's usage tracker into each worker thread and drops the copies afterwards,
    # so a copy would lose those calls, and the lock in Tracker cannot be copied.
    def __deepcopy__(self, memo):
        return self

    def add_usage(self, lm, usage_entry):
        super().add_usage(lm, usage_entry)
        try:
            _, inp, cached, out = usage_from_response({"model": lm, "usage": usage_entry})
        except SaefError:
            return
        if inp + cached + out > 0:
            self._tracker.record(lm, inp, out, cached)
