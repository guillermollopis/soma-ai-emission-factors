"""DSPy usage tracker that estimates carbon and water for every LM call.

    import dspy
    from saef.integrations.dspy import SaefUsageTracker

    tracker = SaefUsageTracker(region="eu-west-1")
    with dspy.context(usage_tracker=tracker):
        program(question="...")
    tracker.totals()

dspy.configure(usage_tracker=tracker) sets it for the whole process instead.
"""
import logging

from dspy.utils.usage_tracker import UsageTracker

from .. import SaefError
from ._base import Tracker
from .openai import usage_from_response

logger = logging.getLogger(__name__)


class _Entries(list):
    def __init__(self, record):
        super().__init__()
        self._record = record

    def append(self, entry):
        super().append(entry)
        self._record(entry)

    def extend(self, entries):
        for entry in entries:
            self.append(entry)


# dspy.track_usage() rolls a child tracker up with parent.usage_data[lm].extend(entries), not add_usage, so the
# estimate is made where entries land in usage_data.
class _UsageData(dict):
    def __init__(self, record):
        super().__init__()
        self._record = record

    def __missing__(self, lm):
        return self.setdefault(lm, _Entries(lambda entry: self._record(lm, entry)))


class SaefUsageTracker(UsageTracker):
    """A dspy UsageTracker that also records one SAEF estimate per usage entry DSPy adds, which is one per LM call,
    including usage that a nested dspy.track_usage() block rolls up into it. Calls answered from DSPy's cache add no
    usage and are not counted.

    region defaults to env SAEF_REGION, then 'global-average'. The model is the LM's model string, for example
    "openai/gpt-4o-mini". DSPy reports usage in the OpenAI shape: prompt_tokens includes
    prompt_tokens_details.cached_tokens, which get the cache credit, and completion_tokens includes reasoning
    tokens. Entries without token usage are not counted.

    Each entry is weighted as one request (requests=1). An entry DSPy built from several requests (a retried attempt,
    or a direct lm(prompt, n=k) call) therefore gets a higher cached-input weight than k separate requests would."""

    def __init__(self, region=None, log_path=None):
        super().__init__()
        self._tracker = Tracker(region=region, log_path=log_path)
        self.usage_data = _UsageData(self._record)

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()
        self.usage_data.clear()

    # dspy.Parallel deep-copies the context's usage tracker into each worker thread and drops the copies afterwards,
    # so a copy would lose those calls, and the lock in Tracker cannot be copied.
    def __deepcopy__(self, memo):
        return self

    # DSPy calls add_usage on the success path without a try, so an error here would fail the user's LM call.
    def _record(self, lm, entry):
        try:
            _, inp, cached, out = usage_from_response({"model": lm, "usage": entry})
            if inp + cached + out > 0:
                self._tracker.record(lm, inp, out, cached, requests=1)
        except SaefError:
            pass
        except Exception:
            logger.exception("saef: could not estimate DSPy usage for %r", lm)
