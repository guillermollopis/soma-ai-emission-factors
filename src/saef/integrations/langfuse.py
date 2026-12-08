"""Langfuse helper that attaches SAEF carbon, energy and water estimates to a trace or observation as numeric scores.

    from langfuse import get_client
    from saef.integrations.langfuse import SaefLangfuse

    saef_lf = SaefLangfuse(region="eu-west-1")
    with get_client().start_as_current_observation(as_type="generation", name="chat", model="gpt-4o-mini"):
        resp = client.chat.completions.create(...)
        saef_lf.score_response(resp)  # scores the current observation
    saef_lf.totals()

Uses the Langfuse Python SDK v3 or later (create_score and score_current_span). The SDK is imported only when no
client is passed.
"""
from ._base import Tracker, headline
from .openai import usage_from_response

PREFIX = "saef_"


class SaefLangfuse:
    """region defaults to env SAEF_REGION, then 'global-average'. client defaults to langfuse.get_client().

    Each call records the estimate and creates the numeric scores saef_co2e_g, saef_co2e_g_high, saef_energy_kwh and
    saef_water_l (energy and water only when the estimate has them). With trace_id the scores go to that trace, or to
    observation_id within it. Without trace_id they go to the observation that is active in the current context.
    Each score carries the region, model class, dataset version and the word "estimate" in its comment and metadata."""

    def __init__(self, client=None, region=None, log_path=None):
        self._client = client
        self._tracker = Tracker(region=region, log_path=log_path)

    @property
    def client(self):
        if self._client is None:
            from langfuse import get_client

            self._client = get_client()
        return self._client

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()

    def score(self, model, input_tokens, output_tokens, cached_input_tokens=0, trace_id=None, observation_id=None,
              region=None, cost=None, requests=None):
        """Estimate one call and attach it. Returns the per-call dict, or None (and no scores) if out of scope.

        requests is the number of model calls the counts cover. With an observation_id it defaults to 1, a generation
        being one call. For a trace, or the current span, the counts may sum several calls, so without requests the
        default cached-input weight applies: pass the call count when you have it."""
        if observation_id and not trace_id:
            raise ValueError("observation_id needs trace_id")
        rec = self._tracker.record(
            model, input_tokens, output_tokens, cached_input_tokens, region=region, cost=cost,
            requests=requests if requests is not None else (1 if observation_id else None),
            extra={"trace_id": trace_id, "observation_id": observation_id},
        )
        if rec is None:
            return None
        comment = f"Estimate, not a measurement: SAEF v{rec['dataset_version']}, region {rec['region_id']}, class {rec['model_class']}"
        meta = {"region": rec["region_id"], "model_class": rec["model_class"], "dataset_version": rec["dataset_version"],
                "estimated": True}
        for k, v in headline(rec).items():
            kw = dict(name=PREFIX + k, value=float(v), data_type="NUMERIC", comment=comment, metadata=meta)
            if trace_id:
                self.client.create_score(trace_id=trace_id, observation_id=observation_id, **kw)
            else:
                self.client.score_current_span(**kw)
        return rec

    def score_response(self, resp, trace_id=None, observation_id=None, region=None, model=None):
        """Same as score() with the model and token usage read from an OpenAI or Anthropic response object or dict.
        One response is one call, so requests is 1."""
        m, inp, cached, out = usage_from_response(resp)
        return self.score(model or m, inp, out, cached, trace_id=trace_id, observation_id=observation_id, region=region, requests=1)
