"""Helicone helper that adds SAEF carbon, energy and water estimates to a logged request after the response.

    from saef.integrations.helicone import SaefHelicone, request_id_from_headers

    saef_hc = SaefHelicone(region="eu-west-1")  # reads HELICONE_API_KEY
    raw = client.chat.completions.with_raw_response.create(...)  # OpenAI client pointed at the Helicone gateway
    saef_hc.record_response(raw.parse(), request_id_from_headers(raw.headers))

Helicone-Property-* headers are sent with the request, before the token counts exist, so the estimate is added with
Helicone's REST API instead: PUT /v1/request/{id}/property for each figure (Helicone stores property values as
strings), and with scores=True also POST /v1/request/{id}/score (Helicone accepts integer scores only, so the figures
are sent in micro units). Uses the standard library only.
"""
import json
import os
import urllib.request

from ._base import Tracker, headline
from .openai import usage_from_response

US = "https://api.helicone.ai"
EU = "https://eu.api.helicone.ai"
PREFIX = "saef_"
SCORE_UNITS = {"co2e_g": ("co2e_ug", 1e6), "energy_kwh": ("energy_uwh", 1e9), "water_l": ("water_ul", 1e6)}


def request_id_from_headers(headers):
    """The Helicone request id from the response headers (helicone-id)."""
    return headers.get("helicone-id")


def _send(method, url, body, api_key, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), method=method,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status


class SaefHelicone:
    """region defaults to env SAEF_REGION, then 'global-average'. api_key defaults to env HELICONE_API_KEY. base_url is
    the US API, pass saef.integrations.helicone.EU for the EU region.

    Properties added: saef_co2e_g, saef_co2e_g_high, saef_energy_kwh, saef_water_l (energy and water only when the
    estimate has them), saef_region, saef_model_class, saef_version and saef_estimated. With scores=True, also the
    integer scores saef_co2e_ug, saef_energy_uwh and saef_water_ul. HTTP errors are raised with the counted estimate on the
    exception as saef_record: retry with attach(request_id, err.saef_record), not record()."""

    def __init__(self, api_key=None, region=None, log_path=None, base_url=US, scores=False, timeout=10, send=_send):
        self.api_key = api_key or os.environ.get("HELICONE_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.scores = scores
        self.timeout = timeout
        self._send = send
        self._tracker = Tracker(region=region, log_path=log_path)

    def totals(self):
        return self._tracker.totals()

    def reset(self):
        self._tracker.reset()

    def _call(self, method, request_id, path, body):
        self._send(method, f"{self.base_url}/v1/request/{request_id}/{path}", body, self.api_key, self.timeout)

    def record(self, request_id, model, input_tokens, output_tokens, cached_input_tokens=0, region=None, cost=None, requests=1):
        """Estimate one call and add it to the Helicone request. Returns the per-call dict, or None if out of scope.

        A Helicone request is one model call, so requests is 1. If you pass counts summed over several calls (for
        example an export row), pass their number as requests, or None for the default cached-input weight."""
        if not request_id:
            raise ValueError("request_id is required (the helicone-id response header)")
        if not self.api_key:
            raise ValueError("no Helicone API key: pass api_key= or set HELICONE_API_KEY")
        rec = self._tracker.record(
            model, input_tokens, output_tokens, cached_input_tokens, region=region, cost=cost, requests=requests,
            extra={"helicone_request_id": request_id},
        )
        if rec is None:
            return None
        try:
            self.attach(request_id, rec)
        except Exception as e:
            e.saef_record = rec
            raise
        return rec

    def attach(self, request_id, rec):
        """Send an estimate record() already counted. After an HTTP error, retry with this and the exception's
        saef_record so the call is not counted twice."""
        figures = headline(rec)
        props = {PREFIX + k: repr(float(v)) for k, v in figures.items()}
        props.update({
            PREFIX + "region": rec["region_id"], PREFIX + "model_class": rec["model_class"],
            PREFIX + "version": rec["dataset_version"], PREFIX + "estimated": "true",
        })
        for k, v in props.items():
            self._call("PUT", request_id, "property", {"key": k, "value": v})
        if self.scores:
            scores = {PREFIX + SCORE_UNITS[k][0]: round(v * SCORE_UNITS[k][1]) for k, v in figures.items() if k in SCORE_UNITS}
            self._call("POST", request_id, "score", {"scores": scores})

    def record_response(self, resp, request_id, region=None, model=None):
        """Same as record() with the model and token usage read from an OpenAI or Anthropic response object or dict."""
        m, inp, cached, out = usage_from_response(resp)
        return self.record(request_id, model or m, inp, out, cached, region=region)
