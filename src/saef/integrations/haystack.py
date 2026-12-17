"""Haystack 2.x component that estimates carbon and water for the replies of the generator before it.

    from haystack import Pipeline
    from haystack.components.generators.chat import OpenAIChatGenerator
    from saef.integrations.haystack import SaefTracker

    pipe = Pipeline()
    pipe.add_component("llm", OpenAIChatGenerator(model="gpt-4o-mini"))
    pipe.add_component("saef", SaefTracker(region="eu-west-1"))
    pipe.connect("llm.replies", "saef.replies")
    result = pipe.run({"llm": {"messages": [...]}})
    result["saef"]["saef"]
    pipe.get_component("saef").totals()

For text generators such as OpenAIGenerator, also connect "llm.meta" to "saef.meta".
"""
from typing import Any, Dict, List, Optional, Union

from haystack import component
from haystack.dataclasses import ChatMessage

from .. import SaefError
from ._base import Tracker
from .openai import usage_from_response


@component
class SaefTracker:
    """Pass-through component. Takes the replies of a ChatGenerator, or the replies and meta of a text Generator,
    and outputs the replies unchanged plus one SAEF estimate dict per model call that has a model name and token usage (n > 1 gives several replies and one dict).
    Each reply is one model call, so cached input is weighted with O = its own output tokens (requests=1).

    region defaults to env SAEF_REGION, then 'global-average'. Usage is read from meta["usage"], either OpenAI style
    (prompt_tokens, completion_tokens) or Anthropic style (input_tokens, output_tokens), and the model from
    meta["model"]. Replies without a model name or without token usage are not counted. With n > 1 OpenAI-style
    generators put the whole call's usage on every reply, so replies with the same model and usage and different
    meta["index"] are one call and are counted once."""

    def __init__(self, region: Optional[str] = None, log_path: Optional[str] = None):
        self._tracker = Tracker(region=region, log_path=log_path)

    def totals(self) -> Dict[str, Any]:
        return self._tracker.totals()

    def reset(self) -> None:
        self._tracker.reset()

    @component.output_types(replies=List[Union[ChatMessage, str]], saef=List[Dict[str, Any]])
    def run(self, replies: List[Union[ChatMessage, str]], meta: Optional[List[Dict[str, Any]]] = None):
        records = []
        calls = []
        for i, reply in enumerate(replies):
            m = reply.meta if isinstance(reply, ChatMessage) else (meta[i] if meta and i < len(meta) else None)
            m = m or {}
            if self._is_extra_choice(calls, m):
                continue
            rec = self._record(m)
            if rec is not None:
                records.append(rec)
        return {"replies": replies, "saef": records}

    @staticmethod
    def _is_extra_choice(calls, meta):
        index = meta.get("index")
        if not meta.get("usage") or not isinstance(index, int):
            return False
        for model, usage, seen in calls:
            if model == meta.get("model") and usage == meta["usage"] and index not in seen:
                seen.add(index)
                return True
        calls.append((meta.get("model"), meta["usage"], {index}))
        return False

    def _record(self, meta):
        model = meta.get("model")
        if not model or not meta.get("usage"):
            return None
        try:
            _, inp, cached, out = usage_from_response({"model": model, "usage": meta["usage"]})
        except SaefError:
            return None
        if inp + cached + out <= 0:
            return None
        return self._tracker.record(model, inp, out, cached, requests=1)
