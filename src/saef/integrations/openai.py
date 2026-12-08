"""Estimates from API response objects. Duck-typed, so no SDK import is needed.

Handles OpenAI Chat Completions and Responses, Anthropic Messages, Google Gemini, AWS Bedrock Converse, Mistral and
Cohere v2 chat objects, the usage-bearing stream chunks of OpenAI, Anthropic, Gemini and Bedrock, or the same shapes
as dicts."""
from .. import SaefError, estimate, model_type_for
from ._base import default_region

_AI_SDK = "usage looks like a Vercel AI SDK usage object, not Bedrock Converse, pass its token counts to estimate()"
_NO_MODEL = "response has no model, pass model= (Bedrock Converse, Cohere and Anthropic message_delta responses never carry one)"


def _get(obj, *names):
    if obj is None:
        return None
    for name in names:
        v = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if v is not None:
            return v
    return None


def _n(obj, *names):
    v = _get(obj, *names)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


def _gemini(resp, meta):
    prompt = _n(meta, "prompt_token_count", "promptTokenCount")
    cached = _n(meta, "cached_content_token_count", "cachedContentTokenCount")
    tool = _n(meta, "tool_use_prompt_token_count", "toolUsePromptTokenCount")
    out = _n(meta, "candidates_token_count", "candidatesTokenCount") + _n(meta, "thoughts_token_count", "thoughtsTokenCount")
    return _get(resp, "model_version", "modelVersion"), max(prompt - cached, 0) + tool, cached, out


def usage_from_response(resp):
    """Return (model, uncached_input_tokens, cached_input_tokens, output_tokens) from a response object or dict.

    OpenAI, Mistral and Gemini count cached tokens inside the prompt total. Anthropic and Bedrock report cache reads
    and cache writes beside the input count. Cache writes are treated as ordinary uncached input and only cache reads
    get the cache credit. Gemini thoughts are added to output and tool-use prompt tokens to input, because Gemini
    reports both outside the prompt and candidate counts. Cohere is read from usage.tokens, the tokens the model
    processed, with usage.billed_units as the fallback. Bedrock Converse and Cohere responses carry no model."""
    meta = _get(resp, "usage_metadata", "usageMetadata")
    if _get(meta, "prompt_token_count", "promptTokenCount") is not None:
        return _gemini(resp, meta)
    usage = _get(resp, "usage")
    if usage is None:
        usage = _get(_get(resp, "metadata"), "usage")
    if usage is None:
        raise SaefError("response has no usage block")
    model = _get(resp, "model")
    if _get(usage, "prompt_tokens", "promptTokens") is not None:
        prompt, out = _n(usage, "prompt_tokens", "promptTokens"), _n(usage, "completion_tokens", "completionTokens")
        cached = _n(_get(usage, "prompt_tokens_details", "promptTokensDetails"), "cached_tokens", "cachedTokens")
        return model, max(prompt - cached, 0), cached, out
    bedrock_input = _get(usage, "inputTokens")
    if bedrock_input is not None:
        number = isinstance(bedrock_input, (int, float)) and not isinstance(bedrock_input, bool)
        if not number or _get(usage, "cachedInputTokens", "inputTokenDetails") is not None:
            raise SaefError(_AI_SDK)
        read, write = _n(usage, "cacheReadInputTokens"), _n(usage, "cacheWriteInputTokens")
        return model, _n(usage, "inputTokens") + write, read, _n(usage, "outputTokens")
    for counts in (_get(usage, "tokens"), _get(usage, "billed_units", "billedUnits")):
        if _get(counts, "input_tokens", "inputTokens", "output_tokens", "outputTokens") is not None:
            return model, _n(counts, "input_tokens", "inputTokens"), 0, _n(counts, "output_tokens", "outputTokens")
    if _get(usage, "input_tokens") is None:
        if _get(resp, "type") == "message_delta":
            raise SaefError("message_delta usage has no input_tokens, pass the final message from the stream instead")
        raise SaefError("usage has neither prompt_tokens nor input_tokens")
    inp, out = _n(usage, "input_tokens"), _n(usage, "output_tokens")
    details = _get(usage, "input_tokens_details")
    if details is not None or _get(resp, "object") == "response":
        cached = _n(details, "cached_tokens")
        return model, max(inp - cached, 0), cached, out
    read, write = _n(usage, "cache_read_input_tokens"), _n(usage, "cache_creation_input_tokens")
    return model, inp + write, read, out


def _billed_units(resp, model, inp, cached, out):
    """Usage units for responses that carry more than a token split: generated images and transcription seconds."""
    if model_type_for(model)[0] != "image_generation_token_billed":
        return None
    images = _get(resp, "data")
    units = {"input_tokens": inp, "cached_input_tokens": cached, "image_output_tokens": out}
    if isinstance(images, (list, tuple)) and images:
        units["images"] = len(images)
    return units


def estimate_from_response(resp, region=None, provider=None, model=None):
    """Estimate for one response object. The model comes from resp.model (Gemini: model_version) unless model= is
    passed.

    One response is one model call, so cached input is weighted with O = the response's output tokens (requests=1).

    Image responses also pass the number of images in resp.data, and transcription responses billed by duration are
    charged on usage.seconds."""
    seconds = _get(_get(resp, "usage"), "seconds")
    if seconds is not None:
        model = model or _get(resp, "model")
        if not model:
            raise SaefError(_NO_MODEL)
        return estimate(model=model, region=region or default_region(), provider=provider, usage={"audio_seconds": seconds})
    m, inp, cached, out = usage_from_response(resp)
    model = model or m
    if not model:
        raise SaefError(_NO_MODEL)
    units = _billed_units(resp, model, inp, cached, out)
    if units:
        return estimate(model=model, region=region or default_region(), provider=provider, usage=units)
    return estimate(
        model=model, region=region or default_region(), provider=provider,
        input_tokens=inp, cached_input_tokens=cached, output_tokens=out, requests=1,
    )
