import json
import uuid
from types import SimpleNamespace as NS

import pytest

import saef
from saef.integrations._base import Tracker
from saef.integrations.openai import estimate_from_response, usage_from_response


def direct(**kw):
    return saef.estimate(**kw)


def test_openai_chat_with_cache():
    resp = NS(model="gpt-4o", usage=NS(prompt_tokens=1000, completion_tokens=200, prompt_tokens_details=NS(cached_tokens=400)))
    assert usage_from_response(resp) == ("gpt-4o", 600, 400, 200)
    e = estimate_from_response(resp, region="eu-west-1")
    d = direct(model="gpt-4o", region="eu-west-1", input_tokens=600, cached_input_tokens=400, output_tokens=200, requests=1)
    assert e.kg_co2e == d.kg_co2e and e.region_id == "eu-west-1"


def test_openai_chat_dict_without_details():
    resp = {"model": "gpt-4o-mini", "usage": {"prompt_tokens": 10, "completion_tokens": 5, "prompt_tokens_details": None}}
    assert usage_from_response(resp) == ("gpt-4o-mini", 10, 0, 5)


def test_openai_responses_api():
    resp = NS(object="response", model="gpt-4o", usage=NS(input_tokens=500, output_tokens=50, input_tokens_details=NS(cached_tokens=100)))
    assert usage_from_response(resp) == ("gpt-4o", 400, 100, 50)


def test_anthropic_messages_cache_read_and_write():
    resp = NS(type="message", model="claude-3-5-sonnet-20241022",
              usage=NS(input_tokens=100, output_tokens=40, cache_read_input_tokens=300, cache_creation_input_tokens=50))
    assert usage_from_response(resp) == ("claude-3-5-sonnet-20241022", 150, 300, 40)
    assert estimate_from_response(resp).kg_co2e > 0


def test_anthropic_cache_fields_none():
    resp = NS(model="claude-3-5-haiku", usage=NS(input_tokens=10, output_tokens=2, cache_read_input_tokens=None, cache_creation_input_tokens=None))
    assert usage_from_response(resp) == ("claude-3-5-haiku", 10, 0, 2)


def test_missing_usage_and_model():
    with pytest.raises(saef.SaefError):
        estimate_from_response(NS(model="gpt-4o", usage=None))
    with pytest.raises(saef.SaefError):
        estimate_from_response(NS(usage=NS(prompt_tokens=1, completion_tokens=1)))
    assert estimate_from_response(NS(usage=NS(prompt_tokens=1, completion_tokens=1)), model="gpt-4o").kg_co2e > 0


GEMINI_REST = {
    "modelVersion": "gemini-2.5-flash",
    "usageMetadata": {"promptTokenCount": 1000, "cachedContentTokenCount": 600, "candidatesTokenCount": 200,
                      "thoughtsTokenCount": 300, "toolUsePromptTokenCount": 50, "totalTokenCount": 1550},
}


def test_gemini_rest_dict():
    """promptTokenCount includes the cached content, thoughts and tool-use prompt tokens sit outside the prompt and
    candidate counts (totalTokenCount = prompt + tool-use prompt + thoughts + candidates).
    https://aistudio.google.com/api-reference/generate-content (UsageMetadata)"""
    assert usage_from_response(GEMINI_REST) == ("gemini-2.5-flash", 450, 600, 500)
    e = estimate_from_response(GEMINI_REST, region="eu-west-1")
    d = direct(model="gemini-2.5-flash", region="eu-west-1", input_tokens=450, cached_input_tokens=600, output_tokens=500, requests=1)
    assert e.kg_co2e == d.kg_co2e
    no_cache = {"modelVersion": "gemini-2.0-flash-001", "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 3}}
    assert usage_from_response(no_cache) == ("gemini-2.0-flash-001", 8, 0, 3)


def test_gemini_real_sdk_response_and_its_json():
    types = pytest.importorskip("google.genai.types")
    resp = types.GenerateContentResponse(
        model_version="gemini-2.5-flash",
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1000, cached_content_token_count=600, candidates_token_count=200,
            thoughts_token_count=300, tool_use_prompt_token_count=50, total_token_count=1550),
    )
    assert usage_from_response(resp) == ("gemini-2.5-flash", 450, 600, 500)
    assert usage_from_response(resp.model_dump(mode="json", by_alias=True, exclude_none=True)) == ("gemini-2.5-flash", 450, 600, 500)
    assert usage_from_response(resp.model_dump()) == ("gemini-2.5-flash", 450, 600, 500)


def test_usage_metadata_without_gemini_counts_is_not_read_as_gemini():
    with pytest.raises(saef.SaefError, match="no usage block"):
        usage_from_response(NS(model="gpt-4o", usage_metadata={"input_tokens": 5, "output_tokens": 1}))


BEDROCK = {
    "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 100, "outputTokens": 40, "totalTokens": 1140, "cacheReadInputTokens": 800, "cacheWriteInputTokens": 200},
    "metrics": {"latencyMs": 900},
}


def test_bedrock_converse_dict_needs_model():
    """inputTokens excludes cache reads and writes: total input = inputTokens + cacheReadInputTokens +
    cacheWriteInputTokens. https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html"""
    assert usage_from_response(BEDROCK) == (None, 300, 800, 40)
    with pytest.raises(saef.SaefError, match="pass model="):
        estimate_from_response(BEDROCK)
    model = "anthropic.claude-sonnet-4-5-20250929-v1:0"
    e = estimate_from_response(BEDROCK, model=model, region="eu-west-1")
    d = direct(model=model, region="eu-west-1", input_tokens=300, cached_input_tokens=800, output_tokens=40, requests=1)
    assert e.kg_co2e == d.kg_co2e
    assert usage_from_response({"usage": {"inputTokens": 7, "outputTokens": 2, "totalTokens": 9}}) == (None, 7, 0, 2)


@pytest.mark.parametrize("usage", [
    {"inputTokens": 1000, "outputTokens": 50, "totalTokens": 1050, "cachedInputTokens": 800},
    {"inputTokens": 1000, "inputTokenDetails": {"noCacheTokens": 200, "cacheReadTokens": 800, "cacheWriteTokens": 0},
     "outputTokens": 50, "outputTokenDetails": {"textTokens": 50, "reasoningTokens": 0}, "totalTokens": 1050},
    {"inputTokens": {"total": 1000, "noCache": 200, "cacheRead": 800}, "outputTokens": {"total": 50}},
])
def test_ai_sdk_usage_is_not_read_as_bedrock(usage):
    """AI SDK inputTokens include cache reads, so reading them as Bedrock would drop the cache credit."""
    with pytest.raises(saef.SaefError, match="AI SDK"):
        estimate_from_response({"usage": usage}, model="gpt-4o")


def test_bedrock_converse_stream_metadata_event():
    event = {"metadata": {"usage": BEDROCK["usage"], "metrics": {"latencyMs": 900}}}
    assert usage_from_response(event) == (None, 300, 800, 40)


def test_bedrock_shapes_match_real_botocore_model():
    botocore_session = pytest.importorskip("botocore.session")
    sm = botocore_session.get_session().get_service_model("bedrock-runtime")
    assert {"inputTokens", "outputTokens", "cacheReadInputTokens", "cacheWriteInputTokens"} <= set(sm.shape_for("TokenUsage").members)
    assert "usage" in sm.shape_for("ConverseResponse").members and "model" not in sm.shape_for("ConverseResponse").members
    assert sm.shape_for("ConverseStreamOutput").members["metadata"].name == "ConverseStreamMetadataEvent"
    assert "usage" in sm.shape_for("ConverseStreamMetadataEvent").members


def test_mistral_real_sdk_response():
    models = pytest.importorskip("mistralai.client.models")
    resp = models.ChatCompletionResponse(
        id="x", object="chat.completion", model="mistral-small-latest", created=0, choices=[],
        usage=models.UsageInfo(prompt_tokens=120, completion_tokens=30, total_tokens=150,
                               prompt_tokens_details=models.PromptTokensDetails(cached_tokens=20)),
    )
    assert usage_from_response(resp) == ("mistral-small-latest", 100, 20, 30)
    assert usage_from_response(resp.model_dump()) == ("mistral-small-latest", 100, 20, 30)


COHERE = {
    "id": "c14c80c3", "finish_reason": "COMPLETE",
    "message": {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
    "usage": {"billed_units": {"input_tokens": 5, "output_tokens": 418}, "tokens": {"input_tokens": 71, "output_tokens": 418}},
}


def test_cohere_v2_reads_processed_tokens_and_needs_model():
    """usage.tokens.input_tokens is "the number of tokens used as input to the model", billed_units.input_tokens "the
    number of billed input tokens", 5 against 71 in the docs' example. https://docs.cohere.com/reference/chat"""
    assert usage_from_response(COHERE) == (None, 71, 0, 418)
    assert usage_from_response({"usage": {"billed_units": {"input_tokens": 5, "output_tokens": 9}}}) == (None, 5, 0, 9)
    with pytest.raises(saef.SaefError, match="pass model="):
        estimate_from_response(COHERE)
    assert estimate_from_response(COHERE, model="command-a-03-2025").model_class == "C"


def test_cohere_empty_tokens_falls_back_to_billed_units():
    usage = {"tokens": {}, "billed_units": {"input_tokens": 5, "output_tokens": 9}}
    assert usage_from_response({"usage": usage}) == (None, 5, 0, 9)
    with pytest.raises(saef.SaefError, match="neither"):
        usage_from_response({"usage": {"tokens": {}, "billed_units": {"search_units": 1}}})


def test_cohere_real_sdk_response():
    cohere = pytest.importorskip("cohere")
    resp = cohere.V2ChatResponse(
        id="x", finish_reason="COMPLETE", message=cohere.AssistantMessageResponse(role="assistant", content=[]),
        usage=cohere.Usage(billed_units=cohere.UsageBilledUnits(input_tokens=5, output_tokens=418),
                           tokens=cohere.UsageTokens(input_tokens=71, output_tokens=418), cached_tokens=0),
    )
    assert usage_from_response(resp) == (None, 71, 0, 418)


def test_openai_stream_usage_chunk_real_sdk():
    chunk_mod = pytest.importorskip("openai.types.chat")
    from openai.types import CompletionUsage
    from openai.types.completion_usage import PromptTokensDetails
    chunk = chunk_mod.ChatCompletionChunk(
        id="x", object="chat.completion.chunk", created=0, model="gpt-4o-mini-2024-07-18", choices=[],
        usage=CompletionUsage(prompt_tokens=900, completion_tokens=100, total_tokens=1000,
                              prompt_tokens_details=PromptTokensDetails(cached_tokens=512)),
    )
    assert usage_from_response(chunk) == ("gpt-4o-mini-2024-07-18", 388, 512, 100)


def test_anthropic_message_delta_with_and_without_input_tokens():
    """message_delta usage is cumulative. The docs show events with and without input and cache counts.
    https://platform.claude.com/docs/en/build-with-claude/streaming"""
    delta = {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
             "usage": {"input_tokens": 10682, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 510}}
    assert usage_from_response(delta) == (None, 10682, 0, 510)
    with pytest.raises(saef.SaefError, match="pass model="):
        estimate_from_response(delta)
    assert estimate_from_response(delta, model="claude-sonnet-4-5").kg_co2e > 0
    with pytest.raises(saef.SaefError, match="final message"):
        usage_from_response({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 15}})


def test_anthropic_message_delta_real_sdk():
    pytest.importorskip("anthropic")
    from anthropic.types import MessageDeltaUsage, RawMessageDeltaEvent
    from anthropic.types.raw_message_delta_event import Delta
    ev = RawMessageDeltaEvent(type="message_delta", delta=Delta(stop_reason="end_turn"),
                              usage=MessageDeltaUsage(input_tokens=100, output_tokens=40, cache_read_input_tokens=300, cache_creation_input_tokens=50))
    assert usage_from_response(ev) == (None, 150, 300, 40)
    with pytest.raises(saef.SaefError, match="final message"):
        usage_from_response(RawMessageDeltaEvent(type="message_delta", delta=Delta(stop_reason="end_turn"), usage=MessageDeltaUsage(output_tokens=15)))


def test_default_region_from_env(monkeypatch):
    monkeypatch.setenv("SAEF_REGION", "eu-west-1")
    assert Tracker().region == "eu-west-1"
    monkeypatch.delenv("SAEF_REGION")
    assert Tracker().region == "global-average"


def test_tracker_totals_log_and_fallbacks(tmp_path):
    log = tmp_path / "saef.jsonl"
    t = Tracker(region="eu-west-1", log_path=str(log))
    a = t.record("gpt-4o", 100, 50)
    t.record("gpt-4o", 100, 50, region="not-a-region")
    assert t.record("gpt-4o-mini-audio-preview", 100, 0) is None
    tot = t.totals()
    assert tot["calls"] == 2 and tot["skipped_calls"] == 1
    assert tot["kg_co2e"] == pytest.approx(2 * a["kg_co2e"])
    assert tot["by_model"]["gpt-4o"]["calls"] == 2
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["kg_co2e"] == a["kg_co2e"]
    t.reset()
    assert t.totals()["calls"] == 0


def test_tracker_cost_and_intensity():
    t = Tracker(region="eu-west-1")
    a = t.record("gpt-4o", 100, 50, cost=0.002)
    b = t.record("gpt-4o", 100, 50)
    assert a["cost"] == 0.002 and a["cost_currency"] == "USD"
    assert "cost" not in b and "cost_currency" not in b
    tot = t.totals()
    assert tot["cost"] == pytest.approx(0.002) and tot["calls_with_cost"] == 1
    assert tot["g_co2e_per_usd"] == pytest.approx(a["kg_co2e"] * 1000 / 0.002)


def test_tracker_without_cost_has_no_cost_keys():
    t = Tracker(region="eu-west-1")
    t.record("gpt-4o", 100, 50)
    tot = t.totals()
    assert "cost" not in tot and "g_co2e_per_usd" not in tot


def test_tracker_zero_cost_no_division_error():
    t = Tracker(region="eu-west-1")
    r = t.record("gpt-4o", 100, 50, cost=0.0)
    assert r["cost"] == 0.0
    tot = t.totals()
    assert tot["cost"] == 0.0 and tot["g_co2e_per_usd"] is None


def test_tracker_ignores_invalid_cost_and_mixed_currency():
    t = Tracker(region="eu-west-1")
    for bad in (-1, "0.1", True, float("nan")):
        assert "cost" not in t.record("gpt-4o", 10, 5, cost=bad)
    t.record("gpt-4o", 10, 5, cost=1.0)
    t.record("gpt-4o", 10, 5, cost=1.0, cost_currency="EUR")
    tot = t.totals()
    assert "cost" not in tot and tot["cost_by_currency"] == {"USD": 1.0, "EUR": 1.0}


def test_litellm_logger_cost():
    pytest.importorskip("litellm")
    from saef.integrations.litellm import SaefLogger

    lg = SaefLogger(region="eu-west-1")
    usage = NS(prompt_tokens=100, completion_tokens=10)
    r1 = NS(model="gpt-4o", usage=usage, _hidden_params={})
    lg.log_success_event({"model": "gpt-4o", "response_cost": 0.004}, r1, None, None)
    assert r1._hidden_params["saef"]["cost"] == 0.004
    r2 = NS(model="gpt-4o", usage=usage, _hidden_params={})
    kw = {"model": "gpt-4o", "standard_logging_object": {"response_cost": 0.006}}
    lg.log_success_event(kw, r2, None, None)
    assert r2._hidden_params["saef"]["cost_currency"] == "USD"
    tot = lg.totals()
    assert tot["cost"] == pytest.approx(0.01) and tot["calls_with_cost"] == 2
    assert tot["g_co2e_per_usd"] == pytest.approx(tot["kg_co2e"] * 1000 / 0.01)


def test_litellm_logger_no_cost_and_zero_cost():
    pytest.importorskip("litellm")
    from saef.integrations.litellm import SaefLogger

    lg = SaefLogger(region="eu-west-1")
    usage = NS(prompt_tokens=100, completion_tokens=10)
    r1 = NS(model="gpt-4o", usage=usage, _hidden_params={})
    lg.log_success_event({"model": "gpt-4o", "response_cost": None}, r1, None, None)
    assert "cost" not in r1._hidden_params["saef"] and "cost" not in lg.totals()
    r2 = NS(model="gpt-4o", usage=usage, _hidden_params={})
    lg.log_success_event({"model": "gpt-4o", "response_cost": 0.0}, r2, None, None)
    assert r2._hidden_params["saef"]["cost"] == 0.0
    assert lg.totals()["g_co2e_per_usd"] is None


def test_summarize():
    t = Tracker(region="eu-west-1")
    recs = [t.record("gpt-4o", 100, 50, cost=0.002), t.record("gpt-4o", 100, 50, cost=0.002), t.record("gpt-4o", 100, 50)]
    s = saef.summarize(recs)
    assert s["calls"] == 3 and s["kg_co2e"] == pytest.approx(sum(r["kg_co2e"] for r in recs))
    assert s["cost"] == pytest.approx(0.004) and s["calls_with_cost"] == 2
    assert s["g_co2e_per_usd"] == pytest.approx(2 * recs[0]["kg_co2e"] * 1000 / 0.004)
    assert "kwh" not in s


def test_summarize_without_cost_zero_cost_and_estimates():
    e = saef.estimate(model="gpt-4o", region="eu-west-1", input_tokens=100, output_tokens=50)
    s = saef.summarize([e, e.to_dict()])
    assert s["calls"] == 2 and "cost" not in s and "g_co2e_per_usd" not in s
    z = saef.summarize([{"kg_co2e": 1e-3, "cost": 0.0, "kwh": 0.5}])
    assert z["cost"] == 0.0 and z["g_co2e_per_usd"] is None and z["kwh"] == 0.5
    assert saef.summarize([])["calls"] == 0


def test_litellm_logger(tmp_path):
    pytest.importorskip("litellm")
    from saef.integrations.litellm import SaefLogger

    log = tmp_path / "l.jsonl"
    lg = SaefLogger(region="eu-west-1", region_map={"azure": "swedencentral"}, log_path=str(log))
    resp = NS(model="gpt-4o", usage=NS(prompt_tokens=1000, completion_tokens=200, prompt_tokens_details=NS(cached_tokens=400)),
              _hidden_params={})
    kw = {"model": "gpt-4o", "litellm_params": {"custom_llm_provider": "openai"}, "litellm_call_id": "abc"}
    lg.log_success_event(kw, resp, None, None)
    d = direct(model="gpt-4o", region="eu-west-1", input_tokens=600, cached_input_tokens=400, output_tokens=200, requests=1)
    assert lg.totals()["kg_co2e"] == d.kg_co2e
    assert resp._hidden_params["saef"]["kg_co2e"] == d.kg_co2e
    assert json.loads(log.read_text())["call_id"] == "abc"

    bedrock = {"model": "anthropic.claude-3-5-sonnet-20241022-v2:0",
               "litellm_params": {"custom_llm_provider": "bedrock", "aws_region_name": "eu-north-1"}}
    r2 = NS(usage=NS(prompt_tokens=100, completion_tokens=10), _hidden_params={})
    lg.log_success_event(bedrock, r2, None, None)
    assert r2._hidden_params["saef"]["region_id"] == "eu-north-1"

    azure = {"model": "gpt-4o", "litellm_params": {"custom_llm_provider": "azure"}}
    r3 = NS(usage=NS(prompt_tokens=100, completion_tokens=10), _hidden_params={})
    lg.log_success_event(azure, r3, None, None)
    assert r3._hidden_params["saef"]["region_id"] == "swedencentral"
    assert lg.totals()["calls"] == 3


def test_litellm_async_and_fallback_to_standard_payload():
    pytest.importorskip("litellm")
    import asyncio

    from saef.integrations.litellm import SaefLogger

    lg = SaefLogger()
    kw = {"model": "gpt-4o", "standard_logging_object": {"prompt_tokens": 50, "completion_tokens": 5}}
    asyncio.run(lg.async_log_success_event(kw, NS(), None, None))
    assert lg.totals()["calls"] == 1
    lg.log_success_event({"model": "gpt-4o"}, NS(), None, None)
    assert lg.totals()["calls"] == 1


def test_litellm_real_mock_completion():
    litellm = pytest.importorskip("litellm")
    import time

    from saef.integrations.litellm import SaefLogger

    lg = SaefLogger(region="eu-west-1")
    old = litellm.callbacks
    litellm.callbacks = [lg]
    try:
        r = litellm.completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], mock_response="hello")
        for _ in range(50):
            if lg.totals()["calls"]:
                break
            time.sleep(0.1)
    finally:
        litellm.callbacks = old
    assert lg.totals()["calls"] == 1
    assert r._hidden_params["saef"]["region_id"] == "eu-west-1"
    assert lg.totals()["cost"] > 0 and lg.totals()["g_co2e_per_usd"] > 0


def _langchain_result(**kw):
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    msg = AIMessage(content="hi", **kw.pop("msg", {}))
    return LLMResult(generations=[[ChatGeneration(message=msg)]], **kw)


def test_langchain_usage_metadata_with_cache():
    pytest.importorskip("langchain_core")
    from saef.integrations.langchain import SaefCallbackHandler

    h = SaefCallbackHandler(region="eu-west-1")
    rid = uuid.uuid4()
    h.on_chat_model_start({}, [[]], run_id=rid, invocation_params={"model": "gpt-4o"})
    res = _langchain_result(msg={"usage_metadata": {
        "input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200, "input_token_details": {"cache_read": 400}}})
    h.on_llm_end(res, run_id=rid)
    d = direct(model="gpt-4o", region="eu-west-1", input_tokens=600, cached_input_tokens=400, output_tokens=200, requests=1)
    assert h.totals()["kg_co2e"] == d.kg_co2e
    assert h.totals()["calls"] == 1


def test_langchain_llm_output_token_usage_and_model_name(tmp_path):
    pytest.importorskip("langchain_core")
    from langchain_core.outputs import Generation, LLMResult

    from saef.integrations.langchain import SaefCallbackHandler

    log = tmp_path / "lc.jsonl"
    h = SaefCallbackHandler(region="eu-west-1", log_path=str(log))
    res = LLMResult(generations=[[Generation(text="x")]],
                    llm_output={"token_usage": {"prompt_tokens": 100, "completion_tokens": 20}, "model_name": "gpt-4o-mini"})
    h.on_llm_end(res, run_id=uuid.uuid4())
    d = direct(model="gpt-4o-mini", region="eu-west-1", input_tokens=100, output_tokens=20)
    assert h.totals()["kg_co2e"] == d.kg_co2e
    assert len(log.read_text().splitlines()) == 1


def test_langchain_skips_without_model_or_usage():
    pytest.importorskip("langchain_core")
    from langchain_core.outputs import Generation, LLMResult

    from saef.integrations.langchain import SaefCallbackHandler

    h = SaefCallbackHandler()
    h.on_llm_end(LLMResult(generations=[[Generation(text="x")]], llm_output={"token_usage": {"prompt_tokens": 1}}), run_id=uuid.uuid4())
    h.on_llm_end(LLMResult(generations=[[Generation(text="x")]], llm_output={"model_name": "gpt-4o"}), run_id=uuid.uuid4())
    assert h.totals()["calls"] == 0


def _fake_agent_parts(replies):
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    msgs = [AIMessage(content="Hi there", response_metadata={"model_name": "gpt-4o"}, usage_metadata=u) for u in replies]
    return create_agent, GenericFakeChatModel(messages=iter(msgs))


_USAGE = {"input_tokens": 1200, "output_tokens": 300, "total_tokens": 1500, "input_token_details": {"cache_read": 800}}


def test_langchain_middleware_agent_run_attaches_and_totals(tmp_path):
    pytest.importorskip("langchain.agents")
    from saef.integrations.langchain import SaefMiddleware

    create_agent, llm = _fake_agent_parts([_USAGE])
    log = tmp_path / "mw.jsonl"
    mw = SaefMiddleware(region="eu-west-1", attach=True, log_path=str(log))
    out = create_agent(llm, tools=[], middleware=[mw]).invoke({"messages": [("user", "Hello")]})
    d = direct(model="gpt-4o", region="eu-west-1", input_tokens=400, cached_input_tokens=800, output_tokens=300, requests=1)
    t = mw.totals()
    assert t["calls"] == 1 and t["kg_co2e"] == d.kg_co2e
    assert out["messages"][-1].response_metadata["saef"]["kg_co2e"] == d.kg_co2e
    assert len(log.read_text().splitlines()) == 1


def test_langchain_middleware_no_attach_by_default_and_async():
    pytest.importorskip("langchain.agents")
    import asyncio

    from saef.integrations.langchain import SaefMiddleware

    create_agent, llm = _fake_agent_parts([_USAGE, _USAGE])
    mw = SaefMiddleware(region="eu-west-1")
    agent = create_agent(llm, tools=[], middleware=[mw])
    out = agent.invoke({"messages": [("user", "Hello")]})
    assert "saef" not in out["messages"][-1].response_metadata
    asyncio.run(agent.ainvoke({"messages": [("user", "Again")]}))
    assert mw.totals()["calls"] == 2
    mw.reset()
    assert mw.totals()["calls"] == 0


def test_langchain_middleware_skips_without_usage_and_falls_back_to_request_model():
    pytest.importorskip("langchain.agents")
    from langchain_core.messages import AIMessage

    from saef.integrations.langchain import SaefMiddleware

    class M:
        model_name = "gpt-4o"

    class R:
        model = M()

    mw = SaefMiddleware(region="eu-west-1")
    mw.wrap_model_call(R(), lambda r: AIMessage(content="x"))
    assert mw.totals()["calls"] == 0
    mw.wrap_model_call(R(), lambda r: AIMessage(content="x", usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}))
    assert mw.totals()["calls"] == 1


def _li_chat_end(raw=None, additional_kwargs=None, span_id="s1"):
    from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole
    from llama_index.core.instrumentation.events.llm import LLMChatEndEvent

    msg = ChatMessage(role=MessageRole.ASSISTANT, content="hi")
    resp = ChatResponse(message=msg, raw=raw, additional_kwargs=additional_kwargs or {})
    return LLMChatEndEvent(messages=[msg], response=resp, span_id=span_id)


def test_llamaindex_chat_end_raw_usage_with_cache():
    pytest.importorskip("llama_index.core")
    from saef.integrations.llamaindex import SaefEventHandler

    h = SaefEventHandler(region="eu-west-1")
    raw = {"model": "gpt-4o", "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "prompt_tokens_details": {"cached_tokens": 400}}}
    h.handle(_li_chat_end(raw=raw))
    d = direct(model="gpt-4o", region="eu-west-1", input_tokens=600, cached_input_tokens=400, output_tokens=200, requests=1)
    t = h.totals()
    assert t["calls"] == 1 and t["kg_co2e"] == d.kg_co2e and t["kg_co2e_high_case"] == d.kg_co2e_high_case


def test_llamaindex_model_from_start_event_and_additional_kwargs(tmp_path):
    pytest.importorskip("llama_index.core")
    from llama_index.core.instrumentation.events.llm import LLMCompletionEndEvent, LLMCompletionStartEvent
    from llama_index.core.base.llms.types import CompletionResponse

    from saef.integrations.llamaindex import SaefEventHandler

    log = tmp_path / "li.jsonl"
    h = SaefEventHandler(region="eu-west-1", log_path=str(log))
    h.handle(LLMCompletionStartEvent(prompt="p", additional_kwargs={}, model_dict={"model": "gpt-4o-mini"}, span_id="c1"))
    resp = CompletionResponse(text="x", additional_kwargs={"prompt_tokens": 100, "completion_tokens": 20})
    h.handle(LLMCompletionEndEvent(prompt="p", response=resp, span_id="c1"))
    d = direct(model="gpt-4o-mini", region="eu-west-1", input_tokens=100, output_tokens=20)
    assert h.totals()["kg_co2e"] == d.kg_co2e
    assert len(log.read_text().splitlines()) == 1
    assert h._models == {}


def test_llamaindex_skips_without_model_or_usage():
    pytest.importorskip("llama_index.core")
    from saef.integrations.llamaindex import SaefEventHandler

    h = SaefEventHandler(region="eu-west-1")
    h.handle(_li_chat_end(raw={"usage": {"prompt_tokens": 10, "completion_tokens": 5}}))
    h.handle(_li_chat_end(raw={"model": "gpt-4o"}))
    h.handle(_li_chat_end(raw=None))
    assert h.totals()["calls"] == 0
    h.handle(_li_chat_end(raw={"model": "gpt-4o", "usage": {"prompt_tokens": 10, "completion_tokens": 5}}))
    assert h.totals()["calls"] == 1
    h.reset()
    assert h.totals()["calls"] == 0


def test_llamaindex_dispatcher_end_to_end():
    pytest.importorskip("llama_index.core")
    from llama_index.core.base.llms.types import ChatMessage, ChatResponse, LLMMetadata
    from llama_index.core.instrumentation import get_dispatcher
    from llama_index.core.llms import CustomLLM
    from llama_index.core.llms.callbacks import llm_chat_callback

    from saef.integrations.llamaindex import SaefEventHandler

    class FakeLLM(CustomLLM):
        @property
        def metadata(self):
            return LLMMetadata(model_name="gpt-4o")

        @llm_chat_callback()
        def chat(self, messages, **kwargs):
            raw = {"model": "gpt-4o", "usage": {"prompt_tokens": 50, "completion_tokens": 10}}
            return ChatResponse(message=ChatMessage(role="assistant", content="hi"), raw=raw)

        def complete(self, prompt, formatted=False, **kwargs):
            raise NotImplementedError

        def stream_complete(self, prompt, formatted=False, **kwargs):
            raise NotImplementedError

    h = SaefEventHandler(region="eu-west-1").register()
    try:
        FakeLLM().chat([ChatMessage(role="user", content="Hello")])
    finally:
        get_dispatcher().event_handlers.remove(h)
    d = direct(model="gpt-4o", region="eu-west-1", input_tokens=50, output_tokens=10)
    assert h.totals()["calls"] == 1 and h.totals()["kg_co2e"] == d.kg_co2e


def test_haystack_chat_replies_openai_and_anthropic_meta():
    pytest.importorskip("haystack")
    from haystack.dataclasses import ChatMessage

    from saef.integrations.haystack import SaefTracker

    t = SaefTracker(region="eu-west-1")
    openai_reply = ChatMessage.from_assistant("hi", meta={
        "model": "gpt-4o", "finish_reason": "stop",
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "prompt_tokens_details": {"cached_tokens": 400}}})
    anthropic_reply = ChatMessage.from_assistant("hi", meta={
        "model": "claude-3-5-sonnet-20241022", "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50}})
    out = t.run(replies=[openai_reply, anthropic_reply])
    assert out["replies"] == [openai_reply, anthropic_reply] and len(out["saef"]) == 2
    d = direct(model="gpt-4o", region="eu-west-1", input_tokens=600, cached_input_tokens=400, output_tokens=200, requests=1)
    assert out["saef"][0]["kg_co2e"] == d.kg_co2e
    tot = t.totals()
    assert tot["calls"] == 2 and tot["cached_input_tokens"] == 450


def test_haystack_text_generator_meta_and_skips(tmp_path):
    pytest.importorskip("haystack")
    from haystack.dataclasses import ChatMessage

    from saef.integrations.haystack import SaefTracker

    log = tmp_path / "hs.jsonl"
    t = SaefTracker(region="eu-west-1", log_path=str(log))
    out = t.run(replies=["a", "b", "c"], meta=[
        {"model": "gpt-4o-mini", "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
        {"usage": {"prompt_tokens": 100, "completion_tokens": 20}},
        {"model": "gpt-4o-mini", "usage": {}},
    ])
    assert out["replies"] == ["a", "b", "c"] and len(out["saef"]) == 1
    d = direct(model="gpt-4o-mini", region="eu-west-1", input_tokens=100, output_tokens=20)
    assert t.totals()["kg_co2e"] == d.kg_co2e
    assert len(log.read_text().splitlines()) == 1
    t.run(replies=[ChatMessage.from_assistant("no meta")])
    t.run(replies=["x"])
    assert t.totals()["calls"] == 1
    t.reset()
    assert t.totals()["calls"] == 0


def test_haystack_in_pipeline():
    pytest.importorskip("haystack")
    from typing import List

    from haystack import Pipeline, component
    from haystack.dataclasses import ChatMessage

    from saef.integrations.haystack import SaefTracker

    @component
    class FakeChatGenerator:
        @component.output_types(replies=List[ChatMessage])
        def run(self, prompt: str):
            return {"replies": [ChatMessage.from_assistant("hi", meta={
                "model": "gpt-4o", "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}})]}

    pipe = Pipeline()
    pipe.add_component("llm", FakeChatGenerator())
    pipe.add_component("saef", SaefTracker(region="eu-west-1"))
    pipe.connect("llm.replies", "saef.replies")
    res = pipe.run({"llm": {"prompt": "Hello"}})
    d = direct(model="gpt-4o", region="eu-west-1", input_tokens=50, output_tokens=10)
    assert res["saef"]["saef"][0]["kg_co2e"] == d.kg_co2e
    assert pipe.get_component("saef").totals()["calls"] == 1


def test_tracker_energy_kwh():
    t = Tracker(region="eu-west-1")
    a = t.record("gpt-4o", 1000, 200)
    e = direct(model="gpt-4o", region="eu-west-1", input_tokens=1000, output_tokens=200)
    assert a["energy_kwh"] == pytest.approx(e.terms_kg_co2e["electricity"] / e.grid_kg_co2e_per_kwh)
    m = t.record("text-embedding-3-small", 1000, 0)
    assert m["energy_kwh"] == pytest.approx(saef.estimate(model="text-embedding-3-small", region="eu-west-1", input_tokens=1000, output_tokens=0).energy_wh / 1000)
    assert t.totals()["energy_kwh"] == pytest.approx(a["energy_kwh"] + m["energy_kwh"])


def _otel(exporter_kwargs=None):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from saef.integrations.otel import SaefSpanExporter

    mem = InMemorySpanExporter()
    exp = SaefSpanExporter(mem, **(exporter_kwargs or {}))
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exp))
    return provider.get_tracer("test"), exp, mem


def test_otel_exporter_enriches_current_semconv_span(tmp_path):
    log = tmp_path / "saef.jsonl"
    tracer, exp, mem = _otel({"region": "eu-west-1", "log_path": str(log)})
    with tracer.start_as_current_span("chat gpt-4o", attributes={
        "gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai",
        "gen_ai.request.model": "gpt-4o", "gen_ai.response.model": "gpt-4o-2024-08-06",
        "gen_ai.usage.input_tokens": 1200, "gen_ai.usage.output_tokens": 300,
        "gen_ai.usage.cache_read.input_tokens": 800,
    }):
        with tracer.start_as_current_span("tool call"):
            pass
    tool, chat = mem.get_finished_spans()
    assert not any(k.startswith("saef.") for k in tool.attributes)
    d = direct(model="gpt-4o-2024-08-06", region="eu-west-1", input_tokens=400, cached_input_tokens=800, output_tokens=300, requests=1)
    a = chat.attributes
    assert a["saef.co2e_g"] == pytest.approx(d.kg_co2e * 1000)
    assert a["saef.co2e_g_high"] == pytest.approx(d.kg_co2e_high_case * 1000)
    assert a["saef.energy_kwh"] == pytest.approx(d.terms_kg_co2e["electricity"] / d.grid_kg_co2e_per_kwh)
    assert a["saef.water_l"] == pytest.approx(d.water_ml / 1000)
    assert a["saef.region"] == "eu-west-1" and a["saef.model_class"] == d.model_class
    assert a["saef.version"] == saef.DATASET_VERSION and a["saef.estimated"] is True
    assert a["gen_ai.usage.input_tokens"] == 1200 and chat.name == "chat gpt-4o"
    assert chat.context.span_id == tool.parent.span_id
    t = exp.totals()
    assert t["calls"] == 1 and t["input_tokens"] == 400 and t["cached_input_tokens"] == 800
    line = json.loads(log.read_text())
    assert line["span_id"] == format(chat.context.span_id, "016x") and line["kg_co2e"] == pytest.approx(d.kg_co2e)


def test_otel_exporter_legacy_names_span_region_and_skips():
    tracer, exp, mem = _otel()
    with tracer.start_as_current_span("openllmetry", attributes={
        "gen_ai.system": "Anthropic", "gen_ai.request.model": "claude-sonnet-4-5",
        "gen_ai.usage.prompt_tokens": 100, "gen_ai.usage.completion_tokens": 50,
        "gen_ai.usage.cache_read_input_tokens": 40,
    }):
        pass
    with tracer.start_as_current_span("bedrock", attributes={
        "gen_ai.provider.name": "aws.bedrock", "gen_ai.request.model": "gpt-4o",
        "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 50, "cloud.region": "eu-north-1",
    }):
        pass
    with tracer.start_as_current_span("unknown region", attributes={
        "gen_ai.request.model": "gpt-4o", "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 50,
        "cloud.region": "not-a-region",
    }):
        pass
    for name, attrs in (("no usage", {"gen_ai.request.model": "gpt-4o"}),
                        ("no model", {"gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5}),
                        ("out of scope", {"gen_ai.request.model": "gpt-4o-mini-audio-preview", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5}),
                        ("already", {"gen_ai.request.model": "gpt-4o", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5, "saef.co2e_g": 1.0})):
        with tracer.start_as_current_span(name, attributes=attrs):
            pass
    legacy, bedrock, unknown, *rest = mem.get_finished_spans()
    d = direct(model="claude-sonnet-4-5", region="global-average", input_tokens=60, cached_input_tokens=40, output_tokens=50, requests=1)
    assert legacy.attributes["saef.co2e_g"] == pytest.approx(d.kg_co2e * 1000)
    assert legacy.attributes["saef.region"] == "global-average"
    assert bedrock.attributes["saef.region"] == "eu-north-1"
    assert unknown.attributes["saef.region"] == "global-average"
    assert [s.attributes.get("saef.co2e_g") for s in rest] == [None, None, None, 1.0]
    assert exp.totals()["calls"] == 3 and exp.totals()["skipped_calls"] == 1


def test_otel_enriched_span_encodes_as_otlp():
    pytest.importorskip("opentelemetry.exporter.otlp.proto.common")
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

    tracer, exp, mem = _otel({"region": "eu-west-1"})
    with tracer.start_as_current_span("chat", attributes={
        "gen_ai.request.model": "gpt-4o-mini", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 20,
    }):
        pass
    span = encode_spans(mem.get_finished_spans()).resource_spans[0].scope_spans[0].spans[0]
    keys = {kv.key: kv.value for kv in span.attributes}
    assert keys["saef.co2e_g"].double_value > 0 and keys["saef.estimated"].bool_value is True
    assert span.dropped_attributes_count == 0
    exp.shutdown()


class FakeLangfuse:
    def __init__(self):
        self.calls = []

    def create_score(self, **kw):
        self.calls.append(("create_score", kw))

    def score_current_span(self, **kw):
        self.calls.append(("score_current_span", kw))


def test_langfuse_scores_trace_and_current_span(tmp_path):
    from saef.integrations.langfuse import SaefLangfuse

    fake = FakeLangfuse()
    lf = SaefLangfuse(client=fake, region="eu-west-1", log_path=str(tmp_path / "saef.jsonl"))
    rec = lf.score("gpt-4o", 400, 300, 800, trace_id="t1", observation_id="o1")
    names = [kw["name"] for _, kw in fake.calls]
    assert names == ["saef_co2e_g", "saef_co2e_g_high", "saef_energy_kwh", "saef_water_l"]
    kw = fake.calls[0][1]
    assert kw["trace_id"] == "t1" and kw["observation_id"] == "o1" and kw["data_type"] == "NUMERIC"
    assert kw["value"] == pytest.approx(rec["kg_co2e"] * 1000)
    assert "Estimate, not a measurement" in kw["comment"] and kw["metadata"]["region"] == "eu-west-1"
    fake.calls.clear()
    resp = NS(model="gpt-4o", usage=NS(prompt_tokens=1200, completion_tokens=300, prompt_tokens_details=NS(cached_tokens=800)))
    rec2 = lf.score_response(resp)
    assert rec2["kg_co2e"] == pytest.approx(rec["kg_co2e"])
    assert {c for c, _ in fake.calls} == {"score_current_span"} and len(fake.calls) == 4
    assert "trace_id" not in fake.calls[0][1]
    fake.calls.clear()
    assert lf.score("gpt-4o-mini-audio-preview", 10, 5, trace_id="t1") is None and fake.calls == []
    assert lf.score("gpt-4o", 10, 5, region="global-average", trace_id="t1") is not None
    assert "saef_water_l" not in [kw["name"] for _, kw in fake.calls]  # no water factor for the global average
    assert lf.totals()["calls"] == 3 and lf.totals()["skipped_calls"] == 1


def test_langfuse_calls_match_real_sdk_signatures():
    langfuse = pytest.importorskip("langfuse")
    import inspect
    from saef.integrations.langfuse import SaefLangfuse

    fake = FakeLangfuse()
    SaefLangfuse(client=fake).score("gpt-4o", 100, 50, trace_id="t")
    SaefLangfuse(client=fake).score("gpt-4o", 100, 50)
    for method, kw in fake.calls:
        inspect.signature(getattr(langfuse.Langfuse, method)).bind(None, **kw)


def test_helicone_properties_and_scores(tmp_path):
    from saef.integrations.helicone import EU, SaefHelicone, request_id_from_headers

    sent = []
    hc = SaefHelicone(api_key="sk-test", region="eu-west-1", base_url=EU, scores=True, log_path=str(tmp_path / "l.jsonl"),
                      send=lambda *a: sent.append(a))
    resp = {"model": "gpt-4o", "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "prompt_tokens_details": {"cached_tokens": 800}}}
    rid = request_id_from_headers({"helicone-id": "abc-123"})
    rec = hc.record_response(resp, rid)
    props = {b["key"]: b["value"] for m, url, b, key, _ in sent if m == "PUT"}
    assert all(url == f"{EU}/v1/request/abc-123/property" for m, url, *_ in sent if m == "PUT")
    assert float(props["saef_co2e_g"]) == rec["kg_co2e"] * 1000 and all(isinstance(v, str) for v in props.values())
    assert props["saef_region"] == "eu-west-1" and props["saef_estimated"] == "true" and "saef_water_l" in props
    (m, url, body, key, _), = [s for s in sent if s[0] == "POST"]
    assert url == f"{EU}/v1/request/abc-123/score" and key == "sk-test"
    assert body["scores"]["saef_co2e_ug"] == round(rec["kg_co2e"] * 1e9)
    assert all(isinstance(v, int) for v in body["scores"].values())
    assert hc.totals()["calls"] == 1


def test_helicone_defaults_and_errors(monkeypatch):
    from saef.integrations.helicone import US, SaefHelicone

    monkeypatch.delenv("HELICONE_API_KEY", raising=False)
    sent = []
    hc = SaefHelicone(send=lambda *a: sent.append(a))
    with pytest.raises(ValueError):
        hc.record("abc", "gpt-4o", 10, 5)
    with pytest.raises(ValueError):
        hc.record(None, "gpt-4o", 10, 5)
    monkeypatch.setenv("HELICONE_API_KEY", "sk-env")
    hc = SaefHelicone(send=lambda *a: sent.append(a))
    assert hc.record("abc", "gpt-4o-mini-audio-preview", 10, 5) is None and sent == []
    hc.record("abc", "gpt-4o", 10, 5)
    assert sent and all(s[0] == "PUT" and s[1].startswith(US) and s[3] == "sk-env" for s in sent)


def test_otel_input_exclusive_of_cache():
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from saef.integrations.otel import SaefSpanExporter, usage_from_attributes

    attrs = {"gen_ai.request.model": "claude-sonnet-4-5", "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 40,
             "gen_ai.usage.cache_read.input_tokens": 300, "gen_ai.usage.cache_creation.input_tokens": 50}
    assert usage_from_attributes(attrs) == ("claude-sonnet-4-5", 0, 100, 40)
    assert usage_from_attributes(attrs, input_includes_cache=False) == ("claude-sonnet-4-5", 150, 300, 40)
    mem = InMemorySpanExporter()
    exp = SaefSpanExporter(mem)
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exp))
    small = dict(attrs, **{"gen_ai.usage.input_tokens": 500})
    with provider.get_tracer("openlit.otel.tracing").start_as_current_span("chat", attributes=dict(small, **{"gen_ai.provider.name": "anthropic"})):
        pass
    with provider.get_tracer("other").start_as_current_span("chat", attributes=small):
        pass
    with provider.get_tracer("other").start_as_current_span("chat", attributes=attrs):
        pass
    t = exp.totals()
    assert t["input_tokens"] == 550 + 200 + 150 and t["cached_input_tokens"] == 300 + 300 + 300


def test_otel_exporter_delegates_and_never_drops_spans(tmp_path):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import SpanLimits, TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
    from saef.integrations.otel import SaefSpanExporter

    class Inner(SpanExporter):
        def __init__(self):
            self.spans, self.calls = [], []

        def export(self, spans):
            self.spans.extend(spans)
            return SpanExportResult.FAILURE

        def shutdown(self):
            self.calls.append("shutdown")

        def force_flush(self, timeout_millis=30000):
            self.calls.append(timeout_millis)
            return False

    inner = Inner()
    exp = SaefSpanExporter(inner, log_path=str(tmp_path))  # a directory: writing the log fails
    provider = TracerProvider(span_limits=SpanLimits(max_span_attributes=3))
    provider.add_span_processor(SimpleSpanProcessor(exp))
    tracer = provider.get_tracer("t")
    attrs = {"gen_ai.request.model": "gpt-4o", "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5}
    with tracer.start_as_current_span("usage", attributes=attrs):
        pass
    with tracer.start_as_current_span("plain"):
        pass
    assert [s.name for s in inner.spans] == ["usage", "plain"]
    assert exp.export([]) == SpanExportResult.FAILURE
    assert exp.force_flush(5) is False
    exp.shutdown()
    assert inner.calls == [5, "shutdown"]

    inner.spans.clear()
    ok = SaefSpanExporter(inner)
    provider = TracerProvider(span_limits=SpanLimits(max_span_attributes=3))
    provider.add_span_processor(SimpleSpanProcessor(ok))
    with provider.get_tracer("t").start_as_current_span("usage", attributes={"extra": 1, **attrs}):
        pass
    span, = inner.spans
    assert "saef.co2e_g" in span.attributes and span.dropped_attributes == 1


def test_helicone_and_langfuse_reject_before_counting(monkeypatch):
    from saef.integrations.helicone import SaefHelicone
    from saef.integrations.langfuse import SaefLangfuse

    monkeypatch.delenv("HELICONE_API_KEY", raising=False)
    hc = SaefHelicone(send=lambda *a: None)
    with pytest.raises(ValueError):
        hc.record("abc", "gpt-4o", 10, 5)
    assert hc.totals()["calls"] == 0
    fake = FakeLangfuse()
    lf = SaefLangfuse(client=fake)
    with pytest.raises(ValueError):
        lf.score("gpt-4o", 10, 5, observation_id="o1")
    assert lf.totals()["calls"] == 0 and fake.calls == []


def test_helicone_retry_with_attach_counts_once():
    from saef.integrations.helicone import SaefHelicone

    calls = []

    def flaky(method, url, body, api_key, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise OSError("not logged yet")

    hc = SaefHelicone(api_key="k", region="eu-west-1", send=flaky)
    with pytest.raises(OSError) as err:
        hc.record("req-1", "gpt-4o-mini", 1000, 500)
    rec = err.value.saef_record
    hc.attach("req-1", rec)
    assert hc.totals()["calls"] == 1
    assert len(calls) > 2


def test_litellm_proxy_handler_instance():
    pytest.importorskip("litellm")
    from litellm.proxy.types_utils.utils import get_instance_fn
    from saef.integrations.litellm import SaefLogger

    assert isinstance(get_instance_fn("saef.integrations.litellm.proxy_handler_instance"), SaefLogger)


def _oi_llm(**extra):
    return {"openinference.span.kind": "LLM", "llm.model_name": "gpt-4o", "llm.token_count.prompt": 1200,
            "llm.token_count.completion": 300, **extra}


def test_otel_exporter_enriches_openinference_span_like_genai():
    tracer, exp, mem = _otel({"region": "eu-west-1"})
    genai = {"gen_ai.request.model": "gpt-4o", "gen_ai.usage.input_tokens": 1200, "gen_ai.usage.output_tokens": 300,
             "gen_ai.usage.cache_read.input_tokens": 800}
    with tracer.start_as_current_span("ChatCompletion", attributes=_oi_llm(**{
        "llm.provider": "openai", "llm.system": "openai", "llm.token_count.prompt_details.cache_read": 800,
        "llm.token_count.prompt_details.cache_write": 100,
    })):
        pass
    with tracer.start_as_current_span("chat gpt-4o", attributes=genai):
        pass
    oi, gen = mem.get_finished_spans()
    keys = [k for k in gen.attributes if k.startswith("saef.")]
    assert keys and {k: oi.attributes[k] for k in keys} == {k: gen.attributes[k] for k in keys}
    assert oi.attributes["llm.token_count.prompt"] == 1200
    t = exp.totals()
    assert t["calls"] == 2 and t["input_tokens"] == 800 and t["cached_input_tokens"] == 1600


def test_otel_exporter_openinference_model_names_cache_and_exclusive_input():
    pytest.importorskip("opentelemetry.sdk")
    from saef.integrations.otel import usage_from_attributes

    assert usage_from_attributes(_oi_llm(**{"llm.response.model_name": "gpt-4o-2024-08-06"}))[0] == "gpt-4o-2024-08-06"
    assert usage_from_attributes({k: v for k, v in _oi_llm().items() if k != "llm.model_name"} | {"llm.request.model_name": "gpt-4o"})[0] == "gpt-4o"
    excl = _oi_llm(**{"llm.token_count.prompt": 100, "llm.token_count.prompt_details.cache_read": 300,
                      "llm.token_count.prompt_details.cache_write": 50})
    assert usage_from_attributes(excl) == ("gpt-4o", 0, 100, 300)
    assert usage_from_attributes(excl, input_includes_cache=False) == ("gpt-4o", 150, 300, 300)
    tracer, exp, mem = _otel()
    with tracer.start_as_current_span("chat", attributes=excl):
        pass
    assert exp.totals()["input_tokens"] == 150 and exp.totals()["cached_input_tokens"] == 300


def test_otel_exporter_genai_wins_over_openinference_and_other_kinds_untouched():
    tracer, exp, mem = _otel({"region": "eu-west-1"})
    with tracer.start_as_current_span("both", attributes=_oi_llm(**{
        "gen_ai.request.model": "claude-sonnet-4-5", "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 50,
    })):
        pass
    for kind in ("EMBEDDING", "CHAIN", "TOOL", "AGENT"):
        with tracer.start_as_current_span(kind, attributes=_oi_llm(**{"openinference.span.kind": kind})):
            pass
    with tracer.start_as_current_span("no kind", attributes={k: v for k, v in _oi_llm().items() if k != "openinference.span.kind"}):
        pass
    both, *rest = mem.get_finished_spans()
    d = direct(model="claude-sonnet-4-5", region="eu-west-1", input_tokens=100, output_tokens=50)
    assert both.attributes["saef.co2e_g"] == pytest.approx(d.kg_co2e * 1000)
    assert not any(k.startswith("saef.") for s in rest for k in s.attributes)
    assert exp.totals()["calls"] == 1


def test_otel_exporter_openinference_unknown_model_is_skipped():
    tracer, exp, mem = _otel()
    with tracer.start_as_current_span("audio", attributes=_oi_llm(**{"llm.model_name": "gpt-4o-mini-audio-preview"})):
        pass
    with tracer.start_as_current_span("no tokens", attributes={"openinference.span.kind": "LLM", "llm.model_name": "gpt-4o"}):
        pass
    assert not any(k.startswith("saef.") for s in mem.get_finished_spans() for k in s.attributes)
    assert exp.totals()["calls"] == 0 and exp.totals()["skipped_calls"] == 1


def test_otel_exporter_reads_real_openinference_openai_attributes():
    pytest.importorskip("openinference.instrumentation.openai")
    openai = pytest.importorskip("openai")
    from types import SimpleNamespace

    from openinference.instrumentation.openai._response_attributes_extractor import _ResponseAttributesExtractor

    usage = SimpleNamespace(total_tokens=1500, prompt_tokens=1200, completion_tokens=300,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=800))
    attrs = dict(_ResponseAttributesExtractor(openai)._get_attributes_from_completion_usage(usage))
    attrs.update({"openinference.span.kind": "LLM", "llm.model_name": "gpt-4o"})
    tracer, exp, mem = _otel({"region": "eu-west-1"})
    with tracer.start_as_current_span("ChatCompletion", attributes=attrs):
        pass
    d = direct(model="gpt-4o", region="eu-west-1", input_tokens=400, cached_input_tokens=800, output_tokens=300, requests=1)
    assert mem.get_finished_spans()[0].attributes["saef.co2e_g"] == pytest.approx(d.kg_co2e * 1000)


_KW = dict(model="gpt-4o", region="eu-west-1")
_LONG = dict(input_tokens=600, cached_input_tokens=400, output_tokens=2000)
_ONE = direct(requests=1, **_KW, **_LONG)
_DEFAULT = direct(**_KW, **_LONG)
_NO_CACHE_DEFAULT = direct(**_KW, input_tokens=1000, output_tokens=2000)
_OPENAI_LONG = {"model": "gpt-4o", "usage": {"prompt_tokens": 1000, "completion_tokens": 2000, "prompt_tokens_details": {"cached_tokens": 400}}}
_OPENAI_NO_CACHE = {"model": "gpt-4o", "usage": {"prompt_tokens": 1000, "completion_tokens": 2000}}


def test_single_call_weight_differs_from_default():
    assert _ONE.kg_co2e > _DEFAULT.kg_co2e


def test_tracker_record_requests():
    t = Tracker(region="eu-west-1")
    assert t.record("gpt-4o", 600, 2000, 400, requests=1)["kg_co2e"] == _ONE.kg_co2e
    assert t.record("gpt-4o", 600, 2000, 400)["kg_co2e"] == _DEFAULT.kg_co2e
    assert t.record("gpt-4o", 1000, 2000, 0, requests=1)["kg_co2e"] == _NO_CACHE_DEFAULT.kg_co2e


def test_openai_response_is_one_request():
    e = estimate_from_response(_OPENAI_LONG, region="eu-west-1")
    assert e.to_dict() == _ONE.to_dict() and e.kg_co2e != _DEFAULT.kg_co2e
    assert estimate_from_response(_OPENAI_NO_CACHE, region="eu-west-1").to_dict() == _NO_CACHE_DEFAULT.to_dict()


def test_litellm_call_is_one_request():
    pytest.importorskip("litellm")
    from saef.integrations.litellm import SaefLogger

    def run(raw):
        lg = SaefLogger(region="eu-west-1")
        resp = NS(model="gpt-4o", usage=NS(**{k: NS(**v) if isinstance(v, dict) else v for k, v in raw["usage"].items()}), _hidden_params={})
        lg.log_success_event({"model": "gpt-4o", "litellm_params": {"custom_llm_provider": "openai"}}, resp, None, None)
        return lg.totals()["kg_co2e"]

    assert run(_OPENAI_LONG) == _ONE.kg_co2e != _DEFAULT.kg_co2e
    assert run(_OPENAI_NO_CACHE) == _NO_CACHE_DEFAULT.kg_co2e


def test_litellm_standard_payload_fallback_is_one_request():
    pytest.importorskip("litellm")
    from saef.integrations.litellm import SaefLogger

    lg = SaefLogger(region="eu-west-1")
    kw = {"model": "gpt-4o", "litellm_params": {"custom_llm_provider": "openai"},
          "standard_logging_object": {"prompt_tokens": 1000, "completion_tokens": 2000}}
    lg.log_success_event(kw, NS(), None, None)
    assert lg.totals()["kg_co2e"] == _NO_CACHE_DEFAULT.kg_co2e


def _lc_usage(inp, out, cache):
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out, "input_token_details": {"cache_read": cache}}


def test_langchain_callback_is_one_request_per_prompt():
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult
    from saef.integrations.langchain import SaefCallbackHandler

    def run(usages):
        h = SaefCallbackHandler(region="eu-west-1")
        rid = uuid.uuid4()
        h.on_chat_model_start({}, [[]], run_id=rid, invocation_params={"model": "gpt-4o"})
        gens = [[ChatGeneration(message=AIMessage(content="hi", usage_metadata=u))] for u in usages]
        h.on_llm_end(LLMResult(generations=gens), run_id=rid)
        return h.totals()["kg_co2e"]

    assert run([_lc_usage(1000, 2000, 400)]) == _ONE.kg_co2e != _DEFAULT.kg_co2e
    assert run([_lc_usage(1000, 2000, 0)]) == _NO_CACHE_DEFAULT.kg_co2e
    two = direct(**_KW, input_tokens=1200, cached_input_tokens=800, output_tokens=4000, requests=2)
    assert run([_lc_usage(1000, 2000, 400)] * 2) == two.kg_co2e


def test_langchain_middleware_is_one_request():
    pytest.importorskip("langchain.agents")
    from saef.integrations.langchain import SaefMiddleware

    def run(cache):
        create_agent, llm = _fake_agent_parts([_lc_usage(1000, 2000, cache)])
        mw = SaefMiddleware(region="eu-west-1")
        create_agent(llm, tools=[], middleware=[mw]).invoke({"messages": [("user", "Hello")]})
        return mw.totals()["kg_co2e"]

    assert run(400) == _ONE.kg_co2e != _DEFAULT.kg_co2e
    assert run(0) == _NO_CACHE_DEFAULT.kg_co2e


def test_llamaindex_call_is_one_request():
    pytest.importorskip("llama_index.core")
    from saef.integrations.llamaindex import SaefEventHandler

    def run(raw):
        h = SaefEventHandler(region="eu-west-1")
        h.handle(_li_chat_end(raw=raw))
        return h.totals()["kg_co2e"]

    assert run(_OPENAI_LONG) == _ONE.kg_co2e != _DEFAULT.kg_co2e
    assert run(_OPENAI_NO_CACHE) == _NO_CACHE_DEFAULT.kg_co2e


def test_haystack_reply_is_one_request():
    pytest.importorskip("haystack")
    from haystack.dataclasses import ChatMessage
    from saef.integrations.haystack import SaefTracker

    def run(raw):
        t = SaefTracker(region="eu-west-1")
        t.run(replies=[ChatMessage.from_assistant("hi", meta=dict(raw))])
        return t.totals()["kg_co2e"]

    assert run(_OPENAI_LONG) == _ONE.kg_co2e != _DEFAULT.kg_co2e
    assert run(_OPENAI_NO_CACHE) == _NO_CACHE_DEFAULT.kg_co2e


def test_otel_span_is_one_request():
    def run(cache):
        tracer, exp, mem = _otel({"region": "eu-west-1"})
        attrs = {"gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai", "gen_ai.response.model": "gpt-4o",
                 "gen_ai.usage.input_tokens": 1000, "gen_ai.usage.output_tokens": 2000}
        if cache:
            attrs["gen_ai.usage.cache_read.input_tokens"] = cache
        with tracer.start_as_current_span("chat gpt-4o", attributes=attrs):
            pass
        return exp.totals()["kg_co2e"]

    assert run(400) == _ONE.kg_co2e != _DEFAULT.kg_co2e
    assert run(0) == _NO_CACHE_DEFAULT.kg_co2e


def test_otel_agent_span_keeps_default_weight():
    def run(extra):
        tracer, exp, mem = _otel({"region": "eu-west-1"})
        attrs = {"gen_ai.request.model": "gpt-4o", "gen_ai.usage.input_tokens": 1000, "gen_ai.usage.output_tokens": 2000,
                 "gen_ai.usage.cache_read.input_tokens": 400, **extra}
        with tracer.start_as_current_span("span", attributes=attrs):
            pass
        return exp.totals()["kg_co2e"]

    assert run({"gen_ai.operation.name": "invoke_agent"}) == _DEFAULT.kg_co2e
    assert run({"gen_ai.operation.name": "some_future_op"}) == _DEFAULT.kg_co2e
    assert run({"openinference.span.kind": "AGENT"}) == _DEFAULT.kg_co2e
    assert run({}) == _ONE.kg_co2e
    assert run({"gen_ai.operation.name": "text_completion"}) == _ONE.kg_co2e
    assert run({"openinference.span.kind": "LLM"}) == _ONE.kg_co2e


def test_langfuse_generation_is_one_request_and_trace_keeps_default():
    from saef.integrations.langfuse import SaefLangfuse

    lf = SaefLangfuse(client=FakeLangfuse(), region="eu-west-1")
    assert lf.score("gpt-4o", 600, 2000, 400, trace_id="t", observation_id="o")["kg_co2e"] == _ONE.kg_co2e
    assert lf.score("gpt-4o", 600, 2000, 400, trace_id="t")["kg_co2e"] == _DEFAULT.kg_co2e
    assert lf.score("gpt-4o", 600, 2000, 400)["kg_co2e"] == _DEFAULT.kg_co2e
    assert lf.score("gpt-4o", 600, 2000, 400, trace_id="t", requests=1)["kg_co2e"] == _ONE.kg_co2e
    many = direct(**_KW, input_tokens=1800, cached_input_tokens=1200, output_tokens=6000, requests=3)
    assert lf.score("gpt-4o", 1800, 6000, 1200, trace_id="t", observation_id="o", requests=3)["kg_co2e"] == many.kg_co2e
    assert lf.score_response(_OPENAI_LONG, trace_id="t")["kg_co2e"] == _ONE.kg_co2e
    assert lf.score_response(_OPENAI_LONG)["kg_co2e"] == _ONE.kg_co2e
    assert lf.score("gpt-4o", 1000, 2000, 0, trace_id="t")["kg_co2e"] == _NO_CACHE_DEFAULT.kg_co2e
    assert lf.score("gpt-4o", 1000, 2000, 0, trace_id="t", observation_id="o")["kg_co2e"] == _NO_CACHE_DEFAULT.kg_co2e


def test_helicone_request_is_one_call_and_aggregate_can_opt_out():
    from saef.integrations.helicone import SaefHelicone

    hc = SaefHelicone(api_key="k", region="eu-west-1", send=lambda *a: None)
    assert hc.record("r1", "gpt-4o", 600, 2000, 400)["kg_co2e"] == _ONE.kg_co2e
    assert hc.record_response(_OPENAI_LONG, "r2")["kg_co2e"] == _ONE.kg_co2e
    assert hc.record("r3", "gpt-4o", 600, 2000, 400, requests=None)["kg_co2e"] == _DEFAULT.kg_co2e
    many = direct(**_KW, input_tokens=1800, cached_input_tokens=1200, output_tokens=6000, requests=3)
    assert hc.record("r4", "gpt-4o", 1800, 6000, 1200, requests=3)["kg_co2e"] == many.kg_co2e
    assert hc.record("r5", "gpt-4o", 1000, 2000)["kg_co2e"] == _NO_CACHE_DEFAULT.kg_co2e


def _openai_n3_completion(n=3):
    from openai.types.chat import ChatCompletion

    return ChatCompletion.model_validate({
        "id": "c1", "object": "chat.completion", "created": 1, "model": "gpt-4o-mini",
        "usage": {"prompt_tokens": 100, "completion_tokens": 300, "total_tokens": 400},
        "choices": [{"index": i, "finish_reason": "stop", "message": {"role": "assistant", "content": f"a{i}"}}
                    for i in range(n)]})


def test_haystack_n_choices_count_the_call_once():
    pytest.importorskip("haystack")
    from haystack.components.generators.chat.openai import _convert_chat_completion_to_chat_message as conv
    from saef.integrations.haystack import SaefTracker

    def run(*completions):
        t = SaefTracker(region="eu-west-1")
        t.run(replies=[conv(c, ch) for c in completions for ch in c.choices])
        return t.totals()

    one = direct(model="gpt-4o-mini", region="eu-west-1", input_tokens=100, output_tokens=300, requests=1)
    n3 = run(_openai_n3_completion())
    assert (n3["calls"], n3["input_tokens"], n3["output_tokens"]) == (1, 100, 300)
    assert n3["kg_co2e"] == one.kg_co2e
    assert run(_openai_n3_completion(1))["kg_co2e"] == one.kg_co2e
    two_calls = run(_openai_n3_completion(), _openai_n3_completion())
    assert (two_calls["calls"], two_calls["output_tokens"]) == (2, 600)
    two_single = run(_openai_n3_completion(1), _openai_n3_completion(1))
    assert (two_single["calls"], two_single["output_tokens"]) == (2, 600)


def test_langchain_n_choices_count_the_call_once():
    pytest.importorskip("langchain_openai")
    from langchain_core.outputs import LLMResult
    from langchain_openai import ChatOpenAI
    from saef.integrations.langchain import SaefCallbackHandler

    def run(n, prompts=1):
        res = ChatOpenAI(model="gpt-4o-mini", api_key="x")._create_chat_result(_openai_n3_completion(n))
        h = SaefCallbackHandler(region="eu-west-1")
        rid = uuid.uuid4()
        h.on_chat_model_start({}, [[]], run_id=rid, invocation_params={"model": "gpt-4o-mini"})
        h.on_llm_end(LLMResult(generations=[list(res.generations)] * prompts, llm_output=res.llm_output), run_id=rid)
        return h.totals()

    one = direct(model="gpt-4o-mini", region="eu-west-1", input_tokens=100, output_tokens=300, requests=1)
    n3 = run(3)
    assert (n3["input_tokens"], n3["output_tokens"]) == (100, 300)
    assert n3["kg_co2e"] == one.kg_co2e == run(1)["kg_co2e"]
    two_prompts = run(3, prompts=2)
    assert (two_prompts["input_tokens"], two_prompts["output_tokens"]) == (200, 600)


def test_pydantic_ai_spans_through_otel_exporter_one_estimate_per_model_request():
    pytest.importorskip("pydantic_ai")
    pytest.importorskip("opentelemetry.sdk")
    from pydantic_ai import Agent, InstrumentationSettings
    from pydantic_ai.capabilities import Instrumentation
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.usage import RequestUsage

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from saef.integrations.otel import SaefSpanExporter

    mem = InMemorySpanExporter()
    exp = SaefSpanExporter(mem, region="eu-west-1")
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exp))
    instrumentation = Instrumentation(settings=InstrumentationSettings(tracer_provider=provider))
    replies = iter([
        ModelResponse(parts=[ToolCallPart("double", {"x": 2})], model_name="gpt-4o",
                      usage=RequestUsage(input_tokens=1200, cache_read_tokens=800, output_tokens=300, output_reasoning_tokens=100)),
        ModelResponse(parts=[TextPart("4")], model_name="gpt-4o",
                      usage=RequestUsage(input_tokens=1000, cache_read_tokens=500, cache_write_tokens=200, output_tokens=50)),
        ModelResponse(parts=[TextPart("Hi")], model_name="claude-sonnet-4-5", usage=RequestUsage(input_tokens=90, output_tokens=10)),
    ])
    agent = Agent(FunctionModel(lambda messages, info: next(replies), model_name="gpt-4o"), capabilities=[instrumentation])

    @agent.tool_plain
    def double(x: int) -> int:
        return 2 * x

    run = agent.run_sync("Double 2")
    agent.run_sync("Hello", model=FunctionModel(lambda messages, info: next(replies), model_name="claude-sonnet-4-5"))
    assert run.usage.input_tokens == 2200 and run.usage.cache_read_tokens == 1300
    chats = [s for s in mem.get_finished_spans() if "saef.co2e_g" in s.attributes]
    expected = [
        direct(requests=1, model="gpt-4o", region="eu-west-1", input_tokens=400, cached_input_tokens=800, output_tokens=300),
        direct(requests=1, model="gpt-4o", region="eu-west-1", input_tokens=500, cached_input_tokens=500, output_tokens=50),
        direct(requests=1, model="claude-sonnet-4-5", region="eu-west-1", input_tokens=90, output_tokens=10),
    ]
    assert [s.attributes["saef.co2e_g"] for s in chats] == [pytest.approx(d.kg_co2e * 1000) for d in expected]
    t = exp.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (3, 990, 1300, 360)
    assert {k: v["calls"] for k, v in t["by_model"].items()} == {"gpt-4o": 2, "claude-sonnet-4-5": 1}


OPENAI_RESPONSE = {
    "id": "resp_1", "object": "response", "created_at": 0, "status": "completed", "model": "gpt-4o-2024-08-06",
    "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                "content": [{"type": "output_text", "text": "Hi there", "annotations": []}]}],
    "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
    "usage": {"input_tokens": 1200, "output_tokens": 300, "total_tokens": 1500,
              "input_tokens_details": {"cached_tokens": 800}, "output_tokens_details": {"reasoning_tokens": 100}},
}
OPENAI_CHAT = {
    "id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini-2024-07-18",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi"}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200,
              "prompt_tokens_details": {"cached_tokens": 600}, "completion_tokens_details": {"reasoning_tokens": 50}},
}


@pytest.fixture
def agents_processor():
    pytest.importorskip("agents")
    httpx = pytest.importorskip("httpx")
    from agents import set_trace_processors
    from agents.tracing.processors import default_processor
    from openai import AsyncOpenAI
    from saef.integrations.openai_agents import SaefTraceProcessor

    def reply(request):
        return httpx.Response(200, json=OPENAI_RESPONSE if request.url.path.endswith("/responses") else OPENAI_CHAT)

    client = AsyncOpenAI(api_key="test", base_url="http://test/v1",
                         http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)))
    processor = SaefTraceProcessor(region="eu-west-1")
    set_trace_processors([processor])
    yield processor, client
    set_trace_processors([default_processor()])


def test_openai_agents_processor_reads_responses_and_chat_completions_models(agents_processor, tmp_path):
    from agents import Agent, OpenAIChatCompletionsModel, OpenAIResponsesModel, Runner

    processor, client = agents_processor
    Runner.run_sync(Agent(name="a", model=OpenAIResponsesModel("gpt-4o", client)), "Hello")
    Runner.run_sync(Agent(name="b", model=OpenAIChatCompletionsModel("gpt-4o-mini", client)), "Hello")
    t = processor.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (2, 800, 1400, 500)
    responses = direct(requests=1, model="gpt-4o-2024-08-06", region="eu-west-1", input_tokens=400, cached_input_tokens=800, output_tokens=300)
    chat = direct(requests=1, model="gpt-4o-mini", region="eu-west-1", input_tokens=400, cached_input_tokens=600, output_tokens=200)
    assert t["by_model"]["gpt-4o-2024-08-06"]["kg_co2e"] == responses.kg_co2e
    assert t["by_model"]["gpt-4o-mini"]["kg_co2e"] == chat.kg_co2e
    assert t["kg_co2e"] == pytest.approx(responses.kg_co2e + chat.kg_co2e)


def test_openai_agents_processor_skips_response_span_without_model_and_logs(agents_processor, tmp_path):
    from agents import Agent, OpenAIChatCompletionsModel, OpenAIResponsesModel, RunConfig, Runner, set_trace_processors
    from saef.integrations.openai_agents import SaefTraceProcessor

    _, client = agents_processor
    log = tmp_path / "saef.jsonl"
    processor = SaefTraceProcessor(log_path=str(log))
    set_trace_processors([processor])
    private = RunConfig(trace_include_sensitive_data=False)
    Runner.run_sync(Agent(name="a", model=OpenAIResponsesModel("gpt-4o", client)), "Hello", run_config=private)
    Runner.run_sync(Agent(name="b", model=OpenAIChatCompletionsModel("gpt-4o-mini", client)), "Hello", run_config=private)
    t = processor.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (1, 400, 600, 200)
    assert t["skipped_calls"] == 1
    line = json.loads(log.read_text())
    assert line["region_id"] == "global-average"
    assert line["model"] == "gpt-4o-mini" and line["span_id"].startswith("span_") and line["trace_id"].startswith("trace_")
    processor.reset()
    assert processor.totals()["calls"] == 0


def _dspy_lm(model, usage):
    dspy = pytest.importorskip("dspy")
    from dspy.lm15 import Message, Response, TextPart, Usage

    class Engine:
        def complete(self, request):
            return Response(id="r1", model=model, message=Message.assistant([TextPart("<answer>blue</answer>")]),
                            finish_reason="stop", usage=Usage(**usage))

    return dspy, dspy.BaseLM(model, engine=Engine(), cache=False)


def test_dspy_usage_tracker_one_estimate_per_lm_call():
    dspy, lm = _dspy_lm("openai/gpt-4o", {"input_tokens": 1200, "output_tokens": 300, "cache_read_tokens": 800,
                                          "cache_write_tokens": 100, "reasoning_tokens": 100})
    from saef.integrations.dspy import SaefUsageTracker

    tracker = SaefUsageTracker(region="eu-west-1")
    predict = dspy.Predict("question -> answer")
    with dspy.context(lm=lm, usage_tracker=tracker):
        assert predict(question="Sky colour?").answer == "blue"
        predict(question="Sea colour?")
    t = tracker.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (2, 800, 1600, 600)
    d = direct(requests=1, model="openai/gpt-4o", region="eu-west-1", input_tokens=400, cached_input_tokens=800, output_tokens=300)
    assert t["kg_co2e"] == pytest.approx(2 * d.kg_co2e)
    assert len(tracker.usage_data["openai/gpt-4o"]) == 2
    tracker.reset()
    assert tracker.totals()["calls"] == 0 and not tracker.usage_data


def test_dspy_usage_tracker_skips_cache_hits_and_empty_usage(monkeypatch, tmp_path):
    dspy, lm = _dspy_lm("openai/gpt-4o-mini", {"input_tokens": 100, "output_tokens": 20})
    from dspy.clients.cache import Cache
    from saef.integrations.dspy import SaefUsageTracker

    monkeypatch.setenv("DSPY_CACHEDIR", str(tmp_path / "default-cache"))
    monkeypatch.setattr(dspy, "cache", Cache(enable_disk_cache=False, enable_memory_cache=True, disk_cache_dir=str(tmp_path)))
    cached_lm = lm.copy(cache=True)
    _, empty_lm = _dspy_lm("openai/gpt-4o-mini", {})
    tracker = SaefUsageTracker()
    predict = dspy.Predict("question -> answer")
    with dspy.context(lm=cached_lm, usage_tracker=tracker):
        predict(question="Sky colour?")
        predict(question="Sky colour?")
    with dspy.context(lm=empty_lm, usage_tracker=tracker):
        predict(question="Sky colour?")
    t = tracker.totals()
    assert (t["calls"], t["input_tokens"], t["output_tokens"]) == (1, 100, 20)
    assert t["by_model"]["openai/gpt-4o-mini"]["kg_co2e"] == direct(model="openai/gpt-4o-mini", region="global-average", input_tokens=100, output_tokens=20).kg_co2e


@pytest.fixture
def crewai_listener(monkeypatch, tmp_path):
    for k, v in (("CREWAI_DISABLE_TELEMETRY", "true"), ("CREWAI_TRACING_ENABLED", "false"), ("CREWAI_DISABLE_VERSION_CHECK", "true")):
        monkeypatch.setenv(k, v)
    # A kickoff writes a task output database and a key file under the user's data directory.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    pytest.importorskip("crewai")
    from crewai.events import crewai_event_bus
    from saef.integrations.crewai import SaefEventListener

    with crewai_event_bus.scoped_handlers():
        yield crewai_event_bus, SaefEventListener(region="eu-west-1")


def test_crewai_listener_real_crew_with_openai_provider(crewai_listener):
    httpx = pytest.importorskip("httpx")
    from crewai import LLM, Agent, Crew, Task
    from openai import OpenAI

    bus, listener = crewai_listener
    body = dict(OPENAI_CHAT, model="gpt-4o-2024-08-06")
    body["choices"] = [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Thought: done\nFinal Answer: Hi there"}}]
    llm = LLM(model="gpt-4o", api_key="test")
    # The native provider takes one client_params dict for its sync and async clients, so a mock transport goes in here.
    llm._client = OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body))))
    agent = Agent(role="Greeter", goal="Greet", backstory="Friendly", llm=llm)
    crew = Crew(agents=[agent], tasks=[Task(description="Say hello", expected_output="A greeting", agent=agent)])
    assert crew.kickoff().raw == "Hi there"
    bus.flush()
    t = listener.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (1, 400, 600, 200)
    assert crew.usage_metrics.prompt_tokens == 1000 and crew.usage_metrics.cached_prompt_tokens == 600
    assert t["kg_co2e"] == direct(requests=1, model="gpt-4o", region="eu-west-1", input_tokens=400, cached_input_tokens=600, output_tokens=200).kg_co2e


@pytest.mark.parametrize("model, usage, expected", [
    ("anthropic/claude-sonnet-4-5", {"input_tokens": 1150, "output_tokens": 40, "total_tokens": 1190,
                                     "cached_prompt_tokens": 1000, "cache_creation_tokens": 50}, (150, 1000, 40)),
    ("gemini/gemini-2.5-flash", {"prompt_token_count": 1000, "candidates_token_count": 200, "completion_tokens": 500,
                                 "total_tokens": 1500, "cached_prompt_tokens": 600, "reasoning_tokens": 300}, (400, 600, 500)),
    ("bedrock/anthropic.claude-sonnet-4-5", {"inputTokens": 100, "outputTokens": 40, "totalTokens": 140,
                                             "cacheReadInputTokens": 300, "cacheWriteInputTokens": 50}, (150, 300, 40)),
    ("gpt-4o", {"total_tokens": 0}, None),
    (None, {"prompt_tokens": 10, "completion_tokens": 5}, None),
])
def test_crewai_listener_provider_usage_shapes(crewai_listener, model, usage, expected):
    from crewai.events import LLMCallCompletedEvent
    from crewai.events.types.llm_events import LLMCallType

    bus, listener = crewai_listener
    bus.emit(None, LLMCallCompletedEvent(model=model, usage=usage, response="ok", call_type=LLMCallType.LLM_CALL, call_id="c1"))
    bus.flush()
    t = listener.totals()
    if expected is None:
        assert t["calls"] == 0
    else:
        assert (t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == expected and t["calls"] == 1


def test_dspy_usage_tracker_counts_every_call_in_dspy_parallel():
    dspy, lm = _dspy_lm("openai/gpt-4o", {"input_tokens": 100, "output_tokens": 20})
    from saef.integrations.dspy import SaefUsageTracker

    tracker = SaefUsageTracker()
    predict = dspy.Predict("question -> answer")
    with dspy.context(lm=lm, usage_tracker=tracker):
        out = dspy.Parallel(num_threads=4, disable_progress_bar=True)([(predict, {"question": str(i)}) for i in range(6)])
    assert [o.answer for o in out] == ["blue"] * 6
    t = tracker.totals()
    assert (t["calls"], t["input_tokens"], t["output_tokens"]) == (6, 600, 120)
    assert len(tracker.usage_data["openai/gpt-4o"]) == 6


def test_dspy_usage_tracker_counts_usage_rolled_up_from_track_usage_once():
    dspy, lm = _dspy_lm("openai/gpt-4o", {"input_tokens": 100, "output_tokens": 20, "cache_read_tokens": 40})
    from saef.integrations.dspy import SaefUsageTracker

    tracker = SaefUsageTracker()
    predict = dspy.Predict("question -> answer")
    with dspy.context(lm=lm, usage_tracker=tracker):
        predict(question="a")
        with dspy.track_usage() as child:
            predict(question="b")
            with dspy.track_usage():
                predict(question="c")
    assert len(child.usage_data["openai/gpt-4o"]) == 2
    with dspy.context(lm=lm, usage_tracker=tracker, track_usage=True):
        predict(question="d")
    t = tracker.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (4, 240, 160, 80)
    assert len(tracker.usage_data["openai/gpt-4o"]) == 4


def test_dspy_usage_tracker_error_is_logged_and_never_breaks_the_call(tmp_path, caplog):
    dspy, lm = _dspy_lm("openai/gpt-4o", {"input_tokens": 100, "output_tokens": 20})
    from saef.integrations.dspy import SaefUsageTracker

    tracker = SaefUsageTracker(log_path=str(tmp_path))
    with dspy.context(lm=lm, usage_tracker=tracker):
        assert dspy.Predict("question -> answer")(question="a").answer == "blue"
    assert "saef: could not estimate" in caplog.text
    assert len(tracker.usage_data["openai/gpt-4o"]) == 1


def _chat(message, usage=(100, 10, 0)):
    return {"id": "chatcmpl_x", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
            "choices": [{"index": 0, "finish_reason": "stop", "message": dict({"role": "assistant"}, **message)}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": usage[0] + usage[1],
                      "prompt_tokens_details": {"cached_tokens": usage[2]}}}


def test_openai_agents_processor_one_estimate_per_call_with_tools_handoff_and_streaming(agents_processor):
    httpx = pytest.importorskip("httpx")
    from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool, set_trace_processors
    from openai import AsyncOpenAI
    from saef.integrations.openai_agents import SaefTraceProcessor

    def call(name, args):
        return {"content": None, "tool_calls": [{"id": "call_" + name, "type": "function",
                                                  "function": {"name": name, "arguments": args}}]}

    replies = iter([
        _chat(call("double", '{"x": 2}'), (1000, 20, 600)),
        _chat(call("transfer_to_b", "{}"), (1100, 10, 0)),
        _chat({"content": "4"}, (300, 5, 0)),
    ])

    def stream_body():
        chunks = [{"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-mini",
                   "choices": [{"index": 0, "delta": {"role": "assistant", "content": t}, "finish_reason": None}]}
                  for t in ("Hi", " there")]
        chunks.append({"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-mini",
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        chunks.append({"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-mini", "choices": [],
                       "usage": {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57,
                                 "prompt_tokens_details": {"cached_tokens": 20}}})
        return "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"

    def reply(request):
        if json.loads(request.content).get("stream"):
            return httpx.Response(200, text=stream_body(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=next(replies))

    client = AsyncOpenAI(api_key="test", base_url="http://test/v1",
                         http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)))
    processor = SaefTraceProcessor(region="eu-west-1")
    set_trace_processors([processor])

    @function_tool
    def double(x: int) -> int:
        return 2 * x

    model = OpenAIChatCompletionsModel("gpt-4o-mini", client)
    b = Agent(name="b", model=model)
    a = Agent(name="a", model=model, tools=[double], handoffs=[b])
    assert Runner.run_sync(a, "Double 2").final_output == "4"
    t = processor.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (3, 1800, 600, 35)

    async def streamed():
        run = Runner.run_streamed(Agent(name="s", model=model), "Hello")
        async for _ in run.stream_events():
            pass
        return run.final_output

    processor.reset()
    import asyncio
    assert asyncio.run(streamed()) == "Hi there"
    t = processor.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (1, 30, 20, 7)


def test_dspy_usage_tracker_module_with_two_lms_and_async_calls():
    dspy, mini = _dspy_lm("openai/gpt-4o-mini", {"input_tokens": 100, "output_tokens": 20})
    _, claude = _dspy_lm("anthropic/claude-sonnet-4-5", {"input_tokens": 1150, "output_tokens": 40, "cache_read_tokens": 1000,
                                                       "cache_write_tokens": 50})
    from saef.integrations.dspy import SaefUsageTracker

    class Engine:
        async def complete(self, request):
            return claude.engine.complete(request)

    claude = claude.copy(async_engine=Engine())
    draft, check = dspy.Predict("question -> answer"), dspy.Predict("question -> answer")
    draft.set_lm(mini)
    check.set_lm(claude)
    tracker = SaefUsageTracker(region="eu-west-1")

    async def run():
        return await check.acall(question="b")

    import asyncio
    with dspy.context(usage_tracker=tracker):
        draft(question="a")
        asyncio.run(run())
    t = tracker.totals()
    assert {k: v["calls"] for k, v in t["by_model"].items()} == {"openai/gpt-4o-mini": 1, "anthropic/claude-sonnet-4-5": 1}
    assert (t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (250, 1000, 60)


def test_crewai_listener_ignores_tool_and_stream_events_and_counts_concurrent_calls(crewai_listener):
    from concurrent.futures import ThreadPoolExecutor

    from crewai.events import LLMCallCompletedEvent, LLMStreamChunkEvent
    from crewai.events.types.llm_events import LLMCallType

    bus, listener = crewai_listener
    bus.emit(None, LLMStreamChunkEvent(model="gpt-4o", chunk="Hi", call_id="c1"))
    bus.emit(None, LLMCallCompletedEvent(model="gpt-4o", usage=None, response="4", call_type=LLMCallType.TOOL_CALL, call_id="c1"))

    def emit(i):
        model = "gpt-4o" if i % 2 else "claude-sonnet-4-5"
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "cached_prompt_tokens": 40}
        bus.emit(None, LLMCallCompletedEvent(model=model, usage=usage, response="ok", call_type=LLMCallType.LLM_CALL, call_id=str(i)))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(emit, range(200)))
    bus.flush()
    t = listener.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (200, 12000, 8000, 2000)
    assert {k: v["calls"] for k, v in t["by_model"].items()} == {"gpt-4o": 100, "claude-sonnet-4-5": 100}


def _smolagents_bodies(*usages, model="gpt-4o-2024-08-06"):
    bodies = []
    for i, (name, args, usage) in enumerate(usages):
        bodies.append({
            "id": f"chatcmpl_{i}", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": f"call_{i}", "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}}]}}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": usage[0] + usage[1],
                      "prompt_tokens_details": {"cached_tokens": usage[2]}},
        })
    return bodies


def test_smolagents_step_callback_counts_each_model_call_with_the_raw_cache_split():
    pytest.importorskip("smolagents")
    httpx = pytest.importorskip("httpx")
    from openai import OpenAI
    from smolagents import OpenAIModel, ToolCallingAgent, tool
    from smolagents.memory import MemoryStep
    from saef.integrations.smolagents import SaefStepCallback

    bodies = _smolagents_bodies(("double", {"x": 2}, (1200, 300, 800)), ("final_answer", {"answer": "4"}, (1000, 200, 600)))
    sent = []

    def reply(request):
        sent.append(request)
        return httpx.Response(200, json=bodies[len(sent) - 1])

    @tool
    def double(x: int) -> int:
        """Doubles a number.

        Args:
            x: the number to double
        """
        return 2 * x

    callback = SaefStepCallback(region="eu-west-1")
    client = OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(reply)))
    agent = ToolCallingAgent(tools=[double], model=OpenAIModel("gpt-4o", client=client),
                             step_callbacks={MemoryStep: callback}, verbosity_level=-1)
    assert agent.run("Double 2") == "4"
    t = callback.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (2, 800, 1400, 500)
    # The served model id from the raw response, not the configured "gpt-4o", and the cache credit smolagents drops.
    assert {k: v["calls"] for k, v in t["by_model"].items()} == {"gpt-4o-2024-08-06": 2}
    first = direct(requests=1, model="gpt-4o-2024-08-06", region="eu-west-1", input_tokens=400, cached_input_tokens=800, output_tokens=300)
    second = direct(requests=1, model="gpt-4o-2024-08-06", region="eu-west-1", input_tokens=400, cached_input_tokens=600, output_tokens=200)
    assert t["kg_co2e"] == pytest.approx(first.kg_co2e + second.kg_co2e)


def _smolagents_offline_model(model_id, replies):
    from smolagents import Model

    class Offline(Model):
        """A model with no raw provider response, as a local or streamed model has."""

        def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
            return next(replies)

    return Offline(model_id=model_id)


def _smolagents_message(content, tool_name=None, usage=(0, 0)):
    from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole
    from smolagents.monitoring import TokenUsage

    calls = None
    if tool_name:
        calls = [ChatMessageToolCall(id="call_1", type="function",
                                     function=ChatMessageToolCallFunction(name=tool_name, arguments={"answer": "blue"}))]
    return ChatMessage(role=MessageRole.ASSISTANT, content=content, tool_calls=calls,
                       token_usage=TokenUsage(input_tokens=usage[0], output_tokens=usage[1]))


def test_smolagents_step_callback_counts_the_planning_call_and_falls_back_to_token_usage():
    pytest.importorskip("smolagents")
    from smolagents import ToolCallingAgent
    from smolagents.memory import MemoryStep
    from saef.integrations.smolagents import SaefStepCallback

    replies = iter([_smolagents_message("Plan: answer it", usage=(500, 40)),
                    _smolagents_message(None, "final_answer", usage=(1000, 200))])
    callback = SaefStepCallback(region="eu-west-1")
    model = _smolagents_offline_model("meta-llama/Llama-3.1-70B-Instruct", replies)
    agent = ToolCallingAgent(tools=[], model=model, step_callbacks={MemoryStep: callback},
                             planning_interval=1, verbosity_level=-1)
    assert agent.run("Sky colour?") == "blue"
    t = callback.totals()
    # One planning call and one action call, the model name from the agent's model, and no cache credit.
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (2, 1500, 0, 240)
    assert {k: v["calls"] for k, v in t["by_model"].items()} == {"meta-llama/Llama-3.1-70B-Instruct": 2}
    plan = direct(model="meta-llama/Llama-3.1-70B-Instruct", region="eu-west-1", input_tokens=500, output_tokens=40)
    act = direct(model="meta-llama/Llama-3.1-70B-Instruct", region="eu-west-1", input_tokens=1000, output_tokens=200)
    assert t["kg_co2e"] == pytest.approx(plan.kg_co2e + act.kg_co2e)
    callback.reset()
    assert callback.totals()["calls"] == 0


def _smolagents_action_step(usage=None, raw=None, step_number=1):
    from smolagents.memory import ActionStep
    from smolagents.models import ChatMessage, MessageRole
    from smolagents.monitoring import Timing, TokenUsage

    message = None if raw is None else ChatMessage(role=MessageRole.ASSISTANT, content="x", raw=raw)
    return ActionStep(step_number=step_number, timing=Timing(start_time=0.0, end_time=1.0),
                      model_output_message=message,
                      token_usage=None if usage is None else TokenUsage(input_tokens=usage[0], output_tokens=usage[1]))


BEDROCK_CONVERSE = {
    "stopReason": "end_turn",
    "output": {"message": {"role": "assistant", "content": [{"text": "Hi"}]}},
    "usage": {"inputTokens": 100, "outputTokens": 40, "totalTokens": 1140,
              "cacheReadInputTokens": 800, "cacheWriteInputTokens": 200},
}


def test_smolagents_step_callback_reads_a_bedrock_raw_response_and_skips_steps_without_a_model(tmp_path):
    pytest.importorskip("smolagents")
    from smolagents.memory import FinalAnswerStep, TaskStep
    from saef.integrations.smolagents import SaefStepCallback

    log = tmp_path / "saef.jsonl"
    callback = SaefStepCallback(region="eu-west-1", log_path=str(log))
    agent = NS(model=NS(model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0"))
    # A Bedrock Converse response has no model and its inputTokens exclude both cache counts.
    callback(_smolagents_action_step(usage=(1100, 40), raw=BEDROCK_CONVERSE), agent=agent)
    callback(_smolagents_action_step(usage=None, raw=None, step_number=2), agent=agent)
    callback(_smolagents_action_step(usage=(0, 0), raw=None, step_number=3), agent=agent)
    callback(TaskStep(task="hello"), agent=agent)
    callback(FinalAnswerStep(output="done"), agent=agent)
    callback(_smolagents_action_step(usage=(10, 5), raw=None, step_number=4), agent=NS(model=NS(model_id=None)))
    t = callback.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (1, 300, 800, 40)
    # The step with zero tokens and the step with no model name; the step with no usage made no completed call.
    assert t["skipped_calls"] == 2
    d = direct(requests=1, model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region="eu-west-1",
               input_tokens=300, cached_input_tokens=800, output_tokens=40)
    assert t["kg_co2e"] == d.kg_co2e
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["step_number"] == 1


def test_smolagents_step_callback_error_is_logged_and_never_breaks_the_run(tmp_path, caplog):
    pytest.importorskip("smolagents")
    from smolagents import ToolCallingAgent
    from smolagents.memory import MemoryStep
    from saef.integrations.smolagents import SaefStepCallback

    replies = iter([_smolagents_message(None, "final_answer", usage=(100, 20))])
    callback = SaefStepCallback(log_path=str(tmp_path))
    agent = ToolCallingAgent(tools=[], model=_smolagents_offline_model("openai/gpt-4o", replies),
                             step_callbacks={MemoryStep: callback}, verbosity_level=-1)
    assert agent.run("Sky colour?") == "blue"
    assert "saef: could not estimate smolagents step" in caplog.text
    assert callback.totals()["calls"] == 1


AUTOGEN_OPENAI = {
    "id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": "gpt-4o-2024-08-06",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi there"}}],
    "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500,
              "prompt_tokens_details": {"cached_tokens": 800}},
}


@pytest.fixture
def autogen_handler():
    pytest.importorskip("autogen_core")
    import logging as _logging

    from autogen_core import EVENT_LOGGER_NAME
    from saef.integrations.autogen import SaefLogHandler

    handler = SaefLogHandler(region="eu-west-1")
    events = _logging.getLogger(EVENT_LOGGER_NAME)
    level = events.level
    events.addHandler(handler)
    events.setLevel(_logging.INFO)
    yield handler
    events.removeHandler(handler)
    events.setLevel(level)


def _autogen_client(reply):
    httpx = pytest.importorskip("httpx")
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    return OpenAIChatCompletionClient(model="gpt-4o", api_key="test",
                                      http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)))


def test_autogen_log_handler_counts_each_model_call_with_the_response_cache_split(autogen_handler):
    pytest.importorskip("autogen_agentchat")
    pytest.importorskip("autogen_ext.models.openai")
    httpx = pytest.importorskip("httpx")
    import asyncio

    from autogen_agentchat.agents import AssistantAgent

    tool_call = dict(AUTOGEN_OPENAI, id="chatcmpl_0")
    tool_call["choices"] = [{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "call_0", "type": "function",
                        "function": {"name": "double", "arguments": json.dumps({"x": 2})}}]}}]
    tool_call["usage"] = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200,
                          "prompt_tokens_details": {"cached_tokens": 600}}
    bodies = [tool_call, AUTOGEN_OPENAI]
    sent = []

    def reply(request):
        sent.append(request)
        return httpx.Response(200, json=bodies[len(sent) - 1])

    def double(x: int) -> int:
        """Doubles a number."""
        return 2 * x

    agent = AssistantAgent("assistant", model_client=_autogen_client(reply), tools=[double],
                           reflect_on_tool_use=True)
    asyncio.run(agent.run(task="Double 2"))
    t = autogen_handler.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (2, 800, 1400, 500)
    assert {k: v["calls"] for k, v in t["by_model"].items()} == {"gpt-4o-2024-08-06": 2}
    first = direct(requests=1, model="gpt-4o-2024-08-06", region="eu-west-1", input_tokens=400, cached_input_tokens=600, output_tokens=200)
    second = direct(requests=1, model="gpt-4o-2024-08-06", region="eu-west-1", input_tokens=400, cached_input_tokens=800, output_tokens=300)
    assert t["kg_co2e"] == pytest.approx(first.kg_co2e + second.kg_co2e)


def test_autogen_log_handler_skips_a_streamed_call_because_it_carries_no_model(autogen_handler):
    pytest.importorskip("autogen_agentchat")
    pytest.importorskip("autogen_ext.models.openai")
    httpx = pytest.importorskip("httpx")
    import asyncio

    from autogen_agentchat.agents import AssistantAgent

    chunks = [
        {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-2024-08-06",
         "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi there"}, "finish_reason": None}]},
        {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-2024-08-06",
         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-2024-08-06", "choices": [],
         "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500,
                   "prompt_tokens_details": {"cached_tokens": 800}}},
    ]

    def reply(request):
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    agent = AssistantAgent("assistant", model_client=_autogen_client(reply), model_client_stream=True)
    result = asyncio.run(agent.run(task="Say hello"))
    assert result.messages[-1].content == "Hi there"
    t = autogen_handler.totals()
    # AutoGen's LLMStreamEndEvent carries its own CreateResult, which has no model field, so nothing is guessed.
    assert (t["calls"], t["skipped_calls"]) == (0, 1)


AUTOGEN_ANTHROPIC = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5-20250929",
    "content": [{"type": "text", "text": "Hi"}], "stop_reason": "end_turn",
    "usage": {"input_tokens": 100, "output_tokens": 40, "cache_read_input_tokens": 800,
              "cache_creation_input_tokens": 200},
}
AUTOGEN_OLLAMA = {"model": "llama3.1:70b", "message": {"role": "assistant", "content": "Hi"},
                  "prompt_eval_count": 500, "eval_count": 60, "done": True}
AUTOGEN_CREATE_RESULT = {"finish_reason": "stop", "content": "Hi", "cached": False,
                         "usage": {"prompt_tokens": 90, "completion_tokens": 10}}


@pytest.mark.parametrize("response, counts, expected", [
    (AUTOGEN_ANTHROPIC, (100, 40), ("claude-sonnet-4-5-20250929", 300, 800, 40)),
    (AUTOGEN_OLLAMA, (500, 60), ("llama3.1:70b", 500, 0, 60)),
    (AUTOGEN_CREATE_RESULT, (90, 10), None),
    # One event is one provider call, so a call that reported no tokens is skipped, not silently dropped.
    (dict(AUTOGEN_OPENAI, usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}), (0, 0), None),
])
def test_autogen_log_handler_reads_each_client_response_shape(autogen_handler, response, counts, expected):
    import logging as _logging

    from autogen_core import EVENT_LOGGER_NAME
    from autogen_core.logging import LLMCallEvent

    _logging.getLogger(EVENT_LOGGER_NAME).info(LLMCallEvent(
        messages=[], response=response, prompt_tokens=counts[0], completion_tokens=counts[1]))
    t = autogen_handler.totals()
    if expected is None:
        assert (t["calls"], t["skipped_calls"]) == (0, 1)
    else:
        model, inp, cached, out = expected
        assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (1, inp, cached, out)
        assert t["kg_co2e"] == direct(requests=1, model=model, region="eu-west-1", input_tokens=inp,
                                      cached_input_tokens=cached, output_tokens=out).kg_co2e


def test_autogen_log_handler_error_is_logged_and_never_breaks_the_call(tmp_path, caplog):
    pytest.importorskip("autogen_core")
    import logging as _logging

    from autogen_core import EVENT_LOGGER_NAME
    from autogen_core.logging import LLMCallEvent
    from saef.integrations.autogen import SaefLogHandler

    handler = SaefLogHandler(log_path=str(tmp_path))
    events = _logging.getLogger(EVENT_LOGGER_NAME)
    events.addHandler(handler)
    events.setLevel(_logging.INFO)
    try:
        events.info(LLMCallEvent(messages=[], response=AUTOGEN_OPENAI, prompt_tokens=1200, completion_tokens=300))
    finally:
        events.removeHandler(handler)
    assert "saef: could not estimate AutoGen" in caplog.text
    assert handler.totals()["calls"] == 1


def _strands_offline_model(model_id, turns):
    """A Strands model that yields the stream events the event loop reads, so no provider is called."""
    pytest.importorskip("strands")
    from strands.models.model import Model

    class Offline(Model):
        def __init__(self):
            self.config = {"model_id": model_id} if model_id else {}
            self._turns = iter(turns)

        def update_config(self, **model_config):
            self.config.update(model_config)

        def get_config(self):
            return self.config

        async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
            raise NotImplementedError

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            usage, stop_reason, tool_use = next(self._turns)
            yield {"messageStart": {"role": "assistant"}}
            if tool_use:
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t1", "name": "double"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps({"x": 2})}}}}
            else:
                yield {"contentBlockDelta": {"delta": {"text": "4"}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": stop_reason}}
            yield {"metadata": {"usage": usage, "metrics": {"latencyMs": 1}}}

    return Offline()


# Bedrock reports cache reads and writes beside inputTokens, so inputTokens + outputTokens != totalTokens.
STRANDS_BEDROCK_USAGE = {"inputTokens": 100, "outputTokens": 300, "totalTokens": 1300,
                         "cacheReadInputTokens": 800, "cacheWriteInputTokens": 100}
# OpenAI counts cache reads inside inputTokens, so the totals agree and nothing is added.
STRANDS_OPENAI_USAGE = {"inputTokens": 1000, "outputTokens": 200, "totalTokens": 1200, "cacheReadInputTokens": 600}


def test_strands_hooks_count_each_model_call_by_the_providers_own_cache_rule():
    pytest.importorskip("strands")
    from strands import Agent, tool
    from saef.integrations.strands import SaefHooks

    @tool
    def double(x: int) -> int:
        """Doubles a number."""
        return 2 * x

    hooks = SaefHooks(region="eu-west-1")
    model = _strands_offline_model("us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                                  [(STRANDS_BEDROCK_USAGE, "tool_use", True), (STRANDS_OPENAI_USAGE, "end_turn", False)])
    agent = Agent(model=model, tools=[double], hooks=[hooks], callback_handler=None)
    assert str(agent("Double 2")).strip() == "4"
    t = hooks.totals()
    # Bedrock: 100 + 800 + 100 = 1000 prompt, 800 of it cached. OpenAI: 1000 prompt, 600 of it cached.
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (2, 600, 1400, 500)
    bedrock = direct(requests=1, model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region="eu-west-1",
                     input_tokens=200, cached_input_tokens=800, output_tokens=300)
    openai = direct(requests=1, model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", region="eu-west-1",
                    input_tokens=400, cached_input_tokens=600, output_tokens=200)
    assert t["kg_co2e"] == pytest.approx(bedrock.kg_co2e + openai.kg_co2e)
    hooks.reset()
    assert hooks.totals()["calls"] == 0


@pytest.mark.parametrize("usage, expected", [
    ({"inputTokens": 100, "outputTokens": 40, "totalTokens": 140}, 100),
    ({"inputTokens": 100, "outputTokens": 40, "totalTokens": 140, "cacheReadInputTokens": 30}, 100),
    ({"inputTokens": 100, "outputTokens": 40, "totalTokens": 940, "cacheReadInputTokens": 800}, 900),
    ({"inputTokens": 100, "outputTokens": 40, "totalTokens": 1040, "cacheReadInputTokens": 800,
      "cacheWriteInputTokens": 100}, 1000),
])
def test_strands_total_prompt_tokens_follows_the_frameworks_own_rule(usage, expected):
    pytest.importorskip("strands")
    from strands.telemetry.metrics import _total_prompt_tokens
    from saef.integrations.strands import total_prompt_tokens

    assert total_prompt_tokens(usage) == expected == _total_prompt_tokens(usage)


def _strands_after_model_call(usage, model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0", exception=None):
    from strands.hooks import AfterModelCallEvent

    message = {"role": "assistant", "content": [{"text": "Hi"}]}
    if usage is not None:
        message["metadata"] = {"usage": usage, "metrics": {"latencyMs": 1}}
    stop = None if exception else AfterModelCallEvent.ModelStopResponse(message=message, stop_reason="end_turn")
    return AfterModelCallEvent(agent=NS(model=_strands_offline_model(model_id, [])), stop_response=stop,
                               exception=exception)


def test_strands_hooks_skip_a_model_without_an_id_or_usage_and_ignore_failed_calls(tmp_path):
    pytest.importorskip("strands")
    from saef.integrations.strands import SaefHooks

    log = tmp_path / "saef.jsonl"
    hooks = SaefHooks(region="eu-west-1", log_path=str(log))
    hooks.record(_strands_after_model_call(STRANDS_OPENAI_USAGE))
    hooks.record(_strands_after_model_call(STRANDS_OPENAI_USAGE, model_id=None))
    hooks.record(_strands_after_model_call(None))
    hooks.record(_strands_after_model_call({"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}))
    hooks.record(_strands_after_model_call(None, exception=RuntimeError("provider down")))
    t = hooks.totals()
    # Skipped: the model without a model_id and the call that reported zero tokens.
    assert (t["calls"], t["skipped_calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (1, 2, 400, 600, 200)
    assert len([line for line in log.read_text().splitlines()]) == 1


def test_strands_hooks_error_is_logged_and_never_breaks_the_model_call(tmp_path, caplog):
    pytest.importorskip("strands")
    from strands import Agent
    from saef.integrations.strands import SaefHooks

    hooks = SaefHooks(log_path=str(tmp_path))
    model = _strands_offline_model("openai/gpt-4o", [(STRANDS_OPENAI_USAGE, "end_turn", False)])
    agent = Agent(model=model, hooks=[hooks], callback_handler=None)
    assert str(agent("Sky colour?")).strip() == "4"
    assert "saef: could not estimate a Strands model call" in caplog.text
    assert hooks.totals()["calls"] == 1



def test_otel_exporter_skips_the_strands_agent_span_that_repeats_its_calls_usage():
    pytest.importorskip("strands")
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry import trace as trace_api
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from strands import Agent
    from saef.integrations.otel import SaefSpanExporter

    mem = InMemorySpanExporter()
    exporter = SaefSpanExporter(mem, region="eu-west-1")
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    previous = trace_api.get_tracer_provider()
    trace_api._TRACER_PROVIDER = provider
    try:
        turns = [(STRANDS_OPENAI_USAGE, "end_turn", False) for _ in range(2)]
        agent = Agent(model=_strands_offline_model("gpt-4o", turns), callback_handler=None)
        agent("one")
        agent("two")
    finally:
        trace_api._TRACER_PROVIDER = previous
    spans = {s.name: s.attributes for s in mem.get_finished_spans()}
    # The agent span's usage is the Agent's running total, 2000 input tokens after the second call, not one call's.
    assert spans["invoke_agent Strands Agents"]["gen_ai.usage.input_tokens"] == 2000
    assert "saef.co2e_g" not in spans["invoke_agent Strands Agents"]
    assert "saef.co2e_g" in spans["chat"]
    t = exporter.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (2, 800, 1200, 400)


def _adk_usage(prompt=0, cached=0, candidates=0, thoughts=0, tool=0):
    from google.genai import types

    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt, cached_content_token_count=cached, candidates_token_count=candidates,
        thoughts_token_count=thoughts, tool_use_prompt_token_count=tool,
        total_token_count=prompt + candidates + thoughts + tool,
    )


def _adk_response(text, usage, model_version="gemini-2.5-flash", partial=False):
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    return LlmResponse(content=types.ModelContent(parts=[types.Part.from_text(text=text)]),
                       model_version=model_version, partial=partial, usage_metadata=usage)


def _adk_runner(plugin, turns):
    from google.adk.agents.llm_agent import LlmAgent
    from google.adk.apps.app import App
    from google.adk.models.base_llm import BaseLlm
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService

    class Offline(BaseLlm):
        model: str = "gemini-2.5-flash"
        turns: list = []
        index: int = -1

        async def generate_content_async(self, llm_request, stream=False):
            self.index += 1
            for reply in self.turns[self.index]:
                yield reply

    app = App(name="offline", root_agent=LlmAgent(name="assistant", model=Offline(turns=turns)), plugins=[plugin])
    return Runner(app=app, session_service=InMemorySessionService())


def _adk_run(runner, texts):
    import asyncio

    from google.genai import types

    async def main():
        session = await runner.session_service.create_session(app_name="offline", user_id="u1")
        out = []
        for text in texts:
            async for event in runner.run_async(
                user_id="u1", session_id=session.id,
                new_message=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
            ):
                if event.content and event.content.parts and not event.partial:
                    out.append(event.content.parts[0].text)
        return out

    return asyncio.run(main())


def test_google_adk_plugin_counts_one_estimate_per_model_call_and_skips_fragments():
    pytest.importorskip("google.adk")
    from saef.integrations.google_adk import SaefPlugin

    plugin = SaefPlugin(region="eu-west-1")
    turns = [
        [_adk_response("Hi", None, partial=True), _adk_response("Hi there", _adk_usage(prompt=1200, cached=800, candidates=300))],
        [_adk_response("Bye", _adk_usage(prompt=500, candidates=100, thoughts=40, tool=50))],
    ]
    assert _adk_run(_adk_runner(plugin, turns), ["Say hello", "Say bye"]) == ["Hi there", "Bye"]
    t = plugin.totals()
    # input is prompt + tool_use_prompt, output is candidates + thoughts, and the cached part of the prompt is cached.
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (2, 950, 800, 440)
    first = direct(requests=1, model="gemini-2.5-flash", region="eu-west-1", input_tokens=400, cached_input_tokens=800, output_tokens=300)
    second = direct(requests=1, model="gemini-2.5-flash", region="eu-west-1", input_tokens=550, output_tokens=140)
    assert t["kg_co2e"] == pytest.approx(first.kg_co2e + second.kg_co2e)


def test_google_adk_plugin_skips_calls_without_a_model_version_or_without_usage(tmp_path):
    pytest.importorskip("google.adk")
    import asyncio

    from saef.integrations.google_adk import SaefPlugin

    log = tmp_path / "saef.jsonl"
    plugin = SaefPlugin(region="eu-west-1", log_path=str(log))

    async def feed():
        for response in (
            _adk_response("a", _adk_usage(prompt=1200, cached=800, candidates=300)),
            _adk_response("b", _adk_usage(prompt=100, candidates=10), model_version=None),
            _adk_response("c", None),
            _adk_response("d", _adk_usage()),
            # A cached count above the prompt count cannot make the uncached input negative.
            _adk_response("e", _adk_usage(prompt=100, cached=400, candidates=10)),
        ):
            # Each response is its own model call: ADK gives every call its own EventActions.
            context = NS(actions=object(), invocation_id="run-1")
            assert await plugin.after_model_callback(callback_context=context, llm_response=response) is None
        # The two calls that reported no usage are counted as skipped once the run ends, not before.
        assert plugin.totals()["skipped_calls"] == 1
        await plugin.after_run_callback(invocation_context=NS(invocation_id="run-1"))

    asyncio.run(feed())
    t = plugin.totals()
    assert (t["calls"], t["skipped_calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (2, 3, 400, 900, 310)
    assert len(log.read_text().splitlines()) == 2
    assert plugin._calls == {}


def test_google_adk_plugin_error_is_logged_and_never_breaks_the_model_call(tmp_path, caplog):
    pytest.importorskip("google.adk")
    from saef.integrations.google_adk import SaefPlugin

    plugin = SaefPlugin(log_path=str(tmp_path))
    turns = [[_adk_response("Hi there", _adk_usage(prompt=1200, cached=800, candidates=300))]]
    assert _adk_run(_adk_runner(plugin, turns), ["Say hello"]) == ["Hi there"]
    assert "saef: could not estimate a Google ADK model call" in caplog.text
    assert plugin.totals()["calls"] == 1


def test_google_adk_app_with_the_plugin_can_be_pickled_and_deep_copied():
    # Vertex AI Agent Engine pickles the App, plugins included, and AdkApp.clone() deep-copies it; the tracker's
    # lock used to make both raise "cannot pickle '_thread.lock' object".
    pytest.importorskip("google.adk")
    import copy
    import pickle

    from google.adk.agents.llm_agent import LlmAgent
    from google.adk.apps.app import App
    from saef.integrations.google_adk import SaefPlugin

    plugin = SaefPlugin(region="eu-west-1")
    plugin._tracker.record("gemini-2.5-flash", 100, 10)
    app = App(name="offline", root_agent=LlmAgent(name="assistant", model="gemini-2.5-flash"), plugins=[plugin])
    for clone in (copy.deepcopy(app), pickle.loads(pickle.dumps(app))):
        restored = clone.plugins[0]
        assert restored.totals()["calls"] == 1
        restored._tracker.record("gemini-2.5-flash", 100, 10)
        assert restored.totals()["calls"] == 2
    assert plugin.totals()["calls"] == 1


def test_tracker_survives_pickle_with_its_totals():
    import pickle

    t = Tracker(region="eu-west-1")
    t.record("gpt-4o", 100, 10)
    restored = pickle.loads(pickle.dumps(t))
    restored.record("gpt-4o", 100, 10)
    assert (t.totals()["calls"], restored.totals()["calls"]) == (1, 2)


def _gemini_client(chunks_per_call):
    """A real google-genai client whose HTTP transport answers each call with the given SSE chunks, offline."""
    httpx = pytest.importorskip("httpx")
    from google import genai
    from google.genai import types

    sent = []

    def reply(request):
        chunks = chunks_per_call[len(sent)]
        sent.append(request)
        if "streamGenerateContent" in request.url.path:
            body = "".join("data: " + json.dumps(c) + "\r\n\r\n" for c in chunks)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
        return httpx.Response(200, json=chunks[-1])

    transport = httpx.MockTransport(reply)
    client = genai.Client(api_key="offline", http_options=types.HttpOptions(
        client_args={"transport": transport}, async_client_args={"transport": transport}))
    return client, sent


def _gemini_chunk(parts, usage, finish=None):
    candidate = {"content": {"role": "model", "parts": parts}, "index": 0}
    if finish:
        candidate["finishReason"] = finish
    return {"candidates": [candidate], "modelVersion": "gemini-2.5-flash", "usageMetadata": usage}


@pytest.mark.parametrize("progressive", [True, False])
def test_google_adk_plugin_counts_a_real_gemini_stream_once_per_call(monkeypatch, progressive):
    # ADK_DISABLE_PROGRESSIVE_SSE_STREAMING makes ADK hand over a merged text response, the function call chunk and a
    # closing response for one call, each complete and each carrying the call's cumulative usage; counting each one
    # used to turn 2 HTTP calls into 4.
    pytest.importorskip("google.adk")
    import asyncio

    from google.adk.agents.llm_agent import LlmAgent
    from google.adk.agents.run_config import RunConfig, StreamingMode
    from google.adk.apps.app import App
    from google.adk.models.google_llm import Gemini
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types
    from saef.integrations.google_adk import SaefPlugin

    if not progressive:
        monkeypatch.setenv("ADK_DISABLE_PROGRESSIVE_SSE_STREAMING", "1")
    early = {"promptTokenCount": 1200, "cachedContentTokenCount": 800, "candidatesTokenCount": 3}
    final = {"promptTokenCount": 1200, "cachedContentTokenCount": 800, "candidatesTokenCount": 300,
             "thoughtsTokenCount": 50}
    client, sent = _gemini_client([
        [_gemini_chunk([{"text": "Let me "}], early),
         _gemini_chunk([{"functionCall": {"name": "double", "args": {"x": 2}}}], final, "STOP")],
        [_gemini_chunk([{"text": "It is "}], early), _gemini_chunk([{"text": "4"}], final, "STOP")],
    ])

    def double(x: int) -> int:
        """Doubles x."""
        return 2 * x

    plugin = SaefPlugin(region="eu-west-1")
    agent = LlmAgent(name="assistant", model=Gemini(model="gemini-2.5-flash", client=client), tools=[double])
    runner = Runner(app=App(name="offline", root_agent=agent, plugins=[plugin]),
                    session_service=InMemorySessionService())

    async def main():
        session = await runner.session_service.create_session(app_name="offline", user_id="u1")
        async for _ in runner.run_async(
            user_id="u1", session_id=session.id, run_config=RunConfig(streaming_mode=StreamingMode.SSE),
            new_message=types.Content(role="user", parts=[types.Part.from_text(text="Double 2")]),
        ):
            pass

    asyncio.run(main())
    assert len(sent) == 2
    t = plugin.totals()
    assert (t["calls"], t["skipped_calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (2, 0, 800, 1600, 700)
    assert plugin._calls == {}


def test_google_adk_plugin_counts_a_split_response_once_and_skips_a_call_without_usage():
    pytest.importorskip("google.adk")
    from google.adk.models.llm_response import LlmResponse
    from saef.integrations.google_adk import SaefPlugin

    plugin = SaefPlugin(region="eu-west-1")
    turns = [
        # As ADK's LiteLlm does: the text response carries the usage, the tool call response that follows does not.
        [_adk_response("Hi", _adk_usage(prompt=1200, cached=800, candidates=300)), _adk_response("there", None)],
        # A backend that reports no usage: a real call that cannot be estimated.
        [LlmResponse(content=_adk_response("Bye", None).content, model_version="gemini-2.5-flash")],
    ]
    assert _adk_run(_adk_runner(plugin, turns), ["Say hello", "Say bye"]) == ["Hi", "there", "Bye"]
    t = plugin.totals()
    assert (t["calls"], t["skipped_calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (1, 1, 400, 800, 300)


def test_google_adk_plugin_does_not_count_a_call_answered_by_before_model_callback():
    pytest.importorskip("google.adk")
    import asyncio

    from google.adk.agents.llm_agent import LlmAgent
    from google.adk.apps.app import App
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types
    from saef.integrations.google_adk import SaefPlugin

    def answer_from_cache(callback_context, llm_request):
        return _adk_response("cached", _adk_usage(prompt=1200, candidates=300))

    plugin = SaefPlugin(region="eu-west-1")
    agent = LlmAgent(name="assistant", model="gemini-2.5-flash", before_model_callback=answer_from_cache)
    runner = Runner(app=App(name="offline", root_agent=agent, plugins=[plugin]),
                    session_service=InMemorySessionService())

    async def main():
        session = await runner.session_service.create_session(app_name="offline", user_id="u1")
        async for _ in runner.run_async(user_id="u1", session_id=session.id,
                                        new_message=types.Content(role="user", parts=[types.Part.from_text(text="hi")])):
            pass

    asyncio.run(main())
    assert (plugin.totals()["calls"], plugin.totals()["skipped_calls"]) == (0, 0)


def _forwarder():
    """One processor on the global tracer provider: frameworks cache their tracers, so tests swap its target."""
    from opentelemetry.sdk.trace import SpanProcessor

    class Forwarding(SpanProcessor):
        target = None

        def on_end(self, span):
            if self.target is not None:
                self.target.on_end(span)

    global _FORWARDER
    if _FORWARDER is None:
        _FORWARDER = Forwarding()
    return _FORWARDER


_FORWARDER = None


@pytest.fixture
def global_span_exporter():
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry import trace as trace_api
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from saef.integrations.otel import SaefSpanExporter

    provider = trace_api.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace_api.set_tracer_provider(provider)
    forwarder = _forwarder()
    if forwarder not in provider._active_span_processor._span_processors:
        provider.add_span_processor(forwarder)
    mem = InMemorySpanExporter()
    exporter = SaefSpanExporter(mem, region="eu-west-1")
    forwarder.target = SimpleSpanProcessor(exporter)
    yield exporter, mem
    forwarder.target = None


@pytest.mark.parametrize("schema", ["1", "2"])
def test_otel_exporter_counts_a_google_adk_call_once_under_either_telemetry_schema(monkeypatch, global_span_exporter, schema):
    # Under ADK's legacy schema the call_llm span repeats the usage of the generate_content span below it, and carries
    # usage on its own when a before_model_callback answered, so the exporter counted a call twice or a call never made.
    pytest.importorskip("google.adk")
    exporter, mem = global_span_exporter
    monkeypatch.setenv("ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN", schema)
    from saef.integrations.google_adk import SaefPlugin

    turns = [[_adk_response("Hi there", _adk_usage(prompt=1200, cached=800, candidates=300))]]
    assert _adk_run(_adk_runner(SaefPlugin(), turns), ["Say hello"]) == ["Hi there"]
    usage_spans = [s for s in mem.get_finished_spans() if "gen_ai.usage.input_tokens" in (s.attributes or {})]
    assert len(usage_spans) == (2 if schema == "1" else 1)
    t = exporter.totals()
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (1, 400, 800, 300)


def test_autogen_log_handler_skips_a_real_stream_that_reported_no_usage(autogen_handler):
    # AutoGen asks for stream usage only with include_usage, so by default a streamed OpenAI call logs 0 and 0 tokens;
    # it used to vanish from the totals instead of being counted as skipped.
    pytest.importorskip("autogen_agentchat")
    pytest.importorskip("autogen_ext.models.openai")
    httpx = pytest.importorskip("httpx")
    import asyncio

    from autogen_agentchat.agents import AssistantAgent

    chunks = [
        {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-2024-08-06",
         "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi there"}, "finish_reason": None}]},
        {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-2024-08-06",
         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    seen = []

    def reply(request):
        seen.append(json.loads(request.content))
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    agent = AssistantAgent("assistant", model_client=_autogen_client(reply), model_client_stream=True)
    assert asyncio.run(agent.run(task="Say hello")).messages[-1].content == "Hi there"
    assert "stream_options" not in seen[0]
    t = autogen_handler.totals()
    assert (t["calls"], t["skipped_calls"]) == (0, 1)


def test_smolagents_step_callback_skips_real_calls_that_report_no_tokens():
    # A model that sets no token_usage leaves the action step's usage at None and the planning step's at 0 and 0;
    # both are real model calls that used to vanish from the totals instead of being counted as skipped.
    pytest.importorskip("smolagents")
    from smolagents import ToolCallingAgent
    from smolagents.memory import MemoryStep
    from saef.integrations.smolagents import SaefStepCallback

    plan, answer = _smolagents_message("Plan: answer it"), _smolagents_message(None, "final_answer")
    plan.token_usage = answer.token_usage = None
    callback = SaefStepCallback(region="eu-west-1")
    agent = ToolCallingAgent(tools=[], model=_smolagents_offline_model("gpt-4o", iter([plan, answer])),
                             step_callbacks={MemoryStep: callback}, planning_interval=1, verbosity_level=-1)
    assert agent.run("Sky colour?") == "blue"
    t = callback.totals()
    assert (t["calls"], t["skipped_calls"]) == (0, 2)


def test_smolagents_step_callback_counts_a_real_streamed_run_without_cache_credit():
    # A streamed call keeps no raw response, so smolagents' prompt count, cache reads inside, is all uncached input.
    pytest.importorskip("smolagents")
    httpx = pytest.importorskip("httpx")
    from openai import OpenAI
    from smolagents import OpenAIModel, ToolCallingAgent
    from smolagents.memory import MemoryStep
    from saef.integrations.smolagents import SaefStepCallback

    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
             "prompt_tokens_details": {"cached_tokens": 600}}

    def chunk(delta, finish=None, with_usage=False):
        c = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4o-2024-08-06",
             "choices": [] if with_usage else [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if with_usage:
            c["usage"] = usage
        return c

    bodies = [
        [chunk({"role": "assistant", "content": "plan"}), chunk({}, "stop"), chunk({}, with_usage=True)],
        [chunk({"role": "assistant", "tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {
            "name": "final_answer", "arguments": json.dumps({"answer": "4"})}}]}),
         chunk({}, "tool_calls"), chunk({}, with_usage=True)],
    ]
    sent = []

    def reply(request):
        sent.append(request)
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in bodies[len(sent) - 1]) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    callback = SaefStepCallback(region="eu-west-1")
    client = OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(reply)))
    agent = ToolCallingAgent(tools=[], model=OpenAIModel("gpt-4o", client=client), step_callbacks={MemoryStep: callback},
                             stream_outputs=True, planning_interval=1, verbosity_level=-1)
    assert agent.run("Double 2") == "4"
    t = callback.totals()
    assert len(sent) == 2
    assert (t["calls"], t["skipped_calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (2, 0, 2000, 0, 200)
    assert {k: v["calls"] for k, v in t["by_model"].items()} == {"gpt-4o": 2}


def test_smolagents_step_callback_counts_a_managed_agent_passed_the_same_callback():
    pytest.importorskip("smolagents")
    httpx = pytest.importorskip("httpx")
    from openai import OpenAI
    from smolagents import OpenAIModel, ToolCallingAgent
    from smolagents.memory import MemoryStep
    from saef.integrations.smolagents import SaefStepCallback

    sent = []

    def reply(request):
        sent.append(request)
        name, args = ("helper", {"task": "compute"}) if len(sent) == 1 else ("final_answer", {"answer": "4"})
        return httpx.Response(200, json=_smolagents_bodies((name, args, (1000, 100, 600)))[0])

    callback = SaefStepCallback(region="eu-west-1")
    model = OpenAIModel("gpt-4o", client=OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(reply))))
    helper = ToolCallingAgent(tools=[], model=model, name="helper", description="Computes things.",
                              step_callbacks={MemoryStep: callback}, verbosity_level=-1)
    manager = ToolCallingAgent(tools=[], model=model, managed_agents=[helper], step_callbacks={MemoryStep: callback},
                               verbosity_level=-1)
    assert manager.run("Double 2") == "4"
    t = callback.totals()
    # The manager's call to the helper, the helper's own call, and the manager's final call: three HTTP calls.
    assert len(sent) == 3
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (3, 1200, 1800, 300)


def _strands_scripted_model(model_id, turns):
    """A Strands model that plays scripted turns: ("text", str), ("tool", name, input), or ("bare", str) without usage."""
    pytest.importorskip("strands")
    from strands.models.model import Model

    class Scripted(Model):
        def __init__(self):
            self.config = {"model_id": model_id}
            self._turns = iter(turns)

        def update_config(self, **model_config):
            self.config.update(model_config)

        def get_config(self):
            return self.config

        async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
            raise NotImplementedError

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            turn = next(self._turns)
            yield {"messageStart": {"role": "assistant"}}
            if turn[0] == "tool":
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t" + turn[1], "name": turn[1]}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(turn[2])}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
            else:
                yield {"contentBlockDelta": {"delta": {"text": turn[1]}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "end_turn"}}
            if turn[0] != "bare":
                yield {"metadata": {"usage": STRANDS_OPENAI_USAGE, "metrics": {"latencyMs": 1}}}

    return Scripted()


def test_strands_hooks_skip_a_real_call_whose_stream_reported_no_usage():
    # Strands fills in zero usage when a provider's stream ends without a metadata event; that call was made and
    # used to vanish from the totals instead of being counted as skipped.
    pytest.importorskip("strands")
    from strands import Agent
    from saef.integrations.strands import SaefHooks

    hooks = SaefHooks(region="eu-west-1")
    agent = Agent(model=_strands_scripted_model("gpt-4o", [("bare", "4"), ("text", "5")]), hooks=[hooks],
                  callback_handler=None)
    agent("one")
    agent("two")
    t = hooks.totals()
    assert (t["calls"], t["skipped_calls"], t["input_tokens"], t["cached_input_tokens"]) == (1, 1, 400, 600)


def test_strands_hooks_count_every_agent_of_a_real_swarm_and_warn_when_given_to_the_swarm(caplog):
    pytest.importorskip("strands")
    from strands import Agent
    from strands.multiagent import Swarm
    from saef.integrations.strands import SaefHooks

    hooks = SaefHooks(region="eu-west-1")
    first = Agent(name="first", hooks=[hooks], callback_handler=None, model=_strands_scripted_model("gpt-4o", [
        ("tool", "handoff_to_agent", {"agent_name": "second", "message": "your turn"}), ("text", "handed over")]))
    second = Agent(name="second", hooks=[hooks], callback_handler=None,
                   model=_strands_scripted_model("gpt-4o", [("text", "done")]))
    assert str(Swarm([first, second])("task").status) == "Status.COMPLETED"
    assert (hooks.totals()["calls"], hooks.totals()["skipped_calls"]) == (3, 0)

    on_swarm = SaefHooks(region="eu-west-1")
    alone = Agent(name="alone", callback_handler=None, model=_strands_scripted_model("gpt-4o", [("text", "done")]))
    assert str(Swarm([alone], hooks=[on_swarm])("task").status) == "Status.COMPLETED"
    assert on_swarm.totals()["calls"] == 0
    assert "SaefHooks on a Swarm counts nothing" in caplog.text


def test_autogen_log_handler_reads_a_real_anthropic_client_response(autogen_handler):
    pytest.importorskip("autogen_agentchat")
    pytest.importorskip("autogen_ext.models.anthropic")
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")
    import asyncio

    from autogen_agentchat.agents import AssistantAgent
    from autogen_ext.models.anthropic import AnthropicChatCompletionClient

    def reply(request):
        return httpx.Response(200, json=AUTOGEN_ANTHROPIC)

    client = AnthropicChatCompletionClient(model="claude-sonnet-4-5", api_key="test")
    try:
        client._client = anthropic.AsyncAnthropic(api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)))
    except TypeError:
        pytest.skip("this anthropic release does not take an httpx client")
    assert asyncio.run(AssistantAgent("assistant", model_client=client).run(task="Hi")).messages[-1].content == "Hi"
    t = autogen_handler.totals()
    # Anthropic's input_tokens exclude the cache: 100 plus 200 written is uncached input, 800 read is cached.
    assert (t["calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (1, 300, 800, 40)
    assert list(t["by_model"]) == ["claude-sonnet-4-5-20250929"]


def test_google_adk_plugin_reads_adks_real_openai_backend():
    # ADK's OpenAILlm sets no model_version, so every call used to be skipped, and it reports the reasoning count in
    # thoughts_token_count while completion_tokens, its candidates_token_count, already includes it.
    pytest.importorskip("google.adk")
    pytest.importorskip("openai")
    openai_llm = pytest.importorskip("google.adk.integrations.openai")
    httpx = pytest.importorskip("httpx")
    from openai import AsyncOpenAI
    from saef.integrations.google_adk import SaefPlugin

    def reply(request):
        return httpx.Response(200, json={
            "id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": "o4-mini-2025-04-16",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi there"}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500,
                      "prompt_tokens_details": {"cached_tokens": 600},
                      "completion_tokens_details": {"reasoning_tokens": 400}},
        })

    client = AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)))
    plugin = SaefPlugin(region="eu-west-1")
    runner = _adk_runner(plugin, [])
    runner.app.root_agent.model = openai_llm.OpenAILlm(model="o4-mini", client=client)
    assert _adk_run(runner, ["Say hello"]) == ["Hi there"]
    t = plugin.totals()
    assert (t["calls"], t["skipped_calls"], t["input_tokens"], t["cached_input_tokens"], t["output_tokens"]) == (1, 0, 400, 600, 500)
    assert list(t["by_model"]) == ["o4-mini"]


@pytest.mark.parametrize("usage, expected", [
    # Gemini: thoughts are apart from candidates, and the total counts both.
    (dict(prompt_token_count=1000, cached_content_token_count=600, candidates_token_count=100,
          thoughts_token_count=400, tool_use_prompt_token_count=50, total_token_count=1550), (450, 600, 500)),
    # ADK's OpenAI and LiteLLM backends: completion_tokens, reasoning inside, plus the reasoning count again.
    (dict(prompt_token_count=1000, cached_content_token_count=600, candidates_token_count=500,
          thoughts_token_count=400, total_token_count=1500), (400, 600, 500)),
    # Anthropic through ADK: thinking moved out of the candidates, total is prompt plus all output.
    (dict(prompt_token_count=1100, cached_content_token_count=800, candidates_token_count=40,
          thoughts_token_count=60, total_token_count=1200), (300, 800, 100)),
    # No total reported: taken as the Gemini shape.
    (dict(prompt_token_count=100, candidates_token_count=10, thoughts_token_count=5), (100, 0, 15)),
])
def test_google_adk_usage_split_tells_disjoint_from_overlapping_reasoning(usage, expected):
    pytest.importorskip("google.adk")
    from google.genai import types
    from saef.integrations.google_adk import usage_split

    assert usage_split(types.GenerateContentResponseUsageMetadata(**usage)) == expected
