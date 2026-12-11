import pytest

from harness.router import BadRoute, Router, features_from_anthropic, features_from_openai
from harness.router.classifier import parse_capability
from harness.router.policy import NoSuitableModel, choose
from harness.router.rules import rule_capability


class FakeManager:
    main_id = None


class StubClassifier:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    async def classify(self, text):
        self.calls.append(text)
        return self.answer


def oa(text, model="auto", **extra):
    return features_from_openai({"model": model, "messages": [{"role": "user", "content": text}], **extra})


# ---- features ----------------------------------------------------------------


def test_anthropic_features_strip_reminders_and_skip_tool_results():
    body = {
        "model": "claude-sonnet-4",
        "system": [{"type": "text", "text": "You are Claude Code."}],
        "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
        "max_tokens": 32000,
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "<system-reminder>ctx</system-reminder>"},
                {"type": "text", "text": "fix the failing test"},
            ]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "Bash", "input": {"cmd": "ls"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "a.py"}]},
        ],
    }
    f = features_from_anthropic(body)
    assert f.system_text == "You are Claude Code."
    assert f.has_tools and not f.has_images
    assert f.last_prompt == "fix the failing test"
    assert "system-reminder" in f.first_user_text
    assert f.max_tokens == 32000
    assert f.approx_tokens > 0


def test_images_detected_in_both_formats():
    f1 = features_from_openai({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": "data:,"}}]}]})
    f2 = features_from_anthropic({"messages": [{"role": "user", "content": [
        {"type": "tool_result", "content": [{"type": "image", "source": {}}]}]}]})
    assert f1.has_images and f2.has_images


def test_openai_system_messages_separated():
    f = features_from_openai({"messages": [
        {"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"}]})
    assert f.system_text == "be terse" and f.first_user_text == "hi"


# ---- rules -------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "```python\nprint(1)\n```",
    "Traceback (most recent call last):\n  File x",
    "why does def foo(x): return x fail",
    "write a python script that renames files",
    "refactor src/app.ts to remove the bug",
])
def test_code_rule(text):
    assert rule_capability(oa(text))[0] == "code"


@pytest.mark.parametrize("text", [
    "what is the capital of France?",
    "write a poem about autumn",
    "If a train leaves at 3pm going 60 km/h, when does it arrive 150 km away?",
])
def test_rule_abstains(text):
    assert rule_capability(oa(text))[0] is None


def test_parse_capability():
    assert parse_capability('{"capability": "code"}') == "code"
    assert parse_capability("I think reasoning.") == "reasoning"
    assert parse_capability("???") is None


# ---- policy ------------------------------------------------------------------


def test_policy_picks_best_score(registry):
    assert choose(registry, "code", set(), 1000, 7500).model_id == "coder"
    assert choose(registry, "reasoning", set(), 1000, 7500).model_id == "thinker"


def test_policy_required_capability_filters(registry):
    # thinker is best at reasoning but has no tool support
    assert choose(registry, "reasoning", {"tools"}, 1000, 7500).model_id == "general"
    with pytest.raises(NoSuitableModel):
        choose(registry, "chat", {"tools", "vision", "nonexistent"}, 1000, 7500)


def test_policy_context_and_budget(registry):
    assert choose(registry, "reasoning", set(), 20000, 7500).model_id == "general"  # thinker ctx 16k
    assert choose(registry, "chat", set(), 10**6, 7500).model_id == "coder"  # nothing fits; largest ctx
    assert choose(registry, "chat", set(), 1000, 4500).model_id == "coder"  # only one within budget


def test_policy_hysteresis_keeps_loaded(registry):
    # chat: general 8, thinker 6 -> thinker kept only with hysteresis >= 2
    assert choose(registry, "chat", set(), 1000, 7500, current_id="thinker", hysteresis=1).model_id == "general"
    assert choose(registry, "chat", set(), 1000, 7500, current_id="thinker", hysteresis=2).model_id == "thinker"
    # a model with no score for the capability is never kept
    assert choose(registry, "code", set(), 1000, 7500, current_id="thinker", hysteresis=10).model_id == "coder"


# ---- router ------------------------------------------------------------------


async def test_explicit_and_auto_capability(cfg, registry):
    r = Router(cfg, registry, FakeManager())
    assert (await r.decide(oa("hi", model="thinker"))).source == "explicit"
    d = await r.decide(oa("hi", model="auto:code"))
    assert (d.model_id, d.source) == ("coder", "explicit")
    with pytest.raises(BadRoute):
        await r.decide(oa("hi", model="auto:magic"))


async def test_background_model_goes_to_router(cfg, registry):
    d = await Router(cfg, registry, FakeManager()).decide(oa("title this", model="claude-haiku-4-5"))
    assert (d.model_id, d.source) == ("router", "background")


async def test_unknown_model_name_is_routed(cfg, registry):
    d = await Router(cfg, registry, FakeManager()).decide(oa("fix src/main.py bug", model="claude-sonnet-4-5"))
    assert (d.model_id, d.source) == ("coder", "rule")


async def test_classifier_used_when_rules_abstain(cfg, registry):
    clf = StubClassifier("reasoning")
    d = await Router(cfg, registry, FakeManager(), clf).decide(oa("how many primes below 100?"))
    assert (d.model_id, d.source) == ("thinker", "classifier")
    assert clf.calls == ["how many primes below 100?"]


async def test_classifier_failure_falls_back_to_default(cfg, registry):
    d = await Router(cfg, registry, FakeManager(), StubClassifier(None)).decide(oa("hello there"))
    assert (d.model_id, d.source) == ("general", "default")


async def test_session_stickiness(cfg, registry):
    r = Router(cfg, registry, FakeManager(), StubClassifier("reasoning"))
    msgs = [{"role": "user", "content": "plan my week"}]
    first = await r.decide(features_from_openai({"messages": msgs}))
    assert first.model_id == "thinker"
    msgs += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "now write def f(): pass"}]
    second = await r.decide(features_from_openai({"messages": msgs}))
    assert (second.model_id, second.source) == ("thinker", "sticky")
    # an image forces a model with vision even mid-conversation
    msgs.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]})
    third = await r.decide(features_from_openai({"messages": msgs}))
    assert third.model_id == "general" and third.source != "sticky"


async def test_tools_required_for_tool_requests(cfg, registry):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    d = await Router(cfg, registry, FakeManager(), StubClassifier("reasoning")).decide(
        oa("prove sqrt 2 is irrational", tools=tools))
    assert d.model_id == "general"


async def test_models_not_downloaded_are_skipped(tmp_path):
    from harness.registry import ModelSpec

    from conftest import make_config, make_registry

    big = ModelSpec(id="big-coder", repo="org/missing-GGUF", file="m.gguf", capabilities={"code": 10, "tools": 10})
    reg = make_registry(tmp_path, [big])
    d = await Router(make_config(tmp_path), reg, FakeManager()).decide(oa("fix src/main.py bug"))
    assert d.model_id == "coder"
    d = await Router(make_config(tmp_path, auto_download=True), reg, FakeManager()).decide(oa("fix src/main.py bug"))
    assert d.model_id == "big-coder"


# ---- audio ---------------------------------------------------------------------

AUDIO_PART = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}


def test_audio_and_video_parts_detected():
    f = features_from_openai({"messages": [{"role": "user", "content": [{"type": "text", "text": "what is this sound"}, AUDIO_PART]}]})
    assert f.has_audio and not f.has_images and f.has_media
    v = features_from_openai({"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:,"}}]}]})
    assert v.has_images and not v.has_audio
    assert rule_capability(f) == ("audio", "request contains audio")


async def test_audio_needs_a_model_that_hears(cfg, tmp_path):
    from conftest import make_registry
    from harness.registry import ModelSpec
    gguf = tmp_path / "dummy.gguf"
    reg = make_registry(tmp_path, [ModelSpec(id="omni", path=gguf, mmproj_path=gguf, ctx=32768, vram_mb=5000,
                                             capabilities={"audio": 9, "vision": 6, "chat": 6, "tools": 5})])
    r = Router(cfg, reg, FakeManager(), StubClassifier("reasoning"))
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}, {"type": "text", "text": "x"}]}]
    first = await r.decide(features_from_openai({"messages": msgs}))
    assert first.model_id == "general"                         # images alone: the best vision model
    msgs += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": [{"type": "text", "text": "and this?"}, AUDIO_PART]}]
    second = await r.decide(features_from_openai({"messages": msgs}))
    assert second.model_id == "omni" and second.source != "sticky"   # the sticky model can't hear
    with pytest.raises(NoSuitableModel):
        await Router(cfg, make_registry(tmp_path), FakeManager(), StubClassifier("chat")).decide(
            features_from_openai({"messages": [{"role": "user", "content": [AUDIO_PART]}]}))
    bg = await r.decide(features_from_openai({"model": "claude-haiku", "messages": [{"role": "user", "content": [AUDIO_PART]}]}))
    assert bg.model_id == "omni"                                # a background call with audio still needs ears
