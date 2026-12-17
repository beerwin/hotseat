from hotseat.api.normalize import normalize_anthropic, normalize_openai


def test_anthropic_inline_system_moves_to_top():
    body = {
        "system": [{"type": "text", "text": "A", "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "system", "content": [{"type": "text", "text": "B"}]},
            {"role": "assistant", "content": "ok"},
            {"role": "system", "content": "C"},
        ],
    }
    out = normalize_anthropic(body)
    assert [b["text"] for b in out["system"]] == ["A", "B", "C"]
    assert out["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert [m["role"] for m in out["messages"]] == ["user", "assistant"]
    assert body["messages"][1]["role"] == "system"  # input untouched


def test_anthropic_string_system_and_no_op():
    out = normalize_anthropic({"system": "A", "messages": [{"role": "system", "content": "B"}]})
    assert [b["text"] for b in out["system"]] == ["A", "B"]
    body = {"system": "A", "messages": [{"role": "user", "content": "x"}]}
    assert normalize_anthropic(body) is body


def test_openai_system_messages_merged_first():
    body = {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "A"},
        {"role": "developer", "content": [{"type": "text", "text": "B"}]},
    ]}
    out = normalize_openai(body)
    assert out["messages"][0] == {"role": "system", "content": "A\n\nB"}
    assert [m["role"] for m in out["messages"]] == ["system", "user"]
    ok = {"messages": [{"role": "system", "content": "A"}, {"role": "user", "content": "x"}]}
    assert normalize_openai(ok) is ok
