# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from langchain_core.messages import AIMessage, ToolMessage, messages_to_dict

from uaef.adapters.langgraph import LangGraphAdapter


@pytest.mark.parametrize("encoding", ["live", "native", "role"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("multi_agent", [False, True])
def test_parallel_tool_results(encoding, reverse, multi_agent):
    calls = [
        {"name": "lookup", "args": {"key": key}, "id": key} for key in ["a", "b", "c"]
    ]
    request = AIMessage(content="", tool_calls=calls)
    replies = [
        ToolMessage(content="timeout", tool_call_id="a", status="error"),
        ToolMessage(content="found", tool_call_id="b"),
        ToolMessage(content="unrelated", tool_call_id="unknown"),
    ]
    if reverse:
        replies.reverse()
    def encode(messages):
        if encoding == "native":
            return messages_to_dict(messages)
        if encoding == "role":
            return [msg.model_dump() for msg in messages]
        return messages

    events = [
        {"agent": {"messages": encode([request])}},
        {"tools": {"messages": encode(replies)}},
    ]
    trace = LangGraphAdapter().transform_to_canonical({
        "agent_node_names": ["agent", "reviewer"] if multi_agent else ["agent"],
        "stream_events": events,
    })
    if multi_agent:
        trace = trace.agent_traces["agent"]
    failed, succeeded, unanswered = trace.tool_calls
    assert failed.error == "timeout"
    assert succeeded.result == "found"
    assert succeeded.error is None
    assert unanswered.result is None


@pytest.mark.parametrize("multi_agent", [False, True])
def test_results_from_multiple_tool_nodes(multi_agent):
    request = AIMessage(content="", tool_calls=[
        {"name": "lookup", "args": {}, "id": "a"},
        {"name": "lookup", "args": {}, "id": "b"},
    ])
    events = [
        {"agent": {"messages": [request]}},
        {"cache": {"messages": [ToolMessage("cached", tool_call_id="b")]}},
        {"remote": {"messages": [ToolMessage("timeout", tool_call_id="a", status="error")]}},
    ]
    if multi_agent:
        events.append({"reviewer": {"messages": [AIMessage("done")]}})

    adapter = LangGraphAdapter()
    trace = adapter.transform_to_canonical({"stream_events": events})
    session, = adapter.transform_to_canonical([{
        "session_id": "s", "turn_id": 1, "stream_events": events,
    }])
    for result in (trace, session["per_turn_traces"][0], session["full_trace"]):
        agent = result.agent_traces["agent"] if multi_agent else result
        first, second = agent.tool_calls
        assert first.error == "timeout"
        assert second.result == "cached"


def test_explicit_tool_node_ignores_other_results():
    request = AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "a"}])
    trace = LangGraphAdapter().transform_to_canonical({
        "tool_node_name": "remote",
        "stream_events": [
            {"agent": {"messages": [request]}},
            {"cache": {"messages": [ToolMessage("stale", tool_call_id="a")]}},
            {"remote": {"messages": [ToolMessage("fresh", tool_call_id="a")]}},
        ],
    })
    assert trace.tool_calls[0].result == "fresh"


def test_replayed_tool_message_does_not_hide_agent():
    request = AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "a"}])
    reply = ToolMessage("found", tool_call_id="a")
    trace = LangGraphAdapter().transform_to_canonical({
        "stream_events": [
            {"agent": {"messages": [request]}},
            {"cache": {"messages": [reply]}},
            {"reviewer": {"messages": [reply, AIMessage("reviewed")]}},
        ],
    })
    assert trace.agent_traces["reviewer"].messages[-1].content == "reviewed"
