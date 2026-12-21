# SPDX-License-Identifier: Apache-2.0

"""Judge response parsing with more than one Bedrock content block."""

import json
from io import BytesIO
from unittest.mock import patch

import pytest

from uaef.llm_judge.bedrock_client import BedrockClient
from uaef.metrics.multi_turn import _invoke_bedrock_judge
from uaef.metrics.response_quality import AnswerRelevanceMetric

SCORE = {"score": 0.75, "reasoning": "Partly correct"}
BLOCKS = [
    {"type": "thinking", "thinking": "intermediate reasoning"},
    {"type": "text", "text": json.dumps(SCORE)},
]


def test_relevance_uses_text_after_thinking():
    with patch("uaef.metrics.response_quality.boto3.client") as client:
        client.return_value.invoke_model.return_value = {
            "body": BytesIO(json.dumps({"content": BLOCKS}).encode())
        }
        result = AnswerRelevanceMetric()._llm_judge_relevance(
            "Question", "Answer", "anthropic.claude-test", 256, 0.0
        )
    assert result == (SCORE["score"], SCORE["reasoning"])


def test_multi_turn_uses_text_after_thinking():
    with patch("uaef.metrics.multi_turn.boto3.client") as client:
        client.return_value.invoke_model.return_value = {
            "body": BytesIO(json.dumps({"content": BLOCKS}).encode())
        }
        assert _invoke_bedrock_judge("Rubric", "Answer", "test") == SCORE


@pytest.fixture
def client():
    with patch.object(BedrockClient, "_create_client"):
        return BedrockClient()


@pytest.mark.parametrize("model_id", ["us.anthropic.claude-test", "fallback"])
def test_bedrock_keeps_metadata_and_ignores_non_text_blocks(client, model_id):
    body = {"content": BLOCKS, "usage": {"output_tokens": 17}, "stop_reason": "end_turn"}
    text, metadata = client._parse_response(model_id, body)
    assert json.loads(text) == SCORE
    assert metadata["usage"] == body["usage"]
    if model_id != "fallback":
        assert metadata["stop_reason"] == "end_turn"


@pytest.mark.parametrize(
    "blocks, expected",
    [
        ([{"text": "legacy"}], "legacy"),
        ([{"type": "tool_use", "text": "ignore"}, {"type": "text", "text": "ok"}], "ok"),
        ([{"type": "text", "text": "one "}, {"type": "text", "text": "two"}], "one two"),
        ([{"type": "redacted_thinking", "data": "private"}], ""),
        ([], ""),
    ],
)
def test_bedrock_text_blocks(client, blocks, expected):
    text, _ = client._parse_response("anthropic.claude-test", {"content": blocks})
    assert text == expected


def test_titan_still_uses_results(client):
    body = {
        "content": BLOCKS,
        "inputTextTokenCount": 20,
        "results": [{"outputText": "Titan response", "tokenCount": 4}],
    }
    text, metadata = client._parse_response("amazon.titan-text", body)
    assert text == "Titan response"
    assert metadata["usage"] == {"input_tokens": 20, "output_tokens": 4}
