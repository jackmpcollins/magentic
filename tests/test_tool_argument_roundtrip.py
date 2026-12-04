import json
from typing import Any, cast

import pytest

from magentic.chat_model.anthropic_chat_model import message_to_anthropic_message
from magentic.chat_model.function_schema import FunctionCallFunctionSchema
from magentic.chat_model.message import AssistantMessage
from magentic.chat_model.openai_chat_model import message_to_openai_message


def test_history_omits_python_only_positional_default():
    sentinel = object()

    def tool(context: object = sentinel, value: int = 1, /) -> tuple[object, int]:
        return context, value

    schema = FunctionCallFunctionSchema(tool)
    call = schema.parse_args(['{"value": 3}'])
    assert call()[0] is sentinel
    assert call()[1] == 3

    message = AssistantMessage(call)
    openai = cast(dict[str, Any], message_to_openai_message(message))
    arguments = openai["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {"value": 3}

    anthropic = cast(dict[str, Any], message_to_anthropic_message(message))
    assert anthropic["content"][0]["input"] == {"value": 3}
    assert schema.parse_args([arguments])()[0] is sentinel


def test_history_keeps_explicit_values_equal_to_defaults():
    def tool(context: int = 7, value: int = 1, /) -> tuple[int, int]:
        return context, value

    schema = FunctionCallFunctionSchema(tool)

    omitted = schema.parse_args(['{"value": 3}'])
    explicit = schema.parse_args(['{"context": 7, "value": 3}'])

    assert omitted() == explicit() == (7, 3)
    assert json.loads(schema.serialize_args(omitted)) == {"value": 3}
    assert json.loads(schema.serialize_args(explicit)) == {"context": 7, "value": 3}


@pytest.mark.parametrize(
    "arguments",
    ['{"kwargs": {"value": 3}}', '{"args": [], "kwargs": {"value": 3}}'],
    ids=["omitted-varargs", "empty-varargs"],
)
def test_varargs_do_not_consume_named_slot_when_empty(arguments):
    def tool(value: int = 1, *args: int, **kwargs: int) -> int:
        return value

    schema = FunctionCallFunctionSchema(tool)
    call = schema.parse_args([arguments])

    assert call() == 3
    assert schema.parse_args([schema.serialize_args(call)])() == 3
