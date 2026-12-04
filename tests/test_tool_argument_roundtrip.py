import json
from contextlib import nullcontext
from typing import Any, cast

import pytest
from pydantic import ValidationError

from magentic.chat_model.anthropic_chat_model import message_to_anthropic_message
from magentic.chat_model.function_schema import FunctionCallFunctionSchema
from magentic.chat_model.message import AssistantMessage
from magentic.chat_model.openai_chat_model import message_to_openai_message
from magentic.function_call import FunctionCall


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


def tool_with_function(function: str, *operands: int) -> tuple[str, tuple[int, ...]]:
    return function, operands


def tool_with_self(self: str, *operands: int) -> tuple[str, tuple[int, ...]]:
    return self, operands


@pytest.mark.parametrize(
    ("tool", "name"),
    [(tool_with_function, "function"), (tool_with_self, "self")],
    ids=["function", "self"],
)
def test_tool_parameter_can_match_wrapper_parameter(tool, name):
    schema = FunctionCallFunctionSchema(tool)
    call = schema.parse_args([json.dumps({name: "sqrt", "operands": []})])

    assert call() == ("sqrt", ())
    history = schema.serialize_args(call)
    assert json.loads(history) == {name: "sqrt"}
    assert schema.parse_args([history])() == ("sqrt", ())


def test_logfire_fallback_keeps_self_in_the_tool_call_and_history(monkeypatch):
    class FallbackLogfire:
        # The optional logfire-api shim accepts self as a keyword.
        def span(self, *args, **kwargs):
            assert args == ("Executing function call tool",)
            assert kwargs == {"tool.self": "sqrt", "value": 3}
            return nullcontext()

    monkeypatch.setattr("magentic.function_call.logfire", FallbackLogfire())
    seen = []

    def tool(self: str, value: int) -> str:
        seen.append((self, value))
        return self

    schema = FunctionCallFunctionSchema(tool)
    payload = {"self": "sqrt", "value": 3}
    call = schema.parse_args([json.dumps(payload)])

    assert call() == "sqrt"
    assert seen == [("sqrt", 3)]
    assert call.arguments == payload
    assert json.loads(schema.serialize_args(call)) == payload


def test_function_call_constructor_still_accepts_callable_by_keyword():
    assert FunctionCall(function=lambda: 1)() == 1


def test_history_preserves_extra_key_with_omitted_positional_default():
    def tool(
        prefix: int = 5, context: int = 1, /, value: int = 2, *args: int, **extras: int
    ) -> tuple[int, int, int, dict[str, int]]:
        return prefix, context, value, extras

    payload = {"value": 3, "extras": {"context": 4}}
    schema = FunctionCallFunctionSchema(tool)
    call = schema.parse_args([json.dumps({**payload, "args": []})])

    assert call() == (5, 1, 3, {"context": 4})
    message = AssistantMessage(call)
    openai = cast(dict[str, Any], message_to_openai_message(message))
    arguments = openai["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == payload
    anthropic = cast(dict[str, Any], message_to_anthropic_message(message))
    assert anthropic["content"][0]["input"] == payload
    assert schema.parse_args([arguments])() == (5, 1, 3, {"context": 4})


def test_same_named_extra_does_not_supply_required_positional_only_parameter():
    def tool(context: int, /, **extras: int) -> int:
        return context

    schema = FunctionCallFunctionSchema(tool)
    with pytest.raises(ValidationError, match="context"):
        schema.parse_args(['{"extras": {"context": 4}}'])
