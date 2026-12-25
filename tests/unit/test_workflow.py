# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the shipping FAQ tool and ADK 2.0 customer support workflow."""

import pytest
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.runners import InMemoryRunner
from google.adk.workflow import DEFAULT_ROUTE, START, Workflow
from google.genai import types

from app import tools
from app.agent import (
    DECLINE_MESSAGE,
    ClassificationResult,
    app,
    capture_query,
    decline_unrelated,
    root_agent,
    route_query,
)
from app.tools import SUPPORTED_TOPICS, lookup_shipping_faq


@pytest.mark.parametrize("topic", SUPPORTED_TOPICS)
def test_lookup_shipping_faq_canonical_topics(topic: str) -> None:
    result = lookup_shipping_faq(topic=topic)
    assert result["status"] == "success"
    assert result["matched_topics"] == [topic]
    assert len(result["faqs"]) == 1
    assert result["faqs"][0]["topic"] == topic


def test_lookup_shipping_faq_multiple_topics() -> None:
    result = lookup_shipping_faq(
        topic="rates, returns",
        query="How much is shipping and how do I send back a damaged box?",
    )
    assert result["status"] == "success"
    assert set(result["matched_topics"]) == {"rates", "returns"}
    assert len(result["faqs"]) == 2


def test_lookup_shipping_faq_keyword_match_without_topic() -> None:
    result = lookup_shipping_faq(query="My package was missed during delivery")
    assert result["status"] == "success"
    assert "delivery" in result["matched_topics"]


@pytest.mark.parametrize(
    ("topic", "query"),
    [
        ("", ""),
        ("   ", "   "),
        (123, ""),  # type: ignore[arg-type]
        ("rates", None),  # type: ignore[arg-type]
    ],
)
def test_lookup_shipping_faq_invalid_input(topic: object, query: object) -> None:
    result = lookup_shipping_faq(topic=topic, query=query)  # type: ignore[arg-type]
    assert result["status"] == "error"
    assert result["error_code"] == "invalid_input"


def test_lookup_shipping_faq_no_match() -> None:
    result = lookup_shipping_faq(topic="recipes", query="chocolate chip cookies")
    assert result["status"] == "not_found"
    assert result["error_code"] == "no_matching_faq"
    assert result["supported_topics"] == list(SUPPORTED_TOPICS)


def test_lookup_shipping_faq_store_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools, "SHIPPING_FAQS", {})
    result = lookup_shipping_faq(topic="tracking")
    assert result["status"] == "error"
    assert result["error_code"] == "faq_store_unavailable"


def test_capture_query_extracts_content() -> None:
    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text="  How do I track my package?  ")],
    )
    event = capture_query(content)
    assert event.output == "How do I track my package?"
    assert event.actions.state_delta["user_query"] == "How do I track my package?"


def test_route_query_shipping_and_unrelated() -> None:
    shipping_event = route_query(
        ClassificationResult(category="shipping", reason="Asked about tracking"),
        user_query="How do I track my package?",
    )
    assert shipping_event.output == "How do I track my package?"

    unrelated_event = route_query(
        ClassificationResult(category="unrelated", reason="Asked for a recipe"),
        user_query="Give me a cookie recipe",
    )
    assert unrelated_event.output == "Give me a cookie recipe"


def test_decline_unrelated_emits_message_and_output() -> None:
    events = list(decline_unrelated("Give me a cookie recipe"))
    assert len(events) == 2
    assert events[0].content is not None
    assert events[0].content.parts[0].text == DECLINE_MESSAGE
    assert events[1].output == DECLINE_MESSAGE


def test_root_agent_and_app_exports() -> None:
    assert isinstance(root_agent, Workflow)
    assert root_agent.name == "customer_support_agent"
    assert app.name == "app"
    assert app.root_agent is root_agent


@pytest.mark.asyncio
async def test_workflow_graph_routing_deterministic() -> None:
    """Verify graph execution end-to-end in ADK InMemoryRunner without LLM calls."""

    def stub_classifier(node_input: str) -> ClassificationResult:
        if "track" in node_input.lower():
            return ClassificationResult(category="shipping", reason="tracking query")
        return ClassificationResult(category="unrelated", reason="off-topic query")

    def stub_faq_agent(node_input: str):
        faq = lookup_shipping_faq(query=node_input)
        reply = f"FAQ:{faq['matched_topics'][0]}:{node_input}"
        yield Event(
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=reply)],
            )
        )
        yield Event(output=reply)

    test_wf = Workflow(
        name="customer_support_agent",
        edges=[
            (START, capture_query),
            (capture_query, stub_classifier),
            (stub_classifier, route_query),
            (
                route_query,
                {
                    "shipping": stub_faq_agent,
                    "unrelated": decline_unrelated,
                    DEFAULT_ROUTE: decline_unrelated,
                },
            ),
        ],
    )
    runner = InMemoryRunner(app=App(name="app", root_agent=test_wf))

    # 1. Shipping route
    shipping_session = await runner.session_service.create_session(
        app_name="app", user_id="u1"
    )
    shipping_events = [
        ev
        async for ev in runner.run_async(
            user_id="u1",
            session_id=shipping_session.id,
            new_message=types.Content(
                role="user",
                parts=[types.Part.from_text(text="How do I track my package?")],
            ),
        )
    ]
    shipping_texts = [
        part.text
        for ev in shipping_events
        if ev.content and ev.content.parts
        for part in ev.content.parts
        if part.text
    ]
    assert any(
        t == "FAQ:tracking:How do I track my package?" for t in shipping_texts
    ), f"Unexpected shipping texts: {shipping_texts}"

    # 2. Unrelated route
    unrelated_session = await runner.session_service.create_session(
        app_name="app", user_id="u1"
    )
    unrelated_events = [
        ev
        async for ev in runner.run_async(
            user_id="u1",
            session_id=unrelated_session.id,
            new_message=types.Content(
                role="user",
                parts=[types.Part.from_text(text="Tell me a joke about cats")],
            ),
        )
    ]
    unrelated_texts = [
        part.text
        for ev in unrelated_events
        if ev.content and ev.content.parts
        for part in ev.content.parts
        if part.text
    ]
    assert DECLINE_MESSAGE in unrelated_texts
    assert any(ev.output == DECLINE_MESSAGE for ev in unrelated_events)
