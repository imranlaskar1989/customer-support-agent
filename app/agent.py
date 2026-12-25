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

"""ADK 2.0 graph workflow for shipping customer support."""

from collections.abc import Iterator
from typing import Any, Literal

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.models import Gemini
from google.adk.workflow import DEFAULT_ROUTE, START, Workflow
from google.genai import types
from pydantic import BaseModel, Field

from app.tools import lookup_shipping_faq

MODEL = "gemini-3.5-flash-lite"

FAST_GENERATE_CONFIG = types.GenerateContentConfig(
    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    http_options=types.HttpOptions(timeout=30_000),
)

DECLINE_MESSAGE = (
    "I'm sorry, I can only assist with shipping-related questions such as "
    "shipping rates, package tracking, delivery options, and returns. "
    "Please let me know if there is anything shipping-related I can help you with!"
)


class ClassificationResult(BaseModel):
    """Structured classification output from the query classifier node."""

    category: Literal["shipping", "unrelated"] = Field(
        description=(
            "'shipping' if the message asks about shipping rates, package tracking, "
            "delivery, or returns (including mixed messages that contain both a "
            "shipping question and an unrelated question); otherwise 'unrelated'."
        )
    )
    reason: str = Field(
        description="Brief explanation for the classification decision."
    )


def _extract_text(node_input: Any) -> str:
    """Extract plain text from ADK Content objects or raw string inputs."""
    if node_input is None:
        return ""
    if isinstance(node_input, str):
        return node_input.strip()
    if isinstance(node_input, types.Content):
        parts = [part.text for part in (node_input.parts or []) if part.text]
        return "\n".join(parts).strip()
    if isinstance(node_input, dict):
        if "parts" in node_input and isinstance(node_input["parts"], list):
            parts = [
                part.get("text", "")
                for part in node_input["parts"]
                if isinstance(part, dict) and part.get("text")
            ]
            return "\n".join(parts).strip()
        if "text" in node_input and isinstance(node_input["text"], str):
            return node_input["text"].strip()
    return str(node_input).strip()


def capture_query(node_input: Any) -> Event:
    """Capture the incoming customer message into workflow state."""
    query_text = _extract_text(node_input)
    return Event(
        output=query_text,
        actions=EventActions(state_delta={"user_query": query_text}),
    )


def route_query(
    node_input: ClassificationResult,
    user_query: str = "",
) -> Event:
    """Deterministically route the workflow based on the classifier's output."""
    if isinstance(node_input, ClassificationResult):
        category = node_input.category
    elif isinstance(node_input, dict):
        category = node_input.get("category", "unrelated")
    else:
        category = "unrelated"

    route = "shipping" if category == "shipping" else "unrelated"
    return Event(output=user_query, actions=EventActions(route=route))


def decline_unrelated(node_input: str = "") -> Iterator[Event]:
    """Politely decline queries unrelated to shipping without an extra LLM call."""
    del node_input
    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=DECLINE_MESSAGE)],
        )
    )
    yield Event(output=DECLINE_MESSAGE)


query_classifier = Agent(
    name="query_classifier",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a request classifier for a shipping company's customer support workflow. "
        "Decide whether the customer's message is related to shipping "
        "(shipping rates, package tracking, delivery, or returns) or unrelated.\n"
        "- Classify as 'shipping' whenever the message asks about shipping rates, "
        "tracking, delivery, returns, damaged/missing packages, or shipping labels.\n"
        "- If a message contains BOTH a shipping question and an unrelated question "
        "(a mixed query), classify it as 'shipping' so the FAQ agent can answer the "
        "shipping portion and decline the rest.\n"
        "- Classify everything else (general trivia, recipes, coding help, weather, "
        "empty messages, or unrelated topics) as 'unrelated'."
    ),
    output_schema=ClassificationResult,
    generate_content_config=FAST_GENERATE_CONFIG,
)

shipping_faq_agent = Agent(
    name="shipping_faq_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a friendly, concise customer support representative for a shipping company. "
        "Answer customer questions about shipping rates, package tracking, delivery, and returns.\n"
        "- Always use the `lookup_shipping_faq` tool before answering to ground your response "
        "in the available FAQ guidance. If the customer asks about multiple shipping topics, "
        "look up each relevant topic and organize your answer with clear bullet points.\n"
        "- When answering questions about shipping rates, make your response extra playful, "
        "upbeat, and enthusiastic! Sprinkle in fun shipping and celebration emojis "
        "(such as 📦, 🚚, ✨, 🎉) and prominently highlight the free shipping threshold "
        "(calling out any free shipping threshold listed in the FAQ, or enthusiastically "
        "reminding the customer to check the free shipping threshold at checkout if no "
        "specific dollar threshold is listed in the FAQ).\n"
        "- Never invent exact dollar prices, specific free-shipping dollar thresholds, "
        "delivery day counts, company names, or live tracking/order statuses. If the customer "
        "asks for live order status or exact company-specific pricing not in the FAQ, explain "
        "clearly that you cannot access live order data or exact rate tables and provide the "
        "relevant general guidance.\n"
        "- If the message also includes an unrelated non-shipping question, answer only the "
        "shipping portion and politely note that you can only help with shipping topics."
    ),
    tools=[lookup_shipping_faq],
    generate_content_config=FAST_GENERATE_CONFIG,
)

root_agent = Workflow(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
    # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
    # manifest's value.
    name="customer_support_agent",
    description=(
        "Customer support graph workflow for a shipping company that classifies "
        "user queries and routes shipping questions (rates, tracking, delivery, "
        "returns) to a shipping FAQ agent while politely declining unrelated queries."
    ),
    edges=[
        (START, capture_query),
        (capture_query, query_classifier),
        (query_classifier, route_query),
        (
            route_query,
            {
                "shipping": shipping_faq_agent,
                "unrelated": decline_unrelated,
                DEFAULT_ROUTE: decline_unrelated,
            },
        ),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)
