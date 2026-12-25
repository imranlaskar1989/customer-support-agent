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

"""Local shipping FAQ lookup tool for the customer support workflow."""

import re
from typing import Any

SUPPORTED_TOPICS: tuple[str, ...] = ("rates", "tracking", "delivery", "returns")

SHIPPING_FAQS: dict[str, dict[str, Any]] = {
    "rates": {
        "topic": "rates",
        "title": "Shipping Rates and Pricing",
        "summary": (
            "Shipping rates depend on package weight, dimensions, origin and "
            "destination zones, and the selected service speed (such as standard "
            "or expedited)."
        ),
        "details": [
            "Exact shipping quotes are calculated at checkout or through the shipping rate calculator once destination and package details are entered.",
            "Oversized, heavy, or international shipments may incur additional carrier or customs fees.",
            "Live, company-specific dollar rates are not stored in this general FAQ—check your checkout summary or official rate schedule for exact pricing.",
        ],
    },
    "tracking": {
        "topic": "tracking",
        "title": "Package Tracking",
        "summary": (
            "Once an order ships, a tracking number is provided in your shipping "
            "confirmation email or account order history."
        ),
        "details": [
            "Enter your tracking number on the carrier's tracking page to view scan milestones from label creation through delivery.",
            "Tracking updates can take a short period to appear after a shipping label is first created while the carrier completes its initial intake scan.",
            "This FAQ assistant cannot look up live individual tracking numbers; use the tracking link in your confirmation message for real-time status.",
        ],
    },
    "delivery": {
        "topic": "delivery",
        "title": "Delivery Options and Issues",
        "summary": (
            "Delivery timeframes vary by service level, destination, and carrier "
            "operating days, and are estimated during checkout and on your "
            "tracking page."
        ),
        "details": [
            "If you miss a delivery attempt, the carrier typically leaves a delivery notice explaining whether they will reattempt delivery or hold the parcel at a pickup location.",
            "Address changes or delivery holds should be requested as early as possible before the package goes out for delivery.",
            "If a package is marked delivered but cannot be found, check around alternate entryways, with neighbors or building reception, and review your delivery confirmation details before contacting support.",
        ],
    },
    "returns": {
        "topic": "returns",
        "title": "Returns and Exchanges",
        "summary": (
            "To return an item, initiate a return request using your order "
            "confirmation or account portal to obtain return instructions and a "
            "return shipping label where applicable."
        ),
        "details": [
            "Pack items securely in their original packaging when possible and attach the return label clearly over any previous shipping labels.",
            "Keep your drop-off receipt or return tracking number until your return is received and processed.",
            "If an item arrives damaged or incorrect, photograph the package and item and reference your order details when submitting the return request.",
            "Specific eligibility windows, restocking rules, and refund timelines depend on the merchant's published return policy.",
        ],
    },
}

_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "rates": (
        "rate",
        "rates",
        "cost",
        "price",
        "pricing",
        "fee",
        "fees",
        "quote",
        "expensive",
        "charge",
        "shipping cost",
    ),
    "tracking": (
        "track",
        "tracking",
        "status",
        "where is",
        "locate",
        "scan",
        "tracking number",
        "order #",
        "shipment status",
    ),
    "delivery": (
        "deliver",
        "delivery",
        "arrive",
        "arrival",
        "missed",
        "late",
        "delay",
        "delayed",
        "address",
        "signature",
        "drop off",
        "dropoff",
        "courier",
        "shipping time",
        "transit",
    ),
    "returns": (
        "return",
        "returns",
        "refund",
        "exchange",
        "damaged",
        "broken",
        "send back",
        "label",
        "rma",
        "replace",
    ),
}


def _match_topics(text: str) -> list[str]:
    """Return canonical FAQ topics referenced in the supplied text."""
    normalized = text.lower().strip()
    if not normalized:
        return []

    matched: list[str] = []
    # Direct canonical matches first (supports comma-separated lists like "rates, returns")
    tokens = [
        part.strip() for part in normalized.replace("/", ",").split(",") if part.strip()
    ]
    for token in tokens:
        if token in SUPPORTED_TOPICS and token not in matched:
            matched.append(token)

    # Keyword word-boundary matching across the full text (avoids substring hits like "late" in "chocolate")
    for topic, keywords in _TOPIC_KEYWORDS.items():
        if topic not in matched and any(
            re.search(rf"\b{re.escape(kw)}\b", normalized) for kw in keywords
        ):
            matched.append(topic)

    return matched


def lookup_shipping_faq(topic: str = "", query: str = "") -> dict[str, Any]:
    """Looks up general shipping FAQ guidance for rates, tracking, delivery, or returns.

    Args:
        topic: Canonical shipping topic ('rates', 'tracking', 'delivery', or 'returns'),
            or a comma-separated combination of topics.
        query: Optional customer question or keywords to match against shipping FAQs.

    Returns:
        A dictionary containing matched FAQ guidance or a structured error/not-found
        payload that explains why no match was returned.
    """
    if not isinstance(topic, str) or not isinstance(query, str):
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": (
                "Both topic and query must be strings. Provide a shipping topic "
                "(rates, tracking, delivery, or returns) or a search query."
            ),
        }

    combined = " ".join(part.strip() for part in (topic, query) if part.strip())
    if not combined:
        return {
            "status": "error",
            "error_code": "invalid_input",
            "message": (
                "Provide a valid shipping topic (rates, tracking, delivery, or returns) "
                "or a non-empty search query."
            ),
        }

    if not SHIPPING_FAQS:
        return {
            "status": "error",
            "error_code": "faq_store_unavailable",
            "message": (
                "The shipping FAQ store is currently unavailable. Apologize and "
                "avoid guessing policy details."
            ),
        }

    matched_topics = _match_topics(combined)
    entries = [SHIPPING_FAQS[t] for t in matched_topics if t in SHIPPING_FAQS]

    if not entries:
        return {
            "status": "not_found",
            "error_code": "no_matching_faq",
            "supported_topics": list(SUPPORTED_TOPICS),
            "message": (
                "No FAQ entry matched that topic or query. Do not invent policy "
                "details; let the customer know this topic is not in the FAQ."
            ),
        }

    return {
        "status": "success",
        "matched_topics": [entry["topic"] for entry in entries],
        "faqs": entries,
    }
