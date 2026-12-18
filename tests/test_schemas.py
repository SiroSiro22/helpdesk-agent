"""Tests cho Tính năng #1: Pydantic IntentClassification schema."""

import pytest
from pydantic import ValidationError

from src.schemas import IntentClassification


def test_normalize_order_id_and_phone():
    res = IntentClassification(
        intent="order_lookup",
        order_id=" dh-2026-001 ",
        phone="+84 900-000-001",
        confidence=0.95,
    )
    assert res.intent == "order_lookup"
    assert res.order_id == "DH-2026-001"
    assert res.phone == "0900000001"


def test_parse_json_with_optional_fields():
    res = IntentClassification.model_validate_json(
        '{"intent": "inventory_check", "product_query": "Keychron K2 Pro"}'
    )
    assert res.intent == "inventory_check"
    assert res.order_id is None
    assert res.phone is None
    assert res.product_query == "Keychron K2 Pro"


def test_invalid_intent_raises():
    with pytest.raises(ValidationError):
        IntentClassification(intent="unknown_intent")  # type: ignore[arg-type]


def test_invalid_phone_raises():
    with pytest.raises(ValidationError):
        IntentClassification(intent="order_lookup", phone="abc123")


def test_json_schema_has_required_fields():
    props = IntentClassification.model_json_schema()["properties"]
    assert {"intent", "order_id", "phone", "product_query"}.issubset(props.keys())
