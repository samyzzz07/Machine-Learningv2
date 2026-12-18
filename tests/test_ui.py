"""Tests for Streamlit UI components, batch CSV validation and end-to-end AppTest rendering."""

from __future__ import annotations

import pandas as pd
import pytest

from hotel_booking.serving import build_reference_schema
from hotel_booking.ui.batch import MAX_ROWS, validate_csv
from hotel_booking.ui.theme import badge_html, parse_split_contract
from hotel_booking.ui.thinking_orb import build_thinking_orb_html
from hotel_booking.utils.paths import PROJECT_ROOT


def test_thinking_orb_html_fallback_and_escaping() -> None:
    markup = build_thinking_orb_html(
        state="weaving",
        size=64,
        label="Comparing <models> & scoring",
        sublabel="Checking consensus",
        engine_path="nonexistent/engine.es.js",
    )
    assert 'data-orb-state="weaving"' in markup
    assert 'data-orb-source="thinking-orb fallback"' in markup
    assert "Comparing &lt;models&gt; &amp; scoring" in markup


def test_theme_helpers() -> None:
    html = badge_html("LIVE <demo>", "live")
    assert "hb-badge-live" in html
    assert "LIVE &lt;demo&gt;" in html

    df = pd.DataFrame([{"params": '{"split_policy": "80_20", "cv_policy": "5_fold"}'}])
    contract = parse_split_contract(df)
    assert contract["split_policy"] == "80_20"


def test_batch_csv_validation() -> None:
    schema = build_reference_schema("classification")
    presets = list(schema.sample_presets().values())
    valid_csv = pd.DataFrame(presets, columns=schema.feature_names).to_csv(index=False).encode("utf-8")

    rows, errors = validate_csv(valid_csv, schema)
    assert len(rows) == len(presets)
    assert errors == []

    bad_col_csv = b"UnknownCol,LeadTime\n1,10\n"
    with pytest.raises(ValueError, match="Unexpected columns"):
        validate_csv(bad_col_csv, schema)

    too_many = pd.DataFrame([presets[0]] * (MAX_ROWS + 1), columns=schema.feature_names)
    with pytest.raises(ValueError, match=str(MAX_ROWS)):
        validate_csv(too_many.to_csv(index=False).encode("utf-8"), schema)


def test_streamlit_app_renders_all_views_and_inference_dropdown() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # Switch to Reports & Diagnostics
    at.sidebar.radio(key="sidebar_view").set_value("Reports & Diagnostics").run()
    assert not at.exception

    # Switch to Live Inference on Classification and confirm inline model dropdown exists
    at.sidebar.radio(key="sidebar_task").set_value("classification").run()
    at.sidebar.radio(key="sidebar_view").set_value("Live Inference").run()
    assert not at.exception
    cls_picker = next(sb for sb in at.selectbox if sb.label == "Model to use")
    assert all(not opt.endswith("/baseline") for opt in cls_picker.options)

    # Switch to Clustering Live Inference and verify live segment prediction renders cleanly
    at.sidebar.radio(key="sidebar_task").set_value("clustering").run()
    assert not at.exception
    clu_picker = next(sb for sb in at.selectbox if sb.label == "Model to use")
    assert all(not opt.endswith("/baseline") for opt in clu_picker.options)

    # Check Regression Live Inference also excludes any baseline models
    at.sidebar.radio(key="sidebar_task").set_value("regression").run()
    assert not at.exception
    reg_picker = next(sb for sb in at.selectbox if sb.label == "Model to use")
    assert all(not opt.endswith("/baseline") for opt in reg_picker.options)

    # Switch to Dataset Health & EDA
    at.sidebar.radio(key="sidebar_view").set_value("Dataset Health & EDA").run()
    assert not at.exception


def test_switching_between_wide_and_narrow_regression_schemas_prunes_extra_fields() -> None:
    """Switching from a 23-feature model back to a 17-feature V2 model must not leave stale keys."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # Open Live Inference on regression (starts on a 17-feature V2 model)
    at.sidebar.radio(key="sidebar_task").set_value("regression").run()
    at.sidebar.radio(key="sidebar_view").set_value("Live Inference").run()
    assert not at.exception

    picker = next(sb for sb in at.selectbox if sb.label == "Model to use")
    narrow_id = next((opt for opt in picker.options if "HistGradientBoosting" in opt), None)
    wide_id = next(
        (opt for opt in picker.options if "LinearSVR" in opt or "HuberRegressor" in opt),
        None,
    )
    if narrow_id is None or wide_id is None:
        pytest.skip("Both narrow (17-col) and wide (23-col) regression artifacts are required.")

    # Select narrow -> wide (23 features) -> narrow (17 features) in Guided Form
    picker.set_value(narrow_id).run()
    assert not at.exception
    assert not at.error

    picker = next(sb for sb in at.selectbox if sb.label == "Model to use")
    picker.set_value(wide_id).run()
    assert not at.exception
    assert not at.error
    assert len(at.session_state["inf_payload_regression"]) > 17

    picker = next(sb for sb in at.selectbox if sb.label == "Model to use")
    picker.set_value(narrow_id).run()
    assert not at.exception
    assert not at.error, f"Unexpected validation errors after switching back: {[e.value for e in at.error]}"
    assert len(at.session_state["inf_payload_regression"]) == 17

    # Repeat wide -> narrow transition in Raw JSON mode to verify inf_json_regression is pruned too
    at.radio(key="intake_mode_regression").set_value("Raw JSON").run()
    picker = next(sb for sb in at.selectbox if sb.label == "Model to use")
    picker.set_value(wide_id).run()
    assert not at.exception
    assert not at.error

    picker = next(sb for sb in at.selectbox if sb.label == "Model to use")
    picker.set_value(narrow_id).run()
    assert not at.exception
    assert not at.error, f"Unexpected Raw JSON errors after switching back: {[e.value for e in at.error]}"
    assert len(at.session_state["inf_payload_regression"]) == 17
