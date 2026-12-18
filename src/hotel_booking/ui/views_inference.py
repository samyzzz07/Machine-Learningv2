"""Live Inference Intake view with inline model dropdown, presets, JSON & Batch CSV."""

from __future__ import annotations

import importlib.util
import json
import re
import time
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from hotel_booking.serving import (
    FeatureSpec,
    InferenceService,
    InputSchema,
    ModelArtifact,
    ModelLoadError,
    PredictionResult,
    summarize_results,
)
from hotel_booking.serving.schemas import is_null
from hotel_booking.ui.batch import render_batch
from hotel_booking.ui.theme import PALETTE, badge_html
from hotel_booking.ui.thinking_orb import render_thinking_orb
from hotel_booking.utils.paths import PROJECT_ROOT

_TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
_CATBOOST_AVAILABLE = importlib.util.find_spec("catboost") is not None


def format_artifact_option(artifact: ModelArtifact) -> str:
    """Human-friendly label shown in model dropdowns."""
    label = artifact.label()
    if artifact.extra_metadata.get("requires_torch") and not _TORCH_AVAILABLE:
        label += " · requires PyTorch"
    elif artifact.extra_metadata.get("requires_catboost") and not _CATBOOST_AVAILABLE:
        label += " · requires CatBoost"
    elif artifact.extra_metadata.get("supports_live_predict") is False:
        label += " · fit-only"
    return label


def _sync_widget_state(task: str, schema: InputSchema, payload: dict[str, Any]) -> None:
    aligned = {spec.name: payload.get(spec.name, spec.default) for spec in schema.features}
    memory_key = f"inf_memory_{task}"
    memory = dict(st.session_state.get(memory_key, {}))
    memory.update(aligned)
    st.session_state[memory_key] = memory
    st.session_state[f"inf_payload_{task}"] = aligned
    st.session_state[f"inf_json_{task}"] = json.dumps(aligned, indent=2)
    for spec in schema.features:
        val = aligned[spec.name]
        key = f"fld_{task}_{spec.name}"
        if spec.dtype == "categorical":
            st.session_state[key] = "" if val is None else str(val)
        elif spec.dtype == "binary":
            st.session_state[key] = 1 if int(val or 0) else 0
        elif spec.dtype == "int":
            min_v = int(spec.min_value) if spec.min_value is not None else 0
            max_v = int(spec.max_value) if spec.max_value is not None else 10000
            cur = int(val) if val is not None else min_v
            st.session_state[key] = max(min_v, min(max_v, cur))
        else:
            min_f = float(spec.min_value) if spec.min_value is not None else 0.0
            max_f = float(spec.max_value) if spec.max_value is not None else 10000.0
            cur_f = float(val) if val is not None else min_f
            st.session_state[key] = max(min_f, min(max_f, cur_f))


def _render_feature_input(task: str, spec: FeatureSpec, current_value: Any) -> Any:
    key = f"fld_{task}_{spec.name}"
    label = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", spec.name)
    help_text = f"{spec.description} ({spec.hint()})" if spec.description else spec.hint()

    if spec.dtype == "categorical":
        if spec.allowed_values and not spec.high_cardinality:
            options = list(spec.allowed_values)
            if spec.nullable and "" not in options:
                options = [""] + options
            cur = "" if current_value is None else str(current_value)
            if cur not in options:
                options.append(cur)
            if key not in st.session_state or st.session_state[key] not in options:
                st.session_state[key] = cur
            chosen = st.selectbox(
                label,
                options=options,
                format_func=lambda v: "(none / null)" if v == "" else v,
                help=help_text,
                key=key,
            )
            return None if chosen == "" else chosen
        cur = "" if current_value is None else str(current_value)
        if key not in st.session_state:
            st.session_state[key] = cur
        entered = st.text_input(label, help=help_text, key=key)
        return None if is_null(entered) else entered.strip()

    if spec.dtype == "binary":
        cur = int(current_value) if current_value is not None else 0
        if key not in st.session_state:
            st.session_state[key] = 1 if cur else 0
        return int(
            st.selectbox(
                label,
                options=[0, 1],
                format_func=lambda v: "1 · Yes" if v == 1 else "0 · No",
                help=help_text,
                key=key,
            )
        )

    if spec.dtype == "int":
        min_v = int(spec.min_value) if spec.min_value is not None else 0
        max_v = int(spec.max_value) if spec.max_value is not None else 10000
        cur = int(current_value) if current_value is not None else min_v
        cur = max(min_v, min(max_v, cur))
        if key not in st.session_state:
            st.session_state[key] = cur
        return int(
            st.number_input(
                label,
                min_value=min_v,
                max_value=max_v,
                step=1,
                help=help_text,
                key=key,
            )
        )

    min_f = float(spec.min_value) if spec.min_value is not None else 0.0
    max_f = float(spec.max_value) if spec.max_value is not None else 10000.0
    cur_f = float(current_value) if current_value is not None else min_f
    cur_f = max(min_f, min(max_f, cur_f))
    if key not in st.session_state:
        st.session_state[key] = cur_f
    return float(
        st.number_input(
            label,
            min_value=min_f,
            max_value=max_f,
            step=1.0,
            format="%.2f",
            help=help_text,
            key=key,
        )
    )


def _render_single_result_card(result: PredictionResult, artifact: ModelArtifact) -> None:
    if not result.ok:
        st.error(f"Prediction failed for `{result.model_name}`:\n\n{result.error}")
        return

    badge = (
        badge_html("DEMO SAMPLE", "demo")
        if result.metadata.get("is_demo")
        else badge_html("LIVE ARTIFACT", "live")
    )
    kicker_noun = "SEGMENT ASSIGNMENT" if artifact.task == "clustering" else f"{artifact.task.upper()} FORECAST"
    st.markdown(
        f"""
        <div class="hb-result-card">
            <div class="hb-result-kicker">{kicker_noun} · {badge}</div>
            <div class="hb-result-value">{result.prediction_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Latency", f"{result.latency_ms:.2f} ms")
    m2.metric("Stage", result.stage)
    m3.metric("Rank", f"#{artifact.rank}" if artifact.rank is not None else "—")

    # Classification outputs: clearly distinguish probability vs SVM decision score
    if result.task == "classification":
        if result.score_kind == "decision_score" and result.decision_score is not None:
            st.info(
                f"**SVM decision score:** `{result.decision_score:+.4f}` "
                f"(fixed margin threshold: `0.00` — decision scores are not probabilities)."
            )
        elif result.probability is not None:
            st.write(
                f"**Estimated cancellation risk score:** `{result.probability:.1%}` "
                f"(active decision threshold: `{result.decision_threshold:.2f}`; uncalibrated)"
            )
            st.progress(min(max(float(result.probability), 0.0), 1.0))

        member_scores = result.metadata.get("member_scores")
        if isinstance(member_scores, dict) and member_scores:
            with st.expander("Ensemble Member Scores"):
                rows = [
                    {
                        "Member": k,
                        "Score Type": "Decision score" if "svm" in k.lower() else "Probability",
                        "Score": round(float(v), 4),
                    }
                    for k, v in member_scores.items()
                ]
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # Clustering outputs: soft GMM membership probabilities & persona metadata
    if result.task == "clustering":
        if result.probabilities:
            prob_df = pd.DataFrame(
                [{"Segment": k, "Probability": v} for k, v in result.probabilities.items()]
            )
            chart = (
                alt.Chart(prob_df)
                .mark_bar(cornerRadiusEnd=4, color=PALETTE["teal"])
                .encode(
                    y=alt.Y("Segment:N", sort="-x", title=None),
                    x=alt.X("Probability:Q", title="Membership Probability", scale=alt.Scale(domain=[0, 1])),
                    tooltip=["Segment:N", alt.Tooltip("Probability:Q", format=".1%")],
                )
                .properties(height=max(140, len(prob_df) * 28))
            )
            st.altair_chart(chart, width="stretch")

        strategy = result.metadata.get("strategy")
        adr_mean = result.metadata.get("adr_mean")
        cancel_pct = result.metadata.get("cancel_rate_pct")
        if adr_mean is not None or cancel_pct is not None:
            s1, s2 = st.columns(2)
            if adr_mean is not None:
                s1.metric("Segment Avg ADR (post-hoc)", f"€{float(adr_mean):.2f}")
            if cancel_pct is not None:
                s2.metric("Segment Cancel Rate (post-hoc)", f"{float(cancel_pct):.1f}%")
        if strategy:
            st.caption(f"**Recommended strategy:** {strategy}")

    if result.uncertainty:
        u = result.uncertainty
        spread = (
            f"**Range across {int(u['n_members'])} members:** "
            f"`{u['min']:.2f}` to `{u['max']:.2f}` (std `{u['std']:.2f}`)"
        )
        if "p10" in u and "p90" in u:
            spread += f" · P10–P90 `{u['p10']:.2f}`–`{u['p90']:.2f}`"
        st.markdown(spread)

    with st.expander("Model Metadata & Artifact Provenance"):
        meta_rows = [
            {"Field": "Model ID", "Value": result.model_id},
            {"Field": "Artifact Path", "Value": result.artifact_path},
            {
                "Field": f"CV {artifact.primary_metric_name or 'Metric'}",
                "Value": (
                    f"{artifact.primary_metric_cv:.4f}"
                    if artifact.primary_metric_cv is not None
                    else "—"
                ),
            },
            {
                "Field": "Holdout Check",
                "Value": (
                    f"{artifact.primary_metric_holdout:.4f}"
                    if artifact.primary_metric_holdout is not None
                    else "—"
                ),
            },
        ]
        st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)


def _render_compare_panel(
    results: list[PredictionResult],
    artifacts_by_id: dict[str, ModelArtifact],
) -> None:
    good = [r for r in results if r.ok]
    errors = [r for r in results if not r.ok]
    for err in errors:
        st.warning(f"Skipped `{err.model_name}`: {err.error}")
    if not good:
        st.error("All selected models failed to produce a prediction.")
        return

    summary = summarize_results(good)
    task = good[0].task
    if task == "classification":
        c1, c2, c3 = st.columns(3)
        c1.metric("Consensus Label", summary["majority_label"])
        c2.metric("Canceled Votes", f"{summary['votes_canceled']} / {summary['n_models']}")
        mean_p = summary.get("mean_probability")
        c3.metric("Mean Risk Score", f"{mean_p:.1%}" if mean_p is not None else "Decision scores")
    elif task == "clustering":
        c1, c2, c3 = st.columns([2.2, 1.0, 1.0])
        c1.metric(
            "Consensus Profile",
            str(summary.get("modal_profile") or f"Segment {summary['modal_segment']}"),
        )
        c2.metric("Agreement", f"{summary['modal_count']} / {summary['n_models']}")
        c3.metric(
            "Distinct Profiles",
            str(summary.get("unique_profiles", summary["unique_segments"])),
        )
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean ADR", f"€{summary['mean']:.2f}")
        c2.metric("Median ADR", f"€{summary['median']:.2f}")
        c3.metric("Model Spread", f"€{summary['spread']:.2f}")

    rows = []
    for r in good:
        art = artifacts_by_id.get(r.model_id)
        numeric_val = (
            r.probability
            if task == "classification" and r.score_kind == "probability"
            else (r.prediction if task == "regression" else None)
        )
        score_text = (
            f"{r.probability:.1%}"
            if task == "classification" and r.probability is not None
            else (
                f"{r.decision_score:+.3f} (SVM)"
                if r.score_kind == "decision_score" and r.decision_score is not None
                else (f"{r.probability:.1%}" if task == "clustering" and r.probability is not None else "—")
            )
        )
        rows.append(
            {
                "Rank": f"#{art.rank}" if art and art.rank is not None else "—",
                "Model": r.model_name,
                "Stage": r.stage,
                "Prediction": r.prediction_label,
                "Score": score_text,
                "Numeric": numeric_val,
                "Latency (ms)": r.latency_ms,
            }
        )
    comp_df = pd.DataFrame(rows)
    comp_df["Run"] = comp_df["Model"] + " · " + comp_df["Stage"]
    plot_df = comp_df.dropna(subset=["Numeric"])
    if not plot_df.empty and task in {"regression", "classification"}:
        x_title = "Estimated P(Canceled)" if task == "classification" else "Predicted ADR (€)"
        chart = (
            alt.Chart(plot_df)
            .mark_bar(cornerRadiusEnd=4, color=PALETTE["terracotta"])
            .encode(
                y=alt.Y("Run:N", sort="-x", title=None, axis=alt.Axis(labelLimit=210)),
                x=alt.X("Numeric:Q", title=x_title),
                tooltip=["Rank:N", "Model:N", "Stage:N", "Prediction:N", "Score:N", "Latency (ms):Q"],
            )
            .properties(height=max(160, len(plot_df) * 34))
        )
        st.altair_chart(chart, width="stretch")
    st.dataframe(comp_df.drop(columns=["Numeric", "Run"]), width="stretch", hide_index=True)


def _execute_inference_with_orb(
    *,
    service: InferenceService,
    selected_artifacts: list[ModelArtifact],
    payload: dict[str, Any],
    inference_mode: str,
    threshold: float | None,
    thinking_slot: Any,
    min_visual_sec: float = 0.0,
) -> list[PredictionResult]:
    is_compare = inference_mode == "Multi-Model Compare" and len(selected_artifacts) > 1
    if is_compare:
        orb_state = "weaving"
        orb_label = f"Comparing {len(selected_artifacts)} models…"
        orb_sub = "Scoring each selected model and computing consensus"
    else:
        orb_state = "solving"
        orb_label = f"{selected_artifacts[0].model_name} is thinking…"
        orb_sub = "Preparing booking features and running inference"

    started = time.perf_counter()
    render_thinking_orb(
        thinking_slot,
        state=orb_state,
        size=64,
        label=orb_label,
        sublabel=orb_sub,
    )
    try:
        results = service.compare(selected_artifacts, payload, threshold=threshold)
        elapsed = time.perf_counter() - started
        if min_visual_sec > elapsed:
            time.sleep(min_visual_sec - elapsed)
        return results
    finally:
        thinking_slot.empty()


def _render_inline_model_picker(
    *,
    task: str,
    pool: list[ModelArtifact],
    inference_mode: str,
    pool_tag: str,
) -> list[ModelArtifact]:
    """Render an explicit model dropdown menu directly inside Live Inference."""
    pool = [a for a in pool if a.stage.lower() != "baseline"]
    by_id = {a.model_id: a for a in pool}
    ids = list(by_id.keys())
    if not ids:
        return []

    def _sync_single_from_infer() -> None:
        val = st.session_state[f"infer_model_single_{task}_{pool_tag}"]
        st.session_state[f"active_model_single_{task}_{pool_tag}"] = val
        st.session_state[f"sidebar_model_single_{task}_{pool_tag}"] = val

    def _sync_multi_from_infer() -> None:
        val = st.session_state[f"infer_model_multi_{task}_{pool_tag}"]
        st.session_state[f"active_model_multi_{task}_{pool_tag}"] = val
        st.session_state[f"sidebar_model_multi_{task}_{pool_tag}"] = val

    col_picker, col_info = st.columns([2.4, 1.0], vertical_alignment="bottom")
    with col_picker:
        if inference_mode == "Multi-Model Compare":
            active_key = f"active_model_multi_{task}_{pool_tag}"
            widget_key = f"infer_model_multi_{task}_{pool_tag}"
            current = [m for m in st.session_state.get(active_key, ids[:3]) if m in by_id]
            if not current:
                current = ids[:3]
            st.session_state[widget_key] = current
            chosen_ids = st.multiselect(
                "Models to use (dropdown)",
                options=ids,
                format_func=lambda mid: format_artifact_option(by_id[mid]),
                key=widget_key,
                on_change=_sync_multi_from_infer,
            )
            chosen = [by_id[mid] for mid in chosen_ids]
        else:
            active_key = f"active_model_single_{task}_{pool_tag}"
            widget_key = f"infer_model_single_{task}_{pool_tag}"
            current = st.session_state.get(active_key, ids[0])
            if current not in by_id:
                current = ids[0]
            st.session_state[widget_key] = current
            chosen_id = st.selectbox(
                "Model to use",
                options=ids,
                format_func=lambda mid: format_artifact_option(by_id[mid]),
                key=widget_key,
                on_change=_sync_single_from_infer,
            )
            chosen = [by_id[chosen_id]] if chosen_id else []
    with col_info:
        st.caption(
            f"**{len(ids)}** {task} model(s) available · switch between Single & Compare in the sidebar."
        )
    return chosen


def render_inference_view(
    *,
    service: InferenceService,
    task: str,
    inference_mode: str,
    selected_artifacts: list[ModelArtifact],
    available_artifacts: list[ModelArtifact],
    demo_mode: bool,
    hosted: bool = False,
) -> None:
    """Render inline model selector dropdown, schema-driven intake, and live predictions."""
    pool_tag = "demo" if demo_mode else "live"
    if available_artifacts:
        selected_artifacts = _render_inline_model_picker(
            task=task,
            pool=available_artifacts,
            inference_mode=inference_mode,
            pool_tag=pool_tag,
        )

    if not selected_artifacts:
        st.info("Choose at least one model from the dropdown above to score a booking.")
        return

    is_demo_active = demo_mode or any(a.is_demo for a in selected_artifacts)
    if hosted:
        st.warning(
            "**DEMO SAMPLE DATA** — Hosted predictions use example rules. "
            "Use synthetic bookings only. Trained local models run in the local app."
        )
    elif is_demo_active:
        st.warning(
            "**DEMO SAMPLE DATA** — No trained model file was found for this track yet "
            f"(place `.joblib`/`.pkl` files in `outputs/models/{task}/` to enable live artifacts)."
        )

    loader_slot = st.empty()
    render_thinking_orb(
        loader_slot,
        state="connecting",
        size=64,
        label="Loading fitted pipeline…",
        sublabel="Extracting preprocessing & feature schema",
    )
    try:
        schema = (
            service.get_shared_schema(selected_artifacts)
            if len(selected_artifacts) > 1
            else service.get_schema(selected_artifacts[0])
        )
    except (ModelLoadError, ValueError, OSError) as exc:
        st.error(f"Could not initialize model schema: {exc}")
        return
    finally:
        loader_slot.empty()

    payload_key = f"inf_payload_{task}"
    json_key = f"inf_json_{task}"
    memory_key = f"inf_memory_{task}"
    first_preset = next(iter(schema.sample_presets().values()), schema.default_payload())
    if payload_key not in st.session_state:
        _sync_widget_state(task, schema, first_preset)
    else:
        existing_payload = dict(st.session_state[payload_key])
        if set(existing_payload.keys()) != set(schema.feature_names):
            memory = dict(st.session_state.get(memory_key, {}))
            memory.update(existing_payload)
            st.session_state[memory_key] = memory
            aligned_payload: dict[str, Any] = {}
            for k in schema.feature_names:
                if k in existing_payload:
                    aligned_payload[k] = existing_payload[k]
                elif k in memory:
                    aligned_payload[k] = memory[k]
                else:
                    aligned_payload[k] = first_preset.get(k, schema.feature(k).default)
            _sync_widget_state(task, schema, aligned_payload)

    intake_mode = st.radio(
        "Input method",
        options=["Guided Form", "Raw JSON", "Batch CSV"],
        horizontal=True,
        key=f"intake_mode_{task}",
    )
    models = tuple((a.model_id, str(a.path), a.modified_at) for a in selected_artifacts)
    threshold = None
    has_prob_classifier = task == "classification" and any(
        a.extra_metadata.get("score_kind", "probability") != "decision_score"
        for a in selected_artifacts
    )
    if has_prob_classifier:
        default_t = next(
            (
                a.decision_threshold
                for a in selected_artifacts
                if a.decision_threshold is not None
                and a.extra_metadata.get("score_kind") != "decision_score"
            ),
            0.5,
        )
        threshold = st.slider(
            "Cancellation decision threshold (probability models)",
            min_value=0.05,
            max_value=0.95,
            step=0.01,
            value=min(0.95, max(0.05, round(float(default_t), 2))),
            key=f"thresh_{models[0][0]}_{is_demo_active}",
        )

    context = (inference_mode, models, is_demo_active, threshold)
    if intake_mode == "Batch CSV":
        render_batch(service, schema, selected_artifacts, threshold, context)
        return

    col_in, col_out = st.columns([1.2, 1.0], gap="large")
    with col_in:
        st.subheader("Booking details")
        with st.container(horizontal=True, gap="small"):
            for idx, (name, vals) in enumerate(schema.sample_presets().items()):
                label = (
                    name.split("(")[0].strip().replace("Last-Minute Corporate Direct", "Corporate")
                )
                if st.button(label, help=name, key=f"preset_{task}_{idx}"):
                    _sync_widget_state(task, schema, vals)
            if st.button("Reset", key=f"preset_reset_{task}"):
                st.session_state.pop(memory_key, None)
                _sync_widget_state(task, schema, schema.default_payload())

        errors: list[str] = []
        if intake_mode == "Raw JSON":
            if json_key not in st.session_state:
                st.session_state[json_key] = json.dumps(st.session_state[payload_key], indent=2)
            raw_text = st.text_area(
                "JSON Payload",
                height=380,
                key=json_key,
                help="Omitted fields use the active schema's defaults.",
            )
            try:
                parsed = json.loads(raw_text)
                if not isinstance(parsed, dict):
                    raise ValueError("Payload must be a JSON object.")
                coerced, errors = schema.validate_payload(schema.default_payload() | parsed)
                if not errors:
                    st.session_state[payload_key] = dict(coerced)
                    st.session_state.setdefault(memory_key, {}).update(coerced)
            except (ValueError, OverflowError, RecursionError) as exc:
                errors = [f"JSON parse error: {exc}"]
                coerced = {}
        else:
            current_payload = st.session_state[payload_key]
            candidate_payload: dict[str, Any] = {}
            for idx, (group_name, specs) in enumerate(schema.grouped_features().items()):
                with st.expander(group_name, expanded=idx == 0):
                    cols = st.columns(2)
                    for i, spec in enumerate(specs):
                        with cols[i % 2]:
                            candidate_payload[spec.name] = _render_feature_input(
                                task, spec, current_payload.get(spec.name, spec.default)
                            )
            st.session_state[payload_key] = candidate_payload
            st.session_state[json_key] = json.dumps(candidate_payload, indent=2)
            st.session_state.setdefault(memory_key, {}).update(candidate_payload)
            coerced, errors = schema.validate_payload(candidate_payload)

    with col_out:
        st.subheader("Prediction results")
        for err in errors:
            st.error(err)
        run_clicked = st.button(
            "Run Inference",
            type="primary",
            disabled=bool(errors),
            key=f"run_infer_{task}",
            width="stretch",
        )
        if errors:
            return

        result_key = f"last_results_{task}"
        previous = st.session_state.get(result_key)
        if run_clicked or previous is None or previous[0][:3] != context[:3]:
            results = _execute_inference_with_orb(
                service=service,
                selected_artifacts=selected_artifacts,
                payload=coerced,
                inference_mode=inference_mode,
                threshold=threshold,
                thinking_slot=st.empty(),
                min_visual_sec=0.35 if run_clicked else 0.0,
            )
            st.session_state[result_key] = (context, coerced, results)

        last_context, last_payload, results = st.session_state[result_key]
        if last_context != context or last_payload != coerced:
            st.info("Booking or threshold changed. Click **Run Inference** to refresh the forecast.")
            return
        if len(results) > 1:
            _render_compare_panel(results, {a.model_id: a for a in selected_artifacts})
        else:
            _render_single_result_card(results[0], selected_artifacts[0])

        good = [r for r in results if r.ok]
        if (
            not hosted
            and good
            and st.button("Append Prediction to Local Log", key=f"log_btn_{task}")
        ):
            log_path = PROJECT_ROOT / "outputs" / "live_inference_log.jsonl"
            try:
                written = service.append_prediction_log(log_path, last_payload, good)
            except OSError as exc:
                st.error(f"Could not save the prediction log: {exc}")
            else:
                st.success(f"Logged {len(good)} prediction(s) to `{Path(written).name}`.")
