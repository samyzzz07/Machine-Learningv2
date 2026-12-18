"""Streamlit workbench for model rankings, diagnostics and live booking inference."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import streamlit as st  # noqa: E402

from hotel_booking.serving import InferenceService, ModelArtifact, demo_artifacts  # noqa: E402
from hotel_booking.serving.schemas import TASKS  # noqa: E402
from hotel_booking.ui.theme import (  # noqa: E402
    TASK_LABELS,
    inject_theme_css,
    render_brand,
    render_status_ribbon,
)
from hotel_booking.ui.views_dataset import render_dataset_view  # noqa: E402
from hotel_booking.ui.views_inference import (  # noqa: E402
    format_artifact_option,
    render_inference_view,
)
from hotel_booking.ui.views_rankings import render_rankings_view  # noqa: E402
from hotel_booking.ui.views_reports import render_reports_view  # noqa: E402

VIEW_OPTIONS: tuple[str, ...] = (
    "Rankings & Leaderboard",
    "Reports & Diagnostics",
    "Live Inference",
    "Dataset Health & EDA",
)
_TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
_CATBOOST_AVAILABLE = importlib.util.find_spec("catboost") is not None


@st.cache_resource
def _get_service(artifact_dir_override: str, demo_mode: bool) -> InferenceService:
    dirs = [Path(artifact_dir_override)] if artifact_dir_override.strip() else None
    return InferenceService(artifact_dirs=dirs, demo=demo_mode)


def _default_runnable_ids(pool: list[ModelArtifact]) -> list[str]:
    """Prefer immediately runnable models (skip missing optional runtime deps or fit-only)."""
    runnable = [
        a.model_id
        for a in pool
        if a.extra_metadata.get("supports_live_predict", True)
        and (_TORCH_AVAILABLE or not a.extra_metadata.get("requires_torch"))
        and (_CATBOOST_AVAILABLE or not a.extra_metadata.get("requires_catboost"))
    ]
    return runnable if runnable else [a.model_id for a in pool]


def main() -> None:
    st.set_page_config(
        page_title="Hotel Booking ML Workbench",
        page_icon=":material/apartment:",
        layout="wide",
    )
    inject_theme_css()
    hosted = os.environ.get("HOTEL_BOOKING_HOSTED") == "1"

    with st.sidebar:
        render_brand()
        icons = dict(zip(VIEW_OPTIONS, ("leaderboard", "monitoring", "bolt", "database")))
        view_mode = st.radio(
            "Workspace",
            options=list(VIEW_OPTIONS),
            format_func=lambda view: f":material/{icons[view]}:  {view}",
            key="sidebar_view",
        )
        st.divider()
        task = st.radio(
            "Task track",
            options=list(TASKS),
            format_func=lambda t: TASK_LABELS.get(t, t),
            key="sidebar_task",
        )
        controls = st.container()
        artifact_dir_override = ""
        if hosted:
            demo_toggle = st.checkbox("Preview demo reports", key="sidebar_demo_toggle")
        else:
            with st.expander("Artifact & demo settings"):
                artifact_dir_override = st.text_input(
                    "Custom artifact directory",
                    value="",
                    placeholder="Default: outputs/models/ & artifacts/",
                    key="sidebar_artifact_dir",
                )
                demo_toggle = st.checkbox(
                    "Preview demo data",
                    value=False,
                    key="sidebar_demo_toggle",
                )

    service = _get_service(artifact_dir_override, demo_toggle)
    all_task_artifacts = (
        []
        if hosted
        else [a for a in service.list_artifacts(task) if a.stage.lower() != "baseline"]
    )

    effective_demo = demo_toggle or len(all_task_artifacts) == 0
    selector_pool: list[ModelArtifact] = (
        [a for a in demo_artifacts(task) if a.stage.lower() != "baseline"]
        if effective_demo
        else all_task_artifacts
    )

    inference_mode = "Single Model"
    selected_artifacts: list[ModelArtifact] = []
    with controls:
        if selector_pool:
            st.divider()
            inference_mode = st.radio(
                "Inference mode",
                options=["Single Model", "Multi-Model Compare"],
                key="sidebar_infer_mode",
            )
            if effective_demo and view_mode != "Live Inference":
                st.caption("Demo models for live inference")

            by_id = {a.model_id: a for a in selector_pool}
            ids = list(by_id.keys())
            preferred_ids = _default_runnable_ids(selector_pool)
            pool_tag = "demo" if effective_demo else "live"

            if inference_mode == "Multi-Model Compare":
                active_key = f"active_model_multi_{task}_{pool_tag}"
                sb_key = f"sidebar_model_multi_{task}_{pool_tag}"
                cur = [m for m in st.session_state.get(active_key, preferred_ids[:3]) if m in by_id]
                if not cur:
                    cur = preferred_ids[:3]
                st.session_state[active_key] = cur
                st.session_state[sb_key] = cur

                def _sync_multi() -> None:
                    val = st.session_state[sb_key]
                    st.session_state[active_key] = val
                    st.session_state[f"infer_model_multi_{task}_{pool_tag}"] = val

                chosen_ids = st.multiselect(
                    "Models to compare",
                    options=ids,
                    format_func=lambda mid: format_artifact_option(by_id[mid]),
                    key=sb_key,
                    on_change=_sync_multi,
                )
                selected_artifacts = [by_id[mid] for mid in chosen_ids]
            else:
                active_key = f"active_model_single_{task}_{pool_tag}"
                sb_key = f"sidebar_model_single_{task}_{pool_tag}"
                cur = st.session_state.get(active_key, preferred_ids[0])
                if cur not in by_id:
                    cur = preferred_ids[0]
                st.session_state[active_key] = cur
                st.session_state[sb_key] = cur

                def _sync_single() -> None:
                    val = st.session_state[sb_key]
                    st.session_state[active_key] = val
                    st.session_state[f"infer_model_single_{task}_{pool_tag}"] = val

                chosen_id = st.selectbox(
                    "Active model",
                    options=ids,
                    format_func=lambda mid: format_artifact_option(by_id[mid]),
                    key=sb_key,
                    on_change=_sync_single,
                )
                selected_artifacts = [by_id[chosen_id]] if chosen_id else []

    reports_bundle = service.reports() if view_mode != "Live Inference" else {}
    is_report = view_mode in VIEW_OPTIONS[:2]
    is_demo = (
        bool(reports_bundle.get("is_demo"))
        if is_report
        else (view_mode == "Live Inference" and effective_demo)
    )
    render_status_ribbon(
        task=task,
        view_mode=view_mode,
        inference_mode=inference_mode,
        selected_labels=(
            [a.model_name for a in selected_artifacts] if is_demo == effective_demo else []
        ),
        is_demo=is_demo,
        n_artifacts=0 if effective_demo else len(all_task_artifacts),
        hosted=hosted,
    )

    if view_mode == "Rankings & Leaderboard":
        render_rankings_view(
            task=task,
            reports_bundle=reports_bundle,
            selected_artifacts=selected_artifacts,
            available_artifacts=selector_pool if is_demo == effective_demo else [],
        )
    elif view_mode == "Reports & Diagnostics":
        render_reports_view(task=task, reports_bundle=reports_bundle)
    elif view_mode == "Live Inference":
        render_inference_view(
            service=service,
            task=task,
            inference_mode=inference_mode,
            selected_artifacts=selected_artifacts,
            available_artifacts=selector_pool,
            demo_mode=effective_demo,
            hosted=hosted,
        )
    else:
        render_dataset_view(reports_bundle, hosted=hosted)


if __name__ == "__main__":
    main()
