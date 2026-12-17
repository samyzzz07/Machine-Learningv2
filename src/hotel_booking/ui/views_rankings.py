"""Rankings & Leaderboard view with paired score bars and inference shortcuts."""

from __future__ import annotations

from html import escape
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from hotel_booking.serving import ModelArtifact
from hotel_booking.serving.schemas import HIGHER_IS_BETTER_BY_TASK, PRIMARY_METRIC_BY_TASK
from hotel_booking.ui.theme import PALETTE
from hotel_booking.ui.transfers import download

METRICS = {
    "regression": "RMSE (€)",
    "classification": "ROC-AUC",
    "clustering": "Silhouette",
}


def _prepare_rankings_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("primary_value", "holdout_value", "delta_vs_best_baseline", "rank"):
        out[col] = pd.to_numeric(out.get(col), errors="coerce")
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)
    for col in ("model_family", "stage"):
        if col not in out:
            out[col] = "Unknown"
    return out.sort_values("rank", kind="stable")


def _score(value: float, *, signed: bool = False) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:+.4f}" if signed and value else f"{value:.4f}"


def _direction(task: str, delta: float) -> str:
    if pd.isna(delta) or not delta:
        return ""
    return "gain" if (delta > 0) == HIGHER_IS_BETTER_BY_TASK[task] else "loss"


def _render_leader(task: str, row: pd.Series) -> None:
    metric = METRICS[task]
    higher = HIGHER_IS_BETTER_BY_TASK[task]
    delta = row.delta_vs_best_baseline
    if task == "clustering":
        third_label = "Davies–Bouldin"
        third_score = row.get("davies_bouldin", row.get("ari_stability"))
        third_unit = "Lower is better"
    else:
        third_label, third_score, third_unit = "Holdout", row.holdout_value, metric
    rank = f"#{int(row['rank'])}" if pd.notna(row["rank"]) else ""
    st.html(
        f"""
        <div class="hb-leader">
          <div><small>Leading model</small><strong>{escape(str(row.model_name))}</strong>
            <span>{rank} · {escape(str(row.stage).title())}</span></div>
          <div><small>{"Cross-validation" if task != "clustering" else "Validation"}</small>
            <strong>{_score(row.primary_value)}</strong><span>{metric}</span></div>
          <div><small>{third_label}</small><strong>{_score(third_score)}</strong>
            <span>{third_unit}</span></div>
          <div><small>Δ vs best baseline</small><strong class="{_direction(task, delta)}">
            {_score(delta, signed=True)}</strong><span>{"Higher" if higher else "Lower"}
            is better</span></div>
        </div>
        """
    )


def _open_inference(models: list[ModelArtifact]) -> None:
    first = models[0]
    pool = "demo" if first.is_demo else "live"
    if len(models) > 1:
        ids = [a.model_id for a in models]
        st.session_state["sidebar_infer_mode"] = "Multi-Model Compare"
        st.session_state[f"active_model_multi_{first.task}_{pool}"] = ids
        st.session_state[f"sidebar_model_multi_{first.task}_{pool}"] = ids
        st.session_state[f"infer_model_multi_{first.task}_{pool}"] = ids
    else:
        st.session_state["sidebar_infer_mode"] = "Single Model"
        st.session_state[f"active_model_single_{first.task}_{pool}"] = first.model_id
        st.session_state[f"sidebar_model_single_{first.task}_{pool}"] = first.model_id
        st.session_state[f"infer_model_single_{first.task}_{pool}"] = first.model_id
    st.session_state["sidebar_view"] = "Live Inference"


def _render_comparison(task: str, runs: pd.DataFrame, selected: set[tuple[str, str]]) -> None:
    """Pair horizontal score bars next to exact numeric values."""
    clustering = task == "clustering"
    primary = "Val Silhouette" if clustering else "CV"
    show_holdout = not clustering and runs.holdout_value.notna().any()
    values = runs[["primary_value", "holdout_value"]]
    lo = min(0.0, float(values.min().min())) if not values.isna().all().all() else 0.0
    hi = max(0.0, float(values.max().max())) if not values.isna().all().all() else 1.0
    span = hi - lo or 1.0

    def bar(value: float, series: str) -> str:
        if pd.isna(value):
            return ""
        left = 100 * (min(0.0, value) - lo) / span
        width = 100 * abs(value) / span
        return f'<i class="{series}" style="margin-left:{left:.3f}%;width:{width:.3f}%"></i>'

    rows = []
    for row in runs.itertuples(index=False):
        active = (row.model_name, row.stage) in selected
        rank = int(row.rank) if pd.notna(row.rank) else "—"
        delta = row.delta_vs_best_baseline
        hold = f"<td>{_score(row.holdout_value)}</td>" if show_holdout else ""
        rows.append(
            f"""
            <tr class="{"active" if active else ""}">
              <td>{rank}</td>
              <th scope="row">{escape(str(row.model_name))}
                <small>{escape(str(row.stage).title())}</small></th>
              <td class="hb-bars" aria-hidden="true">
                {bar(row.primary_value, "primary")}
                {bar(row.holdout_value, "holdout") if show_holdout else ""}
              </td>
              <td>{_score(row.primary_value)}</td>{hold}
              <td class="{_direction(task, delta)}">{_score(delta, signed=True)}</td>
            </tr>
            """
        )
    hold_heading = '<th><i class="holdout"></i>Holdout</th>' if show_holdout else ""
    st.html(
        f"""
        <div class="hb-table">
          <table aria-label="Ranked model scores">
            <thead><tr><th>#</th><th>Model</th><th class="hb-bars">{METRICS[task]}</th>
              <th><i class="primary"></i>{primary}</th>{hold_heading}<th>Δ baseline</th>
            </tr></thead>
            <tbody>{"".join(rows)}</tbody>
          </table>
        </div>
        """
    )


def render_rankings_view(
    *,
    task: str,
    reports_bundle: dict[str, Any],
    selected_artifacts: list[ModelArtifact],
    available_artifacts: list[ModelArtifact],
) -> None:
    demo = reports_bundle.get("is_demo")
    if demo:
        st.warning("**DEMO SAMPLE DATA** — These rankings use built-in sample scores.")

    sources = {"Demo" if demo else "Tracked reports": reports_bundle["summaries"].get(task)}
    colab = reports_bundle.get("colab_summaries", {}).get("regression_v2_prod")
    if task == "regression" and colab is not None:
        sources["Colab · run-v2-prod"] = colab

    leader = st.empty()
    with st.container(key="ranking_filters"):
        source_col, stage_col, family_col, search_col = st.columns([1, 1, 1, 1.3])
        source = source_col.selectbox(
            "Source", list(sources), disabled=len(sources) == 1, key=f"rank_source_{task}"
        )
        raw = sources[source]
        if raw is None or raw.empty or "model_name" not in raw:
            st.info(
                f"No rankings CSV found for `{task}` yet. Place `{task}_summary.csv` in "
                "`docs/reports/` or run `python scripts/build_workbench_reports.py`."
            )
            return

        df = _prepare_rankings_df(raw)
        key = f"{task}_{source}"
        stages = stage_col.multiselect(
            "Stage",
            sorted(df.stage.dropna().unique()),
            placeholder="All stages",
            key=f"rank_stage_{key}",
        )
        families = family_col.multiselect(
            "Family",
            sorted(df.model_family.dropna().unique()),
            placeholder="All families",
            key=f"rank_fam_{key}",
        )
        query = search_col.text_input(
            "Model name",
            placeholder="Search models",
            icon=":material/search:",
            key=f"rank_q_{key}",
        ).strip()

    if stages:
        df = df[df.stage.isin(stages)]
    if families:
        df = df[df.model_family.isin(families)]
    if query:
        df = df[df.model_name.str.contains(query, case=False, regex=False, na=False)]
    if df.empty:
        st.info("No runs match. Clear the search or remove a stage or family filter.")
        return

    with leader:
        _render_leader(task, df.iloc[0])

    local_source = source != "Colab · run-v2-prod"
    by_run = {(a.model_name, a.stage): a for a in available_artifacts} if local_source else {}
    by_name = {a.model_name: a for a in available_artifacts} if local_source else {}
    selected = {(a.model_name, a.stage) for a in selected_artifacts}
    top = [
        by_run.get((r.model_name, r.stage)) or by_name.get(r.model_name)
        for r in df.head(3).itertuples()
    ]
    matched_top = [m for m in top if m is not None]

    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader(f"Model performance · {len(df)}", anchor=False)
        if matched_top:
            st.button(
                "Predict with leader",
                icon=":material/bolt:",
                on_click=_open_inference,
                args=([matched_top[0]],),
                key="predict_leader",
            )
        if len(matched_top) > 1:
            st.button(
                f"Compare top {len(matched_top)}",
                icon=":material/compare_arrows:",
                on_click=_open_inference,
                args=(matched_top,),
                key="compare_leaders",
            )

    _render_comparison(task, df, selected)

    deltas = df.dropna(subset=["delta_vs_best_baseline"]).copy()
    if not deltas.empty:
        with st.expander("Difference from the best baseline", icon=":material/bar_chart:"):
            deltas["Run"] = deltas.model_name + " · " + deltas.stage
            deltas["Improved"] = [
                _direction(task, value) == "gain" for value in deltas.delta_vs_best_baseline
            ]
            chart = (
                alt.Chart(deltas)
                .mark_bar()
                .encode(
                    y=alt.Y("Run:N", sort=None, title=None, axis=alt.Axis(labelLimit=235)),
                    x=alt.X("delta_vs_best_baseline:Q", title=f"Change in {METRICS[task]}"),
                    color=alt.condition(
                        alt.datum.Improved, alt.value(PALETTE["teal"]), alt.value(PALETTE["slate"])
                    ),
                    tooltip=[
                        "Run:N",
                        "Improved:N",
                        alt.Tooltip("delta_vs_best_baseline:Q", title="Change", format="+.4f"),
                    ],
                )
            )
            st.altair_chart(chart, width="stretch")

    with st.expander("Full Leaderboard", icon=":material/table_view:"):
        metric = PRIMARY_METRIC_BY_TASK[task]
        columns = {
            "rank": "Rank",
            "model_name": "Model",
            "stage": "Stage",
            "model_family": "Family",
            "primary_value": METRICS[task],
            f"{metric}_cv_std": "CV std",
            "holdout_value": "Holdout",
            "holdout_all_hybrid": "Holdout (All + Rule)",
            "paid_test_mae": "Test MAE",
            "paid_test_r2": "Test R²",
            "test_pr_auc": "PR-AUC",
            "test_f1": "F1",
            "gap_pp": "Gap (pp)",
            "test_gap_pct": "Test Gap (%)",
            "davies_bouldin": "Davies–Bouldin",
            "calinski_harabasz": "Calinski–Harabasz",
            "n_clusters": "Clusters",
            "delta_vs_best_baseline": "Δ vs baseline",
            "train_time_sec": "Train (s)",
            "run_id": "Run ID",
        }
        st.dataframe(
            df.filter(items=columns).rename(columns=columns), width="stretch", hide_index=True
        )
        download(
            "Download filtered runs", df.to_csv(index=False), f"{task}_rankings.csv", "text/csv"
        )

    ens = reports_bundle.get("ensemble_breakdown")
    if local_source and ens is not None and "task" in ens.columns:
        task_ens = ens[ens["task"] == task]
        if not task_ens.empty:
            with st.expander("Ensemble membership", icon=":material/account_tree:"):
                st.dataframe(task_ens, width="stretch", hide_index=True)
