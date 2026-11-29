"""Streamlit dashboard for the shopper segmentation pipeline.

Shows what the Airflow UI can't: what the champion's segments look like, how the
new Nov-Dec sessions split across them, which segment a session you describe
would land in, and how the candidates in each training run compared.

It only reads the files the DAGs write to artifacts/ (mounted read-only), so it
works whether or not Airflow is running. Refresh the page after a DAG run.
"""

import json
import os
import pickle
import re
from pathlib import Path

import pandas as pd
import streamlit as st

ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", "/app/artifacts"))
ALGORITHMS = {"kmeans": "K-Means", "gmm": "Gaussian Mixture"}
TRAINING, NEW = "Feb-Oct (training)", "Nov-Dec (new)"

st.set_page_config(page_title="Shopper segments", page_icon="🛒", layout="wide")


@st.cache_data(ttl=10)
def read_json(path: str):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(ttl=10)
def read_jsons(pattern: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(ARTIFACTS.glob(pattern))]


@st.cache_resource
def load_model(path: str, modified: float):
    """Load a saved Pipeline once; `modified` makes a replaced file load again."""
    with open(path, "rb") as f:
        return pickle.load(f)


def percent(value):
    return None if value is None else round(100 * value, 1)


def folder_name(run_id: str) -> str:
    """The run's folder under artifacts/runs/ (same rule as registry.safe_name in the DAG code)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)


def describe(profile: dict) -> str:
    """A typical session in the segment, in plain words."""
    pages, minutes = profile["product_pages_median"], profile["product_minutes_median"]
    text = f"{pages:.0f} product page{'' if pages == 1 else 's'} in {minutes:.0f} min"
    extras = []
    if profile["admin_pages_median"] >= 3:
        extras.append(f"{profile['admin_pages_median']:.0f} admin pages")
    if profile["info_pages_median"] >= 1:
        extras.append(f"{profile['info_pages_median']:.0f} info pages")
    if profile["bounce_rate_median"] >= 0.1:
        extras.append("leaves straight away")
    if profile["page_value_mean"] >= 5:
        extras.append(f"page value {profile['page_value_mean']:.0f}")
    return ", ".join([text, *extras])


champion = read_json(str(ARTIFACTS / "models" / "champion.json"))
latest = read_json(str(ARTIFACTS / "scoring" / "latest.json"))

st.title("🛒 Shopper segments")
if champion is None:
    st.info("No champion model yet. In Airflow, switch on the training DAG "
            "and approve the model it proposes.")
    st.stop()

approved_by = (champion.get("approved_by") or {}).get("name", "unknown")
st.markdown(
    f"**Champion {champion['version']}:** {ALGORITHMS[champion['algorithm']]} with {champion['k']} segments, "
    f"silhouette {champion['silhouette']:.4f}, trained on {champion['train_rows']:,} Feb-Oct sessions. "
    f"Promoted {champion['promoted_at'].replace('T', ' ')[:16]} UTC, approved by {approved_by}."
)
st.caption("Data: UCI Online Shoppers Purchasing Intention. Refresh the page after a DAG run.")

segments_tab, score_tab, search_tab = st.tabs(["Segments", "Score a session", "Model search and history"])

with segments_tab:
    profiles = pd.DataFrame(champion["profiles"])
    table = pd.DataFrame({
        "Segment": profiles["segment"],
        "Typical session": [describe(p) for p in champion["profiles"]],
        "Share, training (%)": profiles["share"].map(percent),
        "Purchase rate, training (%)": profiles["purchase_rate"].map(percent),
    })
    if latest and latest["champion_version"] == champion["version"]:
        new = pd.DataFrame(latest["segments"])
        table["Share, Nov-Dec (%)"] = new["share"].map(percent)
        table["Purchase rate, Nov-Dec (%)"] = new["purchase_rate"].map(percent)
        trained_rate = float((profiles["share"] * profiles["purchase_rate"]).sum())
        a, b, c = st.columns(3)
        a.metric("Nov-Dec sessions scored", f"{latest['sessions']:,}")
        b.metric("Purchase rate, Nov-Dec", f"{100 * latest['purchase_rate']:.1f}%",
                 delta=f"{100 * (latest['purchase_rate'] - trained_rate):+.1f} points vs training")
        c.metric("Scored with", latest["champion_version"], help=latest["trigger"])
    else:
        st.info("The new sessions haven't been scored with this champion yet. "
                "The scoring DAG runs by itself after each promotion.")
    st.dataframe(table, hide_index=True)

    if "Share, Nov-Dec (%)" in table:
        labels = "Segment " + table["Segment"].astype(str)
        left, right = st.columns(2)
        with left:
            st.markdown("**Share of sessions**")
            st.bar_chart(pd.DataFrame({"Segment": labels, TRAINING: table["Share, training (%)"],
                                       NEW: table["Share, Nov-Dec (%)"]}),
                         x="Segment", y=[TRAINING, NEW], stack=False, y_label="% of sessions")
        with right:
            st.markdown("**Purchase rate**")
            st.bar_chart(pd.DataFrame({"Segment": labels, TRAINING: table["Purchase rate, training (%)"],
                                       NEW: table["Purchase rate, Nov-Dec (%)"]}),
                         x="Segment", y=[TRAINING, NEW], stack=False, y_label="% of sessions that bought")

with score_tab:
    st.markdown("Describe a session and see which segment the champion puts it in. "
                "The defaults are the median training session.")
    with st.form("session"):
        c1, c2, c3 = st.columns(3)
        product_pages = c1.number_input("Product pages", 0, 700, 16)
        product_minutes = c1.number_input("Minutes on product pages", 0.0, 1000.0, 8.6, step=0.5)
        page_value = c1.number_input("Page value", 0.0, 400.0, 0.0, step=1.0,
                                     help="Google Analytics page value: the average value of the pages "
                                          "visited before a purchase. Most sessions have 0.")
        admin_pages = c2.number_input("Admin pages", 0, 30, 1)
        admin_minutes = c2.number_input("Minutes on admin pages", 0.0, 60.0, 0.1, step=0.5)
        bounce = c2.number_input("Bounce rate (%)", 0.0, 100.0, 0.3, step=0.5)
        info_pages = c3.number_input("Info pages", 0, 30, 0)
        info_minutes = c3.number_input("Minutes on info pages", 0.0, 60.0, 0.0, step=0.5)
        exit_rate = c3.number_input("Exit rate (%)", 0.0, 100.0, 2.7, step=0.5)
        st.form_submit_button("Find the segment")

    model_path = ARTIFACTS / champion["model_file"]
    model = load_model(str(model_path), model_path.stat().st_mtime)
    session = pd.DataFrame([{
        "Administrative": admin_pages, "Administrative_Duration": admin_minutes * 60,
        "Informational": info_pages, "Informational_Duration": info_minutes * 60,
        "ProductRelated": product_pages, "ProductRelated_Duration": product_minutes * 60,
        "PageValues": page_value, "BounceRates": bounce / 100, "ExitRates": exit_rate / 100,
    }])
    segment = int(model.predict(session)[0])
    profile = next(p for p in champion["profiles"] if p["segment"] == segment)
    st.subheader(f"Segment {segment}")
    st.markdown(f"Typical session: {describe(profile)}. In training, {profile['share']:.1%} of sessions "
                f"were in this segment and {profile['purchase_rate']:.1%} of them ended in a purchase.")
    if hasattr(model, "predict_proba"):  # Gaussian Mixture gives a probability per segment
        probabilities = model.predict_proba(session)[0]
        st.bar_chart(pd.DataFrame({"Segment": [f"Segment {i}" for i in range(len(probabilities))],
                                   "Probability (%)": 100 * probabilities}),
                     x="Segment", y="Probability (%)")

with search_tab:
    selections = {p.parent.name: p for p in sorted(ARTIFACTS.glob("runs/*/selection.json"))}
    if selections:
        names = list(selections)
        default = folder_name(champion["run_id"])
        index = names.index(default) if default in names else len(names) - 1
        run = st.selectbox("Training run", names, index=index)
        selection = read_json(str(selections[run]))
        candidates = pd.DataFrame(selection["candidates"])
        best = selection["best"]
        st.markdown(f"**Winner:** {ALGORITHMS[best['algorithm']]} with k = {best['k']}, "
                    f"silhouette {best['silhouette']:.4f}. Each candidate was a mapped task in Airflow.")
        curve = candidates.pivot_table(index="k", columns="algorithm", values="silhouette")
        curve = curve.rename(columns=ALGORITHMS)
        st.line_chart(curve, x_label="Number of segments (k)", y_label="Silhouette (higher is better)")
        gate = read_json(str(selections[run].parent / "gate.json"))
        if gate:
            st.caption(f"Promotion gate: {gate['reason']}.")
        shown = candidates.drop(columns=["model_file"])
        st.dataframe(shown.rename(columns={"min_segment_share": "smallest segment"}), hide_index=True)

    st.markdown("**Training runs**")
    summaries = read_jsons("runs/*/summary.json")
    if summaries:
        st.dataframe(pd.DataFrame([{
            "Run": s["run_id"],
            "Outcome": s["outcome"].replace("_", " "),
            "Best model": f"{ALGORITHMS[s['best']['algorithm']]}, k={s['best']['k']}" if s["best"] else "",
            "Silhouette": s["best"]["silhouette"] if s["best"] else None,
            "Review": s["review"] or "",
            "Champion after the run": s["champion_version"] or "",
            "Finished (UTC)": s["finished_at"].replace("T", " ")[:16],
        } for s in sorted(summaries, key=lambda s: s["finished_at"], reverse=True)]), hide_index=True)

    st.markdown("**Champion history**")
    history = read_jsons("models/history/v*/metadata.json")
    st.dataframe(pd.DataFrame([{
        "Version": h["version"],
        "Model": f"{ALGORITHMS[h['algorithm']]}, k={h['k']}",
        "Silhouette": h["silhouette"],
        "Promoted (UTC)": h["promoted_at"].replace("T", " ")[:16],
        "Approved by": (h.get("approved_by") or {}).get("name", ""),
    } for h in sorted(history, key=lambda h: int(h["version"][1:]))]), hide_index=True)
