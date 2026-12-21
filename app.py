from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regression_core import (default_groups, detect_metadata, detect_pairs, prepare_metadata,
                             read_upload, validate_groups, validate_pairs)
from analysis_job import AnalysisJob
from results_ui import show_results

from ui_controls import group_controls, display_table, table_styles


# Keep the checklist in the Streamlit entry point so a previous copy of
# ui_controls.py cannot supply an outdated model order or selection state.
ANALYTE_ORDER = (
    "RBC", "WBC_4", "PLT_3", "HCT_2", "HGB", "MCV_3", "RDW_3", "MCH",
    "MCHC", "NEUT_4", "LYMPH_4", "MONO_4", "EOS_4", "BASO_4", "MXD_2",
)
PAIR_COLUMNS = ["Run", "Measured (Y)", "Reference (X)", "Unit", "Normal low", "Normal high"]


def analyte_choices(columns):
    """Order exact priority models first. Leave every other pair available for opt-in."""
    detected = {row["Measured (Y)"]: row for row in detect_pairs(columns).to_dict("records")}
    choices = []
    for label in ANALYTE_ORDER:
        pair = detected.pop(label, None)
        if pair is None:
            measured = label if label in columns else None
            pair = dict(zip(PAIR_COLUMNS, [False, measured, None, "", None, None]))
        else:
            pair["Run"] = True
        choices.append((label, pair))
    choices.extend((label, dict(row, Run=False)) for label, row in detected.items())
    return choices


def _optional_number(value):
    return None if value is None or pd.isna(value) else float(value)


def pair_controls(columns, key):
    choices = analyte_choices(columns)
    st.caption("V4 · 15 priority analytes. Only exact models with a matched reference start checked. You can change any selection or expand a row to edit its mapping.")
    extra = st.number_input("Additional custom analytes", min_value=0, max_value=50, value=0, key=f"{key}_extras")
    choices += [(f"Custom analyte {i + 1}", dict(zip(PAIR_COLUMNS, [False, None, None, "", None, None]))) for i in range(int(extra))]
    options = [None] + list(columns)
    rows = []
    for i, (label, pair) in enumerate(choices):
        if i == len(ANALYTE_ORDER):
            st.markdown("**Optional analytes**")
            st.caption("Check any additional models you want to include.")
        prefix = f"{key}_{i}_{label}"
        toggle, settings = st.columns([1, 4])
        enabled = toggle.checkbox(f"Include {label}", value=bool(pair["Run"]), key=f"{prefix}_run")
        current_y = st.session_state.get(f"{prefix}_y", pair["Measured (Y)"])
        current_x = st.session_state.get(f"{prefix}_x", pair["Reference (X)"])
        summary = f"Y: {current_y} · X: {current_x}" if current_y is not None and current_x is not None else "Choose measured and reference columns"
        with settings.expander(f"{label} — {summary}"):
            left, right = st.columns(2)
            measured = left.selectbox("Measured (Y)", options, index=options.index(pair["Measured (Y)"]),
                                      format_func=lambda x: "Choose a column" if x is None else x, key=f"{prefix}_y")
            reference = right.selectbox("Reference (X)", options, index=options.index(pair["Reference (X)"]),
                                        format_func=lambda x: "Choose a column" if x is None else x, key=f"{prefix}_x")
            unit = st.text_input("Unit", value=pair["Unit"], key=f"{prefix}_unit")
            left, right = st.columns(2)
            low = left.number_input("Normal low (optional)", value=_optional_number(pair["Normal low"]), key=f"{prefix}_low")
            high = right.number_input("Normal high (optional)", value=_optional_number(pair["Normal high"]), key=f"{prefix}_high")
        rows.append(dict(zip(PAIR_COLUMNS, [enabled, measured, reference, unit, low, high])))
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


st.set_page_config(page_title="Regression 2", page_icon="📈", layout="wide")
table_styles()
st.title("Regression 2")
st.caption("V4 · Fisher-z only · Huber regression")

with st.expander("Analysis method"):
    st.markdown("""
    The analysis follows the regression branch of your original app: global-flag filtering,
    generalized ESD on raw paired replicates, analyte-specific removal, donor averaging,
    then Huber regression with **X = reference** and **Y = measured**.

    Slope and intercept point estimates are unchanged; their confidence intervals are disabled.
    Pearson’s R uses the original Fisher-z 95% confidence interval.
    Shapiro–Wilk results and residual/Q-Q plots are diagnostics; they do not change the
    original regression estimator or ESD rule. At least four independent donor pairs are
    required for the confidence intervals. Missing estimates remain blank with an explanation.

    Bias is **mean(measured − reference)**. Bias (%) divides that signed bias by
    the mean reference value and multiplies by 100; absolute bias (%) is its absolute value.
    The main bias table uses retained paired readings after filtering and ESD. A separate
    donor-mean table uses the same paired means as the regression. These calculations
    compare measured values with references, not predictions from the fitted Huber line.
    """)

sample_path = Path(__file__).with_name("sample_input_template.csv")
if sample_path.exists():
    st.download_button("Download example input (synthetic CSV)", sample_path.read_bytes(),
                       "Regression_2_example.csv", "text/csv")
uploaded = st.file_uploader("1. Upload an Excel workbook or CSV", type=["xlsx", "csv"])
demo = st.checkbox("Try the synthetic example", value=False) if uploaded is None else False
if uploaded is None and not demo:
    st.info("Upload data with measured columns and their matched reference columns, such as PLT_3 and PLT_ref. Other names can be mapped below.")
    show_results()
    st.stop()

name = uploaded.name if uploaded else sample_path.name
payload = uploaded.getvalue() if uploaded else sample_path.read_bytes()
digest = hashlib.sha256(payload).hexdigest()
try:
    sheets = read_upload(name, payload)
except Exception as exc:
    st.error(str(exc))
    show_results()
    st.stop()
sheet = st.selectbox("Worksheet", list(sheets), key=f"sheet_{digest}")
data = sheets[sheet]
cols = [c for c in data if not c.startswith("__r2_")]
st.caption(f"{len(data):,} rows · {len(cols):,} columns")
with st.expander("Input preview"):
    display_table(data[cols].head(50), hide_index=True, use_container_width=True)

st.subheader("2. Data detection")
detected = detect_metadata(data)
mapping = {}
with st.expander("Review metadata mappings", expanded=False):
    options = ["<none>"] + cols
    labels = {"sample": "Sample ID", "donor": "Donor / independent sample ID",
              "specimen": "Specimen type", "replicate": "Replicate number",
              "flag": "Global flag", "batch": "Source batch / row ID"}
    boxes = st.columns(3)
    for i, (field, label) in enumerate(labels.items()):
        value = boxes[i % 3].selectbox(label, options, index=options.index(detected[field]) if detected[field] else 0,
                                      key=f"meta_{field}_{digest}_{sheet}")
        mapping[field] = None if value == "<none>" else value
    identities = {"Automatic (detect sample-ID format)": "auto",
                  "Full sample ID (keep text unchanged)": "full_sample",
                  "Explicit donor / sample column": "explicit", "Collection prefix + D-token": "prefix",
                  "Parsed D-token only": "token", "Each row is an independent sample": "row"}
    identity_label = st.selectbox("Donor identity rule", list(identities))
try:
    prepared, notices = prepare_metadata(data, mapping, identities[identity_label])
except Exception as exc:
    st.error(str(exc))
    show_results()
    st.stop()
for notice in notices:
    st.info(notice)
a, b, c = st.columns(3)
a.metric("Independent donors / samples", prepared.loc[prepared.parse_ok, "donor"].nunique())
b.metric("Specimen types", prepared.loc[prepared.parse_ok, "specimen_type"].nunique())
c.metric("Rows with global flag FALSE", int(prepared["global_flag_bool"].eq(False).sum()))
if (~prepared.parse_ok).any():
    st.warning(f"{int((~prepared.parse_ok).sum())} rows have missing/unparsed identities and will be excluded.")
with st.expander("Donor identity audit"):
    display_table(prepared[["source_row", "source_batch_id", "bloodSampleId", "donor", "specimen_type", "replicate_number", "parse_ok"]], hide_index=True, use_container_width=True)
types = sorted(prepared.loc[prepared.parse_ok, "specimen_type"].astype(str).unique())
donors = sorted(prepared.loc[prepared.parse_ok, "donor"].astype(str).unique())
selected_donors = st.multiselect("Donors / samples to include", donors, default=donors, key=f"donors_{digest}_{sheet}")

st.subheader("3. Measured and reference columns")
edited_pairs = pair_controls(cols, f"pairs_v4_{digest}_{sheet}")
st.caption("Normal-range markers retain the source app’s defaults for recognized analytes. Edit or clear them for another population. They do not determine residual normality.")

st.subheader("4. Regression groups and confidence intervals")
group_table = group_controls(default_groups(types), types, f"groups_{digest}_{sheet}")
st.caption("Mc and Mc2 are combined by default, as in the source app. Other specimen types retain separate groups.")
a, b = st.columns(2)
a.caption("Pearson’s R 95% CI: Fisher-z")
show_ranges = b.checkbox("Show normal-range markers on plots", value=True)
st.caption("Automatic generalized ESD is enabled. For tested subsets with fewer than 20 complete replicate rows, the original method performs no ESD removal.")

signature = hashlib.sha256(json.dumps({"input": digest, "sheet": sheet, "mapping": mapping,
    "identity": identities[identity_label], "donors": selected_donors, "pairs": edited_pairs.to_json(),
    "groups": group_table.to_json(), "ci_method": "Fisher-z", "ranges": show_ranges}, sort_keys=True).encode()).hexdigest()
job = st.session_state.get("regression_2_job")
busy = job is not None and not job.snapshot()["done"]
run = st.button("Run Regression 2", type="primary", use_container_width=True, disabled=busy)
if run and not busy:
    try:
        selected_pairs = validate_pairs(edited_pairs, cols)
        groups = validate_groups(group_table, types)
        if not selected_donors:
            raise ValueError("Select at least one donor/sample.")
        job = AnalysisJob(data, prepared, selected_pairs, groups, selected_donors, 0,
                          signature=signature, source=f"{name}; worksheet {sheet}; SHA256 {digest}",
                          show_ranges=show_ranges)
        st.session_state["regression_2_job"] = job
        job.start()
        st.rerun()
    except Exception as exc:
        st.error(f"Analysis could not start: {exc}")

show_results(signature)
