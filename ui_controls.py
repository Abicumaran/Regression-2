"""Plain Streamlit controls and HTML tables, without the lazy-loaded data grid."""
import pandas as pd
import streamlit as st


def group_controls(defaults, types, key):
    rows = defaults.to_dict("records")
    extra = st.number_input("Additional custom groups", min_value=0, max_value=20, value=0, key=f"{key}_extras")
    rows += [{"Run": False, "Group": f"Custom group {i + 1}", "Specimen types": ""} for i in range(int(extra))]
    edited = []
    for i, row in enumerate(rows):
        prefix = f"{key}_{i}"
        enabled = st.checkbox(f"Include group: {row['Group']}", value=row["Run"], key=f"{prefix}_run")
        with st.expander(f"{row['Group']} — group settings"):
            name = st.text_input("Group name", value=row["Group"], key=f"{prefix}_name")
            selected = st.multiselect("Specimen types", types,
                default=[x.strip() for x in row["Specimen types"].split(",") if x.strip()], key=f"{prefix}_types")
        edited.append({"Run": enabled, "Group": name, "Specimen types": ", ".join(selected)})
    return pd.DataFrame(edited, columns=["Run", "Group", "Specimen types"])


def display_table(frame, **_):
    """Escape uploaded content and bound the on-screen preview; exports stay complete."""
    if frame.empty:
        st.caption("No rows to display.")
        return
    html = frame.head(200).to_html(index=False, escape=True, na_rep="", border=0,
                                   float_format=lambda value: f"{value:.6g}", classes="r2-table")
    st.markdown('<div class="r2-table-wrap" tabindex="0" role="region" aria-label="Data table">' + html + '</div>', unsafe_allow_html=True)
    if len(frame) > 200:
        st.caption(f"Showing the first 200 of {len(frame):,} rows. Download the report for all rows.")


def table_styles():
    st.markdown("""<style>
    .r2-table-wrap {overflow:auto; max-height:480px; margin:0.5rem 0 1rem;
      border:1px solid #8885; border-radius:8px;}
    .r2-table {border-collapse:collapse; width:100%; font-size:0.875rem;}
    .r2-table th,.r2-table td {padding:0.6rem 0.8rem; text-align:left;
      border-bottom:1px solid #8883; white-space:nowrap;}
    .r2-table th {font-weight:600;}
    </style>""", unsafe_allow_html=True)
