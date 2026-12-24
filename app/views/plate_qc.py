"""Plate QC: is the raw data sane before we trust any fit?"""
from __future__ import annotations

import streamlit as st

import _bootstrap  # noqa: F401
from state import S, get_processed
from tecan_growth import plots
from tecan_growth.plateqc import run_plate_qc

s = S()
st.title("Plate QC")
run = s.get("run")
if run is None:
    st.info("Load a plate on the Home page first.")
    st.page_link("Home.py", label="Home", icon=":material/home:")
    st.stop()

st.markdown("Raw-well checks that do not depend on any model: dead wells, edge effects, "
            "disagreeing replicates, blanks that grew, and whether the incubator held its temperature.")

st.plotly_chart(plots.delta_od_heatmap(run, s.get("key")), theme=None, width="stretch")

if s.get("key") is not None:
    try:
        processed = get_processed()
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
        st.stop()
    try:
        report = run_plate_qc(run, s.get("key"))
    except Exception as e:  # noqa: BLE001
        report = None
        st.warning(f"Plate checks could not run: {e}")
    if report is not None:
        st.subheader("Plate checks")
        counts = report.conditions.qc_status.value_counts()
        st.markdown(f"Overall **{report.status}**: {counts.get('pass', 0)} conditions pass, "
                    f"{counts.get('corrected', 0)} need a correction (bad blank or well left out), "
                    f"{counts.get('fail', 0)} cannot be trusted. Run analysis uses the plain plate; "
                    "`tecan_growth.plateqc.analyze_plate_qc` applies these corrections.")
        flagged = report.conditions[report.conditions.qc_status != "pass"]
        if len(flagged):
            st.dataframe(flagged[["curve_id", "qc_status", "qc_reason"]], hide_index=True, width="stretch")
        warn = report.flags_for(severity="warn")
        if len(warn):
            st.dataframe(warn[["level", "target", "check", "severity", "message"]], hide_index=True, width="stretch")
        with st.expander("Full plate report"):
            st.markdown(report.to_markdown())
    media = st.selectbox("Media", list(dict.fromkeys(processed.conditions.media)), key="qc_media")
    blanked = st.toggle("Show blank-subtracted values", value=True, key="qc_blanked")
    st.plotly_chart(plots.replicate_facets(processed, media, blanked=blanked), theme=None, width="stretch")

    blanks = processed.blanks[processed.blanks.media == media]
    if len(blanks):
        rise = float(blanks.blank_mean.max() - blanks.blank_mean.iloc[:5].mean())
        if rise > 0.1:
            st.warning(f"The {media} blank wells rose by {rise:.2f} OD during the run. "
                       "Media-only wells should stay flat; check for contamination.")
        else:
            st.caption(f"{media} blanks drifted by {rise:+.3f} OD over the run (flat is good).")
    if processed.qc:
        with st.expander(f"{len(processed.qc)} QC note(s)"):
            for q in processed.qc:
                st.write("• " + q)

st.plotly_chart(plots.temperature_trace(run), theme=None, width="stretch")
