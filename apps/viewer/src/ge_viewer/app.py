"""The Ground Eyes viewer (GE-0023, MVP.md section 6.7).

    uv run streamlit run apps/viewer/src/ge_viewer/app.py

Four views of one run - the image strip with its fitted sinusoids, a tadpole
plot, a stereonet and a rose against the expert picks - and a review queue
sorted by lowest confidence that writes back through ``POST /review``.

Everything comes from the API (:mod:`ge_viewer.client`). Nothing here opens a
file or imports `dipnet`: the viewer is the part that gets deployed somewhere
other than Steven's laptop, and a viewer that reached into the data directory
would work perfectly in development and nowhere else.

The module is deliberately thin. Every picture is a pure function in
:mod:`ge_viewer.plots` and every request is a method on the client, so the only
thing that needs Streamlit to test is the glue - which is this file, and which
is why there is so little of it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Final

import streamlit as st
from ge_contract import UncertaintyRecord

from ge_viewer import plots
from ge_viewer.client import DEFAULT_BASE_URL, ApiError, GroundEyesClient, Strip, Verdict

DEFAULT_WELL: Final = "16A(78)-32"
API_URL_ENV: Final = "GE_API_URL"
DECISIONS: Final = ("accept", "edit", "reject")
QUEUE_SIZE: Final = 25
"""Picks shown in the review queue at once. A reviewer works a screen at a time."""


def sorted_for_review(records: list[UncertaintyRecord]) -> list[UncertaintyRecord]:
    """Lowest confidence first: the queue is a worklist, not a catalogue.

    This is the whole proposition of experiment 7 - that a reviewer can spend
    their attention where the model is least sure - so the ordering is the
    feature rather than a display preference. Depth breaks ties, so a screen of
    equally uncertain picks still reads down the hole.

    Every record has a confidence: ``ge_contract`` requires one, so there is no
    missing case to handle here.
    """
    return sorted(records, key=lambda record: (record.confidence, record.where.md_m))


def _client(base_url: str) -> GroundEyesClient:
    return GroundEyesClient(base_url)


def _strip_panel(strip: Strip, picks: list[UncertaintyRecord]) -> None:
    st.pyplot(
        plots.image_strip(strip.png, strip.extent, picks, strip.hole_diameter_m),
        use_container_width=True,
    )


def api_base_url(environ: Mapping[str, str]) -> str:
    """Where the API is, from the environment, falling back to the local default.

    ``infra/compose.yaml`` sets ``GE_API_URL`` to ``http://api:8000``: inside the
    compose network the service is a hostname, and a viewer that only knew
    ``localhost`` would work on the laptop and nowhere else - which is the bug
    this module's own docstring warns about (GE-0024).

    It supplies the sidebar's *default*, not its value. A reviewer can still
    point the viewer somewhere else, and Streamlit keeps what they typed.
    """
    return environ.get(API_URL_ENV, "").strip() or DEFAULT_BASE_URL


def main() -> None:  # pragma: no cover - the Streamlit glue
    st.set_page_config(page_title="Ground Eyes", layout="wide")
    st.title("Ground Eyes")
    st.caption("Fracture and bedding picks on borehole images, with uncertainty.")

    base_url = st.sidebar.text_input("API", value=api_base_url(os.environ))
    client = _client(base_url)

    try:
        health = client.health()
    except ApiError as error:
        st.error(f"The service is not answering.\n\n{error}")
        return
    st.sidebar.success(f"API {health['version']} - {health['runs']} run(s)")
    if not health.get("model_available", False):
        st.sidebar.warning(
            "No model checkpoint is loaded, so this service cannot interpret anything. "
            "Train one and restart it with the checkpoint configured."
        )

    well = st.sidebar.text_input("Well", value=DEFAULT_WELL)
    run_id = st.sidebar.text_input("Run", value="", help="A run number from POST /interpret.")
    if st.sidebar.button("Interpret an interval"):
        start = st.session_state.get("md_start", 3226.0)
        stop = st.session_state.get("md_stop", 3231.0)
        try:
            run_id = client.interpret(well, md_start_m=start, md_stop_m=stop)
            st.sidebar.info(f"queued as {run_id}")
        except ApiError as error:
            st.sidebar.error(str(error))
    if not run_id:
        st.info("Enter a run number, or queue an interval from the sidebar.")
        return

    try:
        status, picks = client.picks(run_id)
    except ApiError as error:
        st.error(str(error))
        return
    if status != "done":
        st.warning(f"Run {run_id} is {status}.")
        if status == "failed":
            return
    st.subheader(f"Run {run_id}: {len(picks)} pick(s)")

    depths = [record.where.md_m for record in picks]
    experts = client.experts(well, md_start_m=min(depths), md_stop_m=max(depths)) if depths else []

    strip_column, tadpole_column = st.columns([3, 2])
    with strip_column:
        try:
            _strip_panel(client.strip(run_id), picks)
        except ApiError as error:
            st.warning(f"No image for this run: {error}")
    with tadpole_column:
        st.pyplot(plots.tadpole(picks), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.pyplot(plots.stereonet(picks, experts), use_container_width=True)
    with right:
        st.pyplot(plots.rose_diagram(picks, experts), use_container_width=True)

    _review_queue(client, run_id, picks)


def _review_queue(
    client: GroundEyesClient, run_id: str, picks: list[UncertaintyRecord]
) -> None:  # pragma: no cover - the Streamlit glue
    st.subheader("Review queue")
    st.caption("Lowest confidence first. Decisions are stored for later fine-tuning.")
    queue = sorted_for_review(picks)[:QUEUE_SIZE]
    if not queue:
        st.info("Nothing to review.")
        return
    reviewer = st.text_input("Reviewer", value="")
    for index, record in enumerate(queue):
        confidence = record.confidence
        pick = plots.dip_value(record)
        with st.expander(
            f"{record.where.md_m:.2f} m - {pick.dip_deg:.0f}/{pick.azimuth_deg:.0f}"
            f" - confidence {confidence:.3f}"
        ):
            decision = st.radio("Decision", DECISIONS, horizontal=True, key=f"d{index}")
            note = st.text_input("Note", key=f"n{index}")
            corrected = None
            if decision == "edit":
                corrected = {
                    "dip_deg": st.number_input(
                        "Corrected dip",
                        0.0,
                        90.0,
                        float(pick.dip_deg),
                        key=f"dip{index}",
                    ),
                    "azimuth_deg": st.number_input(
                        "Corrected azimuth",
                        0.0,
                        360.0,
                        float(pick.azimuth_deg),
                        key=f"az{index}",
                    ),
                    "type": pick.type,
                }
            if st.button("Submit", key=f"s{index}"):
                try:
                    client.review(
                        Verdict(
                            run_id=run_id,
                            md_m=record.where.md_m,
                            decision=decision,
                            corrected=corrected,
                            note=note,
                            reviewer=reviewer,
                        )
                    )
                    st.success("Stored.")
                except ApiError as error:
                    st.error(str(error))


if __name__ == "__main__":  # pragma: no cover
    main()
