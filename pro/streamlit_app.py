"""Interface : streamlit run streamlit_app.py"""
import hashlib
import uuid
from pathlib import Path

import streamlit as st
from langgraph.types import Command

from deepscan.agents.human import CHOICES
from deepscan.orchestration.workflow import deep_scan_graph

st.title("DeepScan")
file = st.file_uploader("Image à analyser", type=["jpg", "jpeg", "png", "webp"])
if file:
    data = file.getvalue()
    key = hashlib.sha256(data).hexdigest()
    st.image(data)
    if st.button("Analyser"):
        folder = Path("data/uploads")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{key[:16]}{Path(file.name).suffix.lower()}"
        path.write_bytes(data)
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        with st.spinner("Analyse en cours"):
            state = deep_scan_graph.invoke({"file_path": str(path)}, config)
        st.session_state.run = (key, config, state)

    run = st.session_state.get("run")
    if run and run[0] == key:
        _, config, state = run
        if state["status"] == "ERROR":
            st.error(state["result"])
            st.stop()
        fusion = state["fusion_result"]
        st.subheader(f"Verdict automatique : {fusion['verdict']}")
        st.json(state["supervisor_result"])
        if "__interrupt__" in state:
            st.warning("Validation humaine requise. " + "; ".join(fusion["reasons"]))
            verdict = st.radio("Verdict de l'expert", CHOICES, index=2)
            comment = st.text_input("Commentaire")
            if st.button("Valider"):
                state = deep_scan_graph.invoke(
                    Command(resume={"verdict": verdict, "comment": comment}), config)
                st.session_state.run = (key, config, state)
                st.rerun()
        else:
            report = Path(state["report_path"])
            st.download_button("Télécharger le rapport", report.read_bytes(), report.name, "text/html")
