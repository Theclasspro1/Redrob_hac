import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Redrob Candidate Ranker", layout="wide")

st.title("Redrob AI Candidate Ranking Demo")

st.markdown("""
Lightweight demonstration of the ranking pipeline.

Upload a **candidate JSONL** file (≤100 candidates recommended for the demo),
then run the same ranking engine used in the submission.
""")

uploaded = st.file_uploader(
    "Upload candidates (.jsonl or .jsonl.gz)",
    type=["jsonl", "gz"]
)

top_n = st.slider(
    "Number of ranked candidates",
    min_value=10,
    max_value=100,
    value=50
)

use_embeddings = st.checkbox(
    "Use precomputed embeddings (optional)",
    value=False
)

embedding_file = None
if use_embeddings:
    embedding_file = st.file_uploader(
        "Upload embeddings.npz",
        type=["npz"]
    )

if st.button("Run Ranking"):

    if uploaded is None:
        st.error("Please upload a candidate JSONL file.")
        st.stop()

    with tempfile.TemporaryDirectory() as tmp:

        tmp = Path(tmp)

        candidate_path = tmp / uploaded.name

        with open(candidate_path, "wb") as f:
            f.write(uploaded.getbuffer())

        output_csv = tmp / "submission.csv"

        cmd = [
            "python",
            "rank.py",
            "--candidates",
            str(candidate_path),
            "--out",
            str(output_csv),
            "--top",
            str(top_n),
        ]

        if use_embeddings:

            if embedding_file is None:
                st.error("Embeddings enabled but no embeddings file uploaded.")
                st.stop()

            emb_path = tmp / "embeddings.npz"

            with open(emb_path, "wb") as f:
                f.write(embedding_file.getbuffer())

            cmd.extend([
                "--embeddings",
                str(emb_path)
            ])

        with st.spinner("Ranking candidates..."):

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True
            )

        st.subheader("Pipeline Log")

        st.code(result.stderr)

        if result.returncode != 0:

            st.error("Ranking failed.")

            st.code(result.stdout)

            st.stop()

        st.success("Ranking completed successfully!")

        df = pd.read_csv(output_csv)

        st.subheader("Top Ranked Candidates")

        table_df = df.drop(columns=["reasoning"]) if "reasoning" in df.columns else df
        st.dataframe(table_df)

        if "reasoning" in df.columns and "candidate_id" in df.columns:
            st.subheader("Candidate Reasoning")

            for _, row in df.iterrows():
                candidate_id = row["candidate_id"]
                with st.expander(f"Candidate {candidate_id}"):
                    st.write(row.drop(labels=["reasoning"]).to_frame().T)
                    st.text_area(
                        "Reasoning",
                        value=str(row["reasoning"]),
                        height=250,
                        key=f"reasoning_{candidate_id}"
                    )

        with open(output_csv, "rb") as f:
            st.download_button(
                "⬇ Download submission.csv",
                data=f,
                file_name="submission.csv",
                mime="text/csv"
            )