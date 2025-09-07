# app.py
# Vibriss - Resume screener with selectable LLM backend (Hugging Face, Cohere, Local)
import os
import time
import requests
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
import docx2txt

# ---------------- Helper functions (resume parsing + TF-IDF) ---------------- #
def extract_text_from_pdf(file):
    try:
        reader = PdfReader(file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text.strip()
    except Exception:
        return ""

def extract_text_from_docx(file):
    try:
        return docx2txt.process(file)
    except Exception:
        return ""

def read_resume(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)
    if name.endswith(".docx"):
        return extract_text_from_docx(uploaded_file)
    return ""

def compute_similarity(resume_texts, job_description):
    corpus = resume_texts + [job_description]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)
    job_vec = tfidf_matrix[-1]
    resume_vecs = tfidf_matrix[:-1]
    scores = cosine_similarity(resume_vecs, job_vec)
    return scores.flatten()

# ---------------- LLM backend functions ---------------- #

# 1) Hugging Face Inference API
def generate_with_hf(prompt, model_id, hf_api_key, max_tokens=200, timeout=60):
    if not hf_api_key:
        return "⚠️ No Hugging Face API key provided. Enter it in the 'Hugging Face API Key' field."
    url = f"https://api-inference.huggingface.co/models/{model_id}"
    headers = {"Authorization": f"Bearer {hf_api_key}"}
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": max_tokens, "return_full_text": False}
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.exceptions.Timeout:
        return "⚠️ Hugging Face request timed out."
    except Exception as e:
        return f"⚠️ Hugging Face request error: {e}"

    if resp.status_code != 200:
        # show server error message if present
        try:
            detail = resp.json()
        except Exception:
            detail = resp.text
        return f"⚠️ Hugging Face API error {resp.status_code}: {detail}"

    try:
        data = resp.json()
    except Exception:
        return f"⚠️ Invalid JSON response: {resp.text}"

    # Many HF text-generation models return a list of dicts with 'generated_text'
    # Some return {"generated_text": "..."}
    if isinstance(data, list) and data and isinstance(data[0], dict) and "generated_text" in data[0]:
        return data[0]["generated_text"].strip()
    if isinstance(data, dict) and "generated_text" in data:
        return data["generated_text"].strip()
    # If model returns a list of strings
    if isinstance(data, list) and isinstance(data[0], str):
        return data[0].strip()
    # Fallback: return stringified JSON
    return str(data)

# 2) Cohere (if user picks)
def generate_with_cohere(prompt, api_key, model="command-r-plus"):
    import cohere
    co = cohere.Client(api_key)

    # Use Chat API (new standard for Cohere)
    response = co.chat(
        model=model,  # better to use "command-r-plus" (new stable model)
        message=prompt,
        temperature=0.5,
    )

    return response.text


# 3) Local transformers pipeline
def generate_with_local(prompt, local_model_name="google/flan-t5-large", max_length=200):
    try:
        from transformers import pipeline
    except Exception:
        return "⚠️ transformers not installed. Run: pip install transformers accelerate"
    try:
        # Try text2text (for T5-like models) first
        try:
            generator = pipeline("text2text-generation", model=local_model_name)
        except Exception:
            generator = pipeline("text-generation", model=local_model_name)
        out = generator(prompt, max_length=max_length, do_sample=False)
        # out can be list of dicts
        if isinstance(out, list) and isinstance(out[0], dict):
            # try keys
            for key in ("generated_text", "summary_text", "text"):
                if key in out[0]:
                    return out[0][key].strip()
            # fallback
            return str(out[0])
        if isinstance(out, str):
            return out.strip()
        return str(out)
    except Exception as e:
        return f"⚠️ Local model error: {e}"

# unified wrapper
def generate_candidate_message(candidate_name, match_score, resume_text, jd_text,
                               backend="huggingface", hf_model="google/flan-t5-large",
                               hf_key=None, cohere_key=None, local_model="google/flan-t5-large"):
    # short prompt (truncate resume to keep tokens low)
    status = "shortlisted" if match_score >= 70 else "not shortlisted"
    prompt = f"""You are an HR assistant. Write a polite, professional message to a candidate.

Candidate: {candidate_name}
Match Score: {match_score:.2f}%
Status: {status}

Job Description:
{jd_text[:800]}

Resume (summary):
{resume_text[:800]}

Write:
1) One-line decision (shortlisted / not shortlisted).
2) 1-2 strengths.
3) 1 suggestion to improve.
Keep it concise (max 5 sentences).
"""
    if backend == "huggingface":
        return generate_with_hf(prompt, hf_model, hf_key)
    if backend == "cohere":
        return generate_with_cohere(prompt, cohere_key)
    if backend == "local":
        return generate_with_local(prompt, local_model)
    return "⚠️ Unknown backend"

# --------------- Streamlit UI --------------- #
st.set_page_config(page_title="Vibriss - Resume Screener (LLM backends)", layout="wide")
st.title("Vibriss — AI Resume Screener (select LLM backend)")

# left: JD + keys, right: file uploader + settings
colA, colB = st.columns([2, 3])

with colA:
    st.header("Job Description")
    jd_text = st.text_area("Paste job description here", height=280)

    st.markdown("### LLM backend & keys")
    backend = st.selectbox("Choose LLM backend", ["huggingface", "cohere", "local"])

    hf_model = st.text_input("Hugging Face model id (for HF backend)", value="google/flan-t5-large")
    hf_api_key = st.text_input("Hugging Face API Key (if using HF)", type="password",
                              value=os.environ.get("HF_API_KEY", ""))

    cohere_model = st.text_input("Cohere model (for Cohere backend)", value="command-xlarge-nightly")
    cohere_api_key = st.text_input("Cohere API Key (if using Cohere)", type="password",
                                  value=os.environ.get("COHERE_API_KEY", ""))

    local_model = st.text_input("Local model name (for local backend)", value="google/flan-t5-large")
    st.markdown("""
    **Notes**
    - For Hugging Face: go to https://huggingface.co/settings/tokens to get an API token and select a model published for inference.
    - For Cohere: create an API key at https://cohere.ai
    - For Local: ensure you have the model downloaded/accessible and `transformers` installed.
    """)

with colB:
    st.header("Candidate Resumes")
    uploaded = st.file_uploader("Upload multiple resumes (.pdf / .docx)", type=["pdf", "docx"], accept_multiple_files=True)

# Run screening button
if st.button("Run Screening") and jd_text and uploaded:
    st.info("Computing TF-IDF matches (fast)...")
    resume_texts = []
    names = []
    for f in uploaded:
        txt = read_resume(f)
        resume_texts.append(txt if txt else "")
        names.append(f.name.rsplit(".", 1)[0])

    scores = compute_similarity(resume_texts, jd_text)
    results = pd.DataFrame({
        "Candidate Name": names,
        "Match Score (%)": (scores * 100).round(2),
        "Resume Text": resume_texts
    }).sort_values("Match Score (%)", ascending=False).reset_index(drop=True)

    st.session_state["results_df"] = results
    st.session_state["jd_text"] = jd_text
    # store backend settings to session for use later
    st.session_state["llm_backend"] = backend
    st.session_state["hf_model"] = hf_model
    st.session_state["hf_key"] = hf_api_key
    st.session_state["cohere_model"] = cohere_model
    st.session_state["cohere_key"] = cohere_api_key
    st.session_state["local_model"] = local_model
    # cache for generated messages
    st.session_state.setdefault("generated_messages", {})

# Display results if present
if "results_df" in st.session_state:
    results_df = st.session_state["results_df"]
    st.subheader("Candidate Ranking")
    st.dataframe(results_df[["Candidate Name", "Match Score (%)"]], use_container_width=True)

    st.subheader("Candidate details & generate feedback")
    for idx, row in results_df.iterrows():
        candidate = row["Candidate Name"]
        score = row["Match Score (%)"]
        resume_text = row["Resume Text"]

        key = f"{candidate}::{st.session_state.get('llm_backend')}::{st.session_state.get('hf_model')}"
        cached = st.session_state["generated_messages"].get(key)

        with st.expander(f"{candidate} — {score}%"):
            st.write(resume_text[:1200] + ("..." if len(resume_text) > 1200 else ""))

            if cached:
                st.info("Cached message (already generated)")
                st.write(cached)
            else:
                if st.button(f"Generate message for {candidate}", key=f"gen_{idx}"):
                    # run LLM and show spinner
                    backend = st.session_state.get("llm_backend", "huggingface")
                    st.session_state["generated_messages"][key] = "⏳ Generating..."
                    with st.spinner("Generating message..."):
                        try:
                            msg = generate_candidate_message(
                                candidate_name=candidate,
                                match_score=score,
                                resume_text=resume_text,
                                jd_text=st.session_state.get("jd_text", ""),
                                backend=backend,
                                hf_model=st.session_state.get("hf_model"),
                                hf_key=st.session_state.get("hf_key"),
                                cohere_key=st.session_state.get("cohere_key"),
                                local_model=st.session_state.get("local_model")
                            )
                        except Exception as e:
                            msg = f"⚠️ Error while generating: {e}"
                        # cache and display
                        st.session_state["generated_messages"][key] = msg
                        st.success("AI feedback:")
                        st.write(msg)

    # allow downloading the ranking + cached messages
    df_out = results_df[["Candidate Name", "Match Score (%)"]].copy()
    df_out["AI Message"] = df_out["Candidate Name"].apply(
        lambda n: st.session_state["generated_messages"].get(f"{n}::{st.session_state.get('llm_backend')}::{st.session_state.get('hf_model')}", "")
    )
    st.download_button("Download results CSV", data=df_out.to_csv(index=False), file_name="resume_results.csv", mime="text/csv")

# Reset
if st.button("Reset"):
    for k in ["results_df", "jd_text", "llm_backend", "hf_model", "hf_key", "cohere_model", "cohere_key", "generated_messages"]:
        if k in st.session_state:
            del st.session_state[k]
    st.experimental_rerun()
