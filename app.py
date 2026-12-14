import os
import re
import json
import math
import hashlib
from datetime import datetime, timedelta

import streamlit as st
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document
except ImportError:
    Document = None


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="StudyMate | Personal Study Planner",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# CUSTOM DESIGN
# ---------------------------------------------------------

# ---------------------------------------------------------
# CUSTOM DESIGN - MINT GREEN & SAGE GREEN THEME
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --mint: #A8DCC4;
    --sage: #75B99A;
    --deep-sage: #398B70;
    --peach: #F5A36F;
    --cream: #F5F0DF;
    --forest: #244B3C;
    --pale-mint: #DDF2E5;
}

/* Main website background */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: var(--forest);
}

.stApp {
    background: var(--mint);
    color: var(--forest);
}

[data-testid="stHeader"] {
    background: var(--mint);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--sage);
    border-right: 1px solid #5EA487;
}

[data-testid="stSidebar"] * {
    color: var(--forest) !important;
}

/* Headings */
h1, h2, h3, h4 {
    color: var(--forest) !important;
}

/* Dashboard welcome section */
.hero {
    background: var(--pale-mint);
    border: 1px solid #91CDB0;
    border-radius: 18px;
    padding: 26px 28px;
    margin-bottom: 18px;
}

.hero h1 {
    color: var(--forest);
    font-size: 32px;
}

.hero p {
    color: var(--forest);
    font-size: 15px;
}

/* Dashboard cards */
.stat-card, .section-card {
    background: var(--cream);
    border: 1px solid #D8D2BD;
    border-radius: 15px;
    padding: 18px;
}

.stat-card {
    min-height: 112px;
}

.stat-label {
    color: var(--forest);
    font-size: 13px;
}

.stat-value {
    color: var(--forest);
    font-size: 27px;
    font-weight: 800;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: var(--deep-sage);
    color: white !important;
    border: 1px solid var(--deep-sage);
    border-radius: 10px;
    font-weight: 600;
    min-height: 42px;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #2F765F;
    color: white !important;
}

/* Input boxes */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background: white !important;
    color: var(--forest) !important;
    border: 1px solid #8DBFA5 !important;
    border-radius: 9px !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #61796D !important;
}

/* Dropdown */
[data-baseweb="select"] > div {
    background: white !important;
    color: var(--forest) !important;
    border-color: #8DBFA5 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: var(--pale-mint);
    border: 1px dashed var(--deep-sage);
    border-radius: 12px;
    padding: 10px;
}

[data-testid="stFileUploader"] * {
    color: var(--forest) !important;
}

/* Progress bar */
.stProgress > div > div > div > div {
    background-color: var(--deep-sage);
}

/* Chat messages */
.stChatMessage {
    background: var(--cream);
    border: 1px solid #D8D2BD;
    border-radius: 12px;
    color: var(--forest);
}

[data-testid="stChatInput"] textarea {
    background: white !important;
    color: var(--forest) !important;
}

/* Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--cream);
    border-color: #D8D2BD !important;
    border-radius: 14px;
}

/* Metrics */
[data-testid="stMetric"] {
    background: var(--cream);
    border: 1px solid #D8D2BD;
    border-radius: 12px;
    padding: 12px;
}

/* Tabs and alerts */
.stTabs [data-baseweb="tab"] {
    color: var(--forest);
}

div[data-testid="stAlert"] * {
    color: var(--forest) !important;
}

/* Peach highlight */
[data-testid="stMetricValue"] {
    color: var(--forest) !important;
}

hr {
    border-color: #83B99B;
}

/* Footer */
.small-note {
    color: var(--forest);
    opacity: 0.78;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------
def init_state():
    defaults = {
        "documents": [],
        "chunks": [],
        "chat_history": [],
        "study_goal": "",
        "subject": "",
        "study_hours": 2,
        "completed_topics": [],
        "revision_plan": [],
        "progress": 0,
        "last_retrieved": [],
        "uploaded_names": [],
        "session_started": datetime.now().strftime("%d %b %Y, %I:%M %p")
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()


# ---------------------------------------------------------
# FILE EXTRACTION
# ---------------------------------------------------------
def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".txt"):
            raw = uploaded_file.getvalue()
            for encoding in ("utf-8", "latin-1"):
                try:
                    return raw.decode(encoding)
                except UnicodeDecodeError:
                    continue
            return raw.decode("utf-8", errors="ignore")

        if name.endswith(".pdf"):
            if PdfReader is None:
                return ""
            reader = PdfReader(uploaded_file)
            pages = []
            for page in reader.pages:
                pages.append(page.extract_text() or "")
            return "\n".join(pages)

        if name.endswith(".docx"):
            if Document is None:
                return ""
            doc = Document(uploaded_file)
            return "\n".join(p.text for p in doc.paragraphs)

    except Exception as exc:
        st.error(f"Could not read {uploaded_file.name}: {exc}")
    return ""


def split_into_chunks(text, chunk_size=850, overlap=130):
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    chunks = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        if end < len(clean):
            boundary = clean.rfind(". ", start, end)
            if boundary > start + int(chunk_size * 0.55):
                end = boundary + 1
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def add_uploaded_files(files):
    existing = {d["name"] for d in st.session_state.documents}
    added = 0
    for uploaded in files:
        if uploaded.name in existing:
            continue
        text = extract_text(uploaded)
        if not text.strip():
            st.warning(f"No readable text found in {uploaded.name}. It may be scanned or empty.")
            continue
        parts = split_into_chunks(text)
        doc_id = hashlib.md5((uploaded.name + str(len(text))).encode()).hexdigest()[:10]
        st.session_state.documents.append({
            "name": uploaded.name,
            "text": text,
            "doc_id": doc_id,
            "char_count": len(text)
        })
        for i, part in enumerate(parts):
            st.session_state.chunks.append({
                "text": part,
                "source": uploaded.name,
                "chunk_id": f"{doc_id}_{i}"
            })
        added += 1
    if added:
        st.session_state.uploaded_names = [d["name"] for d in st.session_state.documents]
    return added


# ---------------------------------------------------------
# RAG RETRIEVAL
# ---------------------------------------------------------
def retrieve_relevant_chunks(question, top_k=4):
    chunks = st.session_state.chunks
    if not chunks:
        return []
    corpus = [item["text"] for item in chunks]
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(corpus + [question])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        best_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in best_indices:
            if scores[idx] > 0:
                result = dict(chunks[idx])
                result["score"] = float(scores[idx])
                results.append(result)
        return results
    except ValueError:
        return []


# ---------------------------------------------------------
# GEMINI API (OPTIONAL)
# ---------------------------------------------------------
def ask_gemini(prompt):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None, "GEMINI_API_KEY is not configured."

    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        "models/gemini-2.5-flash:generateContent"
        f"?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 1200
        }
    }
    try:
        response = requests.post(url, json=payload, timeout=45)
        if response.status_code != 200:
            return None, f"Gemini API returned status {response.status_code}: {response.text[:400]}"
        data = response.json()
        answer = data["candidates"][0]["content"]["parts"][0]["text"]
        return answer, None
    except Exception as exc:
        return None, f"Gemini connection error: {exc}"


def build_grounded_answer(question, retrieved):
    if not retrieved:
        return (
            "I couldn't find a sufficiently relevant section in your uploaded notes. "
            "Please upload notes that cover this topic or ask a question using the terms "
            "found in your notes."
        )

    context = "\n\n".join(
        f"[Source: {item['source']}]\n{item['text']}" for item in retrieved
    )
    prompt = f"""
You are StudyMate, a focused college study assistant.
Answer the student's question using ONLY the study-note context below.
Do not invent facts or add unsupported syllabus content.
If the notes do not contain the answer, clearly say so.
Use simple, student-friendly English. Keep the answer focused on studying.
Mention the source file names when useful.

STUDENT QUESTION:
{question}

UPLOADED NOTE CONTEXT:
{context}
"""
    answer, error = ask_gemini(prompt)
    if answer:
        return answer

    # Local fallback: provide retrieved evidence without pretending it is an AI-generated answer.
    excerpts = "\n\n".join(
        f"**From {item['source']}:**\n{item['text']}" for item in retrieved[:3]
    )
    return (
        "I found these relevant sections in your uploaded notes. "
        "A Gemini API key is not currently available, so this is a retrieved-note response "
        "rather than an AI-generated explanation.\n\n" + excerpts
    )


# ---------------------------------------------------------
# STUDY PLAN GENERATION
# ---------------------------------------------------------
def extract_topic_candidates(text):
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    candidates = []
    for line in lines:
        if not line or len(line) < 4 or len(line) > 100:
            continue
        if len(line.split()) <= 12 and (
            re.match(r"^(\d+[\.\)]|unit\s+\w+|chapter\s+\w+|[A-Z][A-Za-z0-9 /&()-]+:?)$", line, re.I)
            or line.isupper()
        ):
            cleaned = re.sub(r"^\d+[\.\)]\s*", "", line).strip(" :-")
            if cleaned and cleaned.lower() not in [x.lower() for x in candidates]:
                candidates.append(cleaned)

    # Add meaningful sentence fragments if the document has no headings.
    if not candidates:
        sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))
        for sentence in sentences:
            sentence = sentence.strip()
            if 4 <= len(sentence.split()) <= 10 and len(sentence) < 90:
                if sentence not in candidates:
                    candidates.append(sentence.rstrip("."))
            if len(candidates) >= 12:
                break
    return candidates[:20]


def create_revision_plan(goal, subject, hours, preferred_topics=""):
    all_text = "\n".join(d["text"] for d in st.session_state.documents)
    topics = extract_topic_candidates(all_text)
    if preferred_topics.strip():
        requested = [x.strip() for x in re.split(r"[,;\n]", preferred_topics) if x.strip()]
        topics = requested + [t for t in topics if t.lower() not in {x.lower() for x in requested}]
    if not topics:
        return []

    count = min(len(topics), max(2, int(hours * 2)))
    selected = topics[:count]
    total_minutes = max(30, int(hours * 60))
    base = total_minutes // len(selected)
    remainder = total_minutes % len(selected)
    plan = []
    start = datetime.strptime("09:00", "%H:%M")
    for index, topic in enumerate(selected):
        duration = base + (1 if index < remainder else 0)
        end = start + timedelta(minutes=duration)
        plan.append({
            "topic": topic,
            "duration": duration,
            "start": start.strftime("%I:%M %p"),
            "end": end.strftime("%I:%M %p"),
            "task": "Read the notes, write key points, and test yourself."
        })
        start = end + timedelta(minutes=5)
    return plan


def render_plan(plan):
    if not plan:
        st.info("Upload readable notes first. Then create your revision plan.")
        return
    for i, item in enumerate(plan, start=1):
        with st.container(border=True):
            c1, c2, c3 = st.columns([1, 4, 2])
            c1.markdown(f"### {i:02d}")
            c2.markdown(f"**{item['topic']}**")
            c2.caption(item["task"])
            c3.markdown(f"**{item['start']} – {item['end']}**")
            c3.caption(f"{item['duration']} minutes")
            key = f"done_{i}_{hashlib.md5(item['topic'].encode()).hexdigest()[:6]}"
            done = st.checkbox("Completed", key=key, value=item["topic"] in st.session_state.completed_topics)
            if done and item["topic"] not in st.session_state.completed_topics:
                st.session_state.completed_topics.append(item["topic"])
            elif not done and item["topic"] in st.session_state.completed_topics:
                st.session_state.completed_topics.remove(item["topic"])


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 📚 StudyMate")
    st.caption("Personal Study Planner & Note Retriever")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Upload Notes", "Ask Your Notes", "Revision Planner", "Session Memory"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.markdown("### Your study session")
    st.markdown(f"<p class='small-note'>Started: {st.session_state.session_started}</p>", unsafe_allow_html=True)
    st.markdown(f"**Files uploaded:** {len(st.session_state.documents)}")
    st.markdown(f"**Study goal:** {st.session_state.study_goal or 'Not set yet'}")
    if st.button("Clear current session", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
    st.markdown("---")
    st.caption("Made for focused learning.")


# ---------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------
if page == "Dashboard":
    st.markdown("""
    <div class="hero">
        <h1>Good evening! Welcome to StudyMate 👋</h1>
        <p>Keep your notes organised, understand important topics, and plan your revision in one place.</p>
    </div>
    """, unsafe_allow_html=True)

    a, b, c = st.columns(3)
    with a:
        st.markdown(f"""<div class="stat-card"><div class="stat-label">Uploaded note files</div>
        <div class="stat-value">{len(st.session_state.documents)}</div></div>""", unsafe_allow_html=True)
    with b:
        st.markdown(f"""<div class="stat-card"><div class="stat-label">Available note sections</div>
        <div class="stat-value">{len(st.session_state.chunks)}</div></div>""", unsafe_allow_html=True)
    with c:
        completed = len(st.session_state.completed_topics)
        total = len(st.session_state.revision_plan)
        st.markdown(f"""<div class="stat-card"><div class="stat-label">Topics completed</div>
        <div class="stat-value">{completed} / {total}</div></div>""", unsafe_allow_html=True)

    st.markdown("### Get started")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("#### 📂 Upload your notes")
            st.write("Add your class notes in PDF, DOCX or TXT format.")
            if st.button("Go to Upload Notes", use_container_width=True):
                st.session_state["nav_target"] = "Upload Notes"
                st.rerun()
    with right:
        with st.container(border=True):
            st.markdown("#### 🗓️ Plan your revision")
            st.write("Set a study goal and create a topic-wise schedule.")
            if st.button("Go to Revision Planner", use_container_width=True):
                st.session_state["nav_target"] = "Revision Planner"
                st.rerun()

    if st.session_state.documents:
        st.markdown("### Your uploaded materials")
        for doc in st.session_state.documents:
            with st.container(border=True):
                st.markdown(f"**📄 {doc['name']}**")
                st.caption(f"{doc['char_count']:,} characters extracted")
    else:
        st.info("No notes uploaded yet. Start by adding your class materials.")


# ---------------------------------------------------------
# UPLOAD NOTES
# ---------------------------------------------------------
elif page == "Upload Notes":
    st.markdown("## 📂 Upload Study Notes")
    st.write("Upload your class materials. StudyMate extracts the text and creates searchable sections.")
    files = st.file_uploader(
        "Choose your study files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX and TXT."
    )
    if st.button("Process uploaded notes", type="primary", use_container_width=True):
        if not files:
            st.warning("Please choose at least one file.")
        else:
            with st.spinner("Reading notes and preparing searchable sections..."):
                added = add_uploaded_files(files)
            if added:
                st.success(f"Successfully processed {added} file(s).")
            else:
                st.info("No new readable files were added.")

    st.markdown("### Uploaded files")
    if st.session_state.documents:
        for doc in st.session_state.documents:
            with st.container(border=True):
                st.markdown(f"**📄 {doc['name']}**")
                st.caption(f"{doc['char_count']:,} characters · Text extracted successfully")
    else:
        st.info("Your uploaded files will appear here after processing.")

    st.caption("Note: scanned PDFs that contain only images may need OCR before their text can be retrieved.")


# ---------------------------------------------------------
# ASK YOUR NOTES
# ---------------------------------------------------------
elif page == "Ask Your Notes":
    st.markdown("## 💬 Ask Your Notes")
    st.write("Ask a question about your uploaded materials. Answers are based on relevant retrieved note sections.")
    if not st.session_state.chunks:
        st.warning("Upload and process your notes before asking questions.")
    else:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    st.caption("Sources: " + ", ".join(message["sources"]))

        question = st.chat_input("Example: Explain the main topics in Unit 2...")
        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching your notes..."):
                    retrieved = retrieve_relevant_chunks(question)
                    st.session_state.last_retrieved = retrieved
                    answer = build_grounded_answer(question, retrieved)
                    st.markdown(answer)
                    sources = list(dict.fromkeys(x["source"] for x in retrieved))
                    if sources:
                        st.caption("Sources: " + ", ".join(sources))
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources if retrieved else []
            })

        if st.button("Clear chat history"):
            st.session_state.chat_history = []
            st.rerun()


# ---------------------------------------------------------
# REVISION PLANNER
# ---------------------------------------------------------
elif page == "Revision Planner":
    st.markdown("## 🗓️ Personal Revision Planner")
    st.write("Create a revision schedule using topics found in your uploaded notes.")
    if not st.session_state.chunks:
        st.warning("Please upload your notes first. The planner uses your uploaded materials to identify topics.")
    with st.form("planner_form"):
        subject = st.text_input("Subject name", value=st.session_state.subject, placeholder="Example: Database Management Systems")
        goal = st.text_area(
            "What do you want to achieve in this session?",
            value=st.session_state.study_goal,
            placeholder="Example: Revise Unit 1 and understand important definitions."
        )
        hours = st.number_input("Available study time (hours)", min_value=0.5, max_value=12.0, value=float(st.session_state.study_hours), step=0.5)
        preferred = st.text_area(
            "Topics to prioritise (optional)",
            placeholder="Enter topics separated by commas."
        )
        submitted = st.form_submit_button("Create my revision plan", use_container_width=True)

    if submitted:
        st.session_state.subject = subject
        st.session_state.study_goal = goal
        st.session_state.study_hours = hours
        plan = create_revision_plan(goal, subject, hours, preferred)
        if plan:
            st.session_state.revision_plan = plan
            st.session_state.completed_topics = []
            st.success("Your revision plan is ready.")
        else:
            st.warning("I couldn't identify topics from your notes. Please check the uploaded file or enter topic names in the priority box.")

    if st.session_state.revision_plan:
        st.markdown("### Your study schedule")
        st.markdown(f"**Subject:** {st.session_state.subject or 'Not specified'}")
        st.markdown(f"**Goal:** {st.session_state.study_goal or 'Not specified'}")
        render_plan(st.session_state.revision_plan)
        total = len(st.session_state.revision_plan)
        completed = len(st.session_state.completed_topics)
        progress = completed / total if total else 0
        st.markdown("### Session progress")
        st.progress(progress)
        st.write(f"{completed} of {total} topics completed ({int(progress * 100)}%).")
        if st.button("Download revision plan"):
            content = [
                "STUDYMATE - REVISION PLAN",
                f"Subject: {st.session_state.subject}",
                f"Goal: {st.session_state.study_goal}",
                ""
            ]
            for i, item in enumerate(st.session_state.revision_plan, 1):
                content.append(f"{i}. {item['topic']} | {item['start']} - {item['end']} | {item['duration']} minutes")
            st.download_button(
                "Save plan as TXT",
                data="\n".join(content),
                file_name="my_revision_plan.txt",
                mime="text/plain"
            )


# ---------------------------------------------------------
# SESSION MEMORY
# ---------------------------------------------------------
elif page == "Session Memory":
    st.markdown("## 🧠 Session Memory")
    st.write("This page keeps track of your current study session, goals, questions and revision progress.")
    with st.container(border=True):
        st.markdown("### Current study goal")
        st.write(st.session_state.study_goal or "No study goal saved yet.")
        st.markdown("### Subject")
        st.write(st.session_state.subject or "Not specified")
        st.markdown("### Available study time")
        st.write(f"{st.session_state.study_hours} hours")
    with st.container(border=True):
        st.markdown("### Session activity")
        st.write(f"Uploaded files: {len(st.session_state.documents)}")
        st.write(f"Questions asked: {sum(1 for m in st.session_state.chat_history if m['role'] == 'user')}")
        st.write(f"Revision topics: {len(st.session_state.revision_plan)}")
        st.write(f"Completed topics: {len(st.session_state.completed_topics)}")
    if st.session_state.chat_history:
        st.markdown("### Recent conversation")
        for msg in st.session_state.chat_history[-6:]:
            label = "You" if msg["role"] == "user" else "StudyMate"
            with st.container(border=True):
                st.markdown(f"**{label}**")
                st.write(msg["content"][:700] + ("..." if len(msg["content"]) > 700 else ""))


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#aeb6d1;font-size:12px;'>"
    "StudyMate · Personal Study Planner & Note Retriever · Built with Python and Streamlit"
    "</p>",
    unsafe_allow_html=True
)
