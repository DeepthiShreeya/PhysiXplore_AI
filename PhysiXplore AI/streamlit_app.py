'''
streamlit_app.py

Main Streamlit application for PhysiXplore AI.
Provides UI for:
  • User authentication (login/signup)
  • Diagnostic quiz generation and scoring
  • Learning path suggestion
  • Resources tab (NCERT/CBSE links)
  • Interactive chat with LLM and follow-up tools (motivation, academic, story, wiki, formulas, videos, quizzes)
  • Progress dashboard (quiz scores, student data)
'''

import os                      # access environment variables and file paths
import re                      # regex parsing for HTML and quiz splitting
import json                    # JSON read/write for user persistence
import hashlib                 # password hashing for user accounts
import tempfile                # temporary files for TTS fallbacks
import urllib.parse            # URL encoding for Wikipedia links
from io import BytesIO         # buffer for in-memory TTS audio

import streamlit as st         # Streamlit UI framework
import requests                # HTTP requests to Wikipedia and APIs
from dotenv import load_dotenv # load API keys from .env file
from gtts import gTTS          # Google Text-to-Speech interface
import pyttsx3                 # offline TTS fallback

# LangChain LLM and tools
from langchain_community.chat_models import ChatOpenAI
from langchain.schema import HumanMessage
from langchain.memory import ConversationBufferMemory
from langchain.agents import Tool, initialize_agent
from langchain.agents.agent_types import AgentType

# YouTube search client
from googleapiclient.discovery import build

# Custom prompt tools and RAG retriever
from agents.tools import (
    load_student_data,          # tool to load and summarize student score CSV
    academic_prompt_tool,       # curriculum-focused explanation tool
    motivational_prompt_tool,   # encouragement and emotional support
    story_based_teaching_tool,  # analogy/story-based teaching
    empathy_prompt_tool,        # empathetic responses
)
from rag_retriever import query_ncert_rag  # retrieves from NCERT PDFs via RAG
from streamlit.runtime.scriptrunner.script_runner import RerunException  # control flow for reset

# ─── SYLLABUS & VIDEOS ───────────────────────────────────────────────────────────
# Predefined topics for classes 8–12 (NCERT syllabus)
CLASSTOPICS = {
    "8th":  ["Motion", "Force", "Gravitation", "Sound"],
    "9th":  ["Motion", "Gravitation", "Work", "Energy"],
    "10th": ["Light", "Electricity", "Magnetism", "Heat"],
    "11th": ["Kinematics", "Mechanics", "Thermodynamics", "Waves"],
    "12th": ["Electrodynamics", "Optics", "Modern Physics", "Nuclear"]
}

# Fallback curated video URLs for a few topics
TOPIC_VIDEOS = {
    "Motion": [
        "https://www.youtube.com/watch?v=1--mbK2z0Mo",
        "https://www.youtube.com/watch?v=ZwnIcoWYSFc"
    ],
    "Gravitation": [
        "https://www.youtube.com/watch?v=rv2bI7xMj5Y",
        "https://www.youtube.com/watch?v=G6eZI7U0rV4"
    ],
}

# Keywords to filter genuine physics topics
PHYSICS_KEYWORDS = {
    "motion","force","gravitation","gravity","sound","work","energy",
    "light","electricity","magnetism","heat","kinematics","mechanics",
    "thermodynamics","waves","electrodynamics","optics","quantum",
    "modern physics","nuclear"
}

# ─── WIKI RENDER HELPER ──────────────────────────────────────────────────────────
# Fetches interleaved text+images from Wikipedia mobile API by section

def fetch_and_render_wiki(topic: str):
    """
    Given a physics topic, load its Wikipedia page via the mobile REST API,
    and render text and images in the same order as they appear.
    """
    sess = requests.Session()
    sess.headers.update({"User-Agent": "PhysiXploreAI/1.0"})

    # 1) Normalize title & follow redirects
    norm = sess.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "titles": topic, "redirects": 1, "format": "json"},
    ).json()
    pages = norm.get("query", {}).get("pages", {})
    page = next((p for p in pages.values() if "missing" not in p), None)
    if not page:
        st.error(f"No Wikipedia page found for '{topic}'")
        return

    # Actual page title after redirects
    real_title = page["title"]
    encoded = urllib.parse.quote(real_title, safe="")

    # 2) Fetch mobile-sections JSON
    resp = sess.get(f"https://en.wikipedia.org/api/rest_v1/page/mobile-sections/{encoded}")
    if resp.status_code != 200:
        st.error(f"Failed to load Wikipedia page for '{topic}'")
        return

    data = resp.json()
    lead = data.get("lead", {})

    # 3) Display lead summary or first paragraph
    summary = lead.get("description", "") or lead.get("sections", [{}])[0].get("text", "")
    if summary:
        st.markdown(summary, unsafe_allow_html=True)

    # 4) Lead image + caption
    img = lead.get("image", {})
    if img.get("url"):
        st.image(img["url"], use_container_width=True)
        if img.get("caption"):
            st.caption(img["caption"])

    # 5) Iterate through all sections (lead+remaining)
    sections = lead.get("sections", []) + data.get("remaining", {}).get("sections", [])
    for sec in sections:
        html = sec.get("text", "")
        # split figure tags from text
        parts = re.split(r'(<figure.*?</figure>)', html, flags=re.DOTALL)
        for part in parts:
            part = part.strip()
            if not part:
                continue

            if part.lower().startswith("<figure"):
                # corrected here: escaped the single-quote inside the class
                img_m = re.search(r'<img[^>]+src="([^\'"]+)"', part)
                if img_m:
                    image_url = img_m.group(1)
                    st.image(image_url, use_container_width=True)

                    cap_m = re.search(r'<figcaption.*?>(.*?)</figcaption>', part, flags=re.DOTALL)
                    if cap_m:
                        caption = re.sub(r'<.*?>', '', cap_m.group(1)).strip()
                        if caption:
                            st.caption(caption)
                else:
                    # otherwise render the leftover text
                    st.markdown(part, unsafe_allow_html=True)

    st.markdown("---")


# ─── ENV & PERSISTENCE ───────────────────────────────────────────────────────────
# Load API keys and user data files
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("🔑 Please set OPENAI_API_KEY in your .env file.")
    st.stop()

USERS_FILE    = "users.json"      # stores {username: password_hash}
USERDATA_FILE = "user_data.json"   # stores per-user quiz progress, settings

def load_json(p):   return json.load(open(p)) if os.path.exists(p) else {}
def save_json(p,d): json.dump(d, open(p,"w"), indent=2)

def hash_pw(x):     return hashlib.sha256(x.encode()).hexdigest()

# load account and user data
users    = load_json(USERS_FILE)
all_data = load_json(USERDATA_FILE)

# YouTube Data API key for video search
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
if not YOUTUBE_API_KEY:
    st.error("🔑 Please set YOUTUBE_API_KEY in your .env file.")
    st.stop()

# ─── LOGIN / SIGNUP ─────────────────────────────────────────────────────────────
# If not logged in, show login/signup form and manage session state
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("🔐 PhysiXplore AI Login/Signup")
    act = st.radio("Action", ["Login","Signup"])
    un  = st.text_input("Username")
    pw  = st.text_input("Password", type="password")
    if act == "Signup":
        cp = st.text_input("Confirm Password", type="password")
        if st.button("Create Account"):
            # validate fields
            if not un or not pw:
                st.error("All fields required")
            elif un in users:
                st.error("Username already taken")
            elif pw != cp:
                st.error("Passwords must match")
            else:
                users[un] = hash_pw(pw)
                save_json(USERS_FILE, users)
                st.success("Account created! Please log in.")
    else:
        if st.button("Login"):
            if un in users and users[un] == hash_pw(pw):
                st.session_state.logged_in = True
                st.session_state.username  = un
                # rerun to load main app
                raise RerunException(rerun_data={})
            else:
                st.error("Invalid credentials")
    # stop further execution until login
    st.stop()

# ─── LOAD USER DATA ──────────────────────────────────────────────────────────────
# On successful login, pull user_data into session state
username  = st.session_state.username
user_data = all_data.get(username, {})
for k in [
    "class_level","diag_done","diag_questions","diag_score",
    "learning_path","strengths","weaknesses","quiz_scores","quiz_user"
]:
    if k in user_data:
        st.session_state[k] = user_data[k]

# ─── SIDEBAR ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="PhysiXplore AI", layout="wide")
st.sidebar.title("🔭 PhysiXplore AI")
st.sidebar.markdown(f"**User:** {username}")
if st.sidebar.button("Logout"):
    # clear all session state and rerun to login screen
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    raise RerunException(rerun_data={})

# default initial session_state keys for main workflow
defaults = {
    "class_level":    None,
    "diag_done":      False,
    "diag_questions": None,
    "diag_score":     None,
    "learning_path":  [],
    "strengths":      [],
    "weaknesses":     [],
    "quiz_scores":    [],
    "quiz_user":      {},
    "quiz":           None,
    "quiz_result":    None,
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)

# ─── TTS HELPER ─────────────────────────────────────────────────────────────────
def play_tts(txt: str):
    """
    Try Google TTS, fallback to pyttsx3 if offline. Then display audio player.
    """
    buf = BytesIO()
    try:
        gTTS(txt, lang="en").write_to_fp(buf)
        buf.seek(0)
        st.audio(buf.read(), format="audio/mp3")
    except:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        engine = pyttsx3.init()
        engine.save_to_file(txt, tmp.name)
        engine.runAndWait()
        st.audio(open(tmp.name,"rb").read(), format="audio/wav")
        
# ─── AGENT SETUP ────────────────────────────────────────────────────────────────
llm = ChatOpenAI(temperature=0.5, openai_api_key=OPENAI_API_KEY)
memory = ConversationBufferMemory(memory_key="chat_history")
tools  = [Tool("NCERT RAG", query_ncert_rag, "Retrieve answers from NCERT PDFs")]
agent  = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    memory=memory,
    verbose=False,
)

# ─── STEP 1: SELECT CLASS ───────────────────────────────────────────────────────
if st.session_state.class_level is None:
    st.sidebar.header("Setup")
    cl = st.sidebar.selectbox("Select Class:", list(CLASSTOPICS.keys()))
    if st.sidebar.button("Confirm"):
        st.session_state.class_level = cl
        user_data["class_level"]    = cl
        all_data[username]          = user_data
        save_json(USERDATA_FILE, all_data)
        raise RerunException(rerun_data={})
    st.stop()



# ─── STEP 2: DIAGNOSTIC QUIZ ────────────────────────────────────────────────────

# 3. Diagnostic Quiz: dynamically generates 50 MCQs, captures user answers, computes strengths/weaknesses,
#    saves learning path. Interactive quizzes implemented via st.form and session state.

if not st.session_state.diag_done:
    st.title("📝 Diagnostic Quiz")
    st.write(f"50 MCQs on Class {st.session_state.class_level} Physics")

    if st.session_state.diag_questions is None:
        st.session_state.diag_questions = []

    # generate in batches of 5
    if len(st.session_state.diag_questions) < 50:
        with st.spinner("Generating diagnostic questions…"):
            topics = CLASSTOPICS[st.session_state.class_level]
            for _ in range(10):
                if len(st.session_state.diag_questions) >= 50: break
                prompt = (
                    "Generate 5 MCQ physics questions on these topics:\n"
                    f"{', '.join(topics)}\n"
                    "Format:\nQ<n>: <question>\n"
                    "A. …\nB. …\nC. …\nD. …\n"
                    "Answer: <A–D>\nTopic: <topic>\n\n"
                    f"Start at Q{len(st.session_state.diag_questions)+1}."
                )
                resp = llm([HumanMessage(content=prompt)])
                raw  = resp.content or ""
                parts = re.split(r"(?=Q\d+:)", raw)
                for part in parts:
                    lines = [l for l in part.splitlines() if l.strip()]
                    if not lines or not lines[0].startswith("Q"): continue
                    qtext = lines[0].split(":",1)[1].strip()
                    opts  = [l for l in lines[1:] if re.match(r"^[A-D]\.", l)]
                    ans_m = re.search(r"Answer:\s*([A-D])", part)
                    tp_m  = re.search(r"Topic:\s*(.+)", part)
                    if opts and ans_m and tp_m:
                        st.session_state.diag_questions.append({
                            "q": qtext,
                            "opts": opts,
                            "ans":  ans_m.group(1),
                            "topic": tp_m.group(1).strip()
                        })
        # fallback placeholders
        if len(st.session_state.diag_questions) < 50:
            for i in range(len(st.session_state.diag_questions), 50):
                st.session_state.diag_questions.append({
                    "q": f"Placeholder Q{i+1}",
                    "opts": ["A. Yes","B. No","C. Maybe","D. Unsure"],
                    "ans": "A",
                    "topic": "Fallback"
                })
        st.success(f"Prepared {len(st.session_state.diag_questions)} questions")

    # render formbuild
    with st.form("diag_form"):
        for i, qt in enumerate(st.session_state.diag_questions):
            st.write(f"**Q{i+1}.** {qt['q']}")
            choice = st.radio("", qt["opts"], key=f"diag_{i}")
            st.session_state.quiz_user[i] = choice[0]
        sub = st.form_submit_button("Submit Diagnostic")

    if sub:
        stats = {}; score=0
        for i, qt in enumerate(st.session_state.diag_questions):
            t=qt["topic"]; rec=stats.setdefault(t,{"c":0,"t":0})
            rec["t"]+=1
            if st.session_state.quiz_user[i]==qt["ans"]:
                rec["c"]+=1; score+=1

        st.session_state.diag_done     = True
        st.session_state.diag_score    = score
        sorted_t = sorted(stats, key=lambda t: stats[t]["c"]/stats[t]["t"])
        st.session_state.learning_path = sorted_t
        st.session_state.strengths     = [t for t in stats if stats[t]["c"]/stats[t]["t"]>0.8]
        st.session_state.weaknesses    = [t for t in stats if stats[t]["c"]/stats[t]["t"]<=0.8]

        user_data.update({
            "diag_done":      True,
            "diag_questions": st.session_state.diag_questions,
            "diag_score":     score,
            "learning_path":  sorted_t,
            "strengths":      st.session_state.strengths,
            "weaknesses":     st.session_state.weaknesses
        })
        all_data[username] = user_data; save_json(USERDATA_FILE, all_data)
        raise RerunException(rerun_data={})

    st.stop()

# ─── MAIN TABS ──────────────────────────────────────────────────────────────────
tabs = st.tabs(["Learning Path","Resources","Chat","Progress"])

# ─── Learning Path ──────────────────────────────────────────────────────────────

# 4. Learning Path Tab: displays ordered topics for the student
    
with tabs[0]:
    st.title("🎯 Learning Path")
    sc = st.session_state.diag_score or 0
    st.write(f"Diagnostic Score: {sc}/50")
    path = st.session_state.learning_path or CLASSTOPICS[st.session_state.class_level]
    for t in path:
        st.markdown(f"- **{t}**")

# ─── Resources ─────────────────────────────────────────────────────────────────

# 5. Resources Tab: links to NCERT/CBSE materials

with tabs[1]:
    st.title("📚 Resources")
    st.markdown("- [NCERT Physics (8–12)](https://ncert.nic.in/textbook.php)")
    st.markdown("- [CBSE Physics](https://cbseacademic.nic.in/)")

# ─── Chat ───────────────────────────────────────────────────────────────────────

# 6. Chat Tab: interactive LLM chat with follow‐ups (Motivation, Academic, Story, Wiki, Formulas, Videos, Final Quiz)

with tabs[2]:
    st.title("🎓 Chat")
    query = st.text_input("Ask me anything about physics…")
    if query:
        answer = agent.run(query)
        st.write(answer)
        play_tts(answer)

        c1,c2,c3,c4,c5,c6,c7 = st.columns(7)
        if c1.button("💖 Motivation"):
            t = motivational_prompt_tool(query); st.info(t); play_tts(t)
        if c2.button("📘 Academic"):
            t = academic_prompt_tool(query);   st.info(t); play_tts(t)
        if c3.button("🪄 Story"):
            t = story_based_teaching_tool(query);st.info(t); play_tts(t)

        ext  = ("Extract physics concepts only as comma-separated list, ignore generic terms like relationship, similarities, differences.\n\n" + query)
        raw  = llm([HumanMessage(content=ext)]).content or ""
        tops = [t.strip().capitalize() for t in raw.split(",") if t.strip()]
        topics = [t for t in tops if any(kw in t.lower() for kw in PHYSICS_KEYWORDS)]

        if c4.button("📖 Wiki"):
            st.markdown("### Wikipedia Links")
            for t in topics:
                url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(t.replace(' ','_'))}"
                st.markdown(f"- [{t}]({url})")

        if c5.button("🧮 Formulas"):
            prompt = f"List key formulas related to {','.join(topics) or query}"
            ftxt   = llm([HumanMessage(content=prompt)]).content or ""
            st.info(ftxt); play_tts(ftxt)

        if c6.button("🎥 Videos"):
        # build the YouTube client
            youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
            for topic in topics:
                st.markdown(f"**Top 5 YouTube videos for {topic}:**")
                # search for the topic + “physics” to bias toward physics content
                req = (
                    youtube.search()
                           .list(
                                  part="snippet",
                                  q=f"{topic} physics",
                                  type="video",
                                  order="viewCount",
                                  maxResults=5,
                                )
                  )
                res = req.execute()
                for item in res.get("items", []):
                    vid_id = item["id"]["videoId"]
                    title  = item["snippet"]["title"]
                    url    = f"https://www.youtube.com/watch?v={vid_id}"
                    # show as clickable link and embedded player
                    st.markdown(f"- [{title}]({url})")
                    st.video(url)

          # ❓ Quiz: generate and store
        if c7.button("❓ Quiz"):
            # Only generate once per click
            if not st.session_state.quiz:
                raw = llm.predict(
                    f"Generate 5 multiple-choice questions (A–D) on {query}, "
                    "format each block as:\n"
                    "Q1: question text\n"
                    "A. option\n"
                    "B. option\n"
                    "C. option\n"
                    "D. option\n"
                    "Answer: X\n\n"
                )
                quiz = []
                # Split out each block by blank line or Q#
                for block in re.split(r"\n\n+", raw.strip()):
                    lines = [l.strip() for l in block.splitlines() if l.strip()]
                    if not lines or not re.match(r"^Q\d+[\.:]", lines[0]):
                        continue
                    qtxt = re.sub(r"^Q\d+[\.:]\s*", "", lines[0])
                    opts = [l for l in lines[1:] if re.match(r"^[A-D]\.", l)]
                    m = re.search(r"Answer[:\s]*([A-D])", block)
                    if opts and m:
                        quiz.append({"q": qtxt, "opts": opts, "ans": m.group(1)})
                st.session_state.quiz = quiz
                st.session_state.quiz_user = {}
                st.session_state.quiz_result = None

        # Render interactive quiz
        if st.session_state.quiz:
            with st.form("quiz_form"):
                st.markdown("### ❓ Take the Quiz")
                for idx, item in enumerate(st.session_state.quiz):
                    st.write(f"**Q{idx+1}. {item['q']}**")
                    choice = st.radio(
                        "",
                        options=item["opts"],
                        key=f"quiz_{idx}"
                    )
                    st.session_state.quiz_user[idx] = choice[0]

                submitted = st.form_submit_button("Submit Answers")
                if submitted:
                    results = []
                    score = 0
                    for idx, item in enumerate(st.session_state.quiz):
                        user_ans = st.session_state.quiz_user.get(idx)
                        correct  = item["ans"]
                        if user_ans == correct:
                            results.append((idx+1, True, correct))
                            score += 1
                        else:
                            results.append((idx+1, False, correct))
                    st.session_state.quiz_scores.append(score)
                    st.session_state.quiz_result = (results, score)

        # Display quiz results
        if st.session_state.quiz_result:
            results, scr = st.session_state.quiz_result
            st.markdown("### Quiz Results")
            for qnum, ok, corr in results:
                if ok:
                    st.success(f"Q{qnum}: Correct")
                else:
                    st.error(f"Q{qnum}: Wrong — correct: {corr}")
            st.info(f"**Score this round: {scr} / {len(st.session_state.quiz)}**")


# ─── Progress ───────────────────────────────────────────────────────────────────

# 7. Progress Tab: shows diagnostic and final quiz scores, topic‐wise performance

with tabs[3]:
    st.title("📈 Progress")
    st.write(f"Diagnostic: {st.session_state.diag_score}/50")
    st.markdown("**Final Quiz Scores**")
    for idx, s in enumerate(st.session_state.quiz_scores, start=1):
        st.write(f"Attempt {idx}: {s} / 5")
    st.text(load_student_data(username))
