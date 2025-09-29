# PhysiXplore AI

## 1. Project Title & Overview  

**PhysiXplore AI** is an interactive, AI-powered learning companion for Class 8–12 Physics students. It combines diagnostic and final quizzes, personalized learning paths, chat-based Q&A, curated resources (NCERT/CBSE links, formulas, Wikipedia summaries, videos), and emotional-intelligence support (motivational prompts, stories, empathy) into one unified Streamlit application powered by LangChain.

## 2. Problem Statement

Traditional e-learning platforms often provide static content that doesn’t adapt to a student’s individual strengths and weaknesses. Students may struggle to know which topics to focus on, how to reinforce key concepts, or how to stay motivated. **PhysiXplore AI** addresses this by:  
- **Diagnosing** each learner’s baseline (50 MCQ diagnostic quiz)  
- **Generating** a tailored learning path from weakest to strongest topics  
- **Engaging** learners through an LLM-backed chat interface that can fetch NCERT textbook passages, Wikipedia summaries, curated formulas, and video lessons  
- **Supporting** emotional and motivational needs via dedicated “Motivation,” “Story,” and “Empathy” tools  

## 3. LangChain Justification  

LangChain provides:  
- **Modular tool orchestration** (NCERT RAG, Wikipedia, motivational/story prompts)  
- **Conversational memory** (keeps context across chat turns)  
- **Seamless LLM integration** for dynamic content generation (quizzes, explanations, formulas)  
- **Retrieval-Augmented Generation (RAG)** for precise textbook lookups  

These capabilities make LangChain an ideal framework to stitch together static resources, custom prompts, and LLM outputs into a cohesive, interactive learning experience.

## 4. Installation Instructions  

1. **Clone the repo**  
   ```bash
   git clone https://github.com/your-org/PhysiXplore-AI.git
   cd PhysiXplore-AI

2. **Create & activate a virtual environment**

python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows

3. **Install dependencies**

pip install -r requirements.txt

4. **Configure environment variables in a .env file at project root:**

OPENAI_API_KEY=your_openai_api_key
YOUTUBE_API_KEY=your_youtube_api_key

5. **How to Run the Project?**

streamlit run streamlit_app.py
– Open the URL printed in your console (typically http://localhost:8501) in your browser.

6. **How to Use the Agent?**

Login/Signup with a simple username/password.

Select your class (8th–12th) on first launch.

Take the diagnostic quiz (50 MCQs) to establish your baseline.

Explore the tabs:

Learning Path: view your topic-order from weakest→strongest

Resources: NCERT/CBSE textbook links

Chat: free-form physics Q&A with follow-up buttons:

💖 Motivation

📘 Academic

🪄 Story

📖 Wiki (links to relevant Wikipedia pages)

🧮 Formulas

🎥 Videos (top 5 YouTube videos)

❓ Final Quiz (interactive 5 MCQs)

Progress: view your diagnostic and final-quiz scores over time

7. **Data Sources**

NCERT PDFs stored under data/textbooks/ – retrieved via FAISS-powered RAG

Wikipedia (mobile-sections API) for summaries & images

YouTube Data API v3 for top videos

Student progress CSV (data/student_progress.csv) for loading/storing quiz history

8. **Limitations & Future Work**

Quiz quality depends on LLM prompt consistency; occasional formatting glitches may occur.

Network latency when fetching large Wikipedia sections or video metadata.

No offline mode; requires internet & valid API keys.

Future enhancements could include:

Rich media explanations (diagrams, interactive simulations)

Adaptive spaced-repetition scheduling

Peer collaboration / discussion forums

Deeper analytics on concept-mastery over time

Additional subjects beyond Physics

Developed with LangChain, Streamlit, OpenAI APIs, FAISS, and the YouTube Data API