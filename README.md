# Multi-PDF Study & Exam Prep Assistant 🎓

A production-clean, modular Retrieval-Augmented Generation (RAG) web application built with **Python**, **Streamlit**, **LangChain** (modern modular packages), **ChromaDB**, and **PyPDF**.

---

## 🌟 Key Features

1. **Multi-PDF Parsing & Chunking with Strict Metadata:**
   - Extracts text page-by-page (1-indexed) using `pypdf`.
   - Skips empty or corrupted pages gracefully.
   - Splits text into manageable 800-character chunks with 150-character overlap while preserving `{source, page}` metadata.
   - Stores dense vectors in persistent ChromaDB using Google's `models/text-embedding-004`.

2. **Tab 1: Ask & Cite (Study Chat):**
   - Grounded Q&A powered by Google's `gemini-2.5-flash`.
   - Strict anti-hallucination prompting: answers *only* from indexed materials.
   - Inline citation tags for every factual claim: e.g. `(Unit1_Notes.pdf, p. 4)`.
   - Fallback protection: responds *"This topic is not mentioned in your uploaded documents."* if context is absent.
   - Interactive expander revealing exact source filenames, page badges, and verbatim text excerpts.

3. **Tab 2: Practice Quiz (Structured MCQ Generator):**
   - Generates challenging, exam-style practice questions targeting a **Specific Uploaded File** or a **Custom Topic**.
   - Configurable question counts (5 or 10 questions).
   - Strict Pydantic schema (`with_structured_output`) ensuring 4 options (A, B, C, D), correct answer letter, detailed reasoning, and exact page citations.
   - Persistent selections during UI reruns.
   - Instant grading with percentage score calculation, correct/incorrect badges, explanations, and exact citations.

---

## 📁 Project Structure

```text
study-prep-rag/
├── app.py                 # Streamlit frontend (sidebar uploader, Q&A chat, practice quiz)
├── ingest.py              # PDF extraction, metadata tagging, chunking, and ChromaDB indexing
├── rag_engine.py          # Similarity search, citation prompting, and structured MCQ generation
├── requirements.txt       # Modern modular dependencies
├── .env.example           # Environment template for GOOGLE_API_KEY
└── README.md              # Documentation and guide
```

---

## 🚀 Getting Started

### 1. Clone or Navigate to the Directory
```bash
cd study-prep-rag
```

### 2. Set Up a Virtual Environment (Recommended)
```bash
python -m venv venv

# On Windows:
.\venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Your API Key
Copy `.env.example` to `.env` and insert your Google AI Studio API key:
```bash
copy .env.example .env
```
Inside `.env`:
```ini
GOOGLE_API_KEY=your_actual_google_api_key_here
```
*(Alternatively, you can enter your API key directly in the Streamlit sidebar at runtime).*

### 5. Launch the Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Workflow Walkthrough

1. **Upload Documents:** Use the sidebar file uploader to choose one or more course PDFs (lecture slides, notes, textbook chapters).
2. **Process & Index:** Click **"🚀 Process & Index"**. The system parses each page, chunks the text, computes embeddings, and stores them in `./chroma_db`.
3. **Ask Questions:** In the **"Ask & Cite"** tab, ask any specific question. The assistant answers with inline citations and allows you to inspect raw source snippets.
4. **Test Yourself:** Switch to the **"Practice Quiz"** tab, pick a document or topic, choose 5 or 10 questions, click **"✨ Generate Practice Quiz"**, answer the questions, and click **"🎯 Submit & Grade Quiz"** to see your score, feedback, and page citations.
