"""
rag_engine.py - Similarity search, citation prompting, and structured MCQ generation.
Multi-PDF Study & Exam Prep Assistant.
"""

import os
import logging
from typing import List, Dict, Any, Literal
from pydantic import BaseModel, Field

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

from ingest import get_embeddings, COLLECTION_NAME

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# Pydantic Schemas for Structured MCQ Output
# ---------------------------------------------------------
class MCQQuestion(BaseModel):
    question: str = Field(
        ...,
        description="The clear, rigorous multiple choice exam question based strictly on the text.",
    )
    options: Dict[str, str] = Field(
        ...,
        description="Dictionary mapping exactly keys 'A', 'B', 'C', and 'D' to their option texts.",
    )
    correct_answer: Literal["A", "B", "C", "D"] = Field(
        ...,
        description="The single correct option letter: 'A', 'B', 'C', or 'D'.",
    )
    explanation: str = Field(
        ...,
        description="A detailed explanation explaining why the correct choice is right and grounded in the source text.",
    )
    citation: str = Field(
        ...,
        description="Exact source citation referencing the document and page, e.g. 'Unit1_Notes.pdf, p. 4'.",
    )


class Quiz(BaseModel):
    questions: List[MCQQuestion] = Field(
        ...,
        description="List of generated multiple-choice practice exam questions.",
    )


# ---------------------------------------------------------
# LLM & Vector Store Helper Functions
# ---------------------------------------------------------
CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
]


def get_llm(api_key: str = None, model: str = None) -> ChatGoogleGenerativeAI:
    """
    Initializes ChatGoogleGenerativeAI with candidate models and temperature 0.2.
    """
    key = api_key or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise ValueError(
            "GOOGLE_API_KEY is not set. Please provide it in your .env or sidebar."
        )
    chosen_model = model or os.getenv("GEMINI_MODEL", CANDIDATE_MODELS[0])
    return ChatGoogleGenerativeAI(
        model=chosen_model,
        temperature=0.2,
        google_api_key=key,
    )


def get_vector_store(
    persist_directory: str = "./chroma_db", api_key: str = None
) -> Chroma:
    """
    Connects to the persistent ChromaDB collection.
    """
    embeddings = get_embeddings(api_key=api_key)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )


# ---------------------------------------------------------
# Core Q&A with Strict Page-Level Citations
# ---------------------------------------------------------
def _format_content_to_str(content: Any) -> str:
    """Safely extracts clean string text from various LLM response formats."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
            elif hasattr(item, "text"):
                parts.append(str(item.text))
            else:
                parts.append(str(item))
        if parts:
            return "\n".join(parts)
    return str(content)


def ask_with_citations(
    question: str,
    k: int = 5,
    persist_directory: str = "./chroma_db",
    api_key: str = None,
) -> Dict[str, Any]:
    """
    Performs cosine similarity search for the top k relevant chunks,
    formats each chunk with a '[Source: <filename>, Page: <page>]' header,
    enforces a strict anti-hallucination prompt, and returns grounded answers
    along with metadata sources.

    Returns:
        {
            "answer": str,
            "sources": [
                {"file": str, "page": int, "snippet": str}
            ]
        }
    """
    if not question or not question.strip():
        return {
            "answer": "Please ask a specific question based on your study materials.",
            "sources": [],
        }

    try:
        vectorstore = get_vector_store(persist_directory=persist_directory, api_key=api_key)
    except Exception as e:
        logger.error(f"Error accessing vector store: {e}")
        return {
            "answer": f"Unable to access the study database. Please ensure your PDFs are indexed. ({e})",
            "sources": [],
        }

    # Similarity search
    try:
        docs = vectorstore.similarity_search(question, k=k)
    except Exception as search_err:
        logger.error(f"Error during similarity search: {search_err}")
        docs = []

    if not docs:
        return {
            "answer": "This topic is not mentioned in your uploaded documents.",
            "sources": [],
        }

    # Format chunks with exact source & page headers
    formatted_chunks = []
    sources = []

    for d in docs:
        filename = d.metadata.get("source", "Unknown_Document.pdf")
        page_num = d.metadata.get("page", 1)
        content = d.page_content.strip()

        header = f"[Source: {filename}, Page: {page_num}]"
        formatted_chunks.append(f"{header}\n{content}")

        snippet = content[:280] + ("..." if len(content) > 280 else "")
        sources.append({
            "file": filename,
            "page": page_num,
            "snippet": snippet,
        })

    context_str = "\n\n---\n\n".join(formatted_chunks)

    system_prompt = (
        "You are an expert, rigorous academic tutor and study assistant. "
        "Answer the student's question strictly and exclusively using the provided source context chunks below.\n\n"
        "STRICT ANTI-HALLUCINATION & CITATION RULES:\n"
        "1. Base your answer ONLY on the explicit facts present in the context. "
        "Do NOT invent, extrapolate, or bring in external knowledge.\n"
        "2. Provide inline citations in the exact format: `(filename, p. X)` immediately following "
        "every factual claim or explanation derived from a source. "
        "Example: 'The Krebs cycle takes place inside the mitochondrial matrix (BioNotes.pdf, p. 14).'\n"
        "3. If the context does NOT contain sufficient information to answer the question, or if the "
        "topic is missing from the provided materials, respond EXACTLY with:\n"
        "\"This topic is not mentioned in your uploaded documents.\"\n"
        "4. Format your response cleanly using GitHub-flavored markdown with bullet points and bold text where helpful for studying.\n\n"
        "=== SOURCE CONTEXT CHUNKS ===\n"
        f"{context_str}\n"
        "=== END OF CONTEXT ==="
    )

    answer_text = None
    last_err = None
    for model_name in CANDIDATE_MODELS:
        try:
            llm = get_llm(api_key=api_key, model=model_name)
            response = llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Student Question: {question.strip()}"),
            ])
            answer_text = _format_content_to_str(response.content)
            if answer_text:
                break
        except Exception as llm_err:
            logger.warning(f"Model {model_name} failed: {llm_err}. Trying fallback...")
            last_err = llm_err

    if answer_text is None:
        logger.error(f"All LLM generation models failed: {last_err}")
        return {
            "answer": f"Error generating answer: {last_err}",
            "sources": sources,
        }

    return {
        "answer": answer_text.strip(),
        "sources": sources,
    }


# ---------------------------------------------------------
# Structured MCQ Quiz Generator
# ---------------------------------------------------------
def generate_mcqs(
    target: str,
    mode: str = "topic",
    num_questions: int = 5,
    persist_directory: str = "./chroma_db",
    api_key: str = None,
) -> List[Dict[str, Any]]:
    """
    Generates chapter- or topic-specific practice quiz questions with structured output.

    Parameters:
        target: Filename (when mode="file") or topic keywords (when mode="topic").
        mode: "file" or "topic".
        num_questions: Number of questions to generate (e.g. 5 or 10).
        persist_directory: ChromaDB path.
        api_key: Optional explicit Google API key.

    Returns:
        List of dicts: [
            {
                "question": str,
                "options": {"A": str, "B": str, "C": str, "D": str},
                "correct_answer": "A"|"B"|"C"|"D",
                "explanation": str,
                "citation": "filename, p. X"
            },
            ...
        ]
    """
    vectorstore = get_vector_store(persist_directory=persist_directory, api_key=api_key)

    docs = []
    if mode == "file":
        # Search chunks filtered by filename metadata
        try:
            # Query the vectorstore specifically for this file
            query_text = "core concepts definitions theories mechanisms formulas key facts and summary"
            docs = vectorstore.similarity_search(
                query=query_text,
                k=min(20, max(8, num_questions * 3)),
                filter={"source": target},
            )
        except Exception as e:
            logger.warning(f"Filtered similarity search failed: {e}. Falling back to metadata get.")

        # If similarity search with filter returned nothing or errored, try direct get
        if not docs:
            try:
                data = vectorstore.get(where={"source": target})
                documents = data.get("documents", [])
                metadatas = data.get("metadatas", [])
                from langchain_core.documents import Document
                for text, meta in zip(documents, metadatas):
                    docs.append(Document(page_content=text, metadata=meta or {}))
                # Sample evenly if large
                if len(docs) > 20:
                    step = max(1, len(docs) // 20)
                    docs = docs[::step][:20]
            except Exception as get_err:
                logger.error(f"Error fetching by file metadata: {get_err}")

    else:
        # Topic mode: similarity search for relevant context chunks
        query_text = f"Key concepts, definitions, principles, and exam questions about {target}"
        docs = vectorstore.similarity_search(
            query=query_text,
            k=min(18, max(8, num_questions * 3)),
        )

    if not docs:
        raise ValueError(
            f"No relevant study material found for {mode}: '{target}'. "
            "Please ensure the document or topic is present in your indexed notes."
        )

    # Compile formatted chunks with sources
    formatted_chunks = []
    for d in docs:
        filename = d.metadata.get("source", "Document.pdf")
        page_num = d.metadata.get("page", 1)
        formatted_chunks.append(
            f"[Source: {filename}, Page: {page_num}]\n{d.page_content.strip()}"
        )

    context_str = "\n\n---\n\n".join(formatted_chunks)

    system_prompt = (
        "You are an expert academic examiner and professor. "
        f"Generate exactly {num_questions} high-quality, exam-standard multiple-choice practice questions (MCQs) "
        "STRICTLY based on the provided study materials.\n\n"
        "MANDATORY REQUIREMENTS FOR EACH QUESTION:\n"
        "1. Base each question strictly on facts and concepts in the source context.\n"
        "2. Provide exactly 4 options labeled 'A', 'B', 'C', and 'D'. Exactly ONE option must be correct.\n"
        "3. Provide the single correct answer letter ('A', 'B', 'C', or 'D').\n"
        "4. Include a detailed academic explanation demonstrating why the correct answer is right and why other options are incorrect.\n"
        "5. Provide an exact citation formatted as '<filename>, p. <page>' matching the header of the chunk where the concept appears.\n\n"
        "=== SOURCE CONTEXT ===\n"
        f"{context_str}\n"
        "=== END OF CONTEXT ==="
    )

    user_prompt = (
        f"Generate {num_questions} multiple-choice exam questions for {mode}: '{target}'."
    )

    quiz_result = None
    last_err = None

    for model_name in CANDIDATE_MODELS:
        try:
            llm = get_llm(api_key=api_key, model=model_name)
            structured_llm = llm.with_structured_output(Quiz)
            result: Quiz = structured_llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])
            if result and result.questions:
                quiz_result = result
                break
        except Exception as gen_err:
            logger.warning(f"MCQ generation with {model_name} failed: {gen_err}. Trying fallback...")
            last_err = gen_err

    if not quiz_result or not quiz_result.questions:
        logger.error(f"All models failed for MCQ generation: {last_err}")
        raise ValueError(f"Quiz generation failed across all available models: {last_err}")

    questions_data = [q.model_dump() for q in quiz_result.questions[:num_questions]]
    return questions_data
