"""
ingest.py - PDF parsing, metadata tagging, chunking, and ChromaDB indexing.
Multi-PDF Study & Exam Prep Assistant.
"""

import os
import shutil
import gc
import logging
from typing import List, Dict, Any, Union, BinaryIO
import pypdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

COLLECTION_NAME = "study_prep_rag"


EMBEDDING_MODELS = [
    "models/gemini-embedding-001",
    "models/text-embedding-004",
    "models/gemini-embedding-2",
]


def get_embeddings(api_key: str = None) -> GoogleGenerativeAIEmbeddings:
    """Helper to instantiate GoogleGenerativeAIEmbeddings with candidate models."""
    key = api_key or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise ValueError(
            "GOOGLE_API_KEY is not set. Please provide it in your .env or sidebar."
        )
    chosen_model = os.getenv("EMBEDDING_MODEL", EMBEDDING_MODELS[0])
    return GoogleGenerativeAIEmbeddings(
        model=chosen_model,
        google_api_key=key,
    )


def extract_pages_from_pdf(
    file: Union[str, BinaryIO, Any], filename: str
) -> List[Document]:
    """
    Extracts text page-by-page from a PDF file using pypdf.
    1-indexed page numbers. Skips empty or unreadable pages.
    """
    documents = []
    try:
        reader = pypdf.PdfReader(file)
        num_pages = len(reader.pages)
        logger.info(f"Processing '{filename}' with {num_pages} pages.")

        for idx, page in enumerate(reader.pages):
            page_num = idx + 1  # 1-indexed page numbering
            try:
                text = page.extract_text() or ""
                clean_text = text.strip()
                if not clean_text:
                    logger.debug(f"Skipping empty text on page {page_num} of {filename}")
                    continue

                doc = Document(
                    page_content=clean_text,
                    metadata={
                        "source": filename,
                        "page": page_num,
                    },
                )
                documents.append(doc)
            except Exception as page_err:
                logger.warning(
                    f"Error extracting text from page {page_num} of {filename}: {page_err}"
                )
                continue

    except Exception as err:
        logger.error(f"Failed to read PDF '{filename}': {err}")
        raise err

    return documents


def process_and_index_pdfs(
    uploaded_files: List[Any],
    persist_directory: str = "./chroma_db",
    api_key: str = None,
) -> Dict[str, Any]:
    """
    Reads each uploaded PDF page-by-page using pypdf.PdfReader (1-indexed page numbers),
    skips empty/unreadable pages with proper error handling,
    wraps each page in a langchain_core.documents.Document with {"source": file.name, "page": page_num},
    splits documents using RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    preserving source and page metadata on every chunk,
    embeds and persists chunks into ChromaDB (langchain_chroma.Chroma)
    using GoogleGenerativeAIEmbeddings(model="models/text-embedding-004").

    Returns a summary dictionary (files processed, total chunks indexed, any skipped files).
    """
    if not uploaded_files:
        return {
            "files_processed": 0,
            "total_chunks": 0,
            "skipped_files": [],
            "processed_file_names": [],
        }

    raw_documents: List[Document] = []
    processed_files: List[str] = []
    skipped_files: List[Dict[str, str]] = []

    for file_obj in uploaded_files:
        # Determine filename and stream
        filename = getattr(file_obj, "name", None)
        if not filename and isinstance(file_obj, str):
            filename = os.path.basename(file_obj)
        elif not filename:
            filename = "document.pdf"

        # Seek to beginning if seekable
        if hasattr(file_obj, "seek"):
            try:
                file_obj.seek(0)
            except Exception:
                pass

        try:
            pages = extract_pages_from_pdf(file_obj, filename)
            if not pages:
                skipped_files.append(
                    {"file": filename, "reason": "No extractable text found (may be blank or image-only scanned PDF)."}
                )
                continue

            raw_documents.extend(pages)
            processed_files.append(filename)

        except Exception as e:
            skipped_files.append({"file": filename, "reason": str(e)})

    if not raw_documents:
        return {
            "files_processed": len(processed_files),
            "total_chunks": 0,
            "skipped_files": skipped_files,
            "processed_file_names": processed_files,
        }

    # Split documents into chunks while preserving metadata
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_documents)
    logger.info(f"Split {len(raw_documents)} pages into {len(chunks)} chunks.")

    # Embed and index into ChromaDB
    embeddings = get_embeddings(api_key=api_key)
    os.makedirs(persist_directory, exist_ok=True)

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )
    vectorstore.add_documents(chunks)

    return {
        "files_processed": len(processed_files),
        "total_chunks": len(chunks),
        "skipped_files": skipped_files,
        "processed_file_names": processed_files,
    }


def clear_vector_store(persist_directory: str = "./chroma_db") -> Dict[str, str]:
    """
    Cleanly resets and deletes existing indexed ChromaDB data when the user clicks reset.
    Handles file locking gracefully on Windows platforms.
    """
    try:
        # Try clearing via Chroma client if accessible
        import chromadb
        if os.path.exists(persist_directory):
            try:
                client = chromadb.PersistentClient(path=persist_directory)
                # Delete collection if exists
                try:
                    client.delete_collection(name=COLLECTION_NAME)
                except Exception:
                    pass
                client.reset()
            except Exception as client_err:
                logger.debug(f"Chroma client reset note: {client_err}")

        # Run garbage collection to release open sqlite handles on Windows
        gc.collect()

        if os.path.exists(persist_directory):
            shutil.rmtree(persist_directory, ignore_errors=True)

        return {"status": "success", "message": "Knowledge base cleared successfully."}
    except Exception as e:
        logger.error(f"Error while clearing vector store: {e}")
        return {"status": "error", "message": str(e)}


def get_indexed_files(
    persist_directory: str = "./chroma_db", api_key: str = None
) -> List[str]:
    """
    Returns the list of distinct filenames currently indexed in ChromaDB.
    """
    if not os.path.exists(persist_directory):
        return []
    try:
        embeddings = get_embeddings(api_key=api_key)
        vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=persist_directory,
        )
        data = vectorstore.get(include=["metadatas"])
        metadatas = data.get("metadatas", [])
        files = {m.get("source") for m in metadatas if m and "source" in m}
        return sorted(list(files))
    except Exception as e:
        logger.warning(f"Could not retrieve indexed files: {e}")
        return []
