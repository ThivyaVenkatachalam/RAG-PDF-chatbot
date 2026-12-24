from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()
MAX_DISTANCE = 0.38
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "openai/gpt-oss-120b"
MAX_DISTANCE = 0.6  # cosine distance cutoff for "I don't know"
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DB_DIR = str(ROOT / "data" / "chroma_db")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "docs_" + EMBED_MODEL.split("/")[-1].replace("-", "_").replace(".", "_")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
TOP_K = 4
