import chromadb
from sentence_transformers import SentenceTransformer
from src.config import RAW_DIR, DB_DIR, EMBED_MODEL, COLLECTION_NAME
from src.ingestion.pdf_loader import load_pdf, file_hash
from src.ingestion.chunker import chunk_pages


def index_pdf(path, collection, embedder):
    h = file_hash(path)
    known = collection.get(where={"file_hash": h}, limit=1)
    if known["ids"]:
        print(f"Skipping {path.name} (already indexed)")
        return 0
    chunks = chunk_pages(load_pdf(path), h)
    if not chunks:
        return 0
    print(f"Embedding {len(chunks)} chunks from {path.name}...")
    texts = [c["text"] for c in chunks]
    embs = embedder.encode(texts, batch_size=32, show_progress_bar=True).tolist()
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embs,
        metadatas=[{"source": c["source"], "page": c["page"],
                    "section": c["section"], "file_hash": c["file_hash"]}
                   for c in chunks],
    )
    return len(chunks)


def build_index():
    embedder = SentenceTransformer(EMBED_MODEL)
    collection = chromadb.PersistentClient(path=DB_DIR).get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    total = sum(index_pdf(p, collection, embedder) for p in RAW_DIR.glob("*.pdf"))
    print(f"Done. Added {total} chunks. Index size: {collection.count()}")


if __name__ == "__main__":
    build_index()