from pathlib import Path
import argparse
import re
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path("documents")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 120
CHUNK_OVERLAP = 25
MIN_SIMILARITY = 0.30

def read_documents(folder):
    """Read TXT and PDF files. PDF pages are kept separate for citations."""
    records = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() == ".txt":
            text = path.read_text(encoding="utf-8", errors="ignore")
            if text.strip():
                records.append({"source": path.name, "page": None, "text": text})
        elif path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    records.append({
                        "source": path.name,
                        "page": page_number,
                        "text": text
                    })
    return records

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = re.findall(r"\S+", text)
    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks

def build_index(records, model):
    chunks = []
    for record in records:
        for chunk in chunk_text(record["text"]):
            chunks.append({
                "source": record["source"],
                "page": record["page"],
                "text": chunk
            })
    if not chunks:
        return [], None
    vectors = model.encode(
        [item["text"] for item in chunks],
        normalize_embeddings=True,
        show_progress_bar=False
    )
    return chunks, np.asarray(vectors)

def retrieve(question, chunks, vectors, model, top_k=3):
    query_vector = model.encode(
        [question], normalize_embeddings=True, show_progress_bar=False
    )[0]
    scores = vectors @ query_vector
    best_indices = np.argsort(scores)[::-1][:top_k]
    return [(chunks[i], float(scores[i])) for i in best_indices]

def answer_question(question, chunks, vectors, model):
    results = retrieve(question, chunks, vectors, model)
    if not results or results[0][1] < MIN_SIMILARITY:
        print("\nAnswer: This information is not available in the provided documents.")
        print("No sufficiently relevant passage was found.")
        return

    print("\nAnswer (based only on retrieved document passages):")
    for number, (item, score) in enumerate(results, start=1):
        if score < MIN_SIMILARITY:
            continue
        location = f", page {item['page']}" if item["page"] else ""
        print(f"\n[{number}] {item['text']}")
        print(f"Source: {item['source']}{location} | Similarity: {score:.3f}")

    print("\nNote: The passages above are the evidence for the answer. "
          "This demo does not invent information or use an external LLM.")

def main():
    parser = argparse.ArgumentParser(
        description="Ask questions using your own PDF and TXT documents."
    )
    parser.add_argument("--question", help="Question to ask. If omitted, starts interactive mode.")
    args = parser.parse_args()

    if not DOCS_DIR.exists():
        DOCS_DIR.mkdir(parents=True)
    records = read_documents(DOCS_DIR)
    if not records:
        print("No readable PDF or TXT documents found in the 'documents' folder.")
        print("Add at least one document and run the program again.")
        return

    print("Loading embedding model (first run may download it)...")
    model = SentenceTransformer(MODEL_NAME)
    chunks, vectors = build_index(records, model)
    print(f"Loaded {len(records)} document section(s) and created {len(chunks)} chunks.")

    if args.question:
        answer_question(args.question, chunks, vectors, model)
    else:
        print("\nAsk questions about your documents. Type 'exit' to stop.")
        while True:
            question = input("\nYour question: ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                answer_question(question, chunks, vectors, model)

if __name__ == "__main__":
    main()
