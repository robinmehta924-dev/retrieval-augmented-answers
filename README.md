# Retrieval-Augmented Answers

## About this project
This Python project answers questions using information from your own PDF and TXT documents. It does not rely on an AI model's general memory to provide answers.

## Features
- Reads PDF and TXT documents from the `documents` folder.
- Splits text into smaller, overlapping chunks.
- Creates semantic embeddings using Sentence Transformers.
- Retrieves the most relevant passages for a question.
- Shows the passage, file name, PDF page (when available), and similarity score.
- Returns an honest "not available in the provided documents" message when no passage reaches the relevance threshold.

## Project structure
```text
retrieval-augmented-answers/
├── documents/
│   └── sample_notes.txt
├── main.py
├── requirements.txt
└── README.md
```

## Requirements
- Python 3.9 or newer
- Internet connection for the first run, so the embedding model can be downloaded

## How to run
1. Download or clone this repository.
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Put your own `.pdf` or `.txt` files inside the `documents` folder.
4. Run:
   ```bash
   python main.py
   ```
5. Type a question and read the answer passages and their sources. Type `exit` to stop.

You can also ask one question directly:
```bash
python main.py --question "What is data science?"
```

## Design decisions
- The project uses the local `all-MiniLM-L6-v2` embedding model, so no paid API key is needed.
- PDF pages are indexed separately to make source citations easier.
- The answer is shown as retrieved source passages rather than a newly generated paragraph. This keeps the demo grounded in the documents and avoids unsupported claims.
- The similarity threshold is a simple demo setting. It may need adjustment for different documents and questions.

## Testing
Add a document containing a known fact and ask a question about it. Check that the matching passage and source are displayed. Then ask about a topic that is absent from the documents and check that the program returns the not-available message.

## Limitations
Scanned PDFs that contain only images may not provide extractable text. This version does not include OCR or an external language model for rewriting passages into fluent summaries.
