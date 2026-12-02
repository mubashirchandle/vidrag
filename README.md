# VidRAG: Semantic Retrieval and Question Answering over Video Transcripts

CSCI 6366: Neural Networks and Deep Learning

This repository contains the initial implementation for my CSCI 6366 project. The project aims to help students find relevant explanations in YouTube lectures and tutorials using retrieval-augmented generation (RAG). The planned Streamlit interface will take a video URL, summarize the transcript, and answer questions with timestamps for the supporting passages.

## Team

- Mubashir Chandle ([`mubashirchandle` on GitHub](https://github.com/mubashirchandle))

## Data source

The user supplies a YouTube video URL. When English captions are available, the RAG pipeline will use that video’s transcript as its source for retrieval and question answering. A pretrained embedding model will encode the transcript chunks, so the project requires no training dataset or model training.

## Planned workflow

1. Fetch the English transcript for the submitted video and split it into overlapping chunks. Store the video URL and each chunk’s start and end timestamps as document metadata.
2. Embed the chunk text with the pretrained `all-MiniLM-L6-v2` model and index the embeddings in Chroma alongside the documents and their metadata. [Hugging Face model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [LangChain Chroma integration](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
3. Retrieve the most relevant chunks for each question and pass them to a language model as context. Return an answer with timestamps so users can review the supporting parts of the video.

## Initial implementation

[`src/vidrag/rag.py`](src/vidrag/rag.py) sets up the embedding model and local Chroma store, then indexes one test document with a `source` metadata field. [`src/vidrag/main.py`](src/vidrag/main.py) runs this setup and prints the indexed document count. Upcoming commits will add transcript loading, timestamped chunks, retrieval, answer generation, and the Streamlit interface.

Run the initial indexing example from the repository root with Python 3.14 and `uv`.

```sh
uv sync
uv run python -m vidrag.main
```
