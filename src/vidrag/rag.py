import hashlib
import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from webvtt import Caption

from vidrag.transcript import VideoInfo


class RAG:
    """Index and search time-stamped chunks for a particular video transcript."""

    CHUNK_SIZE = 1000
    OVERLAP_LINES = 3
    K = 10

    def __init__(self, db_path: Path = Path("data/vector_store")):
        """Open the persistent Chroma store and load the embedding model."""
        self.vector_store = Chroma(
            collection_name="video-transcripts-v2",
            persist_directory=str(db_path),
            embedding_function=HuggingFaceEmbeddings(model="all-MiniLM-L6-v2"),
        )

    def add_video(self, video: VideoInfo, captions: list[Caption]) -> str:
        """Index missing chunks and return the key for this video and caption version."""
        if not captions:
            raise ValueError("The video has no usable English captions.")

        content = [(caption.start, caption.end, caption.text) for caption in captions]
        fingerprint = hashlib.sha256(json.dumps(content).encode()).hexdigest()
        index_id = f"{video.id}:{fingerprint}"
        documents = self.chunk_documents(video, index_id, captions)
        indexed = self.vector_store.get(where={"video_index_id": index_id}, include=[])
        existing_ids = set(indexed["ids"])
        pending = [
            document for document in documents if document.id not in existing_ids
        ]
        for start in range(0, len(pending), 128):
            self.vector_store.add_documents(pending[start : start + 128])
        return index_id

    def chunk_documents(
        self, video: VideoInfo, index_id: str, captions: list[Caption]
    ) -> list[Document]:
        """Split captions into overlapping chunks and keep their time ranges."""
        chunks: list[list[Caption]] = []
        chunk_lines: list[Caption] = []
        chunk_length = 0

        for caption in captions:
            caption_length = len(caption.text) + 1
            if chunk_lines and chunk_length + caption_length > self.CHUNK_SIZE:
                chunks.append(chunk_lines)
                chunk_lines = chunk_lines[-self.OVERLAP_LINES :]
                chunk_length = sum(len(line.text) + 1 for line in chunk_lines)

                # Keep fewer overlap lines if the next caption needs more room.
                while chunk_lines and chunk_length + caption_length > self.CHUNK_SIZE:
                    chunk_length -= len(chunk_lines.pop(0).text) + 1

            chunk_lines.append(caption)
            chunk_length += caption_length

        if chunk_lines:
            chunks.append(chunk_lines)

        documents: list[Document] = []
        for position, lines in enumerate(chunks):
            first_caption = lines[0]
            last_caption = lines[-1]
            metadata = {
                "video_id": video.id,
                "video_url": video.url,
                "video_index_id": index_id,
                "position": position,
                "start_time": first_caption.start,
                "end_time": last_caption.end,
                "start_seconds": first_caption.start_in_milliseconds / 1000,
                "end_seconds": last_caption.end_in_milliseconds / 1000,
            }
            document_text = "\n".join(line.text for line in lines)
            document = Document(
                id=f"{index_id}:{position}",
                page_content=document_text,
                metadata=metadata,
            )
            documents.append(document)

        return documents

    def get_documents_for_question(
        self, video_index_id: str, question: str, *, k: int = K
    ) -> list[Document]:
        """Find the top matching passages within the selected video transcript."""
        return self.vector_store.similarity_search(
            question, k=k, filter={"video_index_id": video_index_id}
        )

    def get_video_documents(self, video_index_id: str) -> list[Document]:
        """Read every indexed chunk for one video in transcript order."""
        rows = self.vector_store.get(where={"video_index_id": video_index_id})
        documents = [
            Document(id=doc_id, page_content=text, metadata=metadata)
            for doc_id, text, metadata in zip(
                rows["ids"], rows["documents"], rows["metadatas"], strict=True
            )
        ]
        return sorted(documents, key=lambda document: document.metadata["position"])
