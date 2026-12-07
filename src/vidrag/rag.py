import hashlib
import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from webvtt import Caption

from vidrag.transcript import VideoInfo


class RAG:
    CHUNK_SIZE = 1000
    OVERLAP_LINES = 3
    K = 10

    def __init__(self, db_path: Path = Path("data/vector_store")):
        self.vector_store = Chroma(
            collection_name="video-transcripts-v2",
            persist_directory=str(db_path),
            embedding_function=HuggingFaceEmbeddings(model="all-MiniLM-L6-v2"),
        )

    def add_video(self, video: VideoInfo, captions: list[Caption]) -> str:
        if not captions:
            raise ValueError("The video has no usable English captions.")

        content = [(caption.start, caption.end, caption.text) for caption in captions]
        fingerprint = hashlib.sha256(json.dumps(content).encode()).hexdigest()
        index_id = f"{video.id}:{fingerprint}"
        documents = self.chunk_documents(video, index_id, captions)
        existing = set(self.vector_store.get(where={"video_index_id": index_id}, include=[])["ids"])
        pending = [document for document in documents if document.id not in existing]
        for start in range(0, len(pending), 128):
            self.vector_store.add_documents(pending[start : start + 128])
        return index_id

    def chunk_documents(
        self, video: VideoInfo, index_id: str, captions: list[Caption]
    ) -> list[Document]:
        chunks = []
        current = []
        size = 0
        for caption in captions:
            line_size = len(caption.text) + 1
            if current and size + line_size > self.CHUNK_SIZE:
                chunks.append(current)
                current = current[-self.OVERLAP_LINES :]
                size = sum(len(line.text) + 1 for line in current)
                while current and size + line_size > self.CHUNK_SIZE:
                    size -= len(current.pop(0).text) + 1
            current.append(caption)
            size += line_size
        if current:
            chunks.append(current)

        return [
            Document(
                id=f"{index_id}:{position}",
                page_content="\n".join(caption.text for caption in chunk),
                metadata={
                    "video_id": video.id,
                    "video_url": video.url,
                    "video_index_id": index_id,
                    "position": position,
                    "start_time": chunk[0].start,
                    "end_time": chunk[-1].end,
                    "start_seconds": chunk[0].start_in_milliseconds / 1000,
                    "end_seconds": chunk[-1].end_in_milliseconds / 1000,
                },
            )
            for position, chunk in enumerate(chunks)
        ]

    def get_documents_for_question(
        self, video_index_id: str, question: str, *, k: int = K
    ) -> list[Document]:
        return self.vector_store.similarity_search(
            question, k=k, filter={"video_index_id": video_index_id}
        )

    def get_video_documents(self, video_index_id: str) -> list[Document]:
        rows = self.vector_store.get(where={"video_index_id": video_index_id})
        documents = [
            Document(id=doc_id, page_content=text, metadata=metadata)
            for doc_id, text, metadata in zip(
                rows["ids"], rows["documents"], rows["metadatas"], strict=True
            )
        ]
        return sorted(documents, key=lambda document: document.metadata["position"])
