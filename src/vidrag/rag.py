from pathlib import Path

import webvtt
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


class RAG:
    CHUNK_SIZE: int = 1000
    OVERLAP_LINES: int = 3
    K: int = 10

    def __init__(self):
        self.embedding: HuggingFaceEmbeddings = HuggingFaceEmbeddings(
            model="all-MiniLM-L6-v2"
        )

        self.db_path: Path = Path.cwd().joinpath("data", "vector_store")
        if self.db_path.exists():
            Chroma(
                persist_directory=str(self.db_path), embedding_function=self.embedding
            ).delete_collection()

        self.vector_store: Chroma = Chroma(
            collection_name="yt-transcripts",
            persist_directory=str(self.db_path),
            embedding_function=self.embedding,
        )

        # Clear out the old collection for easier debugging.
        self.vector_store.reset_collection()

    def add_video(self, transcript_file: Path) -> list[str]:
        chunk_lines: list[webvtt.Caption] = []
        documents: list[Document] = []

        for line in webvtt.from_srt(transcript_file):
            if len("\n".join([line.text for line in chunk_lines])) > self.CHUNK_SIZE:
                documents.append(self.get_document_for_chunk(chunk_lines))
                chunk_lines = chunk_lines[-self.OVERLAP_LINES :]

            chunk_lines.append(line)

        added_document_ids = self.vector_store.add_documents(documents)
        return added_document_ids

    def get_all_documents(self):
        return self.vector_store.get()

    def get_document_for_chunk(self, chunk_lines: list[webvtt.Caption]):
        start_time = chunk_lines[0].start
        end_time = chunk_lines[-1].end
        raw_transcript = "\n\n".join(
            [f"{line.start} --> {line.end}\n{line.text}" for line in chunk_lines]
        )

        metadata = {
            "start_time": start_time,
            "end_time": end_time,
            "raw_transcript": raw_transcript,
        }
        document_text = "\n".join([line.text for line in chunk_lines])
        return Document(page_content=document_text, metadata=metadata)

    def get_documents_for_question(self, question: str) -> list[Document]:
        retriever = self.vector_store.as_retriever(search_kwargs={"k": self.K})
        return retriever.invoke(question)

    def __len__(self) -> int:
        return self.vector_store._collection.count()
