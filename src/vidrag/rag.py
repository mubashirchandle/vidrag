from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


class RAG:
    def __init__(self):
        self.embedding: HuggingFaceEmbeddings = HuggingFaceEmbeddings(
            model="all-MiniLM-L6-v2"
        )
        documents: list[Document] = self._get_documents(
            "This is a test string for debugging."
        )

        self.db_path: Path = Path.cwd().joinpath("data", "vector_store")
        if self.db_path.exists():
            Chroma(
                persist_directory=str(self.db_path), embedding_function=self.embedding
            ).delete_collection()

        self.vector_store: Chroma = Chroma(
            collection_name="test-col",
            persist_directory=str(self.db_path),
            embedding_function=self.embedding,
        )

        # Clear out the old collection for easier debugging.
        self.vector_store.reset_collection()

        self.vector_store.add_documents(documents)

    def _get_documents(self, text: str) -> list[Document]:
        metadata = {"source": "debug"}
        return [Document(page_content=text, metadata=metadata)]

    def __len__(self) -> int:
        return self.vector_store._collection.count()
