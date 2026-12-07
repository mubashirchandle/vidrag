from vidrag.rag import RAG
from vidrag.transcript import download_transcript


def main():
    transcript_file, _ = download_transcript(
        "https://www.youtube.com/watch?v=nMVFSVIXIBc"
    )
    if not transcript_file:
        raise ValueError("An error occurred while saving the transcript file")

    rag = RAG()
    added_document_ids = rag.add_video(transcript_file)
    print(f"Documents loaded in RAG: {len(added_document_ids)}")

    docs = rag.get_documents_for_question("what dataset was used for the fine-tuning?")
    for doc in docs:
        doc.metadata.pop("raw_transcript")
        print(doc)
        print("-" * 80)


if __name__ == "__main__":
    main()
