from vidrag.llm import LLM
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

    question = "what dataset was used for the fine-tuning?"
    docs = rag.get_documents_for_question(question)

    llm = LLM()
    response = llm.answer_question(question, docs)
    print(response)


if __name__ == "__main__":
    main()
