from vidrag.llm import LLM
from vidrag.rag import RAG
from vidrag.transcript import download_transcript, read_transcript


def main():
    transcript_file, video = download_transcript(
        "https://www.youtube.com/watch?v=nMVFSVIXIBc"
    )
    rag = RAG()
    video_index_id = rag.add_video(video, read_transcript(transcript_file))
    print(f"Indexed chunks: {len(rag.get_video_documents(video_index_id))}")

    question = "what dataset was used for the fine-tuning?"
    docs = rag.get_documents_for_question(video_index_id, question)

    llm = LLM()
    response = llm.answer_question(question, docs)
    print(response)


if __name__ == "__main__":
    main()
