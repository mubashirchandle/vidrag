import argparse

from openai import APIError
from yt_dlp.utils import DownloadError

from vidrag.llm import LLM
from vidrag.rag import RAG
from vidrag.transcript import download_transcript, read_transcript


def main() -> None:
    """Print a video overview and answer an optional question from the command line."""
    parser = argparse.ArgumentParser(
        description="Summarize and ask questions about a YouTube video."
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("question", nargs="?", help="A question about the video")
    args = parser.parse_args()

    try:
        llm = LLM()
        path, video = download_transcript(args.url)
        captions = read_transcript(path)
        summary, sampled = llm.summarize_video(video, captions)
        print(video.title)
        print("\nOverview (sampled captions)" if sampled else "\nOverview")
        print(summary)
        if args.question:
            rag = RAG()
            index_id = rag.add_video(video, captions)
            docs = rag.get_documents_for_question(index_id, args.question)
            print("\nAnswer")
            print(llm.answer_question(args.question, docs, video, summary))
    except (ValueError, APIError, DownloadError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
