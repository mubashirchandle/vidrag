from vidrag.rag import RAG
from vidrag.transcript import download_transcript


def main():
    download_transcript("https://www.youtube.com/watch?v=nMVFSVIXIBc")
    # rag = RAG()

    # print(f"Documents loaded in RAG: {len(rag)}")


if __name__ == "__main__":
    main()
