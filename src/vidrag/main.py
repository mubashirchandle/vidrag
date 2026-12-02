from vidrag.rag import RAG


def main():
    rag = RAG()

    print(f"Documents loaded in RAG: {len(rag)}")


if __name__ == "__main__":
    main()
