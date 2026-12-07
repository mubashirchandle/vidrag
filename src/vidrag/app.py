import streamlit as st

from vidrag.llm import LLM
from vidrag.rag import RAG
from vidrag.transcript import download_transcript, read_transcript

APP_TITLE = "VidRAG"


def main():
    if "rag" in st.session_state:
        rag = st.session_state.get("rag")
    else:
        rag = RAG()
        st.session_state["rag"] = rag

    if st.session_state.get("llm"):
        llm = st.session_state.get("llm")
    else:
        llm = LLM()
        st.session_state["llm"] = llm

    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📚",
    )

    st.title(APP_TITLE)

    columns = st.columns([8, 2], vertical_alignment="bottom")
    with columns[0]:
        video_url = st.text_input(
            label="Video URL",
            placeholder="https://youtube.com/watch?v=...",
        )
    with columns[1]:
        load_video_clicked = st.button("Load Video", type="primary", width="stretch")

    if load_video_clicked:
        transcript_file, video_info = download_transcript(video_url)
        st.session_state["video_index_id"] = rag.add_video(
            video_info, read_transcript(transcript_file)
        )
        st.session_state["video_info"] = video_info
        st.session_state["transcript_file_path"] = transcript_file
        st.session_state["question"] = ""
        st.session_state["response"] = ""

    if st.session_state.get("video_info"):
        video_info = st.session_state.get("video_info")
        st.divider()

        st.subheader(video_info.title)

        columns = st.columns([8, 2], vertical_alignment="bottom")
        with columns[0]:
            question = st.text_input(
                label="Question",
                placeholder="Enter your question",
            )
        with columns[1]:
            get_answer_clicked = st.button(
                "Get Answer", type="primary", width="stretch"
            )

        if get_answer_clicked:
            related_docs = rag.get_documents_for_question(st.session_state["video_index_id"], question)
            response = llm.answer_question(question, related_docs)
            st.session_state["response"] = response

    if st.session_state.get("response"):
        st.markdown(st.session_state.get("response"))


if __name__ == "__main__":
    main()
