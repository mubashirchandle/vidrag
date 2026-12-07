import logging
from dataclasses import dataclass

import streamlit as st
from openai import APIError
from yt_dlp.utils import DownloadError

from vidrag.llm import LLM, transcript_sources
from vidrag.rag import RAG
from vidrag.transcript import (
    VideoInfo,
    download_transcript,
    read_transcript,
    youtube_video_id,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedVideo:
    """Keep the index and overview for a video loaded in this session."""

    info: VideoInfo
    index_id: str
    summary: str
    sampled: bool


@st.cache_resource(show_spinner=False)
def get_rag() -> RAG:
    """Reuse one embedding model and Chroma store across Streamlit reruns."""
    return RAG()


def load_video(url: str) -> None:
    """Load a video or reuse its saved overview, then make it the active video."""
    try:
        video_id = youtube_video_id(url)
        loaded_videos = st.session_state.setdefault("loaded_videos", {})
        if video_id not in loaded_videos:
            with st.spinner("Loading captions and writing the overview..."):
                llm = LLM()
                path, video = download_transcript(url)
                captions = read_transcript(path)
                index_id = get_rag().add_video(video, captions)
                summary, sampled = llm.summarize_video(video, captions)
                loaded_videos[video_id] = LoadedVideo(video, index_id, summary, sampled)
        loaded_video = loaded_videos[video_id]
        if loaded_video != st.session_state.get("video"):
            st.session_state["video"] = loaded_video
            st.session_state["question"] = ""
            st.session_state.pop("answer", None)
    except ValueError as error:
        st.error(str(error))
    except DownloadError:
        st.error("Could not download captions for this YouTube video.")
    except APIError:
        st.error(
            "Could not generate the overview. Check your OpenRouter settings and try again."
        )
    except Exception:
        LOGGER.exception("Could not load video")
        st.error("Could not read or index the captions for this video.")


def answer_question(video: LoadedVideo, question: str) -> None:
    """Answer from the active video and save the passages shown below the answer."""
    question = question.strip()
    if not question:
        st.warning("Enter a question about this video.")
        return
    st.session_state.pop("answer", None)
    try:
        with st.spinner("Finding an answer..."):
            related_documents = get_rag().get_documents_for_question(
                video.index_id, question
            )
            answer = LLM().answer_question(
                question, related_documents, video.info, video.summary
            )
        st.session_state["answer"] = answer, transcript_sources(related_documents)
    except ValueError as error:
        st.error(str(error))
    except APIError:
        st.error(
            "Could not generate an answer. Check your OpenRouter settings and try again."
        )
    except Exception:
        LOGGER.exception("Could not answer question")
        st.error("Could not retrieve passages for this question.")


def main() -> None:
    """Render the video loader, overview, and question form."""
    st.set_page_config(page_title="VidRAG", page_icon="📚")
    st.title("VidRAG")

    with st.form("video_form", border=False):
        url_col, load_col = st.columns([8, 2], vertical_alignment="bottom")
        with url_col:
            url = st.text_input(
                "Video URL", placeholder="https://youtube.com/watch?v=..."
            )
        with load_col:
            load_clicked = st.form_submit_button(
                "Load Video", type="primary", width="stretch"
            )
    if load_clicked:
        load_video(url)

    video = st.session_state.get("video")
    if video is None:
        return

    st.divider()
    st.subheader(video.info.title)
    st.link_button("Watch on YouTube", video.info.url)
    st.markdown("**Overview**")
    st.markdown(video.summary)
    if video.sampled:
        st.caption("This overview uses caption excerpts sampled across the video.")

    with st.form("question_form", border=False):
        question_col, answer_col = st.columns([8, 2], vertical_alignment="bottom")
        with question_col:
            question = st.text_input("Question", key="question")
        with answer_col:
            answer_clicked = st.form_submit_button(
                "Get Answer", type="primary", width="stretch"
            )
    if answer_clicked:
        answer_question(video, question)

    if "answer" in st.session_state:
        answer, sources = st.session_state["answer"]
        st.markdown("**Answer**")
        st.markdown(answer)
        if sources:
            with st.expander("Retrieved transcript passages"):
                for source in sources:
                    st.markdown(f"[{source['timestamp']}]({source['url']})")
                    st.text(source["transcript"])


if __name__ == "__main__":
    main()
