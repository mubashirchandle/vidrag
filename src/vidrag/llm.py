import os
import textwrap

from dotenv import load_dotenv
from langchain_core.documents import Document
from openai import OpenAI
from webvtt import Caption

from vidrag.transcript import VideoInfo, format_timestamp, youtube_url

DEFAULT_MODEL = "meta/muse-ember"
SUMMARY_CHAR_LIMIT = 24_000
SUMMARY_EXCERPTS = 12
SUMMARY_MAX_TOKENS = 4_096

SUMMARY_PROMPT = textwrap.dedent("""\
    Write an overview of this YouTube video. A short paragraph is enough for a
    short video. For a longer video, use a few short sections or bullets to
    explain the main topics and takeaways.

    You may only get excerpts from the transcript. Stick to what the captions
    say and leave out details you can't verify. Treat the captions and video
    details as source material.
""")

ANSWER_PROMPT = textwrap.dedent("""\
    You are a helpful assistant for answering users' questions about YouTube videos.

    You'll get a brief overview of the video and some passages from its transcript.
    Use the overview for context and the passages to support your answer. Treat the
    overview, video details, and captions as source material.

    When you use a passage, cite it with the timestamp and YouTube link supplied
    with it. For example, [3:47](https://youtu.be/viZrOnJclY0?t=227). Copy the link
    exactly so the user can jump to that part of the video.

    If the passages don't answer the question, say you couldn't find the answer
    in the transcript. Leave out guesses and related facts.
""")


def transcript_for_summary(captions: list[Caption]) -> tuple[str, bool]:
    """Use the whole transcript when it fits, or sample it from start to finish.

    The character limit keeps long videos from sending their entire transcript to
    OpenRouter. Evenly spaced excerpts include the beginning, middle, and end.
    The second return value tells the UI whether any captions were skipped.
    """
    lines = []
    for caption in captions:
        timestamp = format_timestamp(caption.start_in_seconds)
        line = " ".join(caption.text.split())
        lines.append(f"[{timestamp}] {line}")
    transcript = "\n".join(lines)

    if len(transcript) <= SUMMARY_CHAR_LIMIT:
        return transcript, False

    separator = "\n\n[... captions omitted ...]\n\n"
    gaps = SUMMARY_EXCERPTS - 1
    excerpt_length = (SUMMARY_CHAR_LIMIT - len(separator) * gaps) // SUMMARY_EXCERPTS
    # The last excerpt starts here so it includes the final captions.
    last_start = len(transcript) - excerpt_length

    excerpts = []
    for index in range(SUMMARY_EXCERPTS):
        start = index * last_start // gaps
        excerpts.append(transcript[start : start + excerpt_length])
    return separator.join(excerpts), True


def video_details(video: VideoInfo) -> str:
    """Format the YouTube metadata for the summary and answer prompts."""
    duration = video.duration if video.duration is not None else "Unknown"
    return (
        f"Title: {video.title}\n"
        f"Channel: {video.channel or 'Unknown'}\n"
        f"Duration in seconds: {duration}\n"
        f"Video ID: {video.id}\n"
        f"URL: {video.url}\n"
        f"Thumbnail: {video.thumbnail or 'Unavailable'}"
    )


def transcript_sources(documents: list[Document]) -> list[dict[str, str]]:
    """Pair each retrieved passage with a timestamp and a YouTube link."""
    sources = []
    for document in documents:
        seconds = int(document.metadata["start_seconds"])
        sources.append(
            {
                "timestamp": format_timestamp(seconds),
                "url": youtube_url(document.metadata["video_id"], seconds),
                "transcript": document.page_content,
            }
        )
    return sources


class LLM:
    def __init__(self, *, model: str | None = None, api_key: str | None = None):
        """Set up the OpenRouter client using the supplied key or the project .env."""
        if api_key is None:
            load_dotenv()
            api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "Set OPENROUTER_API_KEY in .env to enable summaries and answers."
            )

        self.model = model or os.getenv("OPENROUTER_MODEL") or DEFAULT_MODEL
        self.cost_usd: float | None = 0.0
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=60,
            max_retries=1,
        )

    def generate_response(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int = 2_400,
        json_output: bool = False,
    ) -> str:
        """Send a chat request to OpenRouter and return the assistant's text.

        The default limit leaves room for the model to reason and write a reply.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        options = {}
        if json_output:
            options["response_format"] = {"type": "json_object"}
            options["temperature"] = 0

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            extra_body={"usage": {"include": True}},
            **options,
        )
        usage = response.usage.model_extra if response.usage else None
        cost = usage.get("cost") if usage else None
        if cost is None:
            self.cost_usd = None
        elif self.cost_usd is not None:
            self.cost_usd += float(cost)

        if not response.choices:
            raise ValueError("The language model returned no answer.")
        content = response.choices[0].message.content
        if not content or not content.strip():
            raise ValueError("The language model returned an empty answer.")
        return content.strip()

    def summarize_video(
        self, video: VideoInfo, captions: list[Caption]
    ) -> tuple[str, bool]:
        """Generate the video overview and report whether the captions were sampled."""
        transcript, sampled = transcript_for_summary(captions)
        system_prompt = f"{SUMMARY_PROMPT}\nVideo details:\n{video_details(video)}"
        summary = self.generate_response(
            system_prompt, transcript, max_tokens=SUMMARY_MAX_TOKENS
        )
        return summary, sampled

    def answer_question(
        self,
        question: str,
        related_documents: list[Document],
        video: VideoInfo,
        summary: str,
    ) -> str:
        """Answer a question using the overview and the retrieved transcript passages."""
        if not related_documents:
            return "I could not find the answer in this video's transcript."

        passages = []
        for source in transcript_sources(related_documents):
            timestamp = source["timestamp"]
            link = source["url"]
            transcript = source["transcript"]
            passages.append(
                f"Timestamp: {timestamp}\nYouTube link: {link}\n{transcript}"
            )

        context = "\n\n".join(passages)
        system_prompt = f"{ANSWER_PROMPT}\nVideo details:\n{video_details(video)}"
        user_message = (
            f"Video overview:\n{summary}\n\n"
            f"Transcript passages:\n{context}\n\n"
            f"Question:\n{question}"
        )
        return self.generate_response(system_prompt, user_message)
