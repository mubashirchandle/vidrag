import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import webvtt
import yt_dlp
from webvtt import Caption

VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
ENGLISH_TRACKS = ("en", "en-US", "en-GB", "en-orig")


@dataclass(frozen=True)
class VideoInfo:
    """Store the YouTube metadata used in the UI and LLM prompts."""

    id: str
    title: str
    channel: str | None = None
    duration: int | None = None
    thumbnail: str | None = None

    @property
    def url(self) -> str:
        """Return the short YouTube URL for this video."""
        return youtube_url(self.id)


def youtube_url(video_id: str, seconds: int | None = None) -> str:
    """Build a YouTube URL, with a timestamp when one is given."""
    url = f"https://youtu.be/{video_id}"
    return url if seconds is None else f"{url}?t={seconds}"


def format_timestamp(seconds: int) -> str:
    """Format elapsed seconds as minutes and seconds, with hours when needed."""
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"


def youtube_video_id(url: str) -> str:
    """Read the video ID from a YouTube watch or share link."""
    parsed = urlsplit(url.strip())
    parts = parsed.path.strip("/").split("/")
    video_id = ""
    if parsed.scheme in {"http", "https"}:
        if parsed.hostname == "youtu.be" and len(parts) == 1:
            video_id = parts[0]
        elif parsed.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
            if parts == ["watch"]:
                video_id = parse_qs(parsed.query).get("v", [""])[0]
            elif len(parts) == 2 and parts[0] in {"shorts", "live", "embed"}:
                video_id = parts[1]

    if not VIDEO_ID.fullmatch(video_id):
        raise ValueError("Enter a link to a single YouTube video.")
    return video_id


def read_transcript(path: Path) -> list[Caption]:
    """Read nonempty captions from an SRT or WebVTT file."""
    transcript = webvtt.from_srt(path) if path.suffix == ".srt" else webvtt.read(path)
    captions = [caption for caption in transcript if caption.text.strip()]
    if not captions:
        raise ValueError("The video has no usable English captions.")
    return captions


def download_transcript(
    video_url: str, output_dir: Path = Path("data/transcript")
) -> tuple[Path, VideoInfo]:
    """Download English captions and return their file path and video metadata."""
    video_id = youtube_video_id(video_url)
    output_dir.mkdir(exist_ok=True, parents=True)
    options = {
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": list(ENGLISH_TRACKS),
        "subtitlesformat": "srt/vtt",
        "skip_download": True,
        "noplaylist": True,
        "quiet": True,
        "noprogress": True,
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        metadata = ydl.extract_info(youtube_url(video_id), download=True)

    video = VideoInfo(
        id=video_id,
        title=metadata.get("title") or video_id,
        channel=metadata.get("channel") or metadata.get("uploader"),
        duration=metadata.get("duration"),
        thumbnail=metadata.get("thumbnail"),
    )
    tracks = metadata.get("requested_subtitles") or {}
    for language in ENGLISH_TRACKS:
        filename = tracks.get(language, {}).get("filepath")
        if filename:
            path = Path(filename)
            if path.suffix in {".srt", ".vtt"} and path.is_file():
                return path, video
    raise ValueError("No downloadable English captions were found for this video.")
