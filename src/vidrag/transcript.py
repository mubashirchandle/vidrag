from pathlib import Path

import yt_dlp

TRANSCRIPT_OUTPUT_DIR = Path.cwd() / "data" / "transcript"
TRANSCRIPT_OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

OUTPUT_TEMPLATE = str(TRANSCRIPT_OUTPUT_DIR / "%(title)s [%(id)s].%(ext)s")
OUTPUT_FORMAT = "srt"


def download_transcript(video_url):
    opts = {
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en"],
        "subtitlesformat": OUTPUT_FORMAT,
        "skip_download": True,
        "quiet": True,
        "outtmpl": OUTPUT_TEMPLATE,
    }

    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download(video_url)
        metadata = ydl.extract_info(video_url, download=False)

    video_id = metadata["id"]
    video_info = {
        "id": video_id,
        "title": metadata.get("title"),
        "channel": metadata.get("channel") or metadata.get("uploader"),
        "duration": metadata.get("duration"),
        "thumbnail": metadata.get("thumbnail"),
        "url": video_url,
    }

    files = list(TRANSCRIPT_OUTPUT_DIR.glob(f"**/*{video_id}*.{OUTPUT_FORMAT}"))
    if not files:
        return None, video_info

    return files[0], video_info
