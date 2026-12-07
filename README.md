# VidRAG

CSCI 6366: Neural Networks and Deep Learning

Mubashir Chandle

VidRAG answers questions about a YouTube video using its English captions.

## Run the app

Use Python 3.14 and [uv](https://docs.astral.sh/uv/). Run `uv sync` from the repository root. Create `.env` from [`.env.example`](.env.example) and set `OPENROUTER_API_KEY`.

```sh
uv run streamlit run src/vidrag/app.py
```

Load a YouTube video with downloadable English captions, then enter a question about the video. The app uses MiniLM to find relevant caption passages and sends them to `meta/muse-ember` through OpenRouter.

## How it works

`yt-dlp` downloads the captions and video metadata. VidRAG splits the captions into overlapping chunks and stores the chunks, their timestamps, and their embeddings in Chroma. Each search filters by the selected video and caption version. The index is stored under `data/` and reuses chunks when the captions are unchanged.
