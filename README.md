# VidRAG

CSCI 6366: Neural Networks and Deep Learning

Mubashir Chandle

VidRAG gives you an overview of a YouTube video and answers questions using its English captions. The answers link to the relevant points in the video.

## Run the app

Use Python 3.14 and [uv](https://docs.astral.sh/uv/). Run `uv sync` from the repository root. Create `.env` from [`.env.example`](.env.example) and set `OPENROUTER_API_KEY`. Set `OPENROUTER_MODEL` if you want to use a different model.

```sh
uv run streamlit run src/vidrag/app.py
```

Try [Autoencoders explained](https://youtu.be/6-fOJ79HW9U) and ask “What do the encoder and decoder do?” The app supports videos with downloadable English captions. YouTube access, the initial embedding model download, and OpenRouter calls require an internet connection.

The command line accepts the same URL and an optional question.

```sh
uv run vidrag 'https://youtu.be/6-fOJ79HW9U' 'What do the encoder and decoder do?'
```

## How it works

1. `yt-dlp` fetches English captions. VidRAG keeps the caption times and splits the text into overlapping chunks.
2. [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeds the chunks and questions. Chroma stores the embeddings locally and searches only the selected video and transcript version. Reloading the same captions reuses the indexed chunks.
3. The first load in a session generates an overview. VidRAG sends at most 24,000 bytes of captions, using up to 12 excerpts spaced across long transcripts. Loading the same video again in that session reuses its overview.
4. For each question, OpenRouter receives the video metadata, overview, question, and up to ten retrieved passages. VidRAG asks the model to cite the supplied YouTube timestamp links and say when the passages do not support an answer. The UI also shows the retrieved passages.

Captions and the Chroma index are stored under `data/`. The default OpenRouter model is `meta/muse-ember`.
