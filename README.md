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

## App screenshots

These examples use the same video, *Autoencoders explained*.

### Video overview

![VidRAG showing the loaded video, its generated overview, and the question field](docs/video_overview.png)

### Answer with a timestamp

![VidRAG answers the compression question with a toy-box analogy and links to 1:01 in the video](docs/valid_question.png)

### Out-of-scope questions

VidRAG says when it can’t find an answer in the transcript.

**How do CNNs work?**

![VidRAG says the transcript lacks an explanation of how CNNs work](docs/out_of_scope_question_1.png)

**What’s the most efficient way to train an autoencoder?**

![VidRAG says the transcript lacks an answer about the most efficient training method](docs/out_of_scope_question_2.png)

## Architecture

![VidRAG architecture showing how timed transcript chunks and questions are embedded, how Chroma retrieves matching passages, and how OpenRouter generates timestamped answers](docs/architecture.png)

[VidRAG architecture diagram (SVG)](docs/architecture.svg)

1. **Load the captions.** The app validates the YouTube link before fetching English subtitles and video metadata. Caption files are saved in `data/transcript/`. [Caption loader](src/vidrag/transcript.py)
2. **Index the chunks.** Chunks target 1,000 characters with up to three overlapping caption lines. Each chunk's text is embedded with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Chroma stores the embeddings alongside the original text and timestamps in `data/vector_store/`. The index key combines the video ID with a hash of the caption text and times. Loading the same caption version reuses its embeddings. [Indexing code](src/vidrag/rag.py)
3. **Make an overview.** The first time you load each video in a Streamlit session, VidRAG sends up to 24,000 characters of captions for summarization, using up to 12 excerpts spaced across long transcripts. The response limit is 4,096 tokens. Returning to that video in the same session reuses its overview and index key. [Overview code](src/vidrag/llm.py)
4. **Retrieve and answer.** The same MiniLM model embeds the question. Chroma compares it with the chunks for the active video and caption version. The answer prompt includes the question, overview, video metadata, and retrieved passages. Each passage gets a YouTube link to its start time. [Streamlit workflow](src/vidrag/app.py) and [answer prompt](src/vidrag/llm.py)

## Evaluation

The [benchmark](evaluation/benchmark.json) has 24 questions about autoencoders, regularization, fine-tuning, and transformers. Twenty questions have a reference answer and one or more labeled time ranges. Four ask about topics the selected video does not cover.

For retrieval, MiniLM and the TF-IDF keyword baseline search the same caption chunks. A chunk counts as relevant if it covers at least half of one labeled time range. Both methods search only the selected video. For answer scoring, the generator receives up to ten MiniLM passages. GPT-4.1 Mini and Gemini 2.5 Flash-Lite grade the answers separately. The citation checks compare URLs in the answer with the links supplied for those passages.

| Metric | What it measures |
| --- | --- |
| Hit@k | How often one of the first k results contains labeled evidence |
| MRR@10 | The average of `1 / rank` for the first relevant result in the top ten, with zero for a miss |
| Correctness | Whether the answer matches the reference answer without factual errors |
| Grounding | Whether the retrieved transcript supports all claims about the video |
| Abstention | Whether the model says the transcript lacks the answer and avoids guessing |
| Exact links | Whether the answer contains at least one link and all links match those supplied |
| Evidence links | Whether at least one cited link points to a chunk that meets the evidence rule |
| Judge agreement | How often the judges give the same verdict |
| Wrong-video chunks | How many retrieved chunks come from another video |

Retrieval, correctness, grounding, and citation rates use the 20 answerable questions. Abstention uses the four out-of-scope questions.

### Retrieval results

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniLM | 14/20 | 20/20 | 20/20 | 20/20 | 0.833 |
| TF-IDF | 13/20 | 16/20 | 17/20 | 17/20 | 0.729 |

MiniLM found a relevant passage in the first three results for 20/20 answerable questions. TF-IDF did so for 16/20. Across all 24 questions, MiniLM returned 0 chunks from the wrong video.

![Retrieval hit rates for MiniLM and TF-IDF](evaluation/results/retrieval.png)

![Hit@3 for MiniLM and TF-IDF on each video](evaluation/results/retrieval-by-video.png)

### Mistral Small run

The first full run used `mistralai/mistral-small-2603` to generate answers.

| Judge | Correct | Grounded | Abstained |
| --- | ---: | ---: | ---: |
| GPT-4.1 Mini | 20/20 | 20/20 | 4/4 |
| Gemini 2.5 Flash-Lite | 20/20 | 20/20 | 4/4 |

The exact-link check passed on 19/20 answers. The evidence-link check passed on 19/20. [Question-level Mistral results](evaluation/results/results.json)

![Mistral Small answer scores by judge](evaluation/results/answer-quality.png)

For the question about the household analogy for compression, MiniLM found the toy-box example at rank 1. [Toy-box analogy at 1:01](https://youtu.be/6-fOJ79HW9U?t=61)

### Model comparison

Muse Ember, GPT-6.2 Sol, and Claude Opus 5.5 each generated their own video overviews and answered the same 24 questions using the same retrieved passages. A case counted as correct, grounded, or abstained if both judges passed it. Each model name links to its question-level results in JSON.

| Model | Reasoning effort | Correct | Grounded | Abstained | Exact links | Evidence links | Generator cost | Judge cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Muse Ember](evaluation/model-comparison/muse-ember.json) | `max` | 20/20 | 20/20 | 4/4 | 20/20 | 20/20 | $0.0224 | $0.0366 |
| [GPT-6.2 Sol](evaluation/model-comparison/gpt-6.2-sol.json) | `medium` | 20/20 | 20/20 | 3/4 | 20/20 | 20/20 | $0.2266 | $0.0361 |
| [Claude Opus 5.5](evaluation/model-comparison/claude-opus-5.5.json) | `high` | 19/20 | 19/20 | 4/4 | 20/20 | 20/20 | $0.7377 | $0.0384 |

Muse Ember passed both judges on all 20 answerable questions and all four out-of-scope questions at the lowest generation cost. Generator cost includes the overviews and answers. Judge cost covers the separate grading requests.

![Answer scores for Muse Ember, GPT-6.2 Sol, and Claude Opus 5.5](evaluation/model-comparison/answer-models.png)

### Run the evaluation

Run retrieval on its own, or add `--judge` to generate and grade the answers. `--download` fetches captions that are missing from `data/transcript/`. Judged runs use OpenRouter credits.

```sh
uv run --extra evaluation python -m evaluation.run --download
uv run --extra evaluation python -m evaluation.run --download --judge
```

Each run saves `results.json` and PNG plots under `data/evaluation/` unless you set `--output-dir`.

To repeat the model comparison, run the judged benchmark once per model. The comparison command prints a Markdown table and saves the comparison plot.

```sh
for model in meta/muse-ember openai/gpt-6.2-sol anthropic/claude-opus-5.5
do
    uv run --extra evaluation python -m evaluation.run --download --judge \
        --answer-model "$model" --output-dir "data/model-eval/${model##*/}"
done

uv run --extra evaluation python -m evaluation.compare \
    data/model-eval/muse-ember/results.json \
    data/model-eval/gpt-6.2-sol/results.json \
    data/model-eval/claude-opus-5.5/results.json \
    --output-dir data/model-eval
```

## Checks

```sh
uvx ruff check .
uvx ruff format --check .
uv run python -m unittest discover -s tests -v
```
