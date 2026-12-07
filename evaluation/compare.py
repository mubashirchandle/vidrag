import argparse
import json
from os.path import relpath
from pathlib import Path

from evaluation.report import plot, rate, rate_label

QUALITY_FIELDS = ("Correct", "Grounded", "Abstained", "Exact links", "Evidence links")


def question_cases(run: dict) -> list[dict]:
    """Read every saved question in benchmark order."""
    return [case for video in run["videos"] for case in video["cases"]]


def retrieval_inputs(run: dict) -> list:
    """Keep the labels and retrieval results that should match across runs."""
    inputs = []
    for video in run["videos"]:
        for case in video["cases"]:
            inputs.append(
                (
                    video["url"],
                    case["id"],
                    case["question"],
                    case.get("answer"),
                    case.get("evidence"),
                    case["dense"],
                    case["lexical"],
                )
            )
    return inputs


def quality_scores(run: dict) -> dict:
    """Count where both judges passed an answer and where citation checks passed."""
    models = run["judge_models"]
    cases = question_cases(run)
    correct = []
    grounded = []
    abstained = []
    exact_links = []
    evidence_links = []

    for case in cases:
        verdicts = case.get("judges", {})
        if not case.get("generated_answer") or any(
            model not in verdicts or "error" in verdicts[model] for model in models
        ):
            raise ValueError(
                f"{run['answer_model']} has incomplete grades for {case['id']}."
            )

        if "answer" in case:
            correct.append(all(verdicts[model]["correct"] for model in models))
            grounded.append(all(verdicts[model]["grounded"] for model in models))
            citations = case["citations"]
            exact_links.append(citations["has_only_retrieved_links"])
            evidence_links.append(citations["links_to_gold_evidence"])
        else:
            abstained.append(all(verdicts[model]["abstained"] for model in models))

    return {
        "Correct": rate(correct),
        "Grounded": rate(grounded),
        "Abstained": rate(abstained),
        "Exact links": rate(exact_links),
        "Evidence links": rate(evidence_links),
    }


def cost_label(cost: float | None) -> str:
    """Format provider-reported costs and show when usage was unavailable."""
    return "n/a" if cost is None else f"${cost:.4f}"


def write_comparison(paths: list[Path], output_dir: Path) -> str:
    """Save a chart and return a Markdown table for three comparable runs."""
    runs = [json.loads(path.read_text()) for path in paths]
    answer_models = [run["answer_model"] for run in runs]
    if not all(answer_models) or len(set(answer_models)) != len(answer_models):
        raise ValueError("Supply judged runs from three distinct answer models.")

    judges = runs[0]["judge_models"]
    if len(judges) < 2 or any(run["judge_models"] != judges for run in runs):
        raise ValueError("Use the same judges for every answer model.")

    inputs = retrieval_inputs(runs[0])
    if any(retrieval_inputs(run) != inputs for run in runs[1:]):
        raise ValueError(
            "The benchmark questions, evidence, or retrieval results differ."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    chart = {}
    rows = []
    for path, run in zip(paths, runs, strict=True):
        model = run["answer_model"]
        scores = quality_scores(run)
        chart[model] = [scores[field] for field in QUALITY_FIELDS]
        judge_costs = run.get("judge_costs_usd", {}).values()
        judge_total = None
        if judge_costs and all(cost is not None for cost in judge_costs):
            judge_total = sum(judge_costs)
        stats = [
            f"[`{model}`]({relpath(path, output_dir)})",
            *(rate_label(scores[field]) for field in QUALITY_FIELDS),
            cost_label(run.get("generator_cost_usd")),
            cost_label(judge_total),
        ]
        rows.append("| " + " | ".join(stats) + " |")

    plot(
        output_dir / "answer-models.png",
        "Answer quality by generator",
        list(QUALITY_FIELDS),
        chart,
    )
    headers = ("Generator", *QUALITY_FIELDS, "Generator cost", "Judge cost")
    table = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *rows,
    ]
    return "\n".join(table)


def main() -> None:
    """Read three results.json files and save the model comparison."""
    parser = argparse.ArgumentParser(description="Compare three VidRAG answer models.")
    parser.add_argument(
        "results", nargs=3, type=Path, help="Three judged results.json files"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/answer-model-comparison")
    )
    args = parser.parse_args()

    try:
        table = write_comparison(args.results, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(table)
    print(f"\nPlot saved to {args.output_dir / 'answer-models.png'}")


if __name__ == "__main__":
    main()
