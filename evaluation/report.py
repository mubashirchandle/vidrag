import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

METHODS = {"dense": "MiniLM", "lexical": "TF-IDF"}


def rate(values) -> dict:
    values = list(values)
    return {"passed": sum(values), "total": len(values)}


def percent(score: dict) -> float:
    return 100 * score["passed"] / score["total"] if score["total"] else 0


def label(score: dict) -> str:
    if not score["total"]:
        return "n/a"
    return f"{percent(score):.1f}% ({score['passed']}/{score['total']})"


def retrieval_scores(cases: list[dict], cutoffs: list[int]) -> dict:
    ranks = [case["first_relevant_rank"] or 0 for case in cases]
    return {
        "hit_rate": {k: rate(0 < rank <= k for rank in ranks) for k in cutoffs},
        "mrr": sum(1 / rank for rank in ranks if rank) / len(ranks) if ranks else 0,
    }


def measure(results: dict) -> dict:
    cases = [case for video in results["videos"] for case in video["cases"]]
    answerable = [case for case in cases if "answer" in case]
    unanswered = [case for case in cases if "answer" not in case]
    cutoffs = results["cutoffs"]

    metrics = {
        "answerable": len(answerable),
        "out_of_scope": len(unanswered),
        "wrong_video_chunks": sum(case["wrong_video_chunks"] for case in cases),
        "retrieval": {
            method: retrieval_scores([case[method] for case in answerable], cutoffs)
            for method in METHODS
        },
        "judges": {},
        "judge_agreement": [],
    }
    for model in results["judge_models"]:

        def scores(group, field):
            return rate(
                verdict[field]
                for case in group
                if field in (verdict := case.get("judges", {}).get(model, {}))
            )

        metrics["judges"][model] = {
            "Correct": scores(answerable, "correct"),
            "Grounded": scores(answerable, "grounded"),
            "Abstained": scores(unanswered, "abstained"),
        }

    for first, second in combinations(results["judge_models"], 2):
        checks = {"Correct": [], "Grounded": [], "Abstained": []}
        for case in cases:
            one = case.get("judges", {}).get(first, {})
            two = case.get("judges", {}).get(second, {})
            fields = ("Correct", "Grounded") if "answer" in case else ("Abstained",)
            for field in fields:
                key = field.lower()
                if key in one and key in two:
                    checks[field].append(one[key] == two[key])
        metrics["judge_agreement"].append(
            {
                "pair": [first, second],
                "scores": {field: rate(values) for field, values in checks.items()},
            }
        )

    citations = [case["citations"] for case in answerable if "citations" in case]
    metrics["retrieved_links"] = rate(
        citation["has_only_retrieved_links"] for citation in citations
    )
    metrics["evidence_links"] = rate(
        citation["links_to_gold_evidence"] for citation in citations
    )
    return metrics


def plot(path: Path, title: str, categories: list[str], series: dict) -> None:
    """Save a grouped percentage chart as a 3840 x 2160 PNG."""
    colors = ("#175e78", "#b34d25", "#49784f")
    fig, ax = plt.subplots(figsize=(12.8, 7.2), layout="constrained")
    width = 0.68 / len(series)
    for index, (name, values) in enumerate(series.items()):
        shift = (index - (len(series) - 1) / 2) * width
        bars = ax.bar(
            [i + shift for i in range(len(categories))],
            [percent(value) for value in values],
            width * 0.92,
            color=colors[index],
            label=name,
        )
        ax.bar_label(bars, fmt="%.0f%%", padding=5, fontsize=13)
    ax.set_title(title, loc="left", pad=18, fontsize=24)
    ax.set_ylabel("Percent", fontsize=17)
    ax.set_xticks(range(len(categories)), categories)
    ax.tick_params(axis="both", labelsize=15)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25))
    ax.yaxis.grid(color="#e2e8eb")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=len(series),
        fontsize=14,
        frameon=False,
    )
    fig.savefig(path, dpi=300)
    plt.close(fig)


def write_report(results: dict, output: Path) -> None:
    """Write the evaluation results as JSON and save the charts."""
    output.mkdir(parents=True, exist_ok=True)
    metrics = measure(results)
    (output / "results.json").write_text(
        json.dumps(results | {"metrics": metrics}, indent=2) + "\n"
    )

    hit_rates = {}
    for method, name in METHODS.items():
        scores = metrics["retrieval"][method]["hit_rate"]
        hit_rates[name] = [scores[k] for k in results["cutoffs"]]
    plot(
        output / "retrieval.png",
        "Transcript passages found in the top results",
        [f"Hit@{k}" for k in results["cutoffs"]],
        hit_rates,
    )

    by_video = {name: [] for name in METHODS.values()}
    for video in results["videos"]:
        answerable = [case for case in video["cases"] if "answer" in case]
        for method, name in METHODS.items():
            ranks = retrieval_scores([case[method] for case in answerable], [3])
            by_video[name].append(ranks["hit_rate"][3])
    plot(
        output / "retrieval-by-video.png",
        "Retrieval by video at rank 3",
        [video["short_title"] for video in results["videos"]],
        by_video,
    )

    if metrics["judges"]:
        fields = ["Correct", "Grounded", "Abstained"]
        judge_rates = {
            model: [scores[field] for field in fields]
            for model, scores in metrics["judges"].items()
        }
        plot(
            output / "answer-quality.png",
            "Answer quality and abstention by judge",
            fields,
            judge_rates,
        )
