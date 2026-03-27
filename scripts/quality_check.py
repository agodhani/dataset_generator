"""
quality_check.py — Standalone quality report for generated JSONL datasets.
No imports from the dataset_generator project — runs against any JSONL file.
"""
import json
import random
import statistics
from collections import Counter
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(help="Inspect and report quality metrics for a generated JSONL dataset.")
console = Console()


# ------------------------------------------------------------------ #
# JSONL loader                                                         #
# ------------------------------------------------------------------ #

def load_jsonl(file: Path) -> tuple[list[dict], int]:
    """Return (records, malformed_line_count)."""
    records: list[dict] = []
    bad = 0
    with open(file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
                else:
                    bad += 1
            except json.JSONDecodeError:
                bad += 1
    return records, bad


# ------------------------------------------------------------------ #
# Dataset type detector                                                #
# ------------------------------------------------------------------ #

def detect_type(record: dict) -> str | None:
    keys = set(record.keys())
    if {"prompt", "chosen", "rejected"}.issubset(keys):
        return "rlhf"
    if {"instruction", "response"}.issubset(keys):
        return "sft"
    if {"user_input", "tool_name", "arguments"}.issubset(keys):
        return "tool_calling"
    if {"input", "label"}.issubset(keys):
        return "classification"
    return None


# ------------------------------------------------------------------ #
# Duplicate counter                                                    #
# ------------------------------------------------------------------ #

def count_exact_duplicates(records: list[dict], key_field: str) -> int:
    counts = Counter(r.get(key_field, "") for r in records)
    return sum(c - 1 for c in counts.values() if c > 1)


# ------------------------------------------------------------------ #
# Per-type metric computers                                            #
# ------------------------------------------------------------------ #

def metrics_classification(records: list[dict]) -> dict:
    labels = [r.get("label", "") for r in records]
    label_counts = Counter(labels)
    total = len(records)
    input_lengths = [len(r.get("input", "")) for r in records]
    dups = count_exact_duplicates(records, "input")
    return {
        "total": total,
        "label_counts": dict(label_counts),
        "label_pct": {k: round(v / total * 100, 1) for k, v in label_counts.items()},
        "avg_input_len": round(statistics.mean(input_lengths), 1),
        "min_input_len": min(input_lengths),
        "max_input_len": max(input_lengths),
        "exact_duplicates": dups,
        "uniqueness_rate": round((total - dups) / total * 100, 1),
    }


def metrics_tool_calling(records: list[dict]) -> dict:
    tools = [r.get("tool_name", "") for r in records]
    tool_counts = Counter(tools)
    total = len(records)
    ui_lengths = [len(r.get("user_input", "")) for r in records]
    dups = count_exact_duplicates(records, "user_input")
    return {
        "total": total,
        "tool_counts": dict(tool_counts),
        "tool_pct": {k: round(v / total * 100, 1) for k, v in tool_counts.items()},
        "avg_user_input_len": round(statistics.mean(ui_lengths), 1),
        "min_user_input_len": min(ui_lengths),
        "max_user_input_len": max(ui_lengths),
        "exact_duplicates": dups,
        "uniqueness_rate": round((total - dups) / total * 100, 1),
    }


def metrics_sft(records: list[dict]) -> dict:
    total = len(records)
    instr_lengths = [len(r.get("instruction", "")) for r in records]
    resp_lengths = [len(r.get("response", "")) for r in records]
    dups = count_exact_duplicates(records, "instruction")
    return {
        "total": total,
        "avg_instruction_len": round(statistics.mean(instr_lengths), 1),
        "min_instruction_len": min(instr_lengths),
        "max_instruction_len": max(instr_lengths),
        "avg_response_len": round(statistics.mean(resp_lengths), 1),
        "min_response_len": min(resp_lengths),
        "max_response_len": max(resp_lengths),
        "exact_duplicates": dups,
        "uniqueness_rate": round((total - dups) / total * 100, 1),
    }


def metrics_rlhf(records: list[dict]) -> dict:
    total = len(records)
    p_lens = [len(r.get("prompt", "")) for r in records]
    c_lens = [len(r.get("chosen", "")) for r in records]
    r_lens = [len(r.get("rejected", "")) for r in records]
    avg_diff = round(statistics.mean(abs(c - r) for c, r in zip(c_lens, r_lens)), 1)
    dups = count_exact_duplicates(records, "prompt")
    return {
        "total": total,
        "avg_prompt_len": round(statistics.mean(p_lens), 1),
        "min_prompt_len": min(p_lens),
        "max_prompt_len": max(p_lens),
        "avg_chosen_len": round(statistics.mean(c_lens), 1),
        "min_chosen_len": min(c_lens),
        "max_chosen_len": max(c_lens),
        "avg_rejected_len": round(statistics.mean(r_lens), 1),
        "min_rejected_len": min(r_lens),
        "max_rejected_len": max(r_lens),
        "avg_len_diff": avg_diff,
        "exact_duplicates": dups,
        "uniqueness_rate": round((total - dups) / total * 100, 1),
    }


# ------------------------------------------------------------------ #
# Semantic diversity scorer (lazy imports)                             #
# ------------------------------------------------------------------ #

_KEY_FIELD = {
    "classification": "input",
    "tool_calling": "user_input",
    "sft": "instruction",
    "rlhf": "prompt",
}


def compute_semantic_diversity(
    records: list[dict],
    dataset_type: str,
    model_name: str = "all-MiniLM-L6-v2",
    sample_size: int = 100,
) -> float:
    from sentence_transformers import SentenceTransformer  # lazy import
    import numpy as np

    key = _KEY_FIELD[dataset_type]
    texts = [r.get(key, "") for r in records if r.get(key, "").strip()]

    if len(texts) > sample_size:
        texts = random.sample(texts, sample_size)

    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = embeddings.astype(np.float32)

    # Pairwise cosine similarity (unit vectors → inner product = cosine)
    sim_matrix = embeddings @ embeddings.T

    # Average upper triangle (excluding diagonal)
    n = len(embeddings)
    upper = [sim_matrix[i][j] for i in range(n) for j in range(i + 1, n)]
    avg_sim = float(sum(upper) / len(upper)) if upper else 0.0

    return round(1.0 - avg_sim, 4)


# ------------------------------------------------------------------ #
# Rich rendering                                                       #
# ------------------------------------------------------------------ #

def render_overview(m: dict) -> None:
    table = Table(title="Overview", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Total Samples", str(m["total"]))
    table.add_row("Exact Duplicates", str(m["exact_duplicates"]))
    table.add_row("Uniqueness Rate", f"{m['uniqueness_rate']}%")
    console.print(table)


def render_distribution(counts: dict, pct: dict, title: str, col: str) -> None:
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column(col, style="bold")
    table.add_column("Count", justify="right")
    table.add_column("%", justify="right")
    for k in sorted(counts):
        table.add_row(k, str(counts[k]), f"{pct[k]}%")
    console.print(table)


def render_length_table(rows: list[tuple[str, float, int, int]]) -> None:
    table = Table(title="Length Statistics (chars)", show_header=True, header_style="bold cyan")
    table.add_column("Field", style="bold")
    table.add_column("Avg", justify="right")
    table.add_column("Min", justify="right")
    table.add_column("Max", justify="right")
    for name, avg, mn, mx in rows:
        table.add_row(name, str(avg), str(mn), str(mx))
    console.print(table)


def _truncate(s: str, limit: int = 200) -> str:
    return s if len(s) <= limit else s[:limit] + "..."


def render_sample_previews(records: list[dict], dataset_type: str, n: int) -> None:
    sample = random.sample(records, min(n, len(records)))
    for i, rec in enumerate(sample, 1):
        if dataset_type == "classification":
            body = f"[bold]input:[/bold] {_truncate(rec.get('input', ''))}\n[bold]label:[/bold] {rec.get('label', '')}"
        elif dataset_type == "tool_calling":
            args = json.dumps(rec.get("arguments", {}), indent=2)
            body = (
                f"[bold]user_input:[/bold] {_truncate(rec.get('user_input', ''))}\n"
                f"[bold]tool_name:[/bold] {rec.get('tool_name', '')}\n"
                f"[bold]arguments:[/bold]\n{args}"
            )
        elif dataset_type == "sft":
            body = (
                f"[bold]instruction:[/bold] {_truncate(rec.get('instruction', ''))}\n"
                f"[bold]response:[/bold] {_truncate(rec.get('response', ''))}"
            )
        else:  # rlhf
            body = (
                f"[bold]prompt:[/bold]   {_truncate(rec.get('prompt', ''))}\n"
                f"[bold]chosen:[/bold]   {_truncate(rec.get('chosen', ''))}\n"
                f"[bold]rejected:[/bold] {_truncate(rec.get('rejected', ''))}"
            )
        console.print(Panel(body, title=f"Sample {i} of {len(sample)}", border_style="dim"))


# ------------------------------------------------------------------ #
# CLI entry point                                                      #
# ------------------------------------------------------------------ #

@app.command()
def check(
    file: Path = typer.Argument(..., help="Path to the JSONL file to analyze."),
    samples: int = typer.Option(3, "--samples", "-n", help="Number of random sample previews."),
    semantic: bool = typer.Option(False, "--semantic", help="Compute semantic diversity score."),
    embedding_model: str = typer.Option("all-MiniLM-L6-v2", "--embedding-model", help="Sentence transformer model."),
    semantic_sample: int = typer.Option(100, "--semantic-sample", help="Max vectors for pairwise cosine."),
) -> None:
    """Inspect quality metrics for a generated JSONL dataset."""
    if not file.exists():
        console.print(f"[red]Error: file not found: {file}[/red]")
        raise typer.Exit(1)

    records, bad_lines = load_jsonl(file)

    if bad_lines:
        console.print(f"[yellow]Warning: {bad_lines} malformed line(s) skipped.[/yellow]")

    if not records:
        console.print("[red]Error: no valid JSON records found.[/red]")
        raise typer.Exit(1)

    dataset_type = detect_type(records[0])
    if dataset_type is None:
        console.print("[red]Error: cannot detect dataset type from field names.[/red]")
        console.print(f"  Fields found: {list(records[0].keys())}")
        raise typer.Exit(1)

    console.print(Panel(
        f"[bold]{file}[/bold]  —  type: [bold green]{dataset_type}[/bold green]",
        title="Quality Report",
        border_style="green",
    ))

    # Compute and render metrics
    if dataset_type == "classification":
        m = metrics_classification(records)
        render_overview(m)
        render_distribution(m["label_counts"], m["label_pct"], "Label Distribution", "Label")
        render_length_table([("input", m["avg_input_len"], m["min_input_len"], m["max_input_len"])])

    elif dataset_type == "tool_calling":
        m = metrics_tool_calling(records)
        render_overview(m)
        render_distribution(m["tool_counts"], m["tool_pct"], "Tool Distribution", "Tool")
        render_length_table([("user_input", m["avg_user_input_len"], m["min_user_input_len"], m["max_user_input_len"])])

    elif dataset_type == "sft":
        m = metrics_sft(records)
        render_overview(m)
        render_length_table([
            ("instruction", m["avg_instruction_len"], m["min_instruction_len"], m["max_instruction_len"]),
            ("response", m["avg_response_len"], m["min_response_len"], m["max_response_len"]),
        ])

    else:  # rlhf
        m = metrics_rlhf(records)
        render_overview(m)
        render_length_table([
            ("prompt", m["avg_prompt_len"], m["min_prompt_len"], m["max_prompt_len"]),
            ("chosen", m["avg_chosen_len"], m["min_chosen_len"], m["max_chosen_len"]),
            ("rejected", m["avg_rejected_len"], m["min_rejected_len"], m["max_rejected_len"]),
        ])
        console.print(f"  Avg chosen vs. rejected length diff: [bold]{m['avg_len_diff']}[/bold] chars")

    # Semantic diversity
    if semantic:
        console.print("\n[cyan]Computing semantic diversity...[/cyan]")
        score = compute_semantic_diversity(records, dataset_type, embedding_model, semantic_sample)
        console.print(Panel(
            f"Diversity Score: [bold green]{score}[/bold green]\n"
            f"  (1.0 = fully diverse, 0.0 = all identical)\n"
            f"  Computed over up to {semantic_sample} sampled vectors using [italic]{embedding_model}[/italic]",
            title="Semantic Diversity",
            border_style="cyan",
        ))

    # Sample previews
    if samples > 0:
        console.print()
        render_sample_previews(records, dataset_type, samples)


if __name__ == "__main__":
    app()
