import asyncio
import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

app = typer.Typer(help="Dynamic, token-efficient dataset generator for LLMs.")
console = Console()


@app.command()
def classify(
    name: str = typer.Option(..., help="Task name (used in output metadata)."),
    labels: str = typer.Option(..., help="Comma-separated list of labels."),
    total: int = typer.Option(..., help="Total number of samples to generate."),
    description: str = typer.Option("", help="Optional task description for context."),
    batch_size: int = typer.Option(10, help="Samples requested per LLM call."),
    workers: int = typer.Option(2, help="Number of parallel LLM calls per round."),
    output: str = typer.Option("output.jsonl", help="Output JSONL file path."),
    model: str = typer.Option("mistral", help="Ollama model name."),
    ollama_url: str = typer.Option("http://localhost:11434", help="Ollama base URL."),
    semantic_dedup: bool = typer.Option(False, "--semantic-dedup/--no-semantic-dedup", help="Enable semantic deduplication via embeddings."),
    similarity_threshold: float = typer.Option(0.85, help="Cosine similarity threshold for semantic dedup (0–1)."),
    embedding_model: str = typer.Option("all-MiniLM-L6-v2", help="Sentence transformer model for embeddings."),
) -> None:
    """Generate a classification dataset using Ollama."""
    from llm.ollama_client import OllamaClient
    from orchestration.runner import run_classification
    from tasks.classification import TaskSpec
    from validation.classification import validate

    label_list = [l.strip() for l in labels.split(",") if l.strip()]
    if len(label_list) < 2:
        console.print("[red]Error: provide at least 2 labels.[/red]")
        raise typer.Exit(1)

    spec = TaskSpec(
        name=name,
        type="classification",
        labels=label_list,
        batch_size=batch_size,
        total_samples=total,
        description=description,
    )

    llm = OllamaClient(model=model, base_url=ollama_url)

    console.print(f"\n[bold green]Dataset Generator[/bold green] — classification")
    console.print(f"  Task     : {name}")
    console.print(f"  Labels   : {label_list}")
    console.print(f"  Target   : {total} samples")
    console.print(f"  Batch    : {batch_size} × {workers} workers")
    console.print(f"  Model    : {model} @ {ollama_url}")
    console.print(f"  Output   : {output}\n")

    if semantic_dedup:
        console.print(f"  Sem. dedup: enabled (threshold={similarity_threshold}, model={embedding_model})\n")

    asyncio.run(run_classification(spec, llm, output, workers, semantic_dedup, similarity_threshold, embedding_model))

    console.print(f"\n[bold green]Done.[/bold green] Saved to [cyan]{output}[/cyan]")


@app.command("tool-call")
def tool_call(
    name: str = typer.Option(..., help="Task name."),
    tools: str = typer.Option(..., help="Path to tools JSON file or inline JSON string."),
    total: int = typer.Option(..., help="Total number of samples to generate."),
    description: str = typer.Option("", help="Optional task description for context."),
    batch_size: int = typer.Option(5, help="Samples requested per LLM call."),
    workers: int = typer.Option(2, help="Number of parallel LLM calls per round."),
    output: str = typer.Option("output.jsonl", help="Output JSONL file path."),
    model: str = typer.Option("mistral", help="Ollama model name."),
    ollama_url: str = typer.Option("http://localhost:11434", help="Ollama base URL."),
    semantic_dedup: bool = typer.Option(False, "--semantic-dedup/--no-semantic-dedup", help="Enable semantic deduplication via embeddings."),
    similarity_threshold: float = typer.Option(0.85, help="Cosine similarity threshold for semantic dedup (0–1)."),
    embedding_model: str = typer.Option("all-MiniLM-L6-v2", help="Sentence transformer model for embeddings."),
) -> None:
    """Generate a tool-calling / MCP dataset using Ollama."""
    from llm.ollama_client import OllamaClient
    from orchestration.runner import run_tool_calling
    from tasks.tool_calling import MCPTaskSpec, ToolSpec

    tools_path = Path(tools)
    if tools_path.exists():
        with open(tools_path) as f:
            tools_data = json.load(f)
    else:
        try:
            tools_data = json.loads(tools)
        except json.JSONDecodeError:
            console.print("[red]Error: --tools must be a valid file path or JSON string.[/red]")
            raise typer.Exit(1)

    if not isinstance(tools_data, list) or len(tools_data) == 0:
        console.print("[red]Error: tools must be a non-empty JSON array.[/red]")
        raise typer.Exit(1)

    tool_specs = [
        ToolSpec(
            name=t["name"],
            parameters=t.get("parameters", {}),
            description=t.get("description", ""),
        )
        for t in tools_data
    ]

    spec = MCPTaskSpec(
        name=name,
        tools=tool_specs,
        batch_size=batch_size,
        total_samples=total,
        description=description,
    )

    llm = OllamaClient(model=model, base_url=ollama_url)

    tool_names = [t.name for t in tool_specs]
    console.print(f"\n[bold green]Dataset Generator[/bold green] — tool calling")
    console.print(f"  Task     : {name}")
    console.print(f"  Tools    : {tool_names}")
    console.print(f"  Target   : {total} samples")
    console.print(f"  Batch    : {batch_size} × {workers} workers")
    console.print(f"  Model    : {model} @ {ollama_url}")
    console.print(f"  Output   : {output}\n")

    if semantic_dedup:
        console.print(f"  Sem. dedup: enabled (threshold={similarity_threshold}, model={embedding_model})\n")

    asyncio.run(run_tool_calling(spec, llm, output, workers, semantic_dedup, similarity_threshold, embedding_model))

    console.print(f"\n[bold green]Done.[/bold green] Saved to [cyan]{output}[/cyan]")


@app.command()
def sft(
    name: str = typer.Option(..., help="Task name."),
    topic: str = typer.Option(..., help="Topic or domain for the dataset (e.g. 'Python programming')."),
    total: int = typer.Option(..., help="Total number of samples to generate."),
    description: str = typer.Option("", help="Optional additional context for the model."),
    examples_file: str = typer.Option("", help="Optional path to a JSON file with few-shot examples."),
    min_response_len: int = typer.Option(50, help="Minimum response length in characters."),
    max_response_len: int = typer.Option(500, help="Maximum response length in characters."),
    batch_size: int = typer.Option(5, help="Samples requested per LLM call."),
    workers: int = typer.Option(2, help="Number of parallel LLM calls per round."),
    output: str = typer.Option("output.jsonl", help="Output JSONL file path."),
    model: str = typer.Option("mistral", help="Ollama model name."),
    ollama_url: str = typer.Option("http://localhost:11434", help="Ollama base URL."),
    semantic_dedup: bool = typer.Option(False, "--semantic-dedup/--no-semantic-dedup", help="Enable semantic deduplication via embeddings."),
    similarity_threshold: float = typer.Option(0.85, help="Cosine similarity threshold for semantic dedup (0–1)."),
    embedding_model: str = typer.Option("all-MiniLM-L6-v2", help="Sentence transformer model for embeddings."),
) -> None:
    """Generate an instruction-following (SFT) dataset using Ollama."""
    from llm.ollama_client import OllamaClient
    from orchestration.runner import run_sft
    from tasks.sft import SFTExample, SFTTaskSpec

    few_shot: list[SFTExample] = []
    if examples_file:
        examples_path = Path(examples_file)
        if not examples_path.exists():
            console.print(f"[red]Error: examples file not found: {examples_file}[/red]")
            raise typer.Exit(1)
        with open(examples_path) as f:
            raw = json.load(f)
        few_shot = [SFTExample(instruction=e["instruction"], response=e["response"]) for e in raw[:2]]

    spec = SFTTaskSpec(
        name=name,
        topic=topic,
        batch_size=batch_size,
        total_samples=total,
        description=description,
        examples=few_shot,
        min_response_len=min_response_len,
        max_response_len=max_response_len,
    )

    llm = OllamaClient(model=model, base_url=ollama_url)

    console.print(f"\n[bold green]Dataset Generator[/bold green] — SFT")
    console.print(f"  Task     : {name}")
    console.print(f"  Topic    : {topic}")
    console.print(f"  Target   : {total} samples")
    console.print(f"  Response : {min_response_len}–{max_response_len} chars")
    console.print(f"  Examples : {len(few_shot)} few-shot")
    console.print(f"  Batch    : {batch_size} × {workers} workers")
    console.print(f"  Model    : {model} @ {ollama_url}")
    console.print(f"  Output   : {output}")
    if semantic_dedup:
        console.print(f"  Sem. dedup: enabled (threshold={similarity_threshold}, model={embedding_model})")
    console.print()

    asyncio.run(run_sft(spec, llm, output, workers, semantic_dedup, similarity_threshold, embedding_model))

    console.print(f"\n[bold green]Done.[/bold green] Saved to [cyan]{output}[/cyan]")


@app.command()
def rlhf(
    name: str = typer.Option(..., help="Task name."),
    topic: str = typer.Option(..., help="Topic or domain (e.g. 'general knowledge')."),
    total: int = typer.Option(..., help="Total number of preference samples to generate."),
    description: str = typer.Option("", help="Optional additional context for the model."),
    batch_size: int = typer.Option(3, help="Prompts generated per pipeline round."),
    workers: int = typer.Option(2, help="Parallel pipeline rounds per loop iteration."),
    min_response_len: int = typer.Option(50, help="Minimum response length in characters."),
    max_response_len: int = typer.Option(400, help="Maximum response length in characters."),
    output: str = typer.Option("output.jsonl", help="Output JSONL file path."),
    model: str = typer.Option("mistral", help="Ollama model name (used for generation and judging)."),
    ollama_url: str = typer.Option("http://localhost:11434", help="Ollama base URL."),
    semantic_dedup: bool = typer.Option(False, "--semantic-dedup/--no-semantic-dedup", help="Enable semantic deduplication via embeddings."),
    similarity_threshold: float = typer.Option(0.85, help="Cosine similarity threshold for semantic dedup (0–1)."),
    embedding_model: str = typer.Option("all-MiniLM-L6-v2", help="Sentence transformer model for embeddings."),
) -> None:
    """Generate an RLHF preference dataset (prompt → chosen + rejected) using Ollama."""
    from llm.ollama_client import OllamaClient
    from orchestration.runner import run_rlhf
    from tasks.rlhf import RLHFTaskSpec

    spec = RLHFTaskSpec(
        name=name,
        topic=topic,
        batch_size=batch_size,
        total_samples=total,
        description=description,
        min_response_len=min_response_len,
        max_response_len=max_response_len,
    )

    llm = OllamaClient(model=model, base_url=ollama_url)

    console.print(f"\n[bold green]Dataset Generator[/bold green] — RLHF")
    console.print(f"  Task     : {name}")
    console.print(f"  Topic    : {topic}")
    console.print(f"  Target   : {total} preference pairs")
    console.print(f"  Response : {min_response_len}–{max_response_len} chars")
    console.print(f"  Batch    : {batch_size} prompts × {workers} workers")
    console.print(f"  Model    : {model} @ {ollama_url}")
    console.print(f"  Output   : {output}")
    if semantic_dedup:
        console.print(f"  Sem. dedup: enabled (threshold={similarity_threshold}, model={embedding_model})")
    console.print()

    asyncio.run(run_rlhf(spec, llm, output, workers, semantic_dedup, similarity_threshold, embedding_model))

    console.print(f"\n[bold green]Done.[/bold green] Saved to [cyan]{output}[/cyan]")


if __name__ == "__main__":
    app()
