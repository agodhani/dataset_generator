import asyncio

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn

from core.batch_generator import generate_batch
from core.prompt_compiler import (
    compile_classification_prompt,
    compile_rlhf_judge,
    compile_rlhf_prompt_generator,
    compile_rlhf_response_generator,
    compile_sft_prompt,
    compile_tool_calling_prompt,
)
from dedup.hash_index import HashIndex
from llm.base import LLMClient
from storage.jsonl_writer import JsonlWriter
from tasks.classification import TaskSpec
from tasks.rlhf import RLHFTaskSpec
from tasks.sft import SFTTaskSpec
from tasks.tool_calling import MCPTaskSpec
from validation.classification import validate
from validation.rlhf import validate_rlhf
from validation.sft import validate_sft
from validation.tool_calling import validate_tool_call

console = Console()
MAX_FAILED_ROUNDS = 10


async def run_classification(
    spec: TaskSpec,
    llm: LLMClient,
    output_path: str,
    num_workers: int = 2,
    semantic_dedup: bool = False,
    similarity_threshold: float = 0.85,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> None:
    hash_index = HashIndex()
    total_written = hash_index.load_from_file(output_path)
    writer = JsonlWriter(output_path)

    sem_index = None
    if semantic_dedup:
        from dedup.semantic_index import SemanticIndex
        console.print("[cyan]Loading semantic index...[/cyan]")
        sem_index = SemanticIndex(
            model_name=embedding_model,
            threshold=similarity_threshold,
            key_fn=lambda s: s.get("input", ""),
        )
        sem_index.load_from_file(output_path)

    if total_written > 0:
        console.print(f"[cyan]Resuming from {total_written} existing samples.[/cyan]")

    failed_rounds = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"[bold]{spec.name}[/bold]", total=spec.total_samples)
        progress.update(task, completed=total_written)

        while total_written < spec.total_samples:
            prompt = compile_classification_prompt(spec, spec.batch_size)
            worker_tasks = [generate_batch(llm, prompt) for _ in range(num_workers)]
            results = await asyncio.gather(*worker_tasks, return_exceptions=True)

            round_new = 0
            for batch in results:
                if total_written >= spec.total_samples:
                    break
                if isinstance(batch, Exception):
                    console.print(f"[yellow]Batch error: {batch}[/yellow]")
                    continue

                valid = []
                for s in batch:
                    if total_written + len(valid) >= spec.total_samples:
                        break
                    if not validate(s, spec.labels) or hash_index.is_duplicate(s):
                        continue
                    if sem_index is not None and sem_index.is_duplicate(s):
                        continue
                    hash_index.add(s)
                    if sem_index is not None:
                        sem_index.add(s)
                    valid.append(s)

                if valid:
                    writer.append_batch(valid)
                    total_written += len(valid)
                    round_new += len(valid)
                    progress.update(task, completed=total_written)

            if round_new == 0:
                failed_rounds += 1
                console.print(
                    f"[yellow]Round produced 0 valid samples "
                    f"({failed_rounds}/{MAX_FAILED_ROUNDS})[/yellow]"
                )
                if failed_rounds >= MAX_FAILED_ROUNDS:
                    console.print("[red]Too many failed rounds — stopping early.[/red]")
                    break
            else:
                failed_rounds = 0


async def run_tool_calling(
    spec: MCPTaskSpec,
    llm: LLMClient,
    output_path: str,
    num_workers: int = 2,
    semantic_dedup: bool = False,
    similarity_threshold: float = 0.85,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> None:
    def hash_key(sample: dict) -> str:
        return sample.get("user_input", "").strip().lower()

    hash_index = HashIndex(key_fn=hash_key)
    total_written = hash_index.load_from_file(output_path)
    writer = JsonlWriter(output_path)

    sem_index = None
    if semantic_dedup:
        from dedup.semantic_index import SemanticIndex
        console.print("[cyan]Loading semantic index...[/cyan]")
        sem_index = SemanticIndex(
            model_name=embedding_model,
            threshold=similarity_threshold,
            key_fn=lambda s: s.get("user_input", ""),
        )
        sem_index.load_from_file(output_path)

    if total_written > 0:
        console.print(f"[cyan]Resuming from {total_written} existing samples.[/cyan]")

    failed_rounds = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"[bold]{spec.name}[/bold]", total=spec.total_samples)
        progress.update(task, completed=total_written)

        while total_written < spec.total_samples:
            prompt = compile_tool_calling_prompt(spec, spec.batch_size)
            worker_tasks = [generate_batch(llm, prompt) for _ in range(num_workers)]
            results = await asyncio.gather(*worker_tasks, return_exceptions=True)

            round_new = 0
            for batch in results:
                if total_written >= spec.total_samples:
                    break
                if isinstance(batch, Exception):
                    console.print(f"[yellow]Batch error: {batch}[/yellow]")
                    continue

                valid = []
                for s in batch:
                    if total_written + len(valid) >= spec.total_samples:
                        break
                    if not validate_tool_call(s, spec) or hash_index.is_duplicate(s):
                        continue
                    if sem_index is not None and sem_index.is_duplicate(s):
                        continue
                    hash_index.add(s)
                    if sem_index is not None:
                        sem_index.add(s)
                    valid.append(s)

                if valid:
                    writer.append_batch(valid)
                    total_written += len(valid)
                    round_new += len(valid)
                    progress.update(task, completed=total_written)

            if round_new == 0:
                failed_rounds += 1
                console.print(
                    f"[yellow]Round produced 0 valid samples "
                    f"({failed_rounds}/{MAX_FAILED_ROUNDS})[/yellow]"
                )
                if failed_rounds >= MAX_FAILED_ROUNDS:
                    console.print("[red]Too many failed rounds — stopping early.[/red]")
                    break
            else:
                failed_rounds = 0


async def run_sft(
    spec: SFTTaskSpec,
    llm: LLMClient,
    output_path: str,
    num_workers: int = 2,
    semantic_dedup: bool = False,
    similarity_threshold: float = 0.85,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> None:
    def hash_key(sample: dict) -> str:
        return sample.get("instruction", "").strip().lower()

    hash_index = HashIndex(key_fn=hash_key)
    total_written = hash_index.load_from_file(output_path)
    writer = JsonlWriter(output_path)

    sem_index = None
    if semantic_dedup:
        from dedup.semantic_index import SemanticIndex
        console.print("[cyan]Loading semantic index...[/cyan]")
        sem_index = SemanticIndex(
            model_name=embedding_model,
            threshold=similarity_threshold,
            key_fn=lambda s: s.get("instruction", ""),
        )
        sem_index.load_from_file(output_path)

    if total_written > 0:
        console.print(f"[cyan]Resuming from {total_written} existing samples.[/cyan]")

    failed_rounds = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"[bold]{spec.name}[/bold]", total=spec.total_samples)
        progress.update(task, completed=total_written)

        while total_written < spec.total_samples:
            prompt = compile_sft_prompt(spec, spec.batch_size)
            worker_tasks = [generate_batch(llm, prompt) for _ in range(num_workers)]
            results = await asyncio.gather(*worker_tasks, return_exceptions=True)

            round_new = 0
            for batch in results:
                if total_written >= spec.total_samples:
                    break
                if isinstance(batch, Exception):
                    console.print(f"[yellow]Batch error: {batch}[/yellow]")
                    continue

                valid = []
                for s in batch:
                    if total_written + len(valid) >= spec.total_samples:
                        break
                    if not validate_sft(s, spec) or hash_index.is_duplicate(s):
                        continue
                    if sem_index is not None and sem_index.is_duplicate(s):
                        continue
                    hash_index.add(s)
                    if sem_index is not None:
                        sem_index.add(s)
                    valid.append(s)

                if valid:
                    writer.append_batch(valid)
                    total_written += len(valid)
                    round_new += len(valid)
                    progress.update(task, completed=total_written)

            if round_new == 0:
                failed_rounds += 1
                console.print(
                    f"[yellow]Round produced 0 valid samples "
                    f"({failed_rounds}/{MAX_FAILED_ROUNDS})[/yellow]"
                )
                if failed_rounds >= MAX_FAILED_ROUNDS:
                    console.print("[red]Too many failed rounds — stopping early.[/red]")
                    break
            else:
                failed_rounds = 0


async def run_rlhf(
    spec: RLHFTaskSpec,
    llm: LLMClient,
    output_path: str,
    num_workers: int = 2,
    semantic_dedup: bool = False,
    similarity_threshold: float = 0.85,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> None:
    def hash_key(sample: dict) -> str:
        return sample.get("prompt", "").strip().lower()

    hash_index = HashIndex(key_fn=hash_key)
    total_written = hash_index.load_from_file(output_path)
    writer = JsonlWriter(output_path)

    sem_index = None
    if semantic_dedup:
        from dedup.semantic_index import SemanticIndex
        console.print("[cyan]Loading semantic index...[/cyan]")
        sem_index = SemanticIndex(
            model_name=embedding_model,
            threshold=similarity_threshold,
            key_fn=lambda s: s.get("prompt", ""),
        )
        sem_index.load_from_file(output_path)

    if total_written > 0:
        console.print(f"[cyan]Resuming from {total_written} existing samples.[/cyan]")

    async def _pipeline() -> list[dict]:
        """One complete prompt → responses A+B → judge cycle."""
        # Step 1: generate prompts
        raw_prompts = await generate_batch(llm, compile_rlhf_prompt_generator(spec, spec.batch_size))
        prompts = [p for p in raw_prompts if isinstance(p, str) and p.strip()]
        if not prompts:
            return []

        # Step 2: generate two independent responses per prompt (parallel)
        resp_a_raw, resp_b_raw = await asyncio.gather(
            generate_batch(llm, compile_rlhf_response_generator(prompts, spec)),
            generate_batch(llm, compile_rlhf_response_generator(prompts, spec)),
        )
        resp_a = [r for r in resp_a_raw if isinstance(r, str) and r.strip()]
        resp_b = [r for r in resp_b_raw if isinstance(r, str) and r.strip()]

        n = min(len(prompts), len(resp_a), len(resp_b))
        if n == 0:
            return []
        triples = list(zip(prompts[:n], resp_a[:n], resp_b[:n]))

        # Step 3: judge
        judgments_raw = await generate_batch(llm, compile_rlhf_judge(triples, spec))
        judgments = [
            j.strip().upper() for j in judgments_raw
            if isinstance(j, str) and j.strip().upper() in ("A", "B")
        ]

        samples = []
        for i, (prompt_text, a, b) in enumerate(triples):
            if i >= len(judgments):
                break
            chosen, rejected = (a, b) if judgments[i] == "A" else (b, a)
            sample = {"prompt": prompt_text, "chosen": chosen, "rejected": rejected}
            if validate_rlhf(sample, spec):
                samples.append(sample)
        return samples

    failed_rounds = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"[bold]{spec.name}[/bold]", total=spec.total_samples)
        progress.update(task, completed=total_written)

        while total_written < spec.total_samples:
            pipeline_tasks = [_pipeline() for _ in range(num_workers)]
            all_results = await asyncio.gather(*pipeline_tasks, return_exceptions=True)

            round_new = 0
            for results in all_results:
                if total_written >= spec.total_samples:
                    break
                if isinstance(results, Exception):
                    console.print(f"[yellow]Pipeline error: {results}[/yellow]")
                    continue

                valid = []
                for sample in results:
                    if total_written + len(valid) >= spec.total_samples:
                        break
                    if hash_index.is_duplicate(sample):
                        continue
                    if sem_index is not None and sem_index.is_duplicate(sample):
                        continue
                    hash_index.add(sample)
                    if sem_index is not None:
                        sem_index.add(sample)
                    valid.append(sample)

                if valid:
                    writer.append_batch(valid)
                    total_written += len(valid)
                    round_new += len(valid)
                    progress.update(task, completed=total_written)

            if round_new == 0:
                failed_rounds += 1
                console.print(
                    f"[yellow]Round produced 0 valid samples "
                    f"({failed_rounds}/{MAX_FAILED_ROUNDS})[/yellow]"
                )
                if failed_rounds >= MAX_FAILED_ROUNDS:
                    console.print("[red]Too many failed rounds — stopping early.[/red]")
                    break
            else:
                failed_rounds = 0
