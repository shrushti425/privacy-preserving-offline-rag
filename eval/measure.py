#!/usr/bin/env python3
"""Run a reproducible, human-auditable benchmark for the local RAG pipeline.

Question CSV columns:
    question       Required question text.
    expected_answer  Required reference answer (retained for manual review).
    evidence       Optional source phrase expected in one of the top 3 chunks.
    id             Optional stable row identifier (otherwise generated).

Optional grades CSV columns:
    id,correct     Human grade for each generated answer (yes/no, true/false,
                   or 1/0). Accuracy is reported only for graded rows.

Example:
    python eval/measure.py --questions eval/questions.csv
    # Review eval/answers.csv, then record human grades and rerun:
    python eval/measure.py --questions eval/questions.csv --grades eval/grades.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import resource
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def read_questions(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Question set not found: {path}\n"
            "Create a CSV with question, expected_answer, and optional evidence/id columns."
        )
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"question", "expected_answer"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Question CSV is missing columns: {', '.join(sorted(missing))}")
        rows = []
        for number, row in enumerate(reader, start=1):
            question = (row.get("question") or "").strip()
            expected = (row.get("expected_answer") or "").strip()
            if not question or not expected:
                raise ValueError(f"Row {number + 1} needs question and expected_answer values.")
            row["id"] = (row.get("id") or f"q{number:03d}").strip()
            row["question"] = question
            row["expected_answer"] = expected
            row["evidence"] = (row.get("evidence") or "").strip()
            rows.append(row)
    if not rows:
        raise ValueError(f"Question set is empty: {path}")
    return rows


def read_grades(path: Path | None) -> dict[str, bool]:
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"Grade file not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"id", "correct"}.issubset(reader.fieldnames or []):
            raise ValueError("Grade CSV must contain id and correct columns.")
        grades = {}
        for row in reader:
            value = (row.get("correct") or "").strip().casefold()
            if value not in {"yes", "no", "true", "false", "1", "0"}:
                raise ValueError(f"Invalid correct grade for {row.get('id')!r}: {value!r}")
            grades[row["id"].strip()] = value in {"yes", "true", "1"}
    return grades


class TegraStatsSampler:
    """Sample board power on Jetson when tegrastats is installed."""

    _power_pattern = re.compile(r"(?:VDD_IN|POM_5V_IN)\s+(\d+(?:\.\d+)?)mW")

    def __init__(self) -> None:
        self.values_w: list[float] = []
        self.process: subprocess.Popen[str] | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        executable = shutil.which("tegrastats")
        if not executable:
            return
        try:
            self.process = subprocess.Popen(
                [executable, "--interval", "1000"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError:
            self.process = None
            return

        def collect() -> None:
            assert self.process and self.process.stdout
            for line in self.process.stdout:
                match = self._power_pattern.search(line)
                if match:
                    self.values_w.append(float(match.group(1)) / 1000.0)

        self.thread = threading.Thread(target=collect, daemon=True)
        self.thread.start()

    def stop(self) -> float | None:
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.thread:
            self.thread.join(timeout=2)
        return statistics.mean(self.values_w) if self.values_w else None


def peak_rss_gb() -> float:
    """Return this benchmark process's high-water RSS (not Ollama's RSS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux and Jetson report KiB.
    return peak / (1024**3) if sys.platform == "darwin" else peak / (1024**2)


def run_benchmark(args: argparse.Namespace) -> dict:
    questions = read_questions(args.questions)
    grades = read_grades(args.grades)

    try:
        from config import TOP_K
        from embeddings import embed_query
        from query import build_prompt
        from llm import generate_response
        from vector_store import query_documents
    except ImportError as error:
        raise RuntimeError(
            "Project dependencies are unavailable. Install requirements.txt and start Ollama."
        ) from error

    def run_one(row: dict[str, str]) -> dict:
        started = time.perf_counter()
        t0 = time.perf_counter()
        query_vector = embed_query(row["question"])
        embedding_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        contexts = query_documents(query_vector, n_results=TOP_K)
        retrieval_s = embedding_s + (time.perf_counter() - t0)

        t0 = time.perf_counter()
        answer = generate_response(build_prompt(contexts, row["question"]), args.model)
        generation_s = time.perf_counter() - t0
        total_s = time.perf_counter() - started

        evidence = normalized(row["evidence"])
        hit_at_3 = (
            any(evidence in normalized(chunk) for chunk in contexts[:3])
            if evidence
            else None
        )
        return {
            "id": row["id"],
            "question": row["question"],
            "expected_answer": row["expected_answer"],
            "answer": str(answer).strip(),
            "retrieval_latency_s": retrieval_s,
            "generation_latency_s": generation_s,
            "total_latency_s": total_s,
            "hit_at_3": hit_at_3,
            "manual_correct": grades.get(row["id"]),
            "retrieved_chunks": json.dumps(contexts, ensure_ascii=False),
        }

    # Warm up local embedding/LLM runtimes; warm-up is excluded from latency means.
    for row in questions[: max(1, args.warmup)]:
        run_one(row)

    power = TegraStatsSampler()
    power.start()
    results = [run_one(row) for row in questions]
    mean_power_w = power.stop()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(results[0])
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    graded = [row for row in results if row["manual_correct"] is not None]
    hit_rows = [row for row in results if row["hit_at_3"] is not None]
    summary = {
        "platform": platform.platform(),
        "model": args.model or "config.py default",
        "question_count": len(results),
        "warmup_queries_excluded": min(max(1, args.warmup), len(questions)),
        "mean_latency_s": statistics.mean(row["total_latency_s"] for row in results),
        "mean_retrieval_latency_s": statistics.mean(row["retrieval_latency_s"] for row in results),
        "mean_generation_latency_s": statistics.mean(row["generation_latency_s"] for row in results),
        "benchmark_process_peak_rss_gb": peak_rss_gb(),
        "mean_board_power_w": mean_power_w,
        "retrieval_hit_rate_at_3": (
            sum(bool(row["hit_at_3"]) for row in hit_rows) / len(hit_rows)
            if hit_rows
            else None
        ),
        "retrieval_questions_scored": len(hit_rows),
        "human_answer_accuracy": (
            sum(bool(row["manual_correct"]) for row in graded) / len(graded)
            if graded
            else None
        ),
        "human_graded_answers": len(graded),
        "results_csv": str(args.out),
        "notes": [
            "Peak RSS covers this Python process; an external Ollama server is excluded.",
            "Answer accuracy is reported only for IDs with human grades.",
            "Retrieval hit rate requires a nonempty evidence phrase in the question CSV.",
            "Board power is available only when tegrastats provides VDD_IN or POM_5V_IN samples.",
        ],
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=ROOT / "eval/questions.csv")
    parser.add_argument("--grades", type=Path, help="Optional CSV with id,correct human grades")
    parser.add_argument("--out", type=Path, default=ROOT / "eval/answers.csv")
    parser.add_argument("--summary", type=Path, default=ROOT / "eval/summary.json")
    parser.add_argument("--model", help="Optional Ollama model override")
    parser.add_argument("--warmup", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = run_benchmark(args)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Evaluation could not run: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
