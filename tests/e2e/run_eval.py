#!/usr/bin/env python3
"""L2 end-to-end evaluation harness for kaze-edge model packages.

Supports two execution modes and built-in progressive GSM8K grading (zero PyTorch):
  1. Offline batch (`--mode batch`):
     Invokes `kaze-edge run --prompts-jsonl <INPUT> --out-jsonl <OUTPUT> [--resume]`
     for deterministic, crash-resumable dataset evaluation without HTTP overhead.
  2. Live HTTP server (`--mode server`):
     Queries a running `kaze-edge serve` instance via OpenAI `/v1/chat/completions`,
     Anthropic `/v1/messages`, or optional `lm-eval` (`--lm-eval --tasks <list>`).

Progressive GSM8K bring-up ladder (`--dataset <gsm8k.jsonl>`):
  - Fast iteration:   `--limit 200`  (rapid debug loop catching template/norm/RoPE/MoE bugs)
  - Full acceptance:  `--limit 0`    (full test set, e.g. 1,319 items, vs published HF/vLLM/SGLang reference score)
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_GSM8K_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Put your final numeric answer after `#### ` on the last line.\n\n"
    "Question: {question}"
)

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d[\d,]*(?:\.\d+)?(?:/\d[\d,]*)?")
_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{\s*(-?\d[\d,]*(?:\.\d+)?)\s*\}\s*\{\s*(-?\d[\d,]*(?:\.\d+)?)\s*\}")
_FINAL_PHRASE_RE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|answer)\s*(?:is|=|:)?\s*[\$£€]?\s*(-?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)


def find_kaze_edge_bin(explicit: str = "") -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"`--kaze-edge-bin` not found: {explicit}")
        return p
    env_bin = os.environ.get("KAZE_EDGE_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    found = shutil.which("kaze-edge")
    if found:
        return Path(found)
    sibling = ROOT.parent / "kaze-edge" / "target" / "release" / "kaze-edge"
    if sibling.is_file():
        return sibling
    raise SystemExit(
        "Could not locate `kaze-edge` binary (set `KAZE_EDGE_BIN`, pass `--kaze-edge-bin`, or add to PATH)."
    )


def canonical_id_key(val: Any) -> str:
    return json.dumps(val, sort_keys=True, separators=(",", ":"))


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks before extracting final answers."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    # Handle truncated unclosed `<think>` if non-empty text precedes it.
    open_match = re.search(r"<think>", cleaned, flags=re.IGNORECASE)
    if open_match:
        prefix = cleaned[: open_match.start()].strip()
        if prefix:
            cleaned = prefix
    return cleaned.strip()


def extract_boxed_contents(text: str) -> list[str]:
    """Extract all `\\boxed{...}` payloads handling balanced nested braces."""
    results: list[str] = []
    idx = 0
    marker = "\\boxed{"
    while True:
        pos = text.find(marker, idx)
        if pos < 0:
            break
        start = pos + len(marker)
        depth = 1
        cur = start
        while cur < len(text) and depth > 0:
            ch = text[cur]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            cur += 1
        if depth == 0:
            results.append(text[start : cur - 1])
            idx = cur
        else:
            break
    return results


def parse_decimal(raw: str) -> Decimal | None:
    """Parse a normalized numeric token or simple fraction into a `Decimal`."""
    if not raw:
        return None
    s = raw.strip()
    frac_m = _FRAC_RE.search(s)
    if frac_m:
        num = parse_decimal(frac_m.group(1))
        den = parse_decimal(frac_m.group(2))
        if num is not None and den is not None and den != 0:
            return num / den
        return None
    s = s.replace(",", "").replace("$", "").replace("£", "").replace("€", "").strip()
    s = s.rstrip(".,;:!?%")
    if "/" in s:
        parts = s.split("/", 1)
        try:
            num = Decimal(parts[0].strip())
            den = Decimal(parts[1].strip())
            if den != 0:
                return num / den
        except InvalidOperation:
            return None
        return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def format_decimal(val: Decimal) -> str:
    norm = val.normalize()
    if norm == norm.to_integral_value():
        return str(int(norm))
    return format(norm, "f").rstrip("0").rstrip(".")


def extract_number_from_fragment(fragment: str, *, take_first: bool) -> str | None:
    frag = fragment.strip()
    frac_m = _FRAC_RE.search(frag)
    if frac_m:
        val = parse_decimal(frac_m.group(0))
        if val is not None:
            return format_decimal(val)
    matches = _NUM_RE.findall(frag)
    if not matches:
        return None
    candidate = matches[0] if take_first else matches[-1]
    val = parse_decimal(candidate)
    return format_decimal(val) if val is not None else None


def extract_gold_answer(raw: Any) -> str | None:
    """Extract canonical numeric ground truth from GSM8K `answer` / `gold` field."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    hashes = re.findall(r"####\s*([^\n]+)", text)
    if hashes:
        ans = extract_number_from_fragment(hashes[-1], take_first=True)
        if ans is not None:
            return ans
    return extract_number_from_fragment(text, take_first=False)


def extract_predicted_answer(text: str) -> str | None:
    """Extract canonical numeric prediction from model output."""
    cleaned = strip_thinking(text)
    if not cleaned:
        return None

    # 1. Standard GSM8K `#### <number>` delimiter
    hashes = re.findall(r"####\s*([^\n]+)", cleaned)
    if hashes:
        ans = extract_number_from_fragment(hashes[-1], take_first=True)
        if ans is not None:
            return ans

    # 2. LaTeX `\boxed{...}`
    boxed = extract_boxed_contents(cleaned)
    if boxed:
        ans = extract_number_from_fragment(boxed[-1], take_first=False)
        if ans is not None:
            return ans

    # 3. Explicit final-answer phrasing
    phrases = _FINAL_PHRASE_RE.findall(cleaned)
    if phrases:
        ans = extract_number_from_fragment(phrases[-1], take_first=True)
        if ans is not None:
            return ans

    # 4. Standard GSM8K fallback: final numeric literal in cleaned text
    return extract_number_from_fragment(cleaned, take_first=False)


def numbers_equal(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    p_val = parse_decimal(pred)
    g_val = parse_decimal(gold)
    if p_val is None or g_val is None:
        return False
    return abs(p_val - g_val) <= Decimal("1e-6")


def resolve_dataset_files(dataset_path: Path) -> list[Path]:
    """Resolve a dataset file (`.jsonl`/`.parquet`) or HF dataset directory to ordered shard files."""
    if dataset_path.is_file():
        return [dataset_path]
    if not dataset_path.is_dir():
        raise SystemExit(f"Dataset path not found: {dataset_path}")

    for base in (dataset_path / "main", dataset_path):
        if not base.is_dir():
            continue
        for pattern in ("test-*.parquet", "*.parquet", "test*.jsonl", "*.jsonl"):
            found = sorted(p for p in base.glob(pattern) if p.is_file())
            if found:
                return found

    raise SystemExit(
        f"No `.parquet` or `.jsonl` dataset files found under directory: {dataset_path}"
    )


def iter_dataset_rows(files: list[Path]) -> list[tuple[str, dict[str, Any]]]:
    """Read raw rows from `.jsonl` or `.parquet` shard files."""
    rows: list[tuple[str, dict[str, Any]]] = []
    for path in files:
        if path.suffix.lower() == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ModuleNotFoundError as exc:
                raise SystemExit(
                    f"Reading Parquet dataset `{path}` requires `pyarrow` "
                    "(run `uv sync --python 3.12` or `uv pip install -r pyproject.toml`)."
                ) from exc
            table = pq.read_table(path)
            for idx, obj in enumerate(table.to_pylist()):
                rows.append((f"{path}:{idx + 1}", obj))
        else:
            for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                line = line.strip()
                if not line:
                    continue
                rows.append((f"{path}:{idx + 1}", json.loads(line)))
    return rows


def load_gsm8k_dataset(
    dataset_path: Path,
    limit: int,
    template: str,
    raw_question: bool,
) -> list[dict[str, Any]]:
    """Load GSM8K records from `.jsonl`, `.parquet`, or a HF dataset directory."""
    files = resolve_dataset_files(dataset_path)
    raw_rows = iter_dataset_rows(files)

    items: list[dict[str, Any]] = []
    for loc, obj in raw_rows:
        rec_id = obj.get("id", len(items))

        if "prompt" in obj and obj["prompt"] is not None:
            prompt_text = str(obj["prompt"])
        elif "question" in obj and obj["question"] is not None:
            q_text = str(obj["question"]).strip()
            prompt_text = q_text if raw_question else template.format(question=q_text)
        else:
            raise SystemExit(f"{loc}: record must contain `question` or `prompt`")

        raw_gold = None
        for key in ("answer", "gold", "expected", "target"):
            if key in obj and obj[key] is not None:
                raw_gold = obj[key]
                break
        gold = extract_gold_answer(raw_gold)
        if gold is None:
            raise SystemExit(
                f"{loc}: could not parse numeric ground truth from `answer`/`gold`/`expected`/`target`"
            )

        items.append({"id": rec_id, "prompt": prompt_text, "gold": gold})
        if limit > 0 and len(items) >= limit:
            break

    if not items:
        raise SystemExit(f"Dataset is empty: {dataset_path}")
    return items


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def grade_dataset_records(
    dataset_items: list[dict[str, Any]],
    out_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Grade model outputs against GSM8K ground truth (ordered by dataset slice)."""
    by_id: dict[str, dict[str, Any]] = {}
    for rec in out_records:
        if "id" in rec:
            by_id[canonical_id_key(rec["id"])] = rec

    matched_records: list[dict[str, Any]] = []
    correct = 0
    extracted = 0
    sample_failures: list[dict[str, Any]] = []

    for item in dataset_items:
        key = canonical_id_key(item["id"])
        rec = by_id.get(key)
        if rec is None:
            if len(sample_failures) < 10:
                sample_failures.append(
                    {"id": item["id"], "gold": item["gold"], "pred": None, "finish_reason": "missing"}
                )
            continue

        matched_records.append(rec)
        gen_text = str(rec.get("generated_text", ""))
        pred = extract_predicted_answer(gen_text)
        if pred is not None:
            extracted += 1
        if numbers_equal(pred, item["gold"]):
            correct += 1
        elif len(sample_failures) < 10:
            tail = gen_text[-240:] if len(gen_text) > 240 else gen_text
            sample_failures.append(
                {
                    "id": item["id"],
                    "gold": item["gold"],
                    "pred": pred,
                    "finish_reason": rec.get("finish_reason", ""),
                    "decode_tokens": int(rec.get("decode_tokens", 0)),
                    "tail": tail,
                }
            )

    total = len(dataset_items)
    completed = len(matched_records)
    accuracy = (correct / total) if total > 0 else 0.0
    total_tok = sum(int(r.get("decode_tokens", 0)) for r in matched_records)
    tps_vals = [float(r["decode_tok_s"]) for r in matched_records if "decode_tok_s" in r]
    mean_tps = (sum(tps_vals) / len(tps_vals)) if tps_vals else 0.0
    acc_vals = [float(r["mean_accept_len"]) for r in matched_records if float(r.get("mean_accept_len", 0.0)) > 0.0]
    mean_accept = (sum(acc_vals) / len(acc_vals)) if acc_vals else 0.0

    metrics: dict[str, Any] = {
        "dataset": "gsm8k",
        "total": total,
        "completed": completed,
        "correct": correct,
        "extracted": extracted,
        "accuracy": round(accuracy, 4),
        "accuracy_pct": round(accuracy * 100.0, 2),
        "total_decode_tokens": total_tok,
        "mean_decode_tok_s": round(mean_tps, 2),
        "sample_failures": sample_failures,
    }
    if mean_accept > 0.0:
        metrics["mean_accept_len"] = round(mean_accept, 3)
    return metrics


def prepare_batch_prompts_file(
    args: argparse.Namespace,
    out_jsonl: Path,
    dataset_items: list[dict[str, Any]] | None,
) -> Path:
    """Create or locate the prompts JSONL consumed by `kaze-edge run --prompts-jsonl`."""
    if dataset_items is not None:
        prompts_path = out_jsonl.with_name(f"{out_jsonl.stem}.prompts.jsonl")
        with prompts_path.open("w", encoding="utf-8") as fout:
            for item in dataset_items:
                rec: dict[str, Any] = {"id": item["id"], "prompt": item["prompt"]}
                if args.system is not None:
                    rec["system"] = args.system
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return prompts_path

    if args.prompts_jsonl is None:
        raise SystemExit("`--mode batch` requires `--dataset <gsm8k.jsonl>` or `--prompts-jsonl <path>`.")
    if not args.prompts_jsonl.is_file():
        raise SystemExit(f"Input JSONL not found: {args.prompts_jsonl}")

    if args.limit > 0:
        lines = [ln for ln in args.prompts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        sliced = lines[: args.limit]
        prompts_path = out_jsonl.with_name(f"{out_jsonl.stem}.prompts.jsonl")
        prompts_path.write_text("\n".join(sliced) + "\n", encoding="utf-8")
        return prompts_path

    return args.prompts_jsonl


def run_batch_mode(args: argparse.Namespace) -> dict[str, Any]:
    out_jsonl = args.out_jsonl or args.out.with_suffix(".jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    dataset_items: list[dict[str, Any]] | None = None
    if args.dataset is not None:
        dataset_items = load_gsm8k_dataset(
            args.dataset,
            limit=args.limit,
            template=args.prompt_template,
            raw_question=args.raw_question,
        )

    t0 = time.monotonic()
    if not args.score_only:
        prompts_path = prepare_batch_prompts_file(args, out_jsonl, dataset_items)

        # Sensible deterministic defaults for GSM8K dataset runs when not explicitly overridden.
        max_tokens = args.max_tokens if args.max_tokens is not None else (1024 if dataset_items is not None else None)
        temperature = (
            args.temperature if args.temperature is not None else (0.0 if dataset_items is not None else None)
        )

        kaze_edge = find_kaze_edge_bin(args.kaze_edge_bin)
        cmd: list[str] = [str(kaze_edge)]
        if args.config is not None:
            cmd.extend(["--config", str(args.config)])
        if args.target is not None:
            cmd.extend(["--target", args.target])
        cmd.extend(["run", "--prompts-jsonl", str(prompts_path), "--out-jsonl", str(out_jsonl)])

        if args.resume:
            cmd.append("--resume")
        if args.chat:
            cmd.append("--chat")
        if args.no_think:
            cmd.append("--no-think")
        if args.speculative:
            cmd.append("--speculative")
        for flag, val in (
            ("--manifest", args.manifest),
            ("--kernels", args.kernels),
            ("--weights", args.weights),
            ("--draft-weights", args.draft_weights),
            ("--kew-cache", args.kew_cache),
            ("--tokenizer", args.tokenizer),
            ("--machine", args.machine),
            ("--gpu", args.gpu),
            ("--ram-budget", args.ram_budget),
            ("--nvme-dir", args.nvme_dir),
            ("--system", args.system if dataset_items is None else None),
            ("--steps", max_tokens),
            ("--temperature", temperature),
            ("--seed", args.seed),
        ):
            if val is not None:
                cmd.extend([flag, str(val)])

        print("Running:", " ".join(cmd), file=sys.stderr)
        subprocess.run(cmd, cwd=ROOT, check=True)
    elif dataset_items is None:
        raise SystemExit("`--score-only` requires `--dataset <gsm8k.jsonl>` and an existing `--out-jsonl`.")

    elapsed_s = round(time.monotonic() - t0, 2)
    records = load_jsonl_records(out_jsonl)

    if dataset_items is not None:
        summary: dict[str, Any] = {
            "mode": "batch",
            "dataset_path": str(args.dataset),
            "limit": args.limit,
            "out_jsonl": str(out_jsonl),
            "elapsed_s": elapsed_s,
            **grade_dataset_records(dataset_items, records),
        }
    else:
        total_tok = sum(int(r.get("decode_tokens", 0)) for r in records)
        mean_tps = (
            sum(float(r.get("decode_tok_s", 0.0)) for r in records) / len(records)
            if records
            else 0.0
        )
        summary = {
            "mode": "batch",
            "prompts_jsonl": str(args.prompts_jsonl),
            "limit": args.limit,
            "out_jsonl": str(out_jsonl),
            "completed": len(records),
            "total_decode_tokens": total_tok,
            "mean_decode_tok_s": round(mean_tps, 2),
            "elapsed_s": elapsed_s,
        }

    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_server_mode(args: argparse.Namespace) -> dict[str, Any]:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base_url = args.url.rstrip("/")

    if args.lm_eval:
        if not shutil.which("lm_eval"):
            raise SystemExit("`lm_eval` not found on PATH; install optional `lm-eval` (`uv pip install 'lm-eval>=0.4'`).")
        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/v1/chat/completions"
        model_args = (
            f"model={args.model},base_url={endpoint},"
            f"num_concurrent={args.concurrent},tokenized_requests=False"
        )
        cmd = [
            "lm_eval",
            "--model",
            "local-chat-completions",
            "--model_args",
            model_args,
            "--tasks",
            args.tasks,
            "--num_fewshot",
            str(args.num_fewshot),
            "--apply_chat_template",
            "--output_path",
            str(args.out),
        ]
        if args.limit > 0:
            cmd.extend(["--limit", str(args.limit)])
        print("Running:", " ".join(cmd), file=sys.stderr)
        subprocess.run(cmd, cwd=ROOT, check=True)
        return {"mode": "server", "lm_eval": True, "out": str(args.out)}

    dataset_items: list[dict[str, Any]] | None = None
    prompts: list[dict[str, Any]]
    if args.dataset is not None:
        dataset_items = load_gsm8k_dataset(
            args.dataset,
            limit=args.limit,
            template=args.prompt_template,
            raw_question=args.raw_question,
        )
        prompts = [{"id": it["id"], "prompt": it["prompt"]} for it in dataset_items]
    elif args.prompts_jsonl is not None:
        if not args.prompts_jsonl.is_file():
            raise SystemExit(f"Input JSONL not found: {args.prompts_jsonl}")
        prompts = load_jsonl_records(args.prompts_jsonl)
        if args.limit > 0:
            prompts = prompts[: args.limit]
    else:
        raise SystemExit("`--mode server` requires `--dataset <gsm8k.jsonl>`, `--prompts-jsonl <path>`, or `--lm-eval`.")

    out_jsonl = args.out_jsonl or args.out.with_suffix(".jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    existing_records = load_jsonl_records(out_jsonl) if (args.resume or args.score_only) else []
    done_ids = {canonical_id_key(r["id"]) for r in existing_records if "id" in r}

    t0 = time.monotonic()
    if not args.score_only:
        default_max_toks = args.max_tokens if args.max_tokens is not None else (1024 if dataset_items else 128)
        default_temp = args.temperature if args.temperature is not None else 0.0
        mode_flag = "a" if args.resume and out_jsonl.is_file() else "w"
        with out_jsonl.open(mode_flag, encoding="utf-8") as fout:
            for idx, item in enumerate(prompts):
                rec_id = item.get("id", idx)
                if args.resume and canonical_id_key(rec_id) in done_ids:
                    continue
                text = str(item["prompt"])
                max_toks = int(item.get("max_tokens", default_max_toks))
                temp = float(item.get("temperature", default_temp))

                if args.api == "anthropic":
                    endpoint = base_url if base_url.endswith("/v1/messages") else f"{base_url}/v1/messages"
                    headers = {
                        "Content-Type": "application/json",
                        "anthropic-version": "2023-06-01",
                    }
                    payload: dict[str, Any] = {
                        "model": args.model,
                        "max_tokens": max_toks,
                        "temperature": temp,
                        "messages": [{"role": "user", "content": text}],
                    }
                    if args.system:
                        payload["system"] = args.system
                    resp = post_json(endpoint, payload, headers, timeout=args.timeout)
                    blocks = resp.get("content", [])
                    generated_text = "".join(
                        str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"
                    )
                    finish_reason = str(resp.get("stop_reason", ""))
                    decode_tokens = int(resp.get("usage", {}).get("output_tokens", 0))
                else:
                    endpoint = (
                        base_url if base_url.endswith("/v1/chat/completions") else f"{base_url}/v1/chat/completions"
                    )
                    headers = {"Content-Type": "application/json"}
                    messages: list[dict[str, str]] = []
                    if args.system:
                        messages.append({"role": "system", "content": args.system})
                    messages.append({"role": "user", "content": text})
                    payload = {
                        "model": args.model,
                        "max_tokens": max_toks,
                        "temperature": temp,
                        "messages": messages,
                    }
                    resp = post_json(endpoint, payload, headers, timeout=args.timeout)
                    choices = resp.get("choices", [])
                    msg = choices[0].get("message", {}) if choices else {}
                    generated_text = str(msg.get("content", ""))
                    finish_reason = str(choices[0].get("finish_reason", "")) if choices else ""
                    decode_tokens = int(resp.get("usage", {}).get("completion_tokens", 0))

                rec = {
                    "id": rec_id,
                    "generated_text": generated_text,
                    "finish_reason": finish_reason,
                    "decode_tokens": decode_tokens,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    elapsed_s = round(time.monotonic() - t0, 2)
    records = load_jsonl_records(out_jsonl)

    if dataset_items is not None:
        summary: dict[str, Any] = {
            "mode": "server",
            "api": args.api,
            "url": base_url,
            "model": args.model,
            "dataset_path": str(args.dataset),
            "limit": args.limit,
            "out_jsonl": str(out_jsonl),
            "elapsed_s": elapsed_s,
            **grade_dataset_records(dataset_items, records),
        }
    else:
        summary = {
            "mode": "server",
            "api": args.api,
            "url": base_url,
            "model": args.model,
            "limit": args.limit,
            "completed": len(records),
            "out_jsonl": str(out_jsonl),
            "elapsed_s": elapsed_s,
        }

    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Level 2 evaluation runner with built-in progressive GSM8K grading (offline batch or live server)."
    )
    ap.add_argument("--mode", choices=("batch", "server"), default="batch", help="Execution mode")
    ap.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="GSM8K dataset path (`.jsonl`, `.parquet`, or HF dataset directory) for built-in accuracy grading",
    )
    ap.add_argument("--prompts-jsonl", type=Path, default=None, help="Raw input prompts JSONL file")
    ap.add_argument("--out-jsonl", type=Path, default=None, help="Output generations JSONL file")
    ap.add_argument("--out", type=Path, default=Path("results/eval.json"), help="Summary JSON output path")
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate first N items (0 = full dataset; e.g. 200 for fast iteration, 0 for full acceptance)",
    )
    ap.add_argument(
        "--prompt-template",
        default=DEFAULT_GSM8K_TEMPLATE,
        help="Format string with `{question}` when converting GSM8K `question` fields",
    )
    ap.add_argument(
        "--raw-question",
        action="store_true",
        help="Send dataset `question` verbatim without wrapping in `--prompt-template`",
    )
    ap.add_argument("--system", default=None, help="Optional system prompt")
    ap.add_argument("--resume", action="store_true", help="Resume interrupted run skipping completed IDs")
    ap.add_argument(
        "--score-only",
        action="store_true",
        help="Grade existing `--out-jsonl` against `--dataset` without running inference",
    )
    ap.add_argument(
        "--min-accuracy",
        type=float,
        default=None,
        help="Optional accuracy floor in [0.0, 1.0]; exit non-zero if accuracy < min-accuracy",
    )
    ap.add_argument("--chat", action="store_true", help="Apply HF chat template in batch mode")
    ap.add_argument("--no-think", action="store_true", help="Disable thinking tags in batch mode")
    ap.add_argument("--speculative", action="store_true", help="Enable speculative decoding in batch mode")
    ap.add_argument("--config", type=Path, default=None, help="Optional kaze-edge.toml path")
    ap.add_argument("--target", default=None, help="Optional target name in kaze-edge.toml")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional manifest JSON path")
    ap.add_argument("--kernels", type=Path, default=None, help="Optional kernels directory")
    ap.add_argument("--weights", type=Path, default=None, help="Optional weights directory")
    ap.add_argument("--draft-weights", type=Path, default=None, help="Optional draft weights directory")
    ap.add_argument("--kew-cache", type=Path, default=None, help="Optional .kew cache directory")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional tokenizer directory")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA device index")
    ap.add_argument("--ram-budget", default=None, help="Optional host RAM budget (e.g. 48G)")
    ap.add_argument("--nvme-dir", type=Path, default=None, help="Optional NVMe scratch directory")
    ap.add_argument("--max-tokens", type=int, default=None, help="Max decode tokens per prompt (default 1024 for --dataset)")
    ap.add_argument("--temperature", type=float, default=None, help="Sampling temperature (0 = greedy)")
    ap.add_argument("--seed", type=int, default=None, help="Sampling seed")
    ap.add_argument("--kaze-edge-bin", default="", help="Optional path to `kaze-edge` binary")
    # Server mode options
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of `kaze-edge serve`")
    ap.add_argument("--api", choices=("openai", "anthropic"), default="openai", help="HTTP endpoint schema")
    ap.add_argument("--model", default="default", help="Model name sent to server API")
    ap.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds")
    ap.add_argument("--lm-eval", action="store_true", help="Delegate to optional `lm_eval` against OpenAI endpoint")
    ap.add_argument("--tasks", default="gsm8k", help="lm-eval task list")
    ap.add_argument("--num-fewshot", type=int, default=8, help="lm-eval few-shot count")
    ap.add_argument("--concurrent", type=int, default=1, help="Concurrent HTTP requests for lm-eval")
    args = ap.parse_args()

    summary = run_batch_mode(args) if args.mode == "batch" else run_server_mode(args)

    if args.min_accuracy is not None and "accuracy" in summary:
        acc = float(summary["accuracy"])
        if acc < args.min_accuracy:
            raise SystemExit(
                f"GSM8K accuracy {acc:.4f} ({summary['correct']}/{summary['total']}) "
                f"is below --min-accuracy {args.min_accuracy:.4f}"
            )


if __name__ == "__main__":
    main()
