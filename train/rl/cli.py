"""GRPO with TRL on the extended schema-extraction format (train/examples/answer_format.py), rewarded by train/rl/reward.py.

    # 1. build the RL data once: masked + rotated + degraded pages, with the state of every field (runs OCR, slow)
    python -m train.rl build --root data/export/unverified --out data/rl --samples-per-document 4

    # 2. check the risks of the run (add --processor and --with-model when the files / weights are there)
    python -m train.rl check --data data/rl

    # score a checkpoint on pages it did not train on (build data/rl_val once, with --split val, and keep it)
    python -m train.rl eval --data data/rl_val --checkpoint X.pt --config config/train_a100.yaml --out eval/sft

    # 3. train from the SFT checkpoint
    python -m train.rl train --data data/rl --sft-checkpoint checkpoints/lora_run/final_0000612.pt --out-dir checkpoints/rl

Curriculum (easy to hard): build two folders (`--level soft --p-degrade 0.3`, then `--level strong --p-degrade 0.8`)
and run `train` on the first, then on the second with `--sft-checkpoint` pointing at the first run's checkpoint.

STATUS: written against the TRL GRPO documentation and not run. The parts most likely to need adjusting for the
installed TRL version are marked `# TRL:`. The wiring to the DeepSeek-OCR-2 model assumes its Hugging Face processor
(`AutoProcessor`) builds the same image inputs the model accepts for generation; the SFT code builds them with its own
transform (train/processors), so this is the first thing to check on the first run.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import html
import json
import logging
import multiprocessing
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from corpus.progress import Progress

from ..evaluation.scoring import schema_from_prompt, suspicious_reference
from ..training.hub import state_name
from ..training.metrics import HistoryLog
from .data import OCR_MODELS, build_example, configure_ocr, fetch_ocr_models, rapidocr_lines, rapidocr_text, require_cuda_ocr
from .reward import RewardConfig, history_metrics, score_rl

log = logging.getLogger("train.rl")

DEFAULT_MODEL = "deepseek-community/DeepSeek-OCR-2"
JSON_COLUMNS = ("spec", "states", "tags", "prompt_schema", "damaged")      # dicts are stored as JSON strings (Arrow-safe)


# ---- the data -------------------------------------------------------------------------------------------

def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)[:120]


def eligible_anchors(record: dict[str, Any]) -> dict[str, str]:
    """{label path: the text as printed on the page} for the fields it is safe to mask: extracted with high confidence.
    Paths are `section.name`, as `flatten` names them; the printed text is `raw_value` (what OCR will see)."""
    return {f"{f['section']}.{f['name']}": str(f.get("raw_value") or "") for f in record.get("fields", [])
            if f.get("status") == "extracted" and f.get("confidence") == "high" and f.get("raw_value")}


def build_row(n: int, item: dict[str, Any], out_dir: Path, ocr_lines: Callable = rapidocr_lines,
              ocr_text: Callable = rapidocr_text, level: str = "strong", p_degrade: float = 0.8, seed: int = 0,
              p_clean: float = 0.25, eligible: Callable[[str], Any] | None = None,
              stats: collections.Counter | None = None) -> dict[str, Any] | None:
    """The row of item number `n`, its image saved under `out_dir`/images, or None when the item is not usable.
    Everything random is seeded by `n` and the item, so the order the rows are built in does not matter."""
    schema = schema_from_prompt(item["prompt"])
    if len(item["images"]) != 1 or schema is None or suspicious_reference(item["label"]):
        return None
    example = build_example(item, random.Random(f"{seed}:{n}:{item['id']}"), ocr_lines, ocr_text,
                            level=level, p_degrade=p_degrade, p_clean=p_clean,
                            eligible=eligible(item["id"]) if eligible else None, stats=stats)
    # `n` is part of the name: several draws of one document can share an id, and each has its own masked page
    image_rel = f"images/{n:06d}_{safe_name(item['id'])}.png"
    example["images"][0].save(out_dir / image_rel)
    wrapped = schema_from_prompt(example["prompt"])
    return {"id": item["id"], "prompt": example["prompt"], "image": image_rel,
            "reference": example["reference"], "upright": float(example["upright"]),
            "base_schema": json.dumps(schema),
            "spec": json.dumps(example["spec"]), "states": json.dumps(example["states"]),
            "tags": json.dumps(example["tags"]), "prompt_schema": json.dumps(wrapped),
            "damaged": json.dumps(example["damaged"])}


def build_rows(items: Iterable[dict[str, Any]], out_dir: Path, ocr_lines: Callable = rapidocr_lines,
               ocr_text: Callable = rapidocr_text, level: str = "strong", p_degrade: float = 0.8,
               seed: int = 0, p_clean: float = 0.25, eligible: Callable[[str], Any] | None = None,
               stats: collections.Counter | None = None) -> list[dict[str, Any]]:
    """One row per usable item: the image is saved, the reward's metadata is stored next to the prompt.
    Multi-page items, items without a JSON schema in the prompt, and implausible references are left out.
    `eligible(item_id)` gives the fields that may be masked (see `eligible_anchors`); `stats` counts what the OCR
    guards did (see rl_data.build_example)."""
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    rows = (build_row(n, item, out_dir, ocr_lines, ocr_text, level, p_degrade, seed, p_clean, eligible, stats)
            for n, item in enumerate(items))
    return [row for row in rows if row is not None]


def cached_by_page(ocr_lines: Callable, size: int = 8) -> Callable:
    """Remembers the OCR of the last few pages: every draw of a document starts from the same original page."""
    seen: collections.OrderedDict = collections.OrderedDict()

    def lines(image: Any) -> list[dict[str, Any]]:
        key = (image.size, hashlib.sha1(image.tobytes()).digest())
        if key not in seen:
            seen[key] = ocr_lines(image)
            if len(seen) > size:
                seen.popitem(last=False)
        return seen[key]

    return lines


class RowBuilder:
    """Builds the rows of a dataset by index, in this process or in a worker."""

    def __init__(self, dataset: Any, out_dir: Path, options: dict[str, Any]) -> None:
        self.dataset, self.out_dir, self.options = dataset, out_dir, options
        records = {record["id"]: record for record in getattr(dataset, "records", [])}
        self.eligible = lambda item_id: eligible_anchors(records.get(item_id.split("#")[0], {}))
        self.ocr_lines = cached_by_page(rapidocr_lines)

    def __call__(self, indices: list[int]) -> tuple[list[tuple[int, dict | None]], collections.Counter]:
        stats: collections.Counter = collections.Counter()
        rows = [(n, build_row(n, self.dataset[n], self.out_dir, self.ocr_lines, rapidocr_text,
                              eligible=self.eligible, stats=stats, **self.options)) for n in indices]
        return rows, stats


_WORKER: RowBuilder | None = None


def _start_worker(dataset: Any, out_dir: Path, options: dict, ocr: dict, counter: Any, gpus: int) -> None:
    global _WORKER
    import cv2
    cv2.setNumThreads(1)                                           # the processes are the parallelism
    with counter.get_lock():
        number = counter.value
        counter.value += 1
    configure_ocr(**ocr, device_id=number % max(1, gpus))          # workers take the GPUs in turn
    _WORKER = RowBuilder(dataset, out_dir, options)


def _work(indices: list[int]):
    return _WORKER(indices)


def available_cpus() -> int:
    """The CPUs this process may run on. In a container `os.cpu_count()` can report the whole host."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def default_workers(device: str, gpus: int) -> int:
    return max(1, min(available_cpus(), 2 * gpus if device == "cuda" else 8))


def build_dataset_rows(dataset: Any, out_dir: Path, options: dict[str, Any], workers: int = 1,
                       ocr: dict[str, Any] | None = None, gpus: int = 1,
                       stats: collections.Counter | None = None,
                       shard: tuple[int, int] | None = None) -> list[dict[str, Any]]:
    """`build_rows` over a whole dataset, with `workers` processes. The draws of one document stay together, so
    its page is read only once, and the rows come back in dataset order whatever the number of workers.
    `shard` (i, n) builds only every n-th document starting at the i-th; the n shards together are the whole build."""
    stats = collections.Counter() if stats is None else stats
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    documents = max(1, len(getattr(dataset, "records", [])) or len(dataset))
    groups = [group for start in range(documents) if (group := list(range(start, len(dataset), documents)))]
    if shard is not None:
        groups = groups[shard[0]::shard[1]]
    ocr = ocr or {}
    rows: dict[int, dict] = {}
    workers = min(workers, len(groups))                            # no idle processes for a small set
    pool = None
    try:
        if workers > 1:
            fetch_ocr_models(ocr.get("model", "small"))
            context = multiprocessing.get_context("spawn")         # onnxruntime and CUDA do not survive a fork
            threads = ocr.get("threads") or max(1, available_cpus() // workers)
            pool = context.Pool(workers, initializer=_start_worker, initargs=(
                dataset, out_dir, options, {**ocr, "threads": threads}, context.Value("i", 0), gpus))
            results = pool.imap_unordered(_work, groups)
        else:
            configure_ocr(**ocr)
            results = map(RowBuilder(dataset, out_dir, options), groups)
        with Progress(total=sum(map(len, groups)), desc="building RL data", unit="example") as bar:
            for built, counted in results:
                stats.update(counted)
                rows.update({n: row for n, row in built if row is not None})
                bar.update(len(built))
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    return [rows[n] for n in sorted(rows)]


def write_rows(rows: list[dict[str, Any]], out_dir: Path, path: Path | None = None) -> Path:
    path = path or out_dir / "rl.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def part_paths(out_dir: Path, shard: int) -> tuple[Path, Path]:
    """The rows and the OCR counts one shard of a build writes."""
    return out_dir / f"rl.part-{shard:03d}.jsonl", out_dir / f"{Path(STATS_FILE).stem}.part-{shard:03d}.json"


def merge_parts(out_dir: Path, shards: int) -> tuple[list[dict[str, Any]], collections.Counter]:
    """Joins the parts of a sharded build into what an unsharded one writes. `rl.jsonl` is written last, so its
    presence still means the data is complete."""
    parts = [part_paths(out_dir, i) for i in range(shards)]
    missing = [path.name for pair in parts for path in pair if not path.exists()]
    if missing:
        raise FileNotFoundError(f"unfinished build, missing in {out_dir}: {', '.join(missing)}")
    rows: list[dict[str, Any]] = []
    stats: collections.Counter = collections.Counter()
    for rows_path, stats_path in parts:
        with rows_path.open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
        stats.update(json.loads(stats_path.read_text(encoding="utf-8")))
    rows.sort(key=lambda row: row["image"])                    # the name starts with the example's number
    _write_stats(stats, out_dir / STATS_FILE)
    write_rows(rows, out_dir)
    for pair in parts:
        for path in pair:
            path.unlink()
    return rows, stats


def _write_stats(stats: collections.Counter, path: Path) -> None:
    path.write_text(json.dumps(dict(stats), indent=2, sort_keys=True), encoding="utf-8")


def load_rows(data_dir: Path) -> list[dict[str, Any]]:
    with (data_dir / "rl.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def to_dataset_row(row: dict[str, Any], data_dir: Path) -> dict[str, Any]:
    """The row TRL reads: a conversational `prompt` with an image placeholder, the `image`, and every other column
    forwarded to the reward function as a keyword argument."""
    out = {k: v for k, v in row.items() if k not in ("prompt", "image", "id")}
    out["prompt"] = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["prompt"]}]}]
    out["image"] = str(data_dir / row["image"])
    return out


# ---- the reward ----------------------------------------------------------------------------------------

def completion_text(completion: Any) -> str:
    """A completion as TRL hands it over: a string, or a list of chat messages (the answer is the last one)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        content = completion[-1].get("content", "")
        if isinstance(content, list):                           # [{"type": "text", "text": ...}]
            return "".join(part.get("text", "") for part in content if isinstance(part, dict))
        return str(content)
    return ""


def _load(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) and value else None


def score_batch(completions: Any, columns: dict[str, Any], cfg: RewardConfig | None = None) -> list[dict[str, Any]]:
    """`score_rl` for every completion, each with its own row of the dataset columns (they arrive as lists)."""
    return [score_rl(completion_text(completion), columns["reference"][i], _load(columns["spec"][i]),
                     states=_load(columns["states"][i]) or {}, upright=columns["upright"][i],
                     tags=_load(columns["tags"][i]) or {}, prompt_schema=_load(columns["prompt_schema"][i]),
                     damaged=(_load(columns["damaged"][i]) or []) if "damaged" in columns else [], cfg=cfg)
            for i, completion in enumerate(completions or [])]


def reward_function(prompts=None, completions=None, **columns) -> list[float]:  # TRL: reward_funcs signature
    """The reward of every completion. The dataset columns arrive as lists, one entry per completion."""
    return [r["total"] for r in score_batch(completions, columns)]


def reward_function_for(cfg: RewardConfig) -> Callable[..., list[float]]:
    """`reward_function` with the hyper-parameters of `cfg`."""
    def reward(prompts=None, completions=None, **columns) -> list[float]:
        return [r["total"] for r in score_batch(completions, columns, cfg)]
    reward.__name__ = "reward_rl"
    return reward


def reward_config(args: argparse.Namespace) -> RewardConfig:
    """The reward's hyper-parameters: `--reward-config` (a YAML file), else the defaults."""
    return RewardConfig.load(getattr(args, "reward_config", None))


class RewardTracker:
    """The reward function that also remembers every component of every score, so the report can draw each one on its
    own and hold the total against measures it does not pay for (exact accuracy, invented values, nulls on readable
    fields). `drain()` returns the series for the steps since the last call and starts over."""

    __name__ = "reward_rl"                                         # TRL logs the mean reward under this name

    def __init__(self, cfg: RewardConfig | None = None) -> None:
        self.cfg = cfg
        self.rows: list[dict[str, Any]] = []

    def __call__(self, prompts=None, completions=None, **columns) -> list[float]:
        results = score_batch(completions, columns, self.cfg)
        self.rows.extend(results)
        return [r["total"] for r in results]

    def drain(self) -> dict[str, float]:
        metrics, self.rows = history_metrics(self.rows, self.cfg or RewardConfig()), []
        return metrics


class RLCheckpointRecorder:
    """What happens at TRL's log and save events: the numbers go to the history, and every save gets the RL metrics
    report (with the reward components, the hacking watch and the rest) and its own folder in the Hub repo. A failure
    here only costs the report or the upload, never the run."""

    def __init__(self, out_dir: str | Path, prefix: str = "rl", tracker: RewardTracker | None = None, hub: Any = None,
                 run_config: dict[str, Any] | None = None, reports: bool = True, save_adapter: Callable | None = None,
                 lineage: Callable[[], list] | None = None, initial_step: int = 0, scalars: Any = None) -> None:
        self.out_dir, self.prefix, self.tracker, self.hub = Path(out_dir), prefix, tracker, hub
        self.scalars = scalars                      # a TensorBoard writer: TRL itself only logs the total reward there
        self.run_config, self.reports, self.save_adapter, self.lineage = run_config, reports, save_adapter, lineage
        self.history = HistoryLog(self.out_dir / "metrics.jsonl", initial_step)

    def on_log(self, step: int, logs: dict[str, Any]) -> None:
        for key, value in (logs or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.history.record(step, f"train/{key}", value)
        if self.tracker is not None:
            drained = self.tracker.drain()
            parts = [f"{key.split('/', 1)[1]}={value:.3f}" for key, value in drained.items() if key.startswith("reward/")]
            if parts:                               # TRL's own line has the total only
                log.info("step %d reward parts: %s", step, " ".join(parts))
            for key, value in drained.items():
                self.history.record(step, key, value)
                if self.scalars is not None:
                    self.scalars.add_scalar(key, value, step)
            if self.scalars is not None:
                self.scalars.flush()

    def on_save(self, step: int, checkpoint_dir: str | Path, final: bool = False) -> None:
        name = state_name(self.prefix, step, final)
        checkpoint_dir = Path(checkpoint_dir)
        try:
            if self.save_adapter is not None and checkpoint_dir.is_dir():
                self.save_adapter(checkpoint_dir / "adapter_state.pt", step)    # what `--init-from` loads later
            report = None
            if self.reports:
                from ..evaluation.ckpt_report import build_checkpoint_report, write_index
                report = build_checkpoint_report(
                    self.history.history, step, self.out_dir / "reports" / name, kind="rl", name=name,
                    run_config=self.run_config, final=final, lineage=self.lineage() if self.lineage else None)
                write_index(self.out_dir / "reports")
            if self.hub is not None:
                self.hub.push_folder(step, checkpoint_dir, final=final, report_dir=report)
        except Exception as error:                                              # noqa: BLE001
            log.warning("could not record the checkpoint of step %d: %s", step, error)

    def close(self) -> None:
        self.history.close()
        if self.scalars is not None:
            self.scalars.close()
        if self.hub is not None:
            self.hub.close()


def component_writer(out_dir: str | Path):
    """Event files for the reward parts, the behaviour and the calibration, next to TRL's own, so TensorBoard and the
    dashboard show them. None without tensorboard: the numbers are in metrics.jsonl either way."""
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(str(Path(out_dir) / "runs" / f"components_{time.strftime('%b%d_%H-%M-%S')}"))
    except ImportError:
        log.warning("tensorboard is not installed: the reward parts are only in metrics.jsonl and the reports")
        return None


def make_trainer_callback(recorder: RLCheckpointRecorder):
    """A transformers TrainerCallback that feeds the recorder (on the main process only)."""
    from transformers import TrainerCallback

    class RecorderCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.is_world_process_zero:
                recorder.on_log(state.global_step, logs or {})

        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                recorder.on_save(state.global_step, Path(args.output_dir) / f"checkpoint-{state.global_step}")

    return RecorderCallback()


def evaluate_rows(rows: list[dict[str, Any]], data_dir: Path, evaluator: Any, model: Any,
                  max_completion_tokens: int, out_dir: Path, cfg: RewardConfig | None = None) -> dict[str, Any]:
    """Generates an answer for every RL row and scores it the way training does. Writes `predictions.jsonl` and
    `metrics.json`. A cut-off answer scores as an invalid one; rows longer than the transform allows are counted."""
    from corpus.images import load_page

    from .checks import oracle_answer

    items, used, too_long = [], [], 0
    for row in rows:
        page = load_page(data_dir / row["image"])
        label = oracle_answer(row)                   # only marks where the prompt ends; the model never sees it
        if not evaluator.transform.fits([page.size], row["prompt"], label):
            too_long += 1
            continue
        items.append({"images": [page], "prompt": row["prompt"], "label": label})
        used.append(row)
    if not used:
        raise SystemExit(f"no row to evaluate ({too_long} longer than max_length)")
    log.info("generating %d answers (%d row(s) longer than max_length left out)", len(items), too_long)
    from ..training import distributed as dd
    share = list(range(dd.rank(), len(items), dd.world_size()))      # under torchrun every GPU takes every n-th example
    mine = evaluator.generate(model, [items[i] for i in share], budget=max_completion_tokens) if share else []
    mine_cut = list(evaluator.cut_off) if share else []
    if dd.is_dist():
        import torch.distributed as torch_dist
        gathered: list[Any] = [None] * dd.world_size()
        torch_dist.all_gather_object(gathered, (share, mine, mine_cut))
        answers, cut_off = [""] * len(items), [False] * len(items)
        for indices, texts, cuts in gathered:
            for i, text, cut in zip(indices, texts, cuts):
                answers[i], cut_off[i] = text, cut
        if not dd.is_main():
            return {}
    else:
        answers, cut_off = mine, mine_cut
    scored = ["" if cut else answer for answer, cut in zip(answers, cut_off)]
    columns = {key: [row[key] for row in used] for key in ("reference", "spec", "states", "upright", "tags",
                                                           "prompt_schema", "damaged")}
    cfg = cfg or RewardConfig()
    results = score_batch(scored, columns, cfg)
    metrics = {"examples": len(used), "skipped_too_long": too_long, "cut_off": sum(cut_off) / len(used),
               "reward/total": sum(r["total"] for r in results) / len(results), **history_metrics(results, cfg)}
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [{"id": row["id"], "prediction": answer, "reference": row["reference"], "states": row["states"],
              "cut_off": cut, "reward": result["total"], "parts": result["parts"]}
             for row, answer, cut, result in zip(used, answers, cut_off, results)]
    (out_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info("wrote %s and predictions.jsonl: reward %.3f, valid JSON %.2f", out_dir / "metrics.json",
             metrics["reward/total"], metrics["reward/valid_json"])
    return metrics


def cmd_eval(args: argparse.Namespace) -> None:
    from ..training import distributed as dd
    from ..evaluation.gen_eval import GenerationEvaluator
    from ..training.model import DeepSeekOCR
    from ..processors import batch_adapter_for
    from ..train import build_transform, weights_dtype
    from ..train import parse_args as parse_train_args

    data_dir = Path(args.data)
    rows = load_rows(data_dir)[:args.max_examples]
    settings = parse_train_args(["--config", args.config])     # model, resolution and length limit, as in SFT
    device = dd.init_distributed()
    dtype, _ = dd.resolve_precision(settings.precision, device)
    log.info("loading %s and the checkpoint %s on %s", settings.model_id, args.checkpoint, device)
    model = DeepSeekOCR.from_pretrained(settings.model_id, lang_trained=False, vision_trained=False,
                                        dtype=weights_dtype(settings, dtype), device_map={"": str(device)})
    model.load_adapter(args.checkpoint, token=args.hub_token, r=settings.lora_r, alpha=settings.lora_alpha)
    evaluator = GenerationEvaluator.for_items(
        build_transform(settings), batch_adapter_for(settings.model_id), [], batch_size=args.batch_size,
        max_new_tokens=args.max_completion_tokens, precision=settings.precision)
    try:
        metrics = evaluate_rows(rows, data_dir, evaluator, model, args.max_completion_tokens, Path(args.out),
                                reward_config(args))
    finally:
        dd.cleanup()
    if metrics:
        print(json.dumps(metrics, indent=2))


def load_wrapper(args: argparse.Namespace, dtype: Any):
    """The model for GRPO. With `--sft-checkpoint` the earlier adapter (and the ones it sits on) is merged into the base
    and a NEW LoRA (--lora-r/--lora-alpha) is attached for this stage; `--same-adapter` instead keeps training the
    same adapter, which needs the same --lora-r as the checkpoint."""
    from ..training.hub import resolve_resume
    from ..training.model import VISION_LORA_TARGETS, DeepSeekOCR, parse_targets

    wrapper = DeepSeekOCR.from_pretrained(args.model_id, lang_trained=False, vision_trained=False, dtype=dtype)
    targets = args.lora_targets if args.lora_targets is not None else VISION_LORA_TARGETS if args.train_vision else None
    new = {} if targets is None else {"target_modules": parse_targets(targets)}
    if args.sft_checkpoint and not args.same_adapter:
        old = args.init_lora_targets
        wrapper.continue_from(args.sft_checkpoint, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
                              old_r=args.init_lora_r, old_alpha=args.init_lora_alpha,
                              old_target_modules=None if old is None else parse_targets(old), token=args.hub_token, **new)
    else:
        wrapper.add_lora(r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout, **new)
        if args.sft_checkpoint:
            wrapper.load_checkpoint(resolve_resume(args.sft_checkpoint, args.hub_token), map_location="cpu")
    # the language adapter, and with --train-vision the vision adapters too (only the adapters train, never the base weights)
    wrapper.apply_training(lang_trained=True, vision_trained=args.train_vision)
    accept_float_pixels(wrapper.model)
    return wrapper


def accept_float_pixels(model: Any) -> None:
    """The processor makes float32 pixels and TRL generates outside autocast, so a bf16 model fails at its first
    convolution. Every convolution (all on the vision side) casts what comes in to the type of its weights."""
    from torch import nn

    def cast(module: nn.Conv2d, inputs: tuple) -> tuple:
        return (inputs[0].to(module.weight.dtype), *inputs[1:])

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            module.register_forward_pre_hook(cast)


def trl_max_steps(args: argparse.Namespace) -> int:
    """TRL stops at max_steps when it is positive, so a run measured in epochs passes -1."""
    return -1 if args.epochs else args.max_steps


def supported_kwargs(config_class: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drops settings the installed TRL version does not have (its config class changes between releases)."""
    known = {f.name for f in dataclasses.fields(config_class)}
    unknown = sorted(set(kwargs) - known)
    if unknown:
        log.warning("this TRL version has no %s; leaving them out", ", ".join(unknown))
    return {k: v for k, v in kwargs.items() if k in known}


# ---- the commands --------------------------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> None:
    from ..examples.dataset import DocumentDataset
    from ..processors import DatasetProcessor

    dataset = DocumentDataset(args.root, args.split, DatasetProcessor(tasks=["extract_to_schema"], visual_attributes=False),
                              samples_per_document=args.samples_per_document, max_documents=args.max_documents,
                              seed=args.seed, exclude_languages=args.exclude_languages)
    if not args.include_sobench:        # no fields to mask (RL hides values it can find by OCR): not RL data (corpus/sobench.py)
        dataset.records = [r for r in dataset.records if not str(r.get("id", "")).startswith("sobench:")]
    out_dir = Path(args.out)
    stats: collections.Counter = collections.Counter()
    gpus = 1
    if args.ocr_device == "cuda":
        import torch
        require_cuda_ocr()
        gpus = max(1, torch.cuda.device_count())
    workers = args.workers or default_workers(args.ocr_device, gpus)
    log.info("building with %d process(es), OCR model %s on %s", workers, args.ocr_model, args.ocr_device)
    ocr: dict[str, Any] = {"model": args.ocr_model, "device": args.ocr_device}
    if args.ocr_threads:
        ocr["threads"] = args.ocr_threads
    rows = build_dataset_rows(dataset, out_dir, {"level": args.level, "p_degrade": args.p_degrade, "seed": args.seed,
                                                 "p_clean": args.p_clean},
                              workers=workers, ocr=ocr, gpus=gpus, stats=stats, shard=args.shard)
    rows_path, stats_path = part_paths(out_dir, args.shard[0]) if args.shard else (None, out_dir / STATS_FILE)
    path = write_rows(rows, out_dir, rows_path)
    _write_stats(stats, stats_path)
    _log_built(rows, path, stats)


def cmd_merge(args: argparse.Namespace) -> None:
    rows, stats = merge_parts(Path(args.out), args.shards)
    _log_built(rows, Path(args.out) / "rl.jsonl", stats)


def _log_built(rows: list[dict[str, Any]], path: Path, stats: collections.Counter) -> None:
    states = [s for r in rows for s in json.loads(r["states"]).values()]
    log.info("wrote %d examples to %s (fields: %d answerable, %d partial, %d must_abstain)", len(rows), path,
             states.count("answerable"), states.count("partial"), states.count("must_abstain"))
    log.info("OCR guards: %s", ", ".join(f"{k}={v}" for k, v in sorted(stats.items()) if not k.startswith("state_")))


STATS_FILE = "build_stats.json"
_COLORS = {"answerable": "#d4edda", "partial": "#fff3cd", "must_abstain": "#f8d7da"}


def write_preview(data_dir: Path, out: Path, n: int = 20, seed: int = 0) -> Path:
    """A page of `n` random examples to look at before spending GPU time: the image, and every field with its state
    (green readable, yellow partial, red unreadable) and the reason tag, next to the build counters."""
    rows = load_rows(data_dir)
    random.Random(seed).shuffle(rows)
    out.mkdir(parents=True, exist_ok=True)
    stats_path = data_dir / STATS_FILE
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    parts = ["<!doctype html><meta charset='utf-8'><title>RL preview</title><style>body{font:14px sans-serif;margin:16px}"
             ".ex{display:flex;gap:16px;margin:0 0 24px;border-top:1px solid #ccc;padding-top:12px}"
             ".ex img{max-width:420px;max-height:560px}td{padding:2px 8px}</style>",
             "<h1>RL preview</h1><pre>" + html.escape(json.dumps(stats, indent=1, sort_keys=True), quote=False) + "</pre>"]
    for row in rows[:n]:
        states, tags = json.loads(row["states"]), json.loads(row.get("tags") or "{}")
        reference = json.loads(row["reference"])
        cells = "".join(
            f"<tr style='background:{_COLORS.get(state, '#eee')}'><td>{html.escape(path)}</td><td>{state}</td>"
            f"<td>{html.escape(tags.get(path, ''))}</td><td>{html.escape(str(_leaf(reference, path)))}</td></tr>"
            for path, state in sorted(states.items()))
        parts.append(f"<div class='ex'><img src='{html.escape(str((data_dir / row['image']).resolve()))}'>"
                     f"<div><b>{html.escape(row['id'])}</b> upright turn {row['upright']:.0f}&deg;"
                     f"<table><tr><th>field</th><th>state</th><th>tag</th><th>reference</th></tr>{cells}</table></div></div>")
    path = out / "preview.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def _leaf(tree: Any, path: str) -> Any:
    """The value at a `flatten` path in the plain reference (best effort: list items are shown as their path)."""
    from ..evaluation.scoring import flatten
    return flatten(tree).get(path, "")


def cmd_preview(args: argparse.Namespace) -> None:
    print(write_preview(Path(args.data), Path(args.out), args.n, args.seed))


def _dtype(args: argparse.Namespace):
    import torch
    return torch.bfloat16 if args.precision == "bf16" else torch.float32


def cmd_check(args: argparse.Namespace) -> None:
    from . import checks as rl_checks

    data_dir = Path(args.data)
    rows = load_rows(data_dir) if (data_dir / "rl.jsonl").exists() else []
    checks = []
    if args.only != "model":
        checks = rl_checks.preflight(rows, data_dir, args.max_completion_tokens, args.batch_size, args.grad_accum,
                                     args.num_generations, reward_function_for(reward_config(args)),
                                     model_id=args.model_id if args.processor else None, ocr_mode=args.ocr_mode)
    elif not rows:
        checks = [rl_checks.Check("data rows", "fail", f"no rows in {data_dir}: nothing to generate from")]
    if (args.only == "model" or (args.with_model and args.only is None)) and rows:
        checks.extend(rl_checks.check_model(args.model_id, lambda: load_wrapper(args, _dtype(args)), rows[0], data_dir))
    print(rl_checks.report(checks))
    raise SystemExit(1 if rl_checks.failed(checks) else 0)


def cmd_train(args: argparse.Namespace) -> None:
    from . import checks as rl_checks
    rows = load_rows(Path(args.data))
    if not args.skip_checks:
        checks = rl_checks.preflight(rows, Path(args.data), args.max_completion_tokens, args.batch_size,
                                     args.grad_accum, args.num_generations, reward_function_for(reward_config(args)),
                                     model_id=args.model_id, ocr_mode=args.ocr_mode)
        print(rl_checks.report(checks))
        if rl_checks.failed(checks):
            raise SystemExit("preflight failed (fix the lines marked FAIL, or pass --skip-checks)")
    from datasets import Dataset, Image as HFImage
    from trl import GRPOConfig, GRPOTrainer                         # TRL: imported here so the rest runs without it

    from ..processors import chat_processor
    from ..training.hub import HubPusher
    from ..training.seed import seed_everything

    seed_everything(args.seed, args.deterministic)          # before the model: the new LoRA draws its weights
    data_dir = Path(args.data)
    dataset = Dataset.from_list([to_dataset_row(r, data_dir) for r in rows])
    dataset = dataset.cast_column("image", HFImage())

    wrapper = load_wrapper(args, _dtype(args))
    processor = chat_processor(args.model_id, args.ocr_mode)

    prefix = "rl" if args.state_prefix is None else args.state_prefix
    run_config = {k: v for k, v in vars(args).items() if k != "hub_token"}
    hub = None
    if args.hub_repo:
        hub = HubPusher(args.hub_repo, token=args.hub_token, private=args.hub_private, every_save=args.hub_every_save,
                        run_config=run_config, stage_dir=Path(args.out_dir) / "hub_stage", prefix=prefix,
                        keep_last=args.hub_keep_last, state=args.hub_state)
    cfg = reward_config(args)
    run_config["reward"] = cfg.to_dict()                          # the reward this run trained against
    tracker = RewardTracker(cfg)
    recorder = RLCheckpointRecorder(
        args.out_dir, prefix=prefix, tracker=tracker, hub=hub, run_config=run_config, reports=args.reports,
        lineage=lambda: wrapper.lineage, scalars=component_writer(args.out_dir),
        save_adapter=lambda path, step: wrapper.save_checkpoint(
            path, step=step, extra={"kind": "rl"}, model_state=wrapper.trainable_state_dict()))

    config = GRPOConfig(**supported_kwargs(GRPOConfig, {                                  # TRL: field names
        "output_dir": args.out_dir, "num_generations": args.num_generations,
        "max_completion_length": args.max_completion_tokens, "learning_rate": args.lr, "beta": args.beta,
        "loss_type": args.loss_type, "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum, "max_steps": trl_max_steps(args),
        "num_train_epochs": args.epochs if args.epochs else 1.0, "bf16": args.precision == "bf16",
        "logging_steps": 1, "save_steps": args.save_steps, "report_to": ["tensorboard"],
        "mask_truncated_completions": True,        # TRL: an answer cut off at the limit is not trained on (DAPO overlong filter)
        "remove_unused_columns": False, "seed": args.seed}))
    trainer = GRPOTrainer(model=wrapper.model, reward_funcs=[tracker], args=config, train_dataset=dataset,
                          processing_class=processor, callbacks=[make_trainer_callback(recorder)])   # TRL: constructor
    try:
        trainer.train()
        trainer.save_model(args.out_dir)
        recorder.on_save(trainer.state.global_step, args.out_dir, final=True)
    finally:
        recorder.close()               # waits for the uploads still running


def _model_args(p: argparse.ArgumentParser) -> None:
    """How the model is built: shared by `train` and `check` so the check loads exactly what the run will."""
    p.add_argument("--model-id", default=DEFAULT_MODEL)
    p.add_argument("--reward-config", default=None,
                   help="YAML file with the reward's hyper-parameters (a `reward:` section or the whole file; see "
                        "config/reward.yaml). Default: the built-in values")
    p.add_argument("--sft-checkpoint", default=None,
                   help="start from this earlier adapter (.pt, or hf://user/repo/sft_step_0000200/adapter_state.pt): it is "
                        "merged into the base and a NEW LoRA (--lora-r ...) is attached for this stage")
    p.add_argument("--same-adapter", action="store_true",
                   help="instead keep training the checkpoint's own adapter (--lora-r must equal its rank)")
    p.add_argument("--lora-r", type=int, default=16, help="rank of the LoRA of THIS stage")
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--train-vision", action="store_true",
                   help="also train the vision side: a new LoRA on the vision tower's transformer encoder and the projector "
                        "(model.VISION_LORA_TARGETS, unless --lora-targets says otherwise). The SFT checkpoint may be "
                        "language-only: it is merged first, then the new adapters start from zero")
    p.add_argument("--lora-targets", default=None,
                   help="regex or comma-separated module names for THIS stage's LoRA (default: the language model's "
                        "projections, or those plus the vision encoder and projector with --train-vision)")
    p.add_argument("--init-lora-r", type=int, default=None,
                   help="the earlier adapter's rank, only for checkpoints that predate recording it")
    p.add_argument("--init-lora-alpha", type=int, default=None, help="its alpha (old checkpoints only)")
    p.add_argument("--init-lora-targets", default=None, help="its target modules, comma separated (old checkpoints only)")
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--hub-token", default=None, help="Hugging Face token (default: HF_TOKEN or the cached login)")


def _shard(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)/(\d+)", text)
    if not match or not int(match[1]) < int(match[2]):
        raise argparse.ArgumentTypeError(f"expected I/N with 0 <= I < N, not {text!r}")
    return int(match[1]), int(match[2])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("preview", help="write preview.html: sample examples with each field's state, to look at before training")
    v.add_argument("--data", required=True, help="the folder `build` wrote")
    v.add_argument("--out", default="preview")
    v.add_argument("--n", type=int, default=20)
    v.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("build", help="build the RL data (masks, rotation, degradation, field states)")
    b.add_argument("--root", required=True, help="the export folder with train.jsonl")
    b.add_argument("--out", required=True, help="where the RL data is written")
    b.add_argument("--split", default="train")
    b.add_argument("--include-sobench", action="store_true",
                   help="also build rows from SO-Bench records (left out by default: they have no fields to mask)")
    b.add_argument("--exclude-languages", nargs="*", default=None,
                   help="language codes left out, as in the SFT config (e.g. de)")
    b.add_argument("--level", choices=["soft", "strong", "real"], default="strong",
                   help="degradation level (train/augment/degrade.py); real: phone, scan, fax, messaging and screen effects")
    b.add_argument("--p-degrade", type=float, default=0.8, help="share of examples that get rotation / noise / blur")
    b.add_argument("--p-clean", type=float, default=0.1,
                   help="share of examples with no field masked (the page may still be turned and degraded)")
    b.add_argument("--samples-per-document", type=int, default=6)
    b.add_argument("--max-documents", type=int, default=None)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--workers", type=int, default=None,
                   help="builder processes (default: one per CPU up to 8; with --ocr-device cuda, two per GPU)")
    b.add_argument("--ocr-model", choices=OCR_MODELS, default="small",
                   help="PP-OCRv6 size: tiny is faster, medium reads better; keep one choice for sets you compare")
    b.add_argument("--ocr-device", choices=["cpu", "cuda"], default="cpu", help="cuda needs onnxruntime-gpu")
    b.add_argument("--ocr-threads", type=int, default=None,
                   help="CPU threads of each process's OCR engine (default: the available CPUs shared between them)")
    b.add_argument("--shard", type=_shard, default=None, metavar="I/N",
                   help="build part I of N (from 0) so several machines can share the work; join them with `merge`")
    m = sub.add_parser("merge", help="join the parts of a sharded build")
    m.add_argument("--out", required=True, help="the folder every shard wrote to")
    m.add_argument("--shards", type=int, required=True)
    t = sub.add_parser("train", help="GRPO with TRL (written against the docs; not run)")
    t.add_argument("--data", required=True, help="the folder `build` wrote")
    t.add_argument("--out-dir", default="checkpoints/rl")
    _model_args(t)
    t.add_argument("--num-generations", type=int, default=8, help="completions sampled per prompt (the GRPO group)")
    t.add_argument("--max-completion-tokens", type=int, default=1536)
    t.add_argument("--lr", type=float, default=8e-5,
                   help="at 1e-5 the new LoRA moved under 1%% as far as SFT's did and the reward stayed put; watch the KL "
                        "and valid JSON, and go back down if they run away")
    t.add_argument("--beta", type=float, default=0.02,
                   help="KL weight to the SFT model (the merged SFT adapter is the reference); 0 drops the reference model "
                        "and its memory, then watch the drift metrics instead")
    t.add_argument("--loss-type", default="dapo")
    t.add_argument("--batch-size", type=int, default=8, help="per device; TRL needs it to fit the generation group")
    t.add_argument("--grad-accum", type=int, default=2)
    t.add_argument("--max-steps", type=int, default=500, help="optimizer steps; ignored when --epochs is given")
    t.add_argument("--epochs", type=float, default=None,
                   help="passes over the RL data (TRL num_train_epochs); when set, --max-steps no longer stops the run")
    t.add_argument("--save-steps", type=int, default=100)
    t.add_argument("--seed", type=int, default=0, help="new LoRA weights, shuffling and the sampled completions")
    t.add_argument("--deterministic", action="store_true", help="repeatable GPU operations as well (slower)")
    t.add_argument("--ocr-mode", default="base", help="the DeepSeek-OCR resolution mode the SFT run used")
    t.add_argument("--skip-checks", action="store_true", help="do not run the preflight checks first")
    t.add_argument("--state-prefix", default=None,
                   help="put before every checkpoint, report and hub folder (rl_step_0000100); default rl, '' for none")
    t.add_argument("--reports", action=argparse.BooleanOptionalAction, default=True,
                   help="a metrics report with graphs (reward components, hacking watch, calibration) at every save")
    t.add_argument("--hub-repo", default=None, help="push every save to this Hugging Face repo, one folder each")
    t.add_argument("--hub-private", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--hub-every-save", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--hub-keep-last", action="store_true")
    t.add_argument("--hub-state", action=argparse.BooleanOptionalAction, default=True,
                   help="include the trainer's optimizer files in each hub folder (--no-hub-state: much smaller)")
    e = sub.add_parser("eval", help="score an SFT or RL checkpoint on RL data built from a held-out split")
    e.add_argument("--data", required=True, help="the folder `build --split val` wrote")
    e.add_argument("--checkpoint", required=True, help="an SFT .pt, or an RL adapter_state.pt (local or hf://)")
    e.add_argument("--config", required=True, help="the SFT config: model, resolution, length limit")
    e.add_argument("--out", required=True, help="where metrics.json and predictions.jsonl are written")
    e.add_argument("--max-completion-tokens", type=int, default=1536)
    e.add_argument("--batch-size", type=int, default=4)
    e.add_argument("--max-examples", type=int, default=None)
    e.add_argument("--hub-token", default=None)
    c = sub.add_parser("check", help="check the risks of the run: data, reward sanity, batching, TRL, processor, model")
    c.add_argument("--data", required=True)
    _model_args(c)
    c.add_argument("--ocr-mode", default="base", help="the DeepSeek-OCR resolution mode the SFT run used")
    c.add_argument("--processor", action="store_true", help="compare the HF processor with the SFT transform (downloads)")
    c.add_argument("--with-model", action="store_true", help="load the model and generate once (needs weights)")
    c.add_argument("--only", choices=["data", "model"], default=None,
                   help="data: everything but the model (no GPU needed). model: only the load and generation check")
    c.add_argument("--max-completion-tokens", type=int, default=1536)
    c.add_argument("--num-generations", type=int, default=8)
    c.add_argument("--batch-size", type=int, default=8)
    c.add_argument("--grad-accum", type=int, default=2)
    return p.parse_args(argv)


# the layout of RapidOCR's own lines, so the two read alike in one log
LOG_FORMAT = "[%(levelname)s] %(asctime)s [%(name)s] %(filename)s:%(lineno)d: %(message)s"


def setup_logging() -> None:
    """`force`: notebook hosts configure logging before this runs, which would otherwise hide every line."""
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, force=True)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    args = parse_args(argv)
    {"build": cmd_build, "train": cmd_train, "check": cmd_check, "preview": cmd_preview,
     "eval": cmd_eval, "merge": cmd_merge}[args.command](args)


if __name__ == "__main__":
    main()
