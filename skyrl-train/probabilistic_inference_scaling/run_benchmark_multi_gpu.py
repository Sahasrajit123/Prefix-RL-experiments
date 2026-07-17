#!/usr/bin/env python3
"""Data-parallel wrapper around run_benchmark.py: shards the problem set across N GPUs, one
independent PRM replica per GPU, then merges the per-(budget, method) results.

Same rationale as run_particle_filtering_multi_gpu.py (see its docstring): reward_hub's PRM
hardcodes tensor_parallel_size=1 with no kwargs forwarded, so tensor parallelism isn't an
option, and wouldn't help throughput here anyway -- N independent PRM replicas each scoring
a disjoint slice of the problem set gives close to a linear N-x speedup for this PRM-bound
sweep instead.

Doesn't touch run_benchmark.py -- shells out to it once per GPU (each against its own shard
of the dataset, writing to its own temp --out/--out-jsonl-dir), against the SAME shared
policy server, then merges every shard's {method}_n{budget}.jsonl into one combined file per
(budget, method) and recomputes the combined CSV (accuracy/n from the concatenated raw
per-chain correctness; seconds is each budget/method's SLOWEST shard, since shards run in
parallel -- summing would overstate wall-clock).

Run (from this directory):
  uv run --isolated --extra vllm python run_benchmark_multi_gpu.py \\
      --gpus 2,4 --dataset /dfs/scratch0/sahasras/hard_pass_16.jsonl \\
      --budgets 128 --concurrency 16 --num-chains 4
"""

import argparse
import asyncio
import csv
import os
import shutil
import signal
import sys
import tempfile

from run_benchmark import METHODS
from run_particle_filtering import DATASET_LOADERS, DEFAULT_POLICY_MODEL, DEFAULT_PRM_MODEL, load_problems

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments_prefix_free_rl"))
from common import jdump, jload  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKER_SCRIPT = os.path.join(SCRIPT_DIR, "run_benchmark.py")

# Tracks every shard subprocess so it can be killed if the wrapper is interrupted (Ctrl-C /
# SIGTERM) or if a SIBLING shard crashes -- asyncio.gather cancelling a run_shard() task only
# cancels that coroutine's `await proc.wait()`, it does NOT kill the underlying OS process,
# which otherwise keeps running as an orphan (confirmed: this is exactly what left three
# run_benchmark.py processes running with PPID=1 after an earlier crashed sweep).
_child_processes: list[asyncio.subprocess.Process] = []


def _kill_all_children() -> None:
    for proc in _child_processes:
        if proc.returncode is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass  # already exited


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", required=True, help="comma-separated GPU indices to shard across, e.g. '2,4'")
    parser.add_argument("--policy-endpoint", default="127.0.0.1:8001", help="host:port of the (shared) policy server")
    parser.add_argument("--policy-model", default=DEFAULT_POLICY_MODEL)
    parser.add_argument(
        "--policy-max-concurrency",
        type=int,
        default=1024,
        help="TOTAL cap on concurrent HTTP requests to the shared policy server, across ALL "
        "shards combined -- match this to the server's own --max-num-seqs "
        "(run_policy_server.sh). Each shard is a separate process with its own independent "
        "semaphore, so this gets divided by len(--gpus) before being passed to each shard's "
        "--policy-max-concurrency; otherwise N shards would each independently allow up to "
        "this many requests, summing to N times the intended total against one server.",
    )
    parser.add_argument("--prm-model", default=DEFAULT_PRM_MODEL)
    parser.add_argument(
        "--prm-backend",
        default="vllm",
        choices=["vllm", "hf"],
        help="'vllm' (default) pins each shard's replica via CUDA_VISIBLE_DEVICES; 'hf' pins "
        "via --prm-device=cuda:<gpu> instead -- see reward_model.py's GPU-placement caveat.",
    )
    parser.add_argument(
        "--prm-gpu-memory-utilization",
        type=float,
        default=0.8,
        help="only used when --prm-backend=vllm -- fraction of EACH shard's GPU to reserve. "
        "Lower this to fit a shard's PRM alongside another tenant's job on a shared GPU.",
    )
    parser.add_argument(
        "--prm-window-max-tokens",
        type=int,
        default=0,
        help="PF only -- 0 (default) scores the full trajectory-so-far; N>0 windows PRM "
        "input to the question plus as many trailing steps as fit under N tokens -- see "
        "run_benchmark.py's --prm-window-max-tokens help.",
    )
    parser.add_argument("--max-steps", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--resample-every",
        type=int,
        default=1,
        help="PF only -- score/resample every K-th step instead of every step -- see "
        "run_benchmark.py's --resample-every help for the compute/quality tradeoff.",
    )
    parser.add_argument(
        "--log-steps",
        action="store_true",
        help="PF only -- log per-step progress for every chain in every shard -- see "
        "run_benchmark.py's --log-steps help. Off by default.",
    )
    parser.add_argument(
        "--log-steps-file",
        default=None,
        help="only used when --log-steps is set -- BASE file path; each shard gets its own "
        "derived file (e.g. particle_filtering_steps.gpu2.log) since multiple shard "
        "PROCESSES writing to literally the same file could interleave/corrupt it.",
    )
    parser.add_argument("--budgets", default="4,8,16,32")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument(
        "--dataset",
        default="math500",
        help=f"named loader ({list(DATASET_LOADERS)}) or a path to a local JSONL pool -- same as "
        "run_benchmark.py's --dataset.",
    )
    parser.add_argument("--num-problems", type=int, default=300)
    parser.add_argument("--num-chains", type=int, default=1)
    parser.add_argument(
        "--concurrency", type=int, default=4, help="problems run concurrently PER SHARD (not total)"
    )
    parser.add_argument(
        "--out",
        default=None,
        help="path to write the MERGED sweep as CSV. Defaults to "
        "inference_time_sweep_k{resample-every}.csv -- the resample-every value is embedded "
        "since different values are logically different results, not just faster/slower runs "
        "of the same experiment.",
    )
    parser.add_argument(
        "--out-jsonl-dir",
        default=None,
        help="dir to write the MERGED per-(budget,method) jsonl detail. Defaults to "
        "inference_time_sweep_jsonl_k{resample-every} -- same reasoning as --out.",
    )
    return parser.parse_args()


async def stream_prefixed(stream: asyncio.StreamReader, prefix: str) -> None:
    while True:
        line = await stream.readline()
        if not line:
            return
        print(f"{prefix} {line.decode(errors='replace').rstrip()}")


async def run_shard(
    gpu: str, args, num_shards: int, shard_dataset_path: str, shard_out_csv: str, shard_jsonl_dir: str
) -> None:
    prefix = f"[gpu={gpu}]"
    # Divided across shards -- see --policy-max-concurrency's help text: each shard is a
    # separate process with its own independent semaphore against the SAME shared server.
    per_shard_concurrency = max(1, args.policy_max_concurrency // num_shards)
    cmd = [
        sys.executable,
        "-u",  # unbuffered stdout -- Python fully block-buffers stdout when it's not a
        # terminal (i.e. piped, like here), so tqdm/print output would otherwise sit in an
        # internal buffer until it fills up or the process exits, even though the shard is
        # genuinely making progress (confirmed: its --log-steps-file kept updating live while
        # its piped stdout showed nothing, since logging.FileHandler flushes every record but
        # this process's stdout doesn't without -u).
        WORKER_SCRIPT,
        "--shard-label", f"gpu{gpu}",
        "--policy-endpoint", args.policy_endpoint,
        "--policy-model", args.policy_model,
        "--policy-max-concurrency", str(per_shard_concurrency),
        "--prm-model", args.prm_model,
        "--prm-backend", args.prm_backend,
        "--prm-gpu-memory-utilization", str(args.prm_gpu_memory_utilization),
        "--prm-window-max-tokens", str(args.prm_window_max_tokens),
        "--max-steps", str(args.max_steps),
        "--max-tokens", str(args.max_tokens),
        "--resample-every", str(args.resample_every),
        "--budgets", args.budgets,
        "--methods", args.methods,
        "--dataset", shard_dataset_path,
        "--num-problems", str(10**9),  # shard file already trimmed to exactly its slice
        "--num-chains", str(args.num_chains),
        "--concurrency", str(args.concurrency),
        "--out", shard_out_csv,
        "--out-jsonl-dir", shard_jsonl_dir,
    ]
    if args.log_steps:
        base, ext = os.path.splitext(args.log_steps_file)
        cmd += ["--log-steps", "--log-steps-file", f"{base}.gpu{gpu}{ext}"]
    env = os.environ.copy()
    if args.prm_backend == "vllm":
        env["CUDA_VISIBLE_DEVICES"] = gpu
    else:
        cmd += ["--prm-device", f"cuda:{gpu}"]

    # start_new_session=True puts each shard in its own process group, so killing that group
    # (on cleanup) takes down the shard's own child processes (e.g. its vLLM engine-core) too,
    # without touching sibling shards or this wrapper itself.
    proc = await asyncio.create_subprocess_exec(
        *cmd, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, start_new_session=True
    )
    _child_processes.append(proc)
    try:
        await stream_prefixed(proc.stdout, prefix)
        returncode = await proc.wait()
        if returncode != 0:
            raise RuntimeError(f"shard on gpu={gpu} exited with code {returncode}")
    except asyncio.CancelledError:
        # A sibling shard failed and asyncio.gather is cancelling us -- kill our own
        # subprocess instead of leaving it to run as an orphan.
        if proc.returncode is None:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        raise


def merge_shard_csvs(shard_csv_paths: list[str], budgets: list[int]) -> dict[int, dict[str, float]]:
    """Reads each shard's own CSV just for the *_seconds column -- per (budget, method), the
    combined wall-clock is the slowest shard's, since shards ran in parallel (summing would
    overstate it)."""
    seconds_by_budget: dict[int, dict[str, float]] = {b: {} for b in budgets}
    for path in shard_csv_paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                budget = int(row["budget"])
                for key, val in row.items():
                    if key.endswith("_seconds"):
                        seconds_by_budget[budget][key] = max(seconds_by_budget[budget].get(key, 0.0), float(val))
    return seconds_by_budget


async def main():
    args = parse_args()
    if args.out is None:
        args.out = f"inference_time_sweep_k{args.resample_every}.csv"
    if args.out_jsonl_dir is None:
        args.out_jsonl_dir = f"inference_time_sweep_jsonl_k{args.resample_every}"
    if args.log_steps and args.log_steps_file is None:
        args.log_steps_file = f"particle_filtering_steps_budget_{args.budgets}_k{args.resample_every}.log"
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    assert len(gpus) >= 1, "--gpus must name at least one GPU"
    budgets = [int(b) for b in args.budgets.split(",")]
    methods = [m for m in args.methods.split(",") if m]

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _kill_all_children)

    problems = load_problems(args.dataset, args.num_problems)
    print(f"Loaded {len(problems)} problems, sharding across {len(gpus)} GPU(s): {gpus}\n")

    tmpdir = tempfile.mkdtemp(prefix="benchmark_multi_gpu_")
    shard_size = -(-len(problems) // len(gpus))  # ceil div, as-even-as-possible shards
    shards = []
    for i, gpu in enumerate(gpus):
        shard_problems = problems[i * shard_size : (i + 1) * shard_size]
        shard_dir = os.path.join(tmpdir, f"gpu_{gpu}")
        os.makedirs(shard_dir, exist_ok=True)
        dataset_path = os.path.join(shard_dir, "dataset.jsonl")
        jdump(shard_problems, dataset_path)
        shards.append(
            {
                "gpu": gpu,
                "dataset_path": dataset_path,
                "csv_path": os.path.join(shard_dir, "sweep.csv"),
                "jsonl_dir": os.path.join(shard_dir, "jsonl"),
            }
        )

    try:
        await asyncio.gather(
            *(run_shard(s["gpu"], args, len(gpus), s["dataset_path"], s["csv_path"], s["jsonl_dir"]) for s in shards)
        )

        seconds_by_budget = merge_shard_csvs([s["csv_path"] for s in shards], budgets)

        if args.out_jsonl_dir:
            os.makedirs(args.out_jsonl_dir, exist_ok=True)

        rows = []
        for budget in budgets:
            row = {"budget": budget}
            for method in methods:
                merged_results = []
                for s in shards:
                    shard_path = os.path.join(s["jsonl_dir"], f"{method}_n{budget}.jsonl")
                    merged_results.extend(jload(shard_path))
                all_chain = [c for r in merged_results for c in r["chain_correct"]]
                accuracy = (sum(all_chain) / len(all_chain)) if all_chain else float("nan")
                row[f"{method}_acc"] = accuracy
                row[f"{method}_n"] = len(all_chain)
                row[f"{method}_seconds"] = seconds_by_budget[budget].get(f"{method}_seconds", float("nan"))
                print(
                    f"[budget={budget:>3}] {method.upper():>4}: acc={accuracy:.1%} "
                    f"(n={len(all_chain)} = {len(merged_results)} problems x {args.num_chains} chains, "
                    f"slowest shard {row[f'{method}_seconds']:.0f}s)"
                )
                if args.out_jsonl_dir:
                    jdump(merged_results, os.path.join(args.out_jsonl_dir, f"{method}_n{budget}.jsonl"))
            rows.append(row)

        print("\n| N | " + " | ".join(f"{m.upper()} acc" for m in methods) + " |")
        print("|---|" + "---|" * len(methods))
        for row in rows:
            print("| " + str(row["budget"]) + " | " + " | ".join(f"{row[f'{m}_acc']:.1%}" for m in methods) + " |")

        if args.out:
            with open(args.out, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"\nWrote merged sweep -> {args.out}")
    except BaseException:
        # Only clean up tmpdir on a fully successful run -- see the matching fix/comment in
        # run_particle_filtering_multi_gpu.py's main(): every shard's completed CSV/jsonl
        # output lives in here, and an unconditional `finally: shutil.rmtree(...)` used to
        # delete it even when a downstream step (e.g. the final --out CSV write) crashed,
        # turning a fully-completed multi-GPU run into a silent total loss.
        print(f"\nFAILED before finishing -- per-shard results preserved at: {tmpdir}")
        raise
    else:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
