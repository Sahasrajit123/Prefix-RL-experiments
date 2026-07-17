#!/usr/bin/env python3
"""Data-parallel wrapper around run_particle_filtering.py: shards the problem set across N
GPUs, one independent PRM replica per GPU, then merges the results.

Why data parallelism and not tensor parallelism: reward_hub's VllmProcessRewardModel
hardcodes `LLM(model=..., tensor_parallel_size=1)` and doesn't forward kwargs (see
reward_model.py's GPU-placement caveat), so there's no way to split one PRM instance across
GPUs even if we wanted to -- and tensor parallelism wouldn't help throughput here anyway
(the 7B PRM already fits on one GPU; the earlier diagnostic showed batching is already
good and the real cost driver is trajectory length, not per-request latency). Running N
independent PRM replicas, each processing a disjoint slice of the problem set, gives
closer to a linear N-x speedup for this PRM-bound workload instead.

This deliberately does NOT touch run_particle_filtering.py -- it shells out to it once per
GPU (each with its own CUDA_VISIBLE_DEVICES, or --prm-device for backend=hf), against the
SAME shared policy server (that part isn't GPU-sharded; vLLM's own continuous batching
already handles concurrent requests from multiple shards fine), and merges each shard's
--out jsonl + accuracy into one combined result at the end.

Run (from this directory):
  uv run --isolated --extra vllm python run_particle_filtering_multi_gpu.py \\
      --gpus 2,3 --dataset math500 --num-problems 40 --budget 16 --out combined.jsonl
"""

import argparse
import asyncio
import os
import shutil
import signal
import sys
import tempfile

from run_particle_filtering import (
    DEFAULT_POLICY_MODEL,
    DEFAULT_PRM_MODEL,
    DATASET_LOADERS,
    load_problems,
    format_accuracy,
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments_prefix_free_rl"))
from common import jdump, jload  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKER_SCRIPT = os.path.join(SCRIPT_DIR, "run_particle_filtering.py")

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
    parser.add_argument("--gpus", required=True, help="comma-separated GPU indices to shard across, e.g. '2,3'")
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
        help="0 (default) scores the full trajectory-so-far; N>0 windows PRM input to the "
        "question plus as many trailing steps as fit under N tokens -- see "
        "run_particle_filtering.py's --prm-window-max-tokens help.",
    )
    parser.add_argument("--budget", type=int, default=8, help="number of particles")
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument(
        "--resample-every",
        type=int,
        default=1,
        help="score/resample every K-th step instead of every step -- see "
        "run_particle_filtering.py's --resample-every help for the compute/quality tradeoff.",
    )
    parser.add_argument(
        "--entropic",
        action="store_true",
        help="use EntropicParticleFiltering instead of plain ParticleFiltering in every shard "
        "-- see run_particle_filtering.py's --entropic help.",
    )
    parser.add_argument(
        "--step-max-tokens",
        type=int,
        default=None,
        help="cap on tokens generated for a SINGLE step, in every shard -- see "
        "run_particle_filtering.py's --step-max-tokens help.",
    )
    parser.add_argument(
        "--log-steps",
        action="store_true",
        help="log per-step progress for every chain in every shard -- see "
        "run_particle_filtering.py's --log-steps help. Off by default.",
    )
    parser.add_argument(
        "--log-steps-file",
        default="particle_filtering_steps.log",
        help="only used when --log-steps is set -- BASE file path; each shard gets its own "
        "derived file (e.g. particle_filtering_steps.gpu2.log) since multiple shard "
        "PROCESSES writing to literally the same file could interleave/corrupt it.",
    )
    parser.add_argument(
        "--dataset",
        default="smoke",
        help=f"named loader ({list(DATASET_LOADERS)}) or a path to a local JSONL pool -- same as "
        "run_particle_filtering.py's --dataset.",
    )
    parser.add_argument("--num-problems", type=int, default=300)
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="skip the first N problems in the pool before taking --num-problems and "
        "sharding across GPUs -- see run_particle_filtering.py's --start-index help.",
    )
    parser.add_argument(
        "--concurrency", type=int, default=1, help="problems run concurrently PER SHARD (not total)"
    )
    parser.add_argument("--num-chains", type=int, default=1)
    parser.add_argument("--out", default=None, help="optional path to write the MERGED per-problem results as jsonl")
    return parser.parse_args()


async def stream_prefixed(stream: asyncio.StreamReader, prefix: str) -> None:
    while True:
        line = await stream.readline()
        if not line:
            return
        print(f"{prefix} {line.decode(errors='replace').rstrip()}")


async def run_shard(gpu: str, args, num_shards: int, shard_dataset_path: str, shard_out_path: str) -> None:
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
        "--policy-endpoint", args.policy_endpoint,
        "--policy-model", args.policy_model,
        "--policy-max-concurrency", str(per_shard_concurrency),
        "--prm-model", args.prm_model,
        "--prm-backend", args.prm_backend,
        "--prm-gpu-memory-utilization", str(args.prm_gpu_memory_utilization),
        "--prm-window-max-tokens", str(args.prm_window_max_tokens),
        "--budget", str(args.budget),
        "--max-steps", str(args.max_steps),
        "--resample-every", str(args.resample_every),
        "--dataset", shard_dataset_path,
    ]
    if args.entropic:
        cmd += ["--entropic"]
    if args.step_max_tokens is not None:
        cmd += ["--step-max-tokens", str(args.step_max_tokens)]
    cmd += [
        "--num-problems", str(10**9),  # shard file already trimmed to exactly its slice
        "--concurrency", str(args.concurrency),
        "--num-chains", str(args.num_chains),
        "--out", shard_out_path,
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


async def main():
    args = parse_args()
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    assert len(gpus) >= 1, "--gpus must name at least one GPU"

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _kill_all_children)

    problems = load_problems(args.dataset, args.num_problems, args.start_index)
    print(f"Loaded {len(problems)} problems, sharding across {len(gpus)} GPU(s): {gpus}\n")

    tmpdir = tempfile.mkdtemp(prefix="pf_multi_gpu_")
    shard_paths = []
    shard_size = -(-len(problems) // len(gpus))  # ceil div, so shards are as even as possible
    for i, gpu in enumerate(gpus):
        shard = problems[i * shard_size : (i + 1) * shard_size]
        dataset_path = os.path.join(tmpdir, f"shard_{gpu}_dataset.jsonl")
        out_path = os.path.join(tmpdir, f"shard_{gpu}_out.jsonl")
        jdump(shard, dataset_path)
        shard_paths.append((gpu, dataset_path, out_path, len(shard)))

    try:
        await asyncio.gather(
            *(
                run_shard(gpu, args, len(gpus), dataset_path, out_path)
                for gpu, dataset_path, out_path, _ in shard_paths
            )
        )

        merged = []
        for gpu, _, out_path, n in shard_paths:
            shard_results = jload(out_path)
            assert len(shard_results) == n, (
                f"gpu={gpu}: expected {n} results, got {len(shard_results)} -- shard may have crashed partway"
            )
            merged.extend(shard_results)

        print(
            format_accuracy(
                merged, args.num_chains, label="Combined accuracy", extra=f", across {len(gpus)} GPUs"
            )
        )

        if args.out:
            jdump(merged, args.out)
            print(f"Wrote {len(merged)} merged results -> {args.out}")
    except BaseException:
        # Only clean up tmpdir on a fully successful run -- every shard's completed results
        # live in there (shard_<gpu>_out.jsonl), and this is the ONLY copy on disk until the
        # final jdump(merged, args.out) above succeeds. A crash on that last write (e.g. a bad
        # --out path) used to still hit the old unconditional `finally: shutil.rmtree(...)`,
        # silently deleting a fully-completed run's only output. Leave it behind instead so a
        # bad --out path costs a fix-and-re-merge, not a full expensive rerun.
        print(f"\nFAILED before finishing -- per-shard results preserved at: {tmpdir}")
        print(f"(each shard's file: {[out_path for _, _, out_path, _ in shard_paths]})")
        raise
    else:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
