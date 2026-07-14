"""
00_preflight.py -- run this FIRST on every node, before anything else.

Rationale: the nodes are named skampere* but contain B200s (Blackwell, sm_100).
Node names are not claims about hardware. A stale torch/vLLM on Blackwell does not
fail loudly -- it silently falls back to slow kernels, and you discover this four days
into a filtering job. So we assert instead of assuming.

    python scripts/00_preflight.py
"""
import sys, subprocess

FAILS, WARNS = [], []

def check(name, cond, msg=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {msg}" if msg and not cond else ""))
    if not cond:
        FAILS.append(f"{name}: {msg}")

def warn(name, cond, msg=""):
    print(f"  [{'ok' if cond else 'WARN'}] {name}" + (f"  -- {msg}" if msg and not cond else ""))
    if not cond:
        WARNS.append(f"{name}: {msg}")

def main():
    print("\n=== 1. python ===")
    v = sys.version_info
    check("python == 3.12", v[:2] == (3, 12),
        f"got {v.major}.{v.minor}; SkyRL requires 3.12 (Ray cluster requirement). "
        f"3.13 breaks vllm/ray wheel resolution.")
    print(f"       {sys.executable}")


    print("\n=== 2. torch / cuda / device ===")
    try:
        import torch
        print(f"       torch={torch.__version__} cuda={torch.version.cuda}")
        check("cuda available", torch.cuda.is_available())
        cc = torch.cuda.get_device_capability()
        name = torch.cuda.get_device_name(0)
        n = torch.cuda.device_count()
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"       {n} x {name}, {mem:.0f} GB, sm_{cc[0]}{cc[1]}")

        tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])

        if cc[0] >= 10:  # Blackwell
            print("       -> BLACKWELL detected. Version floors are strict.")
            check("torch >= 2.7 (Blackwell)", tv >= (2, 7),
                f"torch {torch.__version__} has no sm_100 kernels. Blackwell needs torch>=2.7.")
            check("cuda >= 12.8 (Blackwell)",
                tuple(int(x) for x in (torch.version.cuda or "0.0").split(".")) >= (12, 8),
                f"cuda {torch.version.cuda}; Blackwell needs 12.8+.")
            warn("no FP8/FA3 assumptions", True,
                "FA3 is Hopper-only; make sure vllm picks FLASHINFER or a Blackwell FA build.")
        check("bf16 supported", torch.cuda.is_bf16_supported())

        # a real kernel must actually run -- version strings can lie about what compiled
        x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        _ = (x @ x).sum().item()
        torch.cuda.synchronize()
        check("bf16 matmul executes on device", True)
    except Exception as e:
        check("torch import + cuda smoke test", False, repr(e))


    print("\n=== 3. vllm ===")
    try:
        import vllm
        print(f"       vllm={vllm.__version__}")
        vv = tuple(int(x) for x in vllm.__version__.split(".")[:2])
        warn("vllm not the legacy 0.9.x pin", vv >= (0, 10),
            "SkyRL docs mention vllm==0.9.2 for the legacy ray-2.44 path. "
            "Do NOT use that on Blackwell.")
    except Exception as e:
        check("vllm import", False, repr(e))


    print("\n=== 4. ray ===")
    try:
        import ray
        print(f"       ray={ray.__version__}")
        rv = tuple(int(x) for x in ray.__version__.split(".")[:3])
        check("ray not 2.47.0/2.47.1", rv[:3] not in [(2, 47, 0), (2, 47, 1)],
            "known uv+ray integration bugs; use >= 2.48.0")
        warn("ray >= 2.48", rv >= (2, 48, 0), "recommended by SkyRL")
    except Exception as e:
        check("ray import", False, repr(e))


    print("\n=== 5. libnuma ===")
    # missing libnuma surfaces much later as:
    #   AttributeError: ray::FSDPRefWorkerBase.offload_to_cpu: undefined symbol: numa_parse_nodestring
    import ctypes.util
    check("libnuma findable", ctypes.util.find_library("numa") is not None,
        "build numactl to $HOME/.local and export CPATH/LIBRARY_PATH/LD_LIBRARY_PATH")


    print("\n=== 6. vllm actually generates on the policy model ===")
    print("       (skipped by default -- it loads the model. run with --full)")
    if "--full" in sys.argv:
        from vllm import LLM, SamplingParams
        from common import POLICY_MODEL
        llm = LLM(POLICY_MODEL, tensor_parallel_size=1, max_model_len=8192,
                gpu_memory_utilization=0.60)
        o = llm.generate(["What is 2+2? Answer briefly."],
                        SamplingParams(max_tokens=32, temperature=0))
        txt = o[0].outputs[0].text
        print(f"       -> {txt!r}")
        check("vllm generated non-empty output", len(txt.strip()) > 0)


    print("\n=== 7. prompt template (the highest-value 30 seconds in this project) ===")
    print("       run: python skyrl/prompt_patch.py --selftest")


    print("\n" + "=" * 70)
    if FAILS:
        print("PREFLIGHT FAILED. Do not launch anything.")
        for f in FAILS: print("  - " + f)
        sys.exit(1)
    print("PREFLIGHT PASSED." + (f" ({len(WARNS)} warnings)" if WARNS else ""))
    for w in WARNS: print("  ~ " + w)

if __name__ == "__main__":
    main()
