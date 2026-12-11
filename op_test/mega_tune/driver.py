#!/usr/bin/env python3
"""Outer supervisor driver for MegaMoE offline tuning.

Features:
  - hy-smi / rocm-smi GPU idle pre-flight guard (double sample)
  - Per-case subprocess isolation with heartbeat hang watchdog + auto-resume
  - --emit-only mode to re-aggregate an existing CSV without running GPUs
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore

from aggregate_configs import aggregate_csv
from runners import create_runner
from worker_bench import CSV_FIELDS, assert_no_tactic_env_overrides


def _load_cases_file(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    if yaml is None:
        raise RuntimeError(
            "PyYAML is required to load .yml case files (pip install pyyaml), "
            "or pass a .json case file."
        )
    return yaml.safe_load(text)


def _sample_gpu_util() -> Optional[List[float]]:
    """Return per-GPU utilization (%) via rocm-smi or hy-smi, or None if unavailable."""
    for cmd in (["/opt/dtk/bin/rocm-smi", "--showuse"], ["/opt/hyhal/bin/hy-smi"]):
        if not Path(cmd[0]).is_file():
            continue
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=10)
            vals = [float(m) for m in re.findall(r"HCU use[^:]*:\s*(\d+(?:\.\d+)?)", out)]
            if vals:
                return vals
        except Exception:
            continue
    return None


def _check_gpus_idle(num_ranks: int, wait_idle: bool, max_util: float = 5.0) -> None:
    vis = os.environ.get("HIP_VISIBLE_DEVICES", "").strip()
    target_ids = [int(x) for x in vis.split(",") if x.strip()] if vis else list(range(num_ranks))
    target_ids = target_ids[:num_ranks]

    deadline = time.time() + (600.0 if wait_idle else 0.0)
    while True:
        s1 = _sample_gpu_util()
        if s1 is None:
            return
        time.sleep(2.0)
        s2 = _sample_gpu_util() or s1
        busy = [
            (gid, max(s1[gid], s2[gid]))
            for gid in target_ids
            if gid < len(s1) and gid < len(s2) and max(s1[gid], s2[gid]) > max_util
        ]
        if not busy:
            return
        if not wait_idle or time.time() >= deadline:
            raise RuntimeError(
                f"Target GPUs are not idle (util > {max_util}%): {busy}. "
                "Wait for idle GPUs, pass --wait-gpu-idle, or pass --skip-idle-check."
            )
        print(f"[driver] waiting for idle GPUs (busy={busy})...", flush=True)
        time.sleep(5.0)


def _append_hang_row(csv_path: Path, case: Dict[str, Any], cfg: Dict[str, Any], hb: Dict[str, Any]) -> None:
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    T = int(hb.get("tokens", 0))
    E = int(case["num_experts"])
    EP = int(case["num_ranks"])
    TK = int(case["num_topk"])
    epe = round(float(T * EP * TK) / float(E), 6) if E > 0 else 0.0
    row = {k: "" for k in CSV_FIELDS}
    row.update({
        "case_name": case["name"],
        "arch": hb.get("arch", ""),
        "num_cus": hb.get("num_cus", ""),
        "quant_mode": hb.get("quant_mode", cfg["quant_mode"]),
        "transport": hb.get("transport", cfg.get("transport", "ipc")),
        "weight_layout": hb.get("weight_layout", cfg.get("weight_layout", "")),
        "buffer_layout": hb.get("buffer_layout", cfg.get("buffer_layout", "")),
        "num_experts": E,
        "num_ranks": EP,
        "num_topk": TK,
        "hidden": case["hidden"],
        "intermediate_hidden": case["intermediate_hidden"],
        "tokens": T,
        "expected_tokens_per_expert": epe,
        "kernel_id": hb.get("kernel_id", ""),
        "launch_json": hb.get("launch_json", "{}"),
        "stage": hb.get("stage", ""),
        "status": "TIMEOUT_HANG",
    })
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)
        f.flush()


def _run_case_with_watchdog(
    case: Dict[str, Any],
    cfg: Dict[str, Any],
    csv_path: Path,
    hb_path: Path,
    args: argparse.Namespace,
) -> None:
    worker_py = Path(__file__).resolve().parent / "worker_bench.py"
    tokens_str = ",".join(str(t) for t in case["tokens"])
    max_restarts = 8

    for attempt in range(max_restarts):
        cmd: List[str] = [
            sys.executable,
            str(worker_py),
            "--case-name", str(case["name"]),
            "--quant-mode", str(cfg["quant_mode"]),
            "--num-experts", str(case["num_experts"]),
            "--num-ranks", str(case["num_ranks"]),
            "--num-topk", str(case["num_topk"]),
            "--hidden", str(case["hidden"]),
            "--intermediate-hidden", str(case["intermediate_hidden"]),
            "--tokens", tokens_str,
            "--transport", str(cfg.get("transport", "ipc")),
            "--cache-mode", str(args.cache_mode),
            "--output-csv", str(csv_path),
            "--heartbeat-file", str(hb_path),
            "--warmup", str(args.warmup),
            "--iters", str(args.iters),
            "--repeats", str(args.repeats),
            "--port", str(args.base_port + attempt),
        ]
        if args.resume or attempt > 0:
            cmd.append("--resume")
        if args.force_resume:
            cmd.append("--force-resume")
        if args.gemm_only:
            cmd.append("--gemm-only")
        if args.no_prune:
            cmd.append("--no-prune")
        if args.adaptive_anchors:
            cmd.append("--adaptive-anchors")
        if args.check_rank_imbalance:
            cmd.append("--check-rank-imbalance")

        if hb_path.exists():
            hb_path.unlink(missing_ok=True)

        print(f"[driver] launching case={case['name']} attempt={attempt + 1}", flush=True)
        proc = subprocess.Popen(cmd, start_new_session=True)
        timed_out = False

        while True:
            rc = proc.poll()
            if rc is not None:
                break
            if hb_path.is_file():
                try:
                    hb = json.loads(hb_path.read_text(encoding="utf-8"))
                    elapsed = time.time() - float(hb.get("start_ts", time.time()))
                    if elapsed > args.candidate_timeout:
                        print(
                            f"[driver] TIMEOUT_HANG ({elapsed:.1f}s > {args.candidate_timeout}s) "
                            f"on case={case['name']} T={hb.get('tokens')} kernel_id={hb.get('kernel_id')}",
                            flush=True,
                        )
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        proc.wait()
                        _append_hang_row(csv_path, case, cfg, hb)
                        timed_out = True
                        break
                except Exception:
                    pass
            time.sleep(1.0)

        if not timed_out:
            if rc == 0:
                return
            raise RuntimeError(f"worker_bench.py failed for case={case['name']} with exit code {rc}")

    raise RuntimeError(f"case={case['name']} exceeded max_restarts={max_restarts} due to hangs")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MegaMoE offline tune supervisor")
    p.add_argument("--cases", required=True, help="Path to YAML/JSON cases file")
    p.add_argument("--output-dir", default="/tmp/mega_tune_out")
    p.add_argument(
        "--config-root",
        default=str(Path(__file__).resolve().parents[2] / "deepgemm" / "mega" / "configs"),
    )
    p.add_argument("--only-cases", default="", help="Comma-separated case names to run")
    p.add_argument("--cache-mode", default="cold", choices=["cold", "warm"])
    p.add_argument("--candidate-timeout", type=float, default=60.0)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--min-gain", type=float, default=0.015)
    p.add_argument("--gemm-only", action="store_true")
    p.add_argument("--no-prune", action="store_true")
    p.add_argument("--adaptive-anchors", action="store_true")
    p.add_argument("--check-rank-imbalance", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force-resume", action="store_true")
    p.add_argument("--allow-missing-baseline", action="store_true")
    p.add_argument("--emit-only", action="store_true", help="Skip GPU runs; only aggregate existing CSV")
    p.add_argument("--skip-aggregate", action="store_true")
    p.add_argument("--wait-gpu-idle", action="store_true")
    p.add_argument("--skip-idle-check", action="store_true")
    p.add_argument("--base-port", type=int, default=29561)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = _load_cases_file(Path(args.cases))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "raw_results.csv"
    hb_path = out_dir / "heartbeat.json"

    if not args.emit_only:
        create_runner(str(cfg["quant_mode"]))
        assert_no_tactic_env_overrides(str(cfg["quant_mode"]))
        only_set = {x.strip() for x in args.only_cases.split(",") if x.strip()}
        selected_cases = [
            c for c in cfg["cases"]
            if not only_set or c["name"] in only_set
        ]
        if not args.skip_idle_check and selected_cases:
            max_ranks = max(int(c["num_ranks"]) for c in selected_cases)
            _check_gpus_idle(max_ranks, wait_idle=args.wait_gpu_idle)

        for idx, case in enumerate(selected_cases):
            args.base_port += idx * 10
            _run_case_with_watchdog(case, cfg, csv_path, hb_path, args)

    if not args.skip_aggregate and csv_path.is_file():
        report_md = out_dir / "tune_report.md"
        paths = aggregate_csv(
            csv_path=csv_path,
            config_root=Path(args.config_root),
            min_gain=args.min_gain,
            require_baseline=not args.allow_missing_baseline,
            report_path=report_md,
        )
        print(f"[driver] aggregated {len(paths)} JSON configs; report -> {report_md}", flush=True)


if __name__ == "__main__":
    main()
