#!/usr/bin/env python3
"""Aggregate raw MegaMoE tune CSV into Exact / Shape / Default JSON configs.

Implements:
  - Dynamic per-bucket baseline against __cpp_heuristic__ (zero hardcoded baseline_gemm_id)
  - Skew guard: reject candidates with med_skew_ms > 1.03 * heuristic_skew_ms
  - 1.5% hysteresis smoothing across sorted expected_tokens_per_expert buckets
  - Automatic bucket-level fallbacks list (runner-up / safe generic backup)
  - Multi-level config emission:
      * E{e}_EP{ep}_TK{tk}_H{h}_IH{ih}_CU{cu}.json  (exact topology)
      * TK{tk}_H{h}_IH{ih}_CU{cu}.json              (shape-level mode across EP)
      * DEFAULT_CU{cu}.json                         (layout-wide fallback mode)
  - Markdown summary report with per-bucket speedup vs __cpp_heuristic__
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple

CPP_HEURISTIC_ID = "__cpp_heuristic__"


def _git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-c", f"safe.directory={repo_root}", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


_KERNEL_GEOM_RE = re.compile(
    r"^[a-z0-9_]+\.m(?P<bm>\d+)k(?P<bk>\d+)_n(?P<l1bn>\d+)x(?P<l2bn>\d+)_"
    r"w\d+(?:m\d+x\d+)?_s\d+(?:x\d+)?_c\d+(?:_pin\d+)?(?:_g(?P<qg>\d+))?"
)


def _parse_kernel_geom(kernel_id: str) -> Dict[str, int]:
    m = _KERNEL_GEOM_RE.match(kernel_id or "")
    if not m:
        return {"bm": 0, "bk": 0, "l1_bn": 0, "l2_bn": 0, "quant_group": 0}
    return {
        "bm": int(m.group("bm")),
        "bk": int(m.group("bk")),
        "l1_bn": int(m.group("l1bn")),
        "l2_bn": int(m.group("l2bn")),
        "quant_group": int(m.group("qg")) if m.group("qg") else 0,
    }


def _is_generic_aligned(kernel_id: str) -> bool:
    g = _parse_kernel_geom(kernel_id)
    return g["l1_bn"] <= 512 and g["l2_bn"] <= 512 and g["quant_group"] in (0, 256)


def _select_constraint_aware_fallbacks(
    chosen_kid: str,
    ranked_rows: List[Dict[str, Any]],
    base_score: Optional[float],
    max_regression: float,
    max_fallbacks: int = 2,
) -> List[Dict[str, Any]]:
    """Build up to ``max_fallbacks`` distinct-kernel_id fallbacks that pass the
    zero-regression gate, prioritizing generic-aligned and smaller-BM backups
    whenever the primary choice has special divisibility or large-BM constraints."""
    gated: List[Dict[str, Any]] = []
    seen_kids = {chosen_kid}
    for cand in ranked_rows:
        kid = cand["kernel_id"]
        if kid in seen_kids:
            continue
        cand_score = float(cand["score_ms"])
        if base_score is not None and cand_score > (1.0 + max_regression) * base_score:
            continue
        seen_kids.add(kid)
        gated.append(cand)

    if not gated:
        return []

    chosen_geom = _parse_kernel_geom(chosen_kid)
    need_generic = not _is_generic_aligned(chosen_kid)
    need_small_bm = chosen_geom["bm"] >= 64

    selected: List[Dict[str, Any]] = []
    used: set = set()

    def _add(cand: Dict[str, Any]) -> None:
        kid = cand["kernel_id"]
        if kid in used or len(selected) >= max_fallbacks:
            return
        used.add(kid)
        selected.append({
            "kernel_id": kid,
            "launch": json.loads(cand["launch_json"]) if cand["launch_json"] else {},
        })

    # 1. If primary is constrained (n>512 or non-standard quant_group), guarantee a generic-aligned backup first.
    if need_generic:
        for cand in gated:
            if _is_generic_aligned(cand["kernel_id"]):
                _add(cand)
                break

    # 2. If primary has large BM (>=64), guarantee a smaller-BM backup (for small pool_tokens).
    if need_small_bm:
        for cand in gated:
            c_bm = _parse_kernel_geom(cand["kernel_id"])["bm"]
            if 0 < c_bm < chosen_geom["bm"] and (not need_generic or _is_generic_aligned(cand["kernel_id"])):
                _add(cand)
                break
        if len(selected) < max_fallbacks and not any(
            0 < _parse_kernel_geom(s["kernel_id"])["bm"] < chosen_geom["bm"] for s in selected
        ):
            for cand in gated:
                c_bm = _parse_kernel_geom(cand["kernel_id"])["bm"]
                if 0 < c_bm < chosen_geom["bm"]:
                    _add(cand)
                    break

    # 3. Fill remaining slot (up to 1 for unconstrained primary, up to max_fallbacks for constrained/large-BM)
    # with the fastest runner-up.
    target_count = max_fallbacks if (need_generic or need_small_bm) else 1
    for cand in gated:
        if len(selected) >= target_count:
            break
        _add(cand)

    return selected


def _build_init_policy_rules(
    contract_scores_by_tokens: Dict[int, Dict[Tuple[str, str], float]],
) -> List[Dict[str, Any]]:
    """Collapse per-token winning (weight_layout, buffer_layout) into ordered
    max_tokens_per_rank crossover rules for init_policy_CU{cu}.json."""
    if not contract_scores_by_tokens:
        return []
    ordered_tokens = sorted(contract_scores_by_tokens.keys())
    winners: List[Tuple[int, str, str]] = []
    for tok in ordered_tokens:
        c_map = contract_scores_by_tokens[tok]
        if not c_map:
            continue
        (wl, bl), _ = min(c_map.items(), key=lambda kv: (kv[1], kv[0]))
        winners.append((tok, wl, bl))
    if not winners:
        return []

    rules: List[Dict[str, Any]] = []
    for idx, (tok, wl, bl) in enumerate(winners):
        if rules and rules[-1]["weight_layout"] == wl and rules[-1]["buffer_layout"] == bl:
            rules[-1]["max_tokens_per_rank"] = tok if idx < len(winners) - 1 else None
        else:
            rules.append({
                "max_tokens_per_rank": tok if idx < len(winners) - 1 else None,
                "weight_layout": wl,
                "buffer_layout": bl,
            })
    if rules:
        rules[-1]["max_tokens_per_rank"] = None
    return rules


def _fmt_bucket_key(val: float) -> str:
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    return s if "." in s else f"{s}.0"


def _select_with_hysteresis(
    buckets_rows: Dict[float, List[Dict[str, Any]]],
    min_gain: float,
    skew_guard_ratio: float,
    max_regression: float = 0.005,
    require_baseline: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Pick optimal (kernel_id, launch) + fallbacks per expected_tokens_per_expert.

    Enforces:
      - Baseline requirement (when require_baseline=True): require a valid OK
        __cpp_heuristic__ row before publishing; otherwise emit explicit cpp_fallback.
      - Skew guard: reject candidates with med_skew_ms > skew_guard_ratio * base_skew.
        If NO candidate passes, emit explicit cpp_fallback so runtime does not clamp
        to a neighboring bucket.
      - Zero-regression gate: reject publishing a primary OR fallback slower than
        (1 + max_regression) * base_score (also prevents hysteresis from holding a regression).
    """
    out_buckets: Dict[str, Dict[str, Any]] = {}
    report_rows: List[Dict[str, Any]] = []
    prev_choice: Optional[Tuple[str, str]] = None  # (kernel_id, launch_json)

    for epe in sorted(buckets_rows.keys()):
        all_rows = buckets_rows[epe]
        heur_rows = [r for r in all_rows if r["kernel_id"] == CPP_HEURISTIC_ID]
        heur_row = heur_rows[0] if heur_rows else None
        base_score = float(heur_row["score_ms"]) if heur_row else None
        base_skew = float(heur_row["med_skew_ms"]) if heur_row else None

        k_str = _fmt_bucket_key(epe)
        compiled_rows = [r for r in all_rows if r["kernel_id"] != CPP_HEURISTIC_ID]
        if not compiled_rows:
            # All compiled candidates failed (e.g. INVALID_ACC / TIMEOUT_HANG) while
            # __cpp_heuristic__ succeeded: emit explicit cpp_fallback so runtime does
            # not clamp to a neighboring bucket.
            out_buckets[k_str] = {
                "kernel_id": "",
                "launch": {},
                "mode": "cpp_fallback",
            }
            sample_row = heur_row or all_rows[0]
            report_rows.append({
                "tokens": int(sample_row["tokens"]),
                "epe": epe,
                "kernel_id": "<cpp_fallback: no_valid_candidate>",
                "score_us": (base_score * 1e3) if base_score is not None else None,
                "base_us": (base_score * 1e3) if base_score is not None else None,
                "speedup": 1.0 if base_score is not None else None,
            })
            prev_choice = None
            continue

        sample_row = compiled_rows[0]

        if require_baseline and base_score is None:
            out_buckets[k_str] = {
                "kernel_id": "",
                "launch": {},
                "mode": "cpp_fallback",
            }
            report_rows.append({
                "tokens": int(sample_row["tokens"]),
                "epe": epe,
                "kernel_id": "<cpp_fallback: missing_baseline>",
                "score_us": None,
                "base_us": None,
                "speedup": None,
            })
            prev_choice = None
            continue

        # Apply skew guard against dynamic __cpp_heuristic__ baseline.
        eligible = []
        for r in compiled_rows:
            if base_skew is not None and float(r["med_skew_ms"]) > skew_guard_ratio * base_skew:
                continue
            eligible.append(r)

        if not eligible:
            out_buckets[k_str] = {
                "kernel_id": "",
                "launch": {},
                "mode": "cpp_fallback",
            }
            report_rows.append({
                "tokens": int(sample_row["tokens"]),
                "epe": epe,
                "kernel_id": "<cpp_fallback: skew_guard>",
                "score_us": (base_score * 1e3) if base_score is not None else None,
                "base_us": (base_score * 1e3) if base_score is not None else None,
                "speedup": 1.0 if base_score is not None else None,
            })
            prev_choice = None
            continue

        by_choice: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for r in eligible:
            key = (r["kernel_id"], r["launch_json"])
            if key not in by_choice or float(r["score_ms"]) < float(by_choice[key]["score_ms"]):
                by_choice[key] = r

        ranked_rows = sorted(by_choice.values(), key=lambda r: float(r["score_ms"]))
        best_row = ranked_rows[0]
        chosen_row = best_row

        # Hysteresis: keep previous bucket's choice unless best improves score by > min_gain,
        # AND only if prev_row itself does not regress beyond max_regression vs C++ heuristic.
        if prev_choice is not None and prev_choice in by_choice:
            prev_row = by_choice[prev_choice]
            prev_score = float(prev_row["score_ms"])
            best_score = float(best_row["score_ms"])
            prev_within_gate = (
                base_score is None or prev_score <= (1.0 + max_regression) * base_score
            )
            if prev_within_gate and prev_score > 0 and (prev_score - best_score) / prev_score <= min_gain:
                chosen_row = prev_row

        # Zero-regression gate: do not publish a kernel significantly slower than __cpp_heuristic__.
        chosen_score = float(chosen_row["score_ms"])
        if base_score is not None and chosen_score > (1.0 + max_regression) * base_score:
            out_buckets[k_str] = {
                "kernel_id": "",
                "launch": {},
                "mode": "cpp_fallback",
            }
            report_rows.append({
                "tokens": int(chosen_row["tokens"]),
                "epe": epe,
                "kernel_id": f"<cpp_fallback: regressed {base_score / chosen_score:.3f}x>",
                "score_us": chosen_score * 1e3,
                "base_us": base_score * 1e3,
                "speedup": base_score / chosen_score if chosen_score > 0 else 1.0,
            })
            prev_choice = None
            continue

        prev_choice = (chosen_row["kernel_id"], chosen_row["launch_json"])

        # Build constraint-aware fallbacks (up to 2 distinct kernel_ids) that ALSO pass
        # the zero-regression gate against __cpp_heuristic__.
        fallbacks = _select_constraint_aware_fallbacks(
            chosen_kid=chosen_row["kernel_id"],
            ranked_rows=ranked_rows,
            base_score=base_score,
            max_regression=max_regression,
            max_fallbacks=2,
        )

        entry: Dict[str, Any] = {
            "kernel_id": chosen_row["kernel_id"],
            "launch": json.loads(chosen_row["launch_json"]) if chosen_row["launch_json"] else {},
        }
        if fallbacks:
            entry["fallbacks"] = fallbacks
        out_buckets[k_str] = entry

        speedup = (base_score / chosen_score) if (base_score is not None and chosen_score > 0) else None
        report_rows.append({
            "tokens": int(chosen_row["tokens"]),
            "epe": epe,
            "kernel_id": chosen_row["kernel_id"],
            "score_us": chosen_score * 1e3,
            "base_us": (base_score * 1e3) if base_score is not None else None,
            "speedup": speedup,
        })

    return out_buckets, report_rows


def _aggregate_mode_tables(
    tables: List[Dict[str, Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    """Aggregate multiple exact/shape tables by majority vote per bucket key, preserving fallbacks."""
    all_keys = sorted({float(k) for t in tables for k in t.keys()})
    merged: Dict[str, Dict[str, Any]] = {}
    for kf in all_keys:
        k_str = _fmt_bucket_key(kf)
        votes: Counter = Counter()
        fb_votes: Counter = Counter()
        for t in tables:
            if k_str in t:
                item = t[k_str]
                mode = str(item.get("mode", ""))
                kid = str(item.get("kernel_id", ""))
                ljson = json.dumps(item.get("launch", {}), sort_keys=True)
                votes[(mode, kid, ljson)] += 1
                for fb in item.get("fallbacks", []):
                    fb_kid = str(fb.get("kernel_id", ""))
                    if fb_kid:
                        fb_votes[(fb_kid, json.dumps(fb.get("launch", {}), sort_keys=True))] += 1
        if not votes:
            continue
        ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
        (win_mode, win_kid, win_ljson) = ranked[0][0]
        if win_mode == "cpp_fallback" or not win_kid:
            merged[k_str] = {
                "kernel_id": "",
                "launch": {},
                "mode": "cpp_fallback",
            }
            continue
        entry: Dict[str, Any] = {
            "kernel_id": win_kid,
            "launch": json.loads(win_ljson),
        }
        # Prefer second-most-voted primary (if distinct and not cpp_fallback) or top fallback votes.
        raw_fb_cands = [
            (kid, ljson) for (mode, kid, ljson), _ in ranked[1:]
            if mode != "cpp_fallback" and kid and kid != win_kid
        ] + [
            pair for pair, _ in sorted(fb_votes.items(), key=lambda kv: (-kv[1], kv[0][0]))
            if pair[0] != win_kid
        ]
        dedup_fb: List[Tuple[str, str]] = []
        seen_fb = {win_kid}
        for pair in raw_fb_cands:
            if pair[0] not in seen_fb:
                seen_fb.add(pair[0])
                dedup_fb.append(pair)
        if dedup_fb:
            need_gen = not _is_generic_aligned(win_kid)
            win_bm = _parse_kernel_geom(win_kid)["bm"]
            need_sbm = win_bm >= 64
            chosen_fbs: List[Tuple[str, str]] = []
            if need_gen:
                for pair in dedup_fb:
                    if _is_generic_aligned(pair[0]):
                        chosen_fbs.append(pair)
                        break
            if need_sbm:
                for pair in dedup_fb:
                    if pair not in chosen_fbs and 0 < _parse_kernel_geom(pair[0])["bm"] < win_bm:
                        chosen_fbs.append(pair)
                        break
            limit = 2 if (need_gen or need_sbm) else 1
            for pair in dedup_fb:
                if len(chosen_fbs) >= limit:
                    break
                if pair not in chosen_fbs:
                    chosen_fbs.append(pair)
            entry["fallbacks"] = [
                {"kernel_id": fb_kid, "launch": json.loads(fb_ljson)}
                for fb_kid, fb_ljson in chosen_fbs
            ]
        merged[k_str] = entry
    return merged


def aggregate_csv(
    csv_path: Path,
    config_root: Path,
    min_gain: float = 0.015,
    skew_guard_ratio: float = 1.03,
    max_regression: float = 0.005,
    require_baseline: bool = True,
    report_path: Optional[Path] = None,
    git_sha: Optional[str] = None,
) -> List[Path]:
    rows_ok: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status") == "OK" and row.get("score_ms"):
                rows_ok.append(row)

    if not rows_ok:
        raise ValueError(f"No valid OK rows found in {csv_path}")

    sha = git_sha or _git_sha(config_root.parents[2] if len(config_root.parents) >= 3 else Path.cwd())
    sha = git_sha or _git_sha(Path(__file__).resolve().parents[2])
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    grouped: Dict[Tuple[Any, ...], Dict[float, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows_ok:
        gkey = (
            r["arch"],
            int(r["num_cus"]),
            r["quant_mode"],
            r["transport"],
            r["weight_layout"],
            r["buffer_layout"],
            int(r["num_experts"]),
            int(r["num_ranks"]),
            int(r["num_topk"]),
            int(r["hidden"]),
            int(r["intermediate_hidden"]),
        )
        grouped[gkey][float(r["expected_tokens_per_expert"])].append(r)

    written_paths: List[Path] = []
    shape_buckets_pool: Dict[Tuple[Any, ...], List[Dict[str, Dict[str, Any]]]] = defaultdict(list)
    default_buckets_pool: Dict[Tuple[Any, ...], List[Dict[str, Dict[str, Any]]]] = defaultdict(list)
    md_lines: List[str] = ["# MegaMoE Tune Report\n"]

    for gkey, epe_map in sorted(grouped.items()):
        arch, num_cus, qmode, transport, wlayout, blayout, E, EP, TK, H, IH = gkey
        buckets, rep_rows = _select_with_hysteresis(
            epe_map,
            min_gain=min_gain,
            skew_guard_ratio=skew_guard_ratio,
            max_regression=max_regression,
            require_baseline=require_baseline,
        )
        out_dir = config_root / arch / qmode / transport / wlayout
        out_dir.mkdir(parents=True, exist_ok=True)

        exact_path = out_dir / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{num_cus}.json"
        payload = {
            "schema_version": 2,
            "meta": {
                "arch": arch,
                "num_cus": num_cus,
                "quant_mode": qmode,
                "transport": transport,
                "weight_layout": wlayout,
                "buffer_layout": blayout,
                "bucket_key": "expected_tokens_per_expert",
                "empty_rank_policy": "capacity_expected",
                "git_sha": sha,
                "tuned_at": now_iso,
                "shape": {
                    "num_experts": E,
                    "num_ranks": EP,
                    "num_topk": TK,
                    "hidden": H,
                    "intermediate_hidden": IH,
                },
            },
            "buckets": buckets,
        }
        exact_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written_paths.append(exact_path)

        shape_buckets_pool[(arch, num_cus, qmode, transport, wlayout, blayout, TK, H, IH)].append(buckets)
        default_buckets_pool[(arch, num_cus, qmode, transport, wlayout, blayout)].append(buckets)

        md_lines.append(f"## {qmode} `E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{num_cus}` ({arch}, {transport})\n")
        md_lines.append("| Tokens | Exp Tok/Exp | Selected `kernel_id` | Tuned (us) | C++ Heuristic (us) | Speedup |")
        md_lines.append("| ---: | ---: | :--- | ---: | ---: | ---: |")
        for rr in rep_rows:
            score_s = f"{rr['score_us']:.1f}" if rr["score_us"] is not None else "-"
            base_s = f"{rr['base_us']:.1f}" if rr["base_us"] is not None else "-"
            sp_s = f"{rr['speedup']:.3f}x" if rr["speedup"] is not None else "N/A"
            md_lines.append(
                f"| {rr['tokens']} | {rr['epe']:.3f} | `{rr['kernel_id']}` | "
                f"{score_s} | {base_s} | {sp_s} |"
            )
        md_lines.append("")

    for skey, tables in sorted(shape_buckets_pool.items()):
        arch, num_cus, qmode, transport, wlayout, blayout, TK, H, IH = skey
        out_dir = config_root / arch / qmode / transport / wlayout
        shape_path = out_dir / f"TK{TK}_H{H}_IH{IH}_CU{num_cus}.json"
        payload = {
            "schema_version": 2,
            "meta": {
                "arch": arch,
                "num_cus": num_cus,
                "quant_mode": qmode,
                "transport": transport,
                "weight_layout": wlayout,
                "buffer_layout": blayout,
                "bucket_key": "expected_tokens_per_expert",
                "empty_rank_policy": "capacity_expected",
                "git_sha": sha,
                "tuned_at": now_iso,
                "shape": {"num_topk": TK, "hidden": H, "intermediate_hidden": IH},
            },
            "buckets": _aggregate_mode_tables(tables),
        }
        shape_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written_paths.append(shape_path)

    for dkey, tables in sorted(default_buckets_pool.items()):
        arch, num_cus, qmode, transport, wlayout, blayout = dkey
        out_dir = config_root / arch / qmode / transport / wlayout
        default_path = out_dir / f"DEFAULT_CU{num_cus}.json"
        payload = {
            "schema_version": 2,
            "meta": {
                "arch": arch,
                "num_cus": num_cus,
                "quant_mode": qmode,
                "transport": transport,
                "weight_layout": wlayout,
                "buffer_layout": blayout,
                "bucket_key": "expected_tokens_per_expert",
                "empty_rank_policy": "capacity_expected",
                "git_sha": sha,
                "tuned_at": now_iso,
            },
            "buckets": _aggregate_mode_tables(tables),
        }
        default_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written_paths.append(default_path)

    # Cross-contract init_policy_CU{cu}.json generation (Tier 1) whenever multiple
    # (weight_layout, buffer_layout) contracts were benchmarked for the same (arch, cu, qmode, transport).
    policy_scores: Dict[Tuple[Any, ...], Dict[str, Dict[int, Dict[Tuple[str, str], float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    policy_contracts_seen: Dict[Tuple[Any, ...], set] = defaultdict(set)
    for r in rows_ok:
        if r["kernel_id"] == CPP_HEURISTIC_ID:
            continue
        pkey = (r["arch"], int(r["num_cus"]), r["quant_mode"], r["transport"])
        skey_str = f"TK{int(r['num_topk'])}_H{int(r['hidden'])}_IH{int(r['intermediate_hidden'])}"
        tok = int(r["tokens"])
        c_pair = (r["weight_layout"], r["buffer_layout"])
        policy_contracts_seen[pkey].add(c_pair)
        score = float(r["score_ms"])
        prev = policy_scores[pkey][skey_str][tok].get(c_pair)
        if prev is None or score < prev:
            policy_scores[pkey][skey_str][tok][c_pair] = score

    for pkey, contracts_set in sorted(policy_contracts_seen.items()):
        if len(contracts_set) < 2:
            continue
        arch, num_cus, qmode, transport = pkey
        policy_dir = config_root / arch / qmode / transport
        policy_dir.mkdir(parents=True, exist_ok=True)
        policy_path = policy_dir / f"init_policy_CU{num_cus}.json"
        shape_policies: Dict[str, Any] = {}
        for skey_str, tok_map in sorted(policy_scores[pkey].items()):
            rules = _build_init_policy_rules(tok_map)
            if rules:
                shape_policies[skey_str] = {"rules": rules}
        if shape_policies:
            pol_payload = {
                "schema_version": 2,
                "meta": {
                    "arch": arch,
                    "num_cus": num_cus,
                    "quant_mode": qmode,
                    "transport": transport,
                    "git_sha": sha,
                    "tuned_at": now_iso,
                },
                "shape_policies": shape_policies,
            }
            policy_path.write_text(json.dumps(pol_payload, indent=2) + "\n", encoding="utf-8")
            written_paths.append(policy_path)

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return written_paths


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate MegaMoE raw tune CSV into JSON config tables")
    p.add_argument("--input-csv", required=True)
    p.add_argument(
        "--config-root",
        default=str(Path(__file__).resolve().parents[2] / "deepgemm" / "mega" / "configs"),
    )
    p.add_argument("--min-gain", type=float, default=0.015)
    p.add_argument("--skew-guard-ratio", type=float, default=1.03)
    p.add_argument("--max-regression", type=float, default=0.005)
    p.add_argument("--allow-missing-baseline", action="store_true")
    p.add_argument("--report-md", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = aggregate_csv(
        csv_path=Path(args.input_csv),
        config_root=Path(args.config_root),
        min_gain=args.min_gain,
        skew_guard_ratio=args.skew_guard_ratio,
        max_regression=args.max_regression,
        require_baseline=not args.allow_missing_baseline,
        report_path=Path(args.report_md) if args.report_md else None,
    )
    print(f"[aggregate_configs] wrote {len(paths)} config files:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
