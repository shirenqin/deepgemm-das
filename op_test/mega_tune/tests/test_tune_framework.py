#!/usr/bin/env python3
"""CI-ready regression test suite for MegaMoE Tune framework.

Covers:
  1. Tier-1 policy.py (resolve_init_contract priority, corrupted JSON fallback, layout fingerprint)
  2. Tier-2 dispatcher.py (explicit cpp_fallback, ctas_per_cu/grid_size launch validation,
     corrupted JSON graceful degradation, 3-mode DG_MEGA_TACTIC selector)
  3. aggregate_configs.py (missing baseline gate, skew/regression gate -> explicit cpp_fallback,
     fallback zero-regression gate, constraint-aware fallbacks for n>512 & bm>=64,
     cross-contract init_policy_CU{cu}.json generation)
  4. worker_bench.py (L0 spill_bytes pruning, L2 log-anchor selection, --resume sidecar
     metadata validation & full-context row filtering)
  5. codegen_aot_whitelist.py (exact 64-bit FNV-1a hash parity with C++ _C extension,
     header generation including primary + fallbacks + built-in safe fallbacks)

Usage:
    python3 op_test/mega_tune/tests/test_tune_framework.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "op_test" / "mega_tune") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "op_test" / "mega_tune"))

# Load the Python-only tune package from the checkout for host-only tests.
_tune_spec = importlib.util.spec_from_file_location(
    "megamoe_tune", REPO_ROOT / "deepgemm" / "mega" / "tune" / "__init__.py"
)
_tune_module = importlib.util.module_from_spec(_tune_spec)
sys.modules[_tune_spec.name] = _tune_module
_tune_spec.loader.exec_module(_tune_module)

from megamoe_tune.dispatcher import InitContract, MegaMoeDispatcher
from megamoe_tune.policy import (
    resolve_init_contract,
    stamp_weight_layout,
    verify_weight_layout,
)
from aggregate_configs import aggregate_csv
from worker_bench import (
    CSV_FIELDS,
    _load_resume_state,
    _prune_by_spill_bytes,
    _select_log_anchor_indices,
    _validate_or_write_run_meta,
)

# Load codegen_aot_whitelist dynamically
_cg_spec = importlib.util.spec_from_file_location(
    "codegen_aot_whitelist", str(REPO_ROOT / "csrc" / "megamoe" / "codegen_aot_whitelist.py")
)
_cg_mod = importlib.util.module_from_spec(_cg_spec)
_cg_spec.loader.exec_module(_cg_mod)

try:
    import deepgemm.mega._C as _C
except ImportError:
    _C = None


CONTRACT_WFP4A8 = InitContract(
    quant_mode="wfp4a8",
    weight_layout="hipc_n32_tile256_bf8",
    buffer_layout="decode_phased",
    transport="ipc",
)
ARCH = "gfx938"
NUM_CUS = 72
E, EP, TK, H, IH = 384, 8, 6, 5120, 2304


def _mock_metas():
    return {
        "wfp4a8_decode.m16k128_n128x128_w4_s2_c4": {
            "handle": 0, "schedule": "wfp4a8_decode", "bm": 16, "bk": 128,
            "l1_bn": 128, "l2_bn": 128, "ctas_per_cu": 4, "supported_ndisp": [],
            "spec": {"schedule": "wfp4a8_decode", "bm": 16, "l1_bn": 128, "l2_bn": 128, "ctas_per_cu": 4},
        },
        "wfp4a8_decode.m16k128_n128x256_w4_s2_c4": {
            "handle": 1, "schedule": "wfp4a8_decode", "bm": 16, "bk": 128,
            "l1_bn": 128, "l2_bn": 256, "ctas_per_cu": 4, "supported_ndisp": [],
            "spec": {"schedule": "wfp4a8_decode", "bm": 16, "l1_bn": 128, "l2_bn": 256, "ctas_per_cu": 4},
        },
        "wfp4a8_decode.m16k128_n256x256_w4_s2_c4": {
            "handle": 2, "schedule": "wfp4a8_decode", "bm": 16, "bk": 128,
            "l1_bn": 256, "l2_bn": 256, "ctas_per_cu": 4, "supported_ndisp": [],
            "spec": {"schedule": "wfp4a8_decode", "bm": 16, "l1_bn": 256, "l2_bn": 256, "ctas_per_cu": 4},
        },
    }


def _make_row(tokens, kid, score_ms, skew_ms=None, stage=1, status="OK", launch_json="{}", **overrides):
    epe = round(float(tokens * EP * TK) / float(E), 6)
    row = {k: "" for k in CSV_FIELDS}
    row.update({
        "case_name": "test_case",
        "arch": ARCH,
        "num_cus": NUM_CUS,
        "quant_mode": "wfp4a8",
        "transport": "ipc",
        "weight_layout": "hipc_n32_tile256_bf8",
        "buffer_layout": "decode_phased",
        "num_experts": E,
        "num_ranks": EP,
        "num_topk": TK,
        "hidden": H,
        "intermediate_hidden": IH,
        "tokens": tokens,
        "expected_tokens_per_expert": epe,
        "kernel_id": kid,
        "launch_json": launch_json,
        "stage": stage,
        "status": status,
        "cos_sim": 0.9999,
        "max_abs": 0.01,
        "med_balanced_ms": score_ms,
        "med_skew_ms": skew_ms if skew_ms is not None else score_ms,
        "score_ms": score_ms,
        "num_regs": 128,
        "spill_bytes": 0,
        "max_occ_per_cu": 5,
    })
    row.update(overrides)
    return row


def _write_csv(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


class TestTuneFramework(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in (
            "DG_MEGA_TACTIC", "DG_MEGA_CONFIG", "DG_MEGA_LOG_TACTIC",
            "DG_MEGA_HT_ON_EMPTY", "DG_MEGA_CFG_ACTUAL", "DG_MEGA_ENABLE_RING",
            "DG_MEGA_DISABLE_RING", "MEGAMOE_W8A8_DECODE_OPT_ENABLE",
        ):
            os.environ.pop(key, None)

    def test_wfp4a8_init_policy(self):
        policy_args = dict(
            quant_mode="wfp4a8", transport="ipc", arch=ARCH, num_cus=NUM_CUS,
            num_topk=TK, hidden=H, intermediate_hidden=IH,
        )
        config_root = REPO_ROOT / "deepgemm" / "mega" / "configs"
        policy_file = config_root / ARCH / "wfp4a8" / "ipc" / "init_policy.json"
        data = json.loads(policy_file.read_text(encoding="utf-8"))
        rules = data["shape_policies"][f"TK{TK}_H{H}_IH{IH}"]["rules"]
        tested_tokens = rules[0]["tested_tokens_per_rank"]
        self.assertEqual(tested_tokens, [1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
        for cap in tested_tokens:
            contract = resolve_init_contract(**policy_args, num_max_tokens_per_rank=cap)
            self.assertEqual(contract.weight_layout, "hipc_n32_tile256_bf8")
            self.assertEqual(contract.buffer_layout, "decode_phased")
            self.assertEqual(contract.scale_mode, "channelwise_fp32")
        with self.assertRaisesRegex(ValueError, "No WFP4A8 init policy"):
            resolve_init_contract(**policy_args, num_max_tokens_per_rank=513)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / policy_file.relative_to(config_root)
            path.parent.mkdir(parents=True)
            rules.append({
                "max_tokens_per_rank": None, "weight_layout": "prefill_test_layout",
                "buffer_layout": "unified_full", "scale_mode": "prefill_test_scale",
            })
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(
                resolve_init_contract(**policy_args, config_root=root, num_max_tokens_per_rank=256).buffer_layout,
                "decode_phased",
            )
            prefill = resolve_init_contract(**policy_args, config_root=root, num_max_tokens_per_rank=513)
            self.assertEqual(prefill.weight_layout, "prefill_test_layout")
            self.assertEqual(prefill.scale_mode, "prefill_test_scale")

    def test_empty_registry_ignores_tune_overrides(self):
        with patch.dict(os.environ, DG_MEGA_TACTIC="unregistered", DG_MEGA_CONFIG="invalid.json"):
            dispatcher = MegaMoeDispatcher(
                contract=InitContract("w8a8_fp8", "w6_interleave8", "unified_full", "ipc"),
                arch=ARCH, num_cus=NUM_CUS, num_experts=E, num_ranks=EP,
                num_topk=TK, hidden=H, intermediate_hidden=IH,
                num_max_tokens_per_rank=64, pool_tokens=0, ring_pool_tokens=0,
                kernel_metas={}, build_launch_config=None,
            )
            self.assertFalse(dispatcher.has_env_override)
            self.assertFalse(dispatcher.loaded_table_paths)
            self.assertEqual(dispatcher.select(4).kernel_handle, -1)

    def test_policy_resolution_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            pol_dir = td / ARCH / "wfp4a8" / "ipc"
            pol_dir.mkdir(parents=True, exist_ok=True)
            pol_path = pol_dir / f"init_policy_CU{NUM_CUS}.json"
            pol_path.write_text(json.dumps({
                "schema_version": 2,
                "shape_policies": {
                    f"TK{TK}_H{H}_IH{IH}": {
                        "rules": [
                            {"max_tokens_per_rank": 128, "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased"},
                            {"max_tokens_per_rank": None, "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "wfp4a8_prefill"},
                        ]
                    }
                }
            }), encoding="utf-8")

            c_small = resolve_init_contract(
                "wfp4a8", "ipc", ARCH, NUM_CUS, TK, H, IH, num_max_tokens_per_rank=64, config_root=td
            )
            self.assertEqual(c_small.weight_layout, "hipc_n32_tile256_bf8")
            self.assertEqual(c_small.buffer_layout, "decode_phased")

            c_large = resolve_init_contract(
                "wfp4a8", "ipc", ARCH, NUM_CUS, TK, H, IH, num_max_tokens_per_rank=256, config_root=td
            )
            self.assertEqual(c_large.buffer_layout, "wfp4a8_prefill")

            # Corrupted policy JSON falls back gracefully to built-in default
            pol_path.write_text("{corrupt", encoding="utf-8")
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                c_def = resolve_init_contract(
                    "wfp4a8", "ipc", ARCH, NUM_CUS, TK, H, IH, num_max_tokens_per_rank=64, config_root=td
                )
                self.assertTrue(any("corrupted init policy" in str(w.message) for w in wlist))
            self.assertEqual(c_def.buffer_layout, "decode_phased")

            # Non-onboarded precisions have no placeholder contracts or runners.
            for unused in ("w4a8", "w8a8_fp8", "w8a8_int8"):
                with self.assertRaises(ValueError):
                    resolve_init_contract(unused, "ipc", ARCH, NUM_CUS, TK, H, IH, num_max_tokens_per_rank=64)

            import runners as _runners_mod
            self.assertEqual(set(_runners_mod.RUNNER_TYPES.keys()), {"wfp4a8"})
            r = _runners_mod.create_runner("wfp4a8")
            self.assertEqual(r.default_min_cos_sim, 0.999)
            self.assertEqual(r.default_max_rel_l2, 0.03)

            # Layout fingerprint stamp & mismatch detection
            class DummyTensor:
                pass
            t = DummyTensor()
            stamp_weight_layout(t, "hipc_n32_tile256_bf8")
            verify_weight_layout(t, "hipc_n32_tile256_bf8")
            with self.assertRaises(RuntimeError):
                verify_weight_layout(t, "w6_interleave8")

    def test_regression_gate_fallbacks_and_init_policy_gen(self):
        metas = _mock_metas()
        k0, k1, k2 = sorted(metas.keys())

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            csv_path = td / "raw.csv"
            cfg_root = td / "configs"
            rep_path = td / "report.md"

            rows = [
                # T=1: missing baseline -> explicit cpp_fallback
                _make_row(1, k0, 0.100),
                # T=2: all candidates regressed -> explicit cpp_fallback
                _make_row(2, "__cpp_heuristic__", 0.200),
                _make_row(2, k0, 0.204),
                # T=3: all compiled candidates failed (only __cpp_heuristic__ OK) -> explicit cpp_fallback
                _make_row(3, "__cpp_heuristic__", 0.300),
                # T=4: k0 fastest, k1 regressed (must NOT be fallback), k2 within gate (valid fallback)
                _make_row(4, "__cpp_heuristic__", 0.400),
                _make_row(4, k0, 0.360),
                _make_row(4, k1, 0.408),
                _make_row(4, k2, 0.401),
            ]
            _write_csv(csv_path, rows)
            aggregate_csv(csv_path, cfg_root, report_path=rep_path, git_sha="testsha")

            exact_path = (
                cfg_root / ARCH / "wfp4a8" / "ipc" / "hipc_n32_tile256_bf8" / "decode_phased"
                / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json"
            )
            buckets = json.loads(exact_path.read_text(encoding="utf-8"))["buckets"]
            self.assertEqual(buckets["0.125"]["mode"], "cpp_fallback")
            self.assertEqual(buckets["0.25"]["mode"], "cpp_fallback")
            self.assertEqual(buckets["0.375"]["mode"], "cpp_fallback")
            self.assertEqual(buckets["0.5"]["kernel_id"], k0)
            self.assertEqual([fb["kernel_id"] for fb in buckets["0.5"]["fallbacks"]], [k2])

            disp = MegaMoeDispatcher(
                contract=CONTRACT_WFP4A8, arch=ARCH, num_cus=NUM_CUS,
                num_experts=E, num_ranks=EP, num_topk=TK, hidden=H, intermediate_hidden=IH,
                num_max_tokens_per_rank=64, pool_tokens=0, ring_pool_tokens=0,
                kernel_metas=metas, build_launch_config=lambda qm, rt: rt, config_root=cfg_root,
            )
            self.assertEqual(disp.select(1).source, "exact_cpp_fallback")
            self.assertEqual(disp.select(2).source, "exact_cpp_fallback")
            self.assertEqual(disp.select(3).source, "exact_cpp_fallback")
            self.assertEqual(disp.select(4).kernel_id, k0)

        # Constraint-aware fallbacks (n>512 & bm>=64) + cross-contract init_policy generation
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            csv_path = td / "cross.csv"
            cfg_root = td / "configs"
            k_wide = "split_ht.m128k64_n1024x768_w16m16x12_s2_c1_g512"
            k_mid = "split_ht.m128k64_n768x512_w12m12x8_s2_c1_g384"
            k_gen = "split_ht.m64k64_n512x512_w12m8x8_s2_c1_g256"
            k_dec = "wfp4a8_decode.m16k128_n128x256_w4_s2_c3_pf"
            rows = [
                # Contract A (decode_phased) wins at T=32
                _make_row(32, "__cpp_heuristic__", 0.50, quant_mode="w8a8_fp8", weight_layout="fp8_pair32_sep", buffer_layout="decode_phased"),
                _make_row(32, k_dec, 0.40, quant_mode="w8a8_fp8", weight_layout="fp8_pair32_sep", buffer_layout="decode_phased"),
                # Contract B (unified_full) slower at T=32, faster at T=256
                _make_row(32, "__cpp_heuristic__", 0.50, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
                _make_row(32, k_gen, 0.48, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
                _make_row(256, "__cpp_heuristic__", 2.00, quant_mode="w8a8_fp8", weight_layout="fp8_pair32_sep", buffer_layout="decode_phased"),
                _make_row(256, k_dec, 1.90, quant_mode="w8a8_fp8", weight_layout="fp8_pair32_sep", buffer_layout="decode_phased"),
                _make_row(256, "__cpp_heuristic__", 1.80, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
                _make_row(256, k_wide, 1.50, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
                _make_row(256, k_mid, 1.60, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
                _make_row(256, k_gen, 1.75, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
            ]
            _write_csv(csv_path, rows)
            aggregate_csv(csv_path, cfg_root, git_sha="testsha")

            # Verify constraint-aware fallback picked k_gen (generic aligned + smaller bm=64) even though k_mid was faster!
            uni_exact = (
                cfg_root / ARCH / "w8a8_fp8" / "ipc" / "w6_interleave8" / "unified_full"
                / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json"
            )
            b256 = json.loads(uni_exact.read_text(encoding="utf-8"))["buckets"]["32.0"]
            self.assertEqual(b256["kernel_id"], k_wide)
            fb_ids = [fb["kernel_id"] for fb in b256["fallbacks"]]
            self.assertIn(k_gen, fb_ids)

            # Verify cross-contract init_policy_CU72.json was generated with T=32 crossover
            pol_path = cfg_root / ARCH / "w8a8_fp8" / "ipc" / f"init_policy_CU{NUM_CUS}.json"
            self.assertTrue(pol_path.is_file())
            pol_data = json.loads(pol_path.read_text(encoding="utf-8"))
            rules = pol_data["shape_policies"][f"TK{TK}_H{H}_IH{IH}"]["rules"]
            self.assertEqual(len(rules), 2)
            self.assertEqual(rules[0]["max_tokens_per_rank"], 32)
            self.assertEqual(rules[0]["buffer_layout"], "decode_phased")
            self.assertIsNone(rules[1]["max_tokens_per_rank"])
            self.assertEqual(rules[1]["buffer_layout"], "unified_full")

    def test_dispatcher_launch_validation_and_corrupted_json(self):
        metas = _mock_metas()
        k0, k1, _ = sorted(metas.keys())
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            out_dir = td / ARCH / "wfp4a8" / "ipc" / "hipc_n32_tile256_bf8"
            out_dir.mkdir(parents=True, exist_ok=True)
            exact_path = out_dir / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json"
            shape_path = out_dir / f"TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json"

            exact_path.write_text(json.dumps({
                "schema_version": 2,
                "meta": {"weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased"},
                "buckets": {
                    "0.5": {
                        "kernel_id": k0,
                        "launch": {"ctas_per_cu": 99},
                        "fallbacks": [{"kernel_id": k1, "launch": {}}],
                    },
                    "1.0": {
                        "kernel_id": k0,
                        "launch": {"grid_size": NUM_CUS * 3},  # != 72 * 4
                        "fallbacks": [{"kernel_id": k1, "launch": {}}],
                    },
                },
            }), encoding="utf-8")

            disp = MegaMoeDispatcher(
                contract=CONTRACT_WFP4A8, arch=ARCH, num_cus=NUM_CUS,
                num_experts=E, num_ranks=EP, num_topk=TK, hidden=H, intermediate_hidden=IH,
                num_max_tokens_per_rank=64, pool_tokens=0, ring_pool_tokens=0,
                kernel_metas=metas, build_launch_config=lambda qm, rt: rt, config_root=td,
            )
            self.assertEqual(disp.select(4).source, "exact_fb1")
            self.assertEqual(disp.select(8).source, "exact_fb1")

            # Corrupted Exact JSON -> graceful fallback to Shape JSON
            exact_path.write_text("{corrupted", encoding="utf-8")
            shape_path.write_text(json.dumps({
                "schema_version": 2,
                "meta": {"weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased"},
                "buckets": {"0.5": {"kernel_id": k1, "launch": {}}},
            }), encoding="utf-8")
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                disp2 = MegaMoeDispatcher(
                    contract=CONTRACT_WFP4A8, arch=ARCH, num_cus=NUM_CUS,
                    num_experts=E, num_ranks=EP, num_topk=TK, hidden=H, intermediate_hidden=IH,
                    num_max_tokens_per_rank=64, pool_tokens=0, ring_pool_tokens=0,
                    kernel_metas=metas, build_launch_config=lambda qm, rt: rt, config_root=td,
                )
                self.assertTrue(any("corrupted config table" in str(w.message) for w in wlist))
            self.assertEqual(disp2.select(4).source, "shape")

            # Mismatched arch / quant_mode / bucket_key in Exact table -> ignored with warning
            exact_path.write_text(json.dumps({
                "schema_version": 2,
                "meta": {"arch": "gfx936", "quant_mode": "wfp4a8", "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased"},
                "buckets": {"0.5": {"kernel_id": k0, "launch": {}}},
            }), encoding="utf-8")
            with warnings.catch_warnings(record=True) as wlist2:
                warnings.simplefilter("always")
                disp3 = MegaMoeDispatcher(
                    contract=CONTRACT_WFP4A8, arch=ARCH, num_cus=NUM_CUS,
                    num_experts=E, num_ranks=EP, num_topk=TK, hidden=H, intermediate_hidden=IH,
                    num_max_tokens_per_rank=64, pool_tokens=0, ring_pool_tokens=0,
                    kernel_metas=metas, build_launch_config=lambda qm, rt: rt, config_root=td,
                )
                self.assertTrue(any("arch='gfx936'" in str(w.message) for w in wlist2))
            self.assertEqual(disp3.select(4).source, "shape")

    def test_worker_l0_spill_l2_anchors_and_resume_validation(self):
        # L0 spill pruning
        metas = _mock_metas()
        k0, k1, k2 = sorted(metas.keys())
        hw = {
            k0: {"spill_bytes": 0},
            k1: {"spill_bytes": 256},
            k2: {"spill_bytes": 64},
        }
        kept, pruned = _prune_by_spill_bytes([k0, k1, k2], metas, hw, max_spill_bytes=128)
        self.assertEqual(kept, [k0, k2])
        self.assertEqual(pruned, [(k1, 256)])

        # L2 adaptive anchor selection
        tokens = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        anchors = _select_log_anchor_indices(tokens, ratio=4.0)
        self.assertEqual([tokens[i] for i in anchors], [1, 4, 16, 64, 256])

        # Resume & non-resume metadata & context filtering
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "raw.csv"
            _write_csv(csv_path, [_make_row(4, k0, 0.35, stage=1)])
            meta = {
                "git_sha": "abc", "extension_sha256": "1111", "cache_mode": "cold",
                "num_cus": NUM_CUS, "min_cos_sim": 0.999, "max_rel_l2": 0.03,
            }
            # Missing .meta.json refuses BOTH resume=True and resume=False on non-empty CSV
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, meta, resume=True, force_resume=False, rank=0)
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, meta, resume=False, force_resume=False, rank=0)
            # Writing with force_resume or fresh empty CSV succeeds; subsequent matching resume/non-resume succeeds
            _validate_or_write_run_meta(csv_path, meta, resume=False, force_resume=True, rank=0)
            _validate_or_write_run_meta(csv_path, meta, resume=True, force_resume=False, rank=0)
            _validate_or_write_run_meta(csv_path, meta, resume=False, force_resume=False, rank=0)
            # Mismatched cache_mode, min_cos_sim, max_rel_l2, or extension_sha256 refuses resume
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, dict(meta, cache_mode="warm"), resume=True, force_resume=False, rank=0)
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, dict(meta, min_cos_sim=0.995), resume=False, force_resume=False, rank=0)
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, dict(meta, extension_sha256="2222"), resume=True, force_resume=False, rank=0)
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, dict(meta, max_rel_l2=0.05), resume=True, force_resume=False, rank=0)

            good_ctx = {
                "arch": ARCH, "num_cus": NUM_CUS, "quant_mode": "wfp4a8", "transport": "ipc",
                "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased",
                "num_experts": E, "num_ranks": EP, "num_topk": TK, "hidden": H, "intermediate_hidden": IH,
            }
            done_ok, _, _ = _load_resume_state(csv_path, expected_ctx=good_ctx)
            self.assertEqual(len(done_ok), 1)
            done_bad, _, _ = _load_resume_state(csv_path, expected_ctx=dict(good_ctx, num_cus=64))
            self.assertEqual(len(done_bad), 0)

    @unittest.skipUnless(hasattr(_C, "parse_mega_moe_kernel_id"), "MegaMoE tune extension unavailable")
    def test_native_bindings_and_hash_parity(self):
        for act, weight, layout, buffer in (
            ("fp8_e4m3", "fp8_e4m3", "w6_interleave8", "unified_full"),
            ("fp8_e4m3", "fp8_e4m3", "fp8_pair32_sep", "decode_phased"),
            ("int8", "int8", "w6_interleave8", "unified_full"),
            ("int8", "int8", "fp8_pair32_sep", "decode_phased"),
            ("int8", "uint4_packed", "hipc_n32_tile256", "w4a8_local_tile"),
        ):
            self.assertEqual(_C.list_mega_moe_kernels(
                act, weight, layout, buffer, TK, H, IH, E // EP, EP, NUM_CUS,
            ), {})
        if hasattr(_C, "wfp4a8_mega_moe"):
            candidates = _C.list_mega_moe_kernels(
                "fp8_e4m3", "fp4_e2m1_packed", "hipc_n32_tile256_bf8", "decode_phased",
                TK, H, IH, E // EP, EP, NUM_CUS,
            )
            for kid in _cg_mod.BUILTIN_SAFE_FALLBACK_IDS:
                self.assertIn(kid, candidates)
            for kid, meta in candidates.items():
                self.assertTrue(kid.startswith("wfp4a8_decode."))
                self.assertEqual(meta["scale_mode"], "channelwise_fp32")
                self.assertEqual(meta["spec_hash"], _cg_mod.hash_kernel_id(kid))
        for kid in _mock_metas():
            desc = _C.parse_mega_moe_kernel_id(kid)
            self.assertEqual(desc["canonical_id"], kid)
            self.assertEqual(desc["spec_hash"], _cg_mod.hash_kernel_id(kid))

    def test_aot_whitelist_codegen(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cfg_dir = td / "configs" / ARCH / "wfp4a8" / "ipc" / "hipc_n32_tile256_bf8"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            k_sel = "wfp4a8_decode.m16k128_n128x128_w4_s2_c4"
            k_fb = "wfp4a8_decode.m16k128_n128x256_w4_s2_c4"
            (cfg_dir / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json").write_text(json.dumps({
                "schema_version": 2,
                "meta": {"num_cus": NUM_CUS, "shape": {"num_topk": TK, "hidden": H, "intermediate_hidden": IH}},
                "buckets": {
                    "0.125": {"kernel_id": "", "launch": {}, "mode": "cpp_fallback"},
                    "0.5": {"kernel_id": k_sel, "launch": {}, "fallbacks": [{"kernel_id": k_fb, "launch": {}}]},
                },
            }), encoding="utf-8")
            out_h = td / "generated_mega_aot_whitelist.h"
            self.assertEqual(_cg_mod.generate_aot_whitelist(td / "empty", out_h, extra_fallback_ids=()), 0)
            self.assertEqual(_cg_mod.generate_aot_whitelist(td / "empty", out_h), len(_cg_mod.BUILTIN_SAFE_FALLBACK_IDS))
            k_safe = "wfp4a8_decode.m16k128_n256x256_w4_s2_c4"
            n = _cg_mod.generate_aot_whitelist(td / "configs", out_h, extra_fallback_ids=(k_safe,))
            self.assertEqual(n, 5)
            text = out_h.read_text(encoding="utf-8")
            self.assertIn(f"0x{_cg_mod.hash_kernel_id(k_sel):016x}ULL", text)
            self.assertIn(f"0x{_cg_mod.hash_kernel_id(k_fb):016x}ULL", text)
            self.assertIn(f"0x{_cg_mod.hash_kernel_id(k_safe):016x}ULL", text)
            self.assertIn("constexpr bool aot_kernel_enabled(", text)

    def test_all_failed_bucket_provenance_and_comm_launch_validation(self):
        # 1) Push only accepts the compiled grid and CTA count.
        disp = MegaMoeDispatcher(
            contract=InitContract(
                quant_mode="wfp4a8",
                weight_layout="hipc_n32_tile256_bf8",
                buffer_layout="decode_phased",
                transport="ipc",
                scale_mode="channelwise_fp32",
            ),
            arch=ARCH,
            num_cus=NUM_CUS,
            num_experts=E,
            num_ranks=EP,
            num_topk=TK,
            hidden=H,
            intermediate_hidden=IH,
            num_max_tokens_per_rank=256,
            pool_tokens=0,
            ring_pool_tokens=0,
            kernel_metas=_mock_metas(),
            build_launch_config=None,
            config_root=Path("/nonexistent_cfg_root"),
        )
        kid = "wfp4a8_decode.m16k128_n128x128_w4_s2_c4"  # grid = 72 * 4 = 288
        self.assertTrue(disp._launch_is_supported(kid, {"grid_size": 288, "ctas_per_cu": 4}))
        self.assertFalse(disp._launch_is_supported(kid, {"overlap_threshold": 256, "pull_blocks": 48}))
        self.assertFalse(disp._launch_is_supported(kid, {"pull_blocks": 288}))
        self.assertFalse(disp._launch_is_supported(kid, {"pull_blocks": -1}))
        self.assertFalse(disp._launch_is_supported(kid, {"overlap_threshold": -10}))

        # 2) All-failed bucket emits explicit cpp_fallback without IndexError & inherits .meta.json provenance
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            csv_p = td / "raw.csv"
            meta_p = td / "raw.meta.json"
            meta_p.write_text(json.dumps({
                "git_sha": "deadbee",
                "extension_sha256": "abc123def456",
            }), encoding="utf-8")
            with csv_p.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                w.writeheader()
                # T=8 OK
                for k, sc in (("__cpp_heuristic__", 0.50), (kid, 0.45)):
                    w.writerow({
                        "case_name": "c0", "arch": ARCH, "num_cus": NUM_CUS,
                        "quant_mode": "wfp4a8", "transport": "ipc",
                        "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased",
                        "num_experts": E, "num_ranks": EP, "num_topk": TK, "hidden": H,
                        "intermediate_hidden": IH, "tokens": 8, "expected_tokens_per_expert": 1.0,
                        "kernel_id": k, "launch_json": "{}", "stage": 1, "status": "OK",
                        "cos_sim": 0.9999, "rel_l2": 0.005, "max_abs": 0.01,
                        "med_balanced_ms": sc, "med_skew_ms": sc, "score_ms": sc,
                        "num_regs": 100, "spill_bytes": 0, "max_occ_per_cu": 4,
                    })
                # T=16 ALL INVALID_ACC (even heuristic)
                for k in ("__cpp_heuristic__", kid):
                    w.writerow({
                        "case_name": "c0", "arch": ARCH, "num_cus": NUM_CUS,
                        "quant_mode": "wfp4a8", "transport": "ipc",
                        "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased",
                        "num_experts": E, "num_ranks": EP, "num_topk": TK, "hidden": H,
                        "intermediate_hidden": IH, "tokens": 16, "expected_tokens_per_expert": 2.0,
                        "kernel_id": k, "launch_json": "{}", "stage": 1, "status": "INVALID_ACC",
                        "cos_sim": 0.5, "rel_l2": 0.9, "max_abs": 10.0,
                        "med_balanced_ms": "", "med_skew_ms": "", "score_ms": "",
                        "num_regs": 100, "spill_bytes": 0, "max_occ_per_cu": 4,
                    })
            paths = aggregate_csv(csv_p, td / "out_cfg")
            exact_p = td / "out_cfg" / ARCH / "wfp4a8" / "ipc" / "hipc_n32_tile256_bf8" / "decode_phased" / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json"
            self.assertIn(exact_p, paths)
            doc = json.loads(exact_p.read_text(encoding="utf-8"))
            self.assertEqual(doc["meta"]["git_sha"], "deadbee")
            self.assertEqual(doc["meta"]["extension_sha256"], "abc123def456")
            self.assertEqual(doc["buckets"]["2.0"]["mode"], "cpp_fallback")
            self.assertEqual(doc["buckets"]["1.0"]["kernel_id"], kid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
