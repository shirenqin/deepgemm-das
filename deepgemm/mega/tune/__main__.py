"""Offline inspection CLI for MegaMoE compiled kernels & resolved tactic tables.

Usage:
    python3 -m deepgemm.mega.tune inspect \
        --mode w8a8_fp8 --shape 6,5120,2304 --experts 384 --ep 8 \
        --tokens 1,4,16,32,64,128,256
"""

from __future__ import annotations

import argparse
from typing import Dict, Tuple

from .dispatcher import InitContract, MegaMoeDispatcher, detect_device_arch_and_cus
from .policy import WFP4A8_DECODE_WEIGHT_LAYOUT, resolve_init_contract

_DEFAULT_CONTRACTS: Dict[str, Tuple[str, str, str, str]] = {
    # quant_mode -> (act_dtype, weight_dtype, weight_layout, buffer_layout)
    "w8a8_fp8":  ("fp8_e4m3", "fp8_e4m3",        "w6_interleave8",   "unified_full"),
    "w8a8_int8": ("int8",     "int8",            "w6_interleave8",   "unified_full"),
    "w4a8":      ("int8",     "uint4_packed",    "hipc_n32_tile256", "w4a8_local_tile"),
    "wfp4a8":    ("fp8_e4m3", "fp4_e2m1_packed", WFP4A8_DECODE_WEIGHT_LAYOUT, "decode_phased"),
}


def _cmd_inspect(args: argparse.Namespace) -> None:
    import deepgemm.mega._C as _C

    topk, hidden, ih = (int(x.strip()) for x in args.shape.split(","))
    epr = args.experts // args.ep if (args.experts % args.ep == 0) else 0

    if args.arch and args.num_cus > 0:
        arch, num_cus = args.arch, args.num_cus
    else:
        arch, num_cus = detect_device_arch_and_cus()
        if args.arch:
            arch = args.arch
        if args.num_cus > 0:
            num_cus = args.num_cus

    tokens_list = [int(x.strip()) for x in args.tokens.split(",") if x.strip()]
    cap = max(64, max(tokens_list)) if tokens_list else 256
    act_dt, wt_dt, def_wl, def_bl = _DEFAULT_CONTRACTS[args.mode]
    scale_mode = None
    if args.mode == "wfp4a8":
        policy = resolve_init_contract(
            quant_mode=args.mode, transport=args.transport, arch=arch, num_cus=num_cus,
            num_topk=topk, hidden=hidden, intermediate_hidden=ih, num_max_tokens_per_rank=cap,
        )
        def_wl, def_bl, scale_mode = policy.weight_layout, policy.buffer_layout, policy.scale_mode
    wl = args.weight_layout or def_wl
    bl = args.buffer_layout or def_bl

    contract = InitContract(args.mode, wl, bl, args.transport, scale_mode)
    kernel_metas = _C.list_mega_moe_kernels(
        act_dt, wt_dt, wl, bl, topk, hidden, ih, epr, args.ep, num_cus
    )

    print(
        f"=== MegaMoE Inspect ===\n"
        f"  device   : arch={arch} num_cus={num_cus}\n"
        f"  contract : {contract}\n"
        f"  problem  : E={args.experts} EP={args.ep} (epr={epr}) TK={topk} H={hidden} IH={ih}\n"
        f"  compiled : {len(kernel_metas)} candidate kernel(s)\n"
    )

    if kernel_metas:
        print(f"{'Handle':>6}  {'Kernel ID':<46}  {'SpecHash':<18}  {'Regs':>4}  {'Spill':>5}  {'Occ/CU':>6}  {'Grid':>4}")
        print("-" * 102)
        for kid in sorted(kernel_metas.keys()):
            m = kernel_metas[kid]
            h = int(m["handle"])
            hw = {}
            if not args.no_hw_query:
                try:
                    hw = _C.query_mega_moe_kernel_hw_attrs(h, num_cus, 16, epr)
                except Exception as exc:
                    hw = {"err": str(exc)}
            regs = hw.get("num_regs", "-")
            spill = hw.get("spill_bytes", "-")
            occ = hw.get("max_occ_per_cu", "-")
            grid = hw.get("resolved_grid", "-")
            print(
                f"{h:>6}  {kid:<46}  0x{int(m['spec_hash']):016x}  "
                f"{str(regs):>4}  {str(spill):>5}  {str(occ):>6}  {str(grid):>4}"
            )
    else:
        print("  (no compiled kernels registered for this contract/shape)")

    dispatcher = MegaMoeDispatcher(
        arch=arch,
        num_cus=num_cus,
        contract=contract,
        num_experts=args.experts,
        num_ranks=args.ep,
        num_topk=topk,
        hidden=hidden,
        intermediate_hidden=ih,
        num_max_tokens_per_rank=cap,
        pool_tokens=0,
        ring_pool_tokens=0,
        kernel_metas=kernel_metas,
        build_launch_config=_C.build_mega_moe_launch_config,
    )

    print(f"\nLoaded config tables: {dispatcher.loaded_table_paths or ['<none -> cpp_fallback>']}")
    if dispatcher.has_env_override:
        t = dispatcher.select(1)
        print(f"Pinned env override : {t.kernel_id or '<cpp_fallback>'} launch={t.launch} source={t.source}")

    if tokens_list:
        print(f"\n{'Tokens':>6}  {'ExpTok/E':>9}  {'Selected kernel_id':<46}  {'Launch':<20}  {'Source'}")
        print("-" * 102)
        for tok in tokens_list:
            epe = dispatcher.compute_expected(tok)
            t = dispatcher.select(tok)
            print(
                f"{tok:>6}  {epe:>9.3f}  {(t.kernel_id or '<cpp_fallback>'):<46}  "
                f"{str(t.launch):<20}  {t.source}"
            )


def main() -> None:
    p = argparse.ArgumentParser(prog="python3 -m deepgemm.mega.tune")
    sub = p.add_subparsers(dest="cmd", required=True)

    insp = sub.add_parser("inspect", help="Inspect compiled MegaMoE kernels and resolved bucket table")
    insp.add_argument("--mode", default="w8a8_fp8", choices=sorted(_DEFAULT_CONTRACTS.keys()))
    insp.add_argument("--shape", default="6,5120,2304", help="topk,hidden,ih")
    insp.add_argument("--experts", type=int, default=384)
    insp.add_argument("--ep", type=int, default=8)
    insp.add_argument("--transport", default="ipc", choices=["ipc", "fabric"])
    insp.add_argument("--weight-layout", default="")
    insp.add_argument("--buffer-layout", default="")
    insp.add_argument("--arch", default="")
    insp.add_argument("--num-cus", type=int, default=0)
    insp.add_argument("--tokens", default="1,2,4,8,16,32,64,128,256")
    insp.add_argument("--no-hw-query", action="store_true")
    insp.set_defaults(func=_cmd_inspect)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
