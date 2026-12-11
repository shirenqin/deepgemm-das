import os

# W4A8 host reads these with std::getenv on every launch, so the Python-side
# defaults take effect without rebuilding the extension. setdefault keeps any
# explicit caller/framework override intact.
#   NG:   left to the host launcher, which picks the widest valid group from
#        the L1 N-tile count (IH=2048 -> 8 tiles -> NG4; any other shape stays
#        NG1). NG3 is never selected implicitly: the NG3 kernel instance of
#        some HCU builds drops the first two L2 K groups, so it must be an
#        explicit W4A8_L1_NGROUP=3 opt-in. Setting the variable here would
#        override the host heuristic, so it is deliberately not defaulted.
#   HOST_LOG=0: the default per-launch printf/fflush lands inside the GPU
#               Event timing window.
os.environ.setdefault("W4A8_HOST_LOG", "0")

from .mega_moe import (
    SymmBuffer,
    get_symm_buffer_for_mega_moe,
    transform_weights_for_mega_moe,
    transform_fp8_weights_for_mega_moe,
    transform_int8_weights_for_mega_moe,
    interleave_gate_up_weights,
    interleave_gate_up_scales,
    tile256_gate_up,
    fp8_mega_moe,
    wfp4a8_mega_moe,
    mega_moe_preprocess,
    decode_enabled_for_config,
    decode_phased_build_enabled,
    decode_phased_max_cap,
    set_megamoe_w8a8_decode_opt_max_tokens,
)

__all__ = [
    "SymmBuffer",
    "get_symm_buffer_for_mega_moe",
    "transform_weights_for_mega_moe",
    "transform_fp8_weights_for_mega_moe",
    "transform_int8_weights_for_mega_moe",
    "interleave_gate_up_weights",
    "interleave_gate_up_scales",
    "tile256_gate_up",
    "fp8_mega_moe",
    "wfp4a8_mega_moe",
    "mega_moe_preprocess",
    "decode_enabled_for_config",
    "decode_phased_build_enabled",
    "decode_phased_max_cap",
    "set_megamoe_w8a8_decode_opt_max_tokens",
]
