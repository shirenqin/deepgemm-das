#include <torch/extension.h>
#include <tuple>

#include "bm128_bn256_bk128.inc.cuh"

template <typename T>
inline T ceil_div(T a, T b) {
  return (a + b - 1) / b;
}

namespace gfx938::m_grouped_fp8_gemm_nt_masked_pair32 {

std::tuple<int64_t, int64_t> m_grouped_fp8_gemm_nt_masked_pair32 (torch::Tensor input,
                                                torch::Tensor b_qweight,
                                                torch::Tensor a_scale,
                                                torch::Tensor b_scale,
                                                torch::Tensor masked_m,
                                                torch::Tensor output,
                                                bool enable_overlap,
                                                const c10::optional<torch::Tensor>& signal,
                                                int64_t) {

  const torch::Tensor signal_tensor = signal.has_value() ? *signal : torch::Tensor();
  int N = b_qweight.size(2) * 32;
  m_grouped_fp8_gemm_nt_masked_bm128_bn256_bk128::launch(
      input, b_qweight, a_scale, b_scale, masked_m, enable_overlap, signal_tensor, output);
  return std::tuple<int64_t, int64_t>(128, ceil_div(N, 256));
}

}  // namespace m_grouped_fp8_gemm_nt_masked_pair32
