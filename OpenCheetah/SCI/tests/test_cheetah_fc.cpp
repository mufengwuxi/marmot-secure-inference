#include "utils/ArgMapping/ArgMapping.h"
#include "cheetah/cheetah-api.h"
#include "gemini/cheetah/tensor.h"
#include "utils/constants.h"
#include "utils/emp-tool.h"
#include "utils/net_io_channel.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using sci::ALICE;
using sci::BOB;
using Clock = std::chrono::high_resolution_clock;

namespace {

uint64_t ModAdd(uint64_t a, uint64_t b, uint64_t mod) {
  uint64_t c = a + b;
  if (c >= mod || c < a) c -= mod;
  return c;
}

uint64_t ModMul(uint64_t a, uint64_t b, uint64_t mod) {
  const uint64_t mask = mod - 1;
  return (a * b) & mask;
}

std::vector<uint64_t> MatVecRef(const std::vector<uint64_t> &weight,
                                const std::vector<uint64_t> &x_clear,
                                int out_dim, int in_dim, uint64_t mod) {
  std::vector<uint64_t> y(out_dim, 0);
  for (int r = 0; r < out_dim; ++r) {
    uint64_t acc = 0;
    for (int c = 0; c < in_dim; ++c) {
      const uint64_t w = weight[static_cast<size_t>(r) * in_dim + c];
      acc = ModAdd(acc, ModMul(w, x_clear[c], mod), mod);
    }
    y[r] = acc;
  }
  return y;
}

// Run one FC call and report time + communication.
bool RunCheetahFC(int party, sci::NetIO *io,
                 int out_dim, int in_dim, uint64_t mod,
                 bool is_shared_input) {
  gemini::CheetahLinear cheetah(party, io, mod, 1);

  std::mt19937_64 rng(20260413);
  std::uniform_int_distribution<uint64_t> dist(0, mod - 1);

  std::vector<uint64_t> weight_clear(static_cast<size_t>(out_dim) * in_dim);
  std::vector<uint64_t> x_clear(in_dim);
  for (auto &v : weight_clear) v = dist(rng);
  for (auto &v : x_clear) v = dist(rng);

  std::vector<uint64_t> x_share(in_dim, 0);
  std::vector<uint64_t> x_other_share(in_dim, 0);
  std::mt19937_64 rng2(7);
  for (int i = 0; i < in_dim; ++i) {
    uint64_t a = dist(rng2);
    x_other_share[i] = a;
    x_share[i] = (x_clear[i] + mod - a) % mod;
  }

  auto y_ref = MatVecRef(weight_clear, x_clear, out_dim, in_dim, mod);

  gemini::CheetahLinear::FCMeta meta;
  meta.input_shape  = gemini::TensorShape({in_dim});
  meta.weight_shape = gemini::TensorShape({out_dim, in_dim});
  meta.is_shared_input = is_shared_input;

  gemini::Tensor<uint64_t> input_vec;
  input_vec.Reshape(meta.input_shape);
  if (is_shared_input) {
    if (party == ALICE) {
      std::copy(x_share.begin(), x_share.end(), input_vec.data());
    } else {
      std::copy(x_other_share.begin(), x_other_share.end(), input_vec.data());
    }
  } else {
    if (party == BOB) {
      std::copy(x_clear.begin(), x_clear.end(), input_vec.data());
    } else {
      std::fill_n(input_vec.data(), in_dim, 0);
    }
  }

  gemini::Tensor<uint64_t> weight_mat;
  if (party == ALICE) {
    weight_mat.Reshape(meta.weight_shape);
    std::copy(weight_clear.begin(), weight_clear.end(), weight_mat.data());
  }

  // =========================================
  // Measure fc() call
  // =========================================
  uint64_t bytes_before = io->counter;
  auto t_start = Clock::now();

  gemini::Tensor<uint64_t> out_share;
  cheetah.fc(input_vec, weight_mat, meta, out_share);
  io->flush();

  auto t_end = Clock::now();
  uint64_t bytes_after = io->counter;

  double fc_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  uint64_t fc_bytes = bytes_after - bytes_before;

  // =========================================
  // Verify correctness
  // =========================================
  std::vector<uint64_t> y_local(out_dim);
  std::copy_n(out_share.data(), out_share.NumElements(), y_local.data());
  std::vector<uint64_t> y_other(out_dim, 0);

  if (party == ALICE) {
    io->send_data(y_local.data(), out_dim * sizeof(uint64_t));
    io->recv_data(y_other.data(), out_dim * sizeof(uint64_t));
  } else {
    io->recv_data(y_other.data(), out_dim * sizeof(uint64_t));
    io->send_data(y_local.data(), out_dim * sizeof(uint64_t));
  }

  int err = 0;
  for (int i = 0; i < out_dim; ++i) {
    uint64_t reconstructed = (y_local[i] + y_other[i]) % mod;
    if (reconstructed != y_ref[i]) ++err;
  }

  std::string role_tag = (party == ALICE) ? "[ALICE]" : "[BOB]  ";
  std::cout << role_tag << " ====== Cheetah FC Benchmark (shared_input="
            << (is_shared_input ? "true" : "false") << ") ======\n";
  std::cout << role_tag << " out_dim = " << out_dim
            << ", in_dim = " << in_dim
            << ", bitlength = " << static_cast<int>(std::log2((double)mod)) << "\n";
  std::cout << role_tag << " FC time : " << fc_ms << " ms\n";
  std::cout << role_tag << " FC comm : " << (fc_bytes / 1024.0) << " KB\n";
  if (party == BOB) {
    std::cout << role_tag << " Correctness : "
              << (err == 0 ? "PASS" : "FAIL")
              << " (errors=" << err << ")\n";
  }
  std::cout << role_tag << " =========================================\n";

  return err == 0;
}

}  // namespace

int main(int argc, char **argv) {
  int party = 0;
  int port = 32010;
  int bitlength = 32;
  int out_dim = 64;
  int in_dim = 128;
  std::string address = "127.0.0.1";

  ArgMapping amap;
  amap.arg("r", party, "Role of party: ALICE = 1; BOB = 2");
  amap.arg("p", port, "Port number");
  amap.arg("ip", address, "IP address of server (ALICE)");
  amap.arg("l", bitlength, "Bitlength (base modulus is 2^l)");
  amap.arg("o", out_dim, "Output dimension");
  amap.arg("i", in_dim, "Input dimension");
  amap.parse(argc, argv);

  if (bitlength <= 1 || bitlength >= 45) {
    std::cerr << "bitlength must be in [2, 44]" << std::endl;
    return 1;
  }
  uint64_t mod = (1ULL << bitlength);

  sci::NetIO io(party == ALICE ? nullptr : address.c_str(), port);

  // Test with shared_input = true (the typical case for privacy inference)
  bool pass = RunCheetahFC(party, &io, out_dim, in_dim, mod, true);

  return pass ? 0 : 2;
}
