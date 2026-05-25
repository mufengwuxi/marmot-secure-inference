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

std::vector<uint64_t> MatVecRef(const std::vector<uint64_t> &weight,
                                const std::vector<uint64_t> &x,
                                int out_dim, int in_dim, uint64_t mod) {
  std::vector<uint64_t> y(out_dim, 0);
  for (int r = 0; r < out_dim; ++r) {
    uint64_t acc = 0;
    for (int c = 0; c < in_dim; ++c) {
      acc = (acc + weight[static_cast<size_t>(r) * in_dim + c] * x[c]) % mod;
    }
    y[r] = acc;
  }
  return y;
}

// Run Beaver FC with is_shared_input = false (original test).
bool RunBeaverFC(int party, sci::NetIO *io,
                 int out_dim, int in_dim, uint64_t mod) {
  gemini::CheetahLinear cheetah(party, io, mod, 1);

  std::mt19937_64 rng(20260413);
  std::uniform_int_distribution<uint64_t> dist(0, mod - 1);

  std::vector<uint64_t> weight_clear(static_cast<size_t>(out_dim) * in_dim);
  std::vector<uint64_t> x_clear(in_dim);
  for (auto &v : weight_clear) v = dist(rng);
  for (auto &v : x_clear) v = dist(rng);

  auto y_ref = MatVecRef(weight_clear, x_clear, out_dim, in_dim, mod);

  gemini::CheetahLinear::FCMeta meta;
  meta.input_shape  = gemini::TensorShape({in_dim});
  meta.weight_shape = gemini::TensorShape({out_dim, in_dim});
  meta.is_shared_input = false;

  // =========================================
  // Offline phase — measure time and communication
  // =========================================
  uint64_t bytes_before_offline = io->counter;
  auto t_offline_start = Clock::now();

  gemini::BeaverTriple triple;
  cheetah.fc_offline(meta, triple);
  io->flush();

  auto t_offline_end = Clock::now();
  uint64_t bytes_after_offline = io->counter;

  double offline_ms = std::chrono::duration<double, std::milli>(
                          t_offline_end - t_offline_start).count();
  uint64_t offline_bytes = bytes_after_offline - bytes_before_offline;

  // =========================================
  // Online phase — measure time and communication
  // =========================================
  gemini::Tensor<uint64_t> input_or_weight;
  if (party == BOB) {
    input_or_weight.Reshape(gemini::TensorShape({in_dim}));
    std::copy(x_clear.begin(), x_clear.end(), input_or_weight.data());
  } else {
    input_or_weight.Reshape(gemini::TensorShape({out_dim, in_dim}));
    std::copy(weight_clear.begin(), weight_clear.end(), input_or_weight.data());
  }

  uint64_t bytes_before_online = io->counter;
  auto t_online_start = Clock::now();

  gemini::Tensor<uint64_t> out_share;
  cheetah.fc_online(input_or_weight, triple, meta, out_share);
  io->flush();

  auto t_online_end = Clock::now();
  uint64_t bytes_after_online = io->counter;

  double online_ms = std::chrono::duration<double, std::milli>(
                         t_online_end - t_online_start).count();
  uint64_t online_bytes = bytes_after_online - bytes_before_online;

  // =========================================
  // Verify correctness
  // =========================================
  std::vector<uint64_t> y_local(out_dim);
  std::copy_n(out_share.data(), out_dim, y_local.data());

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

  // =========================================
  // Print results
  // =========================================
  std::string role_tag = (party == ALICE) ? "[ALICE]" : "[BOB]  ";
  std::cout << role_tag << " ========== Beaver FC Benchmark (shared_input=false) ==========\n";
  std::cout << role_tag << " out_dim = " << out_dim
            << ", in_dim = " << in_dim
            << ", bitlength = " << static_cast<int>(std::log2((double)mod)) << "\n";
  std::cout << role_tag << " Offline time : " << offline_ms << " ms\n";
  std::cout << role_tag << " Online  time : " << online_ms  << " ms\n";
  std::cout << role_tag << " Offline comm : "
            << (offline_bytes / 1024.0) << " KB\n";
  std::cout << role_tag << " Online  comm : "
            << (online_bytes  / 1024.0) << " KB\n";
  if (party == BOB) {
    std::cout << role_tag << " Correctness  : "
              << (err == 0 ? "PASS" : "FAIL")
              << " (errors=" << err << ")\n";
  }
  std::cout << role_tag << " =========================================\n";

  return err == 0;
}

// Run Beaver FC with is_shared_input = true.
// In this mode the input X is additively shared between ALICE and BOB:
//   <X>_alice + <X>_bob = X  (mod base_mod)
// BOB sends E_partial = <X>_bob - A to ALICE; ALICE reconstructs
// E = E_partial + <X>_alice = X - A, then the rest follows the
// standard Beaver online protocol.
bool RunBeaverFCShared(int party, sci::NetIO *io,
                       int out_dim, int in_dim, uint64_t mod) {
  gemini::CheetahLinear cheetah(party, io, mod, 1);

  // Both parties use the same seed to generate identical cleartext data
  // (for reference computation only — in real use, no party sees cleartext).
  std::mt19937_64 rng(20260413);
  std::uniform_int_distribution<uint64_t> dist(0, mod - 1);

  std::vector<uint64_t> weight_clear(static_cast<size_t>(out_dim) * in_dim);
  std::vector<uint64_t> x_clear(in_dim);
  for (auto &v : weight_clear) v = dist(rng);
  for (auto &v : x_clear) v = dist(rng);

  // Split x_clear into two additive shares:
  //   x_alice_share + x_bob_share = x_clear  (mod base_mod)
  std::vector<uint64_t> x_bob_share(in_dim);
  std::vector<uint64_t> x_alice_share(in_dim);
  std::mt19937_64 rng2(42);
  for (int i = 0; i < in_dim; ++i) {
    uint64_t a = dist(rng2);
    x_alice_share[i] = a;
    x_bob_share[i] = (x_clear[i] + mod - a) % mod;
  }

  auto y_ref = MatVecRef(weight_clear, x_clear, out_dim, in_dim, mod);

  gemini::CheetahLinear::FCMeta meta;
  meta.input_shape  = gemini::TensorShape({in_dim});
  meta.weight_shape = gemini::TensorShape({out_dim, in_dim});
  meta.is_shared_input = true;

  // =========================================
  // Offline phase (identical to non-shared case; data-independent)
  // =========================================
  uint64_t bytes_before_offline = io->counter;
  auto t_offline_start = Clock::now();

  gemini::BeaverTriple triple;
  cheetah.fc_offline(meta, triple);
  io->flush();

  auto t_offline_end = Clock::now();
  uint64_t bytes_after_offline = io->counter;

  double offline_ms = std::chrono::duration<double, std::milli>(
                          t_offline_end - t_offline_start).count();
  uint64_t offline_bytes = bytes_after_offline - bytes_before_offline;

  // =========================================
  // Online phase — shared input variant
  // =========================================
  gemini::Tensor<uint64_t> input_or_weight;
  gemini::Tensor<uint64_t> alice_x_share;

  if (party == BOB) {
    // BOB provides his share of X
    input_or_weight.Reshape(gemini::TensorShape({in_dim}));
    std::copy(x_bob_share.begin(), x_bob_share.end(), input_or_weight.data());
  } else {
    // ALICE provides W and her share of X
    input_or_weight.Reshape(gemini::TensorShape({out_dim, in_dim}));
    std::copy(weight_clear.begin(), weight_clear.end(), input_or_weight.data());

    alice_x_share.Reshape(gemini::TensorShape({in_dim}));
    std::copy(x_alice_share.begin(), x_alice_share.end(),
              alice_x_share.data());
  }

  uint64_t bytes_before_online = io->counter;
  auto t_online_start = Clock::now();

  gemini::Tensor<uint64_t> out_share;
  cheetah.fc_online(input_or_weight, alice_x_share, triple, meta, out_share);
  io->flush();

  auto t_online_end = Clock::now();
  uint64_t bytes_after_online = io->counter;

  double online_ms = std::chrono::duration<double, std::milli>(
                         t_online_end - t_online_start).count();
  uint64_t online_bytes = bytes_after_online - bytes_before_online;

  // =========================================
  // Verify correctness
  // =========================================
  std::vector<uint64_t> y_local(out_dim);
  std::copy_n(out_share.data(), out_dim, y_local.data());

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

  // =========================================
  // Print results
  // =========================================
  std::string role_tag = (party == ALICE) ? "[ALICE]" : "[BOB]  ";
  std::cout << role_tag << " ========== Beaver FC Benchmark (shared_input=true) ==========\n";
  std::cout << role_tag << " out_dim = " << out_dim
            << ", in_dim = " << in_dim
            << ", bitlength = " << static_cast<int>(std::log2((double)mod)) << "\n";
  std::cout << role_tag << " Offline time : " << offline_ms << " ms\n";
  std::cout << role_tag << " Online  time : " << online_ms  << " ms\n";
  std::cout << role_tag << " Offline comm : "
            << (offline_bytes / 1024.0) << " KB\n";
  std::cout << role_tag << " Online  comm : "
            << (online_bytes  / 1024.0) << " KB\n";
  if (party == BOB) {
    std::cout << role_tag << " Correctness  : "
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

  // Test 1: non-shared input (original)
  bool pass1 = RunBeaverFC(party, &io, out_dim, in_dim, mod);

  // Test 2: shared input (new)
  bool pass2 = RunBeaverFCShared(party, &io, out_dim, in_dim, mod);

  if (party == BOB) {
    std::cout << "\n[BOB]   ===== Summary =====\n";
    std::cout << "[BOB]   shared_input=false : " << (pass1 ? "PASS" : "FAIL") << "\n";
    std::cout << "[BOB]   shared_input=true  : " << (pass2 ? "PASS" : "FAIL") << "\n";
  }

  return (pass1 && pass2) ? 0 : 2;
}
