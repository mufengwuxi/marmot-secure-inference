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

// Reference: element-wise multiplication Z[i] = X[i] * W[i] mod p
std::vector<uint64_t> ElemWiseRef(const std::vector<uint64_t> &x,
                                  const std::vector<uint64_t> &w,
                                  int size, uint64_t mod) {
  std::vector<uint64_t> z(size);
  for (int i = 0; i < size; ++i) {
    z[i] = (x[i] * w[i]) % mod;
  }
  return z;
}

// =========================================
// Test 1: BN Beaver with non-shared input
// =========================================
bool RunBeaverBN(int party, sci::NetIO *io,
                 int size, uint64_t mod) {
  gemini::CheetahLinear cheetah(party, io, mod, 1);

  std::mt19937_64 rng(20260419);
  std::uniform_int_distribution<uint64_t> dist(0, mod - 1);

  // Both parties generate identical cleartext data (same seed)
  std::vector<uint64_t> x_clear(size);   // input (BOB holds)
  std::vector<uint64_t> w_clear(size);   // scale (ALICE holds)
  for (auto &v : x_clear) v = dist(rng);
  for (auto &v : w_clear) v = dist(rng);

  auto z_ref = ElemWiseRef(x_clear, w_clear, size, mod);

  gemini::CheetahLinear::BNMeta meta;
  meta.target_base_mod = mod;
  meta.is_shared_input = false;
  meta.vec_shape = gemini::TensorShape({size});

  // =========================================
  // Offline phase
  // =========================================
  uint64_t bytes_before_offline = io->counter;
  auto t_offline_start = Clock::now();

  gemini::BeaverTripleBN triple;
  cheetah.bn_offline(meta, triple);
  io->flush();

  auto t_offline_end = Clock::now();
  uint64_t bytes_after_offline = io->counter;

  double offline_ms = std::chrono::duration<double, std::milli>(
                          t_offline_end - t_offline_start).count();
  uint64_t offline_bytes = bytes_after_offline - bytes_before_offline;

  // =========================================
  // Online phase
  // =========================================
  gemini::Tensor<uint64_t> input_or_scale;
  if (party == BOB) {
    // BOB provides full input X
    input_or_scale.Reshape(meta.vec_shape);
    std::copy(x_clear.begin(), x_clear.end(), input_or_scale.data());
  } else {
    // ALICE provides scale W
    input_or_scale.Reshape(meta.vec_shape);
    std::copy(w_clear.begin(), w_clear.end(), input_or_scale.data());
  }

  uint64_t bytes_before_online = io->counter;
  auto t_online_start = Clock::now();

  gemini::Tensor<uint64_t> out_share;
  cheetah.bn_online(input_or_scale, triple, meta, out_share);
  io->flush();

  auto t_online_end = Clock::now();
  uint64_t bytes_after_online = io->counter;

  double online_ms = std::chrono::duration<double, std::milli>(
                         t_online_end - t_online_start).count();
  uint64_t online_bytes = bytes_after_online - bytes_before_online;

  // =========================================
  // Verify correctness
  // =========================================
  std::vector<uint64_t> y_local(size);
  std::copy_n(out_share.data(), size, y_local.data());

  std::vector<uint64_t> y_other(size, 0);
  if (party == ALICE) {
    io->send_data(y_local.data(), size * sizeof(uint64_t));
    io->recv_data(y_other.data(), size * sizeof(uint64_t));
  } else {
    io->recv_data(y_other.data(), size * sizeof(uint64_t));
    io->send_data(y_local.data(), size * sizeof(uint64_t));
  }

  int err = 0;
  for (int i = 0; i < size; ++i) {
    uint64_t reconstructed = (y_local[i] + y_other[i]) % mod;
    if (reconstructed != z_ref[i]) ++err;
  }

  // =========================================
  // Print results
  // =========================================
  std::string role_tag = (party == ALICE) ? "[ALICE]" : "[BOB]  ";
  std::cout << role_tag << " ========== Beaver BN Benchmark (shared_input=false) ==========\n";
  std::cout << role_tag << " size = " << size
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

// =========================================
// Test 2: BN Beaver with shared input
// =========================================
bool RunBeaverBNShared(int party, sci::NetIO *io,
                       int size, uint64_t mod) {
  gemini::CheetahLinear cheetah(party, io, mod, 1);

  std::mt19937_64 rng(20260419);
  std::uniform_int_distribution<uint64_t> dist(0, mod - 1);

  std::vector<uint64_t> x_clear(size);
  std::vector<uint64_t> w_clear(size);
  for (auto &v : x_clear) v = dist(rng);
  for (auto &v : w_clear) v = dist(rng);

  // Split x_clear into two additive shares
  std::vector<uint64_t> x_bob_share(size);
  std::vector<uint64_t> x_alice_share(size);
  std::mt19937_64 rng2(42);
  for (int i = 0; i < size; ++i) {
    uint64_t a = dist(rng2);
    x_alice_share[i] = a;
    x_bob_share[i] = (x_clear[i] + mod - a) % mod;
  }

  auto z_ref = ElemWiseRef(x_clear, w_clear, size, mod);

  gemini::CheetahLinear::BNMeta meta;
  meta.target_base_mod = mod;
  meta.is_shared_input = true;
  meta.vec_shape = gemini::TensorShape({size});

  // =========================================
  // Offline phase (same as non-shared)
  // =========================================
  uint64_t bytes_before_offline = io->counter;
  auto t_offline_start = Clock::now();

  gemini::BeaverTripleBN triple;
  cheetah.bn_offline(meta, triple);
  io->flush();

  auto t_offline_end = Clock::now();
  uint64_t bytes_after_offline = io->counter;

  double offline_ms = std::chrono::duration<double, std::milli>(
                          t_offline_end - t_offline_start).count();
  uint64_t offline_bytes = bytes_after_offline - bytes_before_offline;

  // =========================================
  // Online phase — shared input variant
  // =========================================
  gemini::Tensor<uint64_t> input_or_scale;
  gemini::Tensor<uint64_t> alice_x_share;

  if (party == BOB) {
    // BOB provides his share of X
    input_or_scale.Reshape(meta.vec_shape);
    std::copy(x_bob_share.begin(), x_bob_share.end(), input_or_scale.data());
  } else {
    // ALICE provides scale W and her share of X
    input_or_scale.Reshape(meta.vec_shape);
    std::copy(w_clear.begin(), w_clear.end(), input_or_scale.data());

    alice_x_share.Reshape(meta.vec_shape);
    std::copy(x_alice_share.begin(), x_alice_share.end(), alice_x_share.data());
  }

  uint64_t bytes_before_online = io->counter;
  auto t_online_start = Clock::now();

  gemini::Tensor<uint64_t> out_share;
  cheetah.bn_online(input_or_scale, alice_x_share, triple, meta, out_share);
  io->flush();

  auto t_online_end = Clock::now();
  uint64_t bytes_after_online = io->counter;

  double online_ms = std::chrono::duration<double, std::milli>(
                         t_online_end - t_online_start).count();
  uint64_t online_bytes = bytes_after_online - bytes_before_online;

  // =========================================
  // Verify correctness
  // =========================================
  std::vector<uint64_t> y_local(size);
  std::copy_n(out_share.data(), size, y_local.data());

  std::vector<uint64_t> y_other(size, 0);
  if (party == ALICE) {
    io->send_data(y_local.data(), size * sizeof(uint64_t));
    io->recv_data(y_other.data(), size * sizeof(uint64_t));
  } else {
    io->recv_data(y_other.data(), size * sizeof(uint64_t));
    io->send_data(y_local.data(), size * sizeof(uint64_t));
  }

  int err = 0;
  for (int i = 0; i < size; ++i) {
    uint64_t reconstructed = (y_local[i] + y_other[i]) % mod;
    if (reconstructed != z_ref[i]) ++err;
  }

  // =========================================
  // Print results
  // =========================================
  std::string role_tag = (party == ALICE) ? "[ALICE]" : "[BOB]  ";
  std::cout << role_tag << " ========== Beaver BN Benchmark (shared_input=true) ==========\n";
  std::cout << role_tag << " size = " << size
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
  int size = 1024;
  std::string address = "127.0.0.1";

  ArgMapping amap;
  amap.arg("r", party, "Role of party: ALICE = 1; BOB = 2");
  amap.arg("p", port, "Port number");
  amap.arg("ip", address, "IP address of server (ALICE)");
  amap.arg("l", bitlength, "Bitlength (base modulus is 2^l)");
  amap.arg("s", size, "Vector size for BN");
  amap.parse(argc, argv);

  if (bitlength <= 1 || bitlength >= 45) {
    std::cerr << "bitlength must be in [2, 44]" << std::endl;
    return 1;
  }
  uint64_t mod = (1ULL << bitlength);

  sci::NetIO io(party == ALICE ? nullptr : address.c_str(), port);

  // Test 1: non-shared input
  bool pass1 = RunBeaverBN(party, &io, size, mod);

  // Test 2: shared input
  bool pass2 = RunBeaverBNShared(party, &io, size, mod);

  if (party == BOB) {
    std::cout << "\n[BOB]   ===== Summary =====\n";
    std::cout << "[BOB]   shared_input=false : " << (pass1 ? "PASS" : "FAIL") << "\n";
    std::cout << "[BOB]   shared_input=true  : " << (pass2 ? "PASS" : "FAIL") << "\n";
  }

  return (pass1 && pass2) ? 0 : 2;
}
