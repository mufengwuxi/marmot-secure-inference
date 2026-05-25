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
#include <deque>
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

// ResNet50's 49 BN layer sizes in order
static const std::vector<int> kResNet50BNSizes = {
    200704, 200704, 200704, 802816, 200704, 200704, 802816,
    200704, 200704, 802816, 401408, 100352, 401408, 100352,
    100352, 401408, 100352, 100352, 401408, 100352, 100352,
    401408, 200704, 50176, 200704, 50176, 50176, 200704,
    50176, 50176, 200704, 50176, 50176, 200704, 50176,
    50176, 200704, 50176, 50176, 200704, 100352, 25088,
    100352, 25088, 25088, 100352, 25088, 25088, 100352
};

bool RunMultiBN(int party, sci::NetIO *io, uint64_t mod, int num_layers) {
  gemini::CheetahLinear cheetah(party, io, mod, 1);

  std::mt19937_64 rng(20260419);
  std::uniform_int_distribution<uint64_t> dist(0, mod - 1);

  int total_layers = std::min(num_layers, (int)kResNet50BNSizes.size());
  std::string role_tag = (party == ALICE) ? "[ALICE]" : "[BOB]  ";

  // =========================================
  // Phase 1: All offline (like end-to-end)
  // =========================================
  std::cout << role_tag << " Starting offline phase for " << total_layers
            << " BN layers..." << std::endl;

  std::deque<gemini::BeaverTripleBN> triples;
  auto t_off_start = Clock::now();
  uint64_t io_off_start = io->counter;

  for (int layer = 0; layer < total_layers; ++layer) {
    int size = kResNet50BNSizes[layer];

    gemini::CheetahLinear::BNMeta meta;
    meta.target_base_mod = mod;
    meta.is_shared_input = false;
    meta.vec_shape = gemini::TensorShape({size});

    triples.emplace_back();
    cheetah.bn_offline(meta, triples.back());
    io->flush();

    std::cout << role_tag << "   BN offline #" << (layer + 1)
              << " size=" << size << " done" << std::endl;
  }

  auto t_off_end = Clock::now();
  double off_ms = std::chrono::duration<double, std::milli>(
      t_off_end - t_off_start).count();
  uint64_t off_bytes = io->counter - io_off_start;

  std::cout << role_tag << " All offline done: " << (off_ms / 1000.0)
            << " sec, " << (off_bytes / 1024.0 / 1024.0) << " MiB"
            << std::endl;

  // =========================================
  // Phase 2: All online (with shared input)
  // =========================================
  std::cout << role_tag << " Starting online phase..." << std::endl;

  int total_err = 0;
  auto t_on_start = Clock::now();
  uint64_t io_on_start = io->counter;

  for (int layer = 0; layer < total_layers; ++layer) {
    int size = kResNet50BNSizes[layer];

    // Generate test data (same seed per layer for both parties)
    std::mt19937_64 layer_rng(20260419 + layer * 1000);
    std::uniform_int_distribution<uint64_t> ldist(0, mod - 1);

    std::vector<uint64_t> x_clear(size), w_clear(size);
    for (auto &v : x_clear) v = ldist(layer_rng);
    for (auto &v : w_clear) v = ldist(layer_rng);

    // Split x into shares
    std::vector<uint64_t> x_alice(size), x_bob(size);
    std::mt19937_64 split_rng(42 + layer);
    for (int i = 0; i < size; ++i) {
      uint64_t a = ldist(split_rng);
      x_alice[i] = a;
      x_bob[i] = (x_clear[i] + mod - a) % mod;
    }

    auto z_ref = ElemWiseRef(x_clear, w_clear, size, mod);

    gemini::CheetahLinear::BNMeta meta;
    meta.target_base_mod = mod;
    meta.is_shared_input = true;
    meta.vec_shape = gemini::TensorShape({size});

    // Get triple from queue
    const gemini::BeaverTripleBN &triple = triples.front();

    // Prepare inputs
    gemini::Tensor<uint64_t> input_or_scale;
    gemini::Tensor<uint64_t> alice_x_share;

    if (party == BOB) {
      input_or_scale.Reshape(meta.vec_shape);
      std::copy(x_bob.begin(), x_bob.end(), input_or_scale.data());
    } else {
      input_or_scale.Reshape(meta.vec_shape);
      std::copy(w_clear.begin(), w_clear.end(), input_or_scale.data());
      alice_x_share.Reshape(meta.vec_shape);
      std::copy(x_alice.begin(), x_alice.end(), alice_x_share.data());
    }

    gemini::Tensor<uint64_t> out_share;
    cheetah.bn_online(input_or_scale, alice_x_share, triple, meta, out_share);
    io->flush();

    // Pop after use
    triples.pop_front();

    // Verify
    std::vector<uint64_t> y_local(size), y_other(size, 0);
    std::copy_n(out_share.data(), size, y_local.data());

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

    total_err += err;
    if (party == BOB) {
      std::cout << role_tag << "   BN online #" << (layer + 1)
                << " size=" << size
                << " : " << (err == 0 ? "PASS" : "FAIL")
                << " (errors=" << err << ")" << std::endl;
    }
  }

  auto t_on_end = Clock::now();
  double on_ms = std::chrono::duration<double, std::milli>(
      t_on_end - t_on_start).count();
  uint64_t on_bytes = io->counter - io_on_start;

  // =========================================
  // Summary
  // =========================================
  std::cout << "\n" << role_tag << " ========== Multi-BN Summary ==========\n";
  std::cout << role_tag << " Layers tested: " << total_layers << "\n";
  std::cout << role_tag << " Total offline : " << (off_ms / 1000.0)
            << " sec, " << (off_bytes / 1024.0 / 1024.0) << " MiB\n";
  std::cout << role_tag << " Total online  : " << (on_ms / 1000.0)
            << " sec, " << (on_bytes / 1024.0 / 1024.0) << " MiB\n";
  if (party == BOB) {
    std::cout << role_tag << " Total errors  : " << total_err << "\n";
    std::cout << role_tag << " Result        : "
              << (total_err == 0 ? "ALL PASS" : "SOME FAILED") << "\n";
  }
  std::cout << role_tag << " =========================================\n";

  return total_err == 0;
}

}  // namespace

int main(int argc, char **argv) {
  int party = 0;
  int port = 32010;
  int bitlength = 41;
  int num_layers = 10;  // default: test first 10 BN layers
  std::string address = "127.0.0.1";

  ArgMapping amap;
  amap.arg("r", party, "Role of party: ALICE = 1; BOB = 2");
  amap.arg("p", port, "Port number");
  amap.arg("ip", address, "IP address of server (ALICE)");
  amap.arg("l", bitlength, "Bitlength (base modulus is 2^l)");
  amap.arg("n", num_layers, "Number of BN layers to test (max 49)");
  amap.parse(argc, argv);

  if (bitlength <= 1 || bitlength >= 45) {
    std::cerr << "bitlength must be in [2, 44]" << std::endl;
    return 1;
  }
  uint64_t mod = (1ULL << bitlength);

  sci::NetIO io(party == ALICE ? nullptr : address.c_str(), port);

  bool pass = RunMultiBN(party, &io, mod, num_layers);
  return pass ? 0 : 2;
}
