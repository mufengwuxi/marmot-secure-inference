#pragma once

#include <memory>
#include <stdexcept>
#include <string>

#include "newcmp.h"
#include "oc_compare_adapter.h"

namespace oc_cmpot {

// Skeleton wrapper for the future cmp1<T>-based OpenCheetah integration.
//
// This class is intentionally non-functional today. Its job is to pin down the
// refactor target:
// - split the standalone cmp1 run() flow into caller-managed offline/online
// - replace one-sided final output with boolean shares
// - eventually consume an external runtime/transport instead of owning a socket
template <typename T> class Cmp1SharedAdapter : public CompareAdapter {
public:
  Role role;
  std::string ip;
  std::unique_ptr<cmp1<T>> protocol;
  int configured_num_cmps = -1;
  int configured_bitlength = -1;

  Cmp1SharedAdapter(Role role, std::string ip)
      : role(role), ip(std::move(ip)) {}

  ~Cmp1SharedAdapter() override = default;

  void offline(const CompareConfig &config) override {
    ensure_protocol(config);
    // Future work:
    // 1. Split cmp1 so this call performs only reusable preprocessing.
    // 2. Rebind transport/runtime ownership away from cmp1's standalone model.
  }

  void compare_to_shares(CompareShares &out_share,
                         const std::vector<osuCrypto::block> &data,
                         const CompareConfig &config) override {
    if (config.equality) {
      throw std::runtime_error(
          "Cmp1SharedAdapter only supports comparison, not equality");
    }
    if (!config.greater_than) {
      throw std::runtime_error(
          "Cmp1SharedAdapter currently expects greater-than semantics");
    }
    if (static_cast<int>(data.size()) != config.num_cmps) {
      throw std::runtime_error(
          "Cmp1SharedAdapter data/config num_cmps mismatch");
    }

    ensure_protocol(config);
    protocol->run_shared_bridge(data, out_share.local_share, config.bitlength,
                                1, false);
  }

private:
  void ensure_protocol(const CompareConfig &config) {
    if (config.num_cmps <= 0 || config.bitlength <= 0) {
      throw std::runtime_error(
          "Cmp1SharedAdapter requires positive num_cmps/bitlength");
    }

    if (!protocol || configured_num_cmps != config.num_cmps ||
        configured_bitlength != config.bitlength) {
      protocol =
          std::make_unique<cmp1<T>>(role, ip, config.num_cmps, config.bitlength);
      configured_num_cmps = config.num_cmps;
      configured_bitlength = config.bitlength;
    }
  }
};

} // namespace oc_cmpot

