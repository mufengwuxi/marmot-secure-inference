#pragma once

#include "cryptoTools/Common/BitVector.h"
#include "cryptoTools/Common/block.h"

// This file captures the target integration contract for adapting the
// standalone 2PC_eq_cmp comparison protocol into OpenCheetah.
//
// Current cmp1<T> behavior:
// - owns its own socket lifecycle via asioConnect
// - owns its own OT/bootstrap lifecycle
// - produces a one-sided final comparison bit in oss_online()
//
// OpenCheetah ReLU-ring requires:
// - reuse of the existing runtime/transport
// - batched compare over transformed uint64_t inputs
// - output as boolean shares, one share held by each party
//
// This adapter contract is intentionally lightweight and does not yet wire in
// libOTe or OpenCheetah runtime objects. It provides a stable semantic target
// for the upcoming cmp1 refactor.
namespace oc_cmpot {

struct CompareConfig {
  int num_cmps = 0;
  int bitlength = 0;
  bool greater_than = true;
  bool equality = false;
  int radix_base = 0;
};

struct CompareShares {
  // Each party holds exactly one side of the boolean share output.
  // OpenCheetah's current ReLU integration expects xor-style boolean shares.
  osuCrypto::BitVector local_share;
};

class CompareAdapter {
public:
  virtual ~CompareAdapter() = default;

  // Optional explicit offline stage for future scheduling/alignment with the
  // caller's runtime.
  virtual void offline(const CompareConfig &config) = 0;

  // Produces this party's boolean share of the comparison result.
  virtual void compare_to_shares(CompareShares &out_share,
                                 const std::vector<osuCrypto::block> &data,
                                 const CompareConfig &config) = 0;
};

// Notes for the forthcoming cmp1-based implementation:
// 1. cmp1::oss_online currently resolves the final comparison bit on the
//    Receiver side by checking whether some query result equals zero.
// 2. To integrate with OpenCheetah, that final clear outcome must be replaced
//    by a shared encoding, e.g. both parties deriving xor/additive boolean
//    shares instead of one party learning the full bit.
// 3. cmp1 also needs constructor/runtime variants that accept an existing
//    transport/context instead of creating a new Asio socket internally.
// 4. A transitional bridge is possible: let Receiver learn the clear bit as
//    today, then split it into xor shares and send the masked share to Sender.
//    This is integration-friendly but weaker than a fully hidden-output rewrite.

} // namespace oc_cmpot
