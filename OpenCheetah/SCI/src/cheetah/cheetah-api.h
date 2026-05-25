// Author: Wen-jie Lu on 2021/9/14.
// Modified: Added Beaver Triple based FC offline/online protocol.
#ifndef SCI_CHEETAH_CHEETAH_API_H_
#define SCI_CHEETAH_CHEETAH_API_H_

#include "gemini/cheetah/hom_bn_ss.h"
#include "gemini/cheetah/hom_conv2d_ss.h"
#include "gemini/cheetah/hom_fc_ss.h"

namespace sci {
class NetIO;
}

namespace gemini {

// Stores the pre-computed Beaver Triple data from the offline phase.
// After fc_offline(), each party holds its own BeaverTriple instance:
//   - Client holds: mask_A, share_C_client
//   - Server holds: mask_B, share_C_server
// Invariant: share_C_client + share_C_server = mask_A * mask_B  (mod base_mod)
struct BeaverTriple {
  // Client's random mask A  (only meaningful on Client side)
  Tensor<uint64_t> mask_A;
  // Server's random mask B  (only meaningful on Server side)
  Tensor<uint64_t> mask_B;
  // This party's additive share of C = A * B
  Tensor<uint64_t> share_C;

  // Dimensions (both parties store these for convenience)
  int out_dim{0};
  int in_dim{0};
  uint64_t mod{0};
};

// Stores the pre-computed Beaver Triple for BN (element-wise multiplication).
// After bn_offline(), each party holds its own BeaverTripleBN instance:
//   - Client holds: mask_A, share_C_client
//   - Server holds: mask_B, share_C_server
// Invariant: share_C_client + share_C_server = mask_A ⊙ mask_B  (mod base_mod)
// where ⊙ denotes element-wise multiplication.
struct BeaverTripleBN {
  Tensor<uint64_t> mask_A;   // Client's random mask (vector, length = size)
  Tensor<uint64_t> mask_B;   // Server's random mask (vector, length = size)
  Tensor<uint64_t> share_C;  // This party's additive share of C = A ⊙ B
  int size{0};
  uint64_t mod{0};
};

struct BeaverTripleConv {
  Tensor<uint64_t> mask_A;
  std::vector<Tensor<uint64_t>> mask_B;
  Tensor<uint64_t> share_C;
  HomConv2DSS::Meta meta;
  uint64_t mod{0};
};

// The set of the linear protocols in the Cheetah's paper.
class CheetahLinear {
 public:
  using ConvMeta = HomConv2DSS::Meta;
  using FCMeta = HomFCSS::Meta;
  using BNMeta = HomBNSS::Meta;

  CheetahLinear(int party, sci::NetIO *io, uint64_t base_mod, size_t nthreads = 1);

  ~CheetahLinear() = default;

  // HomConv
  void conv2d(const Tensor<uint64_t> &in_tensor,
              const std::vector<Tensor<uint64_t>> &filters,
              const ConvMeta &meta, Tensor<uint64_t> &out_tensor) const;

  void conv2d_offline(const ConvMeta &meta, BeaverTripleConv &triple) const;

  void conv2d_online(const Tensor<uint64_t> &input_or_share,
                     const Tensor<uint64_t> &alice_input_share,
                     const std::vector<Tensor<uint64_t>> &filters,
                     const BeaverTripleConv &triple, const ConvMeta &meta,
                     Tensor<uint64_t> &out_share) const;

  // Original HomFC (Cheetah paper: pure online HE)
  void fc(const Tensor<uint64_t> &input_matrix,
          const Tensor<uint64_t> &weight_matrix, const FCMeta &meta,
          Tensor<uint64_t> &out_matrix) const;

  // ===== New: Beaver Triple based FC protocol =====

  // Offline phase: generate Beaver Triple (A, B, C) using HE.
  //   - Client generates random mask A, encrypts and sends Enc(A) to Server.
  //   - Server generates random mask B, computes Enc(A*B) homomorphically,
  //     splits C = A*B into two additive shares, sends Client's share back.
  //   - meta must have input_shape and weight_shape set.
  void fc_offline(const FCMeta &meta, BeaverTriple &triple) const;

  // Online phase: compute Z = X * W using the pre-computed Beaver Triple.
  //   - Client provides input X, Server provides weight W.
  //   - Client sends E = X - A (plaintext) to Server.
  //   - Server sends F = W - B (plaintext) to Client.
  //   - Each party computes its share of Z locally.
  //   - out_share is this party's additive share of X * W.
  void fc_online(const Tensor<uint64_t> &input_or_weight,
                 const BeaverTriple &triple,
                 const FCMeta &meta,
                 Tensor<uint64_t> &out_share) const;

  // Extended version for shared input (is_shared_input = true):
  //   - BOB passes his share <X>_bob as input_or_weight.
  //   - ALICE passes weight W as input_or_weight, and her share
  //     <X>_alice via alice_input_share.
  //   - BOB sends E_partial = <X>_bob - A; ALICE reconstructs
  //     E = E_partial + <X>_alice = X - A without learning X.
  void fc_online(const Tensor<uint64_t> &input_or_weight,
                 const Tensor<uint64_t> &alice_input_share,
                 const BeaverTriple &triple,
                 const FCMeta &meta,
                 Tensor<uint64_t> &out_share) const;

  // ===== End new FC methods =====

  // ===== New: Beaver Triple based BN protocol =====

  // Offline phase: generate Beaver Triple for element-wise multiplication.
  //   - Client generates random mask A, encrypts and sends Enc(A) to Server.
  //   - Server generates random mask B, computes Enc(A⊙B) homomorphically,
  //     splits C = A⊙B into two additive shares, sends Client's share back.
  //   - meta must have vec_shape set (for ElemWise BN).
  void bn_offline(const BNMeta &meta, BeaverTripleBN &triple) const;

  // Online phase: compute Z = X ⊙ W using the pre-computed BN Beaver Triple.
  //   - Client provides input X (or share), Server provides scale W.
  //   - Client sends E = X - A to Server, Server sends F = W - B to Client.
  //   - Each party computes its share of Z locally.
  void bn_online(const Tensor<uint64_t> &input_or_scale,
                 const BeaverTripleBN &triple,
                 const BNMeta &meta,
                 Tensor<uint64_t> &out_share) const;

  // Extended version for shared input:
  void bn_online(const Tensor<uint64_t> &input_or_scale,
                 const Tensor<uint64_t> &alice_input_share,
                 const BeaverTripleBN &triple,
                 const BNMeta &meta,
                 Tensor<uint64_t> &out_share) const;

  // ===== End new BN methods =====

  // The CrypTFlow2's like BN protocol.
  void bn(const Tensor<uint64_t> &input_vector,
          const Tensor<uint64_t> &scale_vector, const BNMeta &meta,
          Tensor<uint64_t> &out_vector) const;

  // HomBN
  void bn_direct(const Tensor<uint64_t> &input_tensor,
                 const Tensor<uint64_t> &scale_vector, const BNMeta &meta,
                 Tensor<uint64_t> &out_tensor) const;

  uint64_t io_counter() const;

  int party() const { return party_; }

  bool verify(const Tensor<uint64_t> &int_tensor,
              const std::vector<Tensor<uint64_t>> &filters,
              const ConvMeta &meta, const Tensor<uint64_t> &computed_tensor,
              int nbit_precision) const;

  template <typename T>
  void safe_erase(T *mem, size_t cnt) const {
    if (mem && cnt > 0) {
      seal::util::seal_memzero(mem, sizeof(T) * cnt);
    }
  }

 protected:
  int64_t get_signed(uint64_t v) const;
  uint64_t reduce(uint64_t v) const;

 private:
  void setUpForBN();

  int party_{-1};
  sci::NetIO *io_{nullptr};
  size_t nthreads_{1};

  uint64_t base_mod_{0};
  uint64_t mod_mask_{0};
  uint64_t positive_upper_{0};
  // If base_mod_ is not power-of-two
  std::optional<seal::Modulus> barrett_reducer_{std::nullopt};

  std::shared_ptr<seal::SEALContext> context_;
  std::shared_ptr<seal::SecretKey> sk_;  // Bob only
  std::shared_ptr<seal::PublicKey> pk_;  // Alice only

  std::vector<std::shared_ptr<seal::SEALContext>> bn_contexts_;
  std::vector<std::shared_ptr<seal::SecretKey>> bn_sks_;  // Bob only
  std::vector<std::shared_ptr<seal::PublicKey>> bn_pks_;  // Alice only

  HomFCSS fc_impl_;
  HomConv2DSS conv2d_impl_;
  HomBNSS bn_impl_;
};

}  // namespace gemini

#endif
