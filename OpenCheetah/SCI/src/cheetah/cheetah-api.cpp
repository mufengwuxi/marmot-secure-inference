// Author: Wen-jie Lu on 2021/9/14.
#include "cheetah/cheetah-api.h"

#include <seal/seal.h>
#include <random>

#include "gemini/cheetah/shape_inference.h"
#include "gemini/cheetah/tensor_encoder.h"
#include "utils/constants.h"  // ALICE & BOB
#include "utils/net_io_channel.h"

template <class CtType>
void send_ciphertext(sci::NetIO *io, const CtType &ct) {
  std::stringstream os;
  uint64_t ct_size;
  ct.save(os);
  ct_size = os.tellp();
  string ct_ser = os.str();
  io->send_data(&ct_size, sizeof(uint64_t));
  io->send_data(ct_ser.c_str(), ct_ser.size());
}

template <class EncVecCtType>
static void send_encrypted_vector(sci::NetIO *io, const EncVecCtType &ct_vec) {
  uint32_t ncts = ct_vec.size();
  io->send_data(&ncts, sizeof(uint32_t));
  for (size_t i = 0; i < ncts; ++i) {
    send_ciphertext(io, ct_vec.at(i));
  }
  io->flush();
}

static void recv_encrypted_vector(sci::NetIO *io,
                                  const seal::SEALContext &context,
                                  std::vector<seal::Ciphertext> &ct_vec,
                                  bool is_truncated = false);
static void recv_ciphertext(sci::NetIO *io, const seal::SEALContext &context,
                            seal::Ciphertext &ct, bool is_truncated = false);

namespace gemini {

TensorShape GetConv2DOutShape(const HomConv2DSS::Meta &meta) {
  auto o = shape_inference::Conv2D(meta.ishape, meta.fshape, meta.padding,
                                   meta.stride);
  if (!o) {
    printf("GetConv2DOutShape failed\n");
    return TensorShape({0, 0, 0});
  }
  o->Update(0, meta.n_filters);
  return *o;
}

uint64_t CheetahLinear::io_counter() const { return io_ ? io_->counter : 0; }

int64_t CheetahLinear::get_signed(uint64_t x) const {
  if (x >= base_mod_) {
    LOG(FATAL) << "CheetahLinear::get_signed input out-of-bound";
  }

  // [-2^{k-1}, 2^{k-1})
  if (x > positive_upper_)
    return static_cast<int64_t>(x - base_mod_);
  else
    return static_cast<int64_t>(x);
}

uint64_t CheetahLinear::reduce(uint64_t x) const {
  if (barrett_reducer_) {
    return seal::util::barrett_reduce_64(x, *barrett_reducer_);
  } else {
    return x & mod_mask_;
  }
}

CheetahLinear::CheetahLinear(int party, sci::NetIO *io, uint64_t base_mod,
                             size_t nthreads)
    : party_(party), io_(io), nthreads_(nthreads), base_mod_(base_mod) {
  if (base_mod < 2ULL || (int)std::log2(base_mod) >= 45) {
    throw std::logic_error("CheetahLinear: base_mod out-of-bound [2, 2^45)");
  }

  const bool is_mod_2k = IsTwoPower(base_mod_);

  if (is_mod_2k) {
    mod_mask_ = base_mod_ - 1;
    positive_upper_ = base_mod_ / 2;
  } else {
    barrett_reducer_ = seal::Modulus(base_mod_);
    // [0, 7) -> (-4, 3]
    // [0, 8) -> [-4, 4]
    // [0, odd) -> [-floor(odd/2), floor(odd/2)]
    positive_upper_ = (base_mod_ + 1) >> 1;
  }

  const uint64_t plain_mod = base_mod;  // [0, 2^k)

  using namespace seal;
  EncryptionParameters seal_parms(scheme_type::bfv);
  seal_parms.set_n_special_primes(0);
  // We are not exporting the pk/ct with more than 109-bit.
  std::vector<int> moduli_bits{60, 49};

  seal_parms.set_poly_modulus_degree(4096);
  seal_parms.set_coeff_modulus(CoeffModulus::Create(4096, moduli_bits));
  seal_parms.set_plain_modulus(plain_mod);
  context_ =
      std::make_shared<SEALContext>(seal_parms, true, sec_level_type::tc128);

  if (party == sci::BOB) {
    // Bob generate keys
    KeyGenerator keygen(*context_);
    // Keep secret key
    sk_ = std::make_shared<SecretKey>(keygen.secret_key());
    // Send public key
    Serializable<PublicKey> s_pk = keygen.create_public_key();

    std::stringstream os;
    s_pk.save(os);
    uint64_t pk_sze = static_cast<uint64_t>(os.tellp());
    const std::string &keys_str = os.str();

    io_->send_data(&pk_sze, sizeof(uint64_t));
    io_->send_data(keys_str.c_str(), pk_sze);

    conv2d_impl_.setUp(*context_, *sk_);
    fc_impl_.setUp(*context_, *sk_);
    bn_impl_.setUp(base_mod, *context_, *sk_);
  } else {
    pk_ = std::make_shared<PublicKey>();

    uint64_t pk_sze{0};
    io_->recv_data(&pk_sze, sizeof(uint64_t));
    char *key_buf = new char[pk_sze];
    io_->recv_data(key_buf, pk_sze);
    std::stringstream is;
    is.write(key_buf, pk_sze);
    pk_->load(*context_, is);
    delete[] key_buf;

    conv2d_impl_.setUp(*context_, std::nullopt, pk_);
    fc_impl_.setUp(*context_, std::nullopt, pk_);
    bn_impl_.setUp(base_mod, *context_, std::nullopt, pk_);
  }

  if (is_mod_2k) {
    setUpForBN();
  } else {
    std::vector<seal::SEALContext> bn_context{*context_};
    std::vector<std::optional<SecretKey>> bn_opt_sk;
    Code ok;
    if (party == sci::BOB) {
      bn_opt_sk.push_back(*sk_);
      ok = bn_impl_.setUp(plain_mod, bn_context, bn_opt_sk, {});
    } else {
      ok = bn_impl_.setUp(plain_mod, bn_context, bn_opt_sk, {});
    }

    if (ok != Code::OK) {
      throw std::runtime_error("BN setUP failed " + CodeMessage(ok));
    }
  }
}

void CheetahLinear::setUpForBN() {
  using namespace seal;
  size_t ntarget_bits = std::ceil(std::log2(base_mod_));
  size_t crt_bits = 2 * ntarget_bits + 1 + HomBNSS::kStatBits;

  const size_t nbits_per_crt_plain = [](size_t crt_bits) {
    constexpr size_t kMaxCRTPrime = 50;
    for (size_t nCRT = 1;; ++nCRT) {
      size_t np = CeilDiv(crt_bits, nCRT);
      if (np <= kMaxCRTPrime) return np;
    }
  }(crt_bits + 1);

  const size_t nCRT = CeilDiv<size_t>(crt_bits, nbits_per_crt_plain);
  std::vector<int> crt_primes_bits(nCRT, nbits_per_crt_plain);

  const size_t N = 4096;
  auto plain_crts = CoeffModulus::Create(N, crt_primes_bits);
  EncryptionParameters seal_parms(scheme_type::bfv);
  seal_parms.set_n_special_primes(0);
  // We are not exporting the pk/ct with more than 109-bit.
  std::vector<int> cipher_moduli_bits{60, 49};
  seal_parms.set_poly_modulus_degree(N);
  seal_parms.set_coeff_modulus(CoeffModulus::Create(N, cipher_moduli_bits));

  bn_contexts_.resize(nCRT);
  for (size_t i = 0; i < nCRT; ++i) {
    seal_parms.set_plain_modulus(plain_crts[i]);
    bn_contexts_[i] =
        std::make_shared<SEALContext>(seal_parms, true, sec_level_type::tc128);
  }

  std::vector<seal::SEALContext> contexts;
  std::vector<std::optional<SecretKey>> opt_sks;
  if (party_ == sci::BOB) {
    bn_sks_.resize(nCRT);
    for (size_t i = 0; i < nCRT; ++i) {
      KeyGenerator keygen(*bn_contexts_[i]);
      // Keep secret key
      bn_sks_[i] = std::make_shared<SecretKey>(keygen.secret_key());
      // Send public key
      Serializable<PublicKey> s_pk = keygen.create_public_key();

      std::stringstream os;
      s_pk.save(os);
      uint64_t pk_sze = static_cast<uint64_t>(os.tellp());
      const std::string &keys_str = os.str();

      io_->send_data(&pk_sze, sizeof(uint64_t));
      io_->send_data(keys_str.c_str(), pk_sze);
      contexts.emplace_back(*bn_contexts_[i]);
      opt_sks.emplace_back(*bn_sks_[i]);
    }
    auto code = bn_impl_.setUp(base_mod_, contexts, opt_sks, {});
    if (code != Code::OK) {
      throw std::runtime_error("BN setUp failed [" + CodeMessage(code) + "]");
    }
  } else {
    bn_pks_.resize(nCRT);
    for (size_t i = 0; i < nCRT; ++i) {
      bn_pks_[i] = std::make_shared<PublicKey>();
      uint64_t pk_sze{0};
      io_->recv_data(&pk_sze, sizeof(uint64_t));
      char *key_buf = new char[pk_sze];
      io_->recv_data(key_buf, pk_sze);
      std::stringstream is;
      is.write(key_buf, pk_sze);
      bn_pks_[i]->load(*bn_contexts_[i], is);
      delete[] key_buf;
      contexts.emplace_back(*bn_contexts_[i]);
    }

    auto code = bn_impl_.setUp(base_mod_, contexts, opt_sks, bn_pks_);
    if (code != Code::OK) {
      throw std::runtime_error("BN setUp failed [" + CodeMessage(code) + "]");
    }
  }
}

void SummaryTensor(Tensor<double> const &t, std::string tag) {
  double mn = *std::min_element(t.data(), t.data() + t.NumElements());
  double mx = *std::max_element(t.data(), t.data() + t.NumElements());
  std::cout << tag << " shape " << t.shape() << " values in [" << mn << ","
            << mx << "]\n";
}

bool CheetahLinear::verify(const Tensor<uint64_t> &in_tensor_share,
                           const std::vector<Tensor<uint64_t>> &filters,
                           const ConvMeta &meta,
                           const Tensor<uint64_t> &out_tensor_share,
                           int nbit_precision) const {
  size_t n_fitlers = filters.size();
  if (n_fitlers < 1) {
    LOG(WARNING) << "CheetahLinear::verify number of filters = 0";
    return false;
  }

  TensorShape ishape = in_tensor_share.shape();
  TensorShape fshape = filters[0].shape();

  auto oshape = GetConv2DOutShape(meta);

  if (!oshape.IsSameSize(out_tensor_share.shape())) {
    LOG(WARNING) << "CheetahLinear::verify oshape mismatch";
    return false;
  }
  if (!ishape.IsSameSize(meta.ishape)) {
    LOG(WARNING) << "CheetahLinear::verify ishape mismatch";
    return false;
  }
  if (!fshape.IsSameSize(meta.fshape)) {
    LOG(WARNING) << "CheetahLinear::verify fshape mismatch";
    return false;
  }

  if (party_ == sci::BOB) {
    io_->send_data(in_tensor_share.data(),
                   sizeof(uint64_t) * in_tensor_share.NumElements());
    io_->send_data(out_tensor_share.data(),
                   sizeof(uint64_t) * out_tensor_share.NumElements());
  } else {
    std::vector<uint64_t> in_tensor_raw(ishape.num_elements());
    std::vector<uint64_t> out_tensor_raw(oshape.num_elements());
    io_->recv_data(in_tensor_raw.data(),
                   sizeof(uint64_t) * in_tensor_raw.size());
    io_->recv_data(out_tensor_raw.data(),
                   sizeof(uint64_t) * out_tensor_raw.size());

    auto in_tensor = Tensor<uint64_t>::Wrap(in_tensor_raw.data(), ishape);
    auto out_tensor = Tensor<uint64_t>::Wrap(out_tensor_raw.data(), oshape);

    // Reconstruct
    in_tensor.tensor() += in_tensor_share.tensor();
    out_tensor.tensor() += out_tensor_share.tensor();

    in_tensor.tensor() =
        in_tensor.tensor().unaryExpr([this](uint64_t v) { return reduce(v); });
    out_tensor.tensor() =
        out_tensor.tensor().unaryExpr([this](uint64_t v) { return reduce(v); });

    auto cast_to_double = [this](uint64_t v, int nbits) -> double {
      // reduce to [0, p) from [0, 2p)
      int64_t sv = get_signed(reduce(v));
      return sv / std::pow(2., nbits);
    };

    Tensor<double> f64_in(in_tensor.shape());
    f64_in.tensor() = in_tensor.tensor().unaryExpr(
        [&](uint64_t v) { return cast_to_double(v, nbit_precision); });

    SummaryTensor(f64_in, "in_tensor");

    Tensor<uint64_t> ground;
    conv2d_impl_.idealFunctionality(in_tensor, filters, meta, ground);

    int cnt_err{0};
    for (auto c = 0; c < out_tensor.channels(); ++c) {
      for (auto h = 0; h < out_tensor.height(); ++h) {
        for (auto w = 0; w < out_tensor.width(); ++w) {
          int64_t g = get_signed(ground(c, h, w));
          int64_t g_ = get_signed(out_tensor(c, h, w));
          if (g != g_) {
            ++cnt_err;
          }
        }
      }
    }

    if (cnt_err == 0) {
      std::cout << "HomConv: matches" << std::endl;
    } else {
      std::cout << "HomConv: failed" << std::endl;
    }
  }

  return true;
}

void CheetahLinear::fc(const Tensor<uint64_t> &input_vector,
                       const Tensor<uint64_t> &weight_matrix,
                       const FCMeta &meta,
                       Tensor<uint64_t> &out_vec_share) const {
  // out_matrix = input_matrix * weight_matrix
  if (!input_vector.shape().IsSameSize(meta.input_shape)) {
    throw std::invalid_argument("CheetahLinear::fc input shape mismatch");
  }

  if (party_ == sci::ALICE &&
      !weight_matrix.shape().IsSameSize(meta.weight_shape)) {
    throw std::invalid_argument("CheetahLinear::fc weight shape mismatch");
  }

  TensorShape out_shape({meta.weight_shape.dim_size(0)});
  if (!out_vec_share.shape().IsSameSize(out_shape)) {
    // NOTE(Wen-jie) If the out_matrix may already wrap some memory
    // Then this Reshape will raise error.
    out_vec_share.Reshape(out_shape);
  }

  const auto &impl = fc_impl_;

  Code code;
  int nthreads = nthreads_;
  if (party_ == sci::BOB) {
    {
      std::vector<seal::Serializable<seal::Ciphertext>> ct_buff;
      code = impl.encryptInputVector(input_vector, meta, ct_buff, nthreads);
      if (code != Code::OK) {
        throw std::runtime_error("CheetahLinear::fc encryptInputVector [" +
                                 CodeMessage(code) + "]");
      }
      send_encrypted_vector(io_, ct_buff);
    }

    std::vector<seal::Ciphertext> ct_buff;
    recv_encrypted_vector(io_, *context_, ct_buff);
    code = impl.decryptToVector(ct_buff, meta, out_vec_share, nthreads);

    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::fc decryptToVector [" +
                               CodeMessage(code) + "]");
    }
  } else {
    std::vector<std::vector<seal::Plaintext>> encoded_matrix;
    code =
        impl.encodeWeightMatrix(weight_matrix, meta, encoded_matrix, nthreads);
    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::fc encodeWeightMatrix error [" +
                               CodeMessage(code) + "]");
    }
    std::vector<seal::Plaintext> vec_share1;
    if (meta.is_shared_input) {
      code = impl.encodeInputVector(input_vector, meta, vec_share1, nthreads);
      if (code != Code::OK) {
        throw std::runtime_error("CheetahLinear::fc encodeInputVector error [" +
                                 CodeMessage(code) + "]");
      }
    }

    uint32_t ncts{0};
    io_->recv_data(&ncts, sizeof(uint32_t));
    std::vector<seal::Ciphertext> vec_share0(ncts);
    for (size_t i = 0; i < ncts; ++i) {
      recv_ciphertext(io_, *context_, vec_share0[i]);
    }

    std::vector<seal::Ciphertext> out_vec_share0;
    auto code = impl.matVecMul(encoded_matrix, vec_share0, vec_share1, meta,
                               out_vec_share0, out_vec_share, nthreads);
    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::fc matmul2D error [" +
                               CodeMessage(code) + "]");
    }
    send_encrypted_vector(io_, out_vec_share0);
  }
}

void CheetahLinear::fc_offline(const FCMeta &meta,
                               BeaverTriple &triple) const {
  const int out_dim = meta.weight_shape.dim_size(0);
  const int in_dim  = meta.weight_shape.dim_size(1);

  triple.out_dim = out_dim;
  triple.in_dim  = in_dim;
  triple.mod     = base_mod_;

  const auto &impl = fc_impl_;
  Code code;
  int nthreads = nthreads_;

  if (party_ == sci::BOB) {
    // ----- Client (BOB) side -----
    // 1. Generate random mask A (vector of length in_dim)
    triple.mask_A.Reshape(TensorShape({in_dim}));
    {
      std::mt19937_64 rng(std::random_device{}());
      std::uniform_int_distribution<uint64_t> dist(0, base_mod_ - 1);
      for (int i = 0; i < in_dim; ++i) {
        triple.mask_A(i) = dist(rng);
      }
    }

    // 2. Encrypt mask_A and send to Server (reuse HomFCSS::encryptInputVector)
    {
      std::vector<seal::Serializable<seal::Ciphertext>> ct_buff;
      code = impl.encryptInputVector(triple.mask_A, meta, ct_buff, nthreads);
      if (code != Code::OK) {
        throw std::runtime_error("fc_offline: encryptInputVector failed [" +
                                 CodeMessage(code) + "]");
      }
      send_encrypted_vector(io_, ct_buff);
    }

    // 5. Receive Enc(A*B + r) from Server, decrypt to get share_C
    {
      std::vector<seal::Ciphertext> ct_result;
      recv_encrypted_vector(io_, *context_, ct_result);
      code = impl.decryptToVector(ct_result, meta, triple.share_C, nthreads);
      if (code != Code::OK) {
        throw std::runtime_error("fc_offline: decryptToVector failed [" +
                                 CodeMessage(code) + "]");
      }
    }

  } else {
    // ----- Server (ALICE) side -----
    // 3. Generate random mask B (matrix of shape out_dim x in_dim)
    triple.mask_B.Reshape(TensorShape({out_dim, in_dim}));
    {
      std::mt19937_64 rng(std::random_device{}());
      std::uniform_int_distribution<uint64_t> dist(0, base_mod_ - 1);
      for (int r = 0; r < out_dim; ++r) {
        for (int c = 0; c < in_dim; ++c) {
          triple.mask_B(r, c) = dist(rng);
        }
      }
    }

    // 4. Encode mask_B as weight matrix (reuse HomFCSS::encodeWeightMatrix)
    std::vector<std::vector<seal::Plaintext>> encoded_B;
    code = impl.encodeWeightMatrix(triple.mask_B, meta, encoded_B, nthreads);
    if (code != Code::OK) {
      throw std::runtime_error("fc_offline: encodeWeightMatrix failed [" +
                               CodeMessage(code) + "]");
    }

    // Receive Enc(A) from Client
    uint32_t ncts{0};
    io_->recv_data(&ncts, sizeof(uint32_t));
    std::vector<seal::Ciphertext> enc_A(ncts);
    for (size_t i = 0; i < ncts; ++i) {
      recv_ciphertext(io_, *context_, enc_A[i]);
    }

    // Homomorphic matVecMul: Enc(A*B), and get Server's share_C = -r
    //   matVecMul internally does: out_ct = B * Enc(A), adds random mask r,
    //   and stores (-r) into triple.share_C (the out_share1 parameter).
    std::vector<seal::Plaintext> empty_share1;  // no shared_input in offline
    std::vector<seal::Ciphertext> out_ct;

    // We set is_shared_input = false for offline phase since Client provides
    // the full Enc(A), not a share.
    FCMeta offline_meta = meta;
    offline_meta.is_shared_input = false;

    code = impl.matVecMul(encoded_B, enc_A, empty_share1, offline_meta,
                          out_ct, triple.share_C, nthreads);
    if (code != Code::OK) {
      throw std::runtime_error("fc_offline: matVecMul failed [" +
                               CodeMessage(code) + "]");
    }

    // Send result ciphertexts back to Client
    send_encrypted_vector(io_, out_ct);
  }
}

// ===== Beaver Triple based FC: Online Phase =====
//
// Given pre-computed Beaver Triple (A, B, C) where C = A * B:
//
// Case 1: is_shared_input = false (BOB holds full X, ALICE holds full W)
//   Client computes E = X - A, sends E to Server.
//   Server computes F = W - B, sends F to Client.
//   Client computes: <Z>_c = A * F + <C>_c
//   Server computes: <Z>_s = E * F + E * B + <C>_s
//
// Case 2: is_shared_input = true (both hold additive shares of X)
//   Client computes E_partial = <X>_bob - A, sends E_partial to Server.
//   Server reconstructs E = E_partial + <X>_alice = X - A.
//   Server computes F = W - B, sends F to Client.
//   Client computes: <Z>_c = A * F + <C>_c
//   Server computes: <Z>_s = E * F + E * B + <C>_s
//   (Same local formulas once E is known; only E construction differs.)
//
// Result: <Z>_c + <Z>_s = X * W
//
// Parameters:
//   input_or_weight: Client passes its input (full X or <X>_bob),
//                    Server passes weight W (matrix).
//                    When is_shared_input = true, Server must also supply
//                    <X>_alice via a Tensor of shape input_shape; this is
//                    passed as input_or_weight on ALICE's side is still W,
//                    and the ALICE share of X is passed as alice_input_share.
//   alice_input_share: (only used when is_shared_input = true)
//                      ALICE's additive share of X. Ignored on BOB side.
//   triple: the BeaverTriple from fc_offline()
//   out_share: this party's additive share of X * W
//
void CheetahLinear::fc_online(const Tensor<uint64_t> &input_or_weight,
                              const BeaverTriple &triple,
                              const FCMeta &meta,
                              Tensor<uint64_t> &out_share) const {
  // Delegate to the extended version with an empty alice_input_share
  Tensor<uint64_t> empty;
  fc_online(input_or_weight, empty, triple, meta, out_share);
}

void CheetahLinear::fc_online(const Tensor<uint64_t> &input_or_weight,
                              const Tensor<uint64_t> &alice_input_share,
                              const BeaverTriple &triple,
                              const FCMeta &meta,
                              Tensor<uint64_t> &out_share) const {
  const int out_dim = triple.out_dim;
  const int in_dim  = triple.in_dim;
  const uint64_t mod = triple.mod;
  const bool is_shared = meta.is_shared_input;

  out_share.Reshape(TensorShape({out_dim}));

  if (party_ == sci::BOB) {
    // ----- Client (BOB) side -----
    // input_or_weight is X (full) or <X>_bob (share)
    const auto &X_or_share = input_or_weight;

    // 1. Compute E (or E_partial when shared) = X_or_share - A
    std::vector<uint64_t> E(in_dim);
    for (int i = 0; i < in_dim; ++i) {
      E[i] = (X_or_share(i) + mod - triple.mask_A(i)) % mod;
    }

    // 2. Send E (or E_partial) to Server
    io_->send_data(E.data(), in_dim * sizeof(uint64_t));
    io_->flush();

    // 3. Receive F from Server (F is a matrix of shape out_dim x in_dim)
    std::vector<uint64_t> F(static_cast<size_t>(out_dim) * in_dim);
    io_->recv_data(F.data(), out_dim * in_dim * sizeof(uint64_t));

    // 4. Compute <Z>_c = A * F + <C>_c
    for (int r = 0; r < out_dim; ++r) {
      uint64_t acc = 0;
      for (int c = 0; c < in_dim; ++c) {
        uint64_t a_val = triple.mask_A(c);
        uint64_t f_val = F[static_cast<size_t>(r) * in_dim + c];
        acc = (acc + a_val * f_val) % mod;
      }
      out_share(r) = (acc + triple.share_C(r)) % mod;
    }

  } else {
    // ----- Server (ALICE) side -----
    // input_or_weight is W (matrix of shape out_dim x in_dim)
    const auto &W = input_or_weight;

    // 1. Compute F = W - B (mod base_mod)
    std::vector<uint64_t> F(static_cast<size_t>(out_dim) * in_dim);
    for (int r = 0; r < out_dim; ++r) {
      for (int c = 0; c < in_dim; ++c) {
        size_t idx = static_cast<size_t>(r) * in_dim + c;
        F[idx] = (W(r, c) + mod - triple.mask_B(r, c)) % mod;
      }
    }

    // 2. Receive E_partial (or full E) from Client
    std::vector<uint64_t> E(in_dim);
    io_->recv_data(E.data(), in_dim * sizeof(uint64_t));

    // 2b. If shared input, reconstruct E = E_partial + <X>_alice
    //     E_partial = <X>_bob - A, so E = <X>_bob - A + <X>_alice = X - A
    if (is_shared) {
      for (int i = 0; i < in_dim; ++i) {
        E[i] = (E[i] + alice_input_share(i)) % mod;
      }
    }

    // 3. Send F to Client
    io_->send_data(F.data(), out_dim * in_dim * sizeof(uint64_t));
    io_->flush();

    // 4. Compute <Z>_s = E * F + E * B + <C>_s
    for (int r = 0; r < out_dim; ++r) {
      uint64_t acc_ef = 0;
      uint64_t acc_eb = 0;
      for (int c = 0; c < in_dim; ++c) {
        size_t idx = static_cast<size_t>(r) * in_dim + c;
        acc_ef = (acc_ef + E[c] * F[idx]) % mod;
        acc_eb = (acc_eb + E[c] * triple.mask_B(r, c)) % mod;
      }
      out_share(r) = (acc_ef + acc_eb + triple.share_C(r)) % mod;
    }
  }
}

// ===== Beaver Triple based BN: Offline Phase =====
//
// BN is element-wise multiplication: Z[i] = X[i] * W[i]
// Offline: generate random A (Client), B (Server), compute C = A鈯橞 via HE.
// Uses the existing bn() HE machinery (HomBNSS) with random masks.
//
void CheetahLinear::bn_offline(const BNMeta &meta,
                               BeaverTripleBN &triple) const {
  const int size = meta.vec_shape.length();
  triple.size = size;
  triple.mod = base_mod_;

  const auto &impl = bn_impl_;
  Code code;
  int nthreads = nthreads_;

  if (party_ == sci::BOB) {
    // ----- Client (BOB) side -----
    // 1. Generate random mask A (vector of length size)
    triple.mask_A.Reshape(TensorShape({size}));
    {
      std::mt19937_64 rng(std::random_device{}());
      std::uniform_int_distribution<uint64_t> dist(0, base_mod_ - 1);
      for (int i = 0; i < size; ++i) {
        triple.mask_A(i) = dist(rng);
      }
    }

    // 2. Encrypt mask_A and send to Server
    {
      std::vector<seal::Serializable<seal::Ciphertext>> ct_buff;
      code = impl.encryptVector(triple.mask_A, meta, ct_buff, nthreads);
      if (code != Code::OK) {
        throw std::runtime_error("bn_offline: encryptVector failed [" +
                                 CodeMessage(code) + "]");
      }
      code = impl.sendEncryptVector(io_, ct_buff, meta);
      if (code != Code::OK) {
        throw std::runtime_error("bn_offline: sendEncryptVector failed [" +
                                 CodeMessage(code) + "]");
      }
    }

    // 5. Receive Enc(A鈯橞 + r) from Server, decrypt to get share_C
    {
      std::vector<seal::Ciphertext> ct_result;
      code = impl.recvEncryptVector(io_, ct_result, meta);
      if (code != Code::OK) {
        throw std::runtime_error("bn_offline: recvEncryptVector failed [" +
                                 CodeMessage(code) + "]");
      }
      code = impl.decryptToVector(ct_result, meta, triple.share_C, nthreads);
      if (code != Code::OK) {
        throw std::runtime_error("bn_offline: decryptToVector failed [" +
                                 CodeMessage(code) + "]");
      }
    }

  } else {
    // ----- Server (ALICE) side -----
    // 3. Generate random mask B (vector of length size)
    triple.mask_B.Reshape(TensorShape({size}));
    {
      std::mt19937_64 rng(std::random_device{}());
      std::uniform_int_distribution<uint64_t> dist(0, base_mod_ - 1);
      for (int i = 0; i < size; ++i) {
        triple.mask_B(i) = dist(rng);
      }
    }

    // 4. Encode mask_B as scales
    std::vector<seal::Plaintext> encoded_B;
    code = impl.encodeScales(triple.mask_B, meta, encoded_B, nthreads);
    if (code != Code::OK) {
      throw std::runtime_error("bn_offline: encodeScales failed [" +
                               CodeMessage(code) + "]");
    }

    // Receive Enc(A) from Client
    std::vector<seal::Ciphertext> enc_A;
    code = impl.recvEncryptVector(io_, enc_A, meta);
    if (code != Code::OK) {
      throw std::runtime_error("bn_offline: recvEncryptVector failed [" +
                               CodeMessage(code) + "]");
    }

    // Homomorphic element-wise multiply: Enc(A鈯橞)
    // and add random mask, get Server's share_C = -r
    std::vector<seal::Plaintext> empty_share;  // no shared_input in offline
    std::vector<seal::Ciphertext> out_ct;

    BNMeta offline_meta = meta;
    offline_meta.is_shared_input = false;

    code = impl.bn(enc_A, empty_share, encoded_B, offline_meta,
                   out_ct, triple.share_C, nthreads);
    if (code != Code::OK) {
      throw std::runtime_error("bn_offline: bn failed [" +
                               CodeMessage(code) + "]");
    }

    // Send result back to Client
    code = impl.sendEncryptVector(io_, out_ct, meta);
    if (code != Code::OK) {
      throw std::runtime_error("bn_offline: sendEncryptVector failed [" +
                               CodeMessage(code) + "]");
    }
  }
}

// ===== Beaver Triple based BN: Online Phase =====
//
// Given pre-computed BN Beaver Triple (A, B, C) where C = A 鈯?B:
//   Client computes E = X - A, sends E to Server.
//   Server computes F = W - B, sends F to Client.
//   Client computes: <Z>_c[i] = A[i] * F[i] + share_C_c[i]
//   Server computes: <Z>_s[i] = E[i] * F[i] + E[i] * B[i] + share_C_s[i]
//   Result: <Z>_c + <Z>_s = X 鈯?W
//
void CheetahLinear::bn_online(const Tensor<uint64_t> &input_or_scale,
                              const BeaverTripleBN &triple,
                              const BNMeta &meta,
                              Tensor<uint64_t> &out_share) const {
  Tensor<uint64_t> empty;
  bn_online(input_or_scale, empty, triple, meta, out_share);
}

void CheetahLinear::bn_online(const Tensor<uint64_t> &input_or_scale,
                              const Tensor<uint64_t> &alice_input_share,
                              const BeaverTripleBN &triple,
                              const BNMeta &meta,
                              Tensor<uint64_t> &out_share) const {
  const int size = triple.size;
  const uint64_t mod = triple.mod;
  const bool is_shared = meta.is_shared_input;

  out_share.Reshape(TensorShape({size}));

  if (party_ == sci::BOB) {
    // ----- Client (BOB) side -----
    const auto &X = input_or_scale;

    // 1. Compute E = X - A (element-wise)
    std::vector<uint64_t> E(size);
    for (int i = 0; i < size; ++i) {
      E[i] = (X(i) + mod - triple.mask_A(i)) % mod;
    }

    // 2. Send E to Server
    io_->send_data(E.data(), size * sizeof(uint64_t));
    io_->flush();

    // 3. Receive F from Server
    std::vector<uint64_t> F(size);
    io_->recv_data(F.data(), size * sizeof(uint64_t));

    // 4. Compute <Z>_c[i] = A[i] * F[i] + share_C[i]
    for (int i = 0; i < size; ++i) {
      uint64_t af = (triple.mask_A(i) * F[i]) % mod;
      out_share(i) = (af + triple.share_C(i)) % mod;
    }

  } else {
    // ----- Server (ALICE) side -----
    const auto &W = input_or_scale;

    // 1. Compute F = W - B (element-wise)
    std::vector<uint64_t> F(size);
    for (int i = 0; i < size; ++i) {
      F[i] = (W(i) + mod - triple.mask_B(i)) % mod;
    }

    // 2. Receive E from Client
    std::vector<uint64_t> E(size);
    io_->recv_data(E.data(), size * sizeof(uint64_t));

    // 2b. If shared input, reconstruct E = E_partial + <X>_alice
    if (is_shared) {
      for (int i = 0; i < size; ++i) {
        E[i] = (E[i] + alice_input_share(i)) % mod;
      }
    }

    // 3. Send F to Client
    io_->send_data(F.data(), size * sizeof(uint64_t));
    io_->flush();

    // 4. Compute <Z>_s[i] = E[i]*F[i] + E[i]*B[i] + share_C[i]
    for (int i = 0; i < size; ++i) {
      uint64_t ef = (E[i] * F[i]) % mod;
      uint64_t eb = (E[i] * triple.mask_B(i)) % mod;
      out_share(i) = (ef + eb + triple.share_C(i)) % mod;
    }
  }
}

void CheetahLinear::conv2d(const Tensor<uint64_t> &in_tensor,
                           const std::vector<Tensor<uint64_t>> &filters,
                           const ConvMeta &meta,
                           Tensor<uint64_t> &out_tensor) const {
  if (!meta.ishape.IsSameSize(in_tensor.shape())) {
    throw std::invalid_argument("CheetahLinear::conv2d meta.ishape mismatch");
  }
  if (meta.n_filters != filters.size()) {
    throw std::invalid_argument(
        "CheetahLinear::conv2d meta.n_filters mismatch");
  }
  for (const auto &f : filters) {
    if (!meta.fshape.IsSameSize(f.shape())) {
      throw std::invalid_argument("CheetahLinear::conv2d meta.fshape mismatch");
    }
  }

  const auto &impl = conv2d_impl_;
  std::cerr << "[cheetah-conv2d] party=" << party_
            << " begin n_filters=" << meta.n_filters
            << " shared_input=" << meta.is_shared_input
            << " stride=" << meta.stride << std::endl;

  Code code;
  if (party_ == sci::BOB) {
    {
      std::vector<seal::Serializable<seal::Ciphertext>> ct_buff;
      std::cerr << "[cheetah-conv2d] party=" << party_
                << " encryptImage begin" << std::endl;
      code = impl.encryptImage(in_tensor, meta, ct_buff, nthreads_);
      if (code != Code::OK) {
        throw std::runtime_error("CheetahLinear::conv2d encryptImage " +
                                 CodeMessage(code));
      }
      std::cerr << "[cheetah-conv2d] party=" << party_
                << " encryptImage done ncts=" << ct_buff.size() << std::endl;
      send_encrypted_vector(io_, ct_buff);
      std::cerr << "[cheetah-conv2d] party=" << party_
                << " sent encrypted image" << std::endl;
    }

    // Wait for result
    std::vector<seal::Ciphertext> ct_buff;
    std::cerr << "[cheetah-conv2d] party=" << party_
              << " waiting result ciphertexts" << std::endl;
    recv_encrypted_vector(io_, *context_, ct_buff, true);
    std::cerr << "[cheetah-conv2d] party=" << party_
              << " received result ciphertexts ncts=" << ct_buff.size()
              << std::endl;

    std::cerr << "[cheetah-conv2d] party=" << party_
              << " decryptToTensor begin" << std::endl;
    code = impl.decryptToTensor(ct_buff, meta, out_tensor, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::conv2d decryptToTensor " +
                               CodeMessage(code));
    }
    std::cerr << "[cheetah-conv2d] party=" << party_
              << " decryptToTensor done" << std::endl;
  } else {
    std::vector<std::vector<seal::Plaintext>> encoded_filters;
    std::cerr << "[cheetah-conv2d] party=" << party_
              << " encodeFilters begin" << std::endl;
    code = impl.encodeFilters(filters, meta, encoded_filters, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::conv2d ecnodeFilters " +
                               CodeMessage(code));
    }
    std::cerr << "[cheetah-conv2d] party=" << party_
              << " encodeFilters done outer=" << encoded_filters.size()
              << std::endl;

    std::vector<seal::Plaintext> encoded_share;
    if (meta.is_shared_input) {
      std::cerr << "[cheetah-conv2d] party=" << party_
                << " encodeImage begin" << std::endl;
      code = impl.encodeImage(in_tensor, meta, encoded_share, nthreads_);
      if (code != Code::OK) {
        throw std::runtime_error("CheetahLinear::conv2d encodeImage " +
                                 CodeMessage(code));
      }
      std::cerr << "[cheetah-conv2d] party=" << party_
                << " encodeImage done slots=" << encoded_share.size()
                << std::endl;
    }

    std::vector<seal::Ciphertext> ct_buff;
    std::cerr << "[cheetah-conv2d] party=" << party_
              << " waiting encrypted image" << std::endl;
    recv_encrypted_vector(io_, *context_, ct_buff, false);
    std::cerr << "[cheetah-conv2d] party=" << party_
              << " received encrypted image ncts=" << ct_buff.size()
              << std::endl;

    std::vector<seal::Ciphertext> out_ct;
    std::cerr << "[cheetah-conv2d] party=" << party_
              << " conv2DSS begin" << std::endl;
    auto code = impl.conv2DSS(ct_buff, encoded_share, encoded_filters, meta,
                              out_ct, out_tensor, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::conv2d conv2DSS: " +
                               CodeMessage(code));
    }
    std::cerr << "[cheetah-conv2d] party=" << party_
              << " conv2DSS done out_ncts=" << out_ct.size() << std::endl;
    send_encrypted_vector(io_, out_ct);
    std::cerr << "[cheetah-conv2d] party=" << party_
              << " sent result ciphertexts" << std::endl;
  }
}

void CheetahLinear::conv2d_offline(const ConvMeta &meta,
                                   BeaverTripleConv &triple) const {
  triple.meta = meta;
  triple.meta.is_shared_input = false;
  triple.mod = base_mod_;

  const auto &impl = conv2d_impl_;
  Code code;
  if (party_ == sci::BOB) {
    triple.mask_A.Reshape(meta.ishape);
    {
      std::mt19937_64 rng(std::random_device{}());
      std::uniform_int_distribution<uint64_t> dist(0, base_mod_ - 1);
      for (long i = 0; i < triple.mask_A.NumElements(); ++i) {
        triple.mask_A.data()[i] = dist(rng);
      }
    }

    std::vector<seal::Serializable<seal::Ciphertext>> ct_buff;
    code = impl.encryptImage(triple.mask_A, triple.meta, ct_buff, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::conv2d_offline encryptImage " +
                               CodeMessage(code));
    }
    send_encrypted_vector(io_, ct_buff);

    std::vector<seal::Ciphertext> out_ct;
    recv_encrypted_vector(io_, *context_, out_ct, true);
    code = impl.decryptToTensor(out_ct, triple.meta, triple.share_C, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::conv2d_offline decryptToTensor " +
                               CodeMessage(code));
    }
  } else {
    triple.mask_B.resize(meta.n_filters);
    for (auto &f : triple.mask_B) {
      f.Reshape(meta.fshape);
    }
    {
      std::mt19937_64 rng(std::random_device{}());
      std::uniform_int_distribution<uint64_t> dist(0, base_mod_ - 1);
      for (auto &f : triple.mask_B) {
        for (long i = 0; i < f.NumElements(); ++i) {
          f.data()[i] = dist(rng);
        }
      }
    }

    std::vector<std::vector<seal::Plaintext>> encoded_B;
    code = impl.encodeFilters(triple.mask_B, triple.meta, encoded_B, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::conv2d_offline encodeFilters " +
                               CodeMessage(code));
    }

    std::vector<seal::Ciphertext> ct_buff;
    recv_encrypted_vector(io_, *context_, ct_buff, false);

    std::vector<seal::Plaintext> empty_share;
    std::vector<seal::Ciphertext> out_ct;
    code = impl.conv2DSS(ct_buff, empty_share, encoded_B, triple.meta, out_ct,
                         triple.share_C, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::conv2d_offline conv2DSS " +
                               CodeMessage(code));
    }
    send_encrypted_vector(io_, out_ct);
  }
}

void CheetahLinear::conv2d_online(const Tensor<uint64_t> &input_or_share,
                                  const Tensor<uint64_t> &alice_input_share,
                                  const std::vector<Tensor<uint64_t>> &filters,
                                  const BeaverTripleConv &triple,
                                  const ConvMeta &meta,
                                  Tensor<uint64_t> &out_share) const {
  if (!meta.ishape.IsSameSize(triple.meta.ishape) ||
      !meta.fshape.IsSameSize(triple.meta.fshape) ||
      meta.n_filters != triple.meta.n_filters ||
      meta.padding != triple.meta.padding ||
      meta.stride != triple.meta.stride) {
    throw std::invalid_argument("CheetahLinear::conv2d_online meta mismatch");
  }

  ConvMeta local_meta = meta;
  local_meta.is_shared_input = false;
  const uint64_t mod = triple.mod;

  if (party_ == sci::BOB) {
    Tensor<uint64_t> E(meta.ishape);
    for (long i = 0; i < E.NumElements(); ++i) {
      E.data()[i] =
          (input_or_share.data()[i] + mod - triple.mask_A.data()[i]) % mod;
    }
    io_->send_data(E.data(), E.NumElements() * sizeof(uint64_t));
    io_->flush();

    std::vector<Tensor<uint64_t>> F(meta.n_filters);
    for (auto &f : F) {
      f.Reshape(meta.fshape);
    }
    for (auto &f : F) {
      io_->recv_data(f.data(), f.NumElements() * sizeof(uint64_t));
    }

    Tensor<uint64_t> tmp;
    auto code =
        conv2d_impl_.idealFunctionality(triple.mask_A, F, local_meta, tmp);
    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::conv2d_online idealFunctionality(A,F) " +
                               CodeMessage(code));
    }

    out_share.Reshape(tmp.shape());
    for (long i = 0; i < out_share.NumElements(); ++i) {
      out_share.data()[i] = (tmp.data()[i] + triple.share_C.data()[i]) % mod;
    }
  } else {
    if (filters.size() != meta.n_filters) {
      throw std::invalid_argument(
          "CheetahLinear::conv2d_online filters size mismatch");
    }

    std::vector<Tensor<uint64_t>> F(meta.n_filters);
    for (size_t m = 0; m < meta.n_filters; ++m) {
      F[m].Reshape(meta.fshape);
      for (long i = 0; i < F[m].NumElements(); ++i) {
        F[m].data()[i] =
            (filters[m].data()[i] + mod - triple.mask_B[m].data()[i]) % mod;
      }
    }

    Tensor<uint64_t> E(meta.ishape);
    io_->recv_data(E.data(), E.NumElements() * sizeof(uint64_t));
    if (meta.is_shared_input) {
      for (long i = 0; i < E.NumElements(); ++i) {
        E.data()[i] = (E.data()[i] + alice_input_share.data()[i]) % mod;
      }
    }

    for (const auto &f : F) {
      io_->send_data(f.data(), f.NumElements() * sizeof(uint64_t));
    }
    io_->flush();

    Tensor<uint64_t> tmp_ew;
    auto code =
        conv2d_impl_.idealFunctionality(E, filters, local_meta, tmp_ew);
    if (code != Code::OK) {
      throw std::runtime_error("CheetahLinear::conv2d_online idealFunctionality(E,W) " +
                               CodeMessage(code));
    }

    out_share.Reshape(tmp_ew.shape());
    for (long i = 0; i < out_share.NumElements(); ++i) {
      out_share.data()[i] =
          (tmp_ew.data()[i] + triple.share_C.data()[i]) % mod;
    }
  }
}

void CheetahLinear::bn(const Tensor<uint64_t> &input_vector,
                       const Tensor<uint64_t> &scale_vector, const BNMeta &meta,
                       Tensor<uint64_t> &out_vector) const {
  if (meta.is_shared_input &&
      !input_vector.shape().IsSameSize(meta.vec_shape)) {
    throw std::runtime_error("bn input_vector shape mismatch");
  }
  Code code;
  if (party_ == sci::BOB) {
    {
      std::vector<seal::Serializable<seal::Ciphertext>> ct_buff;
      code = bn_impl_.encryptVector(input_vector, meta, ct_buff, nthreads_);
      if (code != Code::OK) {
        throw std::runtime_error("bn encryptVector [" + CodeMessage(code) +
                                 "]");
      }
      code = bn_impl_.sendEncryptVector(io_, ct_buff, meta);
      if (code != Code::OK) {
        throw std::runtime_error("bn sendEncryptVector [" + CodeMessage(code) +
                                 "]");
      }
    }

    std::vector<seal::Ciphertext> ct_buff;
    code = bn_impl_.recvEncryptVector(io_, ct_buff, meta);
    if (code != Code::OK) {
      throw std::runtime_error("bn recvEncryptVector [" + CodeMessage(code) +
                               "]");
    }

    code = bn_impl_.decryptToVector(ct_buff, meta, out_vector, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("bn decryptToVector [" + CodeMessage(code) +
                               "]");
    }
  } else {
    if (!scale_vector.shape().IsSameSize(meta.vec_shape)) {
      throw std::runtime_error("bn scale_vector shape mismatch");
    }

    std::vector<seal::Plaintext> encoded_vector;
    std::vector<seal::Plaintext> encoded_scales;
    if (meta.is_shared_input) {
      code =
          bn_impl_.encodeVector(input_vector, meta, encoded_vector, nthreads_);
      if (code != Code::OK) {
        throw std::runtime_error("bn encodeVector [" + CodeMessage(code) + "]");
      }
    }

    code = bn_impl_.encodeScales(scale_vector, meta, encoded_scales, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("bn encodeScales [" + CodeMessage(code) + "]");
    }

    std::vector<seal::Ciphertext> encrypted_vector;
    code = bn_impl_.recvEncryptVector(io_, encrypted_vector, meta);
    if (code != Code::OK) {
      throw std::runtime_error("bn recvEncryptVector [" + CodeMessage(code) +
                               "]");
    }
    if (encrypted_vector.size() != encoded_scales.size()) {
      LOG(FATAL) << "vector / scales size mismatch";
    }
    std::vector<seal::Ciphertext> out_ct;
    code = bn_impl_.bn(encrypted_vector, encoded_vector, encoded_scales, meta,
                       out_ct, out_vector, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("bn failed [" + CodeMessage(code) + "]");
    }

    code = bn_impl_.sendEncryptVector(io_, out_ct, meta);
    if (code != Code::OK) {
      throw std::runtime_error("bn sendEncryptVector [" + CodeMessage(code) +
                               "]");
    }
  }
}

void CheetahLinear::bn_direct(const Tensor<uint64_t> &input_tensor,
                              const Tensor<uint64_t> &scale_vector,
                              const BNMeta &meta,
                              Tensor<uint64_t> &out_tensor) const {
  if (meta.is_shared_input && !input_tensor.shape().IsSameSize(meta.ishape)) {
    throw std::runtime_error("bn_direct input_vector shape mismatch");
  }
  Code code;
  if (party_ == sci::BOB) {
    {
      std::vector<seal::Serializable<seal::Ciphertext>> ct_buff;
      code = bn_impl_.encryptTensor(input_tensor, meta, ct_buff, nthreads_);
      if (code != Code::OK) {
        throw std::runtime_error("bn_direct encryptVector [" +
                                 CodeMessage(code) + "]");
      }
      send_encrypted_vector(io_, ct_buff);
    }

    std::vector<seal::Ciphertext> ct_buff;
    recv_encrypted_vector(io_, *context_, ct_buff);

    code = bn_impl_.decryptToTensor(ct_buff, meta, out_tensor, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("bn_direct decryptToTensor [" +
                               CodeMessage(code) + "]");
    }
  } else {
    if (scale_vector.dims() != 1 ||
        scale_vector.length() != input_tensor.channels()) {
      throw std::runtime_error("bn_direct scale_vector shape mismatch");
    }

    std::vector<seal::Plaintext> encoded_tensor;
    if (meta.is_shared_input) {
      code =
          bn_impl_.encodeTensor(input_tensor, meta, encoded_tensor, nthreads_);
      if (code != Code::OK) {
        throw std::runtime_error("bn_direct encodeVector [" +
                                 CodeMessage(code) + "]");
      }
    }

    std::vector<seal::Ciphertext> encrypted_tensor;
    recv_encrypted_vector(io_, *context_, encrypted_tensor);

    std::vector<seal::Ciphertext> out_ct;
    code = bn_impl_.bn_direct(encrypted_tensor, encoded_tensor, scale_vector,
                              meta, out_ct, out_tensor, nthreads_);
    if (code != Code::OK) {
      throw std::runtime_error("bn_direct failed [" + CodeMessage(code) + "]");
    }
    send_encrypted_vector(io_, out_ct);
  }
}

}  // namespace gemini

void recv_encrypted_vector(sci::NetIO *io, const seal::SEALContext &context,
                           std::vector<seal::Ciphertext> &ct_vec,
                           bool is_truncated) {
  uint32_t ncts{0};
  io->recv_data(&ncts, sizeof(uint32_t));
  if (ncts > 0) {
    ct_vec.resize(ncts);
    for (size_t i = 0; i < ncts; ++i) {
      recv_ciphertext(io, context, ct_vec[i], is_truncated);
    }
  }
}

void recv_ciphertext(sci::NetIO *io, const seal::SEALContext &context,
                     seal::Ciphertext &ct, bool is_truncated) {
  std::stringstream is;
  uint64_t ct_size;
  io->recv_data(&ct_size, sizeof(uint64_t));
  char *c_enc_result = new char[ct_size];
  io->recv_data(c_enc_result, ct_size);
  is.write(c_enc_result, ct_size);
  if (is_truncated) {
    ct.unsafe_load(context, is);
  } else {
    ct.load(context, is);
  }
  delete[] c_enc_result;
}
