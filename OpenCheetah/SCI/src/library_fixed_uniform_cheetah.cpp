// Author: Wen-jie Lu
// Adapter for the SCI's implementation using Cheetah's linear protocols.
#if USE_CHEETAH

#include <gemini/cheetah/tensor.h>

#include "cheetah/cheetah-api.h"
#include "defines_uniform.h"
#include "globals.h"

// #define VERIFY_LAYERWISE
#define LOG _LAYERWISE
// #undef VERIFY_LAYERWISE // undefine this to turn OFF the verifcation
// #undef LOG_LAYERWISE // undefine this to turn OFF the log

#ifndef SCI_OT
extern int64_t getSignedVal(uint64_t x);
extern uint64_t getRingElt(int64_t x);
#else
extern uint64_t prime_mod;
extern uint64_t moduloMask;
extern uint64_t moduloMidPt;

static inline int64_t getSignedVal(uint64_t x) {
  assert(x < prime_mod);
  int64_t sx = x;
  if (x >= moduloMidPt)
    sx = x - prime_mod;
  return sx;
}

static inline uint64_t getRingElt(int64_t x) {
  return ((uint64_t)x) & moduloMask;
}
#endif

extern uint64_t SecretAdd(uint64_t x, uint64_t y);

#ifdef LOG_LAYERWISE
#include <vector>

typedef std::vector<uint64_t> uint64_1D;
typedef std::vector<std::vector<uint64_t>> uint64_2D;
typedef std::vector<std::vector<std::vector<uint64_t>>> uint64_3D;
typedef std::vector<std::vector<std::vector<std::vector<uint64_t>>>> uint64_4D;

extern void funcReconstruct2PCCons(signedIntType *y, const intType *x, int len);

// Helper functions for computing the ground truth
// See `cleartext_library_fixed_uniform.h`
extern void Conv2DWrapper_pt(uint64_t N, uint64_t H, uint64_t W, uint64_t CI,
                             uint64_t FH, uint64_t FW, uint64_t CO,
                             uint64_t zPadHLeft, uint64_t zPadHRight,
                             uint64_t zPadWLeft, uint64_t zPadWRight,
                             uint64_t strideH, uint64_t strideW,
                             uint64_4D &inputArr, uint64_4D &filterArr,
                             uint64_4D &outArr);

extern void MatMul2DEigen_pt(int64_t i, int64_t j, int64_t k, uint64_2D &A,
                             uint64_2D &B, uint64_2D &C, int64_t consSF);

extern void ElemWiseActModelVectorMult_pt(uint64_t s1, uint64_1D &arr1,
                                          uint64_1D &arr2, uint64_1D &outArr);
#endif


// ===== Beaver FC: self-contained variables and helpers =====
#include <fstream>
#include <map>
#include <string>
#include <deque>
#include <memory>

bool kUseBeaverFC = false;
bool kUseBeaverBN = false;
bool kUseBeaverConv = false;
bool kStrictPrecomputedBeaver = false;
uint64_t MatMulOfflineTimeInMilliSec = 0;
uint64_t MatMulOnlineTimeInMilliSec = 0;
uint64_t MatMulOfflineCommSent = 0;
uint64_t MatMulOnlineCommSent = 0;
uint64_t BNOfflineTimeInMilliSec = 0;
uint64_t BNOnlineTimeInMilliSec = 0;
uint64_t BNOfflineCommSent = 0;
uint64_t BNOnlineCommSent = 0;
uint64_t ConvOfflineTimeInMilliSec = 0;
uint64_t ConvOnlineTimeInMilliSec = 0;
uint64_t ConvOfflineCommSent = 0;
uint64_t ConvOnlineCommSent = 0;

struct RawFCTriple {
  std::vector<uint64_t> mask_A;
  std::vector<uint64_t> mask_B;
  std::vector<uint64_t> share_C;
  int out_dim;
  int in_dim;
  uint64_t mod;
};

// Raw BN triple data - avoids keeping Tensor/Eigen objects alive
struct RawBNTriple {
  std::vector<uint64_t> mask_A;
  std::vector<uint64_t> mask_B;
  std::vector<uint64_t> share_C;
  int size;
  uint64_t mod;
};

struct RawConvTriple {
  std::vector<uint64_t> mask_A;
  std::vector<uint64_t> mask_B;
  std::vector<uint64_t> share_C;
  int ci;
  int h;
  int w;
  int fh;
  int fw;
  int co;
  int stride;
  int padding;
  uint64_t mod;
};

static std::map<std::string, std::vector<RawFCTriple>> g_fc_triples;
static std::vector<RawBNTriple> g_bn_triples;
static std::vector<RawConvTriple> g_conv_triples;
static size_t g_bn_online_idx = 0;
static size_t g_conv_online_idx = 0;

static std::string MakeFCKey(int32_t d0, int32_t d1, int32_t d2,
                             bool is_A_weight_matrix) {
  return std::to_string(d0) + "_" + std::to_string(d1) + "_" + std::to_string(d2) + "_" + std::to_string(is_A_weight_matrix);
}

template <typename T>
static void WritePod(std::ostream &os, const T &value) {
  os.write(reinterpret_cast<const char *>(&value), sizeof(T));
}

template <typename T>
static void ReadPod(std::istream &is, T &value) {
  is.read(reinterpret_cast<char *>(&value), sizeof(T));
}

static void WriteUint64Vector(std::ostream &os,
                              const std::vector<uint64_t> &vec) {
  uint64_t size = vec.size();
  WritePod(os, size);
  if (!vec.empty()) {
    os.write(reinterpret_cast<const char *>(vec.data()),
             sizeof(uint64_t) * vec.size());
  }
}

static void ReadUint64Vector(std::istream &is, std::vector<uint64_t> &vec) {
  uint64_t size = 0;
  ReadPod(is, size);
  vec.resize(size);
  if (!vec.empty()) {
    is.read(reinterpret_cast<char *>(vec.data()), sizeof(uint64_t) * vec.size());
  }
}

static std::string BeaverCachePath(const std::string &prefix) {
  return prefix + ".party" + std::to_string(cheetah_linear->party()) + ".bin";
}

void ResetBeaverFCState() { g_fc_triples.clear(); }

void ResetBeaverBNState() {
  g_bn_triples.clear();
  g_bn_online_idx = 0;
}

void ResetBeaverConvState() {
  g_conv_triples.clear();
  g_conv_online_idx = 0;
}

void ResetAllBeaverState() {
  ResetBeaverFCState();
  ResetBeaverBNState();
  ResetBeaverConvState();
}

void SaveBeaverState(const std::string &prefix) {
  const std::string path = BeaverCachePath(prefix);
  std::ofstream os(path, std::ios::binary | std::ios::trunc);
  if (!os) {
    throw std::runtime_error("SaveBeaverState: cannot open " + path);
  }

  const uint64_t magic = 0x4f43484545544148ULL;
  const uint32_t version = 1;
  WritePod(os, magic);
  WritePod(os, version);

  uint64_t n_fc_keys = g_fc_triples.size();
  WritePod(os, n_fc_keys);
  for (const auto &entry : g_fc_triples) {
    uint64_t key_size = entry.first.size();
    WritePod(os, key_size);
    os.write(entry.first.data(), key_size);
    uint64_t n_triples = entry.second.size();
    WritePod(os, n_triples);
    for (const auto &triple : entry.second) {
      WritePod(os, triple.out_dim);
      WritePod(os, triple.in_dim);
      WritePod(os, triple.mod);
      WriteUint64Vector(os, triple.mask_A);
      WriteUint64Vector(os, triple.mask_B);
      WriteUint64Vector(os, triple.share_C);
    }
  }

  uint64_t n_bn_triples = g_bn_triples.size();
  WritePod(os, n_bn_triples);
  WritePod(os, static_cast<uint64_t>(0));
  for (const auto &triple : g_bn_triples) {
    WritePod(os, triple.size);
    WritePod(os, triple.mod);
    WriteUint64Vector(os, triple.mask_A);
    WriteUint64Vector(os, triple.mask_B);
    WriteUint64Vector(os, triple.share_C);
  }

  uint64_t n_conv_triples = g_conv_triples.size();
  WritePod(os, n_conv_triples);
  WritePod(os, static_cast<uint64_t>(0));
  for (const auto &triple : g_conv_triples) {
    WritePod(os, triple.ci);
    WritePod(os, triple.h);
    WritePod(os, triple.w);
    WritePod(os, triple.fh);
    WritePod(os, triple.fw);
    WritePod(os, triple.co);
    WritePod(os, triple.stride);
    WritePod(os, triple.padding);
    WritePod(os, triple.mod);
    WriteUint64Vector(os, triple.mask_A);
    WriteUint64Vector(os, triple.mask_B);
    WriteUint64Vector(os, triple.share_C);
  }
}

void LoadBeaverState(const std::string &prefix) {
  ResetAllBeaverState();
  const std::string path = BeaverCachePath(prefix);
  std::ifstream is(path, std::ios::binary);
  if (!is) {
    throw std::runtime_error("LoadBeaverState: cannot open " + path);
  }

  uint64_t magic = 0;
  uint32_t version = 0;
  ReadPod(is, magic);
  ReadPod(is, version);
  if (magic != 0x4f43484545544148ULL || version != 1) {
    throw std::runtime_error("LoadBeaverState: invalid cache file " + path);
  }

  uint64_t n_fc_keys = 0;
  ReadPod(is, n_fc_keys);
  for (uint64_t i = 0; i < n_fc_keys; ++i) {
    uint64_t key_size = 0;
    ReadPod(is, key_size);
    std::string key(key_size, '\0');
    if (key_size != 0) {
      is.read(&key[0], key_size);
    }
    uint64_t n_triples = 0;
    ReadPod(is, n_triples);
    auto &triples = g_fc_triples[key];
    triples.resize(n_triples);
    for (uint64_t j = 0; j < n_triples; ++j) {
      ReadPod(is, triples[j].out_dim);
      ReadPod(is, triples[j].in_dim);
      ReadPod(is, triples[j].mod);
      ReadUint64Vector(is, triples[j].mask_A);
      ReadUint64Vector(is, triples[j].mask_B);
      ReadUint64Vector(is, triples[j].share_C);
    }
  }

  uint64_t n_bn_triples = 0;
  uint64_t bn_online_idx = 0;
  ReadPod(is, n_bn_triples);
  ReadPod(is, bn_online_idx);
  g_bn_triples.resize(n_bn_triples);
  g_bn_online_idx = static_cast<size_t>(bn_online_idx);
  for (uint64_t i = 0; i < n_bn_triples; ++i) {
    ReadPod(is, g_bn_triples[i].size);
    ReadPod(is, g_bn_triples[i].mod);
    ReadUint64Vector(is, g_bn_triples[i].mask_A);
    ReadUint64Vector(is, g_bn_triples[i].mask_B);
    ReadUint64Vector(is, g_bn_triples[i].share_C);
  }

  uint64_t n_conv_triples = 0;
  uint64_t conv_online_idx = 0;
  ReadPod(is, n_conv_triples);
  ReadPod(is, conv_online_idx);
  g_conv_triples.resize(n_conv_triples);
  g_conv_online_idx = static_cast<size_t>(conv_online_idx);
  for (uint64_t i = 0; i < n_conv_triples; ++i) {
    ReadPod(is, g_conv_triples[i].ci);
    ReadPod(is, g_conv_triples[i].h);
    ReadPod(is, g_conv_triples[i].w);
    ReadPod(is, g_conv_triples[i].fh);
    ReadPod(is, g_conv_triples[i].fw);
    ReadPod(is, g_conv_triples[i].co);
    ReadPod(is, g_conv_triples[i].stride);
    ReadPod(is, g_conv_triples[i].padding);
    ReadPod(is, g_conv_triples[i].mod);
    ReadUint64Vector(is, g_conv_triples[i].mask_A);
    ReadUint64Vector(is, g_conv_triples[i].mask_B);
    ReadUint64Vector(is, g_conv_triples[i].share_C);
  }
}

void MatMul2D_Offline(int32_t d0, int32_t d1, int32_t d2, bool is_A_weight_matrix) {
  auto _t0 = std::chrono::high_resolution_clock::now();
  auto _io0 = cheetah_linear->io_counter();
  using namespace gemini;
  CheetahLinear::FCMeta meta;
  TensorShape mat_A_shape({d0, d1}), mat_B_shape({d1, d2});
  TensorShape input_shape = is_A_weight_matrix ? mat_B_shape : mat_A_shape;
  TensorShape weight_shape = is_A_weight_matrix ? mat_A_shape : mat_B_shape;
  meta.input_shape = TensorShape({input_shape.dim_size(1)});
  meta.weight_shape = TensorShape({weight_shape.dim_size(1), weight_shape.dim_size(0)});
  meta.is_shared_input = false;
  std::string key = MakeFCKey(d0, d1, d2, is_A_weight_matrix);
  auto &triples = g_fc_triples[key];
  triples.resize(input_shape.rows());
  for (long r = 0; r < input_shape.rows(); ++r) {
    gemini::BeaverTriple triple;
    cheetah_linear->fc_offline(meta, triple);
    auto &raw = triples[r];
    raw.out_dim = triple.out_dim;
    raw.in_dim = triple.in_dim;
    raw.mod = triple.mod;
    if (triple.mask_A.NumElements() != 0) {
      raw.mask_A.assign(triple.mask_A.data(),
                        triple.mask_A.data() + triple.mask_A.NumElements());
    }
    if (triple.mask_B.NumElements() != 0) {
      raw.mask_B.assign(triple.mask_B.data(),
                        triple.mask_B.data() + triple.mask_B.NumElements());
    }
    if (triple.share_C.NumElements() != 0) {
      raw.share_C.assign(triple.share_C.data(),
                         triple.share_C.data() + triple.share_C.NumElements());
    }
  }
  auto _t1 = std::chrono::high_resolution_clock::now();
  auto _ms = std::chrono::duration<double, std::milli>(_t1 - _t0).count();
  MatMulOfflineTimeInMilliSec += (uint64_t)_ms;
  MatMulOfflineCommSent += (cheetah_linear->io_counter() - _io0);
  std::cout << "Time in sec for FC offline = " << (_ms / 1000.0) << std::endl;
}

void MatMul2D_Online(int32_t d0, int32_t d1, int32_t d2, const intType *mat_A, const intType *mat_B, intType *mat_C, bool is_A_weight_matrix) {
  auto _t0 = std::chrono::high_resolution_clock::now();
  auto _io0 = cheetah_linear->io_counter();
  using namespace gemini;
  CheetahLinear::FCMeta meta;
  TensorShape mat_A_shape({d0, d1}), mat_B_shape({d1, d2});
  TensorShape input_shape = is_A_weight_matrix ? mat_B_shape : mat_A_shape;
  TensorShape weight_shape = is_A_weight_matrix ? mat_A_shape : mat_B_shape;
  meta.input_shape = TensorShape({input_shape.dim_size(1)});
  meta.weight_shape = TensorShape({weight_shape.dim_size(1), weight_shape.dim_size(0)});
  meta.is_shared_input = kIsSharedInput;
  auto weight_mat = is_A_weight_matrix ? mat_A : mat_B;
  auto input_mat = is_A_weight_matrix ? mat_B : mat_A;
  std::string key = MakeFCKey(d0, d1, d2, is_A_weight_matrix);
  auto it = g_fc_triples.find(key);
  if (it == g_fc_triples.end() ||
      it->second.size() < static_cast<size_t>(input_shape.rows())) {
    throw std::runtime_error(
        "MatMul2D_Online: missing precomputed FC Beaver triples for key " +
        key);
  }
  auto &triples = it->second;
  Tensor<intType> weight_matrix;
  if (cheetah_linear->party() == SERVER) {
    weight_matrix.Reshape(meta.weight_shape);
    const size_t nrows = weight_shape.dim_size(0), ncols = weight_shape.dim_size(1);
    for (long r = 0; r < (long)nrows; ++r)
      for (long c = 0; c < (long)ncols; ++c)
        Arr2DIdxRowM(weight_matrix.data(), ncols, nrows, c, r) = getRingElt(Arr2DIdxRowM(weight_mat, nrows, ncols, r, c));
  }
  for (long r = 0; r < input_shape.rows(); ++r) {
    const intType *input_row = input_mat + r * input_shape.cols();
    Tensor<intType> input_or_weight, alice_input_share;
    if (cheetah_linear->party() == CLIENT) {
      input_or_weight.Reshape(meta.input_shape);
      if (meta.is_shared_input) std::copy_n(input_row, meta.input_shape.num_elements(), input_or_weight.data());
      else std::transform(input_row, input_row + meta.input_shape.num_elements(), input_or_weight.data(), [](uint64_t v) { return getRingElt(v); });
    } else {
      input_or_weight = weight_matrix;
      if (meta.is_shared_input) alice_input_share = Tensor<intType>::Wrap(const_cast<intType*>(input_row), meta.input_shape);
    }
    gemini::BeaverTriple triple;
    const RawFCTriple &raw = triples[r];
    triple.out_dim = raw.out_dim;
    triple.in_dim = raw.in_dim;
    triple.mod = raw.mod;
    if (!raw.mask_A.empty()) {
      triple.mask_A.Reshape(
          gemini::TensorShape({static_cast<long>(raw.mask_A.size())}));
      std::copy_n(raw.mask_A.data(), raw.mask_A.size(), triple.mask_A.data());
    }
    if (!raw.mask_B.empty()) {
      triple.mask_B.Reshape(gemini::TensorShape({raw.out_dim, raw.in_dim}));
      std::copy_n(raw.mask_B.data(), raw.mask_B.size(), triple.mask_B.data());
    }
    if (!raw.share_C.empty()) {
      triple.share_C.Reshape(gemini::TensorShape({raw.out_dim}));
      std::copy_n(raw.share_C.data(), raw.share_C.size(), triple.share_C.data());
    }

    Tensor<uint64_t> out_vec;
    cheetah_linear->fc_online(input_or_weight, alice_input_share, triple, meta,
                              out_vec);
    std::copy_n(out_vec.data(), out_vec.shape().num_elements(),
                mat_C + r * out_vec.shape().num_elements());
  }
  if (cheetah_linear->party() == SERVER) cheetah_linear->safe_erase(weight_matrix.data(), meta.weight_shape.num_elements());
  g_fc_triples.erase(key);
  auto _t1 = std::chrono::high_resolution_clock::now();
  auto _ms = std::chrono::duration<double, std::milli>(_t1 - _t0).count();
  MatMulOnlineTimeInMilliSec += (uint64_t)_ms;
  MatMulOnlineCommSent += (cheetah_linear->io_counter() - _io0);
  std::cout << "Time in sec for FC online = " << (_ms / 1000.0) << std::endl;
}

// ===== Beaver BN Offline (pre-computation) =====
void ElemWise_Offline(int32_t size) {
  auto _t0 = std::chrono::high_resolution_clock::now();
  auto _io0 = cheetah_linear->io_counter();

  gemini::CheetahLinear::BNMeta meta;
  meta.target_base_mod = prime_mod;
  meta.is_shared_input = false;
  meta.vec_shape = gemini::TensorShape({size});

  gemini::BeaverTripleBN triple;
  cheetah_linear->bn_offline(meta, triple);

  // Copy only the tensors owned by this party. In BN offline, BOB owns
  // A/C and ALICE owns B/C, so one of mask_A/mask_B is intentionally empty.
  RawBNTriple raw;
  raw.size = triple.size;
  raw.mod = triple.mod;
  if (triple.mask_A.NumElements() != 0) {
    raw.mask_A.assign(triple.mask_A.data(), triple.mask_A.data() + triple.size);
  }
  if (triple.mask_B.NumElements() != 0) {
    raw.mask_B.assign(triple.mask_B.data(), triple.mask_B.data() + triple.size);
  }
  if (triple.share_C.NumElements() != 0) {
    raw.share_C.assign(triple.share_C.data(), triple.share_C.data() + triple.size);
  }
  g_bn_triples.push_back(std::move(raw));
  // triple's Tensors are destroyed here, freeing Eigen memory

  auto _t1 = std::chrono::high_resolution_clock::now();
  auto _ms = std::chrono::duration<double, std::milli>(_t1 - _t0).count();
  BNOfflineTimeInMilliSec += (uint64_t)_ms;
  BNOfflineCommSent += (cheetah_linear->io_counter() - _io0);
}

// ===== Beaver BN Online (uses pre-computed Triple) =====
void ElemWise_Online(int32_t size, intType *inArr,
                     intType *multArrVec, intType *outputArr) {
  auto _t0 = std::chrono::high_resolution_clock::now();
  auto _io0 = cheetah_linear->io_counter();

  if (g_bn_online_idx < g_bn_triples.size() &&
      g_bn_triples[g_bn_online_idx].size != size) {
    if (kStrictPrecomputedBeaver) {
      throw std::runtime_error(
          "ElemWise_Online: BN Beaver triple size mismatch at index " +
          std::to_string(g_bn_online_idx));
    }
    g_bn_triples.erase(g_bn_triples.begin() + g_bn_online_idx,
                       g_bn_triples.end());
  }
  if (g_bn_online_idx >= g_bn_triples.size()) {
    if (kStrictPrecomputedBeaver) {
      throw std::runtime_error(
          "ElemWise_Online: missing precomputed BN Beaver triple for size " +
          std::to_string(size));
    }
    ElemWise_Offline(size);
  }
  if (g_bn_online_idx >= g_bn_triples.size()) {
    throw std::runtime_error("ElemWise_Online: failed to prepare BN Beaver Triple");
  }
  const RawBNTriple &raw = g_bn_triples[g_bn_online_idx];
  g_bn_online_idx++;

  // Reconstruct BeaverTripleBN from raw data (temporary, stack-allocated)
  gemini::BeaverTripleBN triple;
  triple.size = raw.size;
  triple.mod = raw.mod;
  if (!raw.mask_A.empty()) {
    triple.mask_A.Reshape(gemini::TensorShape({raw.size}));
    std::copy_n(raw.mask_A.data(), raw.size, triple.mask_A.data());
  }
  if (!raw.mask_B.empty()) {
    triple.mask_B.Reshape(gemini::TensorShape({raw.size}));
    std::copy_n(raw.mask_B.data(), raw.size, triple.mask_B.data());
  }
  if (!raw.share_C.empty()) {
    triple.share_C.Reshape(gemini::TensorShape({raw.size}));
    std::copy_n(raw.share_C.data(), raw.size, triple.share_C.data());
  }

  gemini::CheetahLinear::BNMeta meta;
  meta.target_base_mod = prime_mod;
  meta.is_shared_input = kIsSharedInput;
  meta.vec_shape = gemini::TensorShape({size});

  gemini::Tensor<intType> input_or_scale;
  gemini::Tensor<intType> alice_input_share;

  if (cheetah_linear->party() == CLIENT) {
    input_or_scale.Reshape(meta.vec_shape);
    if (meta.is_shared_input) {
      std::copy_n(inArr, size, input_or_scale.data());
    } else {
      std::transform(inArr, inArr + size, input_or_scale.data(), getRingElt);
    }
  } else {
    input_or_scale.Reshape(meta.vec_shape);
    std::transform(multArrVec, multArrVec + size, input_or_scale.data(), getRingElt);
    if (meta.is_shared_input) {
      alice_input_share.Reshape(meta.vec_shape);
      std::copy_n(inArr, size, alice_input_share.data());
    }
  }

  gemini::Tensor<intType> out_vec;
  cheetah_linear->bn_online(input_or_scale, alice_input_share, triple, meta, out_vec);
  std::copy_n(out_vec.data(), out_vec.shape().num_elements(), outputArr);

  auto _t1 = std::chrono::high_resolution_clock::now();
  auto _ms = std::chrono::duration<double, std::milli>(_t1 - _t0).count();
  BNOnlineTimeInMilliSec += (uint64_t)_ms;
  BNOnlineCommSent += (cheetah_linear->io_counter() - _io0);
}

void Conv2D_Offline(int32_t H, int32_t W, int32_t CI, int32_t FH, int32_t FW,
                    int32_t CO, int32_t zPadHLeft, int32_t zPadHRight,
                    int32_t zPadWLeft, int32_t zPadWRight, int32_t strideH,
                    int32_t strideW) {
  auto _t0 = std::chrono::high_resolution_clock::now();
  auto _io0 = cheetah_linear->io_counter();

  if (zPadWLeft < zPadWRight) std::swap(zPadWLeft, zPadWRight);
  if (zPadHLeft < zPadHRight) std::swap(zPadHLeft, zPadHRight);

  gemini::CheetahLinear::ConvMeta meta;
  meta.ishape = gemini::TensorShape({CI, H, W});
  meta.fshape = gemini::TensorShape({CI, FH, FW});
  meta.n_filters = CO;
  const int npads = zPadHLeft + zPadHRight + zPadWLeft + zPadWRight;
  meta.padding = npads == 0 ? gemini::Padding::VALID : gemini::Padding::SAME;
  meta.stride = strideH;
  meta.is_shared_input = false;

  gemini::BeaverTripleConv triple;
  cheetah_linear->conv2d_offline(meta, triple);

  RawConvTriple raw;
  raw.ci = CI;
  raw.h = H;
  raw.w = W;
  raw.fh = FH;
  raw.fw = FW;
  raw.co = CO;
  raw.stride = strideH;
  raw.padding = static_cast<int>(meta.padding);
  raw.mod = triple.mod;
  if (triple.mask_A.NumElements() != 0) {
    raw.mask_A.assign(triple.mask_A.data(),
                      triple.mask_A.data() + triple.mask_A.NumElements());
  }
  for (const auto &f : triple.mask_B) {
    raw.mask_B.insert(raw.mask_B.end(), f.data(), f.data() + f.NumElements());
  }
  if (triple.share_C.NumElements() != 0) {
    raw.share_C.assign(triple.share_C.data(),
                       triple.share_C.data() + triple.share_C.NumElements());
  }
  g_conv_triples.push_back(std::move(raw));

  auto _t1 = std::chrono::high_resolution_clock::now();
  auto _ms = std::chrono::duration<double, std::milli>(_t1 - _t0).count();
  ConvOfflineTimeInMilliSec += (uint64_t)_ms;
  ConvOfflineCommSent += (cheetah_linear->io_counter() - _io0);
}

void Conv2D_Online(int32_t H, int32_t W, int32_t CI, int32_t FH, int32_t FW,
                   int32_t CO, int32_t zPadHLeft, int32_t zPadHRight,
                   int32_t zPadWLeft, int32_t zPadWRight, int32_t strideH,
                   int32_t strideW, intType *inputArr, intType *filterArr,
                   intType *outArr) {
  auto _t0 = std::chrono::high_resolution_clock::now();
  auto _io0 = cheetah_linear->io_counter();
  static int conv_online_ctr = 1;
  const int cur_conv_idx = conv_online_ctr++;

  if (zPadWLeft < zPadWRight) std::swap(zPadWLeft, zPadWRight);
  if (zPadHLeft < zPadHRight) std::swap(zPadHLeft, zPadHRight);

  gemini::CheetahLinear::ConvMeta meta;
  meta.ishape = gemini::TensorShape({CI, H, W});
  meta.fshape = gemini::TensorShape({CI, FH, FW});
  meta.n_filters = CO;
  const int npads = zPadHLeft + zPadHRight + zPadWLeft + zPadWRight;
  meta.padding = npads == 0 ? gemini::Padding::VALID : gemini::Padding::SAME;
  meta.stride = strideH;
  meta.is_shared_input = kIsSharedInput;

  std::cerr << "BeaverConv Online #" << cur_conv_idx << " start"
            << " H=" << H << " W=" << W << " CI=" << CI << " FH=" << FH
            << " FW=" << FW << " CO=" << CO << " S=" << strideH
            << std::endl;

  if (g_conv_online_idx >= g_conv_triples.size()) {
    if (kStrictPrecomputedBeaver) {
      throw std::runtime_error("Conv2D_Online: missing precomputed Conv Beaver triple");
    }
    Conv2D_Offline(H, W, CI, FH, FW, CO, zPadHLeft, zPadHRight, zPadWLeft,
                   zPadWRight, strideH, strideW);
  }
  const RawConvTriple &raw = g_conv_triples[g_conv_online_idx];
  if (raw.ci != CI || raw.h != H || raw.w != W || raw.fh != FH ||
      raw.fw != FW || raw.co != CO || raw.stride != strideH ||
      raw.padding != static_cast<int>(meta.padding)) {
    throw std::runtime_error("Conv2D_Online: Conv Beaver triple metadata mismatch");
  }
  g_conv_online_idx++;

  gemini::BeaverTripleConv triple;
  triple.meta = meta;
  triple.mod = raw.mod;
  if (!raw.mask_A.empty()) {
    triple.mask_A.Reshape(meta.ishape);
    std::copy_n(raw.mask_A.data(), raw.mask_A.size(), triple.mask_A.data());
  }
  const size_t filter_elems = static_cast<size_t>(CI) * FH * FW;
  if (!raw.mask_B.empty()) {
    triple.mask_B.resize(CO);
    for (int p = 0; p < CO; ++p) {
      triple.mask_B[p].Reshape(meta.fshape);
      std::copy_n(raw.mask_B.data() + p * filter_elems, filter_elems,
                  triple.mask_B[p].data());
    }
  }
  const int newH = (((H + (zPadHLeft + zPadHRight) - FH) / strideH) + 1);
  const int newW = (((W + (zPadWLeft + zPadWRight) - FW) / strideW) + 1);
  triple.share_C.Reshape(gemini::TensorShape({CO, newH, newW}));
  std::copy_n(raw.share_C.data(), raw.share_C.size(), triple.share_C.data());

  std::vector<gemini::Tensor<intType>> filters(CO);
  for (auto &f : filters) {
    f.Reshape(meta.fshape);
  }
  for (int i = 0; i < FH; i++) {
    for (int j = 0; j < FW; j++) {
      for (int k = 0; k < CI; k++) {
        for (int p = 0; p < CO; p++) {
          filters.at(p)(k, i, j) =
              getRingElt(Arr4DIdxRowM(filterArr, FH, FW, CI, CO, i, j, k, p));
        }
      }
    }
  }

  gemini::Tensor<intType> image(meta.ishape);
  for (int j = 0; j < H; j++) {
    for (int k = 0; k < W; k++) {
      for (int p = 0; p < CI; p++) {
        image(p, j, k) = getRingElt(Arr3DIdxRowM(inputArr, H, W, CI, j, k, p));
      }
    }
  }

  gemini::Tensor<intType> alice_input_share;
  if (cheetah_linear->party() == SERVER && meta.is_shared_input) {
    alice_input_share = image;
  }
  gemini::Tensor<intType> out_tensor;
  cheetah_linear->conv2d_online(image, alice_input_share, filters, triple, meta,
                                out_tensor);

  for (int j = 0; j < newH; j++) {
    for (int k = 0; k < newW; k++) {
      for (int p = 0; p < CO; p++) {
        Arr3DIdxRowM(outArr, newH, newW, CO, j, k, p) = out_tensor(p, j, k);
      }
    }
  }

  auto _t1 = std::chrono::high_resolution_clock::now();
  auto _ms = std::chrono::duration<double, std::milli>(_t1 - _t0).count();
  ConvOnlineTimeInMilliSec += (uint64_t)_ms;
  ConvOnlineCommSent += (cheetah_linear->io_counter() - _io0);
  std::cerr << "BeaverConv Online #" << cur_conv_idx << " done in "
            << (_ms / 1000.0) << " sec" << std::endl;
}

// ===== Original MatMul2D (unchanged) =====
void MatMul2D(int32_t d0, int32_t d1, int32_t d2, const intType *mat_A,
              const intType *mat_B, intType *mat_C, bool is_A_weight_matrix) {
#ifdef LOG_LAYERWISE
  INIT_ALL_IO_DATA_SENT;
  INIT_TIMER;
#endif

  using namespace gemini;
  CheetahLinear::FCMeta meta;

  TensorShape mat_A_shape({d0, d1});
  TensorShape mat_B_shape({d1, d2});

  TensorShape input_shape = is_A_weight_matrix ? mat_B_shape : mat_A_shape;
  TensorShape weight_shape = is_A_weight_matrix ? mat_A_shape : mat_B_shape;
  meta.input_shape = TensorShape({input_shape.dim_size(1)});
  // Transpose
  meta.weight_shape =
      TensorShape({weight_shape.dim_size(1), weight_shape.dim_size(0)});
  meta.is_shared_input = kIsSharedInput;

  auto weight_mat = is_A_weight_matrix ? mat_A : mat_B;
  auto input_mat = is_A_weight_matrix ? mat_B : mat_A;

  Tensor<intType> weight_matrix;
  if (cheetah_linear->party() == SERVER) {
    // Transpose the weight matrix and convert the uint64_t to ring element
    weight_matrix.Reshape(meta.weight_shape);
    const size_t nrows = weight_shape.dim_size(0);
    const size_t ncols = weight_shape.dim_size(1);
    for (long r = 0; r < nrows; ++r) {
      for (long c = 0; c < ncols; ++c) {
        Arr2DIdxRowM(weight_matrix.data(), ncols, nrows, c, r) =
            getRingElt(Arr2DIdxRowM(weight_mat, nrows, ncols, r, c));
      }
    }
  }

  for (long r = 0; r < input_shape.rows(); ++r) {
    // row-major
    const intType *input_row = input_mat + r * input_shape.cols();

    Tensor<intType> input_vector;
    if (meta.is_shared_input) {
      input_vector = Tensor<intType>::Wrap(const_cast<intType *>(input_row),
                                           meta.input_shape);
    } else {
      input_vector.Reshape(meta.input_shape);
      std::transform(input_row, input_row + meta.input_shape.num_elements(),
                     input_vector.data(),
                     [](uint64_t v) { return getRingElt(v); });
    }

    Tensor<uint64_t> out_vec;
    cheetah_linear->fc(input_vector, weight_matrix, meta, out_vec);
    std::copy_n(out_vec.data(), out_vec.shape().num_elements(),
                mat_C + r * input_shape.cols());
  }

  if (cheetah_linear->party() == SERVER) {
    cheetah_linear->safe_erase(weight_matrix.data(),
                               meta.weight_shape.num_elements());
  }
#ifdef LOG_LAYERWISE
  auto temp = TIMER_TILL_NOW;
  MatMulTimeInMilliSec += temp;
  std::cout << "Time in sec for current matmul = " << (temp / 1000.0)
            << std::endl;
  uint64_t curComm;
  FIND_ALL_IO_TILL_NOW(curComm);
  MatMulCommSent += curComm;
#endif

#ifdef VERIFY_LAYERWISE
  int s1 = d0;
  int s2 = d1;
  int s3 = d2;
  auto A = mat_A;
  auto B = mat_B;
  auto C = mat_C;
#ifdef SCI_HE
  for (int i = 0; i < s1; i++) {
    for (int j = 0; j < s3; j++) {
      assert(Arr2DIdxRowM(C, s1, s3, i, j) < prime_mod);
    }
  }
#endif
  if (party == SERVER) {
    funcReconstruct2PCCons(nullptr, A, s1 * s2);
    funcReconstruct2PCCons(nullptr, B, s2 * s3);
    funcReconstruct2PCCons(nullptr, C, s1 * s3);
  } else {
    signedIntType *VA = new signedIntType[s1 * s2];
    funcReconstruct2PCCons(VA, A, s1 * s2);
    signedIntType *VB = new signedIntType[s2 * s3];
    funcReconstruct2PCCons(VB, B, s2 * s3);
    signedIntType *VC = new signedIntType[s1 * s3];
    funcReconstruct2PCCons(VC, C, s1 * s3);

    std::vector<std::vector<uint64_t>> VAvec;
    std::vector<std::vector<uint64_t>> VBvec;
    std::vector<std::vector<uint64_t>> VCvec;
    VAvec.resize(s1, std::vector<uint64_t>(s2, 0));
    VBvec.resize(s2, std::vector<uint64_t>(s3, 0));
    VCvec.resize(s1, std::vector<uint64_t>(s3, 0));

    for (int i = 0; i < s1; i++) {
      for (int j = 0; j < s2; j++) {
        VAvec[i][j] = getRingElt(Arr2DIdxRowM(VA, s1, s2, i, j));
      }
    }
    for (int i = 0; i < s2; i++) {
      for (int j = 0; j < s3; j++) {
        VBvec[i][j] = getRingElt(Arr2DIdxRowM(VB, s2, s3, i, j));
      }
    }

    MatMul2DEigen_pt(s1, s2, s3, VAvec, VBvec, VCvec, 0);

    bool pass = true;
    for (int i = 0; i < s1; i++) {
      for (int j = 0; j < s3; j++) {
        int64_t gnd = getSignedVal(VCvec[i][j]);
        int64_t cmp = Arr2DIdxRowM(VC, s1, s3, i, j);
        if (gnd != cmp) {
          if (pass) {
            std::cout << gnd << " => " << cmp << "\n";
          }
          if (pass && std::abs(gnd - cmp) > 1) {
            pass = false;
          }
        }
      }
    }
    if (pass == true)
      std::cout << GREEN << "MatMul Output Matches" << RESET << std::endl;
    else
      std::cout << RED << "MatMul Output Mismatch" << RESET << std::endl;

    delete[] VA;
    delete[] VB;
    delete[] VC;
  }
#endif
}

void Conv2DWrapper(signedIntType N, signedIntType H, signedIntType W,
                   signedIntType CI, signedIntType FH, signedIntType FW,
                   signedIntType CO, signedIntType zPadHLeft,
                   signedIntType zPadHRight, signedIntType zPadWLeft,
                   signedIntType zPadWRight, signedIntType strideH,
                   signedIntType strideW, intType *inputArr, intType *filterArr,
                   intType *outArr) {
#ifdef LOG_LAYERWISE
  INIT_ALL_IO_DATA_SENT;
  INIT_TIMER;
#endif

  if (zPadWLeft < zPadWRight) {
    std::swap(zPadWLeft, zPadWRight);
  }
  if (zPadHLeft < zPadHRight) {
    std::swap(zPadHLeft, zPadHRight);
  }
  static int ctr = 1;
  signedIntType newH = (((H + (zPadHLeft + zPadHRight) - FH) / strideH) + 1);
  signedIntType newW = (((W + (zPadWLeft + zPadWRight) - FW) / strideW) + 1);

  gemini::CheetahLinear::ConvMeta meta;
  meta.ishape = gemini::TensorShape({CI, H, W});
  meta.fshape = gemini::TensorShape({CI, FH, FW});
  meta.n_filters = CO;

  std::vector<gemini::Tensor<intType>> filters(CO);
  for (auto &f : filters) {
    f.Reshape(meta.fshape);
  }

  for (int i = 0; i < FH; i++) {
    for (int j = 0; j < FW; j++) {
      for (int k = 0; k < CI; k++) {
        for (int p = 0; p < CO; p++) {
          filters.at(p)(k, i, j) =
              getRingElt(Arr4DIdxRowM(filterArr, FH, FW, CI, CO, i, j, k, p));
        }
      }
    }
  }

  const int npads = zPadHLeft + zPadHRight + zPadWLeft + zPadWRight;
  meta.padding = npads == 0 ? gemini::Padding::VALID : gemini::Padding::SAME;
  meta.stride = strideH;
  meta.is_shared_input = kIsSharedInput;

  const int conv_layer_idx = ctr++;
  printf("HomConv #%d called N=%ld, H=%ld, W=%ld, CI=%ld, FH=%ld, FW=%ld, "
         "CO=%ld, S=%ld, Padding %s (%d %d %d %d)\n",
         conv_layer_idx, N, meta.ishape.height(), meta.ishape.width(),
         meta.ishape.channels(), meta.fshape.height(), meta.fshape.width(),
         meta.n_filters, meta.stride,
         (meta.padding == gemini::Padding::VALID ? "VALID" : "SAME"), zPadHLeft,
         zPadHRight, zPadWLeft, zPadWRight);
  bool use_beaver_this_conv = kUseBeaverConv;
  if (use_beaver_this_conv) {
    if (const char *limit_env = std::getenv("OPENCHEETAH_BEAVER_CONV_LIMIT")) {
      const int limit = std::atoi(limit_env);
      if (limit >= 0 && conv_layer_idx > limit) {
        use_beaver_this_conv = false;
      }
    }
    if (const char *skip_env = std::getenv("OPENCHEETAH_BEAVER_CONV_SKIP")) {
      std::string skips(skip_env);
      std::string needle = "," + std::to_string(conv_layer_idx) + ",";
      if (("," + skips + ",").find(needle) != std::string::npos) {
        use_beaver_this_conv = false;
      }
    }
  }

#ifdef LOG_LAYERWISE
  const int64_t io_counter = cheetah_linear->io_counter();
#endif

  for (int i = 0; i < N; ++i) {
    intType *input_i = inputArr + static_cast<size_t>(i) * H * W * CI;
    intType *out_i = outArr + static_cast<size_t>(i) * newH * newW * CO;
    if (use_beaver_this_conv) {
      Conv2D_Online(H, W, CI, FH, FW, CO, zPadHLeft, zPadHRight, zPadWLeft,
                    zPadWRight, strideH, strideW, input_i, filterArr, out_i);
    } else {
      gemini::Tensor<intType> image(meta.ishape);
      for (int j = 0; j < H; j++) {
        for (int k = 0; k < W; k++) {
          for (int p = 0; p < CI; p++) {
            image(p, j, k) = getRingElt(
                Arr4DIdxRowM(inputArr, N, H, W, CI, i, j, k, p));
          }
        }
      }

      gemini::Tensor<intType> out_tensor;
      cheetah_linear->conv2d(image, filters, meta, out_tensor);

      for (int j = 0; j < newH; j++) {
        for (int k = 0; k < newW; k++) {
          for (int p = 0; p < CO; p++) {
            Arr4DIdxRowM(outArr, N, newH, newW, CO, i, j, k, p) =
                out_tensor(p, j, k);
          }
        }
      }
    }
  }

#ifdef LOG_LAYERWISE
  auto temp = TIMER_TILL_NOW;
  ConvTimeInMilliSec += temp;
  const int64_t nbytes_sent = cheetah_linear->io_counter() - io_counter;
  std::cout << "Time in sec for current conv = [" << (temp / 1000.0)
            << "] sent [" << (nbytes_sent / 1024. / 1024.) << "] MB"
            << std::endl;

  uint64_t curComm;
  FIND_ALL_IO_TILL_NOW(curComm);
  ConvCommSent += curComm;
#endif

#ifdef VERIFY_LAYERWISE
#ifdef SCI_HE
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < newH; j++) {
      for (int k = 0; k < newW; k++) {
        for (int p = 0; p < CO; p++) {
          assert(Arr4DIdxRowM(outArr, N, newH, newW, CO, i, j, k, p) <
                 prime_mod);
        }
      }
    }
  }
#endif // SCI_HE

  if (party == SERVER) {
    funcReconstruct2PCCons(nullptr, inputArr, N * H * W * CI);
    funcReconstruct2PCCons(nullptr, filterArr, FH * FW * CI * CO);
    funcReconstruct2PCCons(nullptr, outArr, N * newH * newW * CO);
  } else {
    signedIntType *VinputArr = new signedIntType[N * H * W * CI];
    funcReconstruct2PCCons(VinputArr, inputArr, N * H * W * CI);
    signedIntType *VfilterArr = new signedIntType[FH * FW * CI * CO];
    funcReconstruct2PCCons(VfilterArr, filterArr, FH * FW * CI * CO);
    signedIntType *VoutputArr = new signedIntType[N * newH * newW * CO];
    funcReconstruct2PCCons(VoutputArr, outArr, N * newH * newW * CO);

    std::vector<std::vector<std::vector<std::vector<uint64_t>>>> VinputVec;
    VinputVec.resize(N, std::vector<std::vector<std::vector<uint64_t>>>(
                            H, std::vector<std::vector<uint64_t>>(
                                   W, std::vector<uint64_t>(CI, 0))));

    std::vector<std::vector<std::vector<std::vector<uint64_t>>>> VfilterVec;
    VfilterVec.resize(FH, std::vector<std::vector<std::vector<uint64_t>>>(
                              FW, std::vector<std::vector<uint64_t>>(
                                      CI, std::vector<uint64_t>(CO, 0))));

    std::vector<std::vector<std::vector<std::vector<uint64_t>>>> VoutputVec;
    VoutputVec.resize(N, std::vector<std::vector<std::vector<uint64_t>>>(
                             newH, std::vector<std::vector<uint64_t>>(
                                       newW, std::vector<uint64_t>(CO, 0))));

    for (int i = 0; i < N; i++) {
      for (int j = 0; j < H; j++) {
        for (int k = 0; k < W; k++) {
          for (int p = 0; p < CI; p++) {
            VinputVec[i][j][k][p] =
                getRingElt(Arr4DIdxRowM(VinputArr, N, H, W, CI, i, j, k, p));
          }
        }
      }
    }
    for (int i = 0; i < FH; i++) {
      for (int j = 0; j < FW; j++) {
        for (int k = 0; k < CI; k++) {
          for (int p = 0; p < CO; p++) {
            VfilterVec[i][j][k][p] = getRingElt(
                Arr4DIdxRowM(VfilterArr, FH, FW, CI, CO, i, j, k, p));
          }
        }
      }
    }

    Conv2DWrapper_pt(N, H, W, CI, FH, FW, CO, zPadHLeft, zPadHRight, zPadWLeft,
                     zPadWRight, strideH, strideW, VinputVec, VfilterVec,
                     VoutputVec);

    bool pass = true;
    int err_cnt = 0;
    int pos_one = 0, neg_one = 0;
    for (int i = 0; i < N; i++) {
      for (int j = 0; j < newH; j++) {
        for (int k = 0; k < newW; k++) {
          for (int p = 0; p < CO; p++) {
            int64_t gnd =
                Arr4DIdxRowM(VoutputArr, N, newH, newW, CO, i, j, k, p);
            int64_t cmp = getSignedVal(VoutputVec[i][j][k][p]);
            int64_t diff = gnd - cmp;

            if (diff != 0) {

              if (diff > 0 && pos_one < 2) {
                std::cout << "expect " << gnd << " but got " << cmp << "\n";
              }

              if (diff < 0 && neg_one < 2) {
                std::cout << "expect " << gnd << " but got " << cmp << "\n";
              }

              pos_one += (diff > 0);
              neg_one += (diff < 0);
              if (pass && std::abs(diff) > 1) {
                pass = false;
              }
              ++err_cnt;
            }
          }
        }
      }
    }

    if (pass == true) {
      std::cout << GREEN << "Convolution Output Matches" << RESET << std::endl;
    } else {
      std::cout << RED << "Convolution Output Mismatch" << RESET << std::endl;
      printf("Error count %d (%d +1, %d -1). %f\%\n", err_cnt, pos_one, neg_one,
             static_cast<double>(err_cnt) * 100. / (N * newH * newW * CO));
    }

    delete[] VinputArr;
    delete[] VfilterArr;
    delete[] VoutputArr;
  }
#endif // VERIFY_LAYERWISE
}

void BatchNorm(int32_t B, int32_t H, int32_t W, int32_t C,
               const intType *inputArr, const intType *scales,
               const intType *bias, intType *outArr) {
  CountElementMul += (B * H * W * C);
#ifdef LOG_LAYERWISE
  INIT_ALL_IO_DATA_SENT;
  INIT_TIMER;
#endif
  static int batchNormCtr = 1;

  gemini::CheetahLinear::BNMeta meta;
  meta.target_base_mod = prime_mod;
  meta.is_shared_input = kIsSharedInput;
  meta.ishape = gemini::TensorShape({C, H, W});

  std::cout << "HomBN #" << batchNormCtr << " on shape " << meta.ishape
            << std::endl;
  batchNormCtr++;

  gemini::Tensor<intType> scale_vec;
  scale_vec.Reshape(gemini::TensorShape({C}));
  if (cheetah_linear->party() == SERVER) {
    std::transform(scales, scales + C, scale_vec.data(), getRingElt);
  }

  gemini::Tensor<intType> in_tensor(meta.ishape);
  gemini::Tensor<intType> out_tensor;
  for (int b = 0; b < B; ++b) {
    for (int32_t h = 0; h < H; ++h) {
      for (int32_t w = 0; w < W; ++w) {
        for (int32_t c = 0; c < C; ++c) {
          in_tensor(c, h, w) =
              getRingElt(Arr4DIdxRowM(inputArr, B, H, W, C, b, h, w, c));
        }
      }
    }

    cheetah_linear->bn_direct(in_tensor, scale_vec, meta, out_tensor);

    for (int32_t h = 0; h < H; ++h) {
      for (int32_t w = 0; w < W; ++w) {
        for (int32_t c = 0; c < C; ++c) {
          Arr4DIdxRowM(outArr, B, H, W, C, b, h, w, c) =
              SecretAdd(out_tensor(c, h, w), bias[c]);
        }
      }
    }
  }

  if (cheetah_linear->party() == SERVER) {
    cheetah_linear->safe_erase(scale_vec.data(), scale_vec.NumElements());
  }

#ifdef LOG_LAYERWISE
  auto temp = TIMER_TILL_NOW;
  BatchNormInMilliSec += temp;
  uint64_t curComm;
  FIND_ALL_IO_TILL_NOW(curComm);
  BatchNormCommSent += curComm;
  std::cout << "Time in sec for current BN = [" << (temp / 1000.0) << "] sent ["
            << (curComm / 1024. / 1024.) << "] MB" << std::endl;
#endif
}

void ElemWiseActModelVectorMult(int32_t size, intType *inArr,
                                intType *multArrVec, intType *outputArr) {
  CountElementMul += size;
#ifdef LOG_LAYERWISE
  INIT_ALL_IO_DATA_SENT;
  INIT_TIMER;
#endif

  static int batchNormCtr = 1;
  printf("HomBN #%d via element-wise mult on %d points\n", batchNormCtr++,
         size);

  gemini::CheetahLinear::BNMeta meta;
  meta.target_base_mod = prime_mod;
  meta.is_shared_input = kIsSharedInput;
  meta.vec_shape = gemini::TensorShape({size});

  // ===== Beaver BN: skip HE, go directly to online =====
  if (kUseBeaverBN) {
    ElemWise_Online(size, inArr, multArrVec, outputArr);
    return;
  }

  gemini::Tensor<intType> in_vec;
  gemini::Tensor<intType> scale_vec;
  scale_vec.Reshape(meta.vec_shape);
  if (cheetah_linear->party() == SERVER) {
    std::transform(multArrVec, multArrVec + size, scale_vec.data(), getRingElt);
  }

  if (meta.is_shared_input) {
    in_vec = gemini::Tensor<intType>::Wrap(inArr, meta.vec_shape);
  } else {
    in_vec.Reshape(meta.vec_shape);
    std::transform(inArr, inArr + size, in_vec.data(), getRingElt);
  }
  gemini::Tensor<intType> out_vec;

  cheetah_linear->bn(in_vec, scale_vec, meta, out_vec);
  std::copy_n(out_vec.data(), out_vec.shape().num_elements(), outputArr);

  if (cheetah_linear->party() == SERVER) {
    cheetah_linear->safe_erase(scale_vec.data(), scale_vec.NumElements());
  }

#ifdef LOG_LAYERWISE
  auto temp = TIMER_TILL_NOW;
  BatchNormInMilliSec += temp;
  uint64_t curComm;
  FIND_ALL_IO_TILL_NOW(curComm);
  BatchNormCommSent += curComm;
#endif

#ifdef VERIFY_LAYERWISE
  for (int i = 0; i < size; i++) {
    assert(outputArr[i] < prime_mod);
  }

  if (party == SERVER) {
    funcReconstruct2PCCons(nullptr, inArr, size);
    funcReconstruct2PCCons(nullptr, multArrVec, size);
    funcReconstruct2PCCons(nullptr, outputArr, size);
  } else {
    signedIntType *VinArr = new signedIntType[size];
    funcReconstruct2PCCons(VinArr, inArr, size);
    signedIntType *VmultArr = new signedIntType[size];
    funcReconstruct2PCCons(VmultArr, multArrVec, size);
    signedIntType *VoutputArr = new signedIntType[size];
    funcReconstruct2PCCons(VoutputArr, outputArr, size);

    std::vector<uint64_t> VinVec(size);
    std::vector<uint64_t> VmultVec(size);
    std::vector<uint64_t> VoutputVec(size);

    for (int i = 0; i < size; i++) {
      VinVec[i] = getRingElt(VinArr[i]);
      VmultVec[i] = getRingElt(VmultArr[i]);
    }

    ElemWiseActModelVectorMult_pt(size, VinVec, VmultVec, VoutputVec);

    bool pass = true;
    for (int i = 0; i < size; i++) {
      int64_t gnd = getSignedVal(VoutputVec[i]);
      int64_t cmp = VoutputArr[i];
      if (gnd != cmp) {
        if (pass) {
          std::cout << RED << gnd << " ==> " << cmp << RESET << std::endl;
        }
        pass = false;
      }
    }
    if (pass == true)
      std::cout << GREEN << "ElemWiseSecretVectorMult Output Matches" << RESET
                << std::endl;
    else
      std::cout << RED << "ElemWiseSecretVectorMult Output Mismatch" << RESET
                << std::endl;

    delete[] VinArr;
    delete[] VmultArr;
    delete[] VoutputArr;
  }
#endif
}
#endif
