#!/usr/bin/env python3
import sys, os

# ===== Patch library_fixed_uniform_cheetah.cpp =====
BEAVER_CODE = '''
// ===== Beaver FC: self-contained variables and helpers =====
#include <map>
#include <string>

bool kUseBeaverFC = false;
uint64_t MatMulOfflineTimeInMilliSec = 0;
uint64_t MatMulOnlineTimeInMilliSec = 0;
uint64_t MatMulOfflineCommSent = 0;
uint64_t MatMulOnlineCommSent = 0;

static std::map<std::string, std::vector<gemini::BeaverTriple>> g_fc_triples;

static std::string MakeFCKey(int32_t d0, int32_t d1, int32_t d2, bool is_A_weight_matrix) {
  return std::to_string(d0) + "_" + std::to_string(d1) + "_" + std::to_string(d2) + "_" + std::to_string(is_A_weight_matrix);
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
    cheetah_linear->fc_offline(meta, triples[r]);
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
  auto &triples = g_fc_triples[key];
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
    Tensor<uint64_t> out_vec;
    cheetah_linear->fc_online(input_or_weight, alice_input_share, triples[r], meta, out_vec);
    std::copy_n(out_vec.data(), out_vec.shape().num_elements(), mat_C + r * input_shape.cols());
  }
  if (cheetah_linear->party() == SERVER) cheetah_linear->safe_erase(weight_matrix.data(), meta.weight_shape.num_elements());
  g_fc_triples.erase(key);
  auto _t1 = std::chrono::high_resolution_clock::now();
  auto _ms = std::chrono::duration<double, std::milli>(_t1 - _t0).count();
  MatMulOnlineTimeInMilliSec += (uint64_t)_ms;
  MatMulOnlineCommSent += (cheetah_linear->io_counter() - _io0);
  std::cout << "Time in sec for FC online = " << (_ms / 1000.0) << std::endl;
}

'''

def patch_library(inp, out):
    with open(inp) as f: c = f.read()
    m = 'void MatMul2D(int32_t d0, int32_t d1, int32_t d2, const intType *mat_A,'
    p = c.find(m)
    if p == -1: print("ERROR"); sys.exit(1)
    r = c[:p] + BEAVER_CODE + c[p:]
    with open(out, 'w') as f: f.write(r)
    print(f"library_fixed: {c.count(chr(10))} -> {r.count(chr(10))} lines")

def patch_main(inp, out):
    with open(inp) as f: lines = f.readlines()
    o = []
    for line in lines:
        if '#include "library_fixed.h"' in line:
            o.append(line)
            o.append('extern void MatMul2D_Offline(int32_t, int32_t, int32_t, bool);\n')
            o.append('extern void MatMul2D_Online(int32_t, int32_t, int32_t, const uint64_t*, const uint64_t*, uint64_t*, bool);\n')
            o.append('extern bool kUseBeaverFC;\n')
            o.append('extern uint64_t MatMulOfflineTimeInMilliSec, MatMulOnlineTimeInMilliSec, MatMulOfflineCommSent, MatMulOnlineCommSent;\n')
            continue
        if 'amap.parse(argc, argv);' in line:
            o.append('  int use_beaver = 0;\n')
            o.append('  amap.arg("beaver", use_beaver, "Use Beaver Triple for FC (0=off, 1=on)");\n')
            o.append(line)
            o.append('  kUseBeaverFC = (use_beaver != 0);\n')
            continue
        if 'StartComputation();' in line:
            o.append(line)
            o.append('  if (kUseBeaverFC) {\n    std::cout << "Starting FC offline phase..." << std::endl;\n    MatMul2D_Offline((int32_t)1, (int32_t)2048, (int32_t)1001, 0);\n    std::cout << "FC offline phase done." << std::endl;\n  }\n')
            continue
        if 'MatMul2D((int32_t)1, (int32_t)2048, (int32_t)1001, tmp771, tmp250, tmp773, 0);' in line:
            o.append('  if (kUseBeaverFC) {\n    MatMul2D_Online((int32_t)1, (int32_t)2048, (int32_t)1001, tmp771, tmp250, tmp773, 0);\n  } else {\n    MatMul2D((int32_t)1, (int32_t)2048, (int32_t)1001, tmp771, tmp250, tmp773, 0);\n  }\n')
            continue
        if 'EndComputation();' in line:
            o.append(line)
            o.append('  if (kUseBeaverFC) {\n    std::cout << "Total time in FC Offline = " << (MatMulOfflineTimeInMilliSec / 1000.0) << " seconds." << std::endl;\n    std::cout << "Total time in FC Online = " << (MatMulOnlineTimeInMilliSec / 1000.0) << " seconds." << std::endl;\n    std::cout << "FC Offline data sent = " << (MatMulOfflineCommSent / (1024.0 * 1024.0)) << " MiB." << std::endl;\n    std::cout << "FC Online data sent = " << (MatMulOnlineCommSent / (1024.0 * 1024.0)) << " MiB." << std::endl;\n  }\n')
            continue
        o.append(line)
    with open(out, 'w') as f: f.writelines(o)
    print(f"main_resnet50: {len(lines)} -> {len(o)} lines")

patch_library('SCI/src/library_fixed_uniform_cheetah.cpp.orig', 'SCI/src/library_fixed_uniform_cheetah.cpp')
patch_main('networks/main_resnet50.cpp.orig', 'networks/main_resnet50.cpp')
