/*
 * DELPHI port for OpenCheetah SCI-HE backend.
 *
 * Implements DELPHI's preprocessing-based linear-layer protocol
 * (Mishra-Lehmkuhl-Srinivasan-Zheng-Popa, USENIX Security 2020) on top of the
 * existing SCI BFV-SIMD HE primitives (ConvField, FCField, ElemWiseProdField).
 *
 * Protocol (per linear layer):
 *   OFFLINE
 *     Client samples r of input shape.
 *     Both parties run he_conv->convolution with client.input = r,
 *     server.input = 0, server.filter = W. The protocol returns shares of
 *     W*r: client gets M = W*r - s, server gets s.
 *     Client stores (r, M). Server stores s. Server already has W.
 *
 *   ONLINE
 *     Client computes epsilon = x_c - r (one-time-pad-masked share),
 *     sends epsilon to server.
 *     Server has its own input share x_s and W and s. Computes:
 *       Y_S = W * (epsilon + x_s) + s    (one plaintext convolution)
 *     Client outputs Y_C = M.
 *     Y_C + Y_S = (W*r - s) + W*(x_c - r + x_s) + s = W*(x_c + x_s) = W*x.
 *
 * This file is meant to be #include'd from library_fixed_uniform.cpp inside
 * the #ifdef SCI_HE block. It declares globals and helper functions plus the
 * three entry points dispatched from Conv2DWrapper / MatMul2D /
 * ElemWiseActModelVectorMult.
 *
 * The offline phase is run inline at the first call of each layer; offline
 * and online costs are timed separately and aggregated into distinct
 * counters (DelphiConv{Offline,Online}{TimeInMilliSec,CommSent}, etc.). For
 * Fig 5 / Table III / Appendix A, the paper reports the two aggregates as
 * "offline" and "online" — faithful to DELPHI's design where preprocessing
 * runs before the client's input arrives.
 */
#include <chrono>
#include <random>
#include <vector>
#include <cstring>
#include <cassert>

// Forward declarations of types used in this file. These are already declared
// in library_fixed_uniform.cpp; we only re-list the ones we touch.
// intType, prime_mod, party, io, he_conv, he_fc, he_prod, getRingElt are all
// in scope when this file is #include'd.

// =======================================================================
// Globals: DELPHI mode and per-layer triple storage.
// =======================================================================

bool kUseDelphi = false;

struct DelphiConvTriple {
  int N, H, W, CI, FH, FW, CO;
  int padHL, padHR, padWL, padWR;
  int strideH, strideW;
  int newH, newW;
  // Client side
  std::vector<uint64_t> mask_r;     // [N*H*W*CI]
  std::vector<uint64_t> share_M;    // [N*newH*newW*CO] := W*r - s
  // Server side
  std::vector<uint64_t> share_S;    // [N*newH*newW*CO] := s
  std::vector<uint64_t> filter_W;   // [FH*FW*CI*CO] — kept for online plaintext conv
};

struct DelphiMatMulTriple {
  int s1, s2, s3;   // [s1 x s2] * [s2 x s3] = [s1 x s3]
  bool modelIsA;
  std::vector<uint64_t> mask_r;     // input vec mask
  std::vector<uint64_t> share_M;    // client output share
  std::vector<uint64_t> share_S;    // server output share
  std::vector<uint64_t> weight_W;   // server-held weight matrix
};

struct DelphiElemWiseTriple {
  int size;
  std::vector<uint64_t> mask_r;
  std::vector<uint64_t> share_M;
  std::vector<uint64_t> share_S;
  std::vector<uint64_t> mult_W;
};

std::vector<DelphiConvTriple>     g_delphi_conv_triples;
std::vector<DelphiMatMulTriple>   g_delphi_matmul_triples;
std::vector<DelphiElemWiseTriple> g_delphi_elemwise_triples;

uint64_t DelphiConvOfflineTimeInMilliSec = 0;
uint64_t DelphiConvOnlineTimeInMilliSec  = 0;
uint64_t DelphiConvOfflineCommSent       = 0;
uint64_t DelphiConvOnlineCommSent        = 0;

uint64_t DelphiMatMulOfflineTimeInMilliSec = 0;
uint64_t DelphiMatMulOnlineTimeInMilliSec  = 0;
uint64_t DelphiMatMulOfflineCommSent       = 0;
uint64_t DelphiMatMulOnlineCommSent        = 0;

uint64_t DelphiElemWiseOfflineTimeInMilliSec = 0;
uint64_t DelphiElemWiseOnlineTimeInMilliSec  = 0;
uint64_t DelphiElemWiseOfflineCommSent       = 0;
uint64_t DelphiElemWiseOnlineCommSent        = 0;

// =======================================================================
// Helpers
// =======================================================================

static inline uint64_t io_count() { return io ? io->counter : 0; }

static std::mt19937_64 g_delphi_rng{0xDE1F4100u};

static inline uint64_t delphi_rand_mod() {
  // Uniform in [0, prime_mod).
  uint64_t r;
  do { r = g_delphi_rng(); } while (r >= ((~0ULL) - ((~0ULL) % prime_mod)));
  return r % prime_mod;
}

// =======================================================================
// CONV2D
// =======================================================================

// Compute Y = W * X in plaintext (mod prime_mod), using im2col + matmul.
// Reused for the server's online plaintext convolution. Inputs/outputs are
// flat arrays in NHWC layout (matching the EzPC-generated main_resnet50.cpp).
static void plaintext_conv2d_NHWC(
    int N, int H, int W, int CI, int FH, int FW, int CO,
    int padHL, int padHR, int padWL, int padWR, int strideH, int strideW,
    const uint64_t *input, const uint64_t *filter, uint64_t *output) {
  int paddedH = H + padHL + padHR;
  int paddedW = W + padWL + padWR;
  int newH = 1 + (paddedH - FH) / strideH;
  int newW = 1 + (paddedW - FW) / strideW;

  // O(N * newH * newW * CO * FH * FW * CI) loop. For ResNet-50 layer shapes
  // (largest is conv1: 230x230x3 -> 112x112x64 with 7x7 filter) this is
  // ~1.5x10^8 multiplies — order of seconds in plain C++. Acceptable for
  // the server's online compute (we are measuring exactly this).
  for (int n = 0; n < N; n++) {
    for (int oh = 0; oh < newH; oh++) {
      for (int ow = 0; ow < newW; ow++) {
        for (int oc = 0; oc < CO; oc++) {
          __int128 acc = 0;
          for (int fh = 0; fh < FH; fh++) {
            int ih = oh * strideH + fh - padHL;
            if (ih < 0 || ih >= H) continue;
            for (int fw = 0; fw < FW; fw++) {
              int iw = ow * strideW + fw - padWL;
              if (iw < 0 || iw >= W) continue;
              for (int ic = 0; ic < CI; ic++) {
                uint64_t x = input [((n * H + ih) * W + iw) * CI + ic];
                uint64_t w = filter[((fh * FW + fw) * CI + ic) * CO + oc];
                acc += (__int128)x * (__int128)w;
              }
            }
          }
          uint64_t v = (uint64_t)(acc % (__int128)prime_mod);
          output[((n * newH + oh) * newW + ow) * CO + oc] = v;
        }
      }
    }
  }
}

void Conv2D_Delphi_Inline(
    int32_t N, int32_t H, int32_t W, int32_t CI, int32_t FH, int32_t FW,
    int32_t CO, int32_t padHL, int32_t padHR, int32_t padWL, int32_t padWR,
    int32_t strideH, int32_t strideW,
    intType *inputArr, intType *filterArr, intType *outArr) {

  int paddedH = H + padHL + padHR;
  int paddedW = W + padWL + padWR;
  int newH = 1 + (paddedH - FH) / strideH;
  int newW = 1 + (paddedW - FW) / strideW;

  size_t in_sz  = (size_t)N * H * W * CI;
  size_t out_sz = (size_t)N * newH * newW * CO;
  size_t fl_sz  = (size_t)FH * FW * CI * CO;

  // ------------------ OFFLINE PHASE ------------------
  auto t_off0 = std::chrono::high_resolution_clock::now();
  uint64_t io_off0 = io_count();

  DelphiConvTriple triple;
  triple.N=N; triple.H=H; triple.W=W; triple.CI=CI;
  triple.FH=FH; triple.FW=FW; triple.CO=CO;
  triple.padHL=padHL; triple.padHR=padHR; triple.padWL=padWL; triple.padWR=padWR;
  triple.strideH=strideH; triple.strideW=strideW;
  triple.newH=newH; triple.newW=newW;

  // Build 4D buffers for he_conv->convolution call.
  // inputVec_4d : [N][H][W][CI]   — client passes r, server passes 0
  // filterVec_4d: [FH][FW][CI][CO] — server has W, client has zeros
  // outVec_4d   : [N][newH][newW][CO] — share output
  std::vector<std::vector<std::vector<std::vector<uint64_t>>>> inputVec_4d(N,
      std::vector<std::vector<std::vector<uint64_t>>>(H,
          std::vector<std::vector<uint64_t>>(W,
              std::vector<uint64_t>(CI, 0))));
  std::vector<std::vector<std::vector<std::vector<uint64_t>>>> filterVec_4d(FH,
      std::vector<std::vector<std::vector<uint64_t>>>(FW,
          std::vector<std::vector<uint64_t>>(CI,
              std::vector<uint64_t>(CO, 0))));
  std::vector<std::vector<std::vector<std::vector<uint64_t>>>> outVec_4d(N,
      std::vector<std::vector<std::vector<uint64_t>>>(newH,
          std::vector<std::vector<uint64_t>>(newW,
              std::vector<uint64_t>(CO, 0))));

  if (party == CLIENT) {
    triple.mask_r.resize(in_sz);
    for (size_t i = 0; i < in_sz; i++) triple.mask_r[i] = delphi_rand_mod();
    // Fill 4D from flat
    for (int n = 0; n < N; n++) for (int h = 0; h < H; h++)
      for (int w = 0; w < W; w++) for (int ci = 0; ci < CI; ci++)
        inputVec_4d[n][h][w][ci] =
            triple.mask_r[((size_t)((n*H + h)*W + w))*CI + ci];
    // filterVec_4d stays zero
  } else {
    // SERVER: input is zero, filter is the actual filter W
    for (int fh = 0; fh < FH; fh++) for (int fw = 0; fw < FW; fw++)
      for (int ci = 0; ci < CI; ci++) for (int co = 0; co < CO; co++)
        filterVec_4d[fh][fw][ci][co] =
            getRingElt(filterArr[((size_t)((fh*FW + fw)*CI + ci))*CO + co]);
    triple.filter_W.resize(fl_sz);
    for (int fh = 0; fh < FH; fh++) for (int fw = 0; fw < FW; fw++)
      for (int ci = 0; ci < CI; ci++) for (int co = 0; co < CO; co++)
        triple.filter_W[((size_t)((fh*FW + fw)*CI + ci))*CO + co] =
            getRingElt(filterArr[((size_t)((fh*FW + fw)*CI + ci))*CO + co]);
  }

  // Run SCI-HE convolution: returns shares of W*r mod prime_mod.
  he_conv->convolution(N, H, W, CI, FH, FW, CO,
                       padHL, padHR, padWL, padWR, strideH, strideW,
                       inputVec_4d, filterVec_4d, outVec_4d);

  // Capture client's W*r - s, server's s.
  if (party == CLIENT) {
    triple.share_M.resize(out_sz);
    for (int n = 0; n < N; n++) for (int oh = 0; oh < newH; oh++)
      for (int ow = 0; ow < newW; ow++) for (int oc = 0; oc < CO; oc++)
        triple.share_M[((size_t)((n*newH + oh)*newW + ow))*CO + oc] =
            outVec_4d[n][oh][ow][oc];
  } else {
    triple.share_S.resize(out_sz);
    for (int n = 0; n < N; n++) for (int oh = 0; oh < newH; oh++)
      for (int ow = 0; ow < newW; ow++) for (int oc = 0; oc < CO; oc++)
        triple.share_S[((size_t)((n*newH + oh)*newW + ow))*CO + oc] =
            outVec_4d[n][oh][ow][oc];
  }

  auto t_off1 = std::chrono::high_resolution_clock::now();
  DelphiConvOfflineTimeInMilliSec += (uint64_t)std::chrono::duration<double,
      std::milli>(t_off1 - t_off0).count();
  DelphiConvOfflineCommSent += (io_count() - io_off0);

  // ------------------ ONLINE PHASE ------------------
  auto t_on0 = std::chrono::high_resolution_clock::now();
  uint64_t io_on0 = io_count();

  if (party == CLIENT) {
    // epsilon[i] = inputArr[i] - r[i] (mod prime_mod)
    std::vector<uint64_t> epsilon(in_sz);
    for (size_t i = 0; i < in_sz; i++) {
      uint64_t x = getRingElt(inputArr[i]);
      uint64_t r = triple.mask_r[i];
      epsilon[i] = (x + prime_mod - r) % prime_mod;
    }
    // Send epsilon to server (one message of size in_sz * 8 bytes).
    io->send_data(epsilon.data(), in_sz * sizeof(uint64_t));
    // Client output share is M.
    for (size_t i = 0; i < out_sz; i++) outArr[i] = triple.share_M[i];
  } else {  // SERVER
    std::vector<uint64_t> epsilon(in_sz);
    io->recv_data(epsilon.data(), in_sz * sizeof(uint64_t));
    // Form combined = epsilon + x_s (server's own input share), all mod prime.
    std::vector<uint64_t> combined(in_sz);
    for (size_t i = 0; i < in_sz; i++) {
      uint64_t xs = getRingElt(inputArr[i]);
      combined[i] = (epsilon[i] + xs) % prime_mod;
    }
    // Plaintext W * combined.
    std::vector<uint64_t> pt_out(out_sz, 0);
    plaintext_conv2d_NHWC(N, H, W, CI, FH, FW, CO,
                          padHL, padHR, padWL, padWR, strideH, strideW,
                          combined.data(), triple.filter_W.data(),
                          pt_out.data());
    // Y_S = s + W * (epsilon + x_s)
    for (size_t i = 0; i < out_sz; i++) {
      outArr[i] = (triple.share_S[i] + pt_out[i]) % prime_mod;
    }
  }

  g_delphi_conv_triples.push_back(std::move(triple));

  auto t_on1 = std::chrono::high_resolution_clock::now();
  DelphiConvOnlineTimeInMilliSec += (uint64_t)std::chrono::duration<double,
      std::milli>(t_on1 - t_on0).count();
  DelphiConvOnlineCommSent += (io_count() - io_on0);
}

// =======================================================================
// MATMUL2D  (i.e., FC layer in ResNet-50: 1 x 2048  *  2048 x 1001)
// =======================================================================

void MatMul2D_Delphi_Inline(
    int32_t s1, int32_t s2, int32_t s3,
    const intType *A, const intType *B, intType *C, bool modelIsA) {

  // SCI-HE supports only modelIsA=false in matrix_multiplication: server
  // holds B (the weight), client holds A (the input share). ResNet-50's FC
  // call is `MatMul2D(1, 2048, 1001, tmp, weight, out, 0)` which is exactly
  // this layout.
  assert(modelIsA == false &&
         "DELPHI MatMul port: SCI-HE only supports modelIsA=false");
  const size_t input_sz  = (size_t)s1 * s2;
  const size_t weight_sz = (size_t)s2 * s3;
  const size_t out_sz    = (size_t)s1 * s3;

  // ------------------ OFFLINE PHASE ------------------
  auto t_off0 = std::chrono::high_resolution_clock::now();
  uint64_t io_off0 = io_count();

  DelphiMatMulTriple triple;
  triple.s1=s1; triple.s2=s2; triple.s3=s3; triple.modelIsA=modelIsA;

  if (party == CLIENT) {
    triple.mask_r.resize(input_sz);
    for (size_t i = 0; i < input_sz; i++) triple.mask_r[i] = delphi_rand_mod();
  } else {
    triple.weight_W.resize(weight_sz);
    for (size_t i = 0; i < weight_sz; i++) triple.weight_W[i] = getRingElt(B[i]);
  }

  // Mirror the SCI-HE matmul invocation exactly: client passes r in the
  // A-slot, server passes W in the B-slot. Both pass zeros in the other slot.
  std::vector<std::vector<intType>> At(s2), Bt(s3), Ct(s3);
  for (int i = 0; i < s2; i++) At[i].assign(s1, 0);
  for (int i = 0; i < s3; i++) { Bt[i].assign(s2, 0); Ct[i].assign(s1, 0); }
  if (party == CLIENT) {
    // Place r into A-slot, then transpose into At (At[j][i] = A[i][j]).
    for (int i = 0; i < s1; i++)
      for (int j = 0; j < s2; j++)
        At[j][i] = triple.mask_r[(size_t)i * s2 + j];
    // Bt stays zero.
  } else {
    // Place W into B-slot, then transpose into Bt (Bt[k][j] = B[j][k]).
    for (int j = 0; j < s2; j++)
      for (int k = 0; k < s3; k++)
        Bt[k][j] = triple.weight_W[(size_t)j * s3 + k];
    // At stays zero.
  }
  he_fc->matrix_multiplication(s3, s2, s1, Bt, At, Ct);

  if (party == CLIENT) {
    triple.share_M.resize(out_sz);
    for (int i = 0; i < s1; i++)
      for (int k = 0; k < s3; k++)
        triple.share_M[(size_t)i * s3 + k] = getRingElt(Ct[k][i]);
  } else {
    triple.share_S.resize(out_sz);
    for (int i = 0; i < s1; i++)
      for (int k = 0; k < s3; k++)
        triple.share_S[(size_t)i * s3 + k] = getRingElt(Ct[k][i]);
  }

  auto t_off1 = std::chrono::high_resolution_clock::now();
  DelphiMatMulOfflineTimeInMilliSec += (uint64_t)std::chrono::duration<double,
      std::milli>(t_off1 - t_off0).count();
  DelphiMatMulOfflineCommSent += (io_count() - io_off0);

  // ------------------ ONLINE PHASE ------------------
  auto t_on0 = std::chrono::high_resolution_clock::now();
  uint64_t io_on0 = io_count();

  if (party == CLIENT) {
    std::vector<uint64_t> epsilon(input_sz);
    for (size_t i = 0; i < input_sz; i++) {
      uint64_t x = getRingElt(A[i]);
      uint64_t r = triple.mask_r[i];
      epsilon[i] = (x + prime_mod - r) % prime_mod;
    }
    io->send_data(epsilon.data(), input_sz * sizeof(uint64_t));
    for (size_t i = 0; i < out_sz; i++) C[i] = triple.share_M[i];
  } else {
    std::vector<uint64_t> epsilon(input_sz);
    io->recv_data(epsilon.data(), input_sz * sizeof(uint64_t));
    std::vector<uint64_t> combined(input_sz);
    for (size_t i = 0; i < input_sz; i++) {
      uint64_t xs = getRingElt(A[i]);
      combined[i] = (epsilon[i] + xs) % prime_mod;
    }
    // Plaintext (s1 x s2) * (s2 x s3) = (s1 x s3) with X = combined and W = B.
    std::vector<uint64_t> pt_out(out_sz, 0);
    const uint64_t *X = combined.data();
    const uint64_t *W = triple.weight_W.data();
    for (int i = 0; i < s1; i++) for (int k = 0; k < s3; k++) {
      __int128 acc = 0;
      for (int j = 0; j < s2; j++) {
        acc += (__int128)X[(size_t)i * s2 + j] * (__int128)W[(size_t)j * s3 + k];
      }
      pt_out[(size_t)i * s3 + k] = (uint64_t)(acc % (__int128)prime_mod);
    }
    for (size_t i = 0; i < out_sz; i++) {
      C[i] = (triple.share_S[i] + pt_out[i]) % prime_mod;
    }
  }

  g_delphi_matmul_triples.push_back(std::move(triple));

  auto t_on1 = std::chrono::high_resolution_clock::now();
  DelphiMatMulOnlineTimeInMilliSec += (uint64_t)std::chrono::duration<double,
      std::milli>(t_on1 - t_on0).count();
  DelphiMatMulOnlineCommSent += (io_count() - io_on0);
}

// =======================================================================
// ELEMWISE  (BatchNorm reduces to element-wise mul)
// =======================================================================

void ElemWise_Delphi_Inline(int32_t size, intType *inArr,
                            intType *multArrVec, intType *outArr) {
  // ------------------ OFFLINE ------------------
  auto t_off0 = std::chrono::high_resolution_clock::now();
  uint64_t io_off0 = io_count();

  DelphiElemWiseTriple triple;
  triple.size = size;

  std::vector<uint64_t> rIn(size, 0), rMul(size, 0), rOut(size, 0);
  if (party == CLIENT) {
    triple.mask_r.resize(size);
    for (int i = 0; i < size; i++) triple.mask_r[i] = delphi_rand_mod();
    std::copy(triple.mask_r.begin(), triple.mask_r.end(), rIn.begin());
  } else {
    triple.mult_W.resize(size);
    for (int i = 0; i < size; i++) triple.mult_W[i] = getRingElt(multArrVec[i]);
    std::copy(triple.mult_W.begin(), triple.mult_W.end(), rMul.begin());
  }
  he_prod->elemwise_product(size, rIn, rMul, rOut);

  if (party == CLIENT) triple.share_M.assign(rOut.begin(), rOut.end());
  else                 triple.share_S.assign(rOut.begin(), rOut.end());

  auto t_off1 = std::chrono::high_resolution_clock::now();
  DelphiElemWiseOfflineTimeInMilliSec += (uint64_t)std::chrono::duration<double,
      std::milli>(t_off1 - t_off0).count();
  DelphiElemWiseOfflineCommSent += (io_count() - io_off0);

  // ------------------ ONLINE ------------------
  auto t_on0 = std::chrono::high_resolution_clock::now();
  uint64_t io_on0 = io_count();

  if (party == CLIENT) {
    std::vector<uint64_t> epsilon(size);
    for (int i = 0; i < size; i++) {
      uint64_t x = getRingElt(inArr[i]);
      uint64_t r = triple.mask_r[i];
      epsilon[i] = (x + prime_mod - r) % prime_mod;
    }
    io->send_data(epsilon.data(), (size_t)size * sizeof(uint64_t));
    for (int i = 0; i < size; i++) outArr[i] = triple.share_M[i];
  } else {
    std::vector<uint64_t> epsilon(size);
    io->recv_data(epsilon.data(), (size_t)size * sizeof(uint64_t));
    for (int i = 0; i < size; i++) {
      uint64_t xs = getRingElt(inArr[i]);
      uint64_t v  = (epsilon[i] + xs) % prime_mod;
      __int128 prod = (__int128)v * (__int128)triple.mult_W[i];
      outArr[i] = (triple.share_S[i] + (uint64_t)(prod % (__int128)prime_mod)) % prime_mod;
    }
  }

  g_delphi_elemwise_triples.push_back(std::move(triple));

  auto t_on1 = std::chrono::high_resolution_clock::now();
  DelphiElemWiseOnlineTimeInMilliSec += (uint64_t)std::chrono::duration<double,
      std::milli>(t_on1 - t_on0).count();
  DelphiElemWiseOnlineCommSent += (io_count() - io_on0);
}

// Aggregate logger — invoked at end of inference from main_resnet50.cpp.
void PrintDelphiSummary() {
  if (!kUseDelphi) return;
  auto mb = [](uint64_t b) { return (double)b / (1024.0 * 1024.0); };
  auto s  = [](uint64_t ms) { return (double)ms / 1000.0; };
  std::cout << "===== DELPHI port summary =====\n";
  std::cout << "Conv  offline: time=" << s(DelphiConvOfflineTimeInMilliSec)
            << "s comm=" << mb(DelphiConvOfflineCommSent) << "MiB\n";
  std::cout << "Conv  online : time=" << s(DelphiConvOnlineTimeInMilliSec)
            << "s comm=" << mb(DelphiConvOnlineCommSent) << "MiB\n";
  std::cout << "FC    offline: time=" << s(DelphiMatMulOfflineTimeInMilliSec)
            << "s comm=" << mb(DelphiMatMulOfflineCommSent) << "MiB\n";
  std::cout << "FC    online : time=" << s(DelphiMatMulOnlineTimeInMilliSec)
            << "s comm=" << mb(DelphiMatMulOnlineCommSent) << "MiB\n";
  std::cout << "BN    offline: time=" << s(DelphiElemWiseOfflineTimeInMilliSec)
            << "s comm=" << mb(DelphiElemWiseOfflineCommSent) << "MiB\n";
  std::cout << "BN    online : time=" << s(DelphiElemWiseOnlineTimeInMilliSec)
            << "s comm=" << mb(DelphiElemWiseOnlineCommSent) << "MiB\n";
  std::cout << "===============================\n";
}
