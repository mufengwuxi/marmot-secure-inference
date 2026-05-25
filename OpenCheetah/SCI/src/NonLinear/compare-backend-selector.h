#ifndef COMPARE_BACKEND_SELECTOR_H__
#define COMPARE_BACKEND_SELECTOR_H__

#include <functional>
#include <memory>
#include <stdexcept>

#include "NonLinear/cmpot-backend.h"
#include "NonLinear/millionaire-backend.h"

// Experimental global hook for swapping the compare backend used by
// ReLU-ring. The default remains Millionaire unless both conditions hold:
// 1. kUseCmpOTCompare == true
// 2. g_cmpot_adapter != nullptr
//
// This keeps the integration path header-only and low risk while the actual
// libOTe/coproto-backed adapter is still being developed out-of-tree.
inline bool kUseCmpOTCompare = false;
inline CmpOTProtocolAdapter *g_cmpot_adapter = nullptr;
inline std::function<std::unique_ptr<CmpOTProtocolAdapter>(int)>
    g_cmpot_adapter_factory = nullptr;

template <typename IO>
CompareBackend<IO> *CreateDefaultCompareBackend(int party, IO *io,
                                                sci::OTPack<IO> *otpack) {
  if (kUseCmpOTCompare) {
    if (g_cmpot_adapter == nullptr) {
      throw std::runtime_error(
          "kUseCmpOTCompare is enabled but no CmpOT adapter is registered");
    }
    return new CmpOTCompareBackend<IO>(party, io, otpack, g_cmpot_adapter);
  }

  return new MillionaireCompareBackend<IO>(party, io, otpack);
}

#endif // COMPARE_BACKEND_SELECTOR_H__
