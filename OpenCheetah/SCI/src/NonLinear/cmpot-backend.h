#ifndef CMPOT_BACKEND_H__
#define CMPOT_BACKEND_H__

#include <memory>
#include <stdexcept>
#include <cstdlib>

#include "NonLinear/compare-backend.h"
#include "NonLinear/cmpot-protocol-adapter.h"
#include "NonLinear/millionaire-backend.h"

// Placeholder backend for integrating the uploaded 2PC_eq_cmp protocol.
// This class currently only defines the shape of the adapter that ReLU-ring
// will consume. The actual protocol wiring still needs to be implemented
// against OpenCheetah's runtime/connection model.
template <typename IO> class CmpOTCompareBackend : public CompareBackend<IO> {
public:
  int party;
  IO *io;
  sci::OTPack<IO> *otpack;
  std::unique_ptr<CmpOTProtocolAdapter> owned_adapter;
  CmpOTProtocolAdapter *adapter = nullptr;

  CmpOTCompareBackend(int party, IO *io, sci::OTPack<IO> *otpack,
                      CmpOTProtocolAdapter *adapter = nullptr)
      : party(party), io(io), otpack(otpack), adapter(adapter) {}

  CmpOTCompareBackend(int party, IO *io, sci::OTPack<IO> *otpack,
                      std::unique_ptr<CmpOTProtocolAdapter> adapter_in)
      : party(party), io(io), otpack(otpack),
        owned_adapter(std::move(adapter_in)) {
    adapter = owned_adapter.get();
  }

  ~CmpOTCompareBackend() override = default;

  int fallback_threshold() const {
    if (const char *env = std::getenv("OPENCHEETAH_CMPOT_FALLBACK_THRESHOLD")) {
      const int parsed = std::atoi(env);
      if (parsed > 0) {
        return parsed;
      }
    }
    return 1024;
  }

  void compare(uint8_t *res, uint64_t *data, int num_cmps, int bitlength,
               bool greater_than = true, bool equality = false,
               int radix_base = MILL_PARAM) override {
    if (adapter == nullptr) {
      throw std::runtime_error(
          "CmpOTCompareBackend::compare requires a CmpOTProtocolAdapter");
    }

    if (num_cmps <= fallback_threshold()) {
      MillionaireCompareBackend<IO> fallback(party, io, otpack);
      fallback.compare(res, data, num_cmps, bitlength, greater_than, equality,
                       radix_base);
      return;
    }

    CmpOTCompareConfig config;
    config.num_cmps = num_cmps;
    config.bitlength = bitlength;
    config.greater_than = greater_than;
    config.equality = equality;
    config.radix_base = radix_base;
    adapter->compare_to_shares(res, data, config);
  }
};

#endif // CMPOT_BACKEND_H__
