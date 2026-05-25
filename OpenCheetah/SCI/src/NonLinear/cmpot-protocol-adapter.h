#ifndef CMPOT_PROTOCOL_ADAPTER_H__
#define CMPOT_PROTOCOL_ADAPTER_H__

#include <cstdint>

// Adapter contract for wiring the uploaded 2PC_eq_cmp protocol into
// OpenCheetah's compare path.
//
// Important semantic requirements:
// 1. The implementation must reuse OpenCheetah's existing runtime/transport.
//    It must not open its own socket internally.
// 2. The final comparison output must remain secret shared across the two
//    parties. Returning a clear comparison bit to one side is not sufficient
//    for ReLU-ring integration.
// 3. The implementation should support batched compare because ReLU-ring calls
//    the primitive over arrays of transformed inputs.
//
// The actual protocol implementation is intentionally left out for now because
// the current 2PC_eq_cmp code still needs to be refactored away from its
// standalone libOTe/coproto main-program structure.
struct CmpOTCompareConfig {
  int num_cmps = 0;
  int bitlength = 0;
  bool greater_than = true;
  bool equality = false;
  int radix_base = 0;
};

class CmpOTProtocolAdapter {
public:
  virtual ~CmpOTProtocolAdapter() = default;

  // Optional hook for future explicit offline scheduling.
  virtual void offline(const CmpOTCompareConfig &config) = 0;

  // Compute boolean shares of the comparison result.
  // `input` is the same transformed input buffer currently passed to
  // MillionaireProtocol::compare by ReLU-ring.
  virtual void compare_to_shares(uint8_t *out_share, const uint64_t *input,
                                 const CmpOTCompareConfig &config) = 0;
};

#endif // CMPOT_PROTOCOL_ADAPTER_H__
