#ifndef CMPOT_STANDALONE_ADAPTER_H__
#define CMPOT_STANDALONE_ADAPTER_H__

#include <mutex>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "NonLinear/cmpot-protocol-adapter.h"
#include "newcmp.h"

class StandaloneCmpOTProtocolAdapter : public CmpOTProtocolAdapter {
public:
  StandaloneCmpOTProtocolAdapter(int party_value, std::string ip, int port);
  ~StandaloneCmpOTProtocolAdapter() override = default;

  void offline(const CmpOTCompareConfig &config) override;
  void compare_to_shares(uint8_t *out_share, const uint64_t *input,
                         const CmpOTCompareConfig &config) override;

private:
  struct CachedProtocolSession {
    std::string endpoint;
    std::unique_ptr<cmp1<uint32_t>> protocol;
  };

  std::string make_session_key(int chunk_size, int bitlength, int lane_id);
  CachedProtocolSession &get_or_create_session_locked(int chunk_size,
                                                      int bitlength,
                                                      int lane_id);
  std::string next_endpoint();

  Role role_;
  std::string host_;
  int base_port_ = 0;
  uint64_t call_index_ = 0;
  std::mutex mu_;
  std::unordered_map<std::string, CachedProtocolSession> sessions_;
};

#endif // CMPOT_STANDALONE_ADAPTER_H__

