#include "NonLinear/cmpot-standalone-adapter.h"

#include <cstdlib>
#include <future>
#include <iostream>
#include <memory>
#include <utility>

uint32_t Zp::p;

namespace {
constexpr int kDefaultCmpOTChunkSize = 32768;
constexpr int kMinCmpOTChunkSize = 1024;
constexpr int kDefaultCmpOTLanes = 4;
constexpr int kDefaultCmpOTThreads = 4;

int cmpot_chunk_size() {
  if (const char *env = std::getenv("OPENCHEETAH_CMPOT_CHUNK")) {
    const int parsed = std::atoi(env);
    if (parsed >= kMinCmpOTChunkSize) {
      return parsed;
    }
  }
  return kDefaultCmpOTChunkSize;
}

int cmpot_lane_count(int num_cmps, int chunk_size) {
  int lanes = kDefaultCmpOTLanes;
  if (const char *env = std::getenv("OPENCHEETAH_CMPOT_LANES")) {
    const int parsed = std::atoi(env);
    if (parsed > 0) {
      lanes = parsed;
    }
  }
  const int num_chunks = std::max(1, (num_cmps + chunk_size - 1) / chunk_size);
  return std::max(1, std::min(lanes, num_chunks));
}

int cmpot_worker_threads() {
  if (const char *env = std::getenv("OPENCHEETAH_CMPOT_THREADS")) {
    const int parsed = std::atoi(env);
    if (parsed > 0) {
      return parsed;
    }
  }
  return kDefaultCmpOTThreads;
}
} // namespace

StandaloneCmpOTProtocolAdapter::StandaloneCmpOTProtocolAdapter(
    int party_value, std::string ip, int port)
    : role_(party_value == 1 ? Role::Sender : Role::Receiver),
      host_(std::move(ip)),
      base_port_(port) {}

void StandaloneCmpOTProtocolAdapter::offline(
    const CmpOTCompareConfig &config) {
  const int kChunkSize = cmpot_chunk_size();
  if (config.num_cmps <= 0 || config.bitlength <= 0) {
    return;
  }

  std::lock_guard<std::mutex> lock(mu_);
  const int lane_count = cmpot_lane_count(config.num_cmps, kChunkSize);
  const int full_chunk_size = std::min(kChunkSize, config.num_cmps);
  for (int lane = 0; lane < lane_count; ++lane) {
    (void)get_or_create_session_locked(full_chunk_size, config.bitlength, lane);
  }

  const int tail_size = config.num_cmps % kChunkSize;
  if (tail_size > 0 && tail_size != full_chunk_size) {
    const int tail_lane = ((config.num_cmps + kChunkSize - 1) / kChunkSize - 1) %
                          lane_count;
    (void)get_or_create_session_locked(tail_size, config.bitlength, tail_lane);
  }
}

void StandaloneCmpOTProtocolAdapter::compare_to_shares(
    uint8_t *out_share, const uint64_t *input, const CmpOTCompareConfig &config) {
  const int kChunkSize = cmpot_chunk_size();
  if (config.num_cmps <= 0 || config.bitlength <= 0) {
    throw std::runtime_error(
        "StandaloneCmpOTProtocolAdapter requires positive num_cmps/bitlength");
  }
  if (config.equality) {
    throw std::runtime_error(
        "StandaloneCmpOTProtocolAdapter does not support equality");
  }
  if (!config.greater_than) {
    throw std::runtime_error(
        "StandaloneCmpOTProtocolAdapter expects greater-than semantics");
  }

  try {
    std::lock_guard<std::mutex> lock(mu_);
    const int lane_count = cmpot_lane_count(config.num_cmps, kChunkSize);
    const int worker_threads = cmpot_worker_threads();
    std::cerr << "[cmpot-adapter-v3] compare begin role="
              << (role_ == Role::Sender ? "sender" : "receiver")
              << " num_cmps=" << config.num_cmps
              << " bitlength=" << config.bitlength
              << " chunk_size=" << kChunkSize
              << " lanes=" << lane_count
              << " cmp1_threads=" << worker_threads << std::endl;

    struct ScheduledChunk {
      int lane_id = 0;
      int chunk_num = 0;
      int offset = 0;
      int chunk_size = 0;
      CachedProtocolSession *session = nullptr;
    };

    std::vector<std::vector<ScheduledChunk>> lane_jobs(lane_count);
    for (int offset = 0; offset < config.num_cmps; offset += kChunkSize) {
      const int chunk_num = offset / kChunkSize;
      const int lane_id = chunk_num % lane_count;
      const int chunk_size = std::min(kChunkSize, config.num_cmps - offset);
      CachedProtocolSession &session = get_or_create_session_locked(
          chunk_size, config.bitlength, lane_id);
      lane_jobs[lane_id].push_back(
          ScheduledChunk{lane_id, chunk_num, offset, chunk_size, &session});
    }

    std::vector<std::future<void>> tasks;
    tasks.reserve(lane_count);
    for (int lane_id = 0; lane_id < lane_count; ++lane_id) {
      tasks.push_back(std::async(std::launch::async, [&, lane_id]() {
        for (const ScheduledChunk &job : lane_jobs[lane_id]) {
          std::cerr << "[cmpot-adapter-v3] use protocol endpoint="
                    << job.session->endpoint
                    << " role=" << (role_ == Role::Sender ? "sender"
                                                            : "receiver")
                    << " lane=" << job.lane_id << " chunk=" << job.chunk_num
                    << " offset=" << job.offset
                    << " num_cmps=" << job.chunk_size
                    << " bitlength=" << config.bitlength << std::endl;

          std::vector<osuCrypto::block> data(job.chunk_size,
                                             osuCrypto::toBlock(0, 0));
          for (int i = 0; i < job.chunk_size; ++i) {
            data[i] = osuCrypto::toBlock(0, input[job.offset + i]);
          }

          osuCrypto::BitVector local_share(job.chunk_size);
          job.session->protocol->run_shared_bridge(data, local_share,
                                                   config.bitlength,
                                                   worker_threads, false);
          for (int i = 0; i < job.chunk_size; ++i) {
            out_share[job.offset + i] = static_cast<uint8_t>(local_share[i]);
          }
        }
      }));
    }
    for (auto &task : tasks) {
      task.get();
    }
  } catch (const std::exception &e) {
    std::cerr << "[cmpot-adapter] compare_to_shares failed on host "
              << host_ << " base_port=" << base_port_ << " role="
              << (role_ == Role::Sender ? "sender" : "receiver")
              << " num_cmps=" << config.num_cmps
              << " bitlength=" << config.bitlength << " what=" << e.what()
              << std::endl;
    throw;
  }
}

std::string StandaloneCmpOTProtocolAdapter::next_endpoint() {
  const int port = base_port_ + static_cast<int>(call_index_++);
  return host_ + ":" + std::to_string(port);
}

std::string StandaloneCmpOTProtocolAdapter::make_session_key(int chunk_size,
                                                             int bitlength,
                                                             int lane_id) {
  return std::to_string(chunk_size) + ":" + std::to_string(bitlength) + ":" +
         std::to_string(lane_id);
}

StandaloneCmpOTProtocolAdapter::CachedProtocolSession &
StandaloneCmpOTProtocolAdapter::get_or_create_session_locked(int chunk_size,
                                                             int bitlength,
                                                             int lane_id) {
  const std::string key = make_session_key(chunk_size, bitlength, lane_id);
  auto it = sessions_.find(key);
  if (it != sessions_.end()) {
    return it->second;
  }

  CachedProtocolSession session;
  session.endpoint = next_endpoint();
  session.protocol = std::make_unique<cmp1<uint32_t>>(role_, session.endpoint,
                                                     chunk_size, bitlength);
  auto inserted = sessions_.emplace(key, std::move(session));
  return inserted.first->second;
}

