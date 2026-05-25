#pragma once

#include "boost/variant/variant.hpp"
#include "cryptoTools/Common/Timer.h"
#include "utils.h"
#include "coproto/Common/macoro.h"
#include "coproto/Socket/AsioSocket.h"
#include "cryptoTools/Common/BitVector.h"
#include "cryptoTools/Common/block.h"
#include "cryptoTools/Crypto/PRNG.h"
#include "cryptoTools/Crypto/RandomOracle.h"
#include "libOTe/Base/BaseOT.h"
#include "libOTe/TwoChooseOne/Iknp/IknpOtExtReceiver.h"
#include "libOTe/TwoChooseOne/Iknp/IknpOtExtSender.h"
#include "libOTe/NChooseOne/Kkrt/KkrtNcoOtReceiver.h"
#include "libOTe/NChooseOne/Kkrt/KkrtNcoOtSender.h"
#include "libOTe/Vole/Silent/SilentVoleReceiver.h"
#include "libOTe/Vole/Silent/SilentVoleSender.h"
#include "n1not.h"
#include <boost/type_traits/type_with_alignment.hpp>
#include <cstdint>
#include <algorithm>
#include <chrono>
#include <macoro/sync_wait.h>
#include <cstdlib>
#include <array>
#include <numeric>
#include <random>
#include <vector>
#include "coeff.h"

using namespace std;
using namespace osuCrypto;
using namespace coproto;

namespace cmp1_profile {
inline bool enabled() { return std::getenv("OPENCHEETAH_COMPARE_PROFILE") != nullptr; }
}

namespace cmp1_tuning {
inline bool stationary_vole_enabled() {
    return std::getenv("OPENCHEETAH_CMPOT_STATIONARY_VOLE") != nullptr;
}

inline bool fast_perm_hash_enabled() {
    return std::getenv("OPENCHEETAH_CMPOT_FAST_PERM_HASH") != nullptr;
}
}

template<typename T>
class cmp1{
private:
    BitVector bits;
    T *m = nullptr;
    T *s = nullptr;
    T *idx = nullptr;
    T *a = nullptr;
    T *c = nullptr;
    T *w = nullptr;
    BitVector r;
    T* t = nullptr;
    T p;
    
    Role role;
    AsioSocket chl;
    IknpOtExtSender *sender = nullptr;
    IknpOtExtReceiver *recver = nullptr;
    KkrtNcoOtSender *nsender = nullptr;
    KkrtNcoOtReceiver *nrecver = nullptr;
    SilentVoleReceiver<Zp, Zp, MyCoeffCtx> *volereceiver = nullptr;
    SilentVoleSender<Zp, Zp, MyCoeffCtx> *volesender = nullptr;
    PRNG prg;
    int n, ell;
    int numsize_ = 0;
    int sumsize_ = 0;
    int allsize_ = 0;
    int idxsize_ = 0;
    int worker_threads_ = 1;
    long long last_convert_ms_ = 0;
    long long last_ole_ms_ = 0;
    long long last_silent_ms_ = 0;
    long long last_permute_ms_ = 0;
    void initOT();
    void reset_vole();
    void ensure_working_set();
    void reset_working_set();
    void cleanup_working_set();
    void convert_offline(T p, int size);
    void convert_online(T p, int size, BitVector bits, T* output);
    void OLE(T* a1, T* c1);

    void permute(const vector<T> &choice);
    void VOLE();
    
    void oss_offline(vector<T> &pi, vector<T> &pi1);
    void oss_online(vector<T> &pi1, BitVector &res);
    void finalize_output_clear_receiver(T *d, T *index, BitVector &res);
    void finalize_output_shared_placeholder(T *d, T *index, BitVector &local_share);
    void finalize_output_shared_bridge_from_receiver_clear(
        T *d, T *index, BitVector &local_share);
    void pre_sum(int p);
    void get_index(int n, uint32_t ell, BitVector &res);
public:
    cmp1(Role role, string ip, int n, int ell);
    ~cmp1();
    void run(vector<osuCrypto::block> data, BitVector &output, uint32_t ell, int numThreads = 1, bool random = false);
    void run_shared_bridge(vector<osuCrypto::block> data, BitVector &local_share,
                           uint32_t ell, int numThreads = 1,
                           bool random = false);
    void run_shared_bridge_diag(vector<osuCrypto::block> data,
                                BitVector &local_share,
                                std::vector<uint8_t> &diag_clear,
                                std::vector<uint8_t> &diag_chosen,
                                uint32_t ell, int numThreads = 1,
                                bool random = false);
};

template<typename T>
cmp1<T>::cmp1(Role role, string ip, int n, int ell) {
    this->role = role;
    this->n = n;
    this->ell = ell;
    this->numsize_ = n * ell;
    this->sumsize_ = n * (ell + 2);
    this->allsize_ = n * (ell + 2 + ell);
    this->idxsize_ = n * (ell + 1);
    if (const char *env = std::getenv("OPENCHEETAH_CMPOT_MODULUS")) {
        const int parsed = std::atoi(env);
        if (parsed > 2) {
            p = static_cast<T>(parsed);
        } else {
            p = static_cast<T>(getmod(ell));
        }
    } else {
        p = static_cast<T>(getmod(ell));
    }
    Zp::p = p;
    chl = coproto::asioConnect(ip, role == Role::Sender);
    // prg.SetSeed(sysRandomSeed());
    prg.SetSeed(sysRandomSeed());
    initOT();
    ensure_working_set();
}

template<typename T>
cmp1<T>::~cmp1() {
    cleanup_working_set();
    delete sender;
    delete recver;
    delete nsender;
    delete nrecver;
    delete volereceiver;
    delete volesender;
}

template<typename T>
void cmp1<T>::cleanup_working_set() {
    delete[] m;
    delete[] s;
    delete[] idx;
    delete[] a;
    delete[] c;
    delete[] w;
    delete[] t;
    m = nullptr;
    s = nullptr;
    idx = nullptr;
    a = nullptr;
    c = nullptr;
    w = nullptr;
    t = nullptr;
}

template<typename T>
void cmp1<T>::ensure_working_set() {
    if (m == nullptr) {
        m = new T[numsize_]();
    }
    if (s == nullptr) {
        s = new T[sumsize_]();
    }
    if (idx == nullptr) {
        idx = new T[idxsize_]();
    }
    if (a == nullptr) {
        a = new T[allsize_]();
    }
    if (c == nullptr) {
        c = new T[allsize_]();
    }
    if (w == nullptr) {
        w = new T[allsize_]();
    }
    if (t == nullptr) {
        t = new T[numsize_]();
    }
}

template<typename T>
void cmp1<T>::reset_working_set() {
    ensure_working_set();
    std::fill_n(m, numsize_, T{0});
    std::fill_n(s, sumsize_, T{0});
    std::fill_n(idx, idxsize_, T{0});
    std::fill_n(a, allsize_, T{0});
    std::fill_n(c, allsize_, T{0});
    std::fill_n(w, allsize_, T{0});
    std::fill_n(t, numsize_, T{0});
    r.reset(numsize_);
}

template<typename T>
void cmp1<T>::reset_vole() {
    if (cmp1_tuning::stationary_vole_enabled()) {
        if (role == Role::Sender) {
            if (volereceiver != nullptr) {
                return;
            }
            volereceiver = new SilentVoleReceiver<Zp, Zp, MyCoeffCtx>();
            volereceiver->mLpnMultType = DefaultMultType;
            volereceiver->configure(n * (ell + 1), SilentSecType::SemiHonest,
                                    DefaultMultType, SilentBaseType::Base,
                                    SdNoiseDistribution::Stationary);
        } else {
            if (volesender != nullptr) {
                return;
            }
            volesender = new SilentVoleSender<Zp, Zp, MyCoeffCtx>();
            volesender->mLpnMultType = DefaultMultType;
            volesender->configure(n * (ell + 1), SilentSecType::SemiHonest,
                                  DefaultMultType, SilentBaseType::Base,
                                  SdNoiseDistribution::Stationary);
        }
        return;
    }

    delete volereceiver;
    delete volesender;
    volereceiver = nullptr;
    volesender = nullptr;

    if (role == Role::Sender) {
        volereceiver = new SilentVoleReceiver<Zp, Zp, MyCoeffCtx>();
        volereceiver->mLpnMultType = DefaultMultType;
        volereceiver->configure(n * (ell + 1), SilentSecType::SemiHonest,
                                DefaultMultType, SilentBaseType::Base);
    } else {
        volesender = new SilentVoleSender<Zp, Zp, MyCoeffCtx>();
        volesender->mLpnMultType = DefaultMultType;
        volesender->configure(n * (ell + 1), SilentSecType::SemiHonest,
                              DefaultMultType, SilentBaseType::Base);
    }
}

template<typename T>
void cmp1<T>::run(vector<osuCrypto::block> data, BitVector &output, uint32_t ell, int numThreads, bool random) {
    reset_vole();
    worker_threads_ = std::max(1, numThreads);
    if (random)
        prg.get(data.data(), data.size());
    int n = data.size();
    if (n != this->n || static_cast<int>(ell) != this->ell) {
        throw std::runtime_error("cmp1::run expects fixed n/ell per session");
    }

    int numsize = n * ell;
    int allsize = n * (ell + 2 + (ell));
    reset_working_set();

    bits.reset(0);
    for (int i = 0; i < n; ++i) {
        BitVector temp((u8*)data[i].data(), ell);
        for (int j = ell - 1; j >= 0; --j) {
            bits.pushBack(temp[j]);
        }
    }
    
    vector<T> pi(allsize), pi1(allsize);

    Timer timer;
    Timer::timeUnit offline_start, offline_end, online_start, online_end;

    cout << "=====offline start=====" << endl;
    u64 com_off_begin = chl.bytesReceived() + chl.bytesSent();
    offline_start = timer.setTimePoint("offline_start");

    convert_offline(p, numsize);
    oss_offline(pi, pi1);

    offline_end = timer.setTimePoint("offline_end");
    u64 com_off_end = chl.bytesReceived() + chl.bytesSent();
    
    cout << "=====offline end=====" << endl;
    sync_wait(sync(chl, role));
    //==========online===========
    cout << "=====online start=====" << endl;
    u64 com_begin = chl.bytesReceived() + chl.bytesSent();
    online_start = timer.setTimePoint("online_start");

    convert_online(p, numsize, bits, m);
    pre_sum(p);

    if (role == Role::Sender) {
        get_index(n, ell, output);
    }
    oss_online(pi1, output);

    online_end = timer.setTimePoint("online_end");

    cout << "=====online end=====" << endl;
}

template<typename T>
void cmp1<T>::run_shared_bridge(vector<osuCrypto::block> data, BitVector &local_share,
                                uint32_t ell, int numThreads, bool random) {
    using clock = std::chrono::steady_clock;
    const bool profile_enabled = cmp1_profile::enabled();
    const auto offline_begin_tp = clock::now();
    last_convert_ms_ = 0;
    last_ole_ms_ = 0;
    last_silent_ms_ = 0;
    last_permute_ms_ = 0;
    reset_vole();
    worker_threads_ = std::max(1, numThreads);
    if (random)
        prg.get(data.data(), data.size());
    int n = data.size();
    if (n != this->n || static_cast<int>(ell) != this->ell) {
        throw std::runtime_error("cmp1::run_shared_bridge expects fixed n/ell per session");
    }

    int numsize = n * ell;
    int allsize = n * (ell + 2 + (ell));
    reset_working_set();

    bits.reset(0);
    for (int i = 0; i < n; ++i) {
        BitVector temp((u8*)data[i].data(), ell);
        for (int j = ell - 1; j >= 0; --j) {
            bits.pushBack(temp[j]);
        }
    }

    vector<T> pi(allsize), pi1(allsize);

    cout << "=====offline start (shared bridge)=====" << endl;
    cerr << "[cmp1] role=" << (role == Role::Sender ? "sender" : "receiver")
         << " offline convert_offline begin" << endl;
    const auto convert_begin_tp = clock::now();
    convert_offline(p, numsize);
    const auto convert_end_tp = clock::now();
    last_convert_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
                           convert_end_tp - convert_begin_tp)
                           .count();
    cerr << "[cmp1] role=" << (role == Role::Sender ? "sender" : "receiver")
         << " offline convert_offline done" << endl;
    cerr << "[cmp1] role=" << (role == Role::Sender ? "sender" : "receiver")
         << " offline oss_offline begin" << endl;
    oss_offline(pi, pi1);
    cerr << "[cmp1] role=" << (role == Role::Sender ? "sender" : "receiver")
         << " offline oss_offline done" << endl;
    cout << "=====offline end (shared bridge)=====" << endl;
    const auto offline_end_tp = clock::now();

    sync_wait(sync(chl, role));

    cout << "=====online start (shared bridge)=====" << endl;
    const auto online_begin_tp = clock::now();
    convert_online(p, numsize, bits, m);
    pre_sum(p);
    if (role == Role::Sender) {
        BitVector chosen;
        chosen.reset(n);
        get_index(n, ell, chosen);
    }

    int ell2 = ell + 2;
    int ellh = ell + 1;
    int single = ell + 1 + ellh;
    int sumsize2 = n * ell2, halfsize = n * ellh;
    T* d = new T[halfsize]();
    T* index = new T[halfsize];
    coproto::span<T> dp(d, halfsize), ip(index, halfsize);

    if (role == Role::Sender) {
        T* a2 = new T[n * single];
        T* w2 = new T[n * single];
        T* s2 = new T[n * (ell + 2)];
        coproto::span<T> a2p(a2, n * single);
        coproto::span<T> w2p(w2, n * single);
        coproto::span<T> s2p(s2, n * (ell + 2));
        sync_wait(chl.recv(a2p));
        sync_wait(chl.recv(w2p));
        sync_wait(chl.recv(s2p));

        T* Y = new T[sumsize2]();
        coproto::span<T> Yp(Y, sumsize2);
        sync_wait(chl.recv(Yp));

        int tmpi, tmphi, tmpsi;
        for (int i = 0; i < n; ++i) {
            int firstj = ell + 1 + ell;
            tmpi = i * ell2;
            tmphi = i * (ell + 1);
            tmpsi = i * single;
            for (int j = 0; j < ell + 1; ++j) {
                if (idx[tmphi + j] != ell + 1) {
                    auto tmpsij = tmpsi + idx[tmphi + j];
                    auto tmpij = tmpi + idx[tmphi + j];

                    index[tmphi + j] = pi1[tmpsi + idx[tmphi + j]];
                    d[tmphi + j] = ((a[tmpsij] * (s[tmpij] + Y[tmpij]) % p) % p +
                                    p - w[tmpsi + pi1[tmpsij]]) % p;
                } else {
                    firstj = min(firstj, j);

                    auto tmpsij = tmpsi + j - firstj + ell + 1;
                    auto tmpij = tmpi + ell2 - 1;

                    index[tmphi + j] = pi1[tmpsij];
                    d[tmphi + j] = ((a[tmpsij] * ((s[tmpij] + Y[tmpij]) % p)) % p +
                                    p - w[tmpsi + pi1[tmpsij]]) % p;
                }
            }
        }
        sync_wait(chl.send(dp));
        sync_wait(chl.send(ip));
        delete[] Y;
        delete[] a2;
        delete[] w2;
        delete[] s2;
    } else {
        coproto::span<T> a2p(a, n * single);
        coproto::span<T> w2p(w, n * single);
        coproto::span<T> s2p(s, n * (ell + 2));
        sync_wait(chl.send(a2p));
        sync_wait(chl.send(w2p));
        sync_wait(chl.send(s2p));
        for (int i = 0; i < n; ++i) {
            int tmpi = i * ell2;
            int tmpa = i * single;
            for (int j = 0; j < ell + 2; ++j) {
                s[tmpi + j] = (s[tmpi + j] + a[tmpa + j]) % p;
            }
        }
        coproto::span<T> sp(s, sumsize2);
        sync_wait(chl.send(sp));

        sync_wait(chl.recv(dp));
        sync_wait(chl.recv(ip));
    }

    finalize_output_shared_bridge_from_receiver_clear(d, index, local_share);
    cout << "=====online end (shared bridge)=====" << endl;
    const auto online_end_tp = clock::now();
    if (profile_enabled) {
        const auto offline_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    offline_end_tp - offline_begin_tp)
                                    .count();
        const auto online_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   online_end_tp - online_begin_tp)
                                   .count();
        std::cerr << "[cmp1-profile] role="
                  << (role == Role::Sender ? "sender" : "receiver")
                  << " n=" << n
                  << " ell=" << ell
                  << " convert_ms=" << last_convert_ms_
                  << " ole_ms=" << last_ole_ms_
                  << " silent_ms=" << last_silent_ms_
                  << " permute_ms=" << last_permute_ms_
                  << " offline_ms=" << offline_ms
                  << " online_ms=" << online_ms << std::endl;
    }
    delete[] d;
    delete[] index;
}

template<typename T>
void cmp1<T>::run_shared_bridge_diag(vector<osuCrypto::block> data,
                                     BitVector &local_share,
                                     std::vector<uint8_t> &diag_clear,
                                     std::vector<uint8_t> &diag_chosen,
                                     uint32_t ell, int numThreads,
                                     bool random) {
    reset_vole();
    worker_threads_ = std::max(1, numThreads);
    if (random)
        prg.get(data.data(), data.size());
    int n = data.size();
    if (n != this->n || static_cast<int>(ell) != this->ell) {
        throw std::runtime_error("cmp1::run_shared_bridge_diag expects fixed n/ell per session");
    }

    int numsize = n * ell;
    int allsize = n * (ell + 2 + ell);
    reset_working_set();

    bits.reset(0);
    for (int i = 0; i < n; ++i) {
        BitVector temp((u8*)data[i].data(), ell);
        for (int j = ell - 1; j >= 0; --j) {
            bits.pushBack(temp[j]);
        }
    }

    vector<T> pi(allsize), pi1(allsize);
    convert_offline(p, numsize);
    oss_offline(pi, pi1);
    sync_wait(sync(chl, role));

    convert_online(p, numsize, bits, m);
    pre_sum(p);

    BitVector chosen;
    if (role == Role::Sender) {
        chosen.reset(n);
        get_index(n, ell, chosen);
    }

    int ell2 = ell + 2;
    int ellh = ell + 1;
    int single = ell + 1 + ellh;
    int sumsize2 = n * ell2, halfsize = n * ellh;
    T* d = new T[halfsize]();
    T* index = new T[halfsize];
    coproto::span<T> dp(d, halfsize), ip(index, halfsize);

    if (role == Role::Sender) {
        T* a2 = new T[n * single];
        T* w2 = new T[n * single];
        T* s2 = new T[n * (ell + 2)];
        coproto::span<T> a2p(a2, n * single);
        coproto::span<T> w2p(w2, n * single);
        coproto::span<T> s2p(s2, n * (ell + 2));
        sync_wait(chl.recv(a2p));
        sync_wait(chl.recv(w2p));
        sync_wait(chl.recv(s2p));

        T* Y = new T[sumsize2]();
        coproto::span<T> Yp(Y, sumsize2);
        sync_wait(chl.recv(Yp));

        for (int i = 0; i < n; ++i) {
            int firstj = ell + 1 + ell;
            const int tmpi = i * ell2;
            const int tmphi = i * (ell + 1);
            const int tmpsi = i * single;
            for (int j = 0; j < ell + 1; ++j) {
                if (idx[tmphi + j] != ell + 1) {
                    auto tmpsij = tmpsi + idx[tmphi + j];
                    auto tmpij = tmpi + idx[tmphi + j];
                    index[tmphi + j] = pi1[tmpsij];
                    d[tmphi + j] = ((a[tmpsij] * (s[tmpij] + Y[tmpij]) % p) % p +
                                    p - w[tmpsi + pi1[tmpsij]]) % p;
                } else {
                    firstj = min(firstj, j);
                    auto tmpsij = tmpsi + j - firstj + ell + 1;
                    auto tmpij = tmpi + ell2 - 1;
                    index[tmphi + j] = pi1[tmpsij];
                    d[tmphi + j] = ((a[tmpsij] * ((s[tmpij] + Y[tmpij]) % p)) % p +
                                    p - w[tmpsi + pi1[tmpsij]]) % p;
                }
            }
        }
        sync_wait(chl.send(dp));
        sync_wait(chl.send(ip));
        delete[] Y;
        delete[] a2;
        delete[] w2;
        delete[] s2;
    } else {
        coproto::span<T> a2p(a, n * single);
        coproto::span<T> w2p(w, n * single);
        coproto::span<T> s2p(s, n * (ell + 2));
        sync_wait(chl.send(a2p));
        sync_wait(chl.send(w2p));
        sync_wait(chl.send(s2p));
        for (int i = 0; i < n; ++i) {
            int tmpi = i * ell2;
            int tmpa = i * single;
            for (int j = 0; j < ell + 2; ++j) {
                s[tmpi + j] = (s[tmpi + j] + a[tmpa + j]) % p;
            }
        }
        coproto::span<T> sp(s, sumsize2);
        sync_wait(chl.send(sp));
        sync_wait(chl.recv(dp));
        sync_wait(chl.recv(ip));
    }

    diag_clear.clear();
    diag_chosen.assign(n, 0);
    if (role == Role::Receiver) {
        BitVector clear_res;
        finalize_output_clear_receiver(d, index, clear_res);
        diag_clear.assign(n, 0);
        for (int i = 0; i < n; ++i) {
            diag_clear[i] = static_cast<uint8_t>(clear_res[i]);
        }

        BitVector sender_share(n);
        local_share.reset(n);
        local_share.randomize(prg);
        for (int i = 0; i < n; ++i) {
            sender_share[i] = clear_res[i] ^ local_share[i];
        }
        sync_wait(chl.send(sender_share));

        std::vector<uint16_t> chosen_wire(n, 0);
        coproto::span<uint16_t> chosen_span(chosen_wire.data(), chosen_wire.size());
        sync_wait(chl.recv(chosen_span));
        for (int i = 0; i < n; ++i) { diag_chosen[i] = static_cast<uint8_t>(chosen_wire[i]); }
    } else {
        sync_wait(chl.recv(local_share));
        std::vector<uint16_t> chosen_wire(n, 0);
        for (int i = 0; i < n; ++i) {
            diag_chosen[i] = static_cast<uint8_t>(chosen[i]);
            chosen_wire[i] = static_cast<uint16_t>(diag_chosen[i]);
        }
        coproto::span<uint16_t> chosen_span(chosen_wire.data(), chosen_wire.size());
        sync_wait(chl.send(chosen_span));
    }

    delete[] d;
    delete[] index;
}

template<typename T>
void cmp1<T>::pre_sum(int p) {
    int ell2 = ell + 2;
    if (role == Role::Sender) {
        for (int i = 0; i < n; ++i) {
            int tmpi = i * ell2;
            int tmpii = i * ell;
            int pres = m[tmpii];
            s[tmpi] = (1 - pres + p) % p;
            for (int j = 1; j < ell; ++j) {
                s[tmpi + j] = (pres + 1 - m[tmpii+j] + p) % p;
                pres = (pres + m[tmpii+j]) % p;
            }
            s[tmpi + ell] = (pres + 1) % p;
            s[tmpi + ell + 1] = 1;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            int tmpi = i * ell2;
            int tmpii = i * ell;
            auto pres = m[tmpii];
            s[tmpi] = (p - pres) % p;
            for (int j = 1; j < ell; ++j) {
                s[tmpi + j] = (pres + p - m[tmpii+j]) % p;
                pres = (pres + m[tmpii+j]) % p;
            }
            s[tmpi + ell] = (pres - 1 + p) % p;
            s[tmpi + ell + 1] = 1;
        }
    }
}

// Pick a random query bit per comparison and record matching positions.
template<typename T>
void cmp1<T>::get_index(int n, uint32_t ell, BitVector &res) {
    std::vector<int> debug_indices;
    bool enable_debug = false;
    if (const char *env = std::getenv("OPENCHEETAH_CMPOT_INDEX_DEBUG_IDXS")) {
        std::stringstream ss(env);
        std::string token;
        while (std::getline(ss, token, ',')) {
            if (!token.empty()) {
                debug_indices.push_back(std::stoi(token));
            }
        }
        enable_debug = !debug_indices.empty();
    }
    for (int i = 0; i < n; ++i) {
        // int cnt = 0;
        int tmp_i = i * ell;
        int tmp_ii = i * (ell + 1);
        int mxii = tmp_ii + (ell + 1);
        // for (int j = tmp_i; j < tmp_i + ell; ++j) {
        //     cnt += bits[j];
        // }
        // if (cnt*2 >= ell+1) {
        //     res[i] = 0;
        // } else {
        //     res[i] = 1;
        // }
        uint8_t randomchoose = prg.get<uint8_t>() % 2;
        res[i] = randomchoose;
        for (int j = 0; j < ell; ++j) {
            if (bits[tmp_i + j] == res[i]) {
                idx[tmp_ii++] = j;
            }
        }
        while (tmp_ii < mxii) {
            idx[tmp_ii++] = ell + 1;
        }
        if (enable_debug) {
            bool debug_this_i = false;
            for (int idx_i : debug_indices) {
                if (idx_i == i) {
                    debug_this_i = true;
                    break;
                }
            }
            if (debug_this_i) {
                std::cerr << "[cmp1-index-debug] i=" << i
                          << " chosen=" << static_cast<int>(res[i])
                          << " bits=";
                for (uint32_t j = 0; j < ell; ++j) {
                    std::cerr << static_cast<int>(bits[tmp_i + j]);
                }
                std::cerr << " idxs=";
                for (uint32_t j = 0; j < ell + 1; ++j) {
                    std::cerr << static_cast<unsigned long long>(idx[i * (ell + 1) + j]);
                    if (j + 1 != ell + 1) {
                        std::cerr << ",";
                    }
                }
                std::cerr << std::endl;
            }
        }

    }
}

template<typename T>
void cmp1<T>::initOT() {
    bool maliciousSecure = false;
    uint64_t statSecParam = 40;
    uint64_t inputBitCount = log2(ell+2+ell) + 1;
    if (role == Role::Sender) {
        this->sender = new IknpOtExtSender();

        DefaultBaseOT base;
        BitVector bv(sender->baseOtCount());
        std::vector<osuCrypto::block> base_msg(sender->baseOtCount());

        bv.randomize(prg);
        cp::sync_wait(base.receive(bv, base_msg, prg, chl));
        sender->setBaseOts(base_msg, bv);

        this->volereceiver = new SilentVoleReceiver<Zp, Zp, MyCoeffCtx>();
        volereceiver->mLpnMultType = DefaultMultType;
        volereceiver->configure(n * (ell + 1), SilentSecType::SemiHonest,
                                DefaultMultType, SilentBaseType::Base);

        nrecver = new KkrtNcoOtReceiver;
        nrecver->configure(maliciousSecure, statSecParam, inputBitCount);
        sync_wait(nrecver->genBaseOts(prg, chl));
    } else {
        this->recver = new IknpOtExtReceiver();
        DefaultBaseOT base;
        std::vector<std::array<osuCrypto::block, 2>> base_msg(recver->baseOtCount());
        cp::sync_wait(base.send(base_msg, prg, chl));

        recver->setBaseOts(base_msg);

        this->volesender = new SilentVoleSender<Zp, Zp, MyCoeffCtx>();
        volesender->mLpnMultType = DefaultMultType;
        volesender->configure(n * (ell + 1), SilentSecType::SemiHonest,
                              DefaultMultType, SilentBaseType::Base);

        nsender = new KkrtNcoOtSender();
        nsender->configure(maliciousSecure, statSecParam, inputBitCount);

        sync_wait(nsender->genBaseOts(prg, chl));
    }
}


template<typename T>
void cmp1<T>::convert_offline(T p, int size) {
    r.randomize(prg);
    if (role == Role::Sender) {
        T *pad = new T[2*size];
        coproto::span<T> pat(pad, 2*size);
        prg.get(t, size);
        for (int i = 0; i < size; ++i) {
            t[i] %= p;
        }
        std::vector<std::array<osuCrypto::block, 2>> data(size);
        sync_wait(sender->send(data, prg, chl));

#pragma omp parallel for if(worker_threads_ > 1) num_threads(worker_threads_) schedule(static)
        for (int64_t i = 0; i < size; ++i) {
            pat[2*i] = *(T*)(data[i][0].data()) ^ ((t[i] - r[i] + p) % p);
            pat[2*i+1] = *(T*)(data[i][1].data()) ^ ((t[i] - 1 + r[i] + p) % p);
        }

        sync_wait(chl.send(pat));
        delete[] pad;
    } else {
        vector<osuCrypto::block> data(size);
        sync_wait(recver->receive(r, data, prg, chl));
    
        T *pad = new T[2*size];
        coproto::span<T> pat(pad, 2 * size);
        sync_wait(chl.recv(pat));

#pragma omp parallel for if(worker_threads_ > 1) num_threads(worker_threads_) schedule(static)
        for (int i = 0; i < size; ++i) {
            t[i] = (p - (*(T*)data[i].data() ^ pat[2*i+r[i]])) % p;
        }
        delete[] pad;
    }
}

template<typename T>
void cmp1<T>::convert_online(T p, int size, BitVector bits, T* output) {
    BitVector w(size), tmp(size);

    for (int i = 0; i < size; ++i) {
        w[i] = bits[i] ^ r[i];
    }

    if (role == Role::Sender) {
        sync_wait(chl.send(w));
        sync_wait(chl.recv(tmp));
#pragma omp parallel for if(worker_threads_ > 1) num_threads(worker_threads_) schedule(static)
        for (int i = 0; i < size; ++i) {
            w[i] = w[i] ^ tmp[i];
            output[i] = ((T)w[i] + t[i] - ((2*w[i]*t[i]) % p) + p) % p;
        }
    } else {
        sync_wait(chl.recv(tmp));
        sync_wait(chl.send(w));
#pragma omp parallel for if(worker_threads_ > 1) num_threads(worker_threads_) schedule(static)
        for (int i = 0; i < size; ++i) {
            output[i] = (t[i] - ((2*(w[i] ^ tmp[i]) * t[i]) % p) + p) % p;
        }
    }
}

template<typename T>
void cmp1<T>::OLE(T* a1, T* c1) {
    int ellp = log2(ell)+1;

    int ell2 = ell+1;
    int numOTs = n * ell2 * ellp;
    int numsize = n * ell2;
    prg.get<T>(a1, numsize);
    for (int i = 0; i < numsize; ++i) {
        a1[i] = a1[i] % p;
        if (role == Role::Sender && a1[i] == 0) {
            do {
                prg.get<T>(a1+i, 1);
                a1[i] = a1[i] % p;
            } while (a1[i] == 0);
        }
    }
    if (role == Role::Sender) {
        T *r = new T[numOTs];
        prg.get<T>(r, numOTs);
        for (int i = 0; i < numOTs; ++i) {
            r[i] = r[i] % p;
        }
        std::vector<std::array<osuCrypto::block, 2>> messages(numOTs);
        T *pad = new T[numOTs * 2]();
        sync_wait(sender->send(messages, prg, chl));

        //#pragma omp parallel for
        for (int i = 0; i < numOTs; ++i) {
            int tmpi = i / ellp;
            int tti = i % ellp;
            pad[2*i] = *(T*)messages[i].data() ^ r[i];
            pad[2*i+1] = *(T*)messages[i].data() ^ (uint8_t)(((uint16_t)(a1[tmpi]) * (1 << (i%ellp)) + r[i]) % p);
            c1[tmpi] = (c1[tmpi] + p - r[i]) % p;
        }
        coproto::span<T> pat(pad, numOTs*2);
        sync_wait(chl.send(pat));
        delete[] pad;
        delete[] r;
    } else {
        BitVector choice;
        vector<osuCrypto::block> message(numOTs);
        T *pad = new T[numOTs*2]();
        // choice.reserve(numOTs);
        for (int i = 0; i < numsize; ++i) {
            for (int bit = 0; bit < ellp; ++bit) {
                const uint8_t bit_value =
                    static_cast<uint8_t>((a1[i] >> bit) & T{1});
                choice.append(&bit_value, 1);
            }
        }
        sync_wait(recver->receive(choice, message, prg, chl));
        coproto::span<T> pat(pad, numOTs*2);
        sync_wait(chl.recv(pat));

        //#pragma omp parallel for
        for (int i = 0; i < numOTs; ++i) {
            int tmpi = i/ellp;
            c1[tmpi] = (c1[tmpi] + (*(T*)message[i].data() ^ pat[2*i+choice[i]])) % p;
        }
        delete[] pad;
    }
}

template<typename T>
void cmp1<T>::permute(const vector<T> &pi) {
    using clock = std::chrono::steady_clock;
    const bool profile_enabled = cmp1_profile::enabled();
    const bool fast_perm_hash = cmp1_tuning::fast_perm_hash_enabled();
    constexpr std::size_t kkrt_width = 4;
    auto phase_ms = [](const clock::time_point &begin_tp,
                       const clock::time_point &end_tp) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   end_tp - begin_tp)
            .count();
    };
    if (role == Role::Sender) {
        int inum = ell + 2 + (ell);
        int sumsize = static_cast<int>(pi.size());
        Matrix<T> messages(sumsize, ell+2+(ell));
        vector<osuCrypto::block> message(sumsize);
        int thread_count = std::max(1, worker_threads_);
        if (thread_count > sumsize) {
            thread_count = sumsize;
        }
        vector<int> offsets(thread_count + 1, 0);
        for (int t_idx = 0; t_idx < thread_count; ++t_idx) {
            offsets[t_idx + 1] = ((t_idx + 1) * sumsize) / thread_count;
        }
        // one out of n

        const auto init_begin_tp = clock::now();
        std::vector<std::unique_ptr<NcoOtExtReceiver>> recv_exts;
        recv_exts.reserve(thread_count);
        for (int t_idx = 0; t_idx < thread_count; ++t_idx) {
            recv_exts.emplace_back(nrecver->split());
            sync_wait(recv_exts.back()->init(offsets[t_idx + 1] - offsets[t_idx], prg, chl));
        }
        const auto init_end_tp = clock::now();

        const auto encode_begin_tp = clock::now();
        #pragma omp parallel for if(thread_count > 1) num_threads(thread_count) schedule(static)
        for(int t_idx = 0; t_idx < thread_count; ++t_idx) {
            auto *recv_impl =
                static_cast<KkrtNcoOtReceiver *>(recv_exts[t_idx].get());
            std::vector<std::array<osuCrypto::block, kkrt_width>> codebook(inum);
            for (int choice = 0; choice < inum; ++choice) {
                osuCrypto::block word = ZeroBlock;
                memcpy(&word, &choice, recv_impl->mInputByteCount);
                std::array<osuCrypto::block, kkrt_width> input_words{word, word, word, word};
                recv_impl->mMultiKeyAES.ecbEncNBlocks(input_words.data(),
                                                     codebook[choice].data());
                for (std::size_t lane = 0; lane < kkrt_width; ++lane) {
                    codebook[choice][lane] = codebook[choice][lane] ^ word;
                }
            }
            for (int i = offsets[t_idx]; i < offsets[t_idx + 1]; ++i) {
                const int local_i = i - offsets[t_idx];
                const int choice = static_cast<int>(pi[i]);
                osuCrypto::block *t0Val = recv_impl->mT0.data() +
                               recv_impl->mT0.stride() * local_i;
                osuCrypto::block *t1Val = recv_impl->mT1->data() +
                               recv_impl->mT0.stride() * local_i;
                const auto &code = codebook[choice];
                for (std::size_t lane = 0; lane < kkrt_width; ++lane) {
                    t1Val[lane] = code[lane] ^ t0Val[lane] ^ t1Val[lane];
                }

                if (fast_perm_hash) {
                    std::array<osuCrypto::block, kkrt_width> hashed_blocks;
                    osuCrypto::mAesFixedKey.hashBlocks(
                        t0Val, recv_impl->mT0.stride(), hashed_blocks.data());
                    auto folded = hashed_blocks[0] ^ hashed_blocks[1] ^
                                  hashed_blocks[2] ^ hashed_blocks[3];
                    memcpy(message.data() + i, &folded, sizeof(T));
                } else {
                    RandomOracle sha(sizeof(T));
                    sha.Update(reinterpret_cast<u8 *>(t0Val),
                               recv_impl->mT0.stride() * sizeof(osuCrypto::block));
                    sha.Final(reinterpret_cast<u8 *>(message.data() + i));
                }
            }
        }
        const auto encode_end_tp = clock::now();

        const auto corr_begin_tp = clock::now();
        for (int t_idx = 0; t_idx < thread_count; ++t_idx) {
            sync_wait(recv_exts[t_idx]->sendCorrection(
                chl, offsets[t_idx + 1] - offsets[t_idx]));
        }
        const auto corr_end_tp = clock::now();

        const auto recv_begin_tp = clock::now();
        sync_wait(chl.recv(messages));
        const auto recv_end_tp = clock::now();

        const auto finalize_begin_tp = clock::now();
        #pragma omp parallel for if(worker_threads_ > 1) num_threads(worker_threads_) schedule(static)
        for (int i = 0; i < sumsize; ++i) {
            int tmpi = (i / inum);
            tmpi *= inum;
            w[i] = (c[tmpi + pi[i]] + (*(T*)message[i].data() ^ messages(i, pi[i]))) % p;
        }
        const auto finalize_end_tp = clock::now();

        if (profile_enabled) {
            cerr << "[cmp1-permute] role=sender n=" << n
                 << " inum=" << inum
                 << " sumsize=" << sumsize
                 << " workers=" << thread_count
                 << " fast_hash=" << (fast_perm_hash ? 1 : 0)
                 << " init_ms=" << phase_ms(init_begin_tp, init_end_tp)
                 << " encode_ms=" << phase_ms(encode_begin_tp, encode_end_tp)
                 << " correction_ms=" << phase_ms(corr_begin_tp, corr_end_tp)
                 << " recv_ms=" << phase_ms(recv_begin_tp, recv_end_tp)
                 << " finalize_ms=" << phase_ms(finalize_begin_tp, finalize_end_tp)
                 << endl;
        }

    } else {
        int inum = ell + 2 + (ell);
        int sumsize = n * inum;
        int thread_count = std::max(1, worker_threads_);
        if (thread_count > sumsize) {
            thread_count = sumsize;
        }
        vector<int> offsets(thread_count + 1, 0);
        for (int t_idx = 0; t_idx < thread_count; ++t_idx) {
            offsets[t_idx + 1] = ((t_idx + 1) * sumsize) / thread_count;
        }
        const auto sample_begin_tp = clock::now();
        prg.get<T>(w, sumsize);
        for (int i = 0; i < sumsize; ++i) {
            w[i] = w[i] % p;
        }
        const auto sample_end_tp = clock::now();
        Matrix<T> messages(sumsize, inum);
        
        const auto init_begin_tp = clock::now();
        std::vector<std::unique_ptr<NcoOtExtSender>> send_exts;
        send_exts.reserve(thread_count);
        for (int t_idx = 0; t_idx < thread_count; ++t_idx) {
            send_exts.emplace_back(nsender->split());
            sync_wait(send_exts.back()->init(offsets[t_idx + 1] - offsets[t_idx], prg, chl));
        }
        const auto init_end_tp = clock::now();

        const auto corr_begin_tp = clock::now();
        for (int t_idx = 0; t_idx < thread_count; ++t_idx) {
            sync_wait(send_exts[t_idx]->recvCorrection(
                chl, offsets[t_idx + 1] - offsets[t_idx]));
        }
        const auto corr_end_tp = clock::now();

        const auto encode_begin_tp = clock::now();
        #pragma omp parallel for if(thread_count > 1) num_threads(thread_count) schedule(static)
        for (int t_idx = 0; t_idx < thread_count; ++t_idx) {
            auto *send_impl =
                static_cast<KkrtNcoOtSender *>(send_exts[t_idx].get());
            std::vector<std::array<osuCrypto::block, kkrt_width>> codebook(inum);
            for (int choice = 0; choice < inum; ++choice) {
                osuCrypto::block word = ZeroBlock;
                memcpy(&word, &choice, send_impl->mInputByteCount);
                std::array<osuCrypto::block, kkrt_width> input_words{word, word, word, word};
                send_impl->mMultiKeyAES.ecbEncNBlocks(input_words.data(),
                                                     codebook[choice].data());
                for (std::size_t lane = 0; lane < kkrt_width; ++lane) {
                    codebook[choice][lane] = codebook[choice][lane] ^ word;
                }
            }
            for (int i = offsets[t_idx]; i < offsets[t_idx + 1]; ++i) {
                int tmpi = i / inum;
                tmpi *= inum;
                const int local_i = i - offsets[t_idx];
                auto *corVal = send_impl->mCorrectionVals.data() +
                               local_i * send_impl->mCorrectionVals.stride();
                auto *tVal = send_impl->mT.data() +
                             local_i * send_impl->mT.stride();
                if (fast_perm_hash) {
                    constexpr int kHashBatch = 8;
                    for (int j = 0; j < inum; j += kHashBatch) {
                        const int batch = std::min(kHashBatch, inum - j);
                        std::array<osuCrypto::block, kHashBatch * kkrt_width>
                            hash_input_batch;
                        std::array<osuCrypto::block, kHashBatch * kkrt_width>
                            hash_output_batch;
                        for (int b = 0; b < batch; ++b) {
                            const auto &codeword = codebook[j + b];
                            for (std::size_t lane = 0; lane < kkrt_width; ++lane) {
                                hash_input_batch[b * kkrt_width + lane] =
                                    tVal[lane] ^
                                    ((corVal[lane] ^ codeword[lane]) &
                                     send_impl->mChoiceBlks[lane]);
                            }
                        }
                        osuCrypto::mAesFixedKey.hashBlocks(
                            hash_input_batch.data(), batch * kkrt_width,
                            hash_output_batch.data());
                        for (int b = 0; b < batch; ++b) {
                            auto folded = hash_output_batch[b * kkrt_width + 0] ^
                                          hash_output_batch[b * kkrt_width + 1] ^
                                          hash_output_batch[b * kkrt_width + 2] ^
                                          hash_output_batch[b * kkrt_width + 3];
                            T encoded_value = 0;
                            memcpy(&encoded_value, &folded, sizeof(T));
                            T tmpv = (c[tmpi + (j + b)] + p - w[i]) % p;
                            messages(i, j + b) = encoded_value ^ tmpv;
                        }
                    }
                } else {
                    for (int j = 0; j < inum; ++j) {
                        T tmpv = (c[tmpi+j] + p - w[i])  % p;
                        std::array<osuCrypto::block, kkrt_width> hashed_input;
                        const auto &codeword = codebook[j];
                        for (std::size_t lane = 0; lane < kkrt_width; ++lane) {
                            hashed_input[lane] =
                                tVal[lane] ^
                                ((corVal[lane] ^ codeword[lane]) &
                                 send_impl->mChoiceBlks[lane]);
                        }
                        T encoded_value = 0;
                        RandomOracle sha(sizeof(T));
                        sha.Update(reinterpret_cast<u8 *>(hashed_input.data()),
                                   send_impl->mT.stride() * sizeof(osuCrypto::block));
                        sha.Final(reinterpret_cast<u8 *>(&encoded_value));
                        messages(i, j) = encoded_value ^ tmpv;
                    }
                }
            }
        }
        const auto encode_end_tp = clock::now();

        const auto send_begin_tp = clock::now();
        sync_wait(chl.send(messages));
        const auto send_end_tp = clock::now();

        if (profile_enabled) {
            cerr << "[cmp1-permute] role=receiver n=" << n
                 << " inum=" << inum
                 << " sumsize=" << sumsize
                 << " workers=" << thread_count
                 << " fast_hash=" << (fast_perm_hash ? 1 : 0)
                 << " sample_ms=" << phase_ms(sample_begin_tp, sample_end_tp)
                 << " init_ms=" << phase_ms(init_begin_tp, init_end_tp)
                 << " correction_ms=" << phase_ms(corr_begin_tp, corr_end_tp)
                 << " encode_ms=" << phase_ms(encode_begin_tp, encode_end_tp)
                 << " send_ms=" << phase_ms(send_begin_tp, send_end_tp)
                 << endl;
        }

    }
}


template<typename T>
void cmp1<T>::oss_offline(vector<T> &pi, vector<T> &pi1) {
    using clock = std::chrono::steady_clock;
    const bool profile_enabled = cmp1_profile::enabled();
    // Integration note:
    // This offline phase is a good candidate to be lifted into a reusable
    // caller-managed preprocessing step for OpenCheetah. The later integration
    // should preserve this structure instead of re-embedding everything into
    // a monolithic run() call.
    int ell2 = ell+1;
    int ellh = ell+1;
    int numVole = n * ellh;
    int single = ell2+ellh;
    T *a1 = new T[n*(ell2)]();
    T *c1 = new T[n*(ell2)]();
    if (role == Role::Sender) {
        pi.resize(n *single), pi1.resize(n*single);
        std::mt19937 perm_gen(static_cast<uint32_t>(prg.get<u64>()));
        //#pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            int tmpi = i * single;
            int tmpii = tmpi + single;
            std::iota(pi.begin() + tmpi, pi.begin() + tmpii, 0);
            std::shuffle(pi.begin() + tmpi, pi.begin() + tmpii, perm_gen);
            for (int j = 0; j < single; ++j) {
                pi1[tmpi+pi[tmpi+j]] = j;
            }
        }
    }

    cerr << "[cmp1] role=" << (role == Role::Sender ? "sender" : "receiver")
         << " oss_offline OLE begin" << endl;
    const auto ole_begin_tp = clock::now();
    OLE(a1, c1);
    const auto ole_end_tp = clock::now();
    cerr << "[cmp1] role=" << (role == Role::Sender ? "sender" : "receiver")
         << " oss_offline OLE done" << endl;

    if (role == Role::Sender) {
        // Silent VOLE may generate zero values; we mask them away below.
        AlignedUnVector<Zp> a2(numVole), c2(numVole);
        cerr << "[cmp1] role=sender oss_offline silentReceive begin" << endl;
        const auto silent_begin_tp = clock::now();
        sync_wait(volereceiver->silentReceive(a2, c2, prg, chl));
        const auto silent_end_tp = clock::now();
        cerr << "[cmp1] role=sender oss_offline silentReceive done" << endl;

        vector<T> ap(numVole);
        prg.get<T>(ap.data(), numVole);
        for (int i = 0; i < numVole; ++i) {
            ap[i] = ap[i] % p;
            if (ap[i] == 0) {
                do {
                    prg.get<T>(ap.data()+i, 1);
                    ap[i] = ap[i] % p;
                } while (ap[i] == 0);
            }
            a2[i].value = (p - ap[i] + a2[i].value) % p;
        }
        cerr << "[cmp1] role=sender oss_offline send adjusted a2 begin" << endl;
        sync_wait(chl.send(a2));
        cerr << "[cmp1] role=sender oss_offline send adjusted a2 done" << endl;

#pragma omp parallel for if(worker_threads_ > 1) num_threads(worker_threads_) schedule(static)
        for (int i = 0; i < n; ++i) {
            memcpy(a+i*single, a1+i*(ell+1), ell2);
            memcpy(c+i*single, c1+i*(ell+1), ell2);
            memcpy(a+i*single+ell2, &ap[i*ellh], ellh);
            memcpy(c+i*single+ell2, &c2[i*ellh], ellh);
        }
        if (profile_enabled) {
            last_ole_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
                               ole_end_tp - ole_begin_tp)
                               .count();
            last_silent_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  silent_end_tp - silent_begin_tp)
                                  .count();
        }
    } else {
        AlignedUnVector<Zp> ap(numVole), c2(numVole);
        T a2_v = prg.get<T>();
        while (a2_v % p == 0) {
            a2_v = prg.get<T>();
        }
        Zp a2{a2_v % p};
        

        cerr << "[cmp1] role=receiver oss_offline silentSend begin" << endl;
        const auto silent_begin_tp = clock::now();
        sync_wait(volesender->silentSend(a2, c2, prg, chl));
        const auto silent_end_tp = clock::now();
        cerr << "[cmp1] role=receiver oss_offline silentSend done" << endl;
        cerr << "[cmp1] role=receiver oss_offline recv adjusted a2 begin" << endl;
        sync_wait(chl.recv(ap));
        cerr << "[cmp1] role=receiver oss_offline recv adjusted a2 done" << endl;
        
#pragma omp parallel for if(worker_threads_ > 1) num_threads(worker_threads_) schedule(static)
        for (int i = 0; i < n; ++i) {
            int tmpi = i * single;
            int tmpi1 = tmpi + ell2;
            memcpy(a+tmpi, a1+i*(ell+1), ell2);
            memcpy(c+tmpi, c1+i*(ell+1), ell2);
            
            int tmpj = i * ellh;
            for (int j = 0; j < ellh; ++j) {
                c[tmpi1+j] = (p - ((c2[tmpj + j].value + (ap[tmpj+j].value * (a2.value)) % p ) % p) % p) % p;
                // c[tmpi1+j] = (p - (c2[tmpj + j].value)) % p;
                a[tmpi1+j] = a2.value;
            }
        }
        if (profile_enabled) {
            last_ole_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
                               ole_end_tp - ole_begin_tp)
                               .count();
            last_silent_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  silent_end_tp - silent_begin_tp)
                                  .count();
        }
    }

    cerr << "[cmp1] role=" << (role == Role::Sender ? "sender" : "receiver")
         << " oss_offline permute begin" << endl;
    const auto permute_begin_tp = clock::now();
    permute(pi);
    const auto permute_end_tp = clock::now();
    cerr << "[cmp1] role=" << (role == Role::Sender ? "sender" : "receiver")
         << " oss_offline permute done" << endl;
    if (profile_enabled) {
        last_permute_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
                               permute_end_tp - permute_begin_tp)
                               .count();
    }
    delete[] a1;
    delete[] c1;
}

template<typename T>
void cmp1<T>::oss_online(vector<T> &pi1, BitVector &res) {
    // Integration note:
    // This is the critical semantic mismatch with OpenCheetah today.
    // In the Receiver branch below, the final comparison result is resolved in
    // the clear by testing whether any adjusted query value equals zero:
    //
    //   if (dp[tmpj] == 0) { res[i] = 1; break; }
    //
    // ReLU-ring, however, needs the output as boolean shares held by both
    // parties. So the future refactor must replace this one-sided zero test
    // with a share-generating zero-test/output encoding instead of letting one
    // side learn the final comparison bit outright.
    int ell2 = ell + 2;
    int ellh = ell + 1;
    int single = ell + 1 + ellh;
    int sumsize = n * ell2, halfsize = n * (ellh);
    T* d = new T[halfsize]();
    T* index = new T[halfsize];
    coproto::span<T> dp(d, halfsize), ip(index, halfsize);
    
    if (role == Role::Sender) {
        T* a2 = new T[n * single];
        T* w2 = new T[n * single];
        T* s2 = new T[n * (ell + 2)];
        coproto::span<T> a2p(a2, n * single);
        coproto::span<T> w2p(w2, n * single);
        coproto::span<T> s2p(s2, n * (ell + 2));
        sync_wait(chl.recv(a2p));
        sync_wait(chl.recv(w2p));
        sync_wait(chl.recv(s2p));

        T* Y = new T[sumsize]();
        coproto::span<T> Yp(Y, sumsize);
        sync_wait(chl.recv(Yp));

        int tmpi, tmpj, tmpjj, tmphi, tmpsi;
        std::vector<int> online_debug_indices;
        bool enable_online_debug = false;
        if (const char *env = std::getenv("OPENCHEETAH_CMPOT_ONLINE_DEBUG_IDXS")) {
            std::stringstream ss(env);
            std::string token;
            while (std::getline(ss, token, ',')) {
                if (!token.empty()) {
                    online_debug_indices.push_back(std::stoi(token));
                }
            }
            enable_online_debug = !online_debug_indices.empty();
        }

        
#pragma omp parallel for if(worker_threads_ > 1) num_threads(worker_threads_) schedule(static)
        for (int i = 0; i < n; ++i) {
            int firstj = ell + 1 + ell;
            tmpi = i * ell2; // 
            tmphi = i * (ell + 1);
            tmpsi = i * single;
            for (int j = 0; j < ell + 1; ++j) {
                // tmpj = tmphi + j;
                if (idx[tmphi + j] != ell + 1) {
                    auto tmpsij = tmpsi + idx[tmphi + j];
                    auto tmpij = tmpi + idx[tmphi + j];
                    
                    index[tmphi + j] = pi1[tmpsi + idx[tmphi + j]];
                    d[tmphi + j] = ((a[tmpsij] * (s[tmpij] + Y[tmpij]) % p) %p + p - w[tmpsi + pi1[tmpsij]]) % p;
                } else {
                    firstj = min(firstj, j);
                    
                    auto tmpsij = tmpsi + j - firstj + ell + 1;
                    auto tmpij = tmpi + ell2 - 1;
                    
                    index[tmphi + j] = pi1[tmpsij];
                    d[tmphi + j] = ((a[tmpsij] * ((s[tmpij] + Y[tmpij]) % p)) %p + p - w[tmpsi + pi1[tmpsij]]) % p;
                }
            }
        }
        if (enable_online_debug) {
            for (int i : online_debug_indices) {
                if (i < 0 || i >= n) {
                    continue;
                }
                const int tmphi_dbg = i * (ell + 1);
                const int tmpsi_dbg = i * single;
                std::cerr << "[cmp1-online-debug] role=sender i=" << i
                          << " stage=post-build"
                          << " ell=" << ell
                          << " single=" << single
                          << std::endl;
                for (int j = 0; j < ell + 1; ++j) {
                    const int pos = tmphi_dbg + j;
                    std::cerr << "[cmp1-online-debug] role=sender i=" << i
                              << " j=" << j
                              << " idx_raw="
                              << static_cast<unsigned long long>(idx[pos])
                              << " index="
                              << static_cast<unsigned long long>(index[pos])
                              << " pi1_at_index="
                              << static_cast<unsigned long long>(pi1[tmpsi_dbg + index[pos]])
                              << " d="
                              << static_cast<unsigned long long>(d[pos])
                              << std::endl;
                }
            }
        }
        sync_wait(chl.send(dp));
        sync_wait(chl.send(ip));
    } else {
        coproto::span<T> a2p(a, n * single);
        coproto::span<T> w2p(w, n * single);
        coproto::span<T> s2p(s, n * (ell + 2));
        sync_wait(chl.send(a2p));
        sync_wait(chl.send(w2p));
        sync_wait(chl.send(s2p));
        for (int i = 0; i < n; ++i) {
            int tmpi = i * ell2;
            int tmpa = i * single;
            for (int j = 0; j < ell + 2; ++j) {
                s[tmpi+j] = (s[tmpi+j] + a[tmpa + j]) % p;
            }
        }
        coproto::span<T> sp(s, sumsize);
        sync_wait(chl.send(sp));

        
        sync_wait(chl.recv(dp));
        sync_wait(chl.recv(ip));

        finalize_output_clear_receiver(d, index, res);
    }
}

template<typename T>
void cmp1<T>::finalize_output_clear_receiver(T *d, T *index, BitVector &res) {
    res.reset(n);
    int ellh = ell + 1;
    int single = ell + 1 + ellh;
    std::vector<int> debug_indices;
    bool enable_debug = false;
    if (const char *env = std::getenv("OPENCHEETAH_CMPOT_FINAL_DEBUG_IDXS")) {
        std::stringstream ss(env);
        std::string token;
        while (std::getline(ss, token, ',')) {
            if (!token.empty()) {
                debug_indices.push_back(std::stoi(token));
            }
        }
        enable_debug = !debug_indices.empty();
    }

    // Integration note:
    // This helper isolates the current one-sided clear-output behavior.
    // Today the Receiver learns the final comparison bit by checking whether
    // any adjusted query value equals zero. For OpenCheetah integration, this
    // method is the exact location that must be replaced by a share-producing
    // zero-test / output encoding routine.
    int tmpj, tmphi, tmpsi;
    for (int i = 0; i < n; ++i) {
        tmphi = i * (ell + 1);
        tmpsi = i * single;
        bool debug_this_i = false;
        if (enable_debug) {
            for (int idx : debug_indices) {
                if (idx == i) {
                    debug_this_i = true;
                    break;
                }
            }
            if (debug_this_i) {
                std::cerr << "[cmp1-final-debug] i=" << i
                          << " stage=begin"
                          << " ell=" << ell
                          << " single=" << single
                          << std::endl;
            }
        }
        for (int j = 0; j < ell + 1; ++j) {
            tmpj = tmphi + j;
            const T d_before = d[tmphi + j];
            const T idx_val = index[tmphi + j];
            const T w_val = w[tmpsi + idx_val];
            d[tmphi + j] = (d[tmphi + j] + p - w_val) % p;
            if (debug_this_i) {
                std::cerr << "[cmp1-final-debug] i=" << i
                          << " j=" << j
                          << " idx=" << static_cast<unsigned long long>(idx_val)
                          << " d_before=" << static_cast<unsigned long long>(d_before)
                          << " w=" << static_cast<unsigned long long>(w_val)
                          << " d_after=" << static_cast<unsigned long long>(d[tmphi + j])
                          << std::endl;
            }
            if (d[tmpj] == 0) {
                res[i] = 1;
                if (debug_this_i) {
                    std::cerr << "[cmp1-final-debug] i=" << i
                              << " hit_zero_at_j=" << j
                              << std::endl;
                }
                break;
            }
        }
        res[i] ^= 1;
        if (debug_this_i) {
            std::cerr << "[cmp1-final-debug] i=" << i
                      << " final_res=" << static_cast<int>(res[i])
                      << std::endl;
        }
    }
}

template<typename T>
void cmp1<T>::finalize_output_shared_placeholder(T *d, T *index,
                                                 BitVector &local_share) {
    (void)d;
    (void)index;
    (void)local_share;

    // Design placeholder for the OpenCheetah-facing variant.
    //
    // Desired behavior:
    // 1. Do not reveal the final comparison result to either party.
    // 2. Produce xor shares of the result bit instead.
    // 3. Reuse the exact same upstream online transcript that computes the
    //    query vector d[], so only the final output encoding changes first.
    //
    // Intended migration strategy:
    // - keep the current query generation path unchanged
    // - replace the clear zero-test here with a zero-test/output-sharing step
    // - feed the resulting local_share into OpenCheetah's compare backend
    //
    // This helper is intentionally not wired into cmp1::oss_online() yet.
    // The actual share-producing rewrite is the next risky protocol step.
}

template<typename T>
void cmp1<T>::finalize_output_shared_bridge_from_receiver_clear(
    T *d, T *index, BitVector &local_share) {
    local_share.reset(n);

    // Transitional bridge for OpenCheetah integration:
    // 1. Receiver computes the clear result exactly as today.
    // 2. Receiver samples a random xor-share r.
    // 3. Receiver sends b xor r to Sender and keeps r locally.
    // 4. Sender receives its xor-share directly.
    //
    // Security note:
    // This does NOT remove the fact that Receiver learns the clear comparison
    // bit internally. It only converts the externally exposed result format
    // into xor shares so the rest of OpenCheetah can consume it.
    //
    // A stronger future rewrite should avoid materializing the clear bit on
    // either side in the first place.
    // BRIDGE_DEBUG_PATCH_V1
    auto bridge_debug_env = std::getenv("OPENCHEETAH_CMPOT_BRIDGE_DEBUG");
    bool bridge_debug = bridge_debug_env && std::atoi(bridge_debug_env) > 0;
    if (role == Role::Receiver) {
        BitVector clear_res;
        finalize_output_clear_receiver(d, index, clear_res);

        BitVector sender_share(n);
        local_share.reset(n);
        local_share.randomize(prg);
        for (int i = 0; i < n; ++i) {
            sender_share[i] = clear_res[i] ^ local_share[i];
        }
        if (bridge_debug) {
            int ones = 0;
            for (int i = 0; i < n; ++i) ones += (int)clear_res[i];
            int lim = std::min<int>(n, 16);
            std::cerr << "[cmp1-bridge-debug] role=receiver n=" << n
                      << " clear_ones=" << ones
                      << " clear_head=";
            for (int i = 0; i < lim; ++i) std::cerr << (int)clear_res[i];
            std::cerr << " local_head=";
            for (int i = 0; i < lim; ++i) std::cerr << (int)local_share[i];
            std::cerr << std::endl;
        }
        sync_wait(chl.send(sender_share));
    } else {
        sync_wait(chl.recv(local_share));
        if (bridge_debug) {
            int lim = std::min<int>(n, 8);
            std::cerr << "[cmp1-bridge-debug] role=sender n=" << n;
            std::cerr << " recv=";
            for (int i = 0; i < lim; ++i) std::cerr << (int)local_share[i];
            std::cerr << std::endl;
        }
    }
}
