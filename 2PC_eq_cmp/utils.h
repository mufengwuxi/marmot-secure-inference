#pragma once
#include <stdint.h>
#include <math.h>
#include "cryptoTools/Common/BitVector.h"
#include "coproto/Socket/AsioSocket.h"
#include <cryptoTools/Network/Channel.h>

enum class Role {
    Sender,
    Receiver
};

static inline uint32_t log2(uint32_t x) {
    uint32_t y;
    asm ( "\tbsr %1, %0\n"
        : "=r"(y)
        : "r" (x)
    );
    return y;
}

int getmod(int num);

void shift(osuCrypto::BitVector &bits, int pos, int n);

coproto::task<> sync(coproto::Socket& chl, Role role);

struct Zp {
    uint32_t value;
    static uint32_t p;
    Zp operator+(const Zp& b) const {
        return Zp{ static_cast<uint32_t>((value + b.value) % p) };
    }
    Zp operator-(const Zp& b) const {
        return Zp{ static_cast<uint32_t>((value + p - b.value) % p) };
    }
    Zp operator*(const Zp& b) const {
        return Zp{ static_cast<uint32_t>(((uint64_t)value * (uint64_t)b.value) % p) };
    }
    bool operator==(const Zp& b) const {
        return value == b.value;
    }
    bool operator!=(const Zp& b) const {
        return value != b.value;
    }
    Zp& operator=(const Zp& b) = default;
};

inline std::ostream& operator<<(std::ostream& os, const Zp& obj) {
    os << static_cast<int>(obj.value);
    return os;
};
