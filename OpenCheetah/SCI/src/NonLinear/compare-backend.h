#ifndef COMPARE_BACKEND_H__
#define COMPARE_BACKEND_H__

#include <cstdint>

#include "Millionaire/millionaire.h"

template <typename IO> class CompareBackend {
public:
  virtual ~CompareBackend() = default;

  virtual void compare(uint8_t *res, uint64_t *data, int num_cmps,
                       int bitlength, bool greater_than = true,
                       bool equality = false,
                       int radix_base = MILL_PARAM) = 0;
};

#endif // COMPARE_BACKEND_H__
