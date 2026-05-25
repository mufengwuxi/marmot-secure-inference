#ifndef MILLIONAIRE_BACKEND_H__
#define MILLIONAIRE_BACKEND_H__

#include "NonLinear/compare-backend.h"

template <typename IO> class MillionaireCompareBackend : public CompareBackend<IO> {
public:
  MillionaireProtocol<IO> *millionaire = nullptr;
  bool owns_millionaire = false;

  MillionaireCompareBackend(int party, IO *io, sci::OTPack<IO> *otpack) {
    millionaire = new MillionaireProtocol<IO>(party, io, otpack);
    owns_millionaire = true;
  }

  explicit MillionaireCompareBackend(MillionaireProtocol<IO> *millionaire_in) {
    millionaire = millionaire_in;
  }

  ~MillionaireCompareBackend() override {
    if (owns_millionaire) {
      delete millionaire;
    }
  }

  void compare(uint8_t *res, uint64_t *data, int num_cmps, int bitlength,
               bool greater_than = true, bool equality = false,
               int radix_base = MILL_PARAM) override {
    millionaire->compare(res, data, num_cmps, bitlength, greater_than,
                         equality, radix_base);
  }
};

#endif // MILLIONAIRE_BACKEND_H__
