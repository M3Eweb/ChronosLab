#pragma once

#include <cstdlib>
#include <type_traits>
#include "mex.hpp"
#include "mexAdapter.hpp"
#include "precision.h"

struct MallocGuard {
    void *ptr = nullptr;
    MallocGuard() = default;
    explicit MallocGuard(void *p) : ptr(p) {}
    ~MallocGuard() { std::free(ptr); }
    MallocGuard(const MallocGuard&) = delete;
    MallocGuard& operator=(const MallocGuard&) = delete;
};

template <typename T>
inline matlab::data::ArrayType mexArrayType() {
    static_assert(std::is_same<T, int32_t>::value || std::is_same<T, int64_t>::value,
                  "Unsupported integer type for MEX Data API.");
    return std::is_same<T, int64_t>::value ? matlab::data::ArrayType::INT64
                                           : matlab::data::ArrayType::INT32;
}

template <typename T>
inline const char* mexTypeName() {
    static_assert(std::is_same<T, int32_t>::value || std::is_same<T, int64_t>::value,
                  "Unsupported integer type for MEX Data API.");
    return std::is_same<T, int64_t>::value ? "int64" : "int32";
}
