#pragma once

#include <type_traits>
#include "mex.h"
#include "matrix.h"
#include "precision.h"

template <typename T>
inline const T* mexGetCheckedInts(const mxArray *arr, const char *errId, const char *argName) {
    static_assert(std::is_same<T, int32_t>::value || std::is_same<T, int64_t>::value,
                  "Unsupported integer type for Classic C MEX API.");

    if (mxIsComplex(arr) || mxIsSparse(arr)) {
        mexErrMsgIdAndTxt(errId, "Input '%s' must be a full real integer array.", argName);
    }

    if (std::is_same<T, int64_t>::value) {
        if (!mxIsInt64(arr)) {
            mexErrMsgIdAndTxt(errId, "Input '%s' must be of class int64.", argName);
        }
        return reinterpret_cast<const T*>(mxGetInt64s(arr));
    }

    if (!mxIsInt32(arr)) {
        mexErrMsgIdAndTxt(errId, "Input '%s' must be of class int32.", argName);
    }
    return reinterpret_cast<const T*>(mxGetInt32s(arr));
}
