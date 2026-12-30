#pragma once

#include <cmath>
#include "precision.h"

inline void inl_dcopy(const iReg n, const rExt *const v1, const iReg k1,
                      rExt *const v2, const iReg k2) {
    if (k1 == 1 && k2 == 1) {
        for (iReg i = 0; i < n; ++i) v2[i] = v1[i];
    } else {
        for (iReg i = 0; i < n; ++i) v2[i * k2] = v1[i * k1];
    }
}

inline rExt inl_ddot(const iReg n, const rExt *const v1, const iReg k1,
                     const rExt *const v2, const iReg k2) {
    rExt ddot = 0.0;
    if (k1 == 1 && k2 == 1) {
        for (iReg i = 0; i < n; ++i) ddot += v1[i] * v2[i];
    } else {
        for (iReg i = 0; i < n; ++i) ddot += v1[i * k1] * v2[i * k2];
    }
    return ddot;
}

inline rExt inl_dnrm2(const iReg n, const rExt *const v1, const iReg k1) {
    rExt dnrm2 = 0.0;
    if (k1 == 1) {
        for (iReg i = 0; i < n; ++i) dnrm2 += v1[i] * v1[i];
    } else {
        for (iReg i = 0; i < n; ++i) dnrm2 += v1[i * k1] * v1[i * k1];
    }
    return std::sqrt(dnrm2);
}

inline rExt inl_dnrm1(const iReg n, const rExt *const v1, const iReg k1) {
    rExt dnrm1 = 0.0;
    if (k1 == 1) {
        for (iReg i = 0; i < n; ++i) dnrm1 += std::fabs(v1[i]);
    } else {
        for (iReg i = 0; i < n; ++i) dnrm1 += std::fabs(v1[i * k1]);
    }
    return dnrm1;
}

inline void inl_daxpy(const iReg n, const rExt alpha, const rExt *const x,
                      const iReg k1, rExt *const y, const iReg k2) {
    if (k1 == 1 && k2 == 1) {
        for (iReg i = 0; i < n; ++i) y[i] += alpha * x[i];
    } else {
        for (iReg i = 0; i < n; ++i) y[i * k2] += alpha * x[i * k1];
    }
}
