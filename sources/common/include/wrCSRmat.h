#pragma once

#include <cstdio>
#include "precision.h"

inline void wrCSRmat(FILE *ofile, const bool patt, const iReg nn_A,
                     const iExt *const iat_A, const iReg *const ja_A,
                     const rExt *const coef_A) {
    if (patt) {
        for (iReg i = 0; i < nn_A; ++i) {
            for (iExt j = iat_A[i]; j < iat_A[i + 1]; ++j) {
                std::fprintf(ofile, "%10" PRIiReg " %10" PRIiReg " %1d\n",
                             i + 1, ja_A[j] + 1, 1);
            }
        }
    } else {
        for (iReg i = 0; i < nn_A; ++i) {
            for (iExt j = iat_A[i]; j < iat_A[i + 1]; ++j) {
                std::fprintf(ofile, "%10" PRIiReg " %10" PRIiReg " %25.15e\n",
                             i + 1, ja_A[j] + 1, coef_A[j]);
            }
        }
    }
    std::fflush(ofile);
}
