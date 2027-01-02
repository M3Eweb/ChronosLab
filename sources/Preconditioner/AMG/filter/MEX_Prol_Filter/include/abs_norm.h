#pragma once

#include <cmath>
#include "precision.h"

inline rExt abs_norm(const iReg nn, const rExt *v) {
    rExt nrm = 0.0;
    for (iReg i = 0; i < nn; ++i) nrm += std::fabs(v[i]);
    return nrm;
}
