#pragma once

#include "precision.h"

inline iExt get_diagpos(const iReg irow, const iExt *iat, const iReg *ja) {
    const iExt istart = iat[irow];
    const iExt iend   = iat[irow + 1];
    for (iExt ind = istart; ind < iend; ++ind) {
        if (ja[ind] == irow) return ind;
        if (ja[ind] > irow) break;
    }
    return -1;
}
