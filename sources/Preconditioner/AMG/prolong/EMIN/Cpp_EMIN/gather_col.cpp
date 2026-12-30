#include "gather_col.h"

void gather_col(const iReg nn, const iExt offset, const iReg *indices, const iReg len,
                const iReg *jcol, const rExt *coef, iReg &n_added, iExt *ja_out,
                rExt *coef_out) {
    n_added = 0;
    iReg ii = 0;
    iReg jj = 0;
    while (jj < len) {
        while (indices[ii] < jcol[jj]) {
            ++ii;
            if (ii == nn) return;
        }
        if (indices[ii] == jcol[jj]) {
            ja_out[n_added] = static_cast<iExt>(ii) + offset;
            coef_out[n_added] = coef[jj];
            ++n_added;
        }
        ++jj;
    }
}
