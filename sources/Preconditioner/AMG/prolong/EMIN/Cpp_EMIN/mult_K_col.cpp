#include "mult_K_col.h"

rExt mult_K_col(const iReg nn, const iReg *indices, const iReg len, const iReg *jcol,
                const rExt *coef, const rExt *vec_x) {
    rExt product = 0.0;
    iReg ii = 0;
    iReg jj = 0;
    while (jj < len) {
        while (indices[ii] < jcol[jj]) {
            ++ii;
            if (ii == nn) return product;
        }
        if (indices[ii] == jcol[jj]) {
            product += coef[jj] * vec_x[ii];
        }
        ++jj;
    }
    return product;
}
