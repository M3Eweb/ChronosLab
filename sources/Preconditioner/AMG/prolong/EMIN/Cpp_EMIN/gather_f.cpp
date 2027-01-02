#include "gather_f.h"

void gather_f(const iReg nn, const iReg *indices, const iReg len, const iReg *jcol,
              const rExt *coef, rExt *vec_f) {
    iReg ii = 0;
    iReg jj = 0;
    if (len > 0) {
        while (ii < nn) {
            while (jcol[jj] < indices[ii]) {
                ++jj;
                if (jj == len) goto exit_loop;
            }
            if (jcol[jj] == indices[ii]) {
                vec_f[ii] = -coef[jj];
            } else {
                vec_f[ii] = 0.0;
            }
            ++ii;
        }
    }
exit_loop:
    for (iReg k = ii; k < nn; ++k) vec_f[k] = 0.0;
}
