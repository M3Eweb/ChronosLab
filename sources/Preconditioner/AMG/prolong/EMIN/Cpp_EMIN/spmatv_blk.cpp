#include "spmatv_blk.h"

void spmatv_blk(const int np, const iReg nblk, const iExt *RESTRICT pt_blk,
                const iExt *RESTRICT iat, const iReg *RESTRICT ja,
                const rExt *RESTRICT coef, const rExt *RESTRICT v_in,
                rExt *RESTRICT v_out) {
    #pragma omp parallel for num_threads(np)
    for (iExt i = 0; i < pt_blk[nblk]; ++i) v_out[i] = 0.0;

    #pragma omp parallel for num_threads(np)
    for (iReg iblk = 0; iblk < nblk; ++iblk) {
        iExt istart = pt_blk[iblk];
        iExt iend   = pt_blk[iblk + 1];
        iExt jend   = iat[istart];
        for (iExt i = istart; i < iend; ++i) {
            iExt jstart = jend;
            jend = iat[i + 1];
            v_out[i] += coef[jstart] * v_in[ja[jstart]];
            for (iExt j = jstart + 1; j < jend; ++j) {
                v_out[i]     += coef[j] * v_in[ja[j]];
                v_out[ja[j]] += coef[j] * v_in[i];
            }
        }
    }
}
