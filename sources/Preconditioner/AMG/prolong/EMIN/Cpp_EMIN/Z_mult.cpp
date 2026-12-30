#include <omp.h>
#include "emin_blas.h"
#include "Z_mult.h"

void Z_mult(const int np, const iReg nblk, const iReg ntv, const iExt *pt_blk,
            const iExt *pt_Z, const iReg *pt_col_Z, const rExt *mat_Z,
            const rExt *vec_in, rExt *vec_out) {
    const char *chn = "N";
    const rExt one = 1.0, zero = 0.0;
    const lapack_int oneint = 1;

    #pragma omp parallel for num_threads(np)
    for (iReg iblk = 0; iblk < nblk; ++iblk) {
        iExt istart_out = pt_blk[iblk];
        iExt iend_out   = pt_blk[iblk + 1];
        iReg nr = static_cast<iReg>(iend_out - istart_out);
        if (nr > 0) {
            iReg nc = nr - ntv;
            if (nc > 0) {
                iExt ind_Z = pt_Z[iblk];
                iReg istart_in = pt_col_Z[iblk];
                const lapack_int b_m = static_cast<lapack_int>(nr);
                const lapack_int b_n = static_cast<lapack_int>(nc);
                dgemv(chn, &b_m, &b_n, &one, &(mat_Z[ind_Z]), &b_m, &(vec_in[istart_in]),
                      &oneint, &zero, &(vec_out[istart_out]), &oneint);
            } else {
                for (iExt k = istart_out; k < istart_out + nr; ++k) vec_out[k] = 0.0;
            }
        }
    }
}
