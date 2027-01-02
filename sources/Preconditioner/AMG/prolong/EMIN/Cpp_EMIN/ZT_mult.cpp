#include <omp.h>
#include "emin_blas.h"
#include "ZT_mult.h"

void ZT_mult(const int np, const iReg nblk, const iReg ntv, const iExt *pt_blk,
             const iExt *pt_Z, const iReg *pt_col_Z, const rExt *mat_Z,
             const rExt *vec_in, rExt *vec_out) {
    const char *cht = "T";
    const rExt one = 1.0, zero = 0.0;
    const lapack_int oneint = 1;

    #pragma omp parallel for num_threads(np)
    for (iReg iblk = 0; iblk < nblk; ++iblk) {
        iExt istart_in = pt_blk[iblk];
        iExt iend_in   = pt_blk[iblk + 1];
        iReg nc = static_cast<iReg>(iend_in - istart_in);
        if (nc > 0) {
            iReg nr = nc - ntv;
            iReg istart_out = pt_col_Z[iblk];
            if (nr > 0) {
                iExt ind_Z = pt_Z[iblk];
                const lapack_int b_m = static_cast<lapack_int>(nc);
                const lapack_int b_n = static_cast<lapack_int>(nr);
                dgemv(cht, &b_m, &b_n, &one, &(mat_Z[ind_Z]), &b_m, &(vec_in[istart_in]),
                      &oneint, &zero, &(vec_out[istart_out]), &oneint);
            }
        }
    }
}
