#include <omp.h>
#include "emin_blas.h"
#include "Orth_Q.h"

void Orth_Q(const int np, const iReg nn, const iReg ntv, const iExt *RESTRICT iat_patt,
            const rExt *RESTRICT mat_Q, const rExt *RESTRICT v_in,
            rExt *RESTRICT v_ntv, rExt *RESTRICT v_out) {
    const char *chn = "N", *cht = "T";
    const rExt one = 1.0, zero = 0.0;
    const lapack_int oneint = 1;

    #pragma omp parallel num_threads(np)
    {
        int myid = omp_get_thread_num();
        rExt *my_v_ntv = &(v_ntv[static_cast<std::size_t>(myid) * static_cast<std::size_t>(ntv)]);
        #pragma omp for
        for (iReg icol = 0; icol < nn; ++icol) {
            const iExt istart = iat_patt[icol];
            const iExt iend   = iat_patt[icol + 1];
            const iReg nr_loc = static_cast<iReg>(iend - istart);
            if (nr_loc > 0) {
                const rExt *RESTRICT q_blk = &(mat_Q[static_cast<std::size_t>(istart) * static_cast<std::size_t>(ntv)]);
                const rExt *RESTRICT x     = &(v_in[istart]);
                rExt *RESTRICT y           = &(v_out[istart]);

                if (ntv == 1) {
                    rExt a0 = 0.0;
                    for (iReg j = 0; j < nr_loc; ++j) a0 += q_blk[j] * x[j];
                    for (iReg j = 0; j < nr_loc; ++j) y[j] = x[j] - a0 * q_blk[j];
                } else if (ntv == 6 && nr_loc <= 64) {
                    const rExt *RESTRICT q0 = q_blk;
                    const rExt *RESTRICT q1 = q0 + nr_loc;
                    const rExt *RESTRICT q2 = q1 + nr_loc;
                    const rExt *RESTRICT q3 = q2 + nr_loc;
                    const rExt *RESTRICT q4 = q3 + nr_loc;
                    const rExt *RESTRICT q5 = q4 + nr_loc;
                    rExt a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0, a5 = 0.0;
                    for (iReg j = 0; j < nr_loc; ++j) {
                        const rExt xj = x[j];
                        a0 += q0[j] * xj;
                        a1 += q1[j] * xj;
                        a2 += q2[j] * xj;
                        a3 += q3[j] * xj;
                        a4 += q4[j] * xj;
                        a5 += q5[j] * xj;
                    }
                    for (iReg j = 0; j < nr_loc; ++j) {
                        y[j] = x[j] - (a0 * q0[j] + a1 * q1[j] + a2 * q2[j]
                                     + a3 * q3[j] + a4 * q4[j] + a5 * q5[j]);
                    }
                } else {
                    const lapack_int b_m = static_cast<lapack_int>(nr_loc);
                    const lapack_int b_n = static_cast<lapack_int>(ntv);
                    dgemv(cht, &b_m, &b_n, &one, q_blk, &b_m,
                          x, &oneint, &zero, my_v_ntv, &oneint);
                    dgemv(chn, &b_m, &b_n, &one, q_blk, &b_m,
                          my_v_ntv, &oneint, &zero, y, &oneint);
                    for (iReg j = 0; j < nr_loc; ++j) y[j] = x[j] - y[j];
                }
            }
        }
    }
}
