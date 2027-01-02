#include <new>
#include <omp.h>
#include <vector>

#include "EXTI_prolongation.h"
#include "ONELP_ProlStripe_EXTI.h"

int EXTI_prolongation(const int level, const int nthreads,
                      const iReg nn_A, const iExt nt_A,
                      const iExt *const iat_A, const iReg *const ja_A,
                      const rExt *const coef_A, const iReg *const coef_S,
                      const iReg *const fcnodes,
                      const iReg nr_I, const iReg nc_I,
                      iExt &nt_I, iExt *&iat_I, iReg *&ja_I, rExt *&coef_I) {
    (void)level;
    (void)nc_I;

    std::vector<iReg> vecstart(static_cast<std::size_t>(nthreads) + 1, 0);
    if (nthreads > 0 && nn_A > 0) {
        iReg bsize = nn_A / nthreads;
        iReg resto = nn_A % nthreads;
        for (int i = 1; i <= resto; ++i) vecstart[i] = vecstart[i - 1] + bsize + 1;
        for (int i = resto + 1; i <= nthreads; ++i) vecstart[i] = vecstart[i - 1] + bsize;
    }

    std::vector<iExt> ridv_i(static_cast<std::size_t>(nthreads) + 1, 0);
    std::vector<iReg> ridvn_i(static_cast<std::size_t>(nthreads) + 1, 0);

    int ierr = 0;
    iReg nn_I = 0;

    #pragma omp parallel num_threads(nthreads)
    {
        int ierr_L = 0;
        int myid = omp_get_thread_num();

        iReg firstrow = vecstart[myid];
        iReg lastrow = vecstart[myid + 1];
        iReg nn_loc = lastrow - firstrow;
        iExt nt_I_loc = 0;
        iReg nn_I_loc = 0;

        iExt *iat_scr = new (std::nothrow) iExt[static_cast<std::size_t>(nn_loc) + 1]();
        std::vector<iReg> ja_scr;
        std::vector<rExt> coef_scr;
        if (nn_loc > 0) {
            ja_scr.reserve(static_cast<std::size_t>(16) * static_cast<std::size_t>(nn_loc));
            coef_scr.reserve(static_cast<std::size_t>(16) * static_cast<std::size_t>(nn_loc));
        }
        if (iat_scr == nullptr) {
            ierr_L = 1;
        } else {
            ierr_L = ONELP_ProlStripe_EXTI(firstrow, lastrow, nn_loc, nn_A, nt_A,
                                           iat_A, ja_A, coef_A, coef_S,
                                           fcnodes, nn_I_loc, nt_I_loc, iat_scr, ja_scr,
                                           coef_scr);
        }

        #pragma omp atomic update
        ierr += ierr_L;

        ridv_i[myid + 1] = nt_I_loc;
        ridvn_i[myid + 1] = nn_I_loc;
        #pragma omp barrier

        if (ierr == 0) {
            #pragma omp single
            {
                ridv_i[0] = 0;
                for (int ip = 0; ip < nthreads; ++ip) {
                    ridv_i[ip + 1] = ridv_i[ip] + ridv_i[ip + 1];
                }
                nt_I = ridv_i[nthreads];

                ridvn_i[0] = 0;
                for (int ip = 0; ip < nthreads; ++ip) {
                    ridvn_i[ip + 1] = ridvn_i[ip] + ridvn_i[ip + 1];
                }
                nn_I = ridvn_i[nthreads];
                if (nn_I != nr_I) ierr += 1;

                iat_I = new (std::nothrow) iExt[static_cast<std::size_t>(nn_I) + 1]();
                ja_I = new (std::nothrow) iReg[static_cast<std::size_t>(nt_I)]();
                coef_I = new (std::nothrow) rExt[static_cast<std::size_t>(nt_I)]();
                if (iat_I == nullptr || ja_I == nullptr || coef_I == nullptr) ierr += 1;
            }
            #pragma omp barrier

            if (ierr == 0) {
                iExt istart_I = ridv_i[myid];
                iReg shift = ridvn_i[myid];
                iExt iend_scr = iat_scr[0];
                for (iReg irow = 0; irow < nn_I_loc; ++irow) {
                    iat_I[shift + irow] = istart_I;
                    iExt istart_scr = iend_scr;
                    iend_scr = iat_scr[irow + 1];
                    iExt len_I = iend_scr - istart_scr;
                    for (iExt k = 0; k < len_I; ++k) {
                        ja_I[istart_I + k] = ja_scr[istart_scr + k];
                        coef_I[istart_I + k] = coef_scr[istart_scr + k];
                    }
                    istart_I += len_I;
                }
                if (myid == nthreads - 1) iat_I[nn_I] = ridv_i[nthreads];
            }
        }

        delete[] iat_scr;
    }

    return ierr;
}
