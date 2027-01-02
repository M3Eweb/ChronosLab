#include <cstdlib>
#include <omp.h>
#include "HybridClas_prolongation.h"
#include "ProlStripe_HybridClas.h"

int HybridClas_prolongation(const int level, const int nthreads,
                            const iReg *vecstart, const iReg nn_A, const iExt nt_A,
                            const iExt *const iat_A, const iReg *const ja_A,
                            const rExt *const coef_A, const iReg *const coef_S,
                            const iReg *const fcnodes, const iReg nr_I, const iReg nc_I,
                            iExt &nt_I, iExt *&iat_I, iReg *&ja_I, rExt *&coef_I) {
    (void)level;
    (void)nr_I;
    (void)nc_I;

    iExt *ridv_i = static_cast<iExt*>(std::calloc(static_cast<std::size_t>(nthreads + 1), sizeof(iExt)));
    if (ridv_i == nullptr) return 1;

    int ierr = 0;

    #pragma omp parallel num_threads(nthreads)
    {
        iExt istart_I = 0, istart_scr = 0, iend_scr = 0;
        iReg shift = 0;
        iExt *iat_scr = nullptr;
        iReg *ja_scr = nullptr;
        rExt *coef_scr = nullptr;
        int ierr_L = 0;
        int myid = omp_get_thread_num();

        iReg firstrow = vecstart[myid];
        iReg lastrow = vecstart[myid + 1];
        iReg nn_loc = lastrow - firstrow;
        iExt nt_Imax = static_cast<iExt>(100) * static_cast<iExt>(nn_loc);
        iExt nt_I_loc = 0;

        iat_scr = static_cast<iExt*>(std::calloc(static_cast<std::size_t>(nn_loc) + 1, sizeof(iExt)));
        ja_scr = static_cast<iReg*>(std::calloc(static_cast<std::size_t>(nt_Imax), sizeof(iReg)));
        coef_scr = static_cast<rExt*>(std::calloc(static_cast<std::size_t>(nt_Imax), sizeof(rExt)));
        if (iat_scr == nullptr || ja_scr == nullptr || coef_scr == nullptr) {
            ierr_L = 1;
            std::free(iat_scr);
            std::free(ja_scr);
            std::free(coef_scr);
            goto exit_pragma;
        }

        ierr_L = ProlStripe_HybridClas(firstrow, lastrow, nn_loc, nn_A, nt_A, nt_Imax,
                                       iat_A, ja_A, coef_A, coef_S, fcnodes, nt_I_loc,
                                       iat_scr, ja_scr, coef_scr);
        #pragma omp atomic update
        ierr += ierr_L;

        ridv_i[myid + 1] = nt_I_loc;
        #pragma omp barrier

        if (ierr != 0) {
            std::free(iat_scr);
            std::free(ja_scr);
            std::free(coef_scr);
            goto exit_pragma;
        }

        #pragma omp single
        {
            ridv_i[0] = 0;
            for (int ip = 0; ip < nthreads; ++ip) {
                ridv_i[ip + 1] = ridv_i[ip] + ridv_i[ip + 1];
            }
            nt_I = ridv_i[nthreads];
            iat_I = static_cast<iExt*>(std::calloc(static_cast<std::size_t>(nn_A) + 1, sizeof(iExt)));
            ja_I = static_cast<iReg*>(std::calloc(static_cast<std::size_t>(nt_I), sizeof(iReg)));
            coef_I = static_cast<rExt*>(std::calloc(static_cast<std::size_t>(nt_I), sizeof(rExt)));
            if (iat_I == nullptr || ja_I == nullptr || coef_I == nullptr) ierr += 1;
        }
        if (ierr != 0) {
            std::free(iat_scr);
            std::free(ja_scr);
            std::free(coef_scr);
            goto exit_pragma;
        }

        istart_I = ridv_i[myid];
        shift = firstrow;
        iend_scr = iat_scr[0];
        for (iReg irow = 0; irow < nn_loc; ++irow) {
            iat_I[shift + irow] = istart_I;
            istart_scr = iend_scr;
            iend_scr = iat_scr[irow + 1];
            iExt len_I = iend_scr - istart_scr;
            for (iExt k = 0; k < len_I; ++k) {
                ja_I[istart_I + k] = ja_scr[istart_scr + k];
                coef_I[istart_I + k] = coef_scr[istart_scr + k];
            }
            istart_I += len_I;
        }
        if (myid == nthreads - 1) iat_I[nn_A] = ridv_i[nthreads];

        std::free(iat_scr);
        std::free(ja_scr);
        std::free(coef_scr);

    exit_pragma:
        #pragma omp atomic
        ierr += ierr_L;
    }

    std::free(ridv_i);
    return ierr;
}
