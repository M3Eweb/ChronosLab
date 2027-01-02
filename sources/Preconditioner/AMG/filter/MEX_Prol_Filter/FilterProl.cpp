#include <cstdlib>
#include <omp.h>
#include "FilterProl.h"
#include "FilterProl_stripe.h"

int FilterProl(const int nthreads, const rExt perc, const rExt tol,
               const iReg nn_P, iExt *iat_P, iReg *ja_P, rExt *coef_P,
               const iReg ntv, const rExt *const *TV, iExt &nt_PF, iExt *&iat_PF,
               iReg *&ja_PF, rExt *&coef_PF) {
    int ierr = 0;

    iExt *ridv_i = static_cast<iExt*>(std::malloc(static_cast<std::size_t>(nthreads + 1) * sizeof(iExt)));
    if (ridv_i == nullptr) return 1;

    #pragma omp parallel num_threads(nthreads)
    {
        iExt istart_PF = 0, istart_scr = 0, iend_scr = 0;
        iReg shift = 0;
        int ierr_L = 0;
        int myid = omp_get_thread_num();

        iReg resto = nn_P % nthreads;
        iReg nrows = nn_P / nthreads;
        iReg firstrow;
        if (myid < resto) {
            nrows++;
            firstrow = myid * nrows;
        } else {
            firstrow = myid * nrows + resto;
        }

        iExt ntmax = iat_P[firstrow + nrows] - iat_P[firstrow] + static_cast<iExt>(nn_P);
        iExt *iat_scr = static_cast<iExt*>(std::malloc(static_cast<std::size_t>(nrows + 1) * sizeof(iExt)));
        iReg *ja_scr = static_cast<iReg*>(std::malloc(static_cast<std::size_t>(ntmax) * sizeof(iReg)));
        rExt *coef_scr = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(ntmax) * sizeof(rExt)));
        if (iat_scr == nullptr || ja_scr == nullptr || coef_scr == nullptr) {
            std::free(iat_scr);
            std::free(ja_scr);
            std::free(coef_scr);
            ierr_L = 1;
            goto exit_pragma;
        }

        iExt nt_PF_loc;
        ierr_L = FilterProl_stripe(perc, tol, firstrow, nrows, nn_P, &(iat_P[firstrow]),
                                   ja_P, coef_P, ntv, TV, nt_PF_loc, iat_scr, ja_scr, coef_scr);
        if (ierr_L != 0) {
            std::free(iat_scr);
            std::free(ja_scr);
            std::free(coef_scr);
            ierr_L = 2;
            goto exit_pragma;
        }

        ridv_i[myid + 1] = nt_PF_loc;
        #pragma omp barrier

        #pragma omp single
        {
            ridv_i[0] = 0;
            for (int ip = 0; ip < nthreads; ++ip) {
                ridv_i[ip + 1] = ridv_i[ip] + ridv_i[ip + 1];
            }
            nt_PF = ridv_i[nthreads];
            iat_PF = static_cast<iExt*>(std::malloc(static_cast<std::size_t>(nn_P + 1) * sizeof(iExt)));
            ja_PF = static_cast<iReg*>(std::malloc(static_cast<std::size_t>(nt_PF) * sizeof(iReg)));
            coef_PF = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(nt_PF) * sizeof(rExt)));
            if (iat_PF == nullptr || ja_PF == nullptr || coef_PF == nullptr) ierr = 1;
        }
        if (ierr != 0) {
            std::free(iat_scr);
            std::free(ja_scr);
            std::free(coef_scr);
            goto exit_pragma;
        }

        istart_PF = ridv_i[myid];
        shift = firstrow;
        iend_scr = iat_scr[0];
        for (iReg irow = 0; irow < nrows; ++irow) {
            iat_PF[shift + irow] = istart_PF;
            istart_scr = iend_scr;
            iend_scr = iat_scr[irow + 1];
            iExt len_PF = iend_scr - istart_scr;
            for (iExt k = 0; k < len_PF; ++k) {
                ja_PF[istart_PF + k] = ja_scr[istart_scr + k];
                coef_PF[istart_PF + k] = coef_scr[istart_scr + k];
            }
            istart_PF += len_PF;
        }
        if (myid == nthreads - 1) iat_PF[nn_P] = ridv_i[nthreads];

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
