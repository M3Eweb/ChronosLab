#include <cstdlib>
#include <omp.h>
#include "FilterComp.h"
#include "FilterComp_stripe.h"

int FilterComp(const int nthreads, const rExt tau, const iReg nn_A,
               iExt *iat_A, iReg *ja_A, rExt *coef_A, const iExt nt_patt,
               const iExt *iat_patt, const iReg *ja_patt, const iReg ntv,
               const rExt *const *TV, iExt &nt_AC, iExt *&iat_AC,
               iReg *&ja_AC, rExt *&coef_AC) {
    int ierr = 0;

    iExt *ridv_i = static_cast<iExt*>(std::malloc(static_cast<std::size_t>(nthreads + 1) * sizeof(iExt)));
    if (ridv_i == nullptr) return 1;

    #pragma omp parallel num_threads(nthreads)
    {
        iExt istart_AC = 0, istart_scr = 0, iend_scr = 0;
        iReg shift = 0;
        int ierr_L = 0;
        int myid = omp_get_thread_num();

        iReg resto = nn_A % nthreads;
        iReg nrows = nn_A / nthreads;
        iReg firstrow;
        if (myid < resto) {
            nrows++;
            firstrow = myid * nrows;
        } else {
            firstrow = myid * nrows + resto;
        }

        iExt ntmax = iat_A[firstrow + nrows] - iat_A[firstrow] + static_cast<iExt>(nn_A);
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

        iExt nt_AC_loc;
        ierr_L = FilterComp_stripe(tau, firstrow, nrows, nn_A, &(iat_A[firstrow]), ja_A, coef_A,
                                   nt_patt, &(iat_patt[firstrow]), ja_patt, ntv, TV,
                                   nt_AC_loc, iat_scr, ja_scr, coef_scr);
        if (ierr_L != 0) {
            std::free(iat_scr);
            std::free(ja_scr);
            std::free(coef_scr);
            ierr_L = 2;
            goto exit_pragma;
        }

        ridv_i[myid + 1] = nt_AC_loc;
        #pragma omp barrier

        #pragma omp single
        {
            ridv_i[0] = 0;
            for (int ip = 0; ip < nthreads; ++ip) {
                ridv_i[ip + 1] = ridv_i[ip] + ridv_i[ip + 1];
            }
            nt_AC = ridv_i[nthreads];
            iat_AC = static_cast<iExt*>(std::malloc(static_cast<std::size_t>(nn_A + 1) * sizeof(iExt)));
            ja_AC = static_cast<iReg*>(std::malloc(static_cast<std::size_t>(nt_AC) * sizeof(iReg)));
            coef_AC = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(nt_AC) * sizeof(rExt)));
            if (iat_AC == nullptr || ja_AC == nullptr || coef_AC == nullptr) ierr = 1;
        }
        if (ierr != 0) {
            std::free(iat_scr);
            std::free(ja_scr);
            std::free(coef_scr);
            goto exit_pragma;
        }

        istart_AC = ridv_i[myid];
        shift = firstrow;
        iend_scr = iat_scr[0];
        for (iReg irow = 0; irow < nrows; ++irow) {
            iat_AC[shift + irow] = istart_AC;
            istart_scr = iend_scr;
            iend_scr = iat_scr[irow + 1];
            iExt len_AC = iend_scr - istart_scr;
            for (iExt k = 0; k < len_AC; ++k) {
                ja_AC[istart_AC + k] = ja_scr[istart_scr + k];
                coef_AC[istart_AC + k] = coef_scr[istart_scr + k];
            }
            istart_AC += len_AC;
        }
        if (myid == nthreads - 1) iat_AC[nn_A] = ridv_i[nthreads];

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
