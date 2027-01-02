#include <algorithm>
#include <cstdlib>
#include <omp.h>

#include "count_rowterms.h"
#include "mkiat_Tloc.h"
#include "mkiat_Tglo.h"
#include "mvjcol.h"
#include "Transp_Patt.h"

int Transp_Patt(const int nthreads, const iReg nrows, const iReg ncols, const iExt nterm,
                const iExt *RESTRICT iat, const iReg *RESTRICT ja,
                iExt *RESTRICT iat_T, iReg *RESTRICT ja_T, iExt *RESTRICT perm,
                iExt *RESTRICT iperm) {
    int ierr = 0;

    const int eff_threads = std::max(1, std::min<int>(nthreads, static_cast<int>(std::min(nrows, ncols))));

    std::size_t size_buff = static_cast<std::size_t>(eff_threads + 1) * static_cast<std::size_t>(ncols);
    iExt *WI1_buff = static_cast<iExt*>(std::malloc(size_buff * sizeof(iExt)));
    iExt **WI1 = static_cast<iExt**>(std::malloc(static_cast<std::size_t>(eff_threads + 1) * sizeof(iExt*)));
    iExt *WI2 = static_cast<iExt*>(std::malloc(static_cast<std::size_t>(eff_threads) * sizeof(iExt)));
    if (!WI1_buff || !WI1 || !WI2) {
        std::free(WI1_buff);
        std::free(WI1);
        std::free(WI2);
        return 1;
    }
    for (int i = 0; i < eff_threads + 1; ++i) {
        WI1[i] = WI1_buff + static_cast<std::size_t>(i) * static_cast<std::size_t>(ncols);
    }

    #pragma omp parallel num_threads(eff_threads)
    {
        int mythid = omp_get_thread_num();
        iReg bsize = nrows / eff_threads;
        iReg resto = nrows % eff_threads;
        iReg firstrow, nrowsth;
        if (mythid <= resto) {
            nrowsth = bsize + 1;
            firstrow = mythid * nrowsth;
            if (mythid == resto) nrowsth--;
        } else {
            nrowsth = bsize;
            firstrow = mythid * bsize + resto;
        }
        iReg lastrow = firstrow + nrowsth;

        iExt istart1 = iat[firstrow];
        iExt nnzth = iat[lastrow] - istart1;
        if (nnzth > 0) {
            count_rowterms(ncols, nnzth, &ja[istart1], WI1[mythid + 1]);
        } else {
            for (iReg i = 0; i < ncols; ++i) WI1[mythid + 1][i] = 0;
        }
        #pragma omp barrier

        bsize = ncols / eff_threads;
        resto = ncols % eff_threads;
        iReg firstrow_T, nrowsth_T;
        if (mythid <= resto) {
            nrowsth_T = bsize + 1;
            firstrow_T = mythid * nrowsth_T;
            if (mythid == resto) nrowsth_T--;
        } else {
            nrowsth_T = bsize;
            firstrow_T = mythid * bsize + resto;
        }

        mkiat_Tloc(nrowsth_T, eff_threads, firstrow_T, WI1, &iat_T[firstrow_T], WI2[mythid]);
        #pragma omp barrier

        mkiat_Tglo(mythid, nrowsth_T, eff_threads, firstrow_T, WI1, WI2, &iat_T[firstrow_T]);
        #pragma omp barrier

        mvjcol(firstrow, nrowsth, &iat[firstrow], ja, ja_T, WI1[mythid], perm);
        #pragma omp barrier

        #pragma omp for
        for (iExt i = 0; i < nterm; ++i) iperm[perm[i]] = i;
    }

    std::free(WI1_buff);
    std::free(WI1);
    std::free(WI2);

    return ierr;
}
