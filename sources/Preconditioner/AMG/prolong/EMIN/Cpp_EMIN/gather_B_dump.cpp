#include <cstdlib>
#include <omp.h>
#include "gather_B_dump.h"

int gather_B_dump(const int np, const iReg nn, const iReg nn_C, const iReg ntv,
                  const iReg *fcnode, const iExt *iat_patt, const iReg *ja_patt,
                  const rExt *const *TV, rExt *&mat_B) {
    iExt nrows_B = iat_patt[nn];
    std::size_t nterm_B = static_cast<std::size_t>(ntv) * static_cast<std::size_t>(nrows_B);
    mat_B = static_cast<rExt*>(std::malloc(nterm_B * sizeof(rExt)));
    if (!mat_B) return 3;

    iReg *c2glo = static_cast<iReg*>(std::malloc(static_cast<std::size_t>(nn_C) * sizeof(iReg)));
    if (!c2glo) return 1;

    #pragma omp parallel num_threads(np)
    {
        int mythid = omp_get_thread_num();
        iReg bsize = nn / np;
        iReg resto = nn % np;
        iReg firstcol, ncolth;
        if (mythid <= resto) {
            ncolth = bsize + 1;
            firstcol = mythid * ncolth;
            if (mythid == resto) ncolth--;
        } else {
            ncolth = bsize;
            firstcol = mythid * bsize + resto;
        }
        iReg lastcol = firstcol + ncolth;

        std::size_t pos_B = static_cast<std::size_t>(iat_patt[firstcol]) * static_cast<std::size_t>(ntv);
        rExt *BB_scr = &(mat_B[pos_B]);

        #pragma omp for
        for (iReg i = 0; i < nn; ++i) {
            iReg k = fcnode[i];
            if (k >= 0) c2glo[k] = i;
        }

        std::size_t ind_BB = 0;
        iExt iend_patt = iat_patt[firstcol];
        for (iReg icol = firstcol; icol < lastcol; ++icol) {
            if (fcnode[icol] < 0) {
                iExt istart_patt = iend_patt;
                iend_patt = iat_patt[icol + 1];
                iReg nr_BB_loc = static_cast<iReg>(iend_patt - istart_patt);
                if (nr_BB_loc > 0) {
                    std::size_t k = ind_BB;
                    for (iExt i = istart_patt; i < iend_patt; ++i) {
                        iReg i_F = c2glo[ja_patt[i]];
                        std::size_t kk = k;
                        for (iReg j = 0; j < ntv; ++j) {
                            BB_scr[kk] = TV[i_F][j];
                            kk += static_cast<std::size_t>(nr_BB_loc);
                        }
                        ++k;
                    }
                    ind_BB += static_cast<std::size_t>(nr_BB_loc) * static_cast<std::size_t>(ntv);
                }
            }
        }
    }

    std::free(c2glo);
    return 0;
}
