#include <omp.h>
#include "copy_Prol.h"

void copy_Prol(const int np, const iReg nn, const iReg *fcnode, const iExt *iat_in,
               const iReg *ja_in, const rExt *coef_in, const iExt *iat_out,
               const iReg *ja_out, rExt *coef_out) {
    #pragma omp parallel num_threads(np)
    {
        int mythid = omp_get_thread_num();
        iReg bsize = nn / np;
        iReg resto = nn % np;
        iReg firstrow, nrowth;
        if (mythid <= resto) {
            nrowth = bsize + 1;
            firstrow = mythid * nrowth;
            if (mythid == resto) nrowth--;
        } else {
            nrowth = bsize;
            firstrow = mythid * bsize + resto;
        }
        iReg lastrow = firstrow + nrowth;

        iExt iend = iat_in[firstrow];
        for (iReg irow = firstrow; irow < lastrow; ++irow) {
            iExt ii = iend;
            iend = iat_in[irow + 1];
            if (fcnode[irow] < 0) {
                iExt jj = iat_out[irow];
                const iExt jj_end = iat_out[irow + 1];
                while (ii < iend) {
                    while (jj < jj_end && ja_out[jj] < ja_in[ii]) ++jj;
                    if (jj < jj_end && ja_out[jj] == ja_in[ii]) {
                        coef_out[jj] = coef_in[ii];
                        ++jj;
                    }
                    ++ii;
                }
            }
        }
    }
}
