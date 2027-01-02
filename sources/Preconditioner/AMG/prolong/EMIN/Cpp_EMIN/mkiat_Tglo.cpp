#include "mkiat_Tglo.h"

void mkiat_Tglo(const int myid, const iReg nrows, const int nthreads,
                const iReg firstrow, iExt **RESTRICT WI,
                const iExt *RESTRICT nnz, iExt *RESTRICT iat_T) {
    iExt ntprec = 0;
    for (int i = 0; i < myid; ++i) {
        ntprec += nnz[i];
    }

    for (iReg i = 0; i < nrows; ++i) {
        iat_T[i] += ntprec;
    }

    if (myid + 1 == nthreads) {
        iat_T[nrows] = ntprec + nnz[myid];
    }

    for (iReg i = firstrow; i < firstrow + nrows; ++i) {
        WI[0][i] = iat_T[i - firstrow];
    }
    for (int j = 1; j < nthreads; ++j) {
        for (iReg i = firstrow; i < firstrow + nrows; ++i) {
            WI[j][i] += WI[j - 1][i];
        }
    }
}
