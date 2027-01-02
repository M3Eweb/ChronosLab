#include "mkiat_Tloc.h"

void mkiat_Tloc(const iReg nrows, const int nthreads, const iReg firstrow,
                iExt **RESTRICT WI, iExt *RESTRICT iat_T, iExt &nnz) {
    for (iReg i = 0; i < nrows; ++i) {
        iat_T[i] = WI[1][firstrow + i];
    }
    for (int j = 2; j < nthreads + 1; ++j) {
        for (iReg i = 0; i < nrows; ++i) {
            iat_T[i] += WI[j][firstrow + i];
        }
    }

    iExt tmp = iat_T[0];
    iat_T[0] = 0;
    for (iReg i = 1; i < nrows; ++i) {
        iExt tmp2 = iat_T[i];
        iat_T[i] = iat_T[i - 1] + tmp;
        tmp = tmp2;
    }

    nnz = iat_T[nrows - 1] + tmp;
}
