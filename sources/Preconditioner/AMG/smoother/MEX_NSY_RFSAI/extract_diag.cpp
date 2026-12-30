#include "extract_diag.h"
#include <cstdlib>
#include <iostream>
#include <omp.h>

void extract_diag(const iReg nrows, const iExt *const iat, const iReg *const ja,
                  const rExt *const coef, rExt *&diag, const int num_threads) {
    diag = static_cast<rExt*>(malloc(static_cast<std::size_t>(nrows) * sizeof(rExt)));
    if (diag == nullptr) {
        std::cout << "Allocation Error in extract_diag" << std::endl;
        return;
    }

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (iReg i = 0; i < nrows; ++i) {
        rExt d = 0.0;
        iExt istart = iat[i];
        iExt iend = iat[i + 1];
        for (iExt j = istart; j < iend; ++j) {
            if (ja[j] == i) {
                d = coef[j];
                break;
            }
        }
        diag[i] = d;
    }
}
