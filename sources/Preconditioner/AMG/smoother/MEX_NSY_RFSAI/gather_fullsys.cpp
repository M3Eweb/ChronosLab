#include "gather_fullsys.h"

void gather_fullsys(const iReg irow, const iReg mrow, const iReg *const vecinc,
                    const iReg nn, const iExt *const iat, const iReg *const ja,
                    const rExt *const coef, rExt *full_A, rExt *rhs_L,
                    rExt *rhs_U, bool &null_L, bool &null_U) {
    (void)nn;
    null_L = true;
    null_U = true;
    std::size_t ind_row = 0;
    for (iReg i = 0; i < mrow; ++i) {
        iReg ii = 0;
        iReg krow = vecinc[i];
        iExt jj = iat[krow];
        iExt endrow = iat[krow + 1];
        while (ii < mrow) {
            while (ja[jj] < vecinc[ii]) {
                jj++;
                if (jj == endrow) {
                    for (iReg k = ii; k < mrow; ++k) full_A[ind_row + k] = 0.0;
                    rhs_U[i] = 0.0;
                    goto next_row;
                }
            }
            if (vecinc[ii] == ja[jj]) {
                full_A[ind_row + ii] = coef[jj];
            } else {
                full_A[ind_row + ii] = 0.0;
            }
            ii++;
        }
        while (ja[jj] < irow) {
            jj++;
            if (jj == endrow) {
                rhs_U[i] = 0.0;
                goto next_row;
            }
        }
        if (irow == ja[jj]) {
            rhs_U[i] = -coef[jj];
            null_U = false;
        } else {
            rhs_U[i] = 0.0;
        }
    next_row:
        ind_row += static_cast<std::size_t>(mrow);
    }

    iReg ii = 0;
    iExt jj = iat[irow];
    iExt endrow = iat[irow + 1];
    while (ii < mrow) {
        while (ja[jj] < vecinc[ii]) {
            jj++;
            if (jj == endrow) {
                for (iReg k = ii; k < mrow; ++k) rhs_L[k] = 0.0;
                goto end_rhs_L;
            }
        }
        if (vecinc[ii] == ja[jj]) {
            rhs_L[ii] = -coef[jj];
            null_L = false;
        } else {
            rhs_L[ii] = 0.0;
        }
        ii++;
    }
end_rhs_L:
    return;
}
