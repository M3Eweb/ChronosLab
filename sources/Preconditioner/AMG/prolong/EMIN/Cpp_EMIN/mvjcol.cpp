#include "mvjcol.h"

void mvjcol(const iReg firstrow, const iReg nrows, const iExt *RESTRICT iat,
            const iReg *RESTRICT ja, iReg *RESTRICT ja_T, iExt *RESTRICT punt,
            iExt *RESTRICT perm) {
    iReg shift = firstrow;
    for (iReg i = 0; i < nrows; ++i) {
        for (iExt j = iat[i]; j < iat[i + 1]; ++j) {
            iReg irow = ja[j];
            perm[j] = punt[irow];
            ja_T[punt[irow]] = i + shift;
            punt[irow]++;
        }
    }
}
