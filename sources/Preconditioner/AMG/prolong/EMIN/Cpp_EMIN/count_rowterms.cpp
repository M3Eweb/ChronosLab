#include "count_rowterms.h"

void count_rowterms(const iReg nequ, const iExt nterm, const iReg *RESTRICT ja,
                    iExt *RESTRICT WI) {
    for (iReg i = 0; i < nequ; ++i) {
        WI[i] = 0;
    }
    for (iExt i = 0; i < nterm; ++i) {
        WI[ja[i]]++;
    }
}
