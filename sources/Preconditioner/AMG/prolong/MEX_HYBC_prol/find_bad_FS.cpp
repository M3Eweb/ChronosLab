#include "find_bad_FS.h"

void find_bad_FS(const iReg n_FS, const iReg *const ja_FS, const iReg *const WI,
                 const iExt *const iat_A, const iReg *const ja_A,
                 iReg &n_bad_FS, iReg *const ind_bad_FS) {
    n_bad_FS = 0;
    for (iReg k = 0; k < n_FS; ++k) {
        iReg knod = ja_FS[k];
        bool flag_bad_FS = true;
        for (iExt l = iat_A[knod]; l < iat_A[knod + 1]; ++l) {
            iReg lcol = ja_A[l];
            if (WI[lcol] > 0) {
                flag_bad_FS = false;
                break;
            }
        }
        if (flag_bad_FS) {
            ind_bad_FS[n_bad_FS] = k;
            n_bad_FS++;
        }
    }
}
