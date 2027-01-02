#include "find_dist2CC.h"

void find_dist2CC(const iReg n_bad_FS, const iReg *const ind_bad_FS, const iReg *const ja_FS,
                  const iExt *const iat_A, const iReg *const ja_A, const rExt *const coef_A,
                  const iReg *const coef_S, const iReg *const fcnodes,
                  iReg &n_CC_2, iReg *const ja_CC_2, rExt *const coef_CC_2, iReg *const deg_CC_2) {
    n_CC_2 = 0;
    for (iReg k = 0; k < n_bad_FS; ++k) {
        iReg knod = ja_FS[ind_bad_FS[k]];
        for (iExt l = iat_A[knod]; l < iat_A[knod + 1]; ++l) {
            if (coef_S[l] > 0) {
                iReg lcol = ja_A[l];
                if (fcnodes[lcol] >= 0) {
                    if (deg_CC_2[lcol] == 0) {
                        ja_CC_2[n_CC_2] = lcol;
                        coef_CC_2[n_CC_2] = coef_A[l];
                        n_CC_2++;
                    }
                    deg_CC_2[lcol]++;
                }
            }
        }
    }
}
