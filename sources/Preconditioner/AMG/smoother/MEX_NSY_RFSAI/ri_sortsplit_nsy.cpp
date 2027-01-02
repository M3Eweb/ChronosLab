#include "ri_sortsplit_nsy.h"

void ri_sortsplit_nsy(const iReg n, const iReg ncut, rExt *R_vec, iReg *I_vec) {
    iReg first = 1;
    iReg last = n;
    if (ncut < first || ncut > last) return;

    while (true) {
        iReg mid = first;
        rExt val = R_vec[mid - 1];

        for (iReg j = first + 1; j <= last; ++j) {
            if (R_vec[j - 1] > val) {
                ++mid;
                rExt tmp = R_vec[mid - 1];
                iReg itmp = I_vec[mid - 1];
                R_vec[mid - 1] = R_vec[j - 1];
                I_vec[mid - 1] = I_vec[j - 1];
                R_vec[j - 1] = tmp;
                I_vec[j - 1] = itmp;
            }
        }

        rExt tmp = R_vec[mid - 1];
        R_vec[mid - 1] = R_vec[first - 1];
        R_vec[first - 1] = tmp;

        iReg itmp = I_vec[mid - 1];
        I_vec[mid - 1] = I_vec[first - 1];
        I_vec[first - 1] = itmp;

        if (mid == ncut) return;
        if (mid > ncut) {
            last = mid - 1;
        } else {
            first = mid + 1;
        }
    }
}
