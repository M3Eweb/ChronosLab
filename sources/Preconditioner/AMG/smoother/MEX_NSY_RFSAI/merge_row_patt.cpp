#include "merge_row_patt.h"

iExt count_merged_row_patt(const iExt len_1, const iReg *const ja_1,
                           const iExt len_2, const iReg *const ja_2) {
    iExt ind_1 = 0, ind_2 = 0, len = 0;
    while (ind_1 < len_1 && ind_2 < len_2) {
        if (ja_1[ind_1] < ja_2[ind_2]) {
            ++ind_1;
        } else if (ja_2[ind_2] < ja_1[ind_1]) {
            ++ind_2;
        } else {
            ++ind_1;
            ++ind_2;
        }
        ++len;
    }
    len += (len_1 - ind_1) + (len_2 - ind_2);
    return len;
}

void merge_row_patt(const iExt len_1, const iReg *const ja_1, const rExt *const coef_1,
                    const iExt len_2, const iReg *const ja_2, const rExt *const coef_2,
                    iExt &len_3, iReg *const ja_3, rExt *const coef_3) {
    (void)coef_2;
    iExt ind_1 = 0, ind_2 = 0, ind_3 = 0;
    while (ind_1 < len_1 && ind_2 < len_2) {
        if (ja_1[ind_1] < ja_2[ind_2]) {
            ja_3[ind_3] = ja_1[ind_1];
            coef_3[ind_3] = coef_1[ind_1];
            ++ind_1;
        } else if (ja_2[ind_2] < ja_1[ind_1]) {
            ja_3[ind_3] = ja_2[ind_2];
            coef_3[ind_3] = 0.0;
            ++ind_2;
        } else {
            ja_3[ind_3] = ja_1[ind_1];
            coef_3[ind_3] = coef_1[ind_1];
            ++ind_1;
            ++ind_2;
        }
        ++ind_3;
    }
    while (ind_1 < len_1) {
        ja_3[ind_3] = ja_1[ind_1];
        coef_3[ind_3] = coef_1[ind_1];
        ++ind_1;
        ++ind_3;
    }
    while (ind_2 < len_2) {
        ja_3[ind_3] = ja_2[ind_2];
        coef_3[ind_3] = 0.0;
        ++ind_2;
        ++ind_3;
    }
    len_3 = ind_3;
}
