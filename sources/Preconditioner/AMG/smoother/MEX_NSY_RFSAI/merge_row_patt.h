#pragma once

#include "precision.h"

iExt count_merged_row_patt(const iExt len_1, const iReg *const ja_1,
                           const iExt len_2, const iReg *const ja_2);

void merge_row_patt(const iExt len_1, const iReg *const ja_1, const rExt *const coef_1,
                    const iExt len_2, const iReg *const ja_2, const rExt *const coef_2,
                    iExt &len_3, iReg *const ja_3, rExt *const coef_3);
