#pragma once

#include "precision.h"

int gather_B_Z(const int np, const iReg nn, const iReg nn_C, const iReg ntv,
               const iReg *fcnode, const iExt *iat_patt, const iReg *ja_patt,
               const iExt *iat_Tpatt, const iReg *ja_Tpatt,
               const iExt *iat_A, const iReg *ja_A, const rExt *coef_A,
               const rExt *const *TV, iExt *&pt_Z, iReg *&pt_col_Z, rExt *&mat_Z,
               rExt *&vec_f, rExt *coef_P0);
