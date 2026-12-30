#pragma once

#include "precision.h"

int gather_K(const int np, const iReg nn, const iReg nn_C,
             const iExt *iat_A, const iReg *ja_A, const rExt *coef_A,
             const iExt *iat_Pcol, const iReg *ja_Pcol, iReg &max_nrows_blk,
             iExt &max_nterm_blk, iExt &nn_K, iExt *&iat_K, iReg *&ja_K,
             rExt *&coef_K);
