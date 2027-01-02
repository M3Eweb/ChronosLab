#pragma once

#include "precision.h"

int gather_B_QR(const int np, const rExt condmax, const iReg nn, const iReg nn_C,
                const iReg ntv, const iReg *fcnode, const iExt *iat_patt, const iReg *ja_patt,
                const rExt *const *TV, rExt *&mat_Q, rExt *coef_P0);
