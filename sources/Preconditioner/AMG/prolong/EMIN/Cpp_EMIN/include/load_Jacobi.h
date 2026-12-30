#pragma once

#include "precision.h"

void load_Jacobi(const int np, const iReg nn, const iExt *iat_patt,
                 const iExt *iat, const iReg *ja, const rExt *coef, rExt *scr,
                 rExt *D_inv);
