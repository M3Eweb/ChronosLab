#pragma once

#include "precision.h"

void mult_K_matfree(const int np, const iReg nn_C, const iExt *iat_A, const iReg *ja_A,
                    const rExt *coef_A, const iExt *iat_Pcol, const iReg *ja_Pcol,
                    const rExt *vec_x, rExt *vec_y);
