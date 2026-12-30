#pragma once

#include "precision.h"

int gather_B_dump(const int np, const iReg nn, const iReg nn_C, const iReg ntv,
                  const iReg *fcnode, const iExt *iat_patt, const iReg *ja_patt,
                  const rExt *const *TV, rExt *&mat_B);
