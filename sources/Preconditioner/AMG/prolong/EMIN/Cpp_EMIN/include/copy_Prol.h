#pragma once

#include "precision.h"

void copy_Prol(const int np, const iReg nn, const iReg *fcnode, const iExt *iat_in,
               const iReg *ja_in, const rExt *coef_in, const iExt *iat_out,
               const iReg *ja_out, rExt *coef_out);
