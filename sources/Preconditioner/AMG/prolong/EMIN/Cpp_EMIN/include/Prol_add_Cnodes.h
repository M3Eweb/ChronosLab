#pragma once

#include "precision.h"

int Prol_add_Cnodes(const int np, const iReg nn, const iReg nn_C,
                    const iReg *RESTRICT fcnode, const iExt *RESTRICT iat_in,
                    const iReg *RESTRICT ja_in, const rExt *RESTRICT coef_in,
                    iExt *&iat_out, iReg *&ja_out, rExt *&coef_out);
