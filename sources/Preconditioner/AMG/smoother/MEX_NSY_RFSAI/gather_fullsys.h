#pragma once

#include "precision.h"
#include "DEBUG.h"

void gather_fullsys(const iReg irow, const iReg mrow, const iReg *const vecinc,
                    const iReg nn, const iExt *const iat, const iReg *const ja,
                    const rExt *const coef, rExt *full_A, rExt *rhs_L,
                    rExt *rhs_U, bool &null_L, bool &null_U);
