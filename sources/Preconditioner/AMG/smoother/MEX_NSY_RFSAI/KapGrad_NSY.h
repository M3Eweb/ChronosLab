#pragma once

#include <algorithm>
#include <cmath>
#include "precision.h"
#include "DEBUG.h"
#include "ri_sortsplit_nsy.h"
#include "heapsort.hpp"

void KapGrad_NSY(const int istep, const iReg irow, iReg &mrow, const iReg jendbloc,
                 const iReg lfil, const iExt *RESTRICT iat, const iReg *RESTRICT ja,
                 const rExt *RESTRICT coef, const rExt *RESTRICT coef_T,
                 const rExt *RESTRICT sol_L, const rExt *RESTRICT sol_U,
                 iReg *RESTRICT IWN, iReg *RESTRICT JWN,
                 rExt *RESTRICT WR_L, rExt *RESTRICT WR_U);
