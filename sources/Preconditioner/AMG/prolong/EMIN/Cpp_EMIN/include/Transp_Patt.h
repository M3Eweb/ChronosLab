#pragma once

#include "precision.h"

int Transp_Patt(const int nthreads, const iReg nrows, const iReg ncols, const iExt nterm,
                const iExt *RESTRICT iat, const iReg *RESTRICT ja,
                iExt *RESTRICT iat_T, iReg *RESTRICT ja_T, iExt *RESTRICT perm,
                iExt *RESTRICT iperm);
