#pragma once

#include "precision.h"

int FilterProl(const int nthreads, const rExt perc, const rExt tol,
               const iReg nn_P, iExt *iat_P, iReg *ja_P, rExt *coef_P,
               const iReg ntv, const rExt *const *TV, iExt &nt_PF, iExt *&iat_PF,
               iReg *&ja_PF, rExt *&coef_PF);
