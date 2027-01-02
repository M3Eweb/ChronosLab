#pragma once

#include "precision.h"

int FilterComp(const int nthreads, const rExt tau, const iReg nn_A,
               iExt *iat_A, iReg *ja_A, rExt *coef_A, const iExt nt_patt,
               const iExt *iat_patt, const iReg *ja_patt, const iReg ntv,
               const rExt *const *TV, iExt &nt_AC, iExt *&iat_AC,
               iReg *&ja_AC, rExt *&coef_AC);
