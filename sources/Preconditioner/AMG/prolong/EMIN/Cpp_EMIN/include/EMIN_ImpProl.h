#pragma once

#include "precision.h"

#define EMIN_INFO_SZ 12

int EMIN_ImpProl(const int np, const int itmax, const rExt en_tol, const rExt condmax,
                 const int prec_type, const int sol_type, const iReg nn, const iReg nn_C,
                 const iReg ntv, const iExt nt_patt, const iReg *fcnode, const bool SPDflag,
                 const iExt *iat_A, const iReg *ja_A, const rExt *coef_A, const iExt *iat_Pin,
                 const iReg *ja_Pin, const rExt *coef_Pin, const iExt *iat_patt,
                 const iReg *ja_patt, const rExt *const *TV, iExt *&iat_Pout, iReg *&ja_Pout,
                 rExt *&coef_Pout, double *info, bool verb);
