#pragma once

#include "precision.h"

int DEFL_GMRES_matfree(const int np, const int prec_type, const int sol_type, const iReg nn,
                       const iReg nn_C, const iExt nn_K, const iReg ntv, const iExt *perm,
                       const iExt *iperm, const rExt *D_inv, const iExt *iat_A,
                       const iReg *ja_A, const rExt *coef_A, const iExt *iat_patt,
                       const iReg *ja_patt, const iExt *iat_Tpatt, const iReg *ja_Tpatt,
                       const rExt *mat_Q, const rExt *vec_P0, const rExt *vec_f,
                       const int itmax, const rExt energy_tol, int &iter, rExt *vec_DP,
                       bool verb);
