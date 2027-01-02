#pragma once

#include "precision.h"

int NLSP_PCG(const int np, const int prec_type, const iReg nn, const iReg nn_C,
             const iExt nn_K, const iReg ntv, const iExt *perm, const iExt *iperm,
             const rExt Tr_A, const iExt *iat_K, const iReg *ja_K, const rExt *coef_K,
             const rExt *D_inv, const iExt *iat_patt, const iExt *iat_Tpatt,
             const iExt *pt_Z, const iReg *pt_col_Z, const rExt *mat_Z, const rExt *vec_f,
             const int itmax, int &iter, rExt &relres, rExt *vec_P);
