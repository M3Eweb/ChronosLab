#pragma once

#include "precision.h"

int TWOLP_ProlStripe_EXTI(const iReg firstrow, const iReg lastrow, const iReg nn_loc,
                          const iReg nn_A, const iExt nt_A, const iExt ntmax_P,
                          const iExt *const iat_A, const iReg *const ja_A,
                          const rExt *const coef_A, const iReg *const coef_S,
                          const iExt *const iat_C, const iReg *const ja_C,
                          const rExt *const coef_C, const iReg *const fcnodes,
                          iReg &nn_P, iExt &nt_P, iExt *iat_P, iReg *ja_P,
                          rExt *coef_P);
