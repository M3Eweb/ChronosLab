#pragma once

#include <vector>
#include "precision.h"

int ONELP_ProlStripe_EXTI(const iReg firstrow, const iReg lastrow, const iReg nn_loc,
                          const iReg nn_A, const iExt nt_A,
                          const iExt *const iat_A, const iReg *const ja_A,
                          const rExt *const coef_A, const iReg *const coef_S,
                          const iReg *const fcnodes,
                          iReg &nn_P, iExt &nt_P, iExt *iat_P,
                          std::vector<iReg> &ja_P, std::vector<rExt> &coef_P);
