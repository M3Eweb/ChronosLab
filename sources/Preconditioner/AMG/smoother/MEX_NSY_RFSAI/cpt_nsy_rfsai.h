#pragma once

#include "precision.h"

int cpt_nsy_rfsai(const int nstep, const int step_size, const rExt eps,
                  const iReg nn_A, const iExt nt_A, const rExt *diag_A,
                  const iExt *iat_A, const iReg *ja_A, const rExt *coef_A,
                  const rExt *coef_AT, iExt *&iat_FL, iReg *&ja_FL,
                  rExt *&coef_FL, rExt *&coef_FUT,
                  const int num_threads = 1);
