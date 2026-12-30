#pragma once

#include "precision.h"

int Compute_nsy_rfsai(const int nstep, const int step_size, const rExt eps,
                      const iReg nn_A, const iExt *iat_A, const iReg *ja_A,
                      const rExt *coef_A,
                      iExt *&iat_FL, iReg *&ja_FL, rExt *&coef_FL,
                      iExt *&iat_FU, iReg *&ja_FU, rExt *&coef_FU,
                      const int num_threads);
