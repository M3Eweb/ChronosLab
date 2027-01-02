#pragma once

#include "precision.h"

int compress_nsy_fsai(const iReg nn, iExt &nt_FL, iExt &nt_FU,
                      iExt *&iat_FL, iReg *&ja_FL, iExt *&iat_FU, iReg *&ja_FU,
                      rExt *&coef_FL, rExt *&coef_FU,
                      const int num_threads);
