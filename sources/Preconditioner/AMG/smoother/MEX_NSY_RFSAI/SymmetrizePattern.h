#pragma once

#include "precision.h"

int SymmetrizePattern(const iReg nrows, iExt *&iat, iReg *&ja, rExt *&coef,
                      rExt *&coef_T, const int num_threads);
