#pragma once

#include "precision.h"

int transpose(const iReg nrows, const iReg ncols, const iExt *const iat,
              const iReg *const ja, const rExt *const coef,
              iExt *&iat_T, iReg *&ja_T, rExt *&coef_T,
              const int num_threads);
