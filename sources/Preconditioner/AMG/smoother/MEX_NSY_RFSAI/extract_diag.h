#pragma once

#include "precision.h"

void extract_diag(const iReg nrows, const iExt *const iat, const iReg *const ja,
                  const rExt *const coef, rExt *&diag, const int num_threads);
