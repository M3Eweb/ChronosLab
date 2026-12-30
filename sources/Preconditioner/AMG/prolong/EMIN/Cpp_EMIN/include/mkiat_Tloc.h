#pragma once

#include "precision.h"

void mkiat_Tloc(const iReg nrows, const int nthreads, const iReg firstrow,
                iExt **RESTRICT WI, iExt *RESTRICT iat_T, iExt &nnz);
