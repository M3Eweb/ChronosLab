#pragma once

#include "precision.h"

void mkiat_Tglo(const int myid, const iReg nrows, const int nthreads,
                const iReg firstrow, iExt **RESTRICT WI,
                const iExt *RESTRICT nnz, iExt *RESTRICT iat_T);
