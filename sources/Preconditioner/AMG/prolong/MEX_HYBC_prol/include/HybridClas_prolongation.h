#pragma once

#include "precision.h"

int HybridClas_prolongation(const int level, const int nthreads,
                            const iReg *vecstart, const iReg nn_A, const iExt nt_A,
                            const iExt *const iat_A, const iReg *const ja_A,
                            const rExt *const coef_A, const iReg *const coef_S,
                            const iReg *const fcnodes, const iReg nr_I, const iReg nc_I,
                            iExt &nt_I, iExt *&iat_I, iReg *&ja_I, rExt *&coef_I);
