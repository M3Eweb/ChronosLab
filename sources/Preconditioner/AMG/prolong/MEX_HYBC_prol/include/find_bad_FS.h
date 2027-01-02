#pragma once

#include "precision.h"

void find_bad_FS(const iReg n_FS, const iReg *const ja_FS, const iReg *const WI,
                 const iExt *const iat_A, const iReg *const ja_A,
                 iReg &n_bad_FS, iReg *const ind_bad_FS);
