#pragma once

#include "precision.h"

int readCSRmat(iReg *nrows, iReg *ncols, iExt *nterms, iExt **ia, iReg **ja,
               rExt **coef, const char *fname, bool BINREAD);
