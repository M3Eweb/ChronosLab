#pragma once

#include "precision.h"

void count_rowterms(const iReg nequ, const iExt nterm, const iReg *RESTRICT ja,
                    iExt *RESTRICT WI);
