#pragma once

#include <cstdio>
#include "precision.h"

void print_Q(FILE *ofile, const iReg nblk, const iReg ntv,
             const iExt *pt_blk, const rExt *mat_Q);
