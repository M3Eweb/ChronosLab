#include "print_Z.h"

void print_Z(FILE *ofile, const iReg nblk, const iReg ntv, const iExt *pt_blk,
             const rExt *mat_Z) {
    std::size_t ind_Z = 0;
    iExt irow = 0;
    iExt icol = 0;
    iExt iend = pt_blk[0];
    for (iReg iblk = 0; iblk < nblk; ++iblk) {
        iExt istart = iend;
        iend = pt_blk[iblk + 1];
        iReg nr = static_cast<iReg>(iend - istart);
        std::size_t k = ind_Z;
        for (iExt i = istart; i < iend; ++i) {
            for (iReg j = 0; j < nr - ntv; ++j) {
                std::fprintf(ofile, "%10" PRIiExt " %10" PRIiExt " %25.15e\n",
                             irow + 1, icol + j + 1,
                             mat_Z[k + static_cast<std::size_t>(j) * static_cast<std::size_t>(nr)]);
            }
            ++k;
            ++irow;
        }
        ind_Z += static_cast<std::size_t>(nr) * static_cast<std::size_t>(nr - ntv);
        if (nr > 0) icol += nr - ntv;
    }
}
