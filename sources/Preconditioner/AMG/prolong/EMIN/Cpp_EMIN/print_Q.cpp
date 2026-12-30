#include "print_Q.h"

void print_Q(FILE *ofile, const iReg nblk, const iReg ntv, const iExt *pt_blk,
             const rExt *mat_Q) {
    std::size_t ind_Q = 0;
    iExt irow = 0;
    iExt icol = 0;
    iExt iend = pt_blk[0];
    for (iReg iblk = 0; iblk < nblk; ++iblk) {
        iExt istart = iend;
        iend = pt_blk[iblk + 1];
        iReg nr = static_cast<iReg>(iend - istart);
        std::size_t k = ind_Q;
        for (iExt i = istart; i < iend; ++i) {
            for (iReg j = 0; j < ntv; ++j) {
                std::fprintf(ofile, "%10" PRIiExt " %10" PRIiExt " %25.15e\n",
                             irow + 1, icol + j + 1,
                             mat_Q[k + static_cast<std::size_t>(j) * static_cast<std::size_t>(nr)]);
            }
            ++k;
            ++irow;
        }
        ind_Q += static_cast<std::size_t>(nr) * static_cast<std::size_t>(ntv);
        if (nr > 0) icol += ntv;
    }
}
