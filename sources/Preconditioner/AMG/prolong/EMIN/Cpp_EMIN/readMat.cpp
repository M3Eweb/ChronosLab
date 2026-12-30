#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "readMat.h"

// Fixed-width on-disk binary structures matching legacy 32-bit CSR format.
struct header { int32_t nr, nt; };
struct row { int32_t ii, jj; double aa; };

static void irow2iat(iReg nr, iExt nt, const iReg *irow, iExt *iat) {
    iReg irow_old = 0;
    for (iExt k = 0; k < nt; ++k) {
        iReg irow_new = irow[k];
        if (irow_new > irow_old) {
            for (iReg j = irow_old; j < irow_new; ++j) iat[j] = k;
            irow_old = irow_new;
        }
    }
    for (iReg j = irow_old; j <= nr; ++j) iat[j] = nt;
}

static int readBinaryMatrix(const char *filename, iReg *nr, iReg *nc, iExt *nt,
                            iExt **iat, iReg **ja, rExt **coef) {
    FILE *fid = std::fopen(filename, "rb");
    if (!fid) return -1;

    header hdr_var;
    if (!std::fread(&hdr_var, sizeof(header), 1, fid)) {
        std::fclose(fid);
        return -2;
    }

    *nr = static_cast<iReg>(hdr_var.nr);
    *nc = *nr;
    *nt = static_cast<iExt>(hdr_var.nt);
    std::printf("Matrix rows %" PRIiReg " columns %" PRIiReg " nterm %" PRIiExt "\n", *nr, *nc, *nt);

    *iat  = static_cast<iExt*>(std::malloc((static_cast<std::size_t>(*nr) + 1) * sizeof(iExt)));
    iReg *irow = static_cast<iReg*>(std::malloc(static_cast<std::size_t>(*nt) * sizeof(iReg)));
    *ja   = static_cast<iReg*>(std::malloc(static_cast<std::size_t>(*nt) * sizeof(iReg)));
    *coef = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(*nt) * sizeof(rExt)));

    if (!irow || !*iat || !*ja || !*coef) {
        std::free(irow);
        std::fclose(fid);
        return -3;
    }

    row row_var;
    for (iExt i = 0; i < *nt; ++i) {
        if (!std::fread(&row_var, sizeof(row), 1, fid)) {
            std::free(irow);
            std::fclose(fid);
            return static_cast<int>(i + 1);
        }
        irow[i] = static_cast<iReg>(row_var.ii);
        (*ja)[i] = static_cast<iReg>(row_var.jj) - 1;
        (*coef)[i] = row_var.aa;
    }
    std::fclose(fid);

    irow2iat(*nr, *nt, irow, *iat);
    std::free(irow);
    return 0;
}

static int readASCIIMatrix(const char *filename, iReg *nr, iReg *nc, iExt *nt,
                           iExt **iat, iReg **ja, rExt **coef) {
    FILE *fid = std::fopen(filename, "r");
    if (!fid) return -1;

    long long nr_in = 0, nt_in = 0;
    if (std::fscanf(fid, "%lld %lld", &nr_in, &nt_in) != 2) {
        std::fclose(fid);
        return -2;
    }

    *nr = static_cast<iReg>(nr_in);
    *nc = *nr;
    *nt = static_cast<iExt>(nt_in);
    std::printf("Matrix rows %" PRIiReg " columns %" PRIiReg " nterm %" PRIiExt "\n", *nr, *nc, *nt);

    *iat  = static_cast<iExt*>(std::malloc((static_cast<std::size_t>(*nr) + 1) * sizeof(iExt)));
    iReg *irow = static_cast<iReg*>(std::malloc(static_cast<std::size_t>(*nt) * sizeof(iReg)));
    *ja   = static_cast<iReg*>(std::malloc(static_cast<std::size_t>(*nt) * sizeof(iReg)));
    *coef = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(*nt) * sizeof(rExt)));

    if (!irow || !*iat || !*ja || !*coef) {
        std::free(irow);
        std::fclose(fid);
        return -3;
    }

    for (iExt i = 0; i < *nt; ++i) {
        long long ii = 0, jj = 0;
        double aa = 0.0;
        if (std::fscanf(fid, "%lld %lld %lf", &ii, &jj, &aa) != 3) {
            std::free(irow);
            std::fclose(fid);
            return static_cast<int>(i + 1);
        }
        irow[i] = static_cast<iReg>(ii);
        (*ja)[i] = static_cast<iReg>(jj) - 1;
        (*coef)[i] = aa;
    }
    std::fclose(fid);

    irow2iat(*nr, *nt, irow, *iat);
    std::free(irow);
    return 0;
}

int readCSRmat(iReg *nrows, iReg *ncols, iExt *nterm, iExt **ia, iReg **ja,
               rExt **coef, const char *fname, bool BINREAD) {
    std::printf("Matrix file %s\n", fname);
    int ierr = BINREAD
        ? readBinaryMatrix(fname, nrows, ncols, nterm, ia, ja, coef)
        : readASCIIMatrix(fname, nrows, ncols, nterm, ia, ja, coef);
    return (ierr != 0) ? 1 : 0;
}
