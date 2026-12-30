#include "Compute_nsy_rfsai.h"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <omp.h>
#include "cpt_nsy_rfsai.h"
#include "compress_nsy_fsai.h"
#include "SymmetrizePattern.h"
#include "extract_diag.h"
#include "wrCSRmat.h"

using namespace std;

int Compute_nsy_rfsai(const int nstep, const int step_size, const rExt eps,
                      const iReg nn_A, const iExt *iat_A, const iReg *ja_A,
                      const rExt *coef_A,
                      iExt *&iat_FL, iReg *&ja_FL, rExt *&coef_FL,
                      iExt *&iat_FU, iReg *&ja_FU, rExt *&coef_FU,
                      const int num_threads) {
    int ierr = 0;

    if (false) {
        cout << "Printing input Matrix" << endl;
        FILE *ofile = fopen("mat_input.csr", "w");
        if (!ofile) exit(1);
        wrCSRmat(ofile, false, nn_A, iat_A, ja_A, coef_A);
        fclose(ofile);
    }

    rExt *diag_A = nullptr;
    extract_diag(nn_A, iat_A, ja_A, coef_A, diag_A, num_threads);

    iExt nt_A = iat_A[nn_A];
    iExt *iat_Asym = static_cast<iExt*>(malloc((static_cast<std::size_t>(nn_A) + 1) * sizeof(iExt)));
    iReg *ja_Asym = static_cast<iReg*>(malloc(static_cast<std::size_t>(nt_A) * sizeof(iReg)));
    rExt *coef_Asym = static_cast<rExt*>(malloc(static_cast<std::size_t>(nt_A) * sizeof(rExt)));
    rExt *coef_AT = nullptr;

    auto cleanup = [&]() {
        free(diag_A);
        free(iat_Asym);
        free(ja_Asym);
        free(coef_Asym);
        free(coef_AT);
    };

    if (iat_Asym == nullptr || ja_Asym == nullptr || coef_Asym == nullptr) {
        cleanup();
        cout << "Error in allocating symmetrize pattern A" << endl;
        return 1;
    }
    memcpy(iat_Asym, iat_A, (static_cast<std::size_t>(nn_A) + 1) * sizeof(iExt));
    memcpy(ja_Asym, ja_A, static_cast<std::size_t>(nt_A) * sizeof(iReg));
    memcpy(coef_Asym, coef_A, static_cast<std::size_t>(nt_A) * sizeof(rExt));

    ierr = SymmetrizePattern(nn_A, iat_Asym, ja_Asym, coef_Asym, coef_AT, num_threads);
    if (ierr != 0) {
        cleanup();
        cout << "Error in SymmetrizePattern" << endl;
        return 2;
    }

    ierr = cpt_nsy_rfsai(nstep, step_size, eps, nn_A, nt_A, diag_A, iat_Asym, ja_Asym, coef_Asym,
                         coef_AT, iat_FL, ja_FL, coef_FL, coef_FU, num_threads);
    if (ierr != 0) {
        cleanup();
        cout << "Error in cpt_nsy_rfsai" << endl;
        return 3;
    }

    iExt nt_FL = 0;
    iExt nt_FU = 0;
    ierr = compress_nsy_fsai(nn_A, nt_FL, nt_FU, iat_FL, ja_FL, iat_FU, ja_FU, coef_FL, coef_FU, num_threads);
    if (ierr != 0) {
        cleanup();
        cout << "Error in compress_nsy_fsai" << endl;
        return 4;
    }

    cleanup();
    return 0;
}
