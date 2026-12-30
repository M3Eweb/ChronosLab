////////////////////////////////////////////////
#include <omp.h>
#include <iostream>
#include <fstream>
#include <sstream>  // std::stringstream
#include <string>   // std::string
#define DEBUG false
//#define DEBUG true
//////////////////////////////////////////////////

#include "FilterProl_stripe.h"

#define RCOND 1.e-12

int FilterProl_stripe(const rExt perc, const rExt tol, const iReg firstrow,
                      const iReg nrows, const iReg nn_P, iExt *iat_P, iReg *ja_P,
                      rExt *coef_P, const iReg ntv, const rExt *const *TV,
                      iExt &nt_PF_loc, iExt *&iat_PF, iReg *&ja_PF, rExt *&coef_PF){
   (void)firstrow;
   (void)nn_P;

   ////////////////////////////
   std::ofstream ofile;
   if (DEBUG){
   int myid = omp_get_thread_num();
   std::stringstream ss;
   ss << myid;
   std::string myid_label = ss.str();
   std::string logfile_name = "PLOGFILE_" + myid_label + ".txt";
   ofile.open (logfile_name);
   }
   ////////////////////////////

   // Count the maximal number of entries per row
   iReg mmax = 0;
   iExt iend_P = iat_P[0];
   for (iReg irow = 0; irow < nrows; irow++){
      iExt istart_P = iend_P;
      iend_P = iat_P[irow+1];
      mmax = std::max(mmax, static_cast<iReg>(iend_P - istart_P));
   }

   // Query workspace for dgelsy
   lapack_int *dummy_int = nullptr;
   double *dummy_double = nullptr;
   lapack_int optimal_lwork;
   lapack_int rank_out;
   double db_lwork;
   double rcond = RCOND;
   lapack_int ierr_lapack;
   ierr_lapack = LAPACKE_dgelsy_work(LAPACK_COL_MAJOR,static_cast<lapack_int>(ntv),
                 static_cast<lapack_int>(mmax),1,dummy_double,
                 static_cast<lapack_int>(ntv),dummy_double,
                 static_cast<lapack_int>(std::max(ntv,mmax)),dummy_int,rcond,&rank_out,
                 &db_lwork,-1);
   if (ierr_lapack != 0) return 2;
   optimal_lwork = static_cast<lapack_int>(db_lwork);
   ///////////////////////////////////////
   if (DEBUG){
   ofile << "mmax " << mmax << std::endl;
   ofile << "optimal_lwork " << optimal_lwork << std::endl;
   ofile.flush();
   }
   ///////////////////////////////////////

   // Allocate scratches
   lapack_int* JPVT = (lapack_int*) malloc(mmax*sizeof(lapack_int));
   double* full_SYS = (double*) malloc((mmax*ntv)*sizeof(double));
   double* lapack_WORK = (double*) malloc(optimal_lwork*sizeof(double));
   if (JPVT == nullptr || full_SYS == nullptr || lapack_WORK == nullptr) return 1;

   // Init pointer of the output matrix
   iExt ind_PF = 0;
   iat_PF[0] = 0;

   // Loop over rows
   double perc_100 = perc / 100.0;
   iend_P = iat_P[0];
   for (iReg irow = 0; irow < nrows; irow++){

      iExt istart_P = iend_P;
      iend_P = iat_P[irow+1];
      iReg nt = static_cast<iReg>(iend_P - istart_P);

      // Sort the row entries in absolute value
      abs_ri_heapsort(&(coef_P[istart_P]),&(ja_P[istart_P]),nt);

      // Compute the absolute norm of the row
      double row_nrm = abs_norm(nt,&(coef_P[istart_P]));

      // Compute threshold (sum of the entries to retain)
      double threshold = perc_100*row_nrm;

      double cum_sum = 0.0;
      iReg k_remove = nt;
      while (cum_sum < threshold){
         k_remove--;
         cum_sum += std::fabs(coef_P[istart_P+k_remove]);
      }
      iReg k_retain = nt - k_remove;
      if (k_retain < ntv){
         k_retain = std::min(nt,ntv);
         k_remove = nt - k_retain;
      }
      ///////////////////////////////////////
      if (DEBUG){
      ofile << "IROW " << irow << std::endl;
      ofile << "row_nrm " << row_nrm << std::endl;
      ofile << "threshold " << threshold << std::endl;
      ofile << "k_remove " << k_remove << std::endl;
      ofile << "k_retain " << k_retain << std::endl;
      ofile << "nt " << nt << std::endl;
      }
      ///////////////////////////////////////

      // Compute a correction whose norm is sufficiently small
      double abs_tol = tol*row_nrm;
      while (true){

         // Exit if there are no entries to remove
         if (k_remove == 0) {
            std::fill_n(&(coef_PF[ind_PF]),nt,0.0);
            break;
         }

         // Create the rhs
         for (iReg i = 0; i < ntv; i++) coef_PF[ind_PF+i] = 0.0;
         for (iReg i = 0; i < k_remove; i++){
            iReg jcol = ja_P[istart_P+i];
            double fac = coef_P[istart_P+i];
            for (iReg j = 0; j < ntv; j++) coef_PF[ind_PF+j] += fac*TV[jcol][j];
         }

         // Create the dense overdetermined system
         double *pt_SYS = full_SYS;
         for (iReg i = k_remove; i < nt; i++){
            iReg jcol = ja_P[istart_P+i];
            for (iReg j = 0; j < ntv; j++) pt_SYS[j] = TV[jcol][j];
            pt_SYS += ntv;
         }

         ///////////////////////////////////////
         if (DEBUG){
         ofile << "PRIMA DI LAPACK" << std::endl;
         ofile << "SYS:" << std::endl;
         for (int i = 0; i < ntv; i++){
            for (int j = 0; j < (k_retain); j++){
               ofile << full_SYS[j*ntv+i] << " ";
            }
            ofile << std::endl;
         }
         ofile << "RHS:" << std::endl;
         for (int i = 0; i < ntv; i++) ofile << coef_PF[ind_PF+i] << std::endl;
         ofile << "optimal_lwork " << optimal_lwork << std::endl;
         ofile.flush();
         }
         ///////////////////////////////////////

         // Solve the overdetermined system
         for (iReg i = 0; i < k_retain; i++) JPVT[i] = 0;
         ierr_lapack = LAPACKE_dgelsy_work(LAPACK_COL_MAJOR,static_cast<lapack_int>(ntv),
                       static_cast<lapack_int>(k_retain),1,full_SYS,
                       static_cast<lapack_int>(ntv),&(coef_PF[ind_PF]),
                       static_cast<lapack_int>(std::max(k_retain,ntv)),JPVT,rcond,
                       &rank_out,lapack_WORK,optimal_lwork);
         if (DEBUG) {
            ofile << "ierr_lapack " << ierr_lapack << "rank_out " << rank_out<< std::endl;
         }
         if (ierr_lapack != 0) return 2;
         ////////////////////////////////////////////
         if (DEBUG){
         ofile << "SOL: " << k_retain << std::endl;
         for (int i = 0; i < k_retain; i++) ofile << coef_PF[ind_PF+i] << std::endl;
         }
         ////////////////////////////////////////////

         // Compute the norm of the correction
         double nrm_h = abs_norm(k_retain,&(coef_PF[ind_PF]));

         ////////////////////////////////////////////
         if (DEBUG){
            ofile << "nrm_h: " << nrm_h << std::endl;
            ofile << "nrm_h " << nrm_h << " " << abs_tol << std::endl;
         }
         ////////////////////////////////////////////

         // Check if the solution is correct and do not alter previous row_norm
         if ( nrm_h > abs_tol || rank_out < ntv){
            iReg k_add = 1 + static_cast<iReg>(0.3*static_cast<double>(k_retain));
            k_retain = std::min(k_add+k_retain,nt);
            k_remove = nt - k_retain;
            ////////////////////////////////////////////
            if (DEBUG){
               ofile << "AUMENTO" << std::endl;
               ofile << "k_retain new: " << k_retain << std::endl;
            }
            ////////////////////////////////////////////
         } else {
            break;
         }

      }

      // Store this row
      for (iReg i = 0; i < k_retain; i++){
         ja_PF[ind_PF+i] = ja_P[istart_P+k_remove+i];
         coef_PF[ind_PF+i] += coef_P[istart_P+k_remove+i];
         ///////////////////////////////////////////////
         if (DEBUG){
         ofile << ja_PF[ind_PF+i] << " |  " << coef_PF[ind_PF+i] << std::endl;
         }
         ///////////////////////////////////////////////
      }
      // Sort the row
      ir_heapsort(&(ja_PF[ind_PF]),&(coef_PF[ind_PF]),k_retain);
      ind_PF += k_retain;
      iat_PF[irow+1] = ind_PF;

   }
   nt_PF_loc = ind_PF; 

   // Free scratch vectors
   free(JPVT);
   free(full_SYS);
   free(lapack_WORK);

   return 0;

}
