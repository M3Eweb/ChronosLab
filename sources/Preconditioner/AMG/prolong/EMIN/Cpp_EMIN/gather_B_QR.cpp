#include <stdlib.h>
#include <omp.h>
#include <limits>
#include "emin_blas.h"     // to use: DGEMV
//////////////////////////////////
#include "inl_blas1.h"
#include <iostream>
#include <stdio.h>
#include <cmath>
//////////////////////////////////

#include "DebEnv.h"
#include "parm_EMIN.h"

#define PRINT_LOC_INFO 0
#define PRINT_LOC_INFO_ALL 0

/*****************************************************************************************
 *
 * This function gathers from the prolongation pattern (given by rows) and the test vector
 * array TV, the block diagonal matrix B that is used to enforce the constraint. B is
 * immediately factorized with QR and only Q is returned.
 *
 * Error code:
 *
 * 0 ---> successful run
 * 1 ---> allocation error for global scratches
 * 2 ---> allocation error for private scratches
 * 3 ---> allocation error for the final output
 * 4 ---> lapack error
 *
*****************************************************************************************/
#include "gather_B_QR.h"

int gather_B_QR(const int np, const rExt condmax, const iReg nn, const iReg nn_C,
                const iReg ntv, const iReg *fcnode, const iExt *iat_patt, const iReg *ja_patt,
                const rExt *const *TV, rExt *&mat_Q, rExt *coef_P0)
{
   int ierr = 0;

   iExt nrows_Q = iat_patt[nn];
   std::size_t nterm_Q = static_cast<std::size_t>(ntv) * static_cast<std::size_t>(nrows_Q);
   mat_Q = (rExt*) malloc(nterm_Q * sizeof(rExt));
   if (mat_Q == nullptr) return ierr = 3;

   char const *chn = "N", *cht = "T";
   rExt const one = 1.0, mone = -1.0, zero = 0.0;
   lapack_int const oneint = 1;

   iReg *c2glo = (iReg*) malloc(static_cast<std::size_t>(nn_C) * sizeof(iReg));
   if (c2glo == nullptr) return ierr = 1;

   #pragma omp parallel num_threads(np)
   {
      int mythid = omp_get_thread_num();
      iReg bsize = nn / np;
      iReg resto = nn % np;
      iReg firstcol, ncolth, lastcol;
      if (mythid <= resto) {
         ncolth = bsize + 1;
         firstcol = mythid * ncolth;
         if (mythid == resto) ncolth--;
      } else {
         ncolth = bsize;
         firstcol = mythid * bsize + resto;
      }
      lastcol = firstcol + ncolth;

      rExt *BB_blk = nullptr;
      rExt *QQ_blk = nullptr;
      rExt *v1 = nullptr;
      rExt *v2 = nullptr;
      rExt *v3 = nullptr;
      FILE *log = nullptr;
      FILE *reslog = nullptr;
      if (DEBUG){
         iReg NRMAX = 0;
         for (iReg i = 0; i < nn; i++) NRMAX = std::max(NRMAX, static_cast<iReg>(iat_patt[i+1]-iat_patt[i]));
         BB_blk = (rExt*) malloc(static_cast<std::size_t>(NRMAX)*6*sizeof(rExt));
         QQ_blk = (rExt*) malloc(static_cast<std::size_t>(NRMAX)*6*sizeof(rExt));
         v1 = (rExt*) malloc(static_cast<std::size_t>(NRMAX)*sizeof(rExt));
         v2 = (rExt*) malloc(static_cast<std::size_t>(NRMAX)*sizeof(rExt));
         v3 = (rExt*) malloc(static_cast<std::size_t>(NRMAX)*sizeof(rExt));
         char filename[100];
         snprintf(filename, sizeof(filename), "LOGGO_%02d", mythid);
         log = fopen(filename,"w");
         snprintf(filename, sizeof(filename), "RANDRES_%02d", mythid);
         reslog = fopen(filename,"w");
      }

      iExt pos_g = iat_patt[firstcol];
      std::size_t pos_Q = static_cast<std::size_t>(pos_g) * static_cast<std::size_t>(ntv);

      if (DEBUG){
         fprintf(DebEnv.t_logfile[mythid],"XX-->pos_g %" PRIiExt " size nrows_Q %" PRIiExt " true %" PRIiExt "\n",
                 pos_g, nrows_Q, static_cast<iExt>(nn)*static_cast<iExt>(ntv));
      }
      rExt *g_scr = (rExt*) malloc(static_cast<std::size_t>(ntv)*sizeof(rExt));
      rExt *BB_scr = &(mat_Q[pos_Q]);

      iReg nrmax_blk = 0;
      iExt istart, iend;
      iend = iat_patt[firstcol];
      for (iReg i = firstcol+1; i <= lastcol; i++){
         istart = iend;
         iend = iat_patt[i];
         nrmax_blk = std::max(nrmax_blk, static_cast<iReg>(iend-istart));
      }
      if (DEBUG){
         fprintf(DebEnv.t_logfile[mythid],"NEL CALCOLO LWORK\n");
         fprintf(DebEnv.t_logfile[mythid],"lnrmax_blk %" PRIiReg "\n", nrmax_blk);
         fflush(DebEnv.t_logfile[mythid]);
      }

      // Query work space for DGEQRF and DORGQR
      lapack_int ierr_lapack;
      lapack_int l_nn = static_cast<lapack_int>(std::max(ntv,nrmax_blk));
      lapack_int l_mm = static_cast<lapack_int>(ntv);
      lapack_int l_kk = static_cast<lapack_int>(ntv);
      double query_work;
      double *SIGMA = nullptr;      // (DI DIMENSIONE l_nn == nr_BB_loc)
      double *dummy_U = nullptr;    // (FASULLO NON VIENE USATO)
      double *VT = nullptr;         // (DI DIMENSIONE l_mm*l_mm = ntv*ntv)  
      double *tau = nullptr;
      double *work = nullptr;
      std::size_t ind_BB = 0;
      std::size_t ind_tau = 0;
      std::size_t nnz_BB = 0;

      lapack_int lwork = -1;
      char const *cho = "o", *chs = "s";
      dgesvd(cho,chs,&l_nn,&l_mm,BB_scr,&l_nn,SIGMA,dummy_U,&l_nn,VT,&l_mm,
             &query_work,&lwork,&ierr_lapack);
      if (ierr_lapack != 0){
         #pragma omp atomic write
         ierr = 4;
      }
      if (ierr > 0) goto exit_pragma;
      lwork = static_cast<lapack_int>(std::max(query_work,static_cast<double>(ntv)));

      // Allocate private workspace
      SIGMA = (double*) malloc( std::max(ntv,nrmax_blk)*sizeof(double) );
      VT = (double*) malloc( ntv*ntv*sizeof(double) );
      tau = (double*) malloc( (ncolth*ntv)*sizeof(double) );
      work = (double*) malloc( lwork*sizeof(double) );
      if (SIGMA == nullptr || VT == nullptr || tau == nullptr || work == nullptr){
         #pragma omp atomic write
         ierr = 2;
      }
      if (ierr > 0) goto exit_pragma;

      // Create mapping from coarse node numbering to global (original) numbering
      #pragma omp for
      for (iReg i = 0; i < nn; i++){
         iReg k = fcnode[i];
         if (k >= 0) c2glo[k] = i;
      }

      iExt istart_patt, iend_patt;
      for (iReg icol = firstcol; icol < lastcol; icol++){
         if (fcnode[icol] < 0){
            istart_patt = iat_patt[icol];
            iend_patt = iat_patt[icol+1];
            iReg nr_BB_loc = static_cast<iReg>(iend_patt - istart_patt);
            if (nr_BB_loc > 0){
               std::size_t k = ind_BB;
               for (iExt i = istart_patt; i < iend_patt; i++){
                  iReg i_F = c2glo[ja_patt[i]];
                  std::size_t kk = k;
                  for (iReg j = 0; j < ntv; j++){
                     BB_scr[kk] = TV[i_F][j];
                     kk += static_cast<std::size_t>(nr_BB_loc);
                  }
                  k++;
               }
               //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
               if (DEBUG){
                  for (int k = 0; k < nr_BB_loc*ntv; k++) BB_blk[k] = BB_scr[ind_BB+k];
               }
               //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
               // Copy TV into g
               for (int j = 0; j < ntv; j++) g_scr[j] = TV[icol][j];

               // Compute g = g - BB^T*coef_P0
               lapack_int b_m = static_cast<lapack_int>( nr_BB_loc );
               lapack_int b_n = static_cast<lapack_int>( ntv );
               dgemv(cht, &b_m, &b_n, &mone, &(BB_scr[ind_BB]), &b_m,
                     &(coef_P0[istart_patt]), &oneint, &one, g_scr, &oneint);
               //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
               if (DEBUG){
                  fprintf(DebEnv.t_logfile[mythid],"-----------------------------------\n");
                  fprintf(DebEnv.t_logfile[mythid],"GLOBAL ROW OF A (ICOL): %" PRIiReg " %" PRIiReg " %" PRIiReg "\n",icol,nn,ncolth);
                  fprintf(DebEnv.t_logfile[mythid],"Size of B_loc: %" PRIiReg " %" PRIiReg "\n",nr_BB_loc,ntv);
                  fprintf(DebEnv.t_logfile[mythid],"\nB_loc:\n");
                  for (int i = 0; i < nr_BB_loc; i++){
                     for (int j = 0; j < ntv; j++)
                        fprintf(DebEnv.t_logfile[mythid]," %17.10e",BB_scr[ind_BB+j*nr_BB_loc+i]);
                     fprintf(DebEnv.t_logfile[mythid],"\n");
                  }
                  fprintf(DebEnv.t_logfile[mythid],"\nrhs init:\n");
                  for (int j = 0; j < ntv; j++)
                     fprintf(DebEnv.t_logfile[mythid]," %15.6e",TV[icol][j]);
                  fprintf(DebEnv.t_logfile[mythid],"\nP0 init:\n");
                  for (int j = 0; j < nr_BB_loc; j++)
                     fprintf(DebEnv.t_logfile[mythid]," %15.6e",coef_P0[istart_patt+j]);
                  fprintf(DebEnv.t_logfile[mythid],"\nrhs:\n");
                  for (int j = 0; j < ntv; j++)
                     fprintf(DebEnv.t_logfile[mythid]," %15.6e",g_scr[j]);
                  fprintf(DebEnv.t_logfile[mythid],"\n");
                  fflush(DebEnv.t_logfile[mythid]);
               }
               //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

               //----------------------------------+
               // Try the solution of full-rank BB |
               //----------------------------------+

               bool FAIL_QR = false;
               lapack_int i_lpk_1, i_lpk_2, i_lpk_3;
               if (nr_BB_loc > ntv){

                  // Perform QR on BB
                  l_nn = static_cast<lapack_int>(nr_BB_loc);
                  lapack_int l_ll = l_nn;
                  dgeqrf(&l_nn,&l_mm,&(BB_scr[ind_BB]),&l_ll,&(tau[ind_tau]),work,&lwork,&i_lpk_1);

                  // Check conditioning of the resulting R
                  double max_DR = 0.0;
                  double min_DR = std::numeric_limits<double>::max();
                  for (int kk = 0; kk < l_mm; kk++){
                     max_DR = std::max(max_DR,std::abs(BB_scr[ind_BB+kk*l_ll+kk]));
                     min_DR = std::min(min_DR,std::abs(BB_scr[ind_BB+kk*l_ll+kk]));
                  }
                  //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@2
                  if (DEBUG){
                     fprintf(DebEnv.t_logfile[mythid],"DIAG R: ");
                     for (int kk = 0; kk < l_mm; kk++)
                        fprintf(DebEnv.t_logfile[mythid]," %15.6e",std::abs(BB_scr[ind_BB+kk*l_ll+kk]));
                     fprintf(DebEnv.t_logfile[mythid],"\n");
                     fprintf(DebEnv.t_logfile[mythid],
                             "%6" PRIiReg " max_DR %15.6e min_DR %15.6e COND_1 %15.6e\n",icol,
                             max_DR,min_DR,max_DR/min_DR);
                  }
                  //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@2
                  if (max_DR / min_DR > condmax){

                     //------------------------------------+ 
                     // BB is rank deficient use SVD below |
                     //------------------------------------+ 

                     FAIL_QR = true;
                     // Reload TV in BB_scr
                     int k = ind_BB;
                     for (int i = istart_patt; i < iend_patt; i++){
                        int i_F = c2glo[ja_patt[i]];
                        int kk = k;
                        for (int j = 0; j < ntv; j++){
                           BB_scr[kk] = TV[i_F][j];
                           kk += nr_BB_loc;
                        }
                        k++;
                     }
                     //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
                     if ( PRINT_LOC_INFO ) std::cout << icol <<
                        " conditioning larger than threshold: "
                        << max_DR / min_DR << " > " << condmax << std::endl;
                     if (DEBUG) fprintf(DebEnv.t_logfile[mythid],
                            "%6" PRIiReg " COND_LRG: max %15.6e min %15.6e cond %15.6e\n",
                            icol,max_DR,min_DR,max_DR / min_DR);
                     //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

                  } else {

                     //-----------------+
                     // BB is full rank |
                     //-----------------+

                     // Solve transposed triangular system g = inv(RR')*g
                     char const *chu = "U";
                     dtrtrs(chu,cht,chn,&l_mm,&oneint,&(BB_scr[ind_BB]),&l_ll,g_scr,&l_mm,&i_lpk_2);

                     // Transform QQ from Householder rotation to standard form
                     dorgqr(&l_nn,&l_mm,&l_kk,&(BB_scr[ind_BB]),&l_ll,&(tau[ind_tau]),work,&lwork,&i_lpk_3);
                     if (i_lpk_1 || i_lpk_2 || i_lpk_3){
                        #pragma omp atomic write
                        ierr = 4;
                        goto exit_loop_icol;
                     }

                     // Update coef_P0 to ensure the TV constraint: coef_P0 += QQ*g
                     //XXXXX METTERE UN CONTROLLO CHE COEF_P0 NON DIVENTI TROPPO GRANDE
                     b_m = static_cast<lapack_int>( nr_BB_loc );
                     b_n = static_cast<lapack_int>( ntv );
                     dgemv(chn, &b_m, &b_n, &one, &(BB_scr[ind_BB]), &b_m,
                           g_scr, &oneint, &one, &(coef_P0[istart_patt]), &oneint);

                     // Compute the number of entries of Q
                     nnz_BB = nr_BB_loc*ntv;
                     //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
                     if (DEBUG){
                        fprintf(DebEnv.t_logfile[mythid],"\nQ:\n");
                        for (int i = 0; i < nr_BB_loc; i++){
                           for (int j = 0; j < std::min(ntv,nr_BB_loc); j++)
                              fprintf(DebEnv.t_logfile[mythid]," %17.10e",BB_scr[ind_BB+j*nr_BB_loc+i]);
                           fprintf(DebEnv.t_logfile[mythid],"\n");
                        }
                        fprintf(DebEnv.t_logfile[mythid],"\nDP:\n");
                        for (int j = 0; j < nr_BB_loc; j++)
                          fprintf(DebEnv.t_logfile[mythid]," %15.6e",coef_P0[istart_patt+j]);
                        fprintf(DebEnv.t_logfile[mythid],"\n");
                        fflush(DebEnv.t_logfile[mythid]);
                     }
                     //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

                  }

               }
               //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
               int TRUERANK = ntv;
               //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

               //--------------------------------------------+
               // Perform least square solution if necessary |
               //--------------------------------------------+

               if ( (nr_BB_loc <= ntv) || FAIL_QR){

                  if ( PRINT_LOC_INFO )
                     std::cout << icol << " Solution for RANK deficient system " << std::endl;

                  // Compute SVD of BB
                  l_nn = static_cast<lapack_int>(nr_BB_loc);
                  lapack_int l_ll = l_nn;
                  //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
                  if (DEBUG){
                     fprintf(DebEnv.t_logfile[mythid],"PRIMA DI DGESVD\n");
                     fprintf(DebEnv.t_logfile[mythid],"l_nn %lld l_mm %lld l_ll %lld lwork %lld\n",
                             static_cast<long long>(l_nn), static_cast<long long>(l_mm),
                             static_cast<long long>(l_ll), static_cast<long long>(lwork));
                     fflush(DebEnv.t_logfile[mythid]);
                  }
                  //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
                  dgesvd(cho,chs,&l_nn,&l_mm,&(BB_scr[ind_BB]),&l_ll,SIGMA,dummy_U,&l_ll,VT,
                         &l_mm,work,&lwork,&i_lpk_1);
                  if (i_lpk_1){
                     #pragma omp atomic write
                     ierr = 4;
                     goto exit_loop_icol;
                  }

                  // Compute the rank of BB using SIGMA
                  int rank_BB = 0;
                  if (SIGMA[0] > 1e-15) {
                     rank_BB = 1;
                     if (nr_BB_loc > 1){
                        while (SIGMA[0] < condmax * std::abs(SIGMA[rank_BB])){
                           rank_BB++;
                           if (rank_BB == std::min(ntv,nr_BB_loc)){
                              break;
                           }
                        }
                     }
                  }

                  //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
                  TRUERANK = rank_BB;
                  if (DEBUG){
                     if (nr_BB_loc < ntv) fprintf(DebEnv.t_logfile[mythid],"FAT B\n");
                     //fprintf(DebEnv.t_logfile[mythid],"\nRANK B: %d\n",rank_BB);
                     fprintf(DebEnv.t_logfile[mythid],"\n%6" PRIiReg " COND_RID %15.6e RANK B %3d\n",icol,
                             SIGMA[0]/SIGMA[rank_BB-1],rank_BB);
                     fprintf(DebEnv.t_logfile[mythid],"\nU = Q:\n");
                     for (int i = 0; i < nr_BB_loc; i++){
                        for (int j = 0; j < std::min(ntv,nr_BB_loc); j++)
                           fprintf(DebEnv.t_logfile[mythid]," %15.6e",BB_scr[ind_BB+j*nr_BB_loc+i]);
                        fprintf(DebEnv.t_logfile[mythid],"\n");
                     }
                     fprintf(DebEnv.t_logfile[mythid],"\nSIGMA:\n");
                     for (int j = 0; j < std::min(ntv,nr_BB_loc); j++)
                        fprintf(DebEnv.t_logfile[mythid]," %15.6e",SIGMA[j]);
                     fprintf(DebEnv.t_logfile[mythid],"\n");
                     fprintf(DebEnv.t_logfile[mythid],"\nVT:\n");
                     for (int i = 0; i < std::min(nr_BB_loc,ntv); i++){
                        for (int j = 0; j < ntv; j++)
                           fprintf(DebEnv.t_logfile[mythid]," %15.6e",VT[j*ntv+i]);
                        fprintf(DebEnv.t_logfile[mythid],"\n");
                     }
                  }
                  //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

                  if (rank_BB > 0) {
                     // Compute w = V^T * g, store w temporarily in work
                     b_m = static_cast<lapack_int>( rank_BB );
                     b_n = static_cast<lapack_int>( ntv );
                     dgemv(chn, &b_m, &b_n, &one, VT, &b_n,
                           g_scr, &oneint, &zero, work, &oneint);

                     // Scale w with the inverse of singular values
                     for (int i = 0; i < rank_BB; i++) work[i] /= SIGMA[i];

                     // Compute coef_P0 += V * w
                     //XXXXX METTERE UN CONTROLLO CHE COEF_P0 NON DIVENTI TROPPO GRANDE
                     b_m = static_cast<lapack_int>( nr_BB_loc );
                     b_n = static_cast<lapack_int>( rank_BB );
                     dgemv(chn, &b_m, &b_n, &one, &(BB_scr[ind_BB]), &b_m,
                           work, &oneint, &one, &(coef_P0[istart_patt]), &oneint);
                  }
                  //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
                  if (DEBUG){
                     fprintf(DebEnv.t_logfile[mythid],"\nDP:\n");
                     for (int j = 0; j < nr_BB_loc; j++)
                       fprintf(DebEnv.t_logfile[mythid]," %15.6e",coef_P0[istart_patt+j]);
                     fprintf(DebEnv.t_logfile[mythid],"\n");
                     fflush(DebEnv.t_logfile[mythid]);
                  }
                  //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

                  if (true) { //@@@@ DA VALUTARE SE METTERLO TRA I PARAMETRI
                     // Pad BB_scr with zeroes
                     int npad = (ntv-rank_BB)*nr_BB_loc;
                     for (int k = 0; k < npad; k++) BB_scr[ind_BB+nr_BB_loc*rank_BB+k] = 0.0;
                  }

                  // Compute the number of entries of Q
                  nnz_BB = nr_BB_loc*ntv;

               }
               //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
               if (DEBUG){
                  //fprintf(log,"nr_BB_loc %d\n",nr_BB_loc);
                  for (int k = 0; k < nr_BB_loc*ntv; k++) QQ_blk[k] = BB_scr[ind_BB+k];
                  for (int k = 0; k < nr_BB_loc; k++) v1[k] = (double) rand() / (double) RAND_MAX;
                  // Compute v2 = QT*v1
                  for (int i = 0; i < ntv; i++){
                     v2[i] = 0.0;
                     for (int j = 0; j < nr_BB_loc; j++){
                        v2[i] += QQ_blk[i*nr_BB_loc+j]*v1[j];
                     }
                  }
                  // Compute v3 = v1 - Q*v2
                  for (int i = 0; i < nr_BB_loc; i++){
                     v3[i] = v1[i];
                     for (int j = 0; j < ntv; j++){
                        v3[i] -= QQ_blk[j*nr_BB_loc+i]*v2[j];
                     }
                  }
                  // Compute v2 = BT*v3
                  for (int i = 0; i < ntv; i++){
                     v2[i] = 0.0;
                     for (int j = 0; j < nr_BB_loc; j++){
                        v2[i] += BB_blk[i*nr_BB_loc+j]*v3[j];
                     }
                  }
                  // Compute norm of v2
                  double norm_v2 = 0.0;
                  for (int i = 0; i < ntv; i++) norm_v2 += v2[i]*v2[i];
                  norm_v2 = std::sqrt(norm_v2);
                  rExt rownorm = 0.0;
                  for (int j = 0; j < nr_BB_loc; j++)
                     rownorm += coef_P0[istart_patt+j]*coef_P0[istart_patt+j];
                  rownorm = std::sqrt(rownorm);
                  fprintf(log,"%8" PRIiReg " NORM RANDRES %d %20.10e %20.10e\n",icol,TRUERANK,norm_v2,rownorm);
                  fprintf(reslog,"%8" PRIiReg " %d %20.10e %20.10e\n",icol,TRUERANK,norm_v2,rownorm);
                  if (norm_v2 > 1.e-8){
                     fprintf(log,"norm_res %20.10e\n",norm_v2);
                     fprintf(log,"v rand:\n");
                     for (int i = 0; i < nr_BB_loc; i++) fprintf(log,"%20.10e\n",v1[i]);
                     fprintf(log,"BB:\n");
                     for (int i = 0; i < nr_BB_loc; i++){
                        for (int j = 0; j < ntv; j++){
                           fprintf(log," %20.10e",BB_blk[j*nr_BB_loc+i]);
                        }
                        fprintf(log,"\n");
                     }
                     fprintf(log,"QQ:\n");
                     for (int i = 0; i < nr_BB_loc; i++){
                        for (int j = 0; j < ntv; j++){
                           fprintf(log," %20.10e",QQ_blk[j*nr_BB_loc+i]);
                        }
                        fprintf(log,"\n");
                     }
                  }
                  rExt norm = 0.0;
                  for (int j = 0; j < nr_BB_loc; j++)
                     norm += coef_P0[istart_patt+j]*coef_P0[istart_patt+j];
                  fprintf(DebEnv.t_logfile[mythid],"ICOL %" PRIiReg " ROWNORM %e\n",icol,std::sqrt(norm));
               }
               //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

               // Update pointers in BB, g and tau
               ind_BB += nnz_BB;
               ind_tau += ntv;

            }

         }

      } // End loop over columns
      exit_loop_icol: ;

      //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
      if (DEBUG){
         free(BB_blk);
         free(QQ_blk);
         free(v1);
         free(v2);
         free(v3);
         fclose(log);
         fclose(reslog);
      }
      //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
      // Free private workspace
      free(work);
      free(tau);
      free(VT);
      free(SIGMA);
      free(g_scr);

      // Exit point
      exit_pragma: ;

   } // End of parallel region
   //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
   {
#if 0
      FILE *oof = fopen("nr_Q","w");
      FILE *of = fopen("QQ","w");
      int ind = 0;
      int irow = 0;
      int jcol = 0;
      for (int i = 0; i < nn; i++){
         int nr_B = iat_patt[i+1] - iat_patt[i];
         fprintf(oof,"%4d\n",nr_B);
         for (int ii = 0; ii < nr_B; ii++){
            for (int jj = 0; jj < ntv; jj++){
               fprintf(of,"%8d %8d %20.10e\n",irow+ii+1,jcol+jj+1,mat_Q[ind+jj*nr_B+ii]);
            }
         }
         irow += nr_B;
         jcol += ntv;
         ind += nr_B*ntv;
      }
      fclose(of);
      fclose(oof);
#endif
   }
   //of = fopen("P0_dopo","w");
   //for (int i = 0; i < iat_patt[nn]; i++) fprintf(of,"%20.11e\n",coef_P0[i]);
   //fclose(of);
   //cout << "FATTO" << endl;
   //exit(0);
   //fclose(bbf);
   //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

   // Free shared scratches
   free(c2glo);

   return ierr;

}
