#include "omp.h"
#include <math.h>
#include <algorithm>
#include <iostream>
#include <iomanip>

#include "parm_EMIN.h"
#include "mult_K_matfree.h"
#include "apply_perm.h"
#include "Orth_Q.h"
#include "ddot_par.h"
#include "dnrm2_par.h"
#include "KP_spmat.h"
#include "LinvP_spmat.h"
#include "UinvDP_spmat.h"

/*****************************************************************************************
 *
 * Preconditioned Conjugate Gradient for Energy Minimization, matrix free version.
 *
 * Error code:
 *
 * 0 ---> successful run
 * 1 ---> allocation error for global scratches
 *
*****************************************************************************************/
#include "DEFL_PCG_matfree.h"

int DEFL_PCG_matfree(const int np, const int prec_type, const int sol_type, const iReg nn,
                     const iReg nn_C, const iExt nn_K, const iReg ntv, const iExt *perm,
                     const iExt *iperm, const rExt *D_inv, const iExt *iat_A,
                     const iReg *ja_A, const rExt *coef_A, const rExt Tr_A,
                     const iExt *iat_patt, const iReg *ja_patt, const iExt *iat_Tpatt,
                     const iReg *ja_Tpatt, const rExt *mat_Q, const rExt *vec_P0,
                     const rExt *vec_f, const int itmax, const rExt energy_tol,
                     int &iter, rExt *vec_DP, bool verb){

   // Init error code
   int ierr = 0;

   // Variables for energy computation
   double init_energy = 0.0;
   double DE = 0, DEk, DE0;

   // Allocate scratches
   rExt *rhs = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *vscr = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *wscr = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *res = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *zvec = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *pvec = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *QKpvec = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *ridv = (rExt*) malloc(static_cast<std::size_t>(np) * sizeof(rExt));
   rExt *v_ntv = (rExt*) malloc(static_cast<std::size_t>(np) * static_cast<std::size_t>(ntv) * sizeof(rExt));
   if (rhs == nullptr || vscr == nullptr || wscr == nullptr || res == nullptr ||
       zvec == nullptr || pvec == nullptr || QKpvec == nullptr ||
       ridv == nullptr || v_ntv == nullptr) return ierr = 1;
   iReg *WNALL = nullptr;
   iReg *WNALLA = nullptr;
   if (sol_type == SPMAT){
      std::size_t sz = static_cast<std::size_t>(np) * static_cast<std::size_t>(nn_C);
      WNALL = (iReg*) malloc(sz * sizeof(iReg));
      if (WNALL == nullptr) return ierr = 1;
      #pragma omp parallel for num_threads(np)
      for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(sz); i++) WNALL[i] = -1;
   }
   if (prec_type == SGS){
      std::size_t sz = static_cast<std::size_t>(np) * static_cast<std::size_t>(nn);
      WNALLA = (iReg*) malloc(sz * sizeof(iReg));
      if (WNALLA == nullptr) { free(WNALL); return ierr = 1; }
      #pragma omp parallel for num_threads(np)
      for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(sz); i++) WNALLA[i] = -1;
   }

   // Init vec_DP to zero
   #pragma omp parallel for num_threads(np)
   for (int i = 0; i < nn_K; i++)
   {
     vec_DP[i] = 0.0;
   }

   // Compute rhs
   if (sol_type == MATFREE){
      // 1 - Permute vec_P0 from row-major to col-major
      apply_perm(np,nn_K,iperm,vec_P0,vscr);
      // 2 - Perform wscr <-- K*vscr
      mult_K_matfree(np,nn_C,iat_A,ja_A,coef_A,iat_Tpatt,ja_Tpatt,vscr,wscr);
      //++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
      #if COMP_ENRG
      // Compute initial energy
      init_energy = Tr_A + ddot_par(np,nn_K,vscr,wscr,ridv) -
                           2.0*ddot_par(np,nn_K,vscr,vec_f,ridv);
      if(verb){
         std::cout << std::setprecision(6) << std::scientific;
         std::cout << "Initial Energy:  " << init_energy << std::endl;
         std::cout << "Trace of A:      " << Tr_A << std::endl;
      }
      #endif
      //++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
      // 3 - Subtract vec_f to wscr: wscr <-- wscr - vec_f
      #pragma omp parallel for num_threads(np)
      for (int i = 0; i < nn_K; i++){
         wscr[i] -= vec_f[i];
      }
      // 4 - Permute wscr from col-major to row-major
      apply_perm(np,nn_K,perm,wscr,vscr);
   } else {
      // 1 - No need for permutation
      // 2 - Perform vscr <-- K*vec_P0
      KP_spmat(np,nn,iat_A,ja_A,coef_A,nn_C,iat_patt,ja_patt,vec_P0,vscr,WNALL);

      //++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
      #if COMP_ENRG
      // Permute vec_f from col-major to row-major
      apply_perm(np,nn_K,perm,vec_f,wscr);
      // Compute initial energy
      init_energy = Tr_A + ddot_par(np,nn_K,vec_P0,vscr,ridv) -
                           2.0*ddot_par(np,nn_K,vec_P0,wscr,ridv);
      if(verb){
         std::cout << std::setprecision(6) << std::scientific;
         std::cout << "Initial Energy:  " << init_energy << std::endl;
         std::cout << "Trace of A:      " << Tr_A << std::endl;
      }
      #endif
      //++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
      // 3 - Subtract vec_f to vscr: vscr <-- vscr - vec_f
      #if COMP_ENRG
      #pragma omp parallel for num_threads(np)
      for (int i = 0; i < nn_K; i++){
         vscr[i] -= wscr[i];
      }
      #else
      #pragma omp parallel for num_threads(np)
      for (int i = 0; i < nn_K; i++){
         vscr[i] -= vec_f[perm[i]];
      }
      #endif
      // 4 - No need for permutation
   }
   // 5 - Multiply by Q: rhs <-- (I - Q*Q')*vscr
   Orth_Q(np,nn,ntv,iat_patt,mat_Q,vscr,v_ntv,rhs);

   // Init residual
   #pragma omp parallel for num_threads(np)
   for (int i = 0; i < nn_K; i++) res[i] = rhs[i];

   // Init PCG
   iter = 0;
   double const res_norm0 = dnrm2_par(np, nn_K, res, ridv);
   bool exit_test = (itmax <= 0) || (res_norm0 < 1e-15);

   // PCG loop
   double alpha, beta, gamma, gamma_old;
   while (!exit_test){

      // Increase iter count
      iter++;

      // Compute zvec
      if (prec_type == DIAG){
         #pragma omp parallel for num_threads(np)
         for (int i = 0; i < nn_K; i++) vscr[i] = D_inv[i]*res[i];
      } else if (prec_type == SGS){
         // symmetric Gauss-Seidel U^-1 * D * L^-1 * wscr
         apply_perm(np,nn_K,iperm,res,wscr);
         LinvP_spmat(np,nn_C,iat_Tpatt,ja_Tpatt,wscr,nn,iat_A,ja_A,coef_A,WNALLA);
         UinvDP_spmat(np,nn_C,iat_Tpatt,ja_Tpatt,wscr,nn,iat_A,ja_A,coef_A,WNALLA);
         apply_perm(np,nn_K,perm,wscr,vscr);
      }
      // Multiply by Q: zvec <-- (I - Q*QT)*vscr
      Orth_Q(np,nn,ntv,iat_patt,mat_Q,vscr,v_ntv,zvec);

      // Compute gamma <-- resT*zvec
      gamma = ddot_par(np,nn_K,res,zvec,ridv);

      // Compute pvec
      if (iter == 1){
         #pragma omp parallel for num_threads(np)
         for (int i = 0; i < nn_K; i++) pvec[i] = zvec[i];
      } else {
         beta = gamma / gamma_old;
         #pragma omp parallel for num_threads(np)
         for (int i = 0; i < nn_K; i++) pvec[i] = zvec[i] + beta*pvec[i];
      }

      // Save gamma
      gamma_old = gamma;

      // Premultiply the search direction by the operator
      if (sol_type == MATFREE){
         // 1 - Permute pvec from row-major to col-major
         apply_perm(np,nn_K,iperm,pvec,vscr);
         // 2 - Multiply by K: wscr <-- K*vscr
         mult_K_matfree(np,nn_C,iat_A,ja_A,coef_A,iat_Tpatt,ja_Tpatt,vscr,wscr);
         // 3 - Permute wscr from col-major to row-major
         apply_perm(np,nn_K,perm,wscr,vscr);
      } else {
         // 1 - No need for permutation
         // 2 - Multiply by K: vscr <-- K*pvec
         KP_spmat(np,nn,iat_A,ja_A,coef_A,nn_C,iat_patt,ja_patt,pvec,vscr,WNALL);
         // 3 - No need for permutation
      }
      // 4 - Multiply by Q: QKpvec <-- (I - Q*QT)*vscr
      Orth_Q(np,nn,ntv,iat_patt,mat_Q,vscr,v_ntv,QKpvec);

      // Compute alpha
      double const denom = ddot_par(np,nn_K,QKpvec,pvec,ridv);
      if (std::abs(denom) < 1e-18) break;
      // Compute energy reduction
      DEk = gamma*gamma / denom;
      alpha = gamma / denom;

      // Update Prolongation and residual
      #pragma omp parallel for num_threads(np)
      for (int i = 0; i < nn_K; i++){
         vec_DP[i] += alpha*pvec[i];
         res[i] -= alpha*QKpvec[i];
      }

      if (iter==1){
         DE0 = DEk;
         if(verb){
            std::cout << std::setw(4)  << "iter"
                      << std::setw(15) << "Energy"
                      << std::setw(15) << "DE"
                      << std::endl;
         }
      }
      double const dDE = DEk/DE0;
      DE -= DEk;
      if(verb){
         std::cout << std::setw(4)  << iter
                   << std::setw(15) << std::scientific << std::setprecision(6) << init_energy+DE
                   << std::setw(15) << std::scientific << std::setprecision(6) << dDE
                   << std::endl;
      }

      // Check convergence
      exit_test = (iter == itmax) || (dDE < energy_tol);

   }

   // Deallocate local scratches
   free(v_ntv);

   // Deallocate scratches
   free(rhs);
   free(res);
   free(vscr);
   free(wscr);
   free(zvec);
   free(pvec);
   free(QKpvec);
   free(ridv);
   free(WNALL);
   free(WNALLA);

   return ierr;

}
