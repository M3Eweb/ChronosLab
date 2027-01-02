#include "omp.h"
#include <math.h>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <vector>
#include <cstdlib>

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
 * Preconditioned Generalized Minimal Residual (GMRES) for pseudo Energy Minimization,
 * matrix free version.
 *
 * Error code:
 *
 * 0 ---> successful run
 * 1 ---> allocation error for global scratches
 *
*****************************************************************************************/
int DEFL_GMRES_matfree(const int np, const int prec_type, const int sol_type, const iReg nn,
                       const iReg nn_C, const iExt nn_K, const iReg ntv, const iExt *perm,
                       const iExt *iperm, const rExt *D_inv, const iExt *iat_A,
                       const iReg *ja_A, const rExt *coef_A, const iExt *iat_patt,
                       const iReg *ja_patt, const iExt *iat_Tpatt, const iReg *ja_Tpatt,
                       const rExt *mat_Q, const rExt *vec_P0, const rExt *vec_f,
                       const int itmax, const rExt energy_tol, int &iter, rExt *vec_DP,
                       bool verb){

   int ierr = 0;
   rExt init_energy = 0.0;

   rExt *rhs = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *vscr = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *wscr = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *res = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *zvec = (rExt*) malloc(static_cast<std::size_t>(nn_K) * sizeof(rExt));
   rExt *ridv = (rExt*) malloc(static_cast<std::size_t>(np) * sizeof(rExt));
   rExt *v_ntv = (rExt*) malloc(static_cast<std::size_t>(np) * static_cast<std::size_t>(ntv) * sizeof(rExt));
   if (rhs == nullptr || vscr == nullptr || wscr == nullptr || res == nullptr ||
       zvec == nullptr || ridv == nullptr || v_ntv == nullptr) return ierr = 1;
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

   #pragma omp parallel for num_threads(np)
   for (iExt i = 0; i < nn_K; i++) vec_DP[i] = 0.0;

   if (sol_type == MATFREE){
      apply_perm(np,nn_K,iperm,vec_P0,vscr);
      mult_K_matfree(np,nn_C,iat_A,ja_A,coef_A,iat_Tpatt,ja_Tpatt,vscr,wscr);
      #pragma omp parallel for num_threads(np)
      for (iExt i = 0; i < nn_K; i++) wscr[i] -= vec_f[i];
      apply_perm(np,nn_K,perm,wscr,vscr);
   } else {
      KP_spmat(np,nn,iat_A,ja_A,coef_A,nn_C,iat_patt,ja_patt,vec_P0,vscr,WNALL);
      #pragma omp parallel for num_threads(np)
      for (iExt i = 0; i < nn_K; i++) vscr[i] -= vec_f[perm[i]];
   }
   Orth_Q(np,nn,ntv,iat_patt,mat_Q,vscr,v_ntv,rhs);

   #pragma omp parallel for num_threads(np)
   for (iExt i = 0; i < nn_K; i++) res[i] = rhs[i];

   // Restart size
   int const m = std::min(50, std::max(1, itmax));

   // Krylov basis: (m+1) vectors of size nn_K
   double *V = (double*) malloc(static_cast<std::size_t>(m+1)*static_cast<std::size_t>(nn_K)*sizeof(double));
   
   // Hessenberg matrix: (m+1) x m
   double *H = (double*) malloc((m+1)*m*sizeof(double));
   
   // Givens + RHS
   double *cs = (double*) malloc(m*sizeof(double));
   double *sn = (double*) malloc(m*sizeof(double));
   double *g  = (double*) malloc((m+1)*sizeof(double));

   if (V == nullptr || H == nullptr || cs == nullptr || sn == nullptr || g == nullptr) {
      if (V) free(V);
      if (H) free(H);
      if (cs) free(cs);
      if (sn) free(sn);
      if (g) free(g);
      free(v_ntv);
      free(rhs); free(res); free(vscr); free(wscr);
      free(zvec); free(ridv);
      free(WNALL); free(WNALLA);
      return ierr = 1;
   }
   
   // Access macros
   #define VEC(j) (&V[static_cast<std::size_t>(j)*static_cast<std::size_t>(nn_K)])
   #define HESS(i,j) H[(j)*(m+1) + (i)]

   // Init GMRES
   iter = 0;
   bool exit_test = (itmax <= 0);

   // Initial residual already in res
   double beta = dnrm2_par(np,nn_K,res,ridv);

   init_energy = beta * beta;
   double Eold = init_energy, DE0 = 0.0, DEk = 0.0;
   double const beta0 = beta;
   double latest_resid = beta;
   if (beta <= 0.0) exit_test = true;

   #if COMP_ENRG
   if(verb){
      std::cout << std::setprecision(6) << std::scientific;
      std::cout << "Initial Energy:  " << init_energy << std::endl;
   }
   #endif

   // v0 = r / ||r||
   if (beta > 0.0) {
      #pragma omp parallel for num_threads(np)
      for (iExt i = 0; i < nn_K; i++) {
         VEC(0)[i] = res[i] / beta;
      }
   }

   // initialize g and preallocate y
   for (int i = 0; i < m+1; i++) {
      g[i] = 0.0;
   }
   g[0] = beta;
   std::vector<double> y(m, 0.0);

   while (!exit_test){

      int j;
      for (j = 0; j < m && !exit_test; j++){
         iter++;

         // z = (I - Q Q^t) M^-1 v_j
         if (prec_type == DIAG){
            const double* RESTRICT vj = VEC(j);
            #pragma omp parallel for num_threads(np)
            for (iExt i = 0; i < nn_K; i++) {
               vscr[i] = D_inv[i]*vj[i];
            }
         } else if (prec_type == SGS){
            apply_perm(np,nn_K,iperm,VEC(j),wscr);
            LinvP_spmat(np,nn_C,iat_Tpatt,ja_Tpatt,wscr,nn,iat_A,ja_A,coef_A,WNALLA);
            UinvDP_spmat(np,nn_C,iat_Tpatt,ja_Tpatt,wscr,nn,iat_A,ja_A,coef_A,WNALLA);
            apply_perm(np,nn_K,perm,wscr,vscr);
         }

         Orth_Q(np,nn,ntv,iat_patt,mat_Q,vscr,v_ntv,zvec);

         // w = (I - Q Q^t) K z
         if (sol_type == MATFREE){
            apply_perm(np,nn_K,iperm,zvec,vscr);
            mult_K_matfree(np,nn_C,iat_A,ja_A,coef_A,iat_Tpatt,ja_Tpatt,vscr,wscr);
            apply_perm(np,nn_K,perm,wscr,vscr);
         } else {
            KP_spmat(np,nn,iat_A,ja_A,coef_A,nn_C,iat_patt,ja_patt,zvec,vscr,WNALL);
         }

         Orth_Q(np,nn,ntv,iat_patt,mat_Q,vscr,v_ntv,wscr);

         // Arnoldi
         for (int i = 0; i <= j; i++){

            double const hij = ddot_par(np,nn_K,wscr,VEC(i),ridv);
            HESS(i,j) = hij;

            #pragma omp parallel for num_threads(np)
            for (iExt k = 0; k < nn_K; k++) {
               wscr[k] -= hij * VEC(i)[k];
            }
         }

         double const hnext = dnrm2_par(np,nn_K,wscr,ridv);
         HESS(j+1,j) = hnext;

         // Happy breakdown guard
         if (hnext > 1e-15) {
            #pragma omp parallel for num_threads(np)
            for (iExt k = 0; k < nn_K; k++) {
               VEC(j+1)[k] = wscr[k] / hnext;
            }
         } else {
            #pragma omp parallel for num_threads(np)
            for (iExt k = 0; k < nn_K; k++) {
               VEC(j+1)[k] = 0.0;
            }
         }

         // Apply previous Givens
         for (int i = 0; i < j; i++){
            double const temp = cs[i]*HESS(i,j) + sn[i]*HESS(i+1,j);
            HESS(i+1,j) = -sn[i]*HESS(i,j) + cs[i]*HESS(i+1,j);
            HESS(i,j)   = temp;
         }

         // New Givens
         double const r = std::sqrt(HESS(j,j)*HESS(j,j) + HESS(j+1,j)*HESS(j+1,j));

         cs[j] = HESS(j,j) / r;
         sn[j] = HESS(j+1,j) / r;

         HESS(j,j)   = r;
         HESS(j+1,j) = 0.0;

         // update g
         double const temp = cs[j]*g[j];
         g[j+1] = -sn[j]*g[j];
         g[j]   = temp;

         double const resid = std::abs(g[j+1]);
         latest_resid = resid;

         double const E = resid * resid;
         DEk = std::abs(Eold - E);

         if (iter == 1) {
            DE0 = (DEk > 0.0) ? DEk : 1.0;
            if(verb){
               std::cout << std::setw(4)  << "iter"
                         << std::setw(15) << "Energy"
                         << std::setw(15) << "DE"
                         << std::endl;
            }
         }

         double const rel_res = (beta0 > 0.0) ? (resid / beta0) : 0.0;

         if(verb){
            std::cout << std::setw(4)  << iter
                      << std::setw(15) << std::scientific << std::setprecision(6) << E
                      << std::setw(15) << std::scientific << std::setprecision(6) << rel_res
                      << std::endl;
         }

         // Check convergence on relative residual reduction or absolute tolerance
         exit_test = (iter >= itmax) || (rel_res < energy_tol) || (resid < 1e-15);
      }

      int const inner_iter = j;

      // Backsolve H y = g
      for (int i = inner_iter-1; i >= 0; i--){
         y[i] = g[i];
         for (int k = i+1; k < inner_iter; k++) {
            y[i] -= HESS(i,k)*y[k];
         }
         y[i] /= HESS(i,i);
      }

      // Update solution: vscr = sum_{j=0}^{inner_iter-1} y[j] * VEC(j)
      #pragma omp parallel for num_threads(np)
      for (iExt i = 0; i < nn_K; i++) {
         double sum = 0.0;
         for (int k = 0; k < inner_iter; k++) {
            sum += y[k] * VEC(k)[i];
         }
         vscr[i] = sum;
      }

      if (prec_type == DIAG){
         #pragma omp parallel for num_threads(np)
         for (iExt i = 0; i < nn_K; i++) {
            wscr[i] = D_inv[i]*vscr[i];
         }
         std::swap(vscr, wscr);
      } else if (prec_type == SGS){
         apply_perm(np,nn_K,iperm,vscr,wscr);
         LinvP_spmat(np,nn_C,iat_Tpatt,ja_Tpatt,wscr,nn,iat_A,ja_A,coef_A,WNALLA);
         UinvDP_spmat(np,nn_C,iat_Tpatt,ja_Tpatt,wscr,nn,iat_A,ja_A,coef_A,WNALLA);
         apply_perm(np,nn_K,perm,wscr,vscr);
      }

      Orth_Q(np,nn,ntv,iat_patt,mat_Q,vscr,v_ntv,wscr);

      #pragma omp parallel for num_threads(np)
      for (iExt i = 0; i < nn_K; i++) {
         vec_DP[i] += wscr[i];
      }

      if (exit_test) break;

      if (sol_type == MATFREE){
         apply_perm(np,nn_K,iperm,vec_DP,vscr);
         mult_K_matfree(np,nn_C,iat_A,ja_A,coef_A,iat_Tpatt,ja_Tpatt,vscr,wscr);
         apply_perm(np,nn_K,perm,wscr,vscr);
      } else {
         KP_spmat(np,nn,iat_A,ja_A,coef_A,nn_C,iat_patt,ja_patt,vec_DP,vscr,WNALL);
      }

      Orth_Q(np,nn,ntv,iat_patt,mat_Q,vscr,v_ntv,wscr);

      #pragma omp parallel for num_threads(np)
      for (iExt i = 0; i < nn_K; i++) {
         res[i] = rhs[i] - wscr[i];
      }

      beta = dnrm2_par(np,nn_K,res,ridv);

      if (beta <= 0.0) {
         latest_resid = 0.0;
         exit_test = true;
         break;
      }

      #pragma omp parallel for num_threads(np)
      for (iExt i = 0; i < nn_K; i++) {
         VEC(0)[i] = res[i] / beta;
      }

      for (int i = 0; i < m+1; i++) {
         g[i] = 0.0;
      }
      g[0] = beta;
   }

   free(V);
   free(H);
   free(cs);
   free(sn);
   free(g);

   #if COMP_ENRG
   double const final_energy = latest_resid * latest_resid;
   if(verb){
      std::cout << std::setprecision(6) << std::scientific;
      std::cout << "Final Energy:    " << final_energy << std::endl;
   }
   #endif

   // Deallocate local scratches
   free(v_ntv);

   // Deallocate scratches
   free(rhs);
   free(res);
   free(vscr);
   free(wscr);
   free(zvec);
   free(ridv);
   free(WNALL);
   free(WNALLA);

   return ierr;

}
