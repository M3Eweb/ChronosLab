//@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@2
#include <iostream>
#include <iomanip>
#define DBNODE  000
#define ENDNODE 200
//@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@2
/*****************************************************************************************
 *
 * Inner part of "EXTI_prolongation" that is used to distribute work among threads.
 * See "EXTI_prolongation" for parameters.
 *
*****************************************************************************************/

#include <stdlib.h>   // to use: NULL
#include <cmath>      // to use: abs
#include <algorithm>  // to use: fill_n,min
#include <limits>     // to use: numeric_limits<double>epsilon()

#include "TWOLP_ProlStripe_EXTI.h"
#include "heapsort.hpp"

const rExt ONE  = 1.0;
const rExt ZERO = 0.0;
const rExt EPS = std::numeric_limits<rExt>::epsilon();

int TWOLP_ProlStripe_EXTI(const iReg firstrow, const iReg lastrow, const iReg nn_loc,
                          const iReg nn_A, const iExt nt_A, const iExt ntmax_P,
                          const iExt *const iat_A, const iReg *const ja_A,
                          const rExt *const coef_A, const iReg *const coef_S,
                          const iExt *const iat_C, const iReg *const ja_C,
                          const rExt *const coef_C, const iReg *const fcnodes,
                          iReg &nn_P, iExt &nt_P, iExt *iat_P, iReg *ja_P,
                          rExt *coef_P){
   (void)nn_loc; (void)ntmax_P;

   // Allocate some scratch vectors
   double avg_nnz = 20.0*static_cast<double>(nt_A) / static_cast<double>(lastrow-firstrow);
   iReg size_scr = static_cast<iReg>(avg_nnz);
   iReg *WI        = new iReg [nn_A](); if (WI == NULL) return 1;
   std::fill_n(WI,nn_A,0);
   iReg *ja_FS     = new iReg [size_scr](); if (ja_FS == NULL) return 1;
   rExt *coef_FS   = new rExt [size_scr](); if (coef_FS == NULL) return 1;
   iReg *list_weak = new iReg [size_scr](); if (list_weak == NULL) return 1;

   // Init pointer to the prolongation matrix
   nn_P = 0;
   iExt ind_P = 0;
   iat_P[0] = ind_P;

   // Loop over all the nodes
   for (iReg inod = firstrow; inod < lastrow ; inod ++){ // Node_loop

      iReg inod_coarse = fcnodes[inod];
      //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
      //cout << inod << " " << inod_coarse << " " << ind_P << endl;
      //if (inod == DBNODE) cout << "NODO: " << ((inod_coarse>=0) ? "CO":"FI") << endl;
      //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

      // Check whether inod is FINE OR COARSE
      if (inod_coarse >= 0){
         nn_P++;

         // It is a coarse node
         ja_P[ind_P] = inod_coarse;
         coef_P[ind_P] = ONE;
         ind_P++;

      } else if (inod_coarse == -1) {
         nn_P++;

         // NOTE: WI interpolatory set marker >  0 --> interpolatory node
         //                                   == 0 --> not assigned yet
         //                                   <  0 --> weak coarse node

         // First loop to classify distance 1 coarse neighbours of inod
         iReg n_int = 0;
         iReg n_weak = 0;
         rExt denom = ZERO;
         for (iExt j = iat_A[inod]; j < iat_A[inod+1]; j++){ // Loop on dist_1 neigh
            iReg jcol = ja_A[j];
            if (jcol == inod){
               rExt a_ii = coef_A[j];
               denom += a_ii;
            } else {
               if (fcnodes[jcol] >= 0){
                  if (coef_S[j] > 0){
                     if (WI[jcol] <= 0){
                        ja_P[ind_P+n_int] = jcol;
                        coef_P[ind_P+n_int] = coef_A[j];
                        WI[jcol] = n_int+1;
                        n_int++;
                     }
                  } else {
                     denom += coef_A[j];
                     WI[jcol] = -1;
                     list_weak[n_weak] = jcol;
                     n_weak++;
                  }
               } else {
                  if (coef_S[j] < 0){
                     denom += coef_A[j];
                  } 
               }
            }
         }
         //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@22
         //if (inod == DBNODE){
         //   cout << endl << endl;
         //   cout << "INTERP SET:" << endl;
         //   for (int i = 0; i < n_int; i++) cout << ja_P[ind_P+i] << " ";
         //   cout << endl;
         //   cout << "WI INTERP SET:" << endl;
         //   for (int i = 0; i < n_int; i++) cout << WI[ja_P[ind_P+i]] << " ";
         //   cout << endl;
         //   cout << "DIST 1 - NEIGH:" << endl;
         //   for (int j = iat_A[inod]; j < iat_A[inod+1]; j++)
         //      if (WI[ja_A[j]] > 0) cout << ja_A[j] << " ";
         //   cout << endl;
         //   cout << "WI DIST 1 - NEIGH:" << endl;
         //   for (int j = iat_A[inod]; j < iat_A[inod+1]; j++)
         //      if (WI[ja_A[j]] > 0) cout << WI[ja_A[j]] << " ";
         //   cout << endl;
         //   cout << "----------------------------------" << endl << endl;
         //   //double NUM = 0.0;
         //   //double DEN = XXX;
         //   //for (int i = 0; i < n_int; i++) NUM+= coef_P[ind_P+i];
         //   //for (int j = iat_C[inod]; j < iat_C[inod+1]; j++){
         //   //    if (fcnodes[ja_C[j]] < 0) DEN += coef_C[j];
         //   //}
         //   //cout << "SOMMA NUM: " << NUM << endl;
         //   //cout << "SOMMA DEN: " << DEN + DDD << endl;
         //   //cout << "----------------------------------" << endl << endl;
         //}
         //@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@22

         // Explore strong FINE neighbors to extend the interpolatory set (using
         // the compressed matrix C)
         for (iExt j = iat_C[inod]; j < iat_C[inod+1]; j++){ // Loop on dist_1 neigh
            iReg jcol = ja_C[j];
            if (jcol != inod){
               if (fcnodes[jcol] < 0){
                  rExt a_ik = coef_C[j];
                  rExt a_ik_bar = std::min(ZERO,a_ik);
                  rExt ext_sum = a_ik_bar;
                  iReg n_FS = 0;
                  for (iExt k = iat_C[jcol]; k < iat_C[jcol+1]; k++){
                     iReg kcol = ja_C[k];
                     if (fcnodes[kcol] >= 0){
                        rExt a_kj_bar = std::min(ZERO,coef_C[k]);
                        ja_FS[n_FS] = kcol;
                        coef_FS[n_FS] = a_kj_bar;
                        n_FS++;
                        ext_sum += a_kj_bar;
                        if ( WI[kcol] <= 0 ){
                           ja_P[ind_P+n_int] = kcol;
                           coef_P[ind_P+n_int] = ZERO;
                           WI[kcol] = n_int+1;
                           n_int++;
                        }
                     }
                  }
                  for (iReg k = 0; k < n_FS; k++){
                     iReg pos = WI[ja_FS[k]]-1;
                     coef_P[ind_P+pos] += (a_ik*coef_FS[k]) / ext_sum;
                  }
                  denom += (a_ik * a_ik_bar) / ext_sum;
               }
            }
         }

         for (iExt i = ind_P; i < ind_P+n_int; i++){
            WI[ja_P[i]] = 0;
            ja_P[i] = fcnodes[ja_P[i]];
            coef_P[i] = -coef_P[i] / denom;
         }
         ir_heapsort(&(ja_P[ind_P]),&(coef_P[ind_P]),n_int);
         ind_P += n_int;

         for (iReg i = 0; i < n_weak; i++) WI[list_weak[i]] = 0;

      }

      // Update pointer to next row
      iat_P[nn_P] = ind_P;

   } // Node_loop

   // Count number of non-zeroes
   nt_P = ind_P;

   // Deallocate scratches
   delete [] WI;
   delete [] ja_FS;
   delete [] coef_FS;
   delete [] list_weak;

   return 0;
}
