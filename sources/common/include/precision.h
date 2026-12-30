/**
 * @file precision.h
 * @brief Single source of truth for integer and floating-point precision in ChronosLab.
 */

#pragma once

#ifdef __cplusplus
#include <cstdint>
#include <cstddef>
#include <climits>
#include <cinttypes>
#else
#include <stdint.h>
#include <stddef.h>
#include <limits.h>
#include <inttypes.h>
#endif

// Default precision: 0 = int32_t, 1 = int64_t (overridable via -D flags)
#ifndef IREG_LONG
#define IREG_LONG 0
#endif

#ifndef IEXT_LONG
#define IEXT_LONG 1
#endif

#ifndef IGLO_LONG
#define IGLO_LONG 1
#endif

#if IREG_LONG
typedef int64_t iReg;
#define PRIiReg PRId64
#define IREG_MAX INT64_MAX
#define MPI_iReg MPI_INT64_T
#else
typedef int32_t iReg;
#define PRIiReg PRId32
#define IREG_MAX INT32_MAX
#define MPI_iReg MPI_INT32_T
#endif

#if IEXT_LONG
typedef int64_t iExt;
#define PRIiExt PRId64
#define IEXT_MAX INT64_MAX
#define MPI_iExt MPI_INT64_T
#else
typedef int32_t iExt;
#define PRIiExt PRId32
#define IEXT_MAX INT32_MAX
#define MPI_iExt MPI_INT32_T
#endif

#if IGLO_LONG
typedef int64_t iGlo;
#define PRIiGlo PRId64
#define IGLO_MAX INT64_MAX
#define MPI_iGlo MPI_INT64_T
#else
typedef int32_t iGlo;
#define PRIiGlo PRId32
#define IGLO_MAX INT32_MAX
#define MPI_iGlo MPI_INT32_T
#endif

typedef float rReg;
typedef double rExt;

#define MPI_rReg MPI_FLOAT
#define MPI_rExt MPI_DOUBLE
#define MPI_MAX_iReg IREG_MAX

#ifndef RESTRICT
#if defined(_MSC_VER)
#define RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define RESTRICT __restrict__
#else
#define RESTRICT
#endif
#endif

// BLAS / LAPACK integer ABI (MATLAB mwblas/mwlapack/lapacke use ptrdiff_t on 64-bit)
#if defined(MATLAB_MEX_FILE) || defined(mllapack_h) || defined(refblas_h)
#ifndef lapack_int
#define lapack_int ptrdiff_t
#endif
#elif !defined(lapack_int) && !defined(LAPACK_INT) && !defined(LAPACKE_H) && !defined(LAPACK_H)
#define lapack_int int
#endif
