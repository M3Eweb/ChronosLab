//----------------------------------------------------------------------------------------
// cpt_Prolongation_HybridClas.cpp
// MathWorks C++ MEX API (R2018a+)
//
// MATLAB signature:
//   [nt_I, iat_I, ja_I, coef_I] =
//       cpt_Prolongation_HybridClas(level, np, vecstart, nn_A, nt_A,
//                                   iat_A, ja_A, coef_A, coef_S,
//                                   fcnodes, nn_I, nc_I)
//----------------------------------------------------------------------------------------

#include "mex_cpp_utils.h"
#include "HybridClas_prolongation.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace matlab::data;
using matlab::mex::ArgumentList;

class MexFunction : public matlab::mex::Function {

    ArrayFactory factory;

public:

    void operator()(ArgumentList outputs, ArgumentList inputs) override {
        validateArguments(outputs, inputs);

        const int  level = static_cast<int> (TypedArray<double>(inputs[0])[0]);
        const int  np    = static_cast<int> (TypedArray<double>(inputs[1])[0]);
        const iReg nn_A  = static_cast<iReg>(TypedArray<double>(inputs[3])[0]);
        const iExt nt_A  = static_cast<iExt>(TypedArray<double>(inputs[4])[0]);
        const iReg nn_I  = static_cast<iReg>(TypedArray<double>(inputs[10])[0]);
        const iReg nc_I  = static_cast<iReg>(TypedArray<double>(inputs[11])[0]);

        const TypedArray<iReg> vecstart_arr = inputs[2];
        const TypedArray<iExt> iat_A_arr    = inputs[5];
        const TypedArray<iReg> ja_A_arr     = inputs[6];
        const TypedArray<rExt> coef_A_arr   = inputs[7];
        const TypedArray<iReg> coef_S_arr   = inputs[8];
        const TypedArray<iReg> fcnodes_arr  = inputs[9];

        std::vector<iReg> vecstart_vec(vecstart_arr.begin(), vecstart_arr.end());
        std::vector<iExt> iat_A_vec   (iat_A_arr.begin(),    iat_A_arr.end());
        std::vector<iReg> ja_A_vec    (ja_A_arr.begin(),     ja_A_arr.end());
        std::vector<rExt> coef_A_vec  (coef_A_arr.begin(),   coef_A_arr.end());
        std::vector<iReg> coef_S_vec  (coef_S_arr.begin(),   coef_S_arr.end());
        std::vector<iReg> fcnodes_vec (fcnodes_arr.begin(),  fcnodes_arr.end());

        iExt  nt_I       = 0;
        iExt *iat_I_raw  = nullptr;
        iReg *ja_I_raw   = nullptr;
        rExt *coef_I_raw = nullptr;

        int ierr = HybridClas_prolongation(
            level, np, vecstart_vec.data(), nn_A, nt_A,
            iat_A_vec.data(), ja_A_vec.data(), coef_A_vec.data(),
            coef_S_vec.data(), fcnodes_vec.data(), nn_I, nc_I,
            nt_I, iat_I_raw, ja_I_raw, coef_I_raw);

        MallocGuard g_iat(iat_I_raw);
        MallocGuard g_ja(ja_I_raw);
        MallocGuard g_coef(coef_I_raw);

        if (!iat_I_raw || !ja_I_raw || !coef_I_raw) {
            throwError("HybridClas_Prol:nullPointer",
                       "Kernel returned a null pointer — likely an allocation failure.");
        }
        if (ierr != 0) {
            throwError("HybridClas_Prol:computeError",
                       "cpt_Prolongation_HybridClas returned error code: " + std::to_string(ierr));
        }

        const std::size_t sz_iat = static_cast<std::size_t>(nn_I) + 1;
        const std::size_t sz_nt  = static_cast<std::size_t>(nt_I);

        TypedArray<double> out_nt_I =
            factory.createScalar<double>(static_cast<double>(nt_I));

        TypedArray<double> out_iat_I = factory.createArray<double>({sz_iat, 1});
        {
            auto it = out_iat_I.begin();
            for (std::size_t i = 0; i < sz_iat; ++i, ++it) {
                *it = static_cast<double>(iat_I_raw[i] + 1);
            }
        }

        TypedArray<double> out_ja_I = factory.createArray<double>({sz_nt, 1});
        {
            auto it = out_ja_I.begin();
            for (std::size_t i = 0; i < sz_nt; ++i, ++it) {
                *it = static_cast<double>(ja_I_raw[i] + 1);
            }
        }

        TypedArray<double> out_coef_I = factory.createArray<double>({sz_nt, 1});
        std::copy(coef_I_raw, coef_I_raw + sz_nt, out_coef_I.begin());

        outputs[0] = std::move(out_nt_I);
        outputs[1] = std::move(out_iat_I);
        outputs[2] = std::move(out_ja_I);
        outputs[3] = std::move(out_coef_I);
    }

private:

    void validateArguments(ArgumentList &outputs, ArgumentList &inputs) {
        if (inputs.size() != 12) {
            throwError("HybridClas_Prol:badInputCount",
                       "Expected 12 input arguments, got " + std::to_string(inputs.size()) + ".");
        }
        if (outputs.size() != 4) {
            throwError("HybridClas_Prol:badOutputCount",
                       "Expected 4 output arguments, got " + std::to_string(outputs.size()) + ".");
        }

        for (std::size_t i : {0u, 1u, 3u, 4u, 10u, 11u}) {
            if (inputs[i].getType() != ArrayType::DOUBLE ||
                inputs[i].getNumberOfElements() != 1) {
                throwError("HybridClas_Prol:badScalar",
                           "Input argument " + std::to_string(i + 1) +
                           " must be a real double scalar.");
            }
        }

        if (inputs[5].getType() != mexArrayType<iExt>()) {
            throwError("HybridClas_Prol:badArray",
                       std::string("Input argument 6 (iat_A) must be an ") + mexTypeName<iExt>() + " array.");
        }

        for (std::size_t i : {2u, 6u, 8u, 9u}) {
            if (inputs[i].getType() != mexArrayType<iReg>()) {
                throwError("HybridClas_Prol:badArray",
                           "Input argument " + std::to_string(i + 1) +
                           " must be an " + mexTypeName<iReg>() + " array.");
            }
        }

        if (inputs[7].getType() != ArrayType::DOUBLE) {
            throwError("HybridClas_Prol:badArray",
                       "Input argument 8 (coef_A) must be a double array.");
        }
    }

    void throwError(const std::string &id, const std::string &msg) {
        getEngine()->feval(u"error", 0,
            std::vector<Array>{
                factory.createCharArray(id),
                factory.createCharArray(msg)
            });
    }
};
