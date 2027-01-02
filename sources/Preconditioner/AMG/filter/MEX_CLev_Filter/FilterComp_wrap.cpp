//----------------------------------------------------------------------------------------
// FilterComp_wrap.cpp
// MathWorks C++ MEX API (R2018a+)
//
// MATLAB signature:
//   [nt_AC, iat_AC, ja_AC, coef_AC] =
//       FilterComp_wrap(np, tau, nn_A, iat_A, ja_A, coef_A,
//                       nt_patt, iat_patt, ja_patt, ntv, TV)
//----------------------------------------------------------------------------------------

#include "mex_cpp_utils.h"
#include "FilterComp.h"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

using namespace matlab::data;
using matlab::mex::ArgumentList;

class MexFunction : public matlab::mex::Function {

    ArrayFactory factory;

public:

    void operator()(ArgumentList outputs, ArgumentList inputs) override {
        validateArguments(outputs, inputs);

        const int  np      = static_cast<int> (TypedArray<double>(inputs[0])[0]);
        const rExt tau     = static_cast<rExt>(TypedArray<double>(inputs[1])[0]);
        const iReg nn_A    = static_cast<iReg>(TypedArray<double>(inputs[2])[0]);
        const iExt nt_patt = static_cast<iExt>(TypedArray<double>(inputs[6])[0]);
        const iReg ntv     = static_cast<iReg>(TypedArray<double>(inputs[9])[0]);

        const TypedArray<iExt> iat_A_arr    = inputs[3];
        const TypedArray<iReg> ja_A_arr     = inputs[4];
        const TypedArray<rExt> coef_A_arr   = inputs[5];
        const TypedArray<iExt> iat_patt_arr = inputs[7];
        const TypedArray<iReg> ja_patt_arr  = inputs[8];
        const TypedArray<rExt> TV_arr       = inputs[10];

        std::vector<iExt> iat_A_vec   (iat_A_arr.begin(),    iat_A_arr.end());
        std::vector<iReg> ja_A_vec    (ja_A_arr.begin(),     ja_A_arr.end());
        std::vector<rExt> coef_A_vec  (coef_A_arr.begin(),   coef_A_arr.end());
        std::vector<iExt> iat_patt_vec(iat_patt_arr.begin(), iat_patt_arr.end());
        std::vector<iReg> ja_patt_vec (ja_patt_arr.begin(),  ja_patt_arr.end());
        std::vector<rExt> tv_buffer_vec(TV_arr.begin(), TV_arr.end());

        std::vector<rExt*> TV_2D(static_cast<std::size_t>(nn_A));
        for (iReg i = 0; i < nn_A; ++i) {
            TV_2D[static_cast<std::size_t>(i)] = tv_buffer_vec.data() +
                static_cast<std::size_t>(i) * static_cast<std::size_t>(ntv);
        }

        iExt  nt_AC       = 0;
        iExt *iat_AC_raw  = nullptr;
        iReg *ja_AC_raw   = nullptr;
        rExt *coef_AC_raw = nullptr;

        int ierr = FilterComp(np, tau, nn_A,
                              iat_A_vec.data(), ja_A_vec.data(), coef_A_vec.data(),
                              nt_patt, iat_patt_vec.data(), ja_patt_vec.data(),
                              ntv, TV_2D.data(),
                              nt_AC, iat_AC_raw, ja_AC_raw, coef_AC_raw);

        MallocGuard g_iat(iat_AC_raw);
        MallocGuard g_ja(ja_AC_raw);
        MallocGuard g_coef(coef_AC_raw);

        if (!iat_AC_raw || !ja_AC_raw || !coef_AC_raw) {
            throwError("FilterComp:nullPointer",
                       "Kernel returned a null pointer — likely an allocation failure.");
        }
        if (ierr != 0) {
            throwError("FilterComp:computeError",
                       "FilterComp returned error code: " + std::to_string(ierr));
        }

        const std::size_t sz_iat = static_cast<std::size_t>(nn_A) + 1;
        const std::size_t sz_nt  = static_cast<std::size_t>(nt_AC);

        TypedArray<double> out_nt_AC =
            factory.createScalar<double>(static_cast<double>(nt_AC));

        TypedArray<double> out_iat_AC = factory.createArray<double>({sz_iat, 1});
        {
            auto it = out_iat_AC.begin();
            for (std::size_t i = 0; i < sz_iat; ++i, ++it) {
                *it = static_cast<double>(iat_AC_raw[i] + 1);
            }
        }

        TypedArray<double> out_ja_AC = factory.createArray<double>({sz_nt, 1});
        {
            auto it = out_ja_AC.begin();
            for (std::size_t i = 0; i < sz_nt; ++i, ++it) {
                *it = static_cast<double>(ja_AC_raw[i] + 1);
            }
        }

        TypedArray<double> out_coef_AC = factory.createArray<double>({sz_nt, 1});
        std::copy(coef_AC_raw, coef_AC_raw + sz_nt, out_coef_AC.begin());

        outputs[0] = std::move(out_nt_AC);
        outputs[1] = std::move(out_iat_AC);
        outputs[2] = std::move(out_ja_AC);
        outputs[3] = std::move(out_coef_AC);
    }

private:

    void validateArguments(ArgumentList &outputs, ArgumentList &inputs) {
        if (inputs.size() != 11) {
            throwError("FilterComp:badInputCount",
                       "Expected 11 input arguments, got " + std::to_string(inputs.size()) + ".");
        }
        if (outputs.size() != 4) {
            throwError("FilterComp:badOutputCount",
                       "Expected 4 output arguments, got " + std::to_string(outputs.size()) + ".");
        }

        for (std::size_t i : {0u, 1u, 2u, 6u, 9u}) {
            if (inputs[i].getType() != ArrayType::DOUBLE ||
                inputs[i].getNumberOfElements() != 1) {
                throwError("FilterComp:badScalar",
                           "Input argument " + std::to_string(i + 1) +
                           " must be a real double scalar.");
            }
        }

        for (std::size_t i : {3u, 7u}) {
            if (inputs[i].getType() != mexArrayType<iExt>()) {
                throwError("FilterComp:badArray",
                           "Input argument " + std::to_string(i + 1) +
                           " must be an " + mexTypeName<iExt>() + " array.");
            }
        }

        for (std::size_t i : {4u, 8u}) {
            if (inputs[i].getType() != mexArrayType<iReg>()) {
                throwError("FilterComp:badArray",
                           "Input argument " + std::to_string(i + 1) +
                           " must be an " + mexTypeName<iReg>() + " array.");
            }
        }

        for (std::size_t i : {5u, 10u}) {
            if (inputs[i].getType() != ArrayType::DOUBLE) {
                throwError("FilterComp:badArray",
                           "Input argument " + std::to_string(i + 1) +
                           " must be a double array.");
            }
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
