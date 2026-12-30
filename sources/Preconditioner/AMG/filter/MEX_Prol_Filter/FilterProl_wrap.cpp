//----------------------------------------------------------------------------------------
// FilterProl_wrap.cpp
// MathWorks C++ MEX API (R2018a+)
//
// MATLAB signature:
//   [nt_PF, iat_PF, ja_PF, coef_PF] =
//       FilterProl_wrap(np, perc, tol, nn_P, iat_P, ja_P, coef_P,
//                       nr_TV, ntv, TV)
//----------------------------------------------------------------------------------------

#include "mex_cpp_utils.h"
#include "FilterProl.h"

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

        const int  np    = static_cast<int> (TypedArray<double>(inputs[0])[0]);
        const rExt perc  = static_cast<rExt>(TypedArray<double>(inputs[1])[0]);
        const rExt tol   = static_cast<rExt>(TypedArray<double>(inputs[2])[0]);
        const iReg nn_P  = static_cast<iReg>(TypedArray<double>(inputs[3])[0]);
        const iReg nr_TV = static_cast<iReg>(TypedArray<double>(inputs[7])[0]);
        const iReg ntv   = static_cast<iReg>(TypedArray<double>(inputs[8])[0]);

        const TypedArray<iExt> iat_P_arr  = inputs[4];
        const TypedArray<iReg> ja_P_arr   = inputs[5];
        const TypedArray<rExt> coef_P_arr = inputs[6];
        const TypedArray<rExt> TV_arr     = inputs[9];

        std::vector<iExt> iat_P_vec (iat_P_arr.begin(),  iat_P_arr.end());
        std::vector<iReg> ja_P_vec  (ja_P_arr.begin(),   ja_P_arr.end());
        std::vector<rExt> coef_P_vec(coef_P_arr.begin(), coef_P_arr.end());
        std::vector<rExt> tv_buffer_vec(TV_arr.begin(), TV_arr.end());

        std::vector<rExt*> TV_2D(static_cast<std::size_t>(nr_TV));
        for (iReg i = 0; i < nr_TV; ++i) {
            TV_2D[static_cast<std::size_t>(i)] = tv_buffer_vec.data() +
                static_cast<std::size_t>(i) * static_cast<std::size_t>(ntv);
        }

        iExt  nt_PF       = 0;
        iExt *iat_PF_raw  = nullptr;
        iReg *ja_PF_raw   = nullptr;
        rExt *coef_PF_raw = nullptr;

        int ierr = FilterProl(np, perc, tol,
                              nn_P, iat_P_vec.data(), ja_P_vec.data(), coef_P_vec.data(),
                              ntv, TV_2D.data(),
                              nt_PF, iat_PF_raw, ja_PF_raw, coef_PF_raw);

        MallocGuard g_iat(iat_PF_raw);
        MallocGuard g_ja(ja_PF_raw);
        MallocGuard g_coef(coef_PF_raw);

        if (!iat_PF_raw || !ja_PF_raw || !coef_PF_raw) {
            throwError("FilterProl:nullPointer",
                       "Kernel returned a null pointer — likely an allocation failure.");
        }
        if (ierr != 0) {
            throwError("FilterProl:computeError",
                       "FilterProl returned error code: " + std::to_string(ierr));
        }

        const std::size_t sz_iat = static_cast<std::size_t>(nn_P) + 1;
        const std::size_t sz_nt  = static_cast<std::size_t>(nt_PF);

        TypedArray<double> out_nt_PF =
            factory.createScalar<double>(static_cast<double>(nt_PF));

        TypedArray<double> out_iat_PF = factory.createArray<double>({sz_iat, 1});
        {
            auto it = out_iat_PF.begin();
            for (std::size_t i = 0; i < sz_iat; ++i, ++it) {
                *it = static_cast<double>(iat_PF_raw[i] + 1);
            }
        }

        TypedArray<double> out_ja_PF = factory.createArray<double>({sz_nt, 1});
        {
            auto it = out_ja_PF.begin();
            for (std::size_t i = 0; i < sz_nt; ++i, ++it) {
                *it = static_cast<double>(ja_PF_raw[i] + 1);
            }
        }

        TypedArray<double> out_coef_PF = factory.createArray<double>({sz_nt, 1});
        std::copy(coef_PF_raw, coef_PF_raw + sz_nt, out_coef_PF.begin());

        outputs[0] = std::move(out_nt_PF);
        outputs[1] = std::move(out_iat_PF);
        outputs[2] = std::move(out_ja_PF);
        outputs[3] = std::move(out_coef_PF);
    }

private:

    void validateArguments(ArgumentList &outputs, ArgumentList &inputs) {
        if (inputs.size() != 10) {
            throwError("FilterProl:badInputCount",
                       "Expected 10 input arguments, got " + std::to_string(inputs.size()) + ".");
        }
        if (outputs.size() != 4) {
            throwError("FilterProl:badOutputCount",
                       "Expected 4 output arguments, got " + std::to_string(outputs.size()) + ".");
        }

        for (std::size_t i : {0u, 1u, 2u, 3u, 7u, 8u}) {
            if (inputs[i].getType() != ArrayType::DOUBLE ||
                inputs[i].getNumberOfElements() != 1) {
                throwError("FilterProl:badScalar",
                           "Input argument " + std::to_string(i + 1) +
                           " must be a real double scalar.");
            }
        }

        if (inputs[4].getType() != mexArrayType<iExt>()) {
            throwError("FilterProl:badArray",
                       std::string("Input argument 5 must be an ") + mexTypeName<iExt>() + " array.");
        }
        if (inputs[5].getType() != mexArrayType<iReg>()) {
            throwError("FilterProl:badArray",
                       std::string("Input argument 6 must be an ") + mexTypeName<iReg>() + " array.");
        }

        for (std::size_t i : {6u, 9u}) {
            if (inputs[i].getType() != ArrayType::DOUBLE) {
                throwError("FilterProl:badArray",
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
