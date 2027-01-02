#include "mex_cpp_utils.h"
#include "compute_local_fsai.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace matlab::data;
using matlab::mex::ArgumentList;

//----------------------------------------------------------------------------------------
// MathWorks C++ MEX API (R2018a+) — expects 1-based indices for iat and ja.
// MATLAB signature:
//   [nterm_G, iat_G, ja_G, coef_G, is_posdef] =
//       SYM_aFSAI_compute(nthread, n_step, step_size, tau, eps,
//                         nrows, nrows_M, nterm_M,
//                         iat_M, ja_M, coef_M)
//----------------------------------------------------------------------------------------
class MexFunction : public matlab::mex::Function {

    ArrayFactory factory;

public:

    void operator()(ArgumentList outputs, ArgumentList inputs) override {
        validateArguments(outputs, inputs);

        const iReg nthread   = static_cast<iReg>(TypedArray<double>(inputs[0])[0]);
        const iReg n_step    = static_cast<iReg>(TypedArray<double>(inputs[1])[0]);
        const iReg step_size = static_cast<iReg>(TypedArray<double>(inputs[2])[0]);
        const rExt tau       = static_cast<rExt>(TypedArray<double>(inputs[3])[0]);
        const rExt eps       = static_cast<rExt>(TypedArray<double>(inputs[4])[0]);
        const iReg nrows     = static_cast<iReg>(TypedArray<double>(inputs[5])[0]);
        const iReg nrows_M   = static_cast<iReg>(TypedArray<double>(inputs[6])[0]);
        const iExt nterm_M   = static_cast<iExt>(TypedArray<double>(inputs[7])[0]);

        const TypedArray<iExt> iat_M_arr  = inputs[8];
        const TypedArray<iReg> ja_M_arr   = inputs[9];
        const TypedArray<rExt> coef_M_arr = inputs[10];

        const iExt *iat_M  = &(*iat_M_arr.begin());
        const iReg *ja_M   = &(*ja_M_arr.begin());
        const rExt *coef_M = &(*coef_M_arr.begin());

        const iExt kmax    = 1 + static_cast<iExt>(n_step) * static_cast<iExt>(step_size);
        const iExt nzmax_G = static_cast<iExt>(nrows) * kmax;

        iExt              nterm_G_val = 0;
        std::vector<iExt> iat_G_vec(static_cast<std::size_t>(nrows) + 1, 0);
        std::vector<iReg> ja_G_vec(static_cast<std::size_t>(nzmax_G), 0);
        std::vector<rExt> coef_G_vec(static_cast<std::size_t>(nzmax_G), 0.0);
        bool              is_posdef_val = true;

        compute_local_fsai(nthread, n_step, step_size, tau, eps,
                           nrows, nrows_M, nterm_M,
                           iat_M, ja_M, coef_M,
                           &nterm_G_val, iat_G_vec.data(), ja_G_vec.data(),
                           coef_G_vec.data(), &is_posdef_val);

        const std::size_t sz_rows1 = static_cast<std::size_t>(nrows) + 1;
        const std::size_t sz_nt    = static_cast<std::size_t>(nterm_G_val);

        TypedArray<iExt> out_nterm_G = factory.createArray<iExt>({1, 1});
        out_nterm_G[0] = nterm_G_val;

        TypedArray<iExt> out_iat_G = factory.createArray<iExt>({1, sz_rows1});
        std::copy(iat_G_vec.begin(), iat_G_vec.end(), out_iat_G.begin());

        TypedArray<iReg> out_ja_G = factory.createArray<iReg>({1, sz_nt});
        std::copy(ja_G_vec.begin(),
                  ja_G_vec.begin() + static_cast<std::ptrdiff_t>(sz_nt),
                  out_ja_G.begin());

        TypedArray<double> out_coef_G = factory.createArray<double>({1, sz_nt});
        std::copy(coef_G_vec.begin(),
                  coef_G_vec.begin() + static_cast<std::ptrdiff_t>(sz_nt),
                  out_coef_G.begin());

        outputs[0] = std::move(out_nterm_G);
        outputs[1] = std::move(out_iat_G);
        outputs[2] = std::move(out_ja_G);
        outputs[3] = std::move(out_coef_G);

        if (outputs.size() > 4) {
            TypedArray<bool> out_is_posdef = factory.createArray<bool>({1, 1});
            out_is_posdef[0] = is_posdef_val;
            outputs[4] = std::move(out_is_posdef);
        }
    }

private:

    void validateArguments(ArgumentList &outputs, ArgumentList &inputs) {
        if (inputs.size() != 11) {
            throwError("LocalFSAI:badInputCount",
                       "Expected 11 input arguments, got " + std::to_string(inputs.size()) + ".");
        }
        if (outputs.size() != 4 && outputs.size() != 5) {
            throwError("LocalFSAI:badOutputCount",
                       "Expected 4 or 5 output arguments, got " + std::to_string(outputs.size()) + ".");
        }

        for (std::size_t i = 0; i < 8; ++i) {
            if (inputs[i].getType() != ArrayType::DOUBLE ||
                inputs[i].getNumberOfElements() != 1) {
                throwError("LocalFSAI:badScalar",
                           "Input argument " + std::to_string(i + 1) +
                           " must be a real double scalar.");
            }
        }

        if (inputs[8].getType() != mexArrayType<iExt>()) {
            throwError("LocalFSAI:badArray",
                       std::string("Input argument 9 (iat_M) must be an ") + mexTypeName<iExt>() + " array.");
        }
        if (inputs[9].getType() != mexArrayType<iReg>()) {
            throwError("LocalFSAI:badArray",
                       std::string("Input argument 10 (ja_M) must be an ") + mexTypeName<iReg>() + " array.");
        }
        if (inputs[10].getType() != ArrayType::DOUBLE) {
            throwError("LocalFSAI:badArray",
                       "Input argument 11 (coef_M) must be a double array.");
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
