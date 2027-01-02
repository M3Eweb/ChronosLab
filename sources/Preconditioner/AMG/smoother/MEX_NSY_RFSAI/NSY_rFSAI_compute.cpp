#include "mex_cpp_utils.h"
#include "Compute_nsy_rfsai.h"

#include <algorithm>
#include <omp.h>
#include <string>
#include <vector>

#if defined(PRINT)
static constexpr bool dump = true;
#else
static constexpr bool dump = false;
#endif

using namespace matlab::data;
using matlab::mex::ArgumentList;

//----------------------------------------------------------------------------------------
// MathWorks C++ MEX API (R2018a+)
// MATLAB signature:
//   [iat_FL, ja_FL, coef_FL, iat_FU, ja_FU, coef_FU] =
//       NSY_rFSAI_compute(nstep, step_size, epsilon, nn_A, iat_A, ja_A, coef_A, num_threads)
//----------------------------------------------------------------------------------------
class MexFunction : public matlab::mex::Function {

    ArrayFactory factory;

    void mprint(const std::string &msg) {
        getEngine()->feval(u"fprintf", 0,
            std::vector<Array>{ factory.createCharArray(msg) });
    }

public:

    void operator()(ArgumentList outputs, ArgumentList inputs) override {
        validateArguments(outputs, inputs);

        if (dump) mprint("*** NSY_rFSAI_compute (C++ MEX API) ***\n");

        const int  nstep       = static_cast<int> (TypedArray<double>(inputs[0])[0]);
        const int  step_size   = static_cast<int> (TypedArray<double>(inputs[1])[0]);
        const rExt epsilon     = static_cast<rExt>(TypedArray<double>(inputs[2])[0]);
        const iReg nn_A        = static_cast<iReg>(TypedArray<double>(inputs[3])[0]);
        const int  num_threads = std::max(1, static_cast<int>(TypedArray<double>(inputs[7])[0]));

        const TypedArray<iExt> iat_A_arr  = inputs[4];
        const TypedArray<iReg> ja_A_arr   = inputs[5];
        const TypedArray<rExt> coef_A_arr = inputs[6];

        const iExt *iat_A  = &(*iat_A_arr.begin());
        const iReg *ja_A   = &(*ja_A_arr.begin());
        const rExt *coef_A = &(*coef_A_arr.begin());

        iExt *iat_FL_raw  = nullptr, *iat_FU_raw  = nullptr;
        iReg *ja_FL_raw   = nullptr, *ja_FU_raw   = nullptr;
        rExt *coef_FL_raw = nullptr, *coef_FU_raw = nullptr;

        int ierr = Compute_nsy_rfsai(
            nstep, step_size, epsilon, nn_A,
            iat_A, ja_A, coef_A,
            iat_FL_raw, ja_FL_raw, coef_FL_raw,
            iat_FU_raw, ja_FU_raw, coef_FU_raw,
            num_threads);

        MallocGuard g_iat_FL(iat_FL_raw);
        MallocGuard g_ja_FL(ja_FL_raw);
        MallocGuard g_cFL(coef_FL_raw);
        MallocGuard g_iat_FU(iat_FU_raw);
        MallocGuard g_ja_FU(ja_FU_raw);
        MallocGuard g_cFU(coef_FU_raw);

        if (ierr != 0) {
            throwError("NSY_rFSAI:computeError",
                       "Compute_nsy_rfsai returned error code: " + std::to_string(ierr));
        }
        if (!iat_FL_raw || !ja_FL_raw || !coef_FL_raw ||
            !iat_FU_raw || !ja_FU_raw || !coef_FU_raw) {
            throwError("NSY_rFSAI:nullPointer",
                       "Kernel returned a null pointer - likely an allocation failure.");
        }

        const std::size_t n1    = static_cast<std::size_t>(nn_A) + 1;
        const std::size_t nt_FL = static_cast<std::size_t>(iat_FL_raw[nn_A]);
        const std::size_t nt_FU = static_cast<std::size_t>(iat_FU_raw[nn_A]);

        TypedArray<iExt> iat_FL_out = factory.createArray<iExt>({1, n1});
        {
            auto it = iat_FL_out.begin();
            for (std::size_t k = 0; k < n1; ++k, ++it) *it = iat_FL_raw[k] + 1;
        }
        TypedArray<iReg> ja_FL_out = factory.createArray<iReg>({1, nt_FL});
        {
            auto it = ja_FL_out.begin();
            for (std::size_t k = 0; k < nt_FL; ++k, ++it) *it = ja_FL_raw[k] + 1;
        }
        TypedArray<double> coef_FL_out = factory.createArray<double>({1, nt_FL});
        std::copy(coef_FL_raw, coef_FL_raw + nt_FL, coef_FL_out.begin());

        TypedArray<iExt> iat_FU_out = factory.createArray<iExt>({1, n1});
        {
            auto it = iat_FU_out.begin();
            for (std::size_t k = 0; k < n1; ++k, ++it) *it = iat_FU_raw[k] + 1;
        }
        TypedArray<iReg> ja_FU_out = factory.createArray<iReg>({1, nt_FU});
        {
            auto it = ja_FU_out.begin();
            for (std::size_t k = 0; k < nt_FU; ++k, ++it) *it = ja_FU_raw[k] + 1;
        }
        TypedArray<double> coef_FU_out = factory.createArray<double>({1, nt_FU});
        std::copy(coef_FU_raw, coef_FU_raw + nt_FU, coef_FU_out.begin());

        outputs[0] = std::move(iat_FL_out);
        outputs[1] = std::move(ja_FL_out);
        outputs[2] = std::move(coef_FL_out);
        outputs[3] = std::move(iat_FU_out);
        outputs[4] = std::move(ja_FU_out);
        outputs[5] = std::move(coef_FU_out);

        if (dump) mprint("\n");
    }

private:

    void validateArguments(ArgumentList &outputs, ArgumentList &inputs) {
        if (inputs.size() != 8) {
            throwError("NSY_rFSAI:badInputCount",
                       "Expected 8 input arguments, got " + std::to_string(inputs.size()) + ".");
        }
        if (outputs.size() != 6) {
            throwError("NSY_rFSAI:badOutputCount",
                       "Expected 6 output arguments, got " + std::to_string(outputs.size()) + ".");
        }

        for (std::size_t i : {0u, 1u, 2u, 3u, 7u}) {
            if (inputs[i].getType() != ArrayType::DOUBLE ||
                inputs[i].getNumberOfElements() != 1) {
                throwError("NSY_rFSAI:badScalar",
                           "Input argument " + std::to_string(i + 1) +
                           " must be a real double scalar.");
            }
        }
        if (inputs[4].getType() != mexArrayType<iExt>()) {
            throwError("NSY_rFSAI:badArray",
                       std::string("Input argument 5 (iat_A) must be an ") + mexTypeName<iExt>() + " array.");
        }
        if (inputs[5].getType() != mexArrayType<iReg>()) {
            throwError("NSY_rFSAI:badArray",
                       std::string("Input argument 6 (ja_A) must be an ") + mexTypeName<iReg>() + " array.");
        }
        if (inputs[6].getType() != ArrayType::DOUBLE) {
            throwError("NSY_rFSAI:badArray",
                       "Input argument 7 must be a double array.");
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
