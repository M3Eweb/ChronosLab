//----------------------------------------------------------------------------------------
// EMIN_Prolong_compute.cpp
// MathWorks C++ MEX API (R2018a+)
//
// MATLAB signature:
//   [iat_Pout, ja_Pout, coef_Pout, info] =
//       EMIN_Prolong_compute(level,np,itmax,en_tol,condmax,prec,sol_type,
//                            nn,nn_C,ntv,nt_patt,SPDflag,fcnode,
//                            iat_A,ja_A,coef_A,iat_Pin,ja_Pin,coef_Pin,
//                            iat_patt,ja_patt,TV,verb);
//----------------------------------------------------------------------------------------

#include "mex_cpp_utils.h"
#include "EMIN_ImpProl.h"
#include "DebEnv.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#if defined(PRINT)
static constexpr bool dump = true;
#else
static constexpr bool dump = false;
#endif

using namespace matlab::data;
using matlab::mex::ArgumentList;

class MexFunction : public matlab::mex::Function {

    ArrayFactory factory;

    void mprint(const std::string &msg) {
        getEngine()->feval(u"fprintf", 0,
            std::vector<Array>{ factory.createCharArray(msg) });
    }

public:

    void operator()(ArgumentList outputs, ArgumentList inputs) override {
        validateArguments(outputs, inputs);

        if (dump) mprint("*** EMIN_Prolong_compute (C++ MEX API) ***\n");

        const int  level    = static_cast<int> (TypedArray<double>(inputs[0])[0]);
        const int  np       = static_cast<int> (TypedArray<double>(inputs[1])[0]);
        const int  itmax    = static_cast<int> (TypedArray<double>(inputs[2])[0]);
        const rExt en_tol   = static_cast<rExt>(TypedArray<double>(inputs[3])[0]);
        const rExt condmax  = static_cast<rExt>(TypedArray<double>(inputs[4])[0]);
        const int  prec     = static_cast<int> (TypedArray<double>(inputs[5])[0]);
        const int  sol_type = static_cast<int> (TypedArray<double>(inputs[6])[0]);
        const iReg nn       = static_cast<iReg>(TypedArray<double>(inputs[7])[0]);
        const iReg nn_C     = static_cast<iReg>(TypedArray<double>(inputs[8])[0]);
        const iReg ntv      = static_cast<iReg>(TypedArray<double>(inputs[9])[0]);
        const iExt nt_patt  = static_cast<iExt>(TypedArray<double>(inputs[10])[0]);
        const bool SPDflag  = static_cast<bool>(TypedArray<double>(inputs[11])[0]);
        const bool verb     = static_cast<bool>(TypedArray<double>(inputs[22])[0]);

        TypedArray<iReg> fcnode_arr   = std::move(inputs[12]);
        TypedArray<iExt> iat_A_arr    = std::move(inputs[13]);
        TypedArray<iReg> ja_A_arr     = std::move(inputs[14]);
        TypedArray<rExt> coef_A_arr   = std::move(inputs[15]);
        TypedArray<iExt> iat_Pin_arr  = std::move(inputs[16]);
        TypedArray<iReg> ja_Pin_arr   = std::move(inputs[17]);
        TypedArray<rExt> coef_Pin_arr = std::move(inputs[18]);
        TypedArray<iExt> iat_patt_arr = std::move(inputs[19]);
        TypedArray<iReg> ja_patt_arr  = std::move(inputs[20]);
        TypedArray<rExt> TVbuf_arr    = std::move(inputs[21]);

        auto fcnode_buf   = fcnode_arr.release();
        auto iat_A_buf    = iat_A_arr.release();
        auto ja_A_buf     = ja_A_arr.release();
        auto coef_A_buf   = coef_A_arr.release();
        auto iat_Pin_buf  = iat_Pin_arr.release();
        auto ja_Pin_buf   = ja_Pin_arr.release();
        auto coef_Pin_buf = coef_Pin_arr.release();
        auto iat_patt_buf = iat_patt_arr.release();
        auto ja_patt_buf  = ja_patt_arr.release();
        auto TVbuf_buf    = TVbuf_arr.release();

        std::vector<rExt*> TV(static_cast<std::size_t>(nn));
        rExt *TVbuf_ptr = TVbuf_buf.get();
        for (iReg i = 0; i < nn; ++i) {
            TV[static_cast<std::size_t>(i)] = TVbuf_ptr +
                static_cast<std::size_t>(i) * static_cast<std::size_t>(ntv);
        }

        DebEnv.SetLogNames("EMIN_MAIN_Logfile", "EMIN_thid_Logfile.");
        if (level == 1) {
            DebEnv.SetDebEnv(np, "w");
        } else {
            DebEnv.OpenDebugLog("a");
        }
        if (DEBUG) {
            std::fprintf(DebEnv.r_logfile,
                         "\n+++++++++++++++ LEVEL %2d +++++++++++++++\n\n", level);
            std::fflush(DebEnv.r_logfile);
            for (int i = 0; i < np; ++i) {
                std::fprintf(DebEnv.t_logfile[static_cast<std::size_t>(i)],
                             "\n+++++++++++++++ LEVEL %2d +++++++++++++++\n\n", level);
                std::fflush(DebEnv.t_logfile[static_cast<std::size_t>(i)]);
            }
        }

        double info[EMIN_INFO_SZ] = {};
        iExt *iat_Pout_raw  = nullptr;
        iReg *ja_Pout_raw   = nullptr;
        rExt *coef_Pout_raw = nullptr;

        int ierr = EMIN_ImpProl(np, itmax, en_tol, condmax,
                                prec, sol_type, nn, nn_C, ntv,
                                nt_patt, fcnode_buf.get(), SPDflag,
                                iat_A_buf.get(), ja_A_buf.get(), coef_A_buf.get(),
                                iat_Pin_buf.get(), ja_Pin_buf.get(), coef_Pin_buf.get(),
                                iat_patt_buf.get(), ja_patt_buf.get(),
                                TV.data(),
                                iat_Pout_raw, ja_Pout_raw, coef_Pout_raw,
                                info, verb);

        MallocGuard g_iat(iat_Pout_raw);
        MallocGuard g_ja(ja_Pout_raw);
        MallocGuard g_coef(coef_Pout_raw);

        DebEnv.CloseDebugLog();

        if (!iat_Pout_raw || !ja_Pout_raw || !coef_Pout_raw) {
            throwError("EMIN_Prolong:nullPointer",
                       "Kernel returned a null pointer — likely an allocation failure.");
        }
        if (ierr != 0) {
            throwError("EMIN_Prolong:computeError",
                       "EMIN_ImpProl returned error code: " + std::to_string(ierr));
        }

        const std::size_t n1      = static_cast<std::size_t>(nn) + 1;
        const std::size_t nt_Pout = static_cast<std::size_t>(iat_Pout_raw[nn]);

        auto iat_buf  = factory.createBuffer<iExt>(n1);
        auto ja_buf   = factory.createBuffer<iReg>(nt_Pout);
        auto coef_buf = factory.createBuffer<double>(nt_Pout);

        iExt   *iat_dst  = iat_buf.get();
        iReg   *ja_dst   = ja_buf.get();
        double *coef_dst = coef_buf.get();

        for (std::size_t k = 0; k < n1; ++k) iat_dst[k] = iat_Pout_raw[k] + 1;
        for (std::size_t k = 0; k < nt_Pout; ++k) {
            ja_dst[k]   = ja_Pout_raw[k] + 1;
            coef_dst[k] = coef_Pout_raw[k];
        }

        TypedArray<iExt>   iat_final  = factory.createArrayFromBuffer<iExt>({1, n1}, std::move(iat_buf));
        TypedArray<iReg>   ja_final   = factory.createArrayFromBuffer<iReg>({1, nt_Pout}, std::move(ja_buf));
        TypedArray<double> coef_final = factory.createArrayFromBuffer<double>({1, nt_Pout}, std::move(coef_buf));

        TypedArray<double> info_out =
            factory.createArray<double>({1, static_cast<std::size_t>(EMIN_INFO_SZ)});
        std::copy(info, info + EMIN_INFO_SZ, info_out.begin());

        outputs[0] = std::move(iat_final);
        outputs[1] = std::move(ja_final);
        outputs[2] = std::move(coef_final);
        outputs[3] = std::move(info_out);

        if (dump) mprint("\n");
    }

private:

    void validateArguments(ArgumentList &outputs, ArgumentList &inputs) {
        if (inputs.size() != 23) {
            throwError("EMIN_Prolong:badInputCount",
                       "Expected 23 input arguments, got " + std::to_string(inputs.size()) + ".");
        }
        if (outputs.size() != 4) {
            throwError("EMIN_Prolong:badOutputCount",
                       "Expected 4 output arguments, got " + std::to_string(outputs.size()) + ".");
        }

        for (std::size_t i = 0; i < 12; ++i) {
            if (inputs[i].getType() != ArrayType::DOUBLE ||
                inputs[i].getNumberOfElements() != 1) {
                throwError("EMIN_Prolong:badScalar",
                           "Input argument " + std::to_string(i + 1) +
                           " must be a real double scalar.");
            }
        }
        if (inputs[22].getType() != ArrayType::DOUBLE ||
            inputs[22].getNumberOfElements() != 1) {
            throwError("EMIN_Prolong:badScalar",
                       "Input argument 23 must be a real double scalar.");
        }

        for (std::size_t i : {13u, 16u, 19u}) {
            if (inputs[i].getType() != mexArrayType<iExt>()) {
                throwError("EMIN_Prolong:badArray",
                           "Input argument " + std::to_string(i + 1) +
                           " must be an " + mexTypeName<iExt>() + " array.");
            }
        }
        for (std::size_t i : {12u, 14u, 17u, 20u}) {
            if (inputs[i].getType() != mexArrayType<iReg>()) {
                throwError("EMIN_Prolong:badArray",
                           "Input argument " + std::to_string(i + 1) +
                           " must be an " + mexTypeName<iReg>() + " array.");
            }
        }
        for (std::size_t i : {15u, 18u, 21u}) {
            if (inputs[i].getType() != ArrayType::DOUBLE) {
                throwError("EMIN_Prolong:badArray",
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
