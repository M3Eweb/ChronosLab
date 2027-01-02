#include "DebEnv.h"

DebugEnvironment::DebugEnvironment() = default;

DebugEnvironment::~DebugEnvironment() {
    CloseDebugLog();
}

void DebugEnvironment::SetLogNames(const std::string &main_name,
                                   const std::string &thread_prefix) {
    main_log_name = main_name;
    thread_log_prefix = thread_prefix;
}

void DebugEnvironment::SetDebEnv(const int nthreads_in, const char *mode) {
    nthreads = nthreads_in;

    if (DEBUG) {
        OpenDebugLog(mode);
        iLevPrint.resize(3);
        iLevPrint[0] = 0;
        iLevPrint[1] = 1111;
        iLevPrint[2] = 1112;
    }
}

bool DebugEnvironment::ChkPrtLevel(iReg ilev) {
    if (DEBUG) {
        for (iReg lev : iLevPrint) {
            if (lev == ilev) return true;
        }
    }
    return false;
}

void DebugEnvironment::OpenDebugLog(const char *mode) {
    if (DEBUG && !OPEN_LOG) {
        OPEN_LOG = true;
        r_logfile = std::fopen(main_log_name.c_str(), mode);
        t_logfile.resize(static_cast<std::size_t>(nthreads), nullptr);

        for (int i = 0; i < nthreads; ++i) {
            std::stringstream ss;
            ss << std::setw(2) << std::setfill('0') << i;
            std::string logfile_name = thread_log_prefix + ss.str();
            t_logfile[static_cast<std::size_t>(i)] = std::fopen(logfile_name.c_str(), mode);
        }
    }
}

void DebugEnvironment::CloseDebugLog() {
    if (DEBUG && OPEN_LOG) {
        OPEN_LOG = false;
        if (r_logfile) {
            std::fclose(r_logfile);
            r_logfile = nullptr;
        }
        for (FILE *fp : t_logfile) {
            if (fp) std::fclose(fp);
        }
        t_logfile.clear();
    }
}

DebugEnvironment DebEnv;
