#pragma once

#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "precision.h"

#ifndef DEBUG
#define DEBUG false
#endif

#ifndef VERB_LEV
#define VERB_LEV 2
#endif

class DebugEnvironment {
private:
    bool OPEN_LOG = false;
    std::string main_log_name = "M3ELib_Logfile";
    std::string thread_log_prefix = "t_M3ELib_Logfile.";

public:
    int nthreads = 1;
    FILE *r_logfile = nullptr;
    std::vector<FILE*> t_logfile;
    std::vector<iReg> iLevPrint;

    DebugEnvironment();
    ~DebugEnvironment();

    void SetLogNames(const std::string &main_name, const std::string &thread_prefix);
    void OpenDebugLog(const char *mode);
    void CloseDebugLog();
    void SetDebEnv(const int nthreads_in, const char *mode);
    bool ChkPrtLevel(iReg ilev);
};

extern DebugEnvironment DebEnv;
