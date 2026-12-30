#pragma once

#include <cstdio>

#ifndef DEBUG
#define DEBUG false
#endif

extern FILE *dbfile;
void Open_DebugLog();
void Close_DebugLog();
