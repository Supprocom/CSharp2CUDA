#ifndef PATTERN_RESEARCHER_NVRTC_STDDEF_H
#define PATTERN_RESEARCHER_NVRTC_STDDEF_H
typedef decltype(sizeof(0)) size_t;
typedef decltype((char*)0 - (char*)0) ptrdiff_t;
#ifndef NULL
#define NULL 0
#endif
#define offsetof(type, member) ((size_t)__INTADDR__(&(((type*)0)->member)))
#endif
