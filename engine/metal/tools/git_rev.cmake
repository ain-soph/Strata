# cmake -DSRC=<source dir> -DOUT=<header> -P git_rev.cmake: the engine's commit as STRATA_GIT_REV in OUT, rewritten only when it changed
# (run at every build by the strata_git_rev target: a rebuild after a commit takes the new commit, not the one of the configure).
# It keys the GPU-driven rounds' draft-costs table (generate.cpp chain_costs_key_part), so a table is never reused across commits.
execute_process(COMMAND git -C ${SRC} rev-parse --short=9 HEAD OUTPUT_VARIABLE rev OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT rev)
  set(rev unknown)
endif()
set(text "#define STRATA_GIT_REV \"${rev}\"\n")
set(old "")
if(EXISTS ${OUT})
  file(READ ${OUT} old)
endif()
if(NOT old STREQUAL text)
  file(WRITE ${OUT} "${text}")
endif()
