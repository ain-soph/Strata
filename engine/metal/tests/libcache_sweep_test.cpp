// metal/tests/libcache_sweep_test.cpp - the library cache's startup sweep (src/libcache_sweep.h): a fill's temporaries go when
// their process has ended or they are a day old; a live process's temporaries, finished libraries and other files stay.
// No GPU: files in a temporary folder.  Exit 0 = every check passed.
#include "../src/libcache_sweep.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;
static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}
static void touch(const fs::path& p) { std::ofstream(p) << "x"; }

int main() {
    // a pid that has certainly ended: a child that exits, reaped
    const pid_t dead = ::fork();
    if (dead == 0) ::_exit(0);
    ::waitpid(dead, nullptr, 0);
    const std::string me = std::to_string((long) ::getpid()), gone = std::to_string((long) dead), parent = std::to_string((long) ::getppid());

    check(mtl::libcache_tmp_pid("361a289566e22ffe.metallib.30989.metal") == 30989, "parses <key>.metallib.<pid>.metal");
    check(mtl::libcache_tmp_pid("361a289566e22ffe.metallib.30989.air") == 30989, "parses .air");
    check(mtl::libcache_tmp_pid("361a289566e22ffe.metallib.30989.metallib") == 30989, "parses .metallib");
    check(mtl::libcache_tmp_pid("361a289566e22ffe.metallib") == -1, "a finished library is not a temporary");
    check(mtl::libcache_tmp_pid("361a289566e22ffe.metallib.30989.txt") == -1, "an unknown extension is not a temporary");
    check(mtl::libcache_tmp_pid("361a289566e22ffe.metallib.x9.metal") == -1, "a non-numeric pid is not a temporary");
    check(mtl::libcache_tmp_pid(".metallib.1.metal") == -1, "no key: not a temporary");

    const fs::path dir = fs::temp_directory_path() / ("libcache_sweep_test." + me);
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::string k = "0123456789abcdef.metallib";
    const fs::path d_metal = dir / (k + "." + gone + ".metal"), d_air = dir / (k + "." + gone + ".air"), d_lib = dir / (k + "." + gone + ".metallib");
    const fs::path mine = dir / (k + "." + me + ".metal"), par = dir / (k + "." + parent + ".air");
    const fs::path mine_old = dir / ("fedcba9876543210.metallib." + me + ".air");
    const fs::path done = dir / k, other = dir / "notes.txt", odd = dir / (k + "." + gone + ".txt");
    for (const auto& p : {d_metal, d_air, d_lib, mine, par, mine_old, done, other, odd}) touch(p);
    fs::last_write_time(mine_old, fs::file_time_type::clock::now() - std::chrono::hours(48));

    const int n = mtl::libcache_sweep(dir.string());
    check(n == 4, "removed 4 files (3 of the ended process, 1 day-old of a live one): " + std::to_string(n));
    check(!fs::exists(d_metal) && !fs::exists(d_air) && !fs::exists(d_lib), "an ended process's .metal / .air / .metallib are gone");
    check(fs::exists(mine), "this (live) process's temporary stays");
    check(fs::exists(par), "another live process's temporary stays");
    check(!fs::exists(mine_old), "a day-old temporary goes even when its pid is alive (reused pid)");
    check(fs::exists(done), "the finished library stays");
    check(fs::exists(other) && fs::exists(odd), "files not named like a temporary stay");
    check(mtl::libcache_sweep(dir.string()) == 0, "a second sweep finds nothing");
    check(mtl::libcache_sweep((dir / "missing").string()) == 0, "a missing folder: nothing, no throw");
    fs::remove_all(dir);
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
