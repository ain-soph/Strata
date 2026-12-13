// metal/src/libcache_sweep.h - the leftovers of the library cache's fills (mtl_rt.mm libcache_fill).
//
// A fill writes <cache>/<key>.metallib.<pid>.metal, compiles it to .air and links <key>.metallib.<pid>.metallib, then renames
// that to <key>.metallib (atomic in one folder) and removes the rest.  A process that ends while its background fill runs (a
// server stopped during the 10-20 s offline compile) leaves those files behind; nothing else ever removed them.  At startup the
// cache folder is swept: a temporary goes when its process is gone, or when it is a day old (a reused pid); a live process's
// files are left to it, and nothing that is not named like a fill's temporary is touched.  No Metal here (host test:
// tests/libcache_sweep_test.cpp).
#pragma once

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <signal.h>
#include <string>
#include <unistd.h>

namespace mtl {

// <key>.metallib.<pid>.<metal|air|metallib> -> pid, else -1
inline long libcache_tmp_pid(const std::string& name) {
    const size_t m = name.find(".metallib.");
    if (m == std::string::npos || m == 0) return -1;
    const std::string rest = name.substr(m + 10);
    const size_t dot = rest.find('.');
    if (dot == std::string::npos || dot == 0 || dot > 9) return -1;
    const std::string pid_s = rest.substr(0, dot), ext = rest.substr(dot + 1);
    if (ext != "metal" && ext != "air" && ext != "metallib") return -1;
    if (pid_s.find_first_not_of("0123456789") != std::string::npos) return -1;
    return std::atol(pid_s.c_str());
}

inline bool libcache_pid_alive(long pid) {
    if (pid <= 0) return false;
    if (pid == (long) ::getpid()) return true;
    return ::kill((pid_t) pid, 0) == 0 || errno == EPERM;
}

// removes the fills' temporaries of ended processes (or older than max_age) in `dir`; returns how many
inline int libcache_sweep(const std::string& dir, std::chrono::seconds max_age = std::chrono::hours(24)) {
    int removed = 0;
    std::error_code ec;
    const auto now = std::filesystem::file_time_type::clock::now();
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const long pid = libcache_tmp_pid(it->path().filename().string());
        if (pid < 0) continue;
        std::error_code e2;
        if (!it->is_regular_file(e2)) continue;
        const auto mt = std::filesystem::last_write_time(it->path(), e2);
        const bool old = !e2 && now - mt > max_age;
        if (libcache_pid_alive(pid) && !old) continue;
        if (std::filesystem::remove(it->path(), e2)) ++removed;
    }
    return removed;
}

}  // namespace mtl
