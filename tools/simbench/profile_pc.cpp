// Linux x86-64 only. Relink a separate -no-pie runner for CPU sampling.
#include <cerrno>
#include <cstdlib>
#include <cstdint>
#include <fcntl.h>
#include <signal.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unistd.h>

namespace {
int fd = -1;
void sample(int, siginfo_t*, void* ctx) {
    const int saved = errno;
    const auto pc = static_cast<std::uint64_t>(
        static_cast<ucontext_t*>(ctx)->uc_mcontext.gregs[REG_RIP]);
    const auto bytes = write(fd, &pc, sizeof(pc));
    (void)bytes;
    errno = saved;
}
__attribute__((constructor)) void start() {
    const char* path = std::getenv("SIMBENCH_PC");
    if (!path) return;
    fd = open(path, O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0) _exit(115);
    struct sigaction sa{};
    sa.sa_sigaction = sample;
    sa.sa_flags = SA_RESTART | SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGPROF, &sa, nullptr)) _exit(116);
    struct itimerval tick{{0, 3000}, {0, 3000}};
    if (setitimer(ITIMER_PROF, &tick, nullptr)) _exit(117);
}
} // namespace
