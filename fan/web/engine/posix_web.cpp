// What a program expects of the system and emscripten does another way
#if defined(FAN_WEB_ENGINE)

#include <cerrno>
#include <cstddef>
#include <fcntl.h>
#include <sys/types.h>
#include <emscripten/threading.h>

// emscripten's read of an empty pipe never waits, it says "try again" also to who didn't ask for that: a thread that
// reads a pipe until it ends took it for the end. Linked in place of read (-Wl,--wrap=read)
extern "C" {
  ssize_t __real_read(int fd, void* to, size_t size);
  ssize_t __wrap_read(int fd, void* to, size_t size) {
    for (;;) {
      ssize_t got = __real_read(fd, to, size);
      if (got >= 0 || errno != EAGAIN || emscripten_is_main_runtime_thread() || (fcntl(fd, F_GETFL) & O_NONBLOCK)) {
        return got;
      }
      emscripten_thread_sleep(100);
    }
  }
}

#endif
