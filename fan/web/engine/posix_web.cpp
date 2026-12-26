// What a program expects of the system and emscripten does another way
#if defined(FAN_WEB_ENGINE)

#include <cerrno>
#include <cstddef>
#include <fcntl.h>
#include <sys/types.h>
#include <emscripten.h>
#include <emscripten/threading.h>

// fan::program_on_server and open_program_again (fan.utility). From a thread, which may wait for the answer
EM_JS_DEPS(fan_web_posix, "$stringToNewUTF8");
EM_JS(char*, fan_web_js_program_on_server, (), {
  try {
    const ask = new XMLHttpRequest();
    ask.open('HEAD', new URL('index.wasm', location.href).href, false);
    ask.send();
    return ask.status == 200 ? stringToNewUTF8(ask.getResponseHeader('ETag') || ask.getResponseHeader('Last-Modified') || "") : 0;
  } catch { return 0; }
});
extern "C" char* fan_web_program_on_server() { return fan_web_js_program_on_server(); }
EM_JS(char*, fan_web_js_program_host, (), { return stringToNewUTF8(location.hostname); });
extern "C" char* fan_web_program_host() { return fan_web_js_program_host(); }
extern "C" void fan_web_open_again() { MAIN_THREAD_ASYNC_EM_ASM({ location.reload(); }); }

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
