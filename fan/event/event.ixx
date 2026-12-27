module;

#include <coroutine>

#include <fan/utils/utility.h>

export module fan.event;

import std;

import fan.mpl;

import fan.event.types;
export namespace fan::event {

  loop_t loop_new();
  loop_t& get_loop();
  void loop_stop(loop_t loop = fan::event::get_loop());
  int loop_close(loop_t loop = fan::event::get_loop());
  void print_event_handles(loop_t loop = get_loop());

  struct timer_t {
    struct timer_data;
    struct timer_deleter {
      void operator()(timer_data* data) const noexcept;
    };

    timer_t();
    timer_t(std::uint64_t timeout, std::uint64_t repeat = 0);
    ~timer_t() = default;

    timer_t(timer_t&&) = default;
    timer_t& operator=(timer_t&&) = default;
    timer_t(const timer_t&) = delete;
    timer_t& operator=(const timer_t&) = delete;

    error_code_t start(std::uint64_t timeout, std::uint64_t repeat = 0) noexcept;
    error_code_t again() noexcept;
    void set_repeat(std::uint64_t repeat) noexcept;
    error_code_t stop() noexcept;
    bool await_ready() const noexcept;
    void await_suspend(std::coroutine_handle<> h) noexcept;
    void await_resume() noexcept;

    std::unique_ptr<timer_data, timer_deleter> data;
  };
#if defined(FAN_TEST)
  // timer_t in a test goes by the test's clock, libuv's by the real one
  void process_test_timers();
#endif
  struct deferred_resume_t {
    struct queued_resume_t {
      std::shared_ptr<void> keepalive;
      std::coroutine_handle<> h;
    };
    using resume_handle = std::list<queued_resume_t>::iterator;

    static auto& get_queue() {
      static std::list<queued_resume_t> resume_queue;
      return resume_queue;
    }

    template<typename promise_t>
    static resume_handle schedule_resume(std::coroutine_handle<promise_t> h) {
      auto& p = h.promise();
      std::shared_ptr<void> keepalive(p.self_keepalive, p.self_keepalive.get());
      get_queue().emplace_back(queued_resume_t {keepalive, h});
      return std::prev(get_queue().end());
    }

    static void process_resumes();
  };
  template<typename promise_t>
  void schedule_resume(std::coroutine_handle<promise_t> h) {
    deferred_resume_t::schedule_resume(h);
  }

  template <typename derived_t>
  struct condition_awaiter {
    bool await_ready() const {
      return static_cast<const derived_t*>(this)->check_condition();
    }
    void await_resume() {}
  };

  struct idle_task {
    static idle_id_t task_idle(std::function<task_t()> callback);
    static void idle_stop(idle_id_t idle_handle);
  };

  idle_id_t task_idle(std::function<task_t()> callback);
  void idle_stop(idle_id_t idle_handle);
  struct counter_awaitable_t {
    struct state_t {
      std::size_t remaining;
      std::coroutine_handle<> continuation;
    };
    state_t* st;
    bool await_ready() const noexcept;
    void await_suspend(std::coroutine_handle<> h) noexcept;
    void await_resume() const noexcept;
  };
  template <typename... tasks_t>
  fan::event::task_t when_all(tasks_t&&... tasks) {
    counter_awaitable_t::state_t state{ sizeof...(tasks_t), {} };
    // a task that throws still counts as finished, otherwise the caller would wait forever.
    // The first error is passed on once all of them are done
    std::exception_ptr error;
    auto run_task = [&](auto&& t) -> fan::event::task_t {
      try {
        co_await std::forward<decltype(t)>(t);
      }
      catch (...) {
        if (!error) {
          error = std::current_exception();
        }
      }
      if (--state.remaining == 0 && state.continuation) {
        state.continuation.resume();
      }
    };
    (fan::event::task_idle([&]() -> fan::event::task_t {
      co_await run_task(std::forward<tasks_t>(tasks));
    }), ...);
    co_await counter_awaitable_t{ &state };
    if (error) {
      std::rethrow_exception(error);
    }
  }

  template<typename T = void>
  struct signal_awaitable_t {
    void signal(T val = T{}) {
      value = std::move(val);
      ready = true;
      if (waiting_coroutine) waiting_coroutine.resume();
    }
    bool await_ready() const { return ready; }
    void await_suspend(std::coroutine_handle<> h) { waiting_coroutine = h; }
    T await_resume() const { return value; }
    bool ready = false;
    std::coroutine_handle<> waiting_coroutine{};
    T value{};
  };

  template<>
  struct signal_awaitable_t<void> {
    void signal() {
      ready = true;
      if (waiting_coroutine) waiting_coroutine.resume();
    }
    bool await_ready() const { return ready; }
    void await_suspend(std::coroutine_handle<> h) { waiting_coroutine = h; }
    void await_resume() const {}
    bool ready = false;
    std::coroutine_handle<> waiting_coroutine{};
  };
  struct fs_watcher_t {
    void* internal_state = nullptr;
    fs_watcher_t(const std::string& path);
    ~fs_watcher_t();
    std::expected<void, std::string> start(std::function<void(const std::string&, int)> callback);
    void stop();
    std::string get_watch_path();
  };

  std::uint64_t now();

  fan::event::task_t after(std::uint64_t time, auto l) {
    co_await fan::event::timer_t(time);
    if constexpr (fan::is_awaitable_v<decltype(l())>) { co_await l(); } else { l(); }
  }

  fan::event::task_t every(std::uint64_t time, auto l) {
    while (true) {
      if constexpr (fan::is_awaitable_v<decltype(l())>) {
        if (co_await l()) break;
      }
      else {
        if (l()) break;
      }
      co_await event::timer_t(time);
    }
  }
  fan::event::task_t every(std::uint64_t period_ms,
    std::uint64_t duration_ms,
    auto fn) {
    auto start = now();
    while ((now() - start) / 1e6 < duration_ms) {
      if constexpr (fan::is_awaitable_v<decltype(fn())>) {
        if (co_await fn()) break;
      } 
      else {
        if (fn()) break;
      }
      co_await timer_t(period_ms);
    }
  }

  void sleep(unsigned int msec);
  void loop(fan::event::loop_t l = fan::event::get_loop(), bool once = false);
  void run_once(fan::event::loop_t l = fan::event::get_loop());
  std::string strerror(int err);

  void init_dispatcher();
  void close_dispatcher();
  void process_main_queue();
  void post_to_main(std::function<void()> cb);

  template <typename cb_t, typename ...args_t>
  void thread_create(cb_t&& cb, args_t&&... args) {
    auto run = [cb = std::forward<cb_t>(cb), args = std::make_tuple(std::forward<args_t>(args)...)]() mutable {
      std::apply(cb, args);
    };
  #if defined(__EMSCRIPTEN_PTHREADS__)
    std::thread(std::move(run)).detach(); // its libc++ has no jthread
  #elif defined(FAN_WEB)
    // a page built without threads has the one: it runs there, on the loop's next pass
    auto shared = std::make_shared<decltype(run)>(std::move(run));
    post_to_main([shared] { (*shared)(); });
  #else
    std::jthread(std::move(run)).detach();
  #endif
  }

  template <typename func_t>
  fan::event::waitv_t<std::invoke_result_t<func_t&>> run_on_thread(func_t f) {
    using ret_t = std::invoke_result_t<func_t&>;

    // shared with the thread: the coroutine can be destroyed while f is still running
    auto sig = std::make_shared<fan::event::signal_awaitable_t<ret_t>>();
    // signal runs on the main thread like this coroutine does, so clearing the handle here is enough
    // to keep a late result from resuming a destroyed coroutine
    struct forget_waiter_t {
      std::shared_ptr<fan::event::signal_awaitable_t<ret_t>> sig;
      ~forget_waiter_t() {
        sig->waiting_coroutine = nullptr;
      }
    } forget_waiter {sig};
    fan::event::thread_create([sig, f = std::move(f)]() mutable {
      ret_t result = f();

      fan::event::post_to_main([sig, result = std::move(result)]() mutable {
        sig->signal(std::move(result));
      });
    });
    co_return co_await *sig;
  }

  struct poll_awaitable_t {
    poll_awaitable_t(loop_t loop, int fd, int events);
    ~poll_awaitable_t();
    bool await_ready() const noexcept;
    void await_suspend(std::coroutine_handle<> h) noexcept;
    int await_resume() noexcept;

    void* poll_handle = nullptr;
    std::coroutine_handle<> co_handle = nullptr;
    bool ready = false;
    int events_received = 0;
  };

  poll_awaitable_t poll_task(loop_t loop, int fd, int events);
  struct uv_fs_open_awaitable {
    alignas(8) std::uint8_t data[512];
    uv_fs_open_awaitable(const std::string& path, int flags, int mode);
    ~uv_fs_open_awaitable();
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<> h) noexcept;
    int result() const noexcept;
    void await_resume() noexcept {}
  };

  struct uv_fs_read_awaitable {
    alignas(8) std::uint8_t data[512];
    uv_fs_read_awaitable(int file, char* buffer, std::size_t size, std::int64_t offset);
    ~uv_fs_read_awaitable();
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<> h) noexcept;
    std::intptr_t result() const noexcept;
    void await_resume() noexcept {}
  };
  struct uv_fs_write_awaitable {
    alignas(8) std::uint8_t data[512];
    uv_fs_write_awaitable(int fd, const char* buffer, std::size_t length, std::int64_t offset);
    ~uv_fs_write_awaitable();
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<> h) noexcept;
    std::intptr_t result() const noexcept;
    void await_resume() noexcept {}
  };

  struct uv_fs_close_awaitable {
    alignas(8) std::uint8_t data[512];
    uv_fs_close_awaitable(int file);
    ~uv_fs_close_awaitable();
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<> h) noexcept;
    void await_resume() noexcept {}
  };

  struct uv_fs_size_awaitable {
    alignas(8) std::uint8_t data[512];
    uv_fs_size_awaitable(int file);
    uv_fs_size_awaitable(const std::string& path);
    ~uv_fs_size_awaitable();
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<> h) noexcept;
    std::int64_t result() const noexcept;
    void await_resume() noexcept {}
  };

  auto& get_awaitable_queue() {
    static std::list<fan::event::task_t> queue;
    return queue;
  }

  void add_awaitable(fan::event::task_t&& task) {
    get_awaitable_queue().push_back(std::move(task));
  }

  void process() {
  #if defined(FAN_TEST)
    process_test_timers();
  #endif
    process_main_queue();
    auto& queue = get_awaitable_queue();
    for (auto it = queue.begin(); it != queue.end();) {
      if (it->done()) it = queue.erase(it);
      else ++it;
    }
    fan::event::deferred_resume_t::process_resumes();
  }
}

export namespace fan {
  using co_sleep = event::timer_t;
  template<typename func_t, FAN_UNIQUE_CALL>
  auto do_once(func_t&& f) requires (!fan::is_awaitable_v<decltype(f())>) { 
    static bool once = true;
    if (!once) return;
    once = false;
    return f(); 
  }

  template<typename func_t, FAN_UNIQUE_CALL>
  fan::event::task_t do_once(func_t&& f) requires (fan::is_awaitable_v<decltype(f())>) { 
    static bool once = true;
    if (!once) co_return;
    once = false;
    co_return co_await f(); 
  }
}

export namespace fan::io::file {
  fan::event::runv_t<int> async_open(const std::string& path, int flags = fan::fs_in, int mode = fan::perm_0644);
  fan::event::runv_t<std::intptr_t> async_read(int file, char* buffer, std::size_t buffer_size, std::int64_t offset);
  fan::event::runv_t<std::intptr_t> async_write(int fd, const char* buffer, std::size_t length, std::int64_t offset);
  fan::event::task_t async_close(int file);
  fan::event::runv_t<std::intptr_t> async_size(int file);
  fan::event::runv_t<std::intptr_t> async_size(const std::string& path);
  fan::event::runv_t<std::intptr_t> async_read(int file, std::string* buffer, std::int64_t offset, std::size_t buffer_size = 4096);
  template <typename lambda_t>
  fan::event::task_t async_read_cb(const std::string& path, lambda_t&& lambda, int buffer_size = 64) {
    int fd = co_await fan::io::file::async_open(path);
    int offset = 0;
    std::string buffer;
    buffer.resize(buffer_size);
    while (true) {
      std::intptr_t result = co_await fan::io::file::async_read(fd, buffer.data(), buffer.size(), offset);
      if (result <= 0) break;
      std::string chunk(buffer.data(), result);
      if constexpr (fan::is_awaitable_v<decltype(lambda(chunk))>) {
        co_await lambda(chunk);
      } else {
        lambda(chunk);
      }
      offset += result;
    }
    co_await fan::io::file::async_close(fd);
  }

  fan::event::runv_t<std::string> async_read(const std::string& path, int buffer_size = 4096);
  fan::event::task_t async_write(const std::string& path, const std::string& data);

  struct async_read_t {
    std::string path;
    int fd = -1;
    std::intptr_t offset = 0;
    std::intptr_t size = 0;

    fan::event::run_t open(const std::string& file_path);
    fan::event::run_t close();
    fan::event::runv_t<std::string> read();
  };
  struct async_write_t {
    std::string path;
    int fd = -1;
    std::intptr_t offset = 0;

    fan::event::run_t open(const std::string& file_path);
    fan::event::run_t close() const;
    fan::event::runv_t<std::intptr_t> write(const std::string& data, std::size_t buffer_size = 4096);
  };
}

export namespace fan::io {
  struct async_directory_iterator_t {
    void* internal_state = nullptr;
    std::function<fan::event::task_t(const std::string&, bool)> callback;
    bool sort_alphabetically = false;
    bool operation_in_progress = false;

    async_directory_iterator_t();
    ~async_directory_iterator_t();
    void stop();

    std::size_t get_current_index() const;
    std::size_t get_entries_size() const;
    bool is_finished() const;
  };

  void async_directory_iterate(async_directory_iterator_t* state, const std::string& path);
}