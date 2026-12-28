#pragma once

// Tests of a program made with fan. Build with FAN_TEST (xmake: --FAN_TEST=y, compile_main.sh: --test,
// Visual Studio: import fan/test/fan_test.props), then:
//   game.exe --test             every test, each in its own hidden process. The exit code is 0 when all passed
//   game.exe --test fuel        the tests with "fuel" in their name, add --show to watch
//   game.exe --test-list
//   game.exe --play "hold d 60; press e; click Purchase; shot fuel"     no test, just tries something
// Pictures land in fan_tests/. Without FAN_TEST the tests are still checked by the compiler and make no code.
//
//   #include <fan/test/test.h>      // after import fan;
//   FAN_TEST_CASE("fuel station opens") {
//     co_await t.hold(fan::key_d, 60);          // frames, 60 are a second of the game
//     co_await t.press(fan::key_e);
//     t.check(shop_is_open());
//     co_await t.screenshot("fuel");
//   }
// A test needs at least one co_await.

#define FAN_TEST_JOIN2(a, b) a##b
#define FAN_TEST_JOIN(a, b) FAN_TEST_JOIN2(a, b)

#if defined(FAN_TEST)
  #define FAN_TEST_CASE_N(fn, name) \
    static fan::event::task_t fn(fan::test::context_t& t); \
    static const bool FAN_TEST_JOIN(fn, _added) = fan::test::add(name, fn); \
    static fan::event::task_t fn(fan::test::context_t& t)
#else
  #define FAN_TEST_CASE_N(fn, name) \
    template <typename fan_test_context_t> \
    [[maybe_unused]] static fan::event::task_t fn(fan_test_context_t& t)
#endif

#define FAN_TEST_CASE(name) FAN_TEST_CASE_N(FAN_TEST_JOIN(fan_test_case_, __COUNTER__), name)
