// fan.network's http client in the browser, over fetch. The browser follows its own rules there: another site answers
// only if it allows it (CORS), certificates are always checked and the user agent is the browser's
module;

#if defined(FAN_NETWORK) && defined(FAN_WEB)
  #include <coroutine>
  #include <cstdint>
  #include <cstdlib>
  #include <uv.h>
  #undef min
  #undef max
  #include <emscripten.h>
  #if defined(__EMSCRIPTEN_PTHREADS__)
    #include <emscripten/proxying.h>
    #include <emscripten/threading.h>
  #endif

EM_JS_DEPS(fan_web_http, "$UTF8ToString,$stringToNewUTF8");
EM_JS(void, fan_web_js_fetch, (void* call, const char* method, const char* url, const char* headers, const char* body, int size,
  int redirects, int timeout_ms), {
  const list = UTF8ToString(headers).split('\n');
  const options = { method: UTF8ToString(method), headers: {}, redirect: redirects ? 'follow' : 'manual', credentials: 'omit' };
  for (let i = 0; i + 1 < list.length; i += 2) options.headers[list[i]] = list[i + 1];
  if (size) options.body = HEAPU8.slice(body, body + size); // a copy: fetch takes no shared memory
  if (timeout_ms > 0) options.signal = AbortSignal.timeout(timeout_ms);
  const done = (status, bytes, error) => {
    const data = _malloc(bytes.length + 1);
    HEAPU8.set(bytes, data);
    const e = stringToNewUTF8(error);
    _fan_web_fetched(call, status, data, bytes.length, e);
    _free(e);
    _free(data);
  };
  const none = new Uint8Array(0);
  fetch(UTF8ToString(url), options)
    .then(async r => done(r.status, new Uint8Array(await r.arrayBuffer()), ""))
    .catch(e => done(0, none, e.name == 'TimeoutError' ? 'timed out' : String(e.message || e) || 'failed'));
});
#endif

module fan.network;

import std;

#if defined(FAN_NETWORK) && defined(FAN_WEB)

namespace {
  // from the page to the loop of the thread that asked
  struct fetch_t {
    uv_async_t arrived {};
    std::shared_ptr<fan::network::http::async_request_t> request;
    std::string headers;
    int status = 0;
    std::string data, error;

    void begin() {
      auto& r = *request;
      fan_web_js_fetch(this, r.method.c_str(), r.url.c_str(), headers.c_str(), r.body.data(), (int)r.body.size(),
        r.config.follow_redirects, (int)(r.config.timeout_seconds * 1000));
    }
  };
}

extern "C" EMSCRIPTEN_KEEPALIVE void fan_web_fetched(void* p, int status, const char* data, int size, const char* error) {
  auto& f = *(fetch_t*)p;
  f.status = status;
  f.data.assign(data, size);
  f.error = error;
  uv_async_send(&f.arrived);
}

namespace fan::network::http {
  async_request_t::async_request_t(const std::string& u, const config_t& cfg) : url(u), config(cfg) {}
  async_request_t::~async_request_t() {}

  void async_request_t::await_suspend(std::coroutine_handle<> h) {
    awaiting = h;
    auto* f = new fetch_t;
    f->request = shared_from_this();
    for (const auto& [name, value] : headers_map) {
      f->headers += name + "\n" + value + "\n";
    }
    uv_async_init((uv_loop_t*)fan::event::get_loop(), &f->arrived, [](uv_async_t* a) {
      auto* f = (fetch_t*)a->data;
      auto request = std::move(f->request);
      request->response.status_code = f->status;
      request->response.body = std::move(f->data);
      request->error_message = std::move(f->error);
      request->completed = true;
      uv_close((uv_handle_t*)a, [](uv_handle_t* h) { delete (fetch_t*)h->data; });
      if (auto h = std::exchange(request->awaiting, {})) {
        h.resume();
      }
    });
    f->arrived.data = f;
  #if defined(__EMSCRIPTEN_PTHREADS__)
    if (!emscripten_is_main_runtime_thread()) {
      emscripten_proxy_async(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(),
        [](void* p) { ((fetch_t*)p)->begin(); }, f);
      return;
    }
  #endif
    f->begin();
  }

  std::expected<response_t, std::string> async_request_t::await_resume() {
    if (!error_message.empty()) {
      return std::unexpected(error_message);
    }
    return std::move(response);
  }

  static std::shared_ptr<async_request_t> request(std::string method, const std::string& url, const std::string& body,
    const std::unordered_map<std::string, std::string>& headers, const config_t& cfg) {
    auto r = std::make_shared<async_request_t>(url, cfg);
    r->method = std::move(method);
    r->body = body;
    r->headers_map = headers;
    return r;
  }
  static const std::unordered_map<std::string, std::string> json_headers {{"Content-Type", "application/json"}};

  using result_t = fan::event::runv_t<std::expected<response_t, std::string>>;

  result_t get(const std::string& url, const config_t& cfg) {
    co_return co_await *request("GET", url, {}, {}, cfg);
  }
  result_t post(const std::string& url, const std::string& body, const std::unordered_map<std::string, std::string>& headers,
    const config_t& cfg) {
    co_return co_await *request("POST", url, body, headers, cfg);
  }
  result_t client_t::get(const std::string& path) {
    co_return co_await *request("GET", base_url + path, {}, {}, config);
  }
  result_t client_t::post(const std::string& path, const fan::json& body) {
    co_return co_await *request("POST", base_url + path, body.dump(), json_headers, config);
  }
  result_t client_t::post(const std::string& path, const std::string& body, const std::unordered_map<std::string, std::string>& headers) {
    co_return co_await *request("POST", base_url + path, body, headers, config);
  }
  result_t client_t::put(const std::string& path, const fan::json& body) {
    co_return co_await *request("PUT", base_url + path, body.dump(), json_headers, config);
  }
  result_t client_t::delete_(const std::string& path) {
    co_return co_await *request("DELETE", base_url + path, {}, {}, config);
  }
}

#endif
