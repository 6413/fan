// The file dialogs (nativefiledialog) in the browser. Opening: the browser's own dialog, the files picked are copied to
// the program's file system. Saving: the program writes a file here as it does on the desktop, and when it is written
// the browser downloads it under its name. Called from a thread of fan.file_dialog, which may wait
#if defined(FAN_WEB_ENGINE)

#include <fan/nativefiledialog/nfd.h>
#include <emscripten.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>

EM_JS_DEPS(fan_web_nfd, "$UTF8ToString,$stringToNewUTF8,$FS");

EM_JS(void, fan_web_js_pick, (void* call, const char* filter, int many), {
  const input = document.createElement('input');
  input.type = 'file';
  input.multiple = !!many;
  // "png,jpg;gif" as the desktop's dialogs take it
  input.accept = UTF8ToString(filter).split(/[,;]/).filter(x => x).map(x => '.' + x).join(',');
  let done = false;
  const finish = paths => {
    if (done) return;
    done = true;
    const p = stringToNewUTF8(paths.join('\n'));
    _fan_web_picked(call, p);
    _free(p);
  };
  input.onchange = () => input.files.length ? Module.fanGiveFiles([...input.files], finish) : finish([]);
  input.oncancel = () => finish([]);
  // a browser opens it only soon after a click or a key
  input.showPicker ? (() => { try { input.showPicker(); } catch { finish([]); } })() : input.click();
});
EM_JS(void, fan_web_js_watch_save, (const char* path), {
  const file = UTF8ToString(path);
  Module.fanSaves ??= new Map();
  if (!Module.fanSaves.size) {
    // the program writes it when it likes (a picture, or something that arrives over the network): it is whole once it
    // has stopped growing
    const look = () => {
      for (const [f, s] of Module.fanSaves) {
        let size = -1;
        try { size = FS.stat(f).size; } catch {}
        if (size >= 0 && size == s.size && ++s.same >= 3) {
          Module.fanSaves.delete(f);
          Module.fanDownload(f);
        }
        else if (size != s.size) {
          s.size = size;
          s.same = 0;
        }
        else if (size < 0 && performance.now() - s.began > 60000) Module.fanSaves.delete(f);
      }
      if (Module.fanSaves.size) setTimeout(look, 250);
    };
    setTimeout(look, 250);
  }
  Module.fanDownload ??= f => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([FS.readFile(f)]));
    a.download = f.split('/').pop();
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  };
  Module.fanSaves.set(file, { size: -1, same: 0, began: performance.now() });
});

namespace {
  struct pick_t {
    std::uint32_t done = 0;
    std::string paths;
  };
  void on_page(void (*f)(void*), void* p) {
    if (emscripten_is_main_runtime_thread()) {
      f(p);
      return;
    }
    emscripten_proxy_sync(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), f, p);
  }

  std::string pick(const char* filter, bool many) {
    struct call_t {
      pick_t* pick;
      const char* filter;
      bool many;
    };
    pick_t picked;
    call_t call {&picked, filter ? filter : "", many};
    on_page([](void* p) {
      auto& c = *(call_t*)p;
      fan_web_js_pick(c.pick, c.filter, c.many);
    }, &call);
    while (!__atomic_load_n(&picked.done, __ATOMIC_ACQUIRE)) {
      emscripten_futex_wait(&picked.done, 0, 1000);
    }
    return picked.paths;
  }
  char* copy(const std::string& s) {
    return ::strdup(s.c_str());
  }
}

extern "C" {
  EMSCRIPTEN_KEEPALIVE void fan_web_picked(void* p, const char* paths) {
    auto& picked = *(pick_t*)p;
    picked.paths = paths;
    __atomic_store_n(&picked.done, 1, __ATOMIC_RELEASE);
    emscripten_futex_wake(&picked.done, 1);
  }

  nfdresult_t NFD_OpenDialog(const nfdchar_t* filter, const nfdchar_t*, nfdchar_t** out) {
    std::string path = pick(filter, false);
    if (path.empty()) {
      return NFD_CANCEL;
    }
    *out = copy(path);
    return NFD_OKAY;
  }
  nfdresult_t NFD_OpenDialogMultiple(const nfdchar_t* filter, const nfdchar_t*, nfdpathset_t* out) {
    std::string paths = pick(filter, true);
    if (paths.empty()) {
      return NFD_CANCEL;
    }
    std::size_t count = 1;
    for (char c : paths) {
      count += c == '\n';
    }
    out->buf = copy(paths);
    out->count = count;
    out->indices = (std::size_t*)std::malloc(count * sizeof(std::size_t));
    std::size_t next = 0;
    out->indices[next++] = 0;
    for (std::size_t i = 0; i < paths.size(); ++i) {
      if (paths[i] == '\n') {
        out->buf[i] = 0;
        out->indices[next++] = i + 1;
      }
    }
    return NFD_OKAY;
  }
  nfdresult_t NFD_SaveDialogNamed(const nfdchar_t* filter, const nfdchar_t*, const nfdchar_t* name, nfdchar_t** out) {
    std::string file = name && *name ? std::filesystem::path(name).filename().string() : std::string("file");
    if (filter && std::filesystem::path(file).extension().empty()) {
      std::string first = filter;
      first = first.substr(0, first.find_first_of(",;"));
      if (!first.empty()) {
        file += "." + first;
      }
    }
    std::error_code ec;
    std::filesystem::create_directories("/tmp/saved", ec);
    std::string path = "/tmp/saved/" + file;
    std::filesystem::remove(path, ec);
    on_page([](void* p) { fan_web_js_watch_save((const char*)p); }, path.data());
    *out = copy(path);
    return NFD_OKAY;
  }
  nfdresult_t NFD_SaveDialog(const nfdchar_t* filter, const nfdchar_t* folder, nfdchar_t** out) {
    return NFD_SaveDialogNamed(filter, folder, nullptr, out);
  }
  // a page can't be given a folder to write in
  nfdresult_t NFD_PickFolder(const nfdchar_t*, nfdchar_t**) { return NFD_CANCEL; }
  const char* NFD_GetError() { return "not in a browser"; }
  std::size_t NFD_PathSet_GetCount(const nfdpathset_t* set) { return set->count; }
  nfdchar_t* NFD_PathSet_GetPath(const nfdpathset_t* set, std::size_t i) { return set->buf + set->indices[i]; }
  void NFD_PathSet_Free(nfdpathset_t* set) {
    std::free(set->buf);
    std::free(set->indices);
  }
}

#endif
