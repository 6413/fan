// GLFW for a program whose main and drawing threads are threads of their own (web/build.py --engine). Emscripten's own
// GLFW only works on the page's thread. Here the page's thread puts what the user does in a queue, glfwPollEvents calls
// the callbacks from it on the thread that draws, as on the desktop. The window is the canvas, in the screen's pixels
#if defined(FAN_WEB_ENGINE)

#include <emscripten.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>
#include <GLFW/glfw3.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

EM_JS_DEPS(fan_web_glfw, "$UTF8ToString,$stringToNewUTF8,$FS");

namespace {
  enum event_e : int { e_key, e_text, e_button, e_mouse, e_scroll, e_focus, e_size, e_drop, e_enter, e_hidden, e_lock_lost };
}

EM_JS(void, fan_web_js_input_open, (), {
  const canvas = Module.canvas;
  const send = _fan_web_input;
  const scale = () => window.devicePixelRatio || 1;
  // sizes and places are in the page's own units, as the browser's: what is drawn follows the screen's scale and the
  // browser's zoom. The canvas has the screen's real pixels (glfwGetFramebufferSize)
  let touched = false; // by a finger, ever
  const resize = () => {
    // a phone's keyboard lies over the page: what it leaves is the window, or a chat's text field would be under it
    const seen = window.visualViewport, over = touched && seen && Math.abs(seen.scale - 1) < 0.01;
    const w = Math.max(1, Math.round(innerWidth)), h = Math.max(1, Math.round(over ? seen.height : innerHeight));
    canvas.style.width = '100vw';
    canvas.style.height = touched ? h + 'px' : '100vh';
    send(6, w, h, scale(), 0);
  };
  // Gamepads have no events, only what they are at the moment. Asked for while there is one. The browser tells of it
  // once, with its first button: that may have been before this ran, so it is looked for each half a second too.
  // The standard mapping: 0 to 3 A B X Y, 4 to 7 shoulders and triggers, 8 9 back and start,
  // 10 11 sticks, 12 to 15 up down left right, 16 guide
  let pads = 0, known = '';
  const pad = () => {
    const all = [...navigator.getGamepads()].filter(p => p && p.connected);
    const p = all.find(p => p.mapping == 'standard') ?? all[0];
    if (!p) {
      clearInterval(pads);
      pads = 0;
      known = '';
      console.log('gamepad: gone');
      return _fan_web_gamepad(0, 0, 0, 0, 0, 0, 0, 0);
    }
    if (known != p.id) console.log('gamepad: ' + (known = p.id) + ', mapping ' + (p.mapping || 'unknown'));
    let held = 0;
    p.buttons.forEach((b, i) => { if (b.pressed && i < 17) held |= 1 << i; });
    const at = i => p.axes[i] ?? 0, value = i => p.buttons[i]?.value ?? 0;
    _fan_web_gamepad(1, held, value(6), value(7), at(0), at(1), at(2), at(3));
  };
  const look = () => { if (!pads && [...navigator.getGamepads()].some(p => p && p.connected)) pads = setInterval(pad, 4); };
  addEventListener('gamepadconnected', look);
  setInterval(look, 500);
  addEventListener('resize', resize);
  window.visualViewport?.addEventListener('resize', resize);
  resize();

  // a text field out of sight takes the typing: dead keys, input methods and pasting work as in any other page
  const field = document.createElement('textarea');
  field.setAttribute('autocomplete', 'off');
  field.setAttribute('autocapitalize', 'off');
  field.setAttribute('autocorrect', 'off');
  field.setAttribute('spellcheck', 'false');
  field.setAttribute('aria-label', 'text');
  field.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;opacity:0;border:0;padding:0;resize:none;pointer-events:none';
  document.body.appendChild(field);
  Module.fanField = field;
  const focus = () => field.focus({ preventScroll: true });
  focus();
  let composing = false;
  const text = t => {
    for (const c of t) {
      const code = c.codePointAt(0);
      if (code >= 32 && code != 127) send(1, code, 0, 0, 0);
    }
  };
  // A keyboard on the screen sends no keys for Backspace and Enter, only what they do to the field. It has to have
  // something to delete: a mark, which goes with the Backspace
  const mark = '\u200b';
  const empty = () => {
    field.value = touched ? mark : '';
    if (touched) field.setSelectionRange(1, 1);
  };
  const press = key => { send(0, key, 1, 0, 0); send(0, key, 0, 0, 0); };
  const typed_in = s => {
    s.split('\n').forEach((line, i) => {
      if (i) press(257);
      text(line.split(mark).join(''));
    });
  };
  field.addEventListener('compositionstart', () => composing = true);
  field.addEventListener('compositionend', e => { composing = false; typed_in(e.data || ''); empty(); });
  field.addEventListener('input', () => {
    if (!composing) {
      if (touched && !field.value) press(259);
      typed_in(field.value);
      empty();
    }
  });

  const keys = {
    Space: 32, Quote: 39, Comma: 44, Minus: 45, Period: 46, Slash: 47, Semicolon: 59, Equal: 61, BracketLeft: 91, Backslash: 92,
    BracketRight: 93, Backquote: 96, IntlBackslash: 161, IntlRo: 162, Escape: 256, Enter: 257, Tab: 258, Backspace: 259, Insert: 260,
    Delete: 261, ArrowRight: 262, ArrowLeft: 263, ArrowDown: 264, ArrowUp: 265, PageUp: 266, PageDown: 267, Home: 268, End: 269,
    CapsLock: 280, ScrollLock: 281, NumLock: 282, PrintScreen: 283, Pause: 284, NumpadDecimal: 330, NumpadDivide: 331,
    NumpadMultiply: 332, NumpadSubtract: 333, NumpadAdd: 334, NumpadEnter: 335, NumpadEqual: 336, ShiftLeft: 340, ControlLeft: 341,
    AltLeft: 342, MetaLeft: 343, ShiftRight: 344, ControlRight: 345, AltRight: 346, MetaRight: 347, ContextMenu: 348
  };
  const key_of = code => {
    if (/^Key[A-Z]$/.test(code)) return code.charCodeAt(3);
    if (/^Digit[0-9]$/.test(code)) return 48 + +code[5];
    if (/^Numpad[0-9]$/.test(code)) return 320 + +code[6];
    if (/^F[0-9]+$/.test(code)) return 289 + +code.slice(1);
    return keys[code] ?? -1;
  };
  const mods = e => (e.shiftKey ? 1 : 0) | (e.ctrlKey ? 2 : 0) | (e.altKey ? 4 : 0) | (e.metaKey ? 8 : 0);
  const down = new Set();
  let paste_waits = null;
  const release_paste = () => {
    if (paste_waits) {
      const p = paste_waits;
      paste_waits = null;
      clearTimeout(p.timer);
      send(0, p.key, 1, p.mods, 0);
    }
  };
  addEventListener('keydown', e => {
    if (e.isComposing || e.keyCode == 229) return;
    const key = key_of(e.code);
    if (key < 0) return;
    // a program that holds the mouse (a game) gets every key at once, the page and the browser none it lets go of
    if (Module.fanLock) {
      e.preventDefault();
      Module.fanLock.touched();
      send(0, key, down.has(key) ? 2 : 1, mods(e), 0);
      down.add(key);
      return;
    }
    const command = (e.ctrlKey || e.metaKey) && !e.getModifierState('AltGraph') && !e.altKey;
    // the clipboard comes with the browser's paste event, just after this one: the key waits for it
    if ((command && key == 86) || (e.shiftKey && key == 260)) {
      down.add(key);
      paste_waits = { key, mods: mods(e), timer: setTimeout(release_paste, 200) };
      return;
    }
    // the browser's own zoom, by what the keys say: a Finnish + is where a US - is
    if (command && ['+', '-', '=', '_', '0'].includes(e.key)) return;
    // what a page does with keys on its own (find, print, save, scroll) isn't for a program. The browser's own few stay
    const typed = e.key.length == 1 || e.key == 'Dead' || e.key == 'Process';
    if (!typed || (command && !(e.shiftKey && (e.key == 'I' || e.key == 'J')) && !(key == 82 || key == 84 || key == 87 || key == 78))) {
      if (key != 301 && !(key == 294)) e.preventDefault();
    }
    send(0, key, down.has(key) ? 2 : 1, mods(e), 0);
    down.add(key);
  });
  addEventListener('keyup', e => {
    const key = key_of(e.code);
    if (key < 0) return;
    release_paste();
    down.delete(key);
    send(0, key, 0, mods(e), 0);
  });
  addEventListener('paste', async e => {
    e.preventDefault();
    const data = e.clipboardData;
    const s = data.getData('text/plain');
    const p = stringToNewUTF8(s);
    _fan_web_clipboard(p);
    _free(p);
    const image = [...data.files].find(f => f.type.startsWith('image/'));
    const png = async f => {
      if (f.type == 'image/png') return f;
      const b = await createImageBitmap(f), k = new OffscreenCanvas(b.width, b.height);
      k.getContext('2d').drawImage(b, 0, 0);
      return k.convertToBlob();
    };
    const bytes = !s && image ? new Uint8Array(await (await png(image)).arrayBuffer()) : null;
    const at = bytes ? _malloc(bytes.length) : 0;
    if (at) new Uint8Array(wasmMemory.buffer, at, bytes.length).set(bytes);
    _fan_web_clipboard_image(at, bytes ? bytes.length : 0);
    release_paste();
  });
  const leave = () => {
    for (const key of down) send(0, key, 0, 0, 0);
    down.clear();
    // a program that holds the mouse in full screen keeps it: a question of the browser or another window takes the focus
    // only for a while. On the way to full screen it can go for a moment too
    const lock = Module.fanLock;
    if (lock && (document.fullscreenElement || performance.now() < lock.settles)) {
      setTimeout(() => { if (!document.hasFocus() && !document.fullscreenElement) send(5, 0, 0, 0, 0); }, 500);
      return;
    }
    send(5, 0, 0, 0, 0);
  };
  addEventListener('blur', leave);
  // Esc or another tab takes the mouse back without asking the program
  document.addEventListener('pointerlockchange', () => {
    const lock = Module.fanLock;
    if (document.pointerLockElement) lock?.got();
    else if (lock) lock.lost();
    else send(10, 0, 0, 0, 0);
  });
  document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement) Module.fanLock?.lost(); });
  addEventListener('focus', () => { if (!touched) focus(); send(5, 1, 0, 0, 0); });
  send(5, document.hasFocus() ? 1 : 0, 0, 0, 0);
  const hidden = () => send(9, document.hidden ? 1 : 0, 0, 0, 0);
  document.addEventListener('visibilitychange', hidden);
  hidden();

  const place = e => {
    const r = canvas.getBoundingClientRect();
    send(3, e.clientX - r.left, e.clientY - r.top, e.movementX, e.movementY);
  };
  const button = b => b == 1 ? 2 : b == 2 ? 1 : b;
  // Fingers. A tap is a click, a swipe up or down turns the wheel, one to the side drags (a slider, a window's edge),
  // held still it is the right button. The keyboard comes only for a text field, not at each tap
  canvas.style.touchAction = 'none';
  let finger = null;
  const keyboard = () => {
    if (_fan_web_typing_used()) {
      if (document.activeElement != field) empty();
      focus();
    }
    else if (document.activeElement == field) field.blur();
  };
  const click = b => { send(2, b, 1, 0, 0); send(2, b, 0, 0, 0); };
  const finger_down = e => {
    if (!touched) { touched = Module.fanTouched = true; field.blur(); resize(); }
    if (finger) return; // a second one
    place(e);
    finger = { id: e.pointerId, x: e.clientX, y: e.clientY, last: e.clientY, does: '' };
    finger.timer = setTimeout(() => { if (finger && !finger.does) { finger.does = 'held'; click(1); } }, 500);
  };
  const finger_move = e => {
    if (!finger || e.pointerId != finger.id) return;
    if (!finger.does) {
      const dx = Math.abs(e.clientX - finger.x), dy = Math.abs(e.clientY - finger.y);
      if (Math.max(dx, dy) < 8) return;
      clearTimeout(finger.timer);
      finger.does = dy > dx ? 'scroll' : 'drag';
      if (finger.does == 'drag') send(2, 0, 1, 0, 0); // where the finger went down
    }
    if (finger.does == 'scroll') send(4, 0, (e.clientY - finger.last) / 60, 0, 0);
    if (finger.does == 'drag') place(e);
    finger.last = e.clientY;
  };
  const finger_up = (e, cancelled) => {
    if (!finger || e.pointerId != finger.id) return;
    clearTimeout(finger.timer);
    if (finger.does == 'drag') send(2, 0, 0, 0, 0);
    const tap = !finger.does && !cancelled;
    finger = null;
    if (!tap) return;
    // the program knows a moment later whether a text field was hit. Safari opens the keyboard only from the tap itself:
    // there it comes with the second one
    if (_fan_web_typing_used()) keyboard();
    click(0);
    setTimeout(keyboard, 150);
  };
  canvas.addEventListener('pointermove', e => e.pointerType == 'touch' ? finger_move(e) : place(e));
  canvas.addEventListener('pointerdown', e => {
    e.preventDefault();
    if (e.pointerType == 'touch') {
      try { canvas.setPointerCapture(e.pointerId); } catch {}
      return finger_down(e);
    }
    focus();
    // the click that takes the mouse is not one for the program
    if (Module.fanLock?.touched()) return;
    try { canvas.setPointerCapture(e.pointerId); } catch {}
    place(e);
    send(2, button(e.button), 1, mods(e), 0);
  });
  // further buttons of a mouse come as moves, only the first and the last as pointerdown and pointerup
  let buttons = 0;
  const bits = [1, 4, 2, 8, 16];
  const changed = e => {
    for (let i = 0; i < 5; ++i) {
      if ((buttons ^ e.buttons) & bits[i] && i != e.button) send(2, button(i), e.buttons & bits[i] ? 1 : 0, mods(e), 0);
    }
    buttons = e.buttons;
  };
  canvas.addEventListener('pointerdown', e => buttons = e.buttons);
  canvas.addEventListener('pointermove', e => { if (e.pointerType == 'mouse' && e.buttons != buttons) {
    const was = buttons;
    buttons = e.buttons;
    for (let i = 0; i < 5; ++i) if ((was ^ buttons) & bits[i]) send(2, button(i), buttons & bits[i] ? 1 : 0, mods(e), 0);
  } });
  canvas.addEventListener('pointerup', e => { if (e.pointerType == 'touch') return finger_up(e, false); place(e); changed(e); send(2, button(e.button), 0, mods(e), 0); });
  canvas.addEventListener('pointercancel', e => { if (e.pointerType == 'touch') return finger_up(e, true); buttons = 0; send(2, 0, 0, 0, 0); });
  canvas.addEventListener('pointerenter', () => send(8, 1, 0, 0, 0));
  // a finger lifted leaves too: its tap has to find the pointer still there
  canvas.addEventListener('pointerleave', e => { if (e.pointerType != 'touch') send(8, 0, 0, 0, 0); });
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  addEventListener('mouseup', e => { if (e.button >= 3) e.preventDefault(); });
  canvas.addEventListener('wheel', e => {
    if (e.ctrlKey && !_fan_web_ctrl_wheel_used()) return; // the browser's zoom
    e.preventDefault();
    const unit = e.deltaMode == 1 ? 1 / 3 : e.deltaMode == 2 ? 1 : 1 / 100;
    send(4, -e.deltaX * unit, -e.deltaY * unit, 0, 0);
  }, { passive: false });

  addEventListener('dragover', e => e.preventDefault());
  addEventListener('drop', async e => {
    e.preventDefault();
    const files = [...e.dataTransfer.files];
    if (files.length) Module.fanGiveFiles(files, paths => {
      const p = stringToNewUTF8(paths.join('\n'));
      _fan_web_dropped(p);
      _free(p);
    });
  });
  // files the user picked or dropped, into the program's own file system. web/saved.js keeps those its settings name
  Module.fanGiveFiles = async (files, done) => {
    const paths = [];
    const folder = '/data/picked/' + Date.now();
    FS.mkdirTree(folder);
    for (const f of files) {
      const path = folder + '/' + f.name.split('/').join('_');
      try {
        FS.writeFile(path, new Uint8Array(await f.arrayBuffer()));
        paths.push(path);
      } catch (error) {
        console.error('could not read ' + f.name, error);
      }
    }
    done(paths);
  };
});
EM_JS(void, fan_web_js_cursor, (const char* name), { Module.canvas.style.cursor = UTF8ToString(name); });
EM_JS(void, fan_web_js_title, (const char* title), { document.title = UTF8ToString(title); });
EM_JS(void, fan_web_js_lock, (int on, int raw), {
  // in full screen the keys the browser keeps to itself come too (Esc, Ctrl+W, the Windows key), where it can do that
  const keyboard = navigator.keyboard;
  const hint = text => {
    let h = document.getElementById('fan_lock_hint');
    if (!text) return h?.remove();
    if (!h) {
      h = document.createElement('div');
      h.id = 'fan_lock_hint';
      h.style.cssText = 'position:fixed;left:50%;top:12%;transform:translateX(-50%);padding:12px 20px;border-radius:8px;background:#000c;color:#fff;font:16px sans-serif;pointer-events:none;z-index:9';
      document.body.appendChild(h);
    }
    h.textContent = text;
  };
  if (!on) {
    Module.fanLock = null;
    hint('');
    keyboard?.unlock?.();
    if (document.pointerLockElement) document.exitPointerLock();
    return;
  }
  // Full screen, which often comes with it, uses up the click a browser wants for the lock, and can take the lock away.
  // So it is asked for again until that has settled, and then with the next click or key. Only out of full screen the
  // program hears that the mouse is gone
  const lock = { settles: performance.now() + 1500, waits: false };
  Module.fanLock = lock;
  let timer = 0, clicked = false;
  const end = () => {
    Module.fanLock = null;
    hint('');
    _fan_web_input(10, 0, 0, 0, 0);
    if (!document.hasFocus()) _fan_web_input(5, 0, 0, 0, 0);
  };
  const ask = async options => {
    if (!Module.canvas.requestPointerLock) throw new Error('this browser has no mouse lock');
    await Module.canvas.requestPointerLock(options);
  };
  const take = async () => {
    try {
      if (raw) {
        await ask({ unadjustedMovement: true }).catch(error => {
          if (error.name == 'NotSupportedError') raw = 0;
          return ask();
        });
      }
      else await ask();
      // let go of meanwhile
      if (!Module.fanLock && document.pointerLockElement) document.exitPointerLock();
    } catch (error) {
      if (Module.fanLock != lock || document.pointerLockElement) return;
      console.warn('no mouse lock: ' + error.name + ': ' + error.message);
      if (lock.waits && clicked) hint('The browser did not lock the mouse (' + error.name + ': ' + error.message + '). Click to try again');
      else lock.lost();
    }
  };
  lock.got = () => {
    clearTimeout(timer);
    lock.waits = clicked = false;
    hint('');
  };
  lock.lost = () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (Module.fanLock != lock || document.pointerLockElement) return;
      if (performance.now() < lock.settles) take();
      else if (!document.fullscreenElement) end();
      else {
        lock.waits = true;
        clicked = false;
        hint('Click to lock the mouse');
      }
    }, 200);
  };
  // a click or a key: from inside its event the browser allows it
  lock.touched = () => {
    if (!lock.waits || document.pointerLockElement) return false;
    clicked = true;
    take();
    return true;
  };
  take();
  keyboard?.lock?.()?.catch(() => {});
});
EM_JS(void, fan_web_js_fullscreen, (int on), {
  if (on && !document.fullscreenElement) document.documentElement.requestFullscreen?.()?.catch(() => {});
  if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => {});
});
// the browser lets go of it when the page is hidden: asked for again once it shows
EM_JS(void, fan_web_js_awake, (int on), {
  const m = Module.fanAwake || (Module.fanAwake = {});
  m.on = on;
  const take = async () => {
    if (!m.on || m.lock || m.asks || document.hidden || !navigator.wakeLock) return;
    m.asks = true;
    try {
      const lock = await navigator.wakeLock.request('screen');
      m.lock = lock;
      lock.addEventListener('release', () => { if (m.lock == lock) m.lock = null; });
      if (!m.on) lock.release();
    } catch (e) { console.log('the screen may go dark: ' + e.message); }
    m.asks = false;
  };
  if (!m.listens) {
    m.listens = true;
    document.addEventListener('visibilitychange', take);
  }
  if (on) take();
  else m.lock?.release();
});
EM_JS(void, fan_web_js_copy, (const char* text), {
  const s = UTF8ToString(text);
  const old = () => {
    const f = Module.fanField;
    f.value = s;
    f.select();
    document.execCommand('copy');
    f.value = '';
  };
  navigator.clipboard ? navigator.clipboard.writeText(s).catch(old) : old();
});
EM_JS(void, fan_web_js_copy_image, (const char* path), {
  const image = new Blob([FS.readFile(UTF8ToString(path))], { type: 'image/png' });
  navigator.clipboard?.write([new ClipboardItem({ 'image/png': image })]).catch(e => console.log('the picture was not copied: ' + e.message));
});
EM_JS(void, fan_web_js_open, (const char* path), {
  const s = UTF8ToString(path);
  const a = document.createElement('a');
  if (/^(https?|mailto):/i.test(s)) {
    a.href = s;
    a.target = '_blank';
    a.rel = 'noopener noreferrer';
  }
  else {
    try {
      if (!FS.isFile(FS.stat(s).mode)) return;
      a.href = URL.createObjectURL(new Blob([FS.readFile(s)]));
    } catch { return; }
    a.download = s.split('/').pop();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  }
  a.click();
});
EM_JS(void, fan_web_js_icon, (const unsigned char* pixels, int width, int height), {
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(HEAPU8.slice(pixels, pixels + width * height * 4)), width, height), 0, 0);
  let link = document.querySelector('link[rel=icon]');
  if (!link) {
    link = document.createElement('link');
    link.rel = 'icon';
    document.head.appendChild(link);
  }
  link.href = c.toDataURL();
});
EM_JS(int, fan_web_js_touched, (), { return Module.fanTouched ? 1 : 0; });
extern "C" bool fan_web_touched() { return fan_web_js_touched() != 0; }
EM_JS(int, fan_web_js_screen, (int field), {
  const scale = window.devicePixelRatio || 1;
  return Math.round((field ? screen.height : screen.width) * scale);
});

namespace {
  struct event_t {
    int type;
    double a, b, c, d;
    std::string text;
  };
  std::mutex mutex;
  std::vector<event_t> events;
  std::size_t looked_at = 0; // how many of them fan_web_poll_motion went through
  std::string clipboard;
  GLFWgamepadstate gamepad {};
  bool gamepad_connected = false;
  std::vector<std::uint8_t> clipboard_image;
  std::atomic<double> content_scale {1.0};
  std::atomic<bool> ctrl_wheel_used {false};
  std::atomic<bool> typing_used {false}; // a text field of the program has the typing
  std::atomic<int> canvas_width {1280}, canvas_height {720};

  void on_page(std::function<void()> f, bool wait = false) {
    if (emscripten_is_main_runtime_thread()) {
      f();
      return;
    }
    auto* call = new std::function<void()>(std::move(f));
    auto run = [](void* p) {
      std::unique_ptr<std::function<void()>> call((std::function<void()>*)p);
      (*call)();
    };
    if (wait) {
      emscripten_proxy_sync(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), run, call);
    }
    else {
      emscripten_proxy_async(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), run, call);
    }
  }
}

struct GLFWcursor {
  const char* css;
};
struct GLFWmonitor {
  GLFWvidmode mode;
};
struct GLFWwindow {
  void* user = nullptr;
  int width = 1, height = 1;
  double x = 0, y = 0;
  bool focused = true, hovered = true, should_close = false, fullscreen = false, hidden = false;
  int cursor_mode = GLFW_CURSOR_NORMAL;
  bool raw_mouse = false;
  signed char keys[GLFW_KEY_LAST + 1] {};
  signed char buttons[GLFW_MOUSE_BUTTON_LAST + 1] {};
  std::string pasted;
  GLFWkeyfun key = nullptr;
  GLFWcharfun character = nullptr;
  GLFWmousebuttonfun button = nullptr;
  GLFWcursorposfun position = nullptr;
  GLFWcursorenterfun enter = nullptr;
  GLFWscrollfun scroll = nullptr;
  GLFWwindowfocusfun focus = nullptr;
  GLFWwindowsizefun size = nullptr;
  GLFWframebuffersizefun framebuffer = nullptr;
  GLFWwindowposfun moved = nullptr;
  GLFWwindowclosefun close = nullptr;
  GLFWdropfun drop = nullptr;
};
namespace {
  GLFWwindow* window = nullptr;
  GLFWmonitor monitor {};
}

extern "C" {
  EMSCRIPTEN_KEEPALIVE void fan_web_input(int type, double a, double b, double c, double d) {
    std::lock_guard<std::mutex> guard(mutex);
    if (type == e_size) {
      canvas_width = (int)a;
      canvas_height = (int)b;
      content_scale = c;
    }
    // where the mouse is now is all that counts. A program that doesn't draw for a while (a hidden tab) can't pile up
    if (type == e_mouse && !events.empty() && events.back().type == e_mouse) {
      auto& last = events.back();
      last.a = a;
      last.b = b;
      last.c += c;
      last.d += d;
      return;
    }
    events.push_back({type, a, b, c, d, {}});
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_gamepad(int connected, int held, double l2, double r2, double lx, double ly, double rx, double ry) {
    static constexpr int to[] = {GLFW_GAMEPAD_BUTTON_A, GLFW_GAMEPAD_BUTTON_B, GLFW_GAMEPAD_BUTTON_X, GLFW_GAMEPAD_BUTTON_Y,
      GLFW_GAMEPAD_BUTTON_LEFT_BUMPER, GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER, -1, -1, GLFW_GAMEPAD_BUTTON_BACK, GLFW_GAMEPAD_BUTTON_START,
      GLFW_GAMEPAD_BUTTON_LEFT_THUMB, GLFW_GAMEPAD_BUTTON_RIGHT_THUMB, GLFW_GAMEPAD_BUTTON_DPAD_UP, GLFW_GAMEPAD_BUTTON_DPAD_DOWN,
      GLFW_GAMEPAD_BUTTON_DPAD_LEFT, GLFW_GAMEPAD_BUTTON_DPAD_RIGHT, GLFW_GAMEPAD_BUTTON_GUIDE};
    std::lock_guard<std::mutex> guard(mutex);
    gamepad_connected = connected != 0;
    gamepad = {};
    for (int i = 0; i < 17; ++i) {
      if (to[i] >= 0) {
        gamepad.buttons[to[i]] = held >> i & 1;
      }
    }
    const double axes[] = {lx, ly, rx, ry, l2 * 2 - 1, r2 * 2 - 1}; // in GLFW's order
    for (int i = 0; i < 6; ++i) {
      gamepad.axes[i] = (float)axes[i];
    }
  }
  EMSCRIPTEN_KEEPALIVE int fan_web_ctrl_wheel_used() { return ctrl_wheel_used; }
  void fan_web_use_ctrl_wheel(int used) { ctrl_wheel_used = used != 0; }
  EMSCRIPTEN_KEEPALIVE int fan_web_typing_used() { return typing_used; }
  void fan_web_use_typing(int used) { typing_used = used != 0; }
  EMSCRIPTEN_KEEPALIVE void fan_web_dropped(const char* paths) {
    std::lock_guard<std::mutex> guard(mutex);
    events.push_back({e_drop, 0, 0, 0, 0, paths});
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_clipboard(const char* text) {
    std::lock_guard<std::mutex> guard(mutex);
    clipboard = text;
  }
  EMSCRIPTEN_KEEPALIVE void fan_web_clipboard_image(unsigned char* data, int size) {
    std::lock_guard<std::mutex> guard(mutex);
    clipboard_image.assign(data, data + size);
    std::free(data);
  }
  // the picture that came with the last paste, the bytes of a png
  std::vector<std::uint8_t>* fan_web_take_clipboard_image() {
    std::lock_guard<std::mutex> guard(mutex);
    return new std::vector<std::uint8_t>(std::exchange(clipboard_image, {}));
  }

  int glfwInit() { return GLFW_TRUE; }
  void glfwTerminate() {}
  void glfwInitHint(int, int) {}
  int glfwGetPlatform() { return 0; }
  void glfwWindowHint(int, int) {}
  void glfwDefaultWindowHints() {}
  int glfwGetError(const char** description) {
    if (description) {
      *description = nullptr;
    }
    return GLFW_NO_ERROR;
  }
  GLFWerrorfun glfwSetErrorCallback(GLFWerrorfun) { return nullptr; }
  double glfwGetTime() { return emscripten_get_now() / 1000.0; }

  GLFWwindow* glfwCreateWindow(int, int, const char* title, GLFWmonitor*, GLFWwindow*) {
    window = new GLFWwindow;
    on_page([] { fan_web_js_input_open(); }, true);
    window->width = canvas_width;
    window->height = canvas_height;
    glfwSetWindowTitle(window, title);
    return window;
  }
  void glfwDestroyWindow(GLFWwindow* w) {
    if (w == window) {
      window = nullptr;
    }
    delete w;
  }
  void glfwMakeContextCurrent(GLFWwindow*) {}
  void glfwSwapInterval(int) {}
  void glfwSwapBuffers(GLFWwindow*) {}
  GLFWglproc glfwGetProcAddress(const char*) { return nullptr; }

  void glfwPollEvents() {
    std::vector<event_t> came;
    {
      std::lock_guard<std::mutex> guard(mutex);
      came.swap(events);
      looked_at = 0;
    }
    auto* w = window;
    if (!w) {
      return;
    }
    for (auto& e : came) {
      switch (e.type) {
        case e_key: {
          int key = (int)e.a, action = (int)e.b;
          w->keys[key] = action != GLFW_RELEASE;
          if (w->key) w->key(w, key, key, action, (int)e.c);
          break;
        }
        case e_text: {
          if (w->character) w->character(w, (unsigned)e.a);
          break;
        }
        case e_button: {
          int button = (int)e.a;
          if (button >= 0 && button <= GLFW_MOUSE_BUTTON_LAST) {
            w->buttons[button] = (signed char)e.b;
            if (w->button) w->button(w, button, (int)e.b, (int)e.c);
          }
          break;
        }
        case e_mouse: {
          if (w->cursor_mode == GLFW_CURSOR_DISABLED) {
            w->x += e.c;
            w->y += e.d;
          }
          else {
            w->x = e.a;
            w->y = e.b;
          }
          if (w->position) w->position(w, w->x, w->y);
          break;
        }
        case e_scroll: {
          if (w->scroll) w->scroll(w, e.a, e.b);
          break;
        }
        case e_enter: {
          w->hovered = e.a != 0;
          if (w->enter) w->enter(w, w->hovered);
          break;
        }
        case e_focus: {
          if (w->focused != (e.a != 0)) {
            w->focused = e.a != 0;
            if (w->focus) w->focus(w, w->focused);
          }
          break;
        }
        case e_lock_lost: {
          if (w->cursor_mode == GLFW_CURSOR_DISABLED) {
            glfwSetInputMode(w, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
          }
          break;
        }
        case e_hidden: {
          w->hidden = e.a != 0;
          break;
        }
        case e_size: {
          w->width = (int)e.a;
          w->height = (int)e.b;
          if (w->size) w->size(w, w->width, w->height);
          if (w->framebuffer) {
            int width, height;
            glfwGetFramebufferSize(w, &width, &height);
            w->framebuffer(w, width, height);
          }
          break;
        }
        case e_drop: {
          std::vector<const char*> paths;
          for (std::size_t at = 0; at < e.text.size();) {
            std::size_t end = std::min(e.text.find('\n', at), e.text.size());
            if (end < e.text.size()) {
              e.text[end] = 0;
            }
            paths.push_back(e.text.data() + at);
            at = end + 1;
          }
          if (w->drop && !paths.empty()) w->drop(w, (int)paths.size(), paths.data());
          break;
        }
      }
    }
  }
  void glfwWaitEvents() { glfwPollEvents(); }
  // Between two frames, while the mouse is held: its movement is taken, keys and buttons are told of and stay for the
  // next glfwPollEvents
  void fan_web_poll_motion(void (*told)(void*, int, bool, bool), void* user) {
    for (;;) {
      event_t e;
      {
        std::lock_guard<std::mutex> guard(mutex);
        auto* w = window;
        if (!w || w->cursor_mode != GLFW_CURSOR_DISABLED || looked_at >= events.size()) {
          return;
        }
        auto& next = events[looked_at++];
        if (next.type == e_mouse) {
          w->x += std::exchange(next.c, 0);
          w->y += std::exchange(next.d, 0);
          continue;
        }
        if ((next.type != e_key && next.type != e_button) || (next.type == e_key && (int)next.b == GLFW_REPEAT)) {
          continue;
        }
        e.type = next.type;
        e.a = next.a;
        e.b = next.b;
      }
      told(user, (int)e.a, e.type == e_button, (int)e.b != GLFW_RELEASE);
    }
  }
  void glfwPostEmptyEvent() {}

  void glfwSetWindowUserPointer(GLFWwindow* w, void* p) { w->user = p; }
  void* glfwGetWindowUserPointer(GLFWwindow* w) { return w->user; }
  int glfwWindowShouldClose(GLFWwindow* w) { return w->should_close; }
  void glfwSetWindowShouldClose(GLFWwindow* w, int value) { w->should_close = value; }
  void glfwSetWindowTitle(GLFWwindow*, const char* title) {
    on_page([title = std::string(title)] { fan_web_js_title(title.c_str()); });
  }
  void glfwSetWindowIcon(GLFWwindow*, int count, const GLFWimage* images) {
    if (count > 0) {
      std::string pixels((const char*)images->pixels, (std::size_t)images->width * images->height * 4);
      on_page([pixels = std::move(pixels), width = images->width, height = images->height] {
        fan_web_js_icon((const unsigned char*)pixels.data(), width, height);
      });
    }
  }
  void glfwGetWindowSize(GLFWwindow* w, int* width, int* height) {
    if (width) *width = w->width;
    if (height) *height = w->height;
  }
  void glfwGetFramebufferSize(GLFWwindow* w, int* width, int* height) {
    if (width) *width = std::max(1, (int)std::lround(w->width * content_scale));
    if (height) *height = std::max(1, (int)std::lround(w->height * content_scale));
  }
  float fan_web_content_scale() { return (float)content_scale; }
  void glfwSetWindowSize(GLFWwindow*, int, int) {}
  void glfwSetWindowSizeLimits(GLFWwindow*, int, int, int, int) {}
  void glfwGetWindowPos(GLFWwindow*, int* x, int* y) {
    if (x) *x = 0;
    if (y) *y = 0;
  }
  void glfwSetWindowPos(GLFWwindow*, int, int) {}
  void glfwGetWindowFrameSize(GLFWwindow*, int* l, int* t, int* r, int* b) {
    for (int* p : {l, t, r, b}) {
      if (p) *p = 0;
    }
  }
  void glfwGetWindowContentScale(GLFWwindow*, float* x, float* y) {
    if (x) *x = (float)content_scale;
    if (y) *y = (float)content_scale;
  }
  void glfwSetWindowOpacity(GLFWwindow*, float) {}
  void glfwIconifyWindow(GLFWwindow*) {}
  void glfwRestoreWindow(GLFWwindow*) {}
  void glfwMaximizeWindow(GLFWwindow*) {}
  void glfwShowWindow(GLFWwindow*) {}
  void glfwHideWindow(GLFWwindow*) {}
  void glfwFocusWindow(GLFWwindow*) {}
  void glfwRequestWindowAttention(GLFWwindow*) {}
  GLFWmonitor* glfwGetWindowMonitor(GLFWwindow* w) { return w->fullscreen ? &monitor : nullptr; }
  void glfwSetWindowMonitor(GLFWwindow* w, GLFWmonitor* m, int, int, int, int, int) {
    if (w->fullscreen != (m != nullptr)) {
      w->fullscreen = m != nullptr;
      on_page([on = w->fullscreen] { fan_web_js_fullscreen(on); });
    }
  }
  int glfwGetWindowAttrib(GLFWwindow* w, int attribute) {
    switch (attribute) {
      case GLFW_FOCUSED: return w->focused;
      case GLFW_HOVERED: return w->hovered;
      case GLFW_ICONIFIED: return w->hidden;
      case GLFW_VISIBLE: return 1;
      case GLFW_DECORATED: return 1;
      case GLFW_RESIZABLE: return 1;
    }
    return 0;
  }
  void glfwSetWindowAttrib(GLFWwindow*, int, int) {}

  GLFWmonitor* glfwGetPrimaryMonitor() {
    static std::once_flag once;
    std::call_once(once, [] {
      on_page([] { monitor.mode = {fan_web_js_screen(0), fan_web_js_screen(1), 8, 8, 8, 60}; }, true);
    });
    return &monitor;
  }
  GLFWmonitor** glfwGetMonitors(int* count) {
    static GLFWmonitor* all[1];
    all[0] = glfwGetPrimaryMonitor();
    *count = 1;
    return all;
  }
  const GLFWvidmode* glfwGetVideoMode(GLFWmonitor* m) { return &m->mode; }
  const GLFWvidmode* glfwGetVideoModes(GLFWmonitor* m, int* count) {
    *count = 1;
    return &m->mode;
  }
  const char* glfwGetMonitorName(GLFWmonitor*) { return "browser"; }
  void glfwGetMonitorPos(GLFWmonitor*, int* x, int* y) {
    if (x) *x = 0;
    if (y) *y = 0;
  }
  void glfwGetMonitorWorkarea(GLFWmonitor* m, int* x, int* y, int* width, int* height) {
    glfwGetMonitorPos(m, x, y);
    if (width) *width = m->mode.width;
    if (height) *height = m->mode.height;
  }
  void glfwGetMonitorContentScale(GLFWmonitor*, float* x, float* y) { glfwGetWindowContentScale(nullptr, x, y); }
  GLFWmonitorfun glfwSetMonitorCallback(GLFWmonitorfun) { return nullptr; }

  int glfwGetInputMode(GLFWwindow* w, int mode) { return mode == GLFW_CURSOR ? w->cursor_mode : 0; }
  int glfwRawMouseMotionSupported() { return GLFW_TRUE; }
  // raw: from the next time the cursor is disabled on
  void glfwSetInputMode(GLFWwindow* w, int mode, int value) {
    if (mode == GLFW_RAW_MOUSE_MOTION) {
      w->raw_mouse = value != GLFW_FALSE;
      return;
    }
    if (mode != GLFW_CURSOR || value == w->cursor_mode) {
      return;
    }
    bool was = w->cursor_mode == GLFW_CURSOR_DISABLED, is = value == GLFW_CURSOR_DISABLED;
    w->cursor_mode = value;
    on_page([value, was, is, raw = w->raw_mouse] {
      if (was != is) {
        fan_web_js_lock(is, raw);
      }
      fan_web_js_cursor(value == GLFW_CURSOR_NORMAL ? "default" : "none");
    });
  }
  int glfwGetKey(GLFWwindow* w, int key) { return key >= 0 && key <= GLFW_KEY_LAST ? w->keys[key] : 0; }
  int glfwGetMouseButton(GLFWwindow* w, int button) { return w->buttons[button]; }
  const char* glfwGetKeyName(int, int) { return nullptr; }
  int glfwGetKeyScancode(int key) { return key; }
  void glfwGetCursorPos(GLFWwindow* w, double* x, double* y) {
    if (x) *x = w->x;
    if (y) *y = w->y;
  }
  void glfwSetCursorPos(GLFWwindow* w, double x, double y) {
    if (w->cursor_mode == GLFW_CURSOR_DISABLED) {
      w->x = x;
      w->y = y;
    }
  }
  GLFWcursor* glfwCreateStandardCursor(int shape) {
    const char* css = "default";
    switch (shape) {
      case GLFW_IBEAM_CURSOR: css = "text"; break;
      case GLFW_CROSSHAIR_CURSOR: css = "crosshair"; break;
      case GLFW_HAND_CURSOR: css = "pointer"; break;
      case GLFW_HRESIZE_CURSOR: css = "ew-resize"; break;
      case GLFW_VRESIZE_CURSOR: css = "ns-resize"; break;
      case 0x00036007: css = "nwse-resize"; break;
      case 0x00036008: css = "nesw-resize"; break;
      case 0x00036009: css = "move"; break;
      case 0x0003600A: css = "not-allowed"; break;
    }
    return new GLFWcursor{css};
  }
  GLFWcursor* glfwCreateCursor(const GLFWimage*, int, int) { return new GLFWcursor{"default"}; }
  void glfwDestroyCursor(GLFWcursor* c) { delete c; }
  void glfwSetCursor(GLFWwindow*, GLFWcursor* c) {
    static const char* shown = nullptr;
    const char* css = c ? c->css : "default";
    if (css != shown) {
      shown = css;
      on_page([css] { fan_web_js_cursor(css); });
    }
  }
  void fan_web_keep_screen_on(int on) {
    on_page([on] { fan_web_js_awake(on); });
  }
  void fan_web_open(const char* path) {
    on_page([path = std::string(path)] { fan_web_js_open(path.c_str()); });
  }
  void fan_web_copy_image(const char* png_path) {
    on_page([path = std::string(png_path)] { fan_web_js_copy_image(path.c_str()); });
  }
  void glfwSetClipboardString(GLFWwindow*, const char* text) {
    {
      std::lock_guard<std::mutex> guard(mutex);
      clipboard = text;
    }
    on_page([text = std::string(text)] { fan_web_js_copy(text.c_str()); });
  }
  const char* glfwGetClipboardString(GLFWwindow* w) {
    static std::string last;
    std::lock_guard<std::mutex> guard(mutex);
    last = clipboard;
    return last.c_str();
  }
  int glfwJoystickPresent(int) { return 0; }
  // only as a whole: as a joystick it would press the program's own buttons
  int glfwJoystickIsGamepad(int id) {
    std::lock_guard<std::mutex> guard(mutex);
    return id == GLFW_JOYSTICK_1 && gamepad_connected;
  }
  const char* glfwGetGamepadName(int id) { return glfwJoystickIsGamepad(id) ? "the browser's gamepad" : nullptr; }
  int glfwGetGamepadState(int id, GLFWgamepadstate* state) {
    std::lock_guard<std::mutex> guard(mutex);
    if (id != GLFW_JOYSTICK_1 || !gamepad_connected) {
      return GLFW_FALSE;
    }
    *state = gamepad;
    return GLFW_TRUE;
  }
  const float* glfwGetJoystickAxes(int, int* count) { *count = 0; return nullptr; }
  const unsigned char* glfwGetJoystickButtons(int, int* count) { *count = 0; return nullptr; }

  #define callback(name, type, member) type name(GLFWwindow* w, type f) { return std::exchange(w->member, f); }
  callback(glfwSetKeyCallback, GLFWkeyfun, key)
  callback(glfwSetCharCallback, GLFWcharfun, character)
  callback(glfwSetMouseButtonCallback, GLFWmousebuttonfun, button)
  callback(glfwSetCursorPosCallback, GLFWcursorposfun, position)
  callback(glfwSetCursorEnterCallback, GLFWcursorenterfun, enter)
  callback(glfwSetScrollCallback, GLFWscrollfun, scroll)
  callback(glfwSetWindowFocusCallback, GLFWwindowfocusfun, focus)
  callback(glfwSetWindowSizeCallback, GLFWwindowsizefun, size)
  callback(glfwSetFramebufferSizeCallback, GLFWframebuffersizefun, framebuffer)
  callback(glfwSetWindowPosCallback, GLFWwindowposfun, moved)
  callback(glfwSetWindowCloseCallback, GLFWwindowclosefun, close)
  callback(glfwSetDropCallback, GLFWdropfun, drop)
  #undef callback
}

#endif
