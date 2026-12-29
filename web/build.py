#!/usr/bin/env python3
# web build of fan's gui layer: em++ build of the module closure of the given roots
# usage: python3 web/build.py [app.cpp ...] [--release] [--fast] [--out=dir] [--shell=page.html] [--network] [--audio] [--threads] [--engine] [--physics]
#   [--title=name] [--args="what main gets"] [--modules=dir,dir] [--include=dir,dir] [--define=A,B=1] [--data=folder@/data,...] [--shaders=folder,...] [--fonts=Inter/a.ttf,...] [--jobs=n] [--ldflags="..."]
# --fonts: more font files from fan's fonts folder that the page brings, for set_font_path
# --fast: with --release, made to run fast instead of to be small
# --network: fan.event and fan.network, needs web/openssl.sh once and fan's web_relay (fan.network.web_relay) to serve the page
# --threads: std::thread, needs the page served with the headers for shared memory (web_relay sends them)
# --audio: fan.audio.stream, needs web/opus.sh once. Includes --threads
# --engine: a desktop program as it is: `import fan;`, all of it, drawn with the desktop's Vulkan code (fan/web/vulkan). Needs
#   the Vulkan SDK, which translates the shaders (web/shaders.py), and shaders/compile.sh to have run,
#   main and the threads it starts are real threads that may wait. C++ exceptions work. Includes --network and --audio
# --physics: with --engine, fan's 2D physics (FAN_PHYSICS_2D on the desktop), needs web/box2d.sh once
# --shaders: with --engine, folders with the program's own shaders, folder@name where it loads them from another name. The page
#   can't compile any while it runs: shader_compile finds these ready-made
# --modules: folders with the program's own modules (.ixx). --data: files it finds at that path. What it saves in /data stays
# --static: for a plain file server (GitHub Pages): web/isolate.js beside the page adds the headers threads need
# --args: main's arguments, for --engine. What follows a # in the page's address is one more, at the end
import os, re, sys, time, shlex, hashlib, shutil, subprocess, json, concurrent.futures as cf

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith('--')]
opts = {a[2:].split('=')[0]: (a.split('=', 1)[1] if '=' in a else True) for a in sys.argv[1:] if a.startswith('--')}
release = 'release' in opts
began = time.time()
apps = [os.path.abspath(a) for a in args] or [os.path.join(root, 'web/example/main.cpp')]
out = os.path.abspath(opts.get('out', os.path.join(root, 'build/web' + ('_release' if release else ''))))
std_cppm = os.environ.get('FAN_STD_CPPM', os.path.join(root, 'third_party/fan/std_module/std.cppm'))
engine = 'engine' in opts
listed = lambda name: [x for x in str(opts.get(name, '')).split(',') if x]
roots = ['fan', 'fan.web.page'] if engine else ['fan.web'] # page: Vulkan on WebGPU
network = 'network' in opts or engine
audio = 'audio' in opts or engine
threads = 'threads' in opts or audio
physics = 'physics' in opts
jobs = int(opts.get('jobs', len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 2))

defines = ['FAN_WEB', 'FAN_WASM', 'FAN_WINDOW', 'FAN_GUI', 'FAN_JSON', 'STBI_NO_SIMD',
  'FAN_SOURCE_DIR="/"'] + (['NDEBUG', '_DEBUG=0'] if release else ['_DEBUG=3']) + (['FAN_NETWORK'] if network else []) + (['FAN_AUDIO_STREAM'] if audio else []) + \
  (['FAN_WEB_ENGINE', 'FAN_VIDEO', 'FAN_FMT', 'FAN_2D', 'VK_USE_64_BIT_PTR_DEFINES=1'] if engine else ['FAN_GUI_WGPU']) + (['FAN_PHYSICS_2D'] if physics else []) + listed('define')
inc = [root, os.path.join(root, 'third_party/fan/include'), os.path.join(root, 'web/include')]
if engine:
  import shaders
  inc[1:1] = [os.path.join(root, 'fan/web/vulkan'), shaders.headers()] # X11/Xlib.h and Vulkan's, before web/include's empty one
web_libs = os.path.join(root, 'third_party/fan/web')
if network:
  if not os.path.exists(os.path.join(web_libs, 'lib/libcrypto.a')): sys.exit('--network needs OpenSSL: run web/openssl.sh')
if audio and not os.path.exists(os.path.join(web_libs, 'lib/libopus.a')): sys.exit('--audio needs opus: run web/opus.sh')
if physics and not engine: sys.exit('--physics needs --engine')
if physics and not os.path.exists(os.path.join(web_libs, 'lib/libbox2d.a')): sys.exit('--physics needs Box2D: run web/box2d.sh')
if network or audio: inc.append(os.path.join(web_libs, 'include'))
inc += [os.path.abspath(d) for d in listed('include')]
common = ['-std=c++23', '-Wno-reserved-module-identifier', '-Wno-include-angled-in-module-purview',
  '-Wno-deprecated-declarations', '-Wno-c++26-extensions', '-sUSE_GLFW=3', '-sUSE_WEBGPU=1'] + ((['-O3', '-msimd128'] if 'fast' in opts else ['-Oz']) + ['-flto'] if release else ['-O1', '-g2']) + (['-pthread'] if threads else []) + \
  (['-fwasm-exceptions'] if engine else [])
# std::jthread is behind this in emscripten's library
experimental = ['-fexperimental-library'] if engine else []
if engine: common.remove('-sUSE_GLFW=3') # fan/web/engine/glfw_web.cpp
cflags = common + experimental + ['-D' + d for d in defines] + sum((['-isystem' if 'third_party' in i else '-I', i] for i in inc), [])
pcm_dir = os.path.join(out, 'pcm'); obj_dir = os.path.join(out, 'obj')
os.makedirs(pcm_dir, exist_ok=True); os.makedirs(obj_dir, exist_ok=True)
mod_flags = cflags + ['-fprebuilt-module-path=' + pcm_dir, '-fmodule-file=std=' + os.path.join(pcm_dir, 'std.pcm')]

def run(cmd):
  r = subprocess.run(cmd, capture_output=True, text=True)
  if r.returncode:
    # em++ repeats the whole command at the end, the errors are before it
    lines = [l for l in r.stderr.splitlines() if 'linker setting ignored' not in l and len(l) < 2000]
    print(f'FAILED: {cmd[-1] if cmd[0] == "em++" else cmd}\n' + '\n'.join(lines)[:6000], flush=True)
    sys.exit(1)

# when a file was changed, 0 without it. Asked once for each source, they are asked for thousands of times
changed = {}
def mtime(p):
  if p in changed: return changed[p]
  try: t = os.stat(p).st_mtime
  except OSError: t = 0
  if not p.startswith(out + '/'): changed[p] = t
  return t

def stale(dst, *srcs):
  made = mtime(dst)
  return not made or any(not mtime(s) or mtime(s) > made for s in srcs)

# all that is in the files a command is given, by their sizes and dates
def inputs(cmd):
  found = []
  for p in dict.fromkeys(a.rsplit('@', 1)[0] for a in cmd):
    if not os.path.isabs(p): continue
    for f in sorted(os.path.join(d, f) for d, _, fs in os.walk(p) for f in fs) if os.path.isdir(p) else [p]:
      if os.path.exists(f): found.append(f'{f} {os.path.getsize(f)} {os.stat(f).st_mtime_ns}')
  return found

# the headers a file read when it was compiled, from the list the compiler wrote then
def headers(o):
  if not os.path.exists(o + '.d'): return [o + '.d']
  return [h for h in open(o + '.d').read().replace('\\\n', ' ').split(': ', 1)[-1].split() if not h.endswith('.pcm')]

def preprocessed_imports(path):
  r = subprocess.run(['em++', '-E', '-P', '-x', 'c++'] + cflags + [path], capture_output=True, text=True)
  if r.returncode: sys.exit(f'scan failed {path}\n{r.stderr[-4000:]}')
  s = r.stdout
  m = re.search(r'^\s*(?:export\s+)?module\s+([\w.]+)[\w.:]*\s*;', s, re.M)
  imps = set(re.findall(r'^\s*(?:export\s+)?import\s+([\w.:]+)\s*;', s, re.M)) - {'std', 'std.compat'}
  return {m.group(1) + i if i[0] == ':' else i for i in imps} # :part is one of its own module

# module name -> interface file, module name -> impl files (regex only, cheap)
iface, impls = {}, {}
engine_dir = os.path.join(root, 'fan/web/engine')
# the engine's modules last: they take the place of the desktop's with the same name, sources and all
module_dirs = [os.path.join(root, d) for d in ['fan', 'web']] + [os.path.abspath(d) for d in listed('modules')] + ([engine_dir] if engine else [])
for d in module_dirs:
  for r_, _, fs in os.walk(d):
    if 'third_party' in r_ or (r_.startswith(engine_dir) and d != engine_dir): continue
    for f in fs:
      p = os.path.join(r_, f)
      if f.endswith('.ixx'):
        m = re.search(r'^\s*export\s+module\s+([\w.:]+)\s*;', open(p, errors='ignore').read(), re.M)
        if m:
          if d == engine_dir: impls.pop(m.group(1), None)
          iface[m.group(1)] = p
      elif f.endswith('.cpp'):
        m = re.search(r'^\s*module\s+([\w.:]+)\s*;', open(p, errors='ignore').read(), re.M)
        if m and d != engine_dir: impls.setdefault(m.group(1), []).append(p)
engine_plain = []
if engine:
  engine_plain.append(os.path.join(root, 'fan/graphics/vulkan/vk_mem_alloc_impl.cpp'))
  for f in sorted(os.listdir(engine_dir)):
    p = os.path.join(engine_dir, f)
    m = f.endswith('.cpp') and re.search(r'^\s*module\s+([\w.:]+)\s*;', open(p, errors='ignore').read(), re.M)
    if m: impls.setdefault(m.group(1), []).append(p)
    elif f.endswith('.cpp'): engine_plain.append(p)

obj = lambda p: os.path.join(obj_dir, os.path.relpath(p, root).replace('/', '_') + '.o')

# what each file imports, kept until it or a header it reads changes
cache_path = os.path.join(out, 'scan2.json')
cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
def stamp(p):
  return repr(cflags) + ''.join(f'{f}:{mtime(f)};' for f in [p] + headers(obj(p)))
for m in impls: impls[m].sort()
imports = {}
def scan(p):
  if p not in imports:
    now = stamp(p)
    imports[p] = cache[p][1] if p in cache and cache[p][0] == now else sorted(preprocessed_imports(p))
memory_profile = [os.path.join(root, 'fan/memory/memory_profile.cpp')] if network else []
deps, wanted = {}, set(roots)
with cf.ThreadPoolExecutor(jobs) as ex:
  list(ex.map(scan, apps + memory_profile))
  for app in apps: wanted |= set(imports[app])
  while wanted:
    for m in wanted:
      if m not in iface: sys.exit(f'module not found: {m}')
    list(ex.map(scan, [p for m in wanted for p in [iface[m]] + impls.get(m, [])]))
    # always in the same order: the same sources make the same page, byte for byte
    for m in sorted(wanted): deps[m] = set(imports[iface[m]]) - {m}
    wanted = {i for m in wanted for p in [iface[m]] + impls.get(m, []) for i in imports[p]} - set(deps)
# all modules a file reads, also those its imports import. Another module's change does not touch it
def modules_of(p, own=None):
  found, todo = set(), list(imports[p]) + ([own] if own else [])
  while todo:
    m = todo.pop()
    if m not in found and m in deps:
      found.add(m); todo += deps[m]
  return found
print(f'imports known after {time.time() - began:.0f} s')

pcm = lambda m: os.path.join(pcm_dir, m.replace(':', '-') + '.pcm')

# std module
if os.path.exists(std_cppm) and stale(pcm('std'), std_cppm):
  print('std.pcm'); run(['em++'] + cflags + ['-Wno-reserved-user-defined-literal', '--precompile', std_cppm, '-o', pcm('std')])
if not os.path.exists(pcm('std')): sys.exit('no std.cppm: run web/setup.sh')
run_std_obj = stale(os.path.join(obj_dir, 'std.o'), pcm('std'))
if run_std_obj: run(['em++'] + common + experimental + ['-c', pcm('std'), '-o', os.path.join(obj_dir, 'std.o')])

# interfaces in dependency levels
done, objs = set(), [os.path.join(obj_dir, 'std.o')]
def build_iface(m):
  p = iface[m]; o = obj(p)
  if stale(o, p, pcm('std'), *headers(o), *[pcm(d) for d in deps[m]]) or not os.path.exists(pcm(m)):
    print(m); run(['em++'] + mod_flags + ['-x', 'c++-module', p, '-c', '-fmodule-output=' + pcm(m), '-MMD', '-MF', o + '.d', '-o', o])
  return o
with cf.ThreadPoolExecutor(jobs) as ex:
  while len(done) < len(deps):
    level = [m for m in deps if m not in done and deps[m] <= done]
    if not level: sys.exit(f'import cycle: {set(deps) - done}')
    objs += list(ex.map(build_iface, level)); done |= set(level)

  # impls + app + plain sources
  plain = ([os.path.join(root, 'fan/web/uv_web.cpp')] if network else []) + \
    ([os.path.join(root, 'fan/web/audio_web.cpp')] if audio else []) + (engine_plain if engine else [os.path.join(engine_dir, 'emoji_web.cpp')])
  srcs = [(p, m) for m in deps for p in impls.get(m, [])] + [(p, None) for p in memory_profile + apps]
  def build_src(p, mod, own=None):
    o = obj(p)
    if stale(o, p, *headers(o), *([pcm('std')] + [pcm(d) for d in modules_of(p, own)] if mod else [])):
      print(os.path.relpath(p, root)); run(['em++'] + (mod_flags if mod else cflags) + ['-x', 'c++', p, '-c', '-MMD', '-MF', o + '.d', '-o', o])
    return o
  objs += list(ex.map(lambda s: build_src(s[0], True, s[1]), srcs)) + list(ex.map(lambda p: build_src(p, False), plain))

# with the headers as the compiler listed them now
json.dump({p: [stamp(p), i] for p, i in imports.items()}, open(cache_path, 'w'))
print(f'compiled after {time.time() - began:.0f} s')

# the engine's shaders: what it looks them up by, and what the browser draws with
if engine:
  shader_dir = os.path.join(out, 'shaders')
  shutil.rmtree(shader_dir, ignore_errors=True)
  shutil.copytree(os.path.join(root, 'shaders'), shader_dir)
  own_shaders = {(s if '@' in s else s + '@' + os.path.basename(os.path.abspath(s))).rsplit('@', 1)[1]: os.path.abspath(s.rsplit('@', 1)[0]) for s in listed('shaders')}
  own_lines = shaders.main(os.path.join(out, 'wgsl'), own_shaders)
  if own_lines:
    spirv = os.path.join(shader_dir, 'spirv.txt')
    when = max(os.stat(spirv).st_mtime_ns, *(os.stat(os.path.join(r, f)).st_mtime_ns for r, _, fs in os.walk(os.path.join(out, 'wgsl/own')) for f in fs))
    with open(spirv, 'a', newline='\n') as f: f.write(own_lines)
    os.utime(spirv, ns=(when, when))
  shutil.copytree(os.path.join(out, 'wgsl'), os.path.join(shader_dir, 'wgsl'), ignore=shutil.ignore_patterns('*.json', 'own'))

# link
fonts = ['Rosehand/Rosehand-Regular.ttf', 'Rosehand/Rosehand-Bold.ttf', 'JetBrainsMono/JetBrainsMono-Regular.ttf'] + (['twemoji/twemoji.ttf'] if engine else []) + [f for f in opts.get('fonts', '').split(',') if f]
link = ['em++'] + common + objs + ['-o', os.path.join(out, 'index.js'), '-sALLOW_MEMORY_GROWTH=1', '-sENVIRONMENT=web',
  '-sEXIT_RUNTIME=0', '-lembind'] + sum((['--preload-file', f'{root}/fonts/{f}@/fonts/{f}'] for f in fonts), [])
if network: link += [os.path.join(web_libs, 'lib/libcrypto.a'), '-lwebsocket.js', '-sEXPORTED_RUNTIME_METHODS=stringToNewUTF8']
# what a program has on windows: the 64 KB a page gets otherwise overflow into the globals without a word (opus needs more)
link += ['-sSTACK_SIZE=1MB'] + (['-sDEFAULT_PTHREAD_STACK_SIZE=1MB'] if threads else [])
# a few made with the page: a thread started later only runs once the page is idle
if threads: link += [] if engine else ['-sPTHREAD_POOL_SIZE=4']
if threads: link += ['-Wno-pthreads-mem-growth', '-sENVIRONMENT=web,worker']
if physics: link.append(os.path.join(web_libs, 'lib/libbox2d.a'))
if audio: link += [os.path.join(web_libs, 'lib/libopus.a'), '-sAUDIO_WORKLET=1', '-sWASM_WORKERS=1']
if engine:
  data = [d.rsplit('@', 1) for d in listed('data')] + [[os.path.join(out, 'wgsl/own', s), '/data/' + s] for s in own_shaders]
  came = os.path.join(out, 'came.js')
  text = 'Module.fanCameWithPage = ' + json.dumps([at for _, at in data]) + ';\n' + \
    'Module.arguments = ' + json.dumps(shlex.split(opts.get('args', ''))) + ';\n'
  if not os.path.exists(came) or open(came).read() != text: open(came, 'w').write(text)
  link += ['-sPROXY_TO_PTHREAD=1', '-sPTHREAD_POOL_SIZE=12', '-Wl,--wrap=read', '-lidbfs.js', '--pre-js', came, '--pre-js', os.path.join(root, 'web/saved.js')]
  link += sum((['--preload-file', f'{os.path.abspath(d)}@{at}'] for d, at in data + [(shader_dir, '/shaders')]), [])
if engine and not release: link += ['-sEXCEPTION_STACK_TRACES=1']
if release: link += ['-sASSERTIONS=0', '-Wl,--gc-sections']
link += shlex.split(opts.get('ldflags', ''))
linked_path = os.path.join(out, 'linked.json')
now = [link, inputs([shutil.which('em++')] + [a for a in link if a != os.path.join(out, 'index.js')])]
made = [os.path.join(out, f) for f in ['index.js', 'index.wasm', 'index.data']]
if os.path.exists(linked_path) and json.load(open(linked_path)) == now + [inputs(made)]: print('nothing has changed since the last link')
else:
  if os.path.exists(linked_path): os.remove(linked_path)
  print('linking, this takes about half a minute', flush=True); run(link)
  json.dump(now + [inputs(made)], open(linked_path, 'w'))
  print(f'linked after {time.time() - began:.0f} s')
page = open(os.path.abspath(opts.get('shell', os.path.join(root, 'web/shell.html'))), encoding='utf8').read()
if 'title' in opts: page = re.sub(r'<title>.*?</title>', lambda _: f'<title>{opts["title"]}</title>', page)
# A plain web server lets the browser keep the files for a while, so a new version showed up late, or its page got the old
# program. With the version in their addresses new files are new to it. web_relay has the browser ask each time instead
if not threads or 'static' in opts:
  came = hashlib.sha256()
  for f in ['index.js', 'index.wasm', 'index.data']:
    if os.path.exists(os.path.join(out, f)): came.update(open(os.path.join(out, f), 'rb').read())
  version = came.hexdigest()[:12]
  page = re.sub(r"(['\"])index\.js\1", lambda m: f'{m[1]}index.js?v={version}{m[1]}', page)
  page = page.replace('var Module = {', f"var Module = {{ locateFile: (name, folder) => folder + name + '?v={version}',", 1)
if threads and 'static' in opts:
  shutil.copyfile(os.path.join(root, 'web/isolate.js'), os.path.join(out, 'isolate.js'))
  ready = "    load('Loading');\n"
  if page.count(ready) != 1: sys.exit('--static: the page has no place to wait for isolate.js')
  page = page.replace(ready, ready + '''    if (!crossOriginIsolated) {
      // once: the second time the browser has it, or won't
      if (!navigator.serviceWorker || sessionStorage.fanIsolate) {
        sessionStorage.removeItem('fanIsolate');
        return fail('This page requires threads, which are unavailable in this browser or in a private window');
      }
      try {
        await navigator.serviceWorker.register('isolate.js');
        await navigator.serviceWorker.ready;
      } catch (e) { return fail('This page requires threads, which are unavailable: ' + e.message); }
      sessionStorage.fanIsolate = 1;
      return location.reload();
    }
    sessionStorage.removeItem('fanIsolate');
''')
open(os.path.join(out, 'index.html'), 'w', encoding='utf8').write(page)
for f in ['index.wasm', 'index.js', 'index.data']:
  p = os.path.join(out, f)
  if os.path.exists(p): print(f'{f}: {os.path.getsize(p) / 1024:.0f} KiB')
