#!/usr/bin/env python3
# web build of fan's gui layer: em++ build of the module closure of the given roots + imgui + wgpu backend
# usage: python3 web/build.py [app.cpp] [--release] [--out=dir] [--shell=page.html] [--ldflags="..."]
import os, re, sys, shlex, shutil, subprocess, json, concurrent.futures as cf

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith('--')]
opts = {a[2:].split('=')[0]: (a.split('=', 1)[1] if '=' in a else True) for a in sys.argv[1:] if a.startswith('--')}
release = 'release' in opts
app = os.path.abspath(args[0] if args else os.path.join(root, 'web/example/main.cpp'))
out = os.path.abspath(opts.get('out', os.path.join(root, 'build/web' + ('_release' if release else ''))))
std_cppm = os.environ.get('FAN_STD_CPPM', os.path.join(root, 'third_party/fan/std_module/std.cppm'))
roots = ['fan.web']
jobs = os.cpu_count() or 2

defines = ['FAN_WEB', 'FAN_WASM', 'FAN_WINDOW', 'FAN_GUI', 'FAN_JSON', 'IMGUI_DEFINE_MATH_OPERATORS', 'IMGUI_DISABLE_SSE', 'STBI_NO_SIMD',
  'FAN_SOURCE_DIR="/"'] + (['NDEBUG', '_DEBUG=0', 'IMGUI_DISABLE_DEMO_WINDOWS', 'IMGUI_DISABLE_DEBUG_TOOLS'] if release else ['_DEBUG=3'])
inc = [root, os.path.join(root, 'fan/imgui'), os.path.join(root, 'third_party/fan/include'), os.path.join(root, 'web/include')]
common = ['-std=c++23', '-Wno-reserved-module-identifier', '-Wno-include-angled-in-module-purview',
  '-Wno-deprecated-declarations', '-Wno-c++26-extensions', '-sUSE_GLFW=3', '-sUSE_WEBGPU=1'] + (['-Oz', '-flto'] if release else ['-O1', '-g2'])
cflags = common + ['-D' + d for d in defines] + sum((['-isystem' if 'third_party' in i else '-I', i] for i in inc), [])
pcm_dir = os.path.join(out, 'pcm'); obj_dir = os.path.join(out, 'obj')
os.makedirs(pcm_dir, exist_ok=True); os.makedirs(obj_dir, exist_ok=True)
mod_flags = cflags + ['-fprebuilt-module-path=' + pcm_dir, '-fmodule-file=std=' + os.path.join(pcm_dir, 'std.pcm')]

def run(cmd):
  r = subprocess.run(cmd, capture_output=True, text=True)
  if r.returncode: sys.exit(f'FAILED: {" ".join(cmd)}\n{r.stderr[-6000:]}')

def stale(dst, *srcs):
  return not os.path.exists(dst) or any(os.path.getmtime(s) > os.path.getmtime(dst) for s in srcs)

def preprocessed_imports(path):
  r = subprocess.run(['em++', '-E', '-P', '-x', 'c++'] + cflags + [path], capture_output=True, text=True)
  if r.returncode: sys.exit(f'scan failed {path}\n{r.stderr[-4000:]}')
  s = r.stdout
  m = re.search(r'^\s*export\s+module\s+([\w.:]+)\s*;', s, re.M)
  imps = set(re.findall(r'^\s*(?:export\s+)?import\s+([\w.:]+)\s*;', s, re.M)) - {'std', 'std.compat'}
  return (m.group(1) if m else None), imps

# module name -> interface file, module name -> impl files (regex only, cheap)
iface, impls = {}, {}
for d in ['fan', 'web']:
  for r_, _, fs in os.walk(os.path.join(root, d)):
    if 'third_party' in r_: continue
    for f in fs:
      p = os.path.join(r_, f)
      if f.endswith('.ixx'):
        m = re.search(r'^\s*export\s+module\s+([\w.:]+)\s*;', open(p, errors='ignore').read(), re.M)
        if m: iface[m.group(1)] = p
      elif f.endswith('.cpp'):
        m = re.search(r'^\s*module\s+([\w.:]+)\s*;', open(p, errors='ignore').read(), re.M)
        if m: impls.setdefault(m.group(1), []).append(p)

# closure with feature-aware imports (cached by mtime)
cache_path = os.path.join(out, 'scan.json')
cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
deps, todo = {}, list(roots)
_, app_imps = preprocessed_imports(app)
todo += app_imps
while todo:
  m = todo.pop()
  if m in deps: continue
  if m not in iface: sys.exit(f'module not found: {m}')
  for p in [iface[m]] + impls.get(m, []):
    key = f'{p}:{os.path.getmtime(p)}'
    if key not in cache: cache[key] = sorted(preprocessed_imports(p)[1] - {m})
    todo += cache[key]
  deps[m] = set(cache[f'{iface[m]}:{os.path.getmtime(iface[m])}'])
json.dump(cache, open(cache_path, 'w'))

pcm = lambda m: os.path.join(pcm_dir, m.replace(':', '-') + '.pcm')
obj = lambda p: os.path.join(obj_dir, os.path.relpath(p, root).replace('/', '_') + '.o')

# std module
if os.path.exists(std_cppm) and stale(pcm('std'), std_cppm):
  print('std.pcm'); run(['em++'] + cflags + ['-Wno-reserved-user-defined-literal', '--precompile', std_cppm, '-o', pcm('std')])
if not os.path.exists(pcm('std')): sys.exit('no std.cppm: run web/setup.sh')
run_std_obj = stale(os.path.join(obj_dir, 'std.o'), pcm('std'))
if run_std_obj: run(['em++'] + common + ['-c', pcm('std'), '-o', os.path.join(obj_dir, 'std.o')])

# interfaces in dependency levels
done, objs = set(), [os.path.join(obj_dir, 'std.o')]
def build_iface(m):
  p = iface[m]; o = obj(p)
  if stale(o, p, *[pcm(d) for d in deps[m]]) or not os.path.exists(pcm(m)):
    print(m); run(['em++'] + mod_flags + ['-x', 'c++-module', p, '-c', '-fmodule-output=' + pcm(m), '-o', o])
  return o
with cf.ThreadPoolExecutor(jobs) as ex:
  while len(done) < len(deps):
    level = [m for m in deps if m not in done and deps[m] <= done]
    if not level: sys.exit(f'import cycle: {set(deps) - done}')
    objs += list(ex.map(build_iface, level)); done |= set(level)

  # impls + app + plain sources
  plain = [os.path.join(root, 'fan/imgui', f) for f in ['imgui.cpp', 'imgui_draw.cpp', 'imgui_widgets.cpp', 'imgui_tables.cpp', 'imgui_impl_wgpu.cpp',
    'imgui_impl_glfw.cpp', 'implot.cpp', 'implot_items.cpp', 'ImGuizmo.cpp']]
  srcs = [p for m in deps for p in impls.get(m, [])] + [app]
  def build_src(p, mod):
    o = obj(p)
    if stale(o, p, *([pcm(d) for d in deps] if mod else [])):
      print(os.path.relpath(p, root)); run(['em++'] + (mod_flags if mod else cflags) + ['-x', 'c++', p, '-c', '-o', o])
    return o
  objs += list(ex.map(lambda p: build_src(p, True), srcs)) + list(ex.map(lambda p: build_src(p, False), plain))

# link
fonts = ['Rosehand/Rosehand-Regular.ttf', 'Rosehand/Rosehand-Bold.ttf', 'JetBrainsMono/JetBrainsMono-Regular.ttf']
link = ['em++'] + common + objs + ['-o', os.path.join(out, 'index.js'), '-sALLOW_MEMORY_GROWTH=1', '-sENVIRONMENT=web',
  '-sEXIT_RUNTIME=0', '-lembind'] + sum((['--preload-file', f'{root}/fonts/{f}@/fonts/{f}'] for f in fonts), [])
if release: link += ['-sASSERTIONS=0', '-Wl,--gc-sections']
link += shlex.split(opts.get('ldflags', ''))
print('link'); run(link)
shutil.copy(os.path.abspath(opts.get('shell', os.path.join(root, 'web/shell.html'))), os.path.join(out, 'index.html'))
for f in ['index.wasm', 'index.js', 'index.data']:
  p = os.path.join(out, f)
  if os.path.exists(p): print(f'{f}: {os.path.getsize(p) / 1024:.0f} KiB')
