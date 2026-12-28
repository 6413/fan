# The engine's shaders for the browser: from the same sources as the desktop's (shaders/vulkan) to WGSL, with the Vulkan
# SDK's own tools: glslc, spirv-cross (HLSL) and slangc. build.py --engine runs it, only what changed is made again.
# usage: python3 web/shaders.py outdir. VULKAN_SDK: where the SDK is, else it is looked for
# out: <name>.wgsl by the checksum of the SPIR-V that fan loads (shaders/compile.sh makes it), so fan/web/vulkan/vulkan_web.cpp
# finds the one that belongs to what the engine hands to Vulkan
import concurrent.futures as cf, glob, hashlib, json, os, re, shutil, subprocess, sys, zlib

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
stages = {'.vert': 'vertex', '.frag': 'fragment', '.comp': 'compute'}
left_out = ['ssbo_test', 'line3d', 'rectangle3d', 'rgba_to_yuv420p'] # 3D, and what a page has no use for
push_binding, sampler_shift, texture_binding = 60, 100, 40 # as in vulkan_web.cpp

# a file of the Vulkan SDK, by the names its folder has on Windows and on Linux
def in_sdk(*names):
  for d in [os.environ.get('VULKAN_SDK', '')] + sorted(glob.glob('/mnt/c/VulkanSDK/*') + glob.glob('C:/VulkanSDK/*'), reverse=True) + ['/usr']:
    for n in names:
      if d and os.path.exists(os.path.join(d, n)): return os.path.join(d, n)
  sys.exit(f'{names[0]} not found: a page with the engine needs the Vulkan SDK (VULKAN_SDK: where it is)')
def tool(name): return in_sdk(f'Bin/{name}.exe', f'bin/{name}')
def headers(): return in_sdk('Include/vulkan/vulkan.h', 'include/vulkan/vulkan.h')[:-len('/vulkan/vulkan.h')]

def run(cmd, cwd):
  r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
  if r.returncode: raise RuntimeError(f'{os.path.basename(cmd[0])}: {(r.stdout + r.stderr)[:1500]}')

# A page can't pick from a list of textures while it draws: every textures[...] of a shader is a texture of its own, and the
# first line of the result says where its number is, for vulkan_web.cpp to bind it. p: byte in the push constants,
# i: byte in the instance / size of one
def split_textures(source, path):
  uses = list(dict.fromkeys(re.findall(r'\btextures\[([a-z][^\]]*)\]', source)))
  where, declared = [], ''
  for n, use in enumerate(uses):
    if m := re.fullmatch(r'constants\.(\w+)', use):
      block = re.search(r'push_constant\s*\)\s*uniform\s+constants_t\s*\{(.*?)\}', source, re.S)[1]
      at = 0
      for kind, name in re.findall(r'(\w+)\s+(\w+)\s*;', block):
        size, align = {'uint': (4, 4), 'int': (4, 4), 'float': (4, 4), 'vec2': (8, 8), 'vec4': (16, 16)}[kind]
        at = (at + align - 1) // align * align
        if name == m[1]: where.append(f'p{at}'); break
        at += size
    elif m := re.fullmatch(r'instance_texture_ids\.([xyzw])', use):
      vert = open(path[:-5] + '.vert', encoding='utf8').read()
      ids = re.search(r'instance_texture_ids\s*=\s*uvec4\((.*?)\);', vert)[1]
      words = re.search(r'gl_InstanceIndex\)\s*\*\s*(\d+)u', vert)[1]
      where.append('i' + re.findall(r'u\((\d+)u\)', ids)['xyzw'.index(m[1])] + '/' + str(int(words) * 4))
    if len(where) != n + 1: raise RuntimeError(f'textures[{use}]: only a push constant or instance_texture_ids')
    source = source.replace(f'textures[{use}]', f'web_texture{n}')
    declared += f'layout(set = 0, binding = {texture_binding + n}) uniform sampler2D web_texture{n};\n'
  return re.sub(r'layout\([^)]*\)\s*uniform sampler2D textures\[1024\];', lambda _: declared, source), where

# the gui's, compiled into the program (fan/graphics/gui/core/make_shaders.sh)
def gui_shaders():
  folder = 'fan/graphics/gui/core/'
  header = open(os.path.join(root, folder + 'gui_shaders.h')).read()
  for name, file in {'gui_vertex_spv': 'gui.vert', 'gui_fragment_spv': 'gui.frag', 'gui_fragment_subpixel_spv': 'gui.frag#SUBPIXEL'}.items():
    words = re.search(name + r'\[\] = \{(.*?)\}', header, re.S)[1]
    yield folder + file, b''.join(int(w, 0).to_bytes(4, 'little') for w in re.findall(r'0x[0-9a-fA-F]+|\d+', words))

def translate(path, spv_name, work, out):
  path, _, define = path.partition('#')
  stage, base = stages[path[-5:]], os.path.basename(path)
  source, where = split_textures(open(path, encoding='utf8').read(), path)
  base = define + base
  open(os.path.join(work, base), 'w', encoding='utf8', newline='\n').write(source)
  # by name in their folder: the tools may be Windows programs called from WSL
  run([glslc, '--target-env=vulkan1.2', '-O'] + (['-D' + define] if define else []) + ['-fshader-stage=' + stage, base, '-o', base + '.spv'], work)
  run([cross, base + '.spv', '--hlsl', '--shader-model', '62', '--output', base + '.hlsl'], work)
  hlsl_path = os.path.join(work, base + '.hlsl')
  hlsl = open(hlsl_path).read()
  # the push constants, a buffer with a place of its own
  hlsl = re.sub(r'^(cbuffer \w+)\s*$', rf'\1 : register(b{push_binding})', hlsl, flags=re.M)
  open(hlsl_path, 'w', newline='\n').write(hlsl)
  shifts = sum(([f'-fvk-{k}-shift', str(sampler_shift if k == 's' else 0), '0'] for k in 'tsub'), [])
  run([slangc, base + '.hlsl', '-lang', 'hlsl', '-ignore-capabilities', '-stage', stage, '-entry', 'main', '-target', 'wgsl',
    '-matrix-layout-row-major'] + shifts + ['-o', base + '.wgsl'], work)
  wgsl = open(os.path.join(work, base + '.wgsl')).read()
  formats = {'rgba16f': 'rgba16float', 'rg16f': 'rg16float', 'r32f': 'r32float', 'rgba8': 'rgba8unorm'}
  for binding, format, access in re.findall(r'layout\([^)]*binding\s*=\s*(\d+)\s*,\s*(\w+)\s*\)\s*uniform\s+(\w*)\s*image2D', source):
    wgsl = re.sub(rf'(@binding\({binding}\) @group\(0\) var \w+ : texture_storage_2d<)[^>]*>',
      lambda m: f'{m[1]}{formats[format]}, {"write" if access == "writeonly" else "read_write"}>', wgsl)
  if define == 'SUBPIXEL': # its second colour is how much of the first counts
    result = re.search(r'-> (\w+)', wgsl[wgsl.index('@fragment'):])[1]
    def two(m): return m[0].replace('@location(0)', '@location(0) @blend_src(0)').replace('@location(1)', '@location(0) @blend_src(1)')
    wgsl = 'enable dual_source_blending;\n' + re.sub(rf'struct {result}\s*\{{.*?\}}', two, wgsl, flags=re.S)
  # slangc leaves out that a buffer is atomic
  for buffer in set(re.findall(r'\batomic[A-Z]\w+\(&\((\w+)\[', wgsl)):
    wgsl = re.sub(rf'(var<storage, read_write> {buffer} : array<)(\w+)>', r'\1atomic<\2>>', wgsl)
  # Vulkan lets a picture be read inside an if that differs between pixels, a browser only when told
  if stage == 'fragment': wgsl = 'diagnostic(off, derivative_uniformity);\n' + wgsl
  # Vulkan's up is down there
  if stage == 'vertex': wgsl = re.sub(r'(\w+\.gl_Position\w*) = (\w+);', r'\1 = \2 * vec4<f32>(1.0, -1.0, 1.0, 1.0);', wgsl)
  open(os.path.join(out, spv_name + '.wgsl'), 'w', newline='\n').write(f'// {" ".join(where)}\n{wgsl}')

# what the cksum program prints, as in shaders/spirv.txt
def cksum(data):
  n, length = len(data), b''
  while n: length += bytes([n & 255]); n >>= 8
  crc = 0
  for byte in data + length:
    crc ^= byte << 24
    for _ in range(8): crc = (crc << 1 ^ 0x04c11db7 if crc & 0x80000000 else crc << 1) & 0xffffffff
  return ~crc & 0xffffffff

# A program's own shaders: compiled as shaders/compile.sh does fan's, into own/<name> beside their sources, for the program to
# find. folders: where they are, by the name the program loads them from. Returns their SPIR-V and their lines for spirv.txt
def compile_own(folders, out):
  found, lines, own = {}, '', os.path.join(out, 'own')
  tools = tool('glslc') if folders else ''
  shutil.rmtree(own, ignore_errors=True)
  for name, folder in folders.items():
    for r, _, files in os.walk(folder):
      for f in sorted(files):
        if f[-5:] not in stages: continue
        path = os.path.join(r, f)
        named = name + '/' + os.path.relpath(path, folder).replace(os.sep, '/')
        there = os.path.dirname(os.path.join(own, named))
        os.makedirs(there, exist_ok=True)
        source = open(path, 'rb').read()
        open(os.path.join(there, f), 'wb').write(source)
        try: run([tools, '--target-env=vulkan1.2', '-O', f, '-o', f + '.spv'], there)
        except RuntimeError as e: sys.exit(f'{path}: {e}')
        found[path] = open(os.path.join(there, f + '.spv'), 'rb').read()
        # as old as their source: what has not changed is not linked again
        when = os.stat(path).st_mtime_ns
        for made in (f, f + '.spv'): os.utime(os.path.join(there, made), ns=(when, when))
        lines += f'{cksum(source)} {len(source)} {named}\n'
  return found, lines

def main(out, own={}):
  global glslc, cross, slangc
  listed = [l.split()[2] for l in open(os.path.join(root, 'shaders/spirv.txt')) if not l.startswith('#')]
  listed = {p: open(os.path.join(root, p + '.spv'), 'rb').read() for p in listed if os.path.basename(p)[:-5] not in left_out} | dict(gui_shaders())
  os.makedirs(out, exist_ok=True)
  own_spv, own_lines = compile_own(own, out)
  listed |= own_spv
  made_path = os.path.join(out, 'made.json')
  made = json.load(open(made_path)) if os.path.exists(made_path) else {}
  todo, names = [], {}
  me = open(os.path.abspath(__file__), 'rb').read()
  for p, spv in listed.items():
    name = f'{zlib.crc32(spv):08x}'
    names[p] = [name, hashlib.sha256(me + open(os.path.join(root, p.split('#')[0]), 'rb').read() + spv).hexdigest()]
    if made.get(p) != names[p] or not os.path.exists(os.path.join(out, name + '.wgsl')): todo.append(p)
  if todo:
    glslc, cross, slangc = tool('glslc'), tool('spirv-cross'), tool('slangc')
    work = os.path.join(out, 'work'); os.makedirs(work, exist_ok=True)
    failed = []
    def one(p):
      try: translate(os.path.join(root, p), names[p][0], work, out)
      except Exception as e: failed.append(p); print(f'{p}: {e}')
    with cf.ThreadPoolExecutor(6) as ex: list(ex.map(one, todo))
    shutil.rmtree(work)
    if failed: sys.exit(f'{len(failed)} shaders could not be translated')
    json.dump(names, open(made_path, 'w'))
  print(f'shaders for the browser: {len(todo)} of {len(listed)} translated')
  return own_lines

if __name__ == '__main__': main(os.path.abspath(sys.argv[1]))
