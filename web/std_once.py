# libc++'s std module exports some names from more than one of its parts (std::remove from <algorithm> and <cstdio>,
# std::move, std::abs...). emsdk 4.0.1's clang goes round in circles forever when such a name comes through more than
# one module. One using-declaration already covers every overload, all the headers are included before them: the
# later ones are taken out.
#   std_once.py <the std_module folder>
import glob, os, re, sys

folder = sys.argv[1]
seen, taken = set(), 0
for path in sorted(glob.glob(os.path.join(folder, 'std', '*.inc'))):
  lines = open(path, encoding='utf8').read().split('\n')
  out, namespaces, conditions = [], [], 0
  for line in lines:
    s = line.strip()
    if re.match(r'#\s*if', s): conditions += 1
    elif re.match(r'#\s*endif', s): conditions -= 1
    m = re.match(r'(?:export )?(?:inline )?namespace ([\w:]+) \{', s)
    if m: namespaces.append(m.group(1))
    elif s.startswith('}') and namespaces: namespaces.pop()
    m = re.match(r'using std::(\w+)(?: _LIBCPP_USING_IF_EXISTS)?;', s)
    # those under a condition stay: which one is there depends on it
    if m and namespaces == ['std'] and not conditions and m.group(1) != 'operator':
      if m.group(1) in seen:
        taken += 1
        continue
      seen.add(m.group(1))
    out.append(line)
  new = '\n'.join(out)
  if new != '\n'.join(lines): open(path, 'w', encoding='utf8').write(new)
print(taken, 'repeated names taken out of the std module')
if taken: os.utime(os.path.join(folder, 'std.cppm')) # so that it is built again
