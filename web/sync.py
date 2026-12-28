#!/usr/bin/env python3
# makes folders in one place like those in another, only what has changed is copied: web/sync.py from to folder...
import os, shutil, sys

def files(folder):
  found = {}
  for entry in os.scandir(folder) if os.path.isdir(folder) else []:
    if entry.is_dir(): found.update({f'{entry.name}/{name}': info for name, info in files(entry.path).items()})
    else: found[entry.name] = (entry.stat().st_size, entry.stat().st_mtime_ns // 1000)
  return found

source, target, *folders = sys.argv[1:]
for folder in folders:
  new, old = files(f'{source}/{folder}'), files(f'{target}/{folder}')
  for name in old.keys() - new.keys(): os.remove(f'{target}/{folder}/{name}')
  for name in new:
    if new[name] == old.get(name): continue
    os.makedirs(os.path.dirname(f'{target}/{folder}/{name}'), exist_ok=True)
    shutil.copy2(f'{source}/{folder}/{name}', f'{target}/{folder}/{name}')
