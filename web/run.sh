#!/bin/bash
# builds a program as a page and shows it in the browser. On Windows web/run.bat starts this in WSL
# usage: web/run.sh program.cpp [web/build.py options], or a Visual Studio project in place of the .cpp
# A line in the program can hold options of its own, its folders are seen from fan's folder:
#   // web: --data=images@/data/images --release --fast
# or, for a program that is not in fan, from the folder --folder names, seen from the program:
#   // web: --folder=../.. --data=maps@/data/maps --shaders=custom_shaders
# The page is built in a copy of fan (FAN_WEB_DIR), where web/setup.sh, openssl.sh, opus.sh and box2d.sh have run once
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
copy=${FAN_WEB_DIR:-$HOME/webbuild/fan}
app=$1; shift
[[ $app == ?:* ]] && app=$(wslpath -u "$app")
app=$(realpath "$app")
# Visual Studio gives the project when no file is open: its .cpp with a "// web:" line, or the only one that is not fan's
if [[ $app == *.vcxproj ]]; then
  project=$app; found=()
  while read -r f; do
    f=$(realpath -m "$(dirname "$project")/${f//\\//}")
    [[ -f $f && $f != "$here"/fan/* ]] && found+=("$f")
  done < <(grep -oP 'ClCompile Include="\K[^"$]+\.cpp(?=")' "$project")
  with_line=$(grep -l '^// web:' "${found[@]}" /dev/null | head -1)
  app=${with_line:-${found[0]}}
  [[ -n $with_line || ${#found[@]} == 1 ]] || { echo "open the program's .cpp first: $project has ${#found[@]} and none has a \"// web:\" line"; exit 1; }
  echo "running $app"
fi
# another file of the program is open (a .h, a .cpp without main): its .cpp with a "// web:" line is in one of the folders
# above. A file that has none there, one of fan's: the program that ran last
last=$copy/build/run_last
if [[ $app != *.cpp ]] || ! grep -qE '^// web:|\bmain *\(' "$app"; then
  opened=$app; app=; dir=$opened; [[ -d $dir ]] || dir=$(dirname "$dir")
  while [[ -z $app && $dir != / ]]; do
    app=$(grep -l '^// web:' "$dir"/*.cpp /dev/null 2> /dev/null | head -1) || true
    dir=$(dirname "$dir")
  done
  [[ -n $app || ! -f $last ]] || app=$(< "$last")
  [[ -f $app ]] || { echo "no program found for $opened: open its .cpp, the one with main"; exit 1; }
  echo "running $app"
fi
[[ -d $copy/third_party/fan/emsdk ]] || { echo "no $copy: copy fan there and run web/setup.sh, openssl.sh, opus.sh and box2d.sh in it"; exit 1; }

if [[ $here != "$copy" ]]; then
  python3 "$here/web/sync.py" "$here" "$copy" fan shaders fonts icons web
fi
mkdir -p "$copy/build"; echo "$app" > "$last"
source "$copy/third_party/fan/emsdk/emsdk_env.sh" 2> /dev/null

read -ra own <<< "$(sed -n 's|^// web: *||p' "$app" | head -1 | tr -d '\r')"
data=$here/icons@/data/icons; options=(); flags=; folder=$here
for o in "${own[@]}" "$@"; do
  case $o in
    --data=*) data+=,${o#--data=};;
    --folder=*) folder=$(realpath "$(dirname "$app")/${o#--folder=}");;
    --title=*|--args=*|--fonts=*|--shaders=*|--jobs=*) options+=("$o");;
    *) options+=("$o"); flags+=" $o";;
  esac
done
# one folder for all programs with the same options: the engine is compiled only once
out=$copy/build/run$(tr -c 'a-zA-Z0-9\n' _ <<< "$flags")
page=$copy/build/run_page
cd "$folder"
nice -n 19 python3 -u "$copy/web/build.py" "$app" --engine --physics --title="$(basename "$app" .cpp)" "${options[@]}" --data="$data" --out="$out" |
  grep --line-buffered -vE '^fan[./]|^$'
[[ ${PIPESTATUS[0]} == 0 ]] || { echo "the build failed"; exit 1; }
mkdir -p "$page"; rm -f "$page"/*; cp "$out"/index.* "$page/"

[[ -n $FAN_WEB_ONLY_BUILD ]] && exit
exec python3 "$copy/web/serve.py" "$page"
