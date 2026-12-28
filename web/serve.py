#!/usr/bin/env python3
# shows a built page in the browser: web/serve.py folder [port]. Its headers let the page have threads
import http.server, os, shlex, shutil, subprocess, sys, time

class handler_t(http.server.SimpleHTTPRequestHandler):
  def end_headers(self):
    for name, value in [('Cross-Origin-Opener-Policy', 'same-origin'), ('Cross-Origin-Embedder-Policy', 'require-corp'), ('Cache-Control', 'no-store')]:
      self.send_header(name, value)
    super().end_headers()
  def log_message(self, *_): pass

os.chdir(sys.argv[1])
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8123
address = f'http://localhost:{port}/'
try: server = http.server.ThreadingHTTPServer(('127.0.0.1', port), handler_t)
except OSError: server = None # an earlier run still serves this folder, the new page is in it
opening = None
if 'FAN_WEB_NO_OPEN' not in os.environ:
  windows = '/mnt/c/Windows/explorer.exe'
  opener = windows if os.path.exists(windows) else shutil.which('xdg-open')
  show = shlex.join([opener, address]) if opener else ''
  # Windows reaches a server in WSL a moment after it has started, the browser would show an error until then
  curl = '/mnt/c/Windows/System32/curl.exe'
  if opener == windows and os.path.exists(curl):
    show = f'for i in $(seq 50); do {curl} -s -I -o NUL {address} && break; sleep 0.1; done; {show}'
  # beside the server, which has to answer meanwhile
  if show: opening = subprocess.Popen(['sh', '-c', show], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(f'{address}  ' + ('close this window to stop' if server else 'ready, the window of an earlier run shows it. This one closes'), flush=True)
if server:
  try: server.serve_forever()
  except KeyboardInterrupt: pass
else:
  # closed right away this window would take the browser that is being opened with it
  if opening: opening.wait()
  time.sleep(5)
