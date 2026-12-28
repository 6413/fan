// A program with threads needs the page's memory shared, and a browser only does that for a page that came with two
// headers. web_relay sends them. A plain file server (GitHub Pages) can't, so with web/build.py --static this file is
// put beside the page: the browser runs it between the page and the server, and it adds them
addEventListener('install', () => skipWaiting());
addEventListener('activate', e => e.waitUntil(clients.claim()));
addEventListener('fetch', e => {
  const r = e.request;
  if (r.cache == 'only-if-cached' && r.mode != 'same-origin') return;
  // the page itself is asked for anew each time: a new version shows with a normal reload
  e.respondWith((r.mode == 'navigate' ? fetch(r.url, { cache: 'no-cache', credentials: 'same-origin' }) : fetch(r)).then(came => {
    if (!came.status || came.type == 'opaqueredirect') return came;
    const headers = new Headers(came.headers);
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
    headers.set('Cross-Origin-Resource-Policy', 'same-origin');
    const empty = [204, 205, 304].includes(came.status);
    return new Response(empty ? null : came.body, { status: came.status, statusText: came.statusText, headers });
  }));
});
