// --engine: the program runs in /data. What it writes there (its settings, for one) is kept by the browser, for this
// site, and is there again on the next visit. The files that came with the page are in /data too: those are not kept,
// a new version of the page brings new ones
(() => {
  if (typeof document == 'undefined') return; // a thread, it has no file system of its own
  // what follows the # in the address is the program's last argument, a new one starts it again
  if (location.hash.length > 1) Module.arguments.push(location.hash);
  addEventListener('hashchange', () => location.reload());
  Module.preInit = [].concat(Module.preInit ?? [], () => {
    const came = Module.fanCameWithPage ?? [];
    const own = path => !came.some(f => path == f || path.startsWith(f + '/'));
    const local = IDBFS.getLocalSet;
    IDBFS.getLocalSet = (mount, done) => local(mount, (error, set) => {
      if (set) for (const path of Object.keys(set.entries)) if (!own(path)) delete set.entries[path];
      done(error, set);
    });
    FS.mkdirTree('/data');
    FS.mount(IDBFS, { autoPersist: true }, '/data');
    FS.chdir('/data');
    addRunDependency('saved files');
    FS.syncfs(true, error => {
      // a private window may not have a place to keep them: the program goes on without
      if (error) console.warn('saved files: ' + error);
      removeRunDependency('saved files');
    });
  });
})();
