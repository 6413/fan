// `import fan;` for a program built for the browser with the engine (web/build.py --engine): the names it has on the
// desktop, without what a page can't do
export module fan;

export import fan.types;
export import fan.types.vector;
export import fan.types.color;
export import fan.types.matrix;
export import fan.types.fstring;
export import fan.types.json;
export import fan.types.compile_time_string;
export import fan.math;
export import fan.random;
export import fan.time;
export import fan.print;
export import fan.print.error;
export import fan.utility;
export import fan.memory;
export import fan.io.file;
export import fan.io.directory;
export import fan.formatter;
export import fan.fmt;
export import fan.window.input;
export import fan.window.input_common;
export import fan.window;
export import fan.window.input_inject;
export import fan.graphics.image_load;
export import fan.graphics.common_context;
export import fan.graphics.loco;
export import fan.graphics.shapes;
export import fan.graphics;
export import fan.console;
export import fan.file_dialog;
export import fan.graphics.gui.types;
export import fan.graphics.gui.base;
export import fan.graphics.gui;
export import fan.graphics.gui.text_logger;
export import fan.graphics.gui.settings_menu;
export import fan.event.types;
export import fan.event;
export import fan.crypto;
export import fan.compression;
#if defined(FAN_NETWORK)
  export import fan.network;
  export import fan.network.crypto;
#endif
#if defined(FAN_AUDIO_STREAM)
  export import fan.audio.stream;
#endif
