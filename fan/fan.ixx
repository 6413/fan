export module fan;

#if defined(FAN_WEB) && !defined(FAN_2D) // a page without the engine: only the gui
  export import fan.web;
#else

export import fan.types;
export import fan.types.vector;
export import fan.types.color;
export import fan.types.matrix;
export import fan.types.fstring;
export import fan.types.bitset;
#if defined(FAN_JSON)
  export import fan.types.json;
#endif
export import fan.math;
export import fan.random;
export import fan.time;
export import fan.print;
export import fan.print.error;
export import fan.io.prompt;
export import fan.utility;
export import fan.memory;
//export import fan.types.masterpiece;
export import fan.io.file;
export import fan.io.directory;

#if defined(FAN_WINDOW)

export import fan.window.input;
export import fan.window.input_common;
export import fan.window;
export import fan.window.input_inject;

export import fan.graphics.image_load;

export import fan.graphics.common_context;

export import fan.graphics.loco;


#if defined(FAN_2D)
  export import fan.graphics.shapes.types;
  export import fan.graphics.shapes;
  export import fan.graphics;
  export import fan.graphics.hot_shape_store;
  export import fan.graphics.scene;
  export import fan.graphics.grid_placer;
  export import fan.graphics.algorithm.raymarch;
  export import fan.graphics.algorithm.chunk_renderer;
  export import fan.tween;
#endif
#if defined(FAN_GUI)
  export import fan.console;
  export import fan.file_dialog;
  export import fan.graphics.gui.types;
  export import fan.graphics.gui.base;
  export import fan.graphics.gui;
  export import fan.graphics.gui.text_logger;
  export import fan.graphics.gui.settings_menu;
#endif
export import fan.texture_pack.tp0;

#endif

#if defined(FAN_FMT)
  export import fan.fmt;
#endif


#if defined(FAN_NETWORK)
  export import fan.network;
  export import fan.network.socket;
#endif

export import fan.event.types;
export import fan.event;

#if defined(FAN_TEST) && defined(FAN_WINDOW)
  export import fan.test;
#endif

#if defined(FAN_AUDIO)
  export import fan.audio;
#endif
#if defined(FAN_AUDIO_STREAM)
  export import fan.audio.stream;
#endif
#if defined(FAN_PHYSICS_2D)
  export import fan.math.intersection;
  export import fan.physics.types;
  export import fan.physics.b2_integration;
  export import fan.graphics.physics_shapes;
  export import fan.physics.vehicle_controller;
#endif

export import fan.process;
export import fan.system.dynamic_library;
export import fan.system.hot_reload;
#if defined(FAN_WINDOW)
export import fan.spatial;

export import fan.noise;
export import fan.ecs;
export import fan.pathfind;


#endif

//export import fan.types.slot_map;

export import fan.types.compile_time_string;
export import fan.types.flat_hash_map;

export import fan.formatter;

#if defined(FAN_GUI)
export import fan.graphics.gui.tilemap_editor.ui;
export import fan.graphics.tilemap_editor.renderer;
export import fan.graphics.gameplay;
export import fan.graphics.gui.inventory_hotbar;
export import fan.graphics.gui.hotbar;
export import fan.graphics.gui.drag_drop;
export import fan.graphics.gameplay.types;
export import fan.graphics.gameplay.items;
export import fan.graphics.gui.gameplay.equipment;
export import fan.graphics.gui.input;
export import fan.graphics.gui.inventory;
#endif

export import fan.crypto;
export import fan.network.crypto;

//#if defined(FAN_REFLECTION)
//  export import fan.reflection;
//  export import fan.rjson;
//#endif

#if defined(FAN_3D)
  export import fan.graphics.fms;
  export import fan.graphics.voxel;
  export import fan.graphics.vulkan.ray_tracing.hardware_renderer;
  export import fan.graphics.vulkan.ray_tracing.gpu_terrain_streamer;
#endif


#if defined(FAN_VIDEO) && !defined(FAN_WEB) // video files. Streams are fan.graphics.video.screen
  export import fan.graphics.video;
#endif

export import fan.compression;
#endif