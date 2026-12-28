# fan

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A C++ library for making 2D games and desktop programs. It draws with Vulkan, runs on Windows and Linux, and can also be built for the browser.

![Engine demo](https://github.com/user-attachments/assets/f37fbf05-5f37-426a-add7-cedfeb869b62)

## A first program

```cpp
import fan;

int main() {
  fan::graphics::engine_t engine;

  // args: position(x,y,z), half_size(w,h), color
  fan::graphics::rectangle_t rect{
    fan::vec3(400.f, 400.f, 0.f),
    fan::vec2(200.f),
    fan::colors::red
  };

  engine.loop([&] {
    // per-frame logic
  });
}
```

This opens a window with a red square in it. Sizes are half sizes, so the square is 400 pixels wide.

## What's in it

- **Drawing:** sprites, rectangles, circles, lines, particles and more, with depth sorting, batching and lighting
- **GUI:** windows, buttons, text fields, tables, graphs and a text editor. It's fan's own, no other gui library is needed
- **Physics:** 2D physics built on Box2D, with shapes that follow their bodies
- **Images:** PNG, JPEG, WebP, GIF, BMP, TGA, PSD, HDR, PIC and PNM
- **Audio:** plays [SAC](https://github.com/7244/SAC-container) files
- **Also:** networking, video, JSON, 3D models and a tilemap editor

Most parts can be switched off, so a small program doesn't have to build all of them.

## Building

You need a compiler with C++23 modules: Clang 20 or newer, a recent GCC, or Visual Studio. The build script also needs [xmake](https://xmake.io) 3.0.8 and Ninja 1.11.1, or newer.

### Linux

```sh
git clone https://github.com/6413/fan.git
cd fan
./apt_install.sh      # system packages, only for distros that use apt
./install.sh          # the other libraries, into third_party/fan
./compile_main.sh     # builds the engine demo as a.exe
```

To build your own program, give its file:

```sh
./compile_main.sh --2d --release --main my_game.cpp
```

`--2d` picks the parts to build. Add `--gcc` to use GCC instead of Clang. `./compile_main.sh --help` lists the rest.

### Windows

Use Visual Studio, or run `./compile_main.sh --g++` in an MSYS2/MinGW shell. The libraries fan uses have to be installed separately, there is no install script for Windows yet.

### Browser

The same code runs in browsers that have WebGPU. See [web/README.md](web/README.md).

## More examples

### Moving a circle with the keyboard

Shapes drawn inside the loop last for one frame.

```cpp
import fan;

int main() {
  fan::graphics::engine_t engine;
  fan::vec2 pos = engine.viewport_get_size() / 2.f;

  engine.loop([&] {
    pos += engine.get_input_vector(400.f) * engine.get_delta_time();

    // immediate shapes auto-manage lifetime and draw for one frame
    // args: position(x, y, z), radius, color
    fan::graphics::circle(pos, 30.f, fan::colors::aqua);
  });
}
```

### Physics

A box falls on the ground, and a click makes it jump.

```cpp
import fan;

int main() {
  fan::graphics::engine_t engine;
  engine.update_physics(true);
  auto& physics_ctx = engine.get_physics_context();

  // static ground body
  fan::physics::body_id_t ground_body_id = physics_ctx.create_rectangle(
    fan::vec2(400.f, 700.f),
    fan::vec2(400.f, 20.f)
  );

  // visual rectangle natively synced to a dynamic box2d body
  fan::graphics::physics::rectangle_t box{{
    .position = fan::vec3(400.f, 100.f, 0.f),
    .size = fan::vec2(30.f),
    .color = fan::colors::orange,
    .body_type = fan::physics::body_type_e::dynamic_body
  }};

  engine.loop([&] {
    if (engine.is_mouse_clicked()) {
      box.apply_linear_impulse_center(fan::vec2(0.f, -800.f));
    }
  });
}
```

### GUI and a camera that follows the player

```cpp
import fan;

int main() {
  fan::graphics::engine_t engine;
  fan::graphics::sprite_t player{
    fan::vec3(0.f),
    fan::vec2(32.f),
    "player.png"
  };

  engine.loop([&] {
    if (auto gui_wnd = fan::graphics::gui::window("Settings")) {
      fan::graphics::gui::text("Use WASD to move.");
    }

    fan::vec2 player_pos = player.get_position();
    fan::vec2 new_player_pos = player_pos + engine.get_input_vector(300.f) * engine.get_delta_time();
    player.set_position(new_player_pos);
    // args: pos, dt
    engine.camera_set_target(new_player_pos, 5.f);
  });
}
```

There are more in [examples](examples). [fan_guide.md](fan_guide.md) goes through the library in detail.

## Sharing your program

`export.py` copies your program and the images and shaders it needs into one folder:

```sh
python export.py my_game.exe my_game_folder
```

On Windows you can also drag the exe onto `export.bat`. On Linux there is `./export.sh`. If the folder already has something in it, you are asked before it's cleared. `--force` skips the question.

## Screenshots

[Scenery](examples/graphics/random/scenery/main.cpp)

![Scenery](https://github.com/user-attachments/assets/083bf9d6-396e-4d5e-9a5b-e73623984376)

A game made with fan

![Game](https://github.com/6413/fan/assets/56801084/973f2fa6-fcd7-4b6a-b66b-b92eefae9bba)

Console

![Console](https://github.com/user-attachments/assets/0e157c6c-7243-4828-8a94-4efe6397ebd3)

![Console output](https://github.com/user-attachments/assets/fdb8ae2e-0c76-49bf-9ee4-088a1a582945)

[Tilemap editor](examples/graphics/gui/tilemap_editor.cpp)

![Tilemap editor](https://github.com/user-attachments/assets/623dacea-93b6-46e3-bd47-0a4b916c9aa9)

[Particle editor](examples/graphics/gui/particle_editor.cpp)

![Particle editor](https://github.com/user-attachments/assets/1b323519-50e4-4dd0-9012-b6b1fc18df40)

![Particle editor](https://github.com/user-attachments/assets/4b7f863b-449b-433e-ba23-244acf28de07)

<details>
<summary>Older versions of the tilemap editor</summary>

![Older tilemap editor](https://github.com/user-attachments/assets/3d1b82d1-63d2-40d5-b3da-07821232ee0d)

![Older tilemap editor](https://github.com/6413/fan/assets/56801084/b41e7417-04fb-4d7f-be6a-2e13379cf521)

</details>

## License

fan is under the MIT License. Some of the libraries it uses have their own licenses, see [LICENSE](LICENSE).
