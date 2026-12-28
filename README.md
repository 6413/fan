# fan

A C++ library for making 2D games and desktop programs on Windows, Linux and the web.

![A forest at sunset, drawn with fan](https://github.com/user-attachments/assets/083bf9d6-396e-4d5e-9a5b-e73623984376)

**[Try it in your browser](https://6413.github.io/fan/)**: watch a cart learn to balance two rods, live. fan draws
the page and [the code](examples/graphics/2D/double_pendulum.cpp) is one file. Your browser needs WebGPU.

[Example](#example) · [Building](#building) · [Made with fan](#made-with-fan) · [Guide](fan_guide.md) · [License](#license)

## Features

- **2D drawing** with Vulkan: sprites, shapes, particles, lighting and shadows
- **GUI** built in: windows, buttons, text fields, tables, graphs and a text editor
- **Physics** with Box2D: collisions, sensors, ray casts, and shapes that follow their bodies
- **Editors** for tilemaps and particles
- **Audio, video, networking and JSON**
- **Runs in the browser** from the same code, with WebGPU

You choose which parts to build.

> fan is still changing, so a new version can break older code.

## Example

A circle you move with the keyboard:

```cpp
import fan;

int main() {
  fan::graphics::engine_t engine;
  fan::vec2 position = engine.viewport_get_size() / 2.f;

  engine.loop([&] {
    // WASD moves it, 400 pixels a second
    position += engine.get_input_vector(400.f) * engine.get_delta_time();
    fan::graphics::circle(position, 30.f, fan::colors::aqua);
  });
}
```

What you draw inside the loop is there for one frame. To keep something, make it an object:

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

<details>
<summary><b>Physics:</b> a box that falls, and jumps when you click</summary>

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

</details>

<details>
<summary><b>GUI and camera:</b> a window, and a camera that follows the player</summary>

```cpp
import fan;

int main() {
  fan::graphics::engine_t engine;
  fan::graphics::sprite_t player{
    fan::vec3(0.f),
    fan::vec2(32.f),
    "images/tire.webp"
  };
  // the camera follows the player, 5 is how fast
  engine.camera_set_target(player, 5.f);

  engine.loop([&] {
    if (auto window = fan::graphics::gui::window("Settings")) {
      fan::graphics::gui::text("Use WASD to move.");
    }

    fan::vec2 position = player.get_position();
    position += engine.get_input_vector(300.f) * engine.get_delta_time();
    player.set_position(position);
  });
}
```

</details>

There are more in [examples](examples), and [fan_guide.md](fan_guide.md) explains each part.

## Building

fan uses C++23 modules, so it needs a new compiler: Clang 20, a recent GCC, or Visual Studio.

### Linux

You also need [xmake](https://xmake.io) 3.0.8 and Ninja 1.11.1, or newer.

```sh
git clone https://github.com/6413/fan.git
cd fan
./apt_install.sh    # system packages, only if your distro uses apt
./install.sh        # other libraries, into third_party/fan
./compile_main.sh   # builds the engine demo
./a.exe
```

Your own program:

```sh
./compile_main.sh --2d --release --main my_game.cpp
```

`./compile_main.sh --help` lists the other options.

### Windows

Use Visual Studio, or run `./compile_main.sh --g++` in an MSYS2 shell. There is no install script for the libraries yet, you have to install them yourself.

### Browser

See [web/README.md](web/README.md).

### Sharing your program

This copies the program with the images and shaders it uses into one folder:

```sh
python export.py my_game.exe my_game_folder
```

## Made with fan

<table>
  <tr>
    <td width="50%"><img src="https://github.com/6413/fan/assets/56801084/973f2fa6-fcd7-4b6a-b66b-b92eefae9bba" alt="A side-scrolling game at night"><br>A game with lights and particles</td>
    <td width="50%"><img src="https://github.com/user-attachments/assets/1b323519-50e4-4dd0-9012-b6b1fc18df40" alt="Particle editor"><br><a href="examples/graphics/gui/particle_editor.cpp">Particle editor</a></td>
  </tr>
  <tr>
    <td width="50%"><img src="https://github.com/user-attachments/assets/623dacea-93b6-46e3-bd47-0a4b916c9aa9" alt="Tilemap editor"><br><a href="examples/graphics/gui/tilemap_editor.cpp">Tilemap editor</a></td>
    <td width="50%"><img src="https://github.com/user-attachments/assets/fdb8ae2e-0c76-49bf-9ee4-088a1a582945" alt="A ray of light bouncing between shapes"><br>Reflecting mirrors, in the <a href="examples/engine_demos/engine_demo.cpp">engine demo</a></td>
  </tr>
</table>

The picture at the top is the [scenery example](examples/graphics/random/scenery/main.cpp).

<details>
<summary>Older pictures</summary>

![Engine demo](https://github.com/user-attachments/assets/f37fbf05-5f37-426a-add7-cedfeb869b62)
![Console](https://github.com/user-attachments/assets/0e157c6c-7243-4828-8a94-4efe6397ebd3)
![Particles](https://github.com/user-attachments/assets/4b7f863b-449b-433e-ba23-244acf28de07)
![Older tilemap editor](https://github.com/user-attachments/assets/3d1b82d1-63d2-40d5-b3da-07821232ee0d)
![Older tilemap editor](https://github.com/6413/fan/assets/56801084/b41e7417-04fb-4d7f-be6a-2e13379cf521)

</details>

## License

MIT, see [LICENSE](LICENSE). The libraries fan uses have their own licenses.
