// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <span>
#include <string>

#include "common/types.h"
#include "core/libraries/pad/pad.h"
#include "input/controller.h"

struct SDL_Window;
struct SDL_Gamepad;
union SDL_Event;

namespace Input {
class GameController;
}

namespace Frontend {

enum class WindowSystemType : u8 {
    Headless,
    Windows,
    X11,
    Wayland,
    Metal,
};

struct WindowSystemInfo {
    // Connection to a display server. This is used on X11 and Wayland platforms.
    void* display_connection = nullptr;

    // Render surface. This is a pointer to the native window handle, which depends
    // on the platform. e.g. HWND for Windows, Window for X11. If the surface is
    // set to nullptr, the video backend will run in headless mode.
    void* render_surface = nullptr;

    // Scale of the render surface. For hidpi systems, this will be >1.
    float render_surface_scale = 1.0f;

    // Window system type. Determines which GL context or Vulkan WSI is used.
    WindowSystemType type = WindowSystemType::Headless;
};

class WindowSDL {
    int keyboard_grab = 0;
    std::atomic<bool> hidden{false};
    std::atomic_flag show_asked;

public:
    explicit WindowSDL(s32 width, s32 height, Input::GameControllers* controllers,
                       std::string_view window_title);
    ~WindowSDL();

    s32 GetWidth() const {
        return width;
    }

    s32 GetHeight() const {
        return height;
    }

    bool IsOpen() const {
        return is_open;
    }

    [[nodiscard]] SDL_Window* GetSDLWindow() const {
        return window;
    }

    WindowSystemInfo GetWindowInfo() const {
        return window_info;
    }

    void SetIcon(std::span<const u8> png_data);

    void WaitEvent();
    void InitTimers();

    void RequestKeyboard();
    void ReleaseKeyboard();

    // A game the launcher started opens its window hidden, so the launcher's own screen stays in
    // front while the game boots, and shows it for its first frame. Show asks the main thread,
    // from any thread; the window is hidden until it has been shown there.
    [[nodiscard]] bool IsHidden() const {
        return hidden.load(std::memory_order_acquire);
    }
    void Show();

private:
    // The window's size or fullscreen setting (LAUNCHER_WINDOW_*), after it changed while the
    // game runs
    void FollowWindowSettings(s32 changed);
    // The size setting, once the window isn't fullscreen or maximized: SDL ignores sizes set then
    void ApplyPendingSize();
    void OnResize();
    void OnKeyboardMouseInput(const SDL_Event* event);
    void OnGamepadEvent(const SDL_Event* event);

private:
    s32 width;
    s32 height;
    Input::GameControllers controllers{};
    WindowSystemInfo window_info{};
    SDL_Window* window{};
#ifdef _WIN32
    void* suspend_notification{};
#endif
    bool is_shown{};
    bool is_open{true};
    bool size_pending{};
};

void SetWindowIcon(SDL_Window* window, const std::vector<u8>& png);
#ifdef __APPLE__
// The window's number (its CGWindowID), which other processes know it by; 0 if it has none
u64 WindowNumber(SDL_Window* window);
#endif
void SetDefaultWindowIcon(SDL_Window* window);

} // namespace Frontend
