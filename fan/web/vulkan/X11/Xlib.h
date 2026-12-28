// vulkan.h wants these on Linux. The browser has no X11, its windows are fan/web/engine/glfw_web.cpp
#pragma once
typedef struct _XDisplay Display;
typedef unsigned long Window;
typedef unsigned long VisualID;
