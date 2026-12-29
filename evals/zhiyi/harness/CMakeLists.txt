cmake_minimum_required(VERSION 3.20)
project(zhiyi_eval_harness CXX)

# Builds against an already-configured zhiyi_ime build tree. Pass:
#   -DCXXIME_SRC=<evals/zhiyi/engine/src>   engine sources (for include dirs)
#   -DCXXIME_BUILD=<evals/zhiyi/engine/build>  engine build (for cxxime-engine.lib)
# Paths may be given as -D or via environment; both default under evals/zhiyi/engine.

if(NOT CXXIME_SRC)
  get_filename_component(HARNESS_DIR "${CMAKE_CURRENT_SOURCE_DIR}" ABSOLUTE)
  set(CXXIME_SRC "${HARNESS_DIR}/../engine/src")
  set(CXXIME_BUILD "${HARNESS_DIR}/../engine/build")
endif()
get_filename_component(CXXIME_SRC "${CXXIME_SRC}" ABSOLUTE)
get_filename_component(CXXIME_BUILD "${CXXIME_BUILD}" ABSOLUTE)
file(TO_CMAKE_PATH "${CXXIME_SRC}" CXXIME_SRC)
file(TO_CMAKE_PATH "${CXXIME_BUILD}" CXXIME_BUILD)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(MSVC)
  add_compile_options(/utf-8 /DNOMINMAX /D_WIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS)
  # Match the engine: static VC++ runtime (/MT), see zhiyi_ime CMakeLists.txt
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

add_executable(zhiyi_eval_harness zhiyi_eval_harness.cc)

target_include_directories(zhiyi_eval_harness PRIVATE
  "${CXXIME_SRC}/engine/include"
  "${CXXIME_SRC}/engine/src"
  "${CXXIME_SRC}/shared/include"
  "${CXXIME_SRC}/third_party"
  "${CXXIME_SRC}/third_party/onnxruntime/include"
  "${CXXIME_BUILD}/generated/include"
)

# The engine's static lib and what it links against (mirrors engine/CMakeLists.txt).
find_library(CXXIME_ENGINE_LIB NAMES cxxime-engine PATHS "${CXXIME_BUILD}/engine" "${CXXIME_BUILD}/engine/Release" NO_DEFAULT_PATH)
if(NOT CXXIME_ENGINE_LIB)
  message(FATAL_ERROR "cxxime-engine.lib not found under ${CXXIME_BUILD}/engine; build the engine first")
endif()
target_link_libraries(zhiyi_eval_harness PRIVATE "${CXXIME_ENGINE_LIB}")

# Libraries the engine depends on; pulled from the engine's own build tree.
foreach(lib cxxime-shared sqlite3 miniz)
  find_library(L_${lib} NAMES ${lib} PATHS "${CXXIME_BUILD}" NO_DEFAULT_PATH PATH_SUFFIXES "shared" "third_party" "third_party/*" "Release")
  if(L_${lib})
    target_link_libraries(zhiyi_eval_harness PRIVATE "${L_${lib}}")
  endif()
endforeach()
target_link_libraries(zhiyi_eval_harness PRIVATE bcrypt winhttp ws2_32 delayimp)

# ONNX Runtime import lib + delay-load (as the engine does).
find_library(ORT_LIB NAMES onnxruntime PATHS "${CXXIME_SRC}/third_party/onnxruntime/lib" NO_DEFAULT_PATH)
if(ORT_LIB)
  target_link_libraries(zhiyi_eval_harness PRIVATE "${ORT_LIB}")
  target_link_options(zhiyi_eval_harness PRIVATE "/DELAYLOAD:onnxruntime.dll")
endif()
