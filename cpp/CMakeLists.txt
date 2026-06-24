cmake_minimum_required(VERSION 3.14)
project(voice_recognition CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ALSA REQUIRED)

execute_process(
  COMMAND python3 -c "import tensorflow as tf; print(tf.sysconfig.get_lib())"
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE TF_LIB_DIR
)

execute_process(
  COMMAND python3 -c "
import tensorflow as tf
flags = tf.sysconfig.get_compile_flags()
for f in flags:
    print(f)
"
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE TF_COMPILE_FLAGS
)

string(REPLACE "\n" ";" TF_COMPILE_FLAGS_LIST ${TF_COMPILE_FLAGS})

set(SOURCES
  realtime.cpp
  audio_capture.cpp
  ring_buffer.cpp
  preprocess.cpp
  classifier.cpp
)

add_executable(realtime ${SOURCES})
target_compile_options(realtime PRIVATE ${TF_COMPILE_FLAGS_LIST})
target_include_directories(realtime PRIVATE
  ${CMAKE_SOURCE_DIR}
  ${TF_LIB_DIR}/include
  ${ALSA_INCLUDE_DIRS}
)
target_link_libraries(realtime PRIVATE
  ${TF_LIB_DIR}/libtensorflow_cc.so.2
  ${TF_LIB_DIR}/libtensorflow_framework.so.2
  ${ALSA_LIBRARIES}
  dl
  m
  pthread
)
