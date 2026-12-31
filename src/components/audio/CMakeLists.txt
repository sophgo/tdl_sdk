project(audio)

include_directories(
    ${REPO_DIR}/include/framework
    ${REPO_DIR}/include/components
    ${REPO_DIR}/include/components/audio
    ${CMAKE_CURRENT_SOURCE_DIR}/
)

file(GLOB_RECURSE SRC_AUDIO_FILES_CUR ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
list(REMOVE_ITEM SRC_AUDIO_FILES_CUR ${CMAKE_CURRENT_SOURCE_DIR}/speaker_library.cpp)

add_library(${PROJECT_NAME} OBJECT ${SRC_AUDIO_FILES_CUR})

# pure-logic speaker library, linked into tdl_core (no middleware dependency)
add_library(speaker_library OBJECT ${CMAKE_CURRENT_SOURCE_DIR}/speaker_library.cpp)
