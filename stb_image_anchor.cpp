// C9 P3 -- STB_IMAGE_IMPLEMENTATION anchor for rynx-treegen.
// The Graphics library has its own anchor (image.cpp); treegen doesn't link
// Graphics, so it needs its own for embedded PNG/atlas decoding.
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
