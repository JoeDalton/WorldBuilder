#version 330
// Lightning's flashes in the clouds, shaded through their density
// (cloud_flash_pass.glsl): cloud_march.glsl's fields without its main.
#define CLOUD_FLASH_PASS
#pragma include "cloud_march.glsl"
#pragma include "cloud_flash_pass.glsl"
