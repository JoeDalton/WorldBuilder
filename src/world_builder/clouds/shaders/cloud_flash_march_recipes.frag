#version 330
// Lightning's flashes in the clouds, shaded through their density
// (cloud_flash_pass.glsl), the recipe genera's density with them.
#define CLOUD_RECIPES
#define CLOUD_FLASH_PASS
#pragma include "cloud_march.glsl"
#pragma include "cloud_flash_pass.glsl"
