#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#include "stb_image.h"
#include "webp/encode.h"

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "Usage: %s <input.png|jpg> <output.webp> [quality=82]\n", argv[0]);
        return 2;
    }
    const char *in_path = argv[1];
    const char *out_path = argv[2];
    float quality = (argc == 4) ? (float)atof(argv[3]) : 82.0f;
    if (quality < 1.0f) quality = 1.0f;
    if (quality > 100.0f) quality = 100.0f;

    int w = 0, h = 0, ch = 0;
    unsigned char *rgb = stbi_load(in_path, &w, &h, &ch, 3);
    if (!rgb) {
        fprintf(stderr, "Failed to load %s: %s\n", in_path, stbi_failure_reason());
        return 1;
    }
    uint8_t *out = NULL;
    size_t out_size = WebPEncodeRGB(rgb, w, h, w * 3, quality, &out);
    stbi_image_free(rgb);
    if (out_size == 0 || !out) {
        fprintf(stderr, "WebPEncodeRGB failed (%dx%d)\n", w, h);
        return 1;
    }
    FILE *f = fopen(out_path, "wb");
    if (!f) {
        WebPFree(out);
        perror("fopen output");
        return 1;
    }
    size_t written = fwrite(out, 1, out_size, f);
    fclose(f);
    WebPFree(out);
    if (written != out_size) {
        fprintf(stderr, "Short write\n");
        return 1;
    }
    printf("%dx%d %zu\n", w, h, out_size);
    return 0;
}
