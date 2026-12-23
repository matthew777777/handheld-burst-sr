// SPDX-License-Identifier: Apache-2.0
const float kB[4] = float[4](0.49867645, 0.22831072, 0.02191031, 0.00044074);   // Gaussian, sigma 0.8 px
#ifdef BLUR_Y
layout(binding = 0) uniform sampler2D src;                 // tr_grey
float blurY(int x, int y) {
    float s = kB[0] * texelFetch(src, ivec2(x, y), 0).x;
    for (int i = 1; i < 4; ++i) s += kB[i] * (texelFetch(src, ivec2(x, max(y - i, 0)), 0).x + texelFetch(src, ivec2(x, min(y + i, pc.h - 1)), 0).x);
    return s;
}
#endif
