// SPDX-License-Identifier: Apache-2.0
// D82 deblur (train/pkn.py sharpen, v3) on a strip of output rows y0 .. y0 + rows: Y' = Y + sum lam_k (I - B)^k Y, lam_k >= 0, kept in the 3x3
// range of Y +- one noise std; brightness only. lam from the trunk's u plus the frames-merged column of the head (train/pkn_export.py).
layout(push_constant) uniform P {
    int W, H, y0, rows;           // output image and strip
    int s, dir, qy0, qrows;       // scale, blur direction, first quad row and rows of the lam region
    int QW, QH, RW, pad;          // quad grid, raw width (W / s)
    float sigma, a, b, lamMax;    // blur sigma, mosaic noise model (b >= floor), lam limit
    float c0, c1, c2, wr0;        // base + slope (mean snr feature - 1) per lam; Rc weights of the head
    float wr1, wr2, pad1, pad2;
} pc;
int rowG(int t) { return clamp(t + pc.y0, 0, pc.H - 1) - pc.y0; }                   // replicate at the image (torch pad "replicate")
int rowL(int t) { return clamp(rowG(t), 0, pc.rows - 1); }
