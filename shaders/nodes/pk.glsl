// SPDX-License-Identifier: Apache-2.0
// D82 KernelNet trunk (train/pkn.py Net, v3; train/pkn_export.py): activations are float planes [channel][row][col] of a strip region.
layout(push_constant) uniform P {
    int inW, inH, outW, outH;     // region sizes (input / output level)
    int inY0, outY0, inHg, cin;   // global first rows, global input rows (image), input channels
    int stride, mode, w0, b0;     // conv: stride 1 / 2, mode 0 = ReLU, 1 = + residual; weight / bias offsets
    int w1, b1, w2, b2;           // tail: mid (w0 b0), out (w1 b1), head without its Rc column (w2 b2)
} pk;
const int CH = 18;
