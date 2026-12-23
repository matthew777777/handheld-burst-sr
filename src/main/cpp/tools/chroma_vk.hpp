// SPDX-License-Identifier: Apache-2.0
// D66 / D66b on the GPU (shaders cd_*.comp): colour noise after the merge, guided by green, limited to noise-sized changes; a wide pass
// where few frames merged, then a fine pass. Runs on the finished image in horizontal strips with a halo, so memory stays small.
#pragma once
#include "gpu.hpp"
#include "pixels.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace mfsrv2 {

struct ChromaPush {  // shaders/nodes/cd.glsl
    int32_t W, H, y0, rows, radius, dir, s, stage;
    float a[3], b[3];
    float wbR, wbB, strength, limit, wideFrames, noisyLo, noisyHi;
    float om[3];   // D80
    float sigA, sigB;   // D81
    int32_t rel;        // D84: colour relative to brightness
};

class ChromaDenoiser {
public:
    static constexpr int kWide = 10, kFine = 3, kStrip = 256;   // radii in raw px (x s); strip core rows
    static constexpr float kStrength = 2.0f, kWideLimit = 3.0f, kFineLimit = 1.5f, kWideFrames = 3.0f, kNoisyLo = 0.05f, kNoisyHi = 0.25f;
    double ms = 0;
    std::map<std::string, double> passMs;   // GPU ms per pass (where timestamps work)

    // D80 (single.py base_weights): weights of the brightness base, inverse noise variance at the image's mean levels, green >= 0.5.
    static void baseWeights(const Pixels& rgb, const float a[3], const float b[3], float wbR, float wbB, float om[3]) {
        if (std::getenv("MFSRV2_CD_GREEN_BASE")) { om[0] = 0, om[1] = 1, om[2] = 0; return; }
        double m[3] = {0, 0, 0};
        const size_t n = rgb.size() / 3;
        constexpr size_t kPart = 4096;
        float t[3 * kPart];
        for (size_t o = 0; o < n; o += kPart) {
            const size_t c = std::min(kPart, n - o);
            toFloat(t, &rgb.v[3 * o], 3 * c);
            float u[3] = {0, 0, 0};
            for (size_t i = 0; i < c; ++i) u[0] += t[3 * i], u[1] += t[3 * i + 1], u[2] += t[3 * i + 2];
            for (int k = 0; k < 3; ++k) m[k] += u[k];
        }
        const double k[3] = {wbR, 1.0, wbB}, h[3] = {1.0, 0.5, 1.0};
        double v[3], vmax = 0, iv[3], sum = 0;
        for (int c = 0; c < 3; ++c) v[c] = k[c] * k[c] * (a[c] * std::max(m[c] / std::max<size_t>(n, 1), 0.0) + b[c]) * h[c], vmax = std::max(vmax, v[c]);
        for (int c = 0; c < 3; ++c) iv[c] = 1.0 / std::max(v[c], 1e-3 * vmax + 1e-20), sum += iv[c];
        for (int c = 0; c < 3; ++c) om[c] = (float)(iv[c] / sum);
        if (om[1] < 0.5f) { const float f = 0.5f / (1.0f - om[1]); om[0] *= f, om[2] *= f, om[1] = 0.5f; }
    }

    // rgb: (OH x OW x 3) output, modified in place. Rc: (OH / s) x (OW / s). a, b: noise model per channel; wb: R and B gains.
    // D81 (single.py diff_lowpass): wbR R - G, wbB B - G low-passed (sigma 0.6 s) where colour is smooth, before the colour denoise.
    static constexpr float kDiffSigma = 0.6f, kEdgeSigma = 0.7f, kEdgeNorm = 2.0f, kEdgeBlur = 1.0f;
    void diffLowpass(Gpu& g, Pixels& rgb, int OW, int OH, int s, float wbR, float wbB) {
        ChromaPush p{};
        p.W = OW, p.H = OH, p.s = s, p.wbR = wbR, p.wbB = wbB;
        auto rad = [&](float sg) { return (int)(4.0f * sg * s + 0.5f); };
        const int reach = rad(kEdgeSigma) + rad(kEdgeNorm) + 1 + rad(kEdgeBlur);    // e at a core row needs q2 and q this far away
        const int halo = (std::max(reach, rad(kDiffSigma)) + s) / s * s, maxRows = kStrip + 2 * halo;
        auto tex = [&](const char* n) { return g.img(OW, maxRows, VK_FORMAT_R32G32B32A32_SFLOAT, n); };
        auto t0 = tex("dl t0"), t1 = tex("dl t1"), t2 = tex("dl t2"), t3 = tex("dl t3"), t4 = tex("dl t4");
        auto io = g.buf((size_t)maxRows * OW * 3, "dl rgb");
        for (int c0 = 0; c0 < OH; c0 += kStrip) {
            const int c1 = std::min(c0 + kStrip, OH), y0 = std::max(c0 - halo, 0) / s * s, y1 = std::min(c1 + halo, OH);
            p.y0 = y0, p.rows = y1 - y0;
            rgb.put(*io, (size_t)y0 * OW * 3, (size_t)p.rows * OW * 3);
            Sequence q(g.ctx);
            q.begin();
            const uint32_t gx = (uint32_t)(OW + 7) / 8, gy = (uint32_t)(p.rows + 7) / 8;
            auto go = [&](const char* sh, const std::vector<Res>& rs, ChromaPush pp) { q.beginScope(sh), q.dispatch(g.pipe(sh, rs, sizeof(ChromaPush)), rs, &pp, gx, gy), q.endScope(), q.barrier(); };
            auto st = [](auto& t) { return Res{t.get(), Res::kStore}; };
            auto nr = [](auto& t) { return Res{t.get(), Res::kNearest}; };
            auto gs = [&](auto& in, auto& out, int dir, float a, float b) { ChromaPush pp = p; pp.dir = dir, pp.sigA = a * s, pp.sigB = b * s; go("dl_gauss", {nr(in), st(out)}, pp); };
            go("dl_prep", {io.get(), st(t0)}, p);
            gs(t0, t1, 0, kEdgeSigma, kDiffSigma), gs(t1, t2, 1, kEdgeSigma, kDiffSigma);    // t2: q (.xy), blurred differences (.zw)
            gs(t2, t1, 0, kEdgeNorm, 0), gs(t1, t3, 1, kEdgeNorm, 0);                       // t3.xy: q blurred 2 s
            go("dl_edge", {nr(t2), nr(t3), st(t4)}, p);
            gs(t4, t1, 0, kEdgeBlur, 0), gs(t1, t3, 1, kEdgeBlur, 0);                       // t3.x: e blurred 1 s
            go("dl_final", {io.get(), nr(t2), nr(t3)}, p);
            q.end();
            ms += q.submitAndWait();
            for (auto& t : q.scopeTimes()) passMs[std::string("dl:") + t.first] += t.second;
            rgb.get(*io, (size_t)c0 * OW * 3, (size_t)(c1 - c0) * OW * 3, (size_t)(c0 - y0) * OW * 3);
        }
    }

    void run(Gpu& g, Pixels& rgb, const std::vector<float>& Rc, int OW, int OH, int s, const float a[3], const float b[3], float wbR, float wbB) {
        if (!std::getenv("MFSRV2_NO_DIFFLP")) diffLowpass(g, rgb, OW, OH, s, wbR, wbB);
        ChromaPush p{};
        p.W = OW, p.H = OH, p.s = s, p.wbR = wbR, p.wbB = wbB, p.strength = std::getenv("MFSRV2_CD_STRENGTH") ? (float)std::atof(std::getenv("MFSRV2_CD_STRENGTH")) : kStrength, p.wideFrames = kWideFrames, p.noisyLo = kNoisyLo, p.noisyHi = kNoisyHi;
        if (std::getenv("MFSRV2_NO_NOISY_WIDE")) p.noisyLo = p.noisyHi = 0;
        for (int i = 0; i < 3; ++i) p.a[i] = a[i], p.b[i] = b[i];
        baseWeights(rgb, a, b, wbR, wbB, p.om);
        p.rel = std::getenv("MFSRV2_ADDITIVE_CHROMA") ? 0 : 1;
        const bool sub2 = !std::getenv("MFSRV2_CD_FULL");        // D95 (single.py WIDE_SUB); MFSRV2_CD_FULL = wide pass at full resolution
        for (int stage = 0; stage < 2; ++stage) {
            const int r = (stage ? kFine : kWide) * s, halo = (2 * r + s - 1) / s * s;
            p.stage = stage, p.limit = stage ? kFineLimit : kWideLimit;
            const int maxRows = kStrip + 2 * halo;
            auto tex = [&](const char* n) { return g.img(OW, maxRows, VK_FORMAT_R32G32B32A32_SFLOAT, n); };
            auto q0 = tex("cd q0"), q1 = tex("cd q1"), p0 = tex("cd p0"), p1 = tex("cd p1"), t0 = tex("cd t0"), t1 = tex("cd t1"), ab = tex("cd ab"), mab = tex("cd mab");
            auto io = g.buf((size_t)maxRows * OW * 3, "cd rgb"), rc = g.buf((size_t)(maxRows / s + 1) * (OW / s), "cd Rc");
            for (int c0 = 0; c0 < OH; c0 += kStrip) {
                const int c1 = std::min(c0 + kStrip, OH), y0 = std::max(c0 - halo, 0) / s * s, y1 = std::min(c1 + halo, OH);
                p.y0 = y0, p.rows = y1 - y0, p.radius = r;
                rgb.put(*io, (size_t)y0 * OW * 3, (size_t)p.rows * OW * 3);
                rc->upload(&Rc[(size_t)(y0 / s) * (OW / s)], (size_t)((p.rows + s - 1) / s) * (OW / s) * 4);
                Sequence q(g.ctx);
                q.begin();
                const uint32_t gx = (uint32_t)(OW + 7) / 8, gy = (uint32_t)(p.rows + 7) / 8;
                auto go = [&](const char* sh, const std::vector<Res>& rs, ChromaPush pp) { q.beginScope(sh), q.dispatch(g.pipe(sh, rs, sizeof(ChromaPush)), rs, &pp, gx, gy), q.endScope(), q.barrier(); };
                auto st = [](auto& t) { return Res{t.get(), Res::kStore}; };
                auto nr = [](auto& t) { return Res{t.get(), Res::kNearest}; };
                ChromaPush px = p, py = p;
                px.dir = 0, py.dir = 1;
                go("cd_prep", {io.get(), rc.get(), st(q0), st(q1)}, p);
                if (stage == 0 && sub2) {                      // D95: wide pass coefficients on the half grid (fast guided filter)
                    ChromaPush h = p;
                    h.W = (OW + 1) / 2, h.H = (OH + 1) / 2, h.y0 = p.y0 / 2, h.rows = (p.rows + 1) / 2, h.radius = std::max(r / 2, 1);
                    const uint32_t hx = (uint32_t)(h.W + 7) / 8, hy = (uint32_t)(h.rows + 7) / 8;
                    auto gh = [&](const char* sh, const std::vector<Res>& rs, ChromaPush pp) { q.beginScope(sh), q.dispatch(g.pipe(sh, rs, sizeof(ChromaPush)), rs, &pp, hx, hy), q.endScope(), q.barrier(); };
                    ChromaPush hd = h, hxp = h, hyp = h;
                    hd.radius = OW, hd.dir = p.rows, hxp.dir = 0, hyp.dir = 1;
                    gh("cd_down", {nr(q0), nr(q1), st(t0), st(t1)}, hd);                 // t0, t1 = q0, q1 on the half grid
                    gh("cd_stats", {nr(t0), nr(t1), st(p0), st(p1)}, h);
                    gh("cd_box", {nr(p0), nr(p1), st(ab), st(mab)}, hxp);
                    gh("cd_box", {nr(ab), nr(mab), st(p0), st(p1)}, hyp);
                    gh("cd_ab", {nr(p0), nr(p1), st(ab)}, h);
                    gh("cd_box", {nr(ab), nr(t1), st(p0), st(p1)}, hxp);
                    gh("cd_box", {nr(p0), nr(p1), st(mab), st(t0)}, hyp);
                    ChromaPush fp = p;
                    fp.dir = 2;
                    go("cd_final", {io.get(), nr(q0), nr(q1), nr(mab), nr(t0)}, fp);   // t0 = box means of q1, half grid
                } else {
                go("cd_statsx", {nr(q0), nr(q1), st(t0), st(t1)}, p);   // speed: stats + box x, box y + ab, box x, box y + final
                go("cd_aby", {nr(t0), nr(t1), st(ab)}, p);
                go("cd_box", {nr(ab), nr(q1), st(t0), st(t1)}, px);
                go("cd_finaly", {io.get(), nr(q0), nr(q1), nr(t0), nr(t1)}, p);   // t1 = horizontal box means of q1 (D66c)
                }
                q.end();
                ms += q.submitAndWait();
                for (auto& t : q.scopeTimes()) passMs[std::string(stage ? "fine:" : "wide:") + t.first] += t.second;
                rgb.get(*io, (size_t)c0 * OW * 3, (size_t)(c1 - c0) * OW * 3, (size_t)(c0 - y0) * OW * 3);
            }
        }
    }
};

}  // namespace mfsrv2
