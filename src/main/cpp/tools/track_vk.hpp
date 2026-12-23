// SPDX-License-Identifier: Apache-2.0
// D110 on the GPU (shaders tr_*.comp); twin of track.hpp, whose constants it uses.
#pragma once
#include "gpu.hpp"
#include "track.hpp"

#include <map>
#include <string>

namespace mfsrv2 {

struct TrackPush {  // shaders/nodes/tr.glsl
    int32_t W, H, w, h, nx, ny, m, M;
    float gain, black, scale, a, b, kGrad, ks, s1, s2;
    int32_t mode, from;
    float steadyPx, sure, sureBy;
    int32_t sweep, last;
};
static_assert(sizeof(TrackPush) == 96);

class TrackVk {
public:
    double ms = 0, wallMs = 0, share = 0;
    std::map<std::string, double> passMs;

    template <class Raw, class Img>
    void run(Gpu& g, const Raw& raw, int F, int H, int W, const float* gain, float black, float white, double a, double b, std::vector<Img>& flow) {
        const auto t0 = std::chrono::steady_clock::now();
        const MotionTrack k;
        std::vector<int> used{0};
        for (int n = 1; n < F; ++n)
            if (gain[n - 1] < MotionTrack::kGainSpan && gain[n - 1] > 1 / MotionTrack::kGainSpan) used.push_back(n);
        const int M = (int)used.size(), nt = flow[0].h * flow[0].w;
        if (M < 3 || std::getenv("MFSRV2_NO_TRACK")) return;
        TrackPush p{};
        p.W = W, p.H = H, p.w = W / 2, p.h = H / 2, p.nx = flow[0].w, p.ny = flow[0].h, p.M = M, p.black = black, p.a = (float)a, p.b = (float)b;
        p.kGrad = k.kGrad, p.steadyPx = k.kSteadyPx, p.sure = k.kSure, p.sureBy = k.kSureBy;
        for (int j = 0; j < 16; j += 2) for (int i = 0; i < 16; i += 2) p.ks += std::exp(-((j - 7.5f) * (j - 7.5f) + (i - 7.5f) * (i - 7.5f)) / 40.5f);
        auto st = [](auto& t) { return Res{t.get(), Res::kStore}; };
        auto nr = [](auto& t) { return Res{t.get(), Res::kNearest}; };
        const int w2 = (p.w + 1) / 2, h2 = (p.h + 1) / 2;
        auto ref = g.img(w2, h2, VK_FORMAT_R32G32_SFLOAT, "tr ref"), tmp = g.img(p.w, p.h, VK_FORMAT_R32_SFLOAT, "tr tmp");
        std::vector<std::unique_ptr<Image>> mov(M);
        auto in = g.buf(((size_t)H * W + 1) / 2, "tr raw");
        auto v = g.buf((size_t)M * nt, "tr v"), c = g.buf((size_t)M * nt, "tr c"), on = g.buf((size_t)M * nt, "tr on"), old = g.buf((size_t)M * nt, "tr old"), next = g.buf(nt, "tr next"), stamp = g.buf((size_t)M * nt, "tr stamp"), fl = g.buf((size_t)M * nt * 2, "tr flow");
        std::vector<uint32_t> v0((size_t)M * nt, 0);
        std::vector<float> f0((size_t)M * nt * 2, 0);
        for (int m = 1; m < M; ++m) {
            const auto& q = flow[used[m] - 1].v;
            for (int t = 0; t < nt; ++t) {
                v0[(size_t)m * nt + t] = ((uint32_t)std::lrint(q[t * 2] / 2) & 0xffffu) | ((uint32_t)std::lrint(q[t * 2 + 1] / 2) << 16);
                f0[((size_t)m * nt + t) * 2] = q[t * 2], f0[((size_t)m * nt + t) * 2 + 1] = q[t * 2 + 1];
            }
        }
        v->upload(v0.data(), v0.size() * 4), fl->upload(f0.data(), f0.size() * 4);
        std::fill(v0.begin(), v0.end(), 0u);
        stamp->upload(v0.data(), v0.size() * 4);               // no search has changed anything yet; searches count from 1
        const uint32_t gx = (uint32_t)(p.w + 7) / 8, gy = (uint32_t)(p.h + 7) / 8, tx = (uint32_t)(p.nx + 7) / 8, ty = (uint32_t)(p.ny + 7) / 8;
        auto go = [&](Sequence& q, const char* sh, const char* key, const std::vector<Res>& rs, const TrackPush& u, uint32_t x, uint32_t y) {
            q.beginScope(key), q.dispatch(g.pipe(sh, rs, sizeof u), rs, &u, x, y), q.endScope(), q.barrier();
        };
        auto done = [&](Sequence& q) { q.end(), ms += q.submitAndWait(); for (auto& t : q.scopeTimes()) passMs[t.first] += t.second; };
        for (int m = 0; m < M; ++m) {
            in->upload(raw(used[m]), (size_t)H * W * 2);
            Sequence q(g.ctx);
            q.begin();
            TrackPush u = p;
            u.m = m, u.scale = 0.25f / ((white - black) * (m ? gain[used[m] - 1] : 1.0f));
            go(q, "tr_grey", "grey", {in.get(), st(tmp)}, u, gx, gy);
            if (m) {
                mov[m] = g.img(w2, h2, VK_FORMAT_R32_SFLOAT, "tr mov", 4);
                go(q, "tr_mov", "grey", {nr(tmp), Res(mov[m].get(), Res::kStore, -1)}, u, gx, gy);
            } else go(q, "tr_ref", "grey", {nr(tmp), st(ref)}, u, (uint32_t)(w2 + 7) / 8, (uint32_t)(h2 + 7) / 8);
            done(q);
        }
        Sequence q(g.ctx, 1024, 256);
        q.begin();
        const bool small = g.ctx.caps().subgroupArith && g.ctx.caps().subgroupSize >= 16 && !std::getenv("MFSRV2_NO_SMALL");
        auto search = [&](const char* key, TrackPush u) {
            const bool s16 = small && u.mode == 1;                                // one group per tile
            go(q, s16 ? "tr_search16" : "tr_search", key, {nr(ref), nr(mov[u.m]), v.get(), c.get(), on.get(), next.get(), stamp.get()}, u, s16 ? (uint32_t)p.nx : tx, s16 ? (uint32_t)p.ny : ty);
            const int was = u.mode;
            u.mode = was ? 0 : 1;                                                 // new vectors, or the tiles to search
            go(q, "tr_state", "state", {v.get(), c.get(), on.get(), next.get(), old.get(), stamp.get()}, u, tx, ty);
        };
        TrackPush u = p;
        u.last = -1;
        for (u.m = 1; u.m < M; ++u.m) search("misfit", u);
        std::vector<int> fwd(M, -1), bwd(M, -1);
        auto count = [&](std::vector<int>& of) { u.last = of[u.m], of[u.m] = ++u.sweep; };
        for (int it = 0; it < 2; ++it) {
            u.mode = 1;
            for (u.m = 1; u.m < M; ++u.m) {
                u.s1 = u.m > 1 ? (float)(used[u.m] - used[u.m - 1]) / (used[u.m - 1] - used[u.m - 2]) : 0;
                u.from = u.m - 1, u.s2 = u.m > 1 ? (float)used[u.m] / used[u.m - 1] : 0;
                count(fwd), search("search", u);
            }
            for (u.m = M - 2; u.m > 0; --u.m) u.s1 = 0, u.from = u.m + 1, u.s2 = (float)used[u.m] / used[u.m + 1], count(bwd), search("search", u);
        }
        u.mode = 2, u.last = -1;
        for (u.m = 1; u.m < M; ++u.m) search("median", u), search("median", u);
        for (u.m = 1; u.m < M; ++u.m) {
            u.s1 = u.m > 1 ? (float)used[u.m] / used[u.m - 1] : 0, u.s2 = u.m + 1 < M ? (float)used[u.m] / used[u.m + 1] : 0;
            go(q, "tr_final", "final", {nr(ref), nr(mov[u.m]), v.get(), c.get(), on.get(), old.get(), fl.get()}, u, tx, ty);
        }
        done(q);
        std::vector<float> f1(f0.size());
        fl->download(f1.data(), f1.size() * 4);
        size_t changed = 0;
        for (int m = 1; m < M; ++m) {
            auto& o = flow[used[m] - 1].v;
            for (int t = 0; t < nt; ++t) {
                const size_t i = ((size_t)m * nt + t) * 2;
                changed += f1[i] != f0[i] || f1[i + 1] != f0[i + 1];
                o[t * 2] = f1[i], o[t * 2 + 1] = f1[i + 1];
            }
        }
        share = (double)changed / ((double)nt * (M - 1));
        wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
};

}  // namespace mfsrv2
