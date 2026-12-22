/* LOKIEDITZ hot path: motion at an in-between moment, and warping whole planes with it.
 * Built three times for x86-64 (build.sh): AVX2, SSE4.1 (Celeron, Pentium, older PCs), any. flow.py picks.
 * No threads in here: the caller runs one call per frame on its own threads.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) && defined(__FMA__)
#define VEC 1
#include <immintrin.h>
#elif defined(__SSE4_1__)
#define VEC4 1
#include <smmintrin.h>
#endif

#define PAD 8
static inline float clampf(float v, float a, float b) { v = v > a ? v : a; return v < b ? v : b; }

/* Bilinear read of float planes. Every array has one spare column and row at the end. */
#define LOCATE(px, py)                                               \
    float qx = clampf(px, 0.f, xm), qy = clampf(py, 0.f, ym);        \
    int ix = (int)qx, iy = (int)qy, o = iy * s + ix;                 \
    float ax = qx - ix, ay = qy - iy;                                \
    float k00 = (1 - ax) * (1 - ay), k01 = ax * (1 - ay), k10 = (1 - ax) * ay, k11 = ax * ay;
#define READ(p) (p[o] * k00 + p[o + 1] * k01 + p[o + s] * k10 + p[o + s + 1] * k11)

/* 5x5 box sum with edge replication, in place, using tmp */
static void box5(float *restrict a, float *restrict tmp, int w, int h) {
    for (int y = 0; y < h; y++) {
        float *r = a + y * w, *d = tmp + y * w;
#pragma omp simd
        for (int x = 2; x < w - 2; x++) d[x] = r[x - 2] + r[x - 1] + r[x] + r[x + 1] + r[x + 2];
        d[0] = 3 * r[0] + r[1] + r[2];
        d[1] = 2 * r[0] + r[1] + r[2] + r[3];
        d[w - 1] = 3 * r[w - 1] + r[w - 2] + r[w - 3];
        d[w - 2] = 2 * r[w - 1] + r[w - 2] + r[w - 3] + r[w - 4];
    }
    for (int y = 0; y < h; y++) {
        const float *p[5];
        for (int k = 0; k < 5; k++) { int v = y + k - 2; p[k] = tmp + (v < 0 ? 0 : v >= h ? h - 1 : v) * w; }
        float *d = a + y * w;
#pragma omp simd
        for (int x = 0; x < w; x++) d[x] = p[0][x] + p[1][x] + p[2][x] + p[3][x] + p[4][x];
    }
}

/* Planes in `in`, each (w+1)*(h+1): 0,1 flow a->b; 2,3 flow b->a; 4,5 gray a,b;
 * 6,7 visibility of a in b, of b in a; 8 cost of not moving, box summed.
 * out: three w*h planes: motion x, motion y, weight of frame a (0..1). tmp: 8*w*h floats. */
void sm_motion(const float *restrict in, int w, int h, float t, float *restrict out, float *restrict tmp) {
    const int s = w + 1, n = s * (h + 1), m = w * h;
    const float xm = w - 1, ym = h - 1, t1 = 1 - t;
    const float *fx = in, *fy = in + n, *bx = in + 2 * n, *by = in + 3 * n, *g0 = in + 4 * n, *g1 = in + 5 * n;
    const float *c0 = in + 6 * n, *c1 = in + 7 * n, *still = in + 8 * n;
    float *ux = tmp, *uy = tmp + m, *vx = tmp + 2 * m, *vy = tmp + 3 * m, *cu = tmp + 4 * m, *cv = tmp + 5 * m;
    float *pv = tmp + 6 * m, *scratch = tmp + 7 * m;
    for (int y = 0; y < h; y++) {
        const int r = y * w, q = y * s;
#pragma omp simd
        for (int x = 0; x < w; x++) {
            float a = fx[q + x], b = fy[q + x], c = -bx[q + x], d = -by[q + x];
            { LOCATE(x - t * a, y - t * b) a = READ(fx); b = READ(fy); }
            { LOCATE(x - t * a, y - t * b) a = READ(fx); b = READ(fy); }
            { LOCATE(x + t1 * c, y + t1 * d) c = -(READ(bx)); d = -(READ(by)); }
            { LOCATE(x + t1 * c, y + t1 * d) c = -(READ(bx)); d = -(READ(by)); }
            float e, f;
            { LOCATE(x - t * a, y - t * b) e = READ(g0); }
            { LOCATE(x + t1 * a, y + t1 * b) e -= READ(g1); }
            { LOCATE(x - t * c, y - t * d) f = READ(g0); }
            { LOCATE(x + t1 * c, y + t1 * d) f -= READ(g1); }
            ux[r + x] = a; uy[r + x] = b; vx[r + x] = c; vy[r + x] = d;
            cu[r + x] = fabsf(e); cv[r + x] = fabsf(f);
        }
    }
    box5(cu, scratch, w, h);
    box5(cv, scratch, w, h);
#pragma omp simd
    for (int i = 0; i < m; i++) pv[i] = cv[i] + 12.5f < cu[i] ? 1.f : 0.f;
    box5(pv, scratch, w, h);                       /* a box sum of a mask is its median test */
    float *ps = cu, *mx = out, *my = out + m, *wa = out + 2 * m;
    for (int y = 0; y < h; y++) {
        const int r = y * w, q = y * s;
#pragma omp simd
        for (int x = 0; x < w; x++) {
            float lo = cu[r + x] < cv[r + x] ? cu[r + x] : cv[r + x];
            float k = pv[r + x] > 12.5f ? 1.f : 0.f;
            ux[r + x] += k * (vx[r + x] - ux[r + x]);
            uy[r + x] += k * (vy[r + x] - uy[r + x]);
            ps[r + x] = still[q + x] + 25.f < lo ? 1.f : 0.f;
        }
    }
    box5(ps, scratch, w, h);
#pragma omp simd
    for (int i = 0; i < m; i++) { float k = ps[i] > 12.5f ? 0.f : 1.f; ux[i] *= k; uy[i] *= k; }
    for (int y = 0; y < h; y++) {                  /* light 3x3 smoothing, then who can be seen */
        const int r = y * w, u = (y ? r - w : r), d = (y < h - 1 ? r + w : r);
#pragma omp simd
        for (int x = 0; x < w; x++) {
            vx[r + x] = .25f * ux[u + x] + .5f * ux[r + x] + .25f * ux[d + x];
            vy[r + x] = .25f * uy[u + x] + .5f * uy[r + x] + .25f * uy[d + x];
        }
#pragma omp simd
        for (int x = 0; x < w; x++) {
            int l = x ? x - 1 : 0, g = x < w - 1 ? x + 1 : w - 1;
            float a = .25f * vx[r + l] + .5f * vx[r + x] + .25f * vx[r + g];
            float b = .25f * vy[r + l] + .5f * vy[r + x] + .25f * vy[r + g];
            float e, f;
            { LOCATE(x + t1 * a, y + t1 * b) e = t1 * (READ(c1) + .02f); }
            { LOCATE(x - t * a, y - t * b) f = t * (READ(c0) + .02f); }
            mx[r + x] = a; my[r + x] = b; wa[r + x] = e / (e + f);
        }
    }
}

/* Where each pixel can be found in the other frame (1) or is hidden there (0). f, g: 2 planes each. */
void sm_visible(const float *restrict f, const float *restrict g, int w, int h, float unit, float *restrict out) {
    const int s = w + 1, n = s * (h + 1);
    const float xm = w - 1, ym = h - 1;
    const float *fy = f + n, *gy = g + n;
    for (int y = 0; y < h; y++) {
        const int q = y * s;
#pragma omp simd
        for (int x = 0; x < w; x++) {
            float a = f[q + x], b = fy[q + x], c, d;
            { LOCATE(x + a, y + b) c = a + READ(g); d = b + READ(gy); }
            float e = (c * c + d * d) * unit, k = (a * a + b * b) * unit;
            float z = e / (.5f + .02f * k);
            out[q + x] = 1.f / (1.f + z + .5f * z * z + z * z * z * .1667f);       /* close to exp(-z) */
        }
    }
}

/* Copy a plane into a padded one with replicated edges. dst: (w+2*PAD)*(h+2*PAD). */
void sm_pad(const uint8_t *src, int w, int h, uint8_t *dst) {
    const int s = w + 2 * PAD;
    for (int y = 0; y < h; y++) {
        uint8_t *d = dst + (y + PAD) * s;
        memset(d, src[y * w], PAD);
        memcpy(d + PAD, src + y * w, w);
        memset(d + PAD + w, src[y * w + w - 1], PAD);
    }
    for (int k = 0; k < PAD; k++) {
        memcpy(dst + k * s, dst + PAD * s, s);
        memcpy(dst + (h + PAD + k) * s, dst + (h + PAD - 1) * s, s);
    }
}

/* Catmull-Rom weights in 1/64, 64 phases */
static int8_t WT[64][4];
static int32_t WX[64], WY01[64], WY23[64];
__attribute__((constructor)) static void tables(void) {
    for (int i = 0; i < 64; i++) {
        double a = i / 64.0, k[4] = {((-a + 2) * a - 1) * a / 2, ((3 * a - 5) * a * a + 2) / 2, ((-3 * a + 4) * a + 1) * a / 2, (a - 1) * a * a / 2};
        int sum = 0, v[4];
        for (int j = 0; j < 4; j++) { v[j] = (int)lrint(k[j] * 64); sum += v[j]; }
        v[a < .5 ? 1 : 2] += 64 - sum;
        for (int j = 0; j < 4; j++) WT[i][j] = (int8_t)v[j];
        memcpy(&WX[i], WT[i], 4);
        WY01[i] = (v[0] & 0xffff) | (int)((unsigned)v[1] << 16);
        WY23[i] = (v[2] & 0xffff) | (int)((unsigned)v[3] << 16);
    }
}

static inline int pix(const uint8_t *p, int s, int X, int Y) {      /* X, Y in 1/64 pixel, padded coordinates */
    const uint8_t *q = p + ((Y >> 6) - 1) * s + (X >> 6) - 1;
    const int8_t *a = WT[X & 63], *b = WT[Y & 63];
    int v = 0;
    for (int j = 0; j < 4; j++, q += s) v += b[j] * (q[0] * a[0] + q[1] * a[1] + q[2] * a[2] + q[3] * a[3]);
    return v;
}

static void row_plain(uint8_t *d, int x, int w, const uint8_t *a, const uint8_t *b, int s,
                      const int *X0, const int *Y0, const int *X1, const int *Y1, const int *A) {
    for (; x < w; x++) {
        int v = (pix(a, s, X0[x], Y0[x]) >> 4) * A[x] + (pix(b, s, X1[x], Y1[x]) >> 4) * (256 - A[x]);
        v = (v + 32768) >> 16;
        d[x] = v < 0 ? 0 : v > 255 ? 255 : v;
    }
}

#ifdef VEC
/* 8 pixels, each from its own place */
static inline __m256i fetch8(const uint8_t *p, __m256i S, int s, __m256i X, __m256i Y) {
    const __m256i lo = _mm256_set1_epi32(63), one = _mm256_set1_epi16(1);
    __m256i fx = _mm256_and_si256(X, lo), fy = _mm256_and_si256(Y, lo);
    __m256i o = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srai_epi32(Y, 6), S), _mm256_srai_epi32(X, 6));
    __m256i wx = _mm256_i32gather_epi32(WX, fx, 4);
    const uint8_t *q = p - s - 1;
    __m256i r[4];
    for (int j = 0; j < 4; j++, q += s)
        r[j] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_i32gather_epi32((const int *)q, o, 1), wx), one);
    const __m256i mask = _mm256_set1_epi32(0xffff);
    __m256i a = _mm256_or_si256(_mm256_and_si256(r[0], mask), _mm256_slli_epi32(r[1], 16));
    __m256i b = _mm256_or_si256(_mm256_and_si256(r[2], mask), _mm256_slli_epi32(r[3], 16));
    return _mm256_add_epi32(_mm256_madd_epi16(a, _mm256_i32gather_epi32(WY01, fy, 4)),
                            _mm256_madd_epi16(b, _mm256_i32gather_epi32(WY23, fy, 4)));
}
/* Did 8 neighbours move together, to within 1/20 of a pixel? */
static inline int together(__m256i X, __m256i Y, int X4, int Y4, __m256i step) {
    __m256i a = _mm256_abs_epi32(_mm256_sub_epi32(X, _mm256_add_epi32(_mm256_set1_epi32(X4), step)));
    __m256i b = _mm256_abs_epi32(_mm256_sub_epi32(Y, _mm256_set1_epi32(Y4)));
    __m256i big = _mm256_cmpgt_epi32(_mm256_max_epi32(a, b), _mm256_set1_epi32(3));
    return _mm256_testz_si256(big, big);
}
/* Then plain loads replace gathers, several times quicker */
static inline __m256i fetch_run(const uint8_t *p, int s, int X, int Y) {
    const uint8_t *q = p + (Y >> 6) * s + (X >> 6);
    int fx = X & 63, fy = Y & 63;
    if (!(fx | fy)) return _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)q)), 12);
    q -= s + 1;
    const __m128i wa = _mm_set1_epi16((int16_t)((uint8_t)WT[fx][0] | (uint8_t)WT[fx][1] << 8));
    const __m128i wb = _mm_set1_epi16((int16_t)((uint8_t)WT[fx][2] | (uint8_t)WT[fx][3] << 8));
    __m128i r[4];
    for (int j = 0; j < 4; j++, q += s) {
        __m128i p0 = _mm_loadl_epi64((const __m128i *)q), p1 = _mm_loadl_epi64((const __m128i *)(q + 1));
        __m128i p2 = _mm_loadl_epi64((const __m128i *)(q + 2)), p3 = _mm_loadl_epi64((const __m128i *)(q + 3));
        r[j] = _mm_add_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(p0, p1), wa), _mm_maddubs_epi16(_mm_unpacklo_epi8(p2, p3), wb));
    }
    __m256i a = _mm256_set_m128i(_mm_unpackhi_epi16(r[0], r[1]), _mm_unpacklo_epi16(r[0], r[1]));
    __m256i b = _mm256_set_m128i(_mm_unpackhi_epi16(r[2], r[3]), _mm_unpacklo_epi16(r[2], r[3]));
    return _mm256_add_epi32(_mm256_madd_epi16(a, _mm256_set1_epi32(WY01[fy])), _mm256_madd_epi16(b, _mm256_set1_epi32(WY23[fy])));
}
static int row_avx2(uint8_t *d, int w, const uint8_t *a, const uint8_t *b, int s,
                         const int *X0, const int *Y0, const int *X1, const int *Y1, const int *A) {
    const __m256i S = _mm256_set1_epi32(s), half = _mm256_set1_epi32(32768), full = _mm256_set1_epi32(256);
    const __m256i step = _mm256_setr_epi32(-256, -192, -128, -64, 0, 64, 128, 192);
    int x = 0;
    for (; x + 8 <= w; x += 8) {
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(X0 + x)), y0 = _mm256_loadu_si256((const __m256i *)(Y0 + x));
        __m256i x1 = _mm256_loadu_si256((const __m256i *)(X1 + x)), y1 = _mm256_loadu_si256((const __m256i *)(Y1 + x));
        __m256i al = _mm256_loadu_si256((const __m256i *)(A + x));
        __m256i p = together(x0, y0, X0[x + 4], Y0[x + 4], step) ? fetch_run(a, s, X0[x + 4] - 256, Y0[x + 4]) : fetch8(a, S, s, x0, y0);
        __m256i q = together(x1, y1, X1[x + 4], Y1[x + 4], step) ? fetch_run(b, s, X1[x + 4] - 256, Y1[x + 4]) : fetch8(b, S, s, x1, y1);
        __m256i v = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srai_epi32(p, 4), al), _mm256_mullo_epi32(_mm256_srai_epi32(q, 4), _mm256_sub_epi32(full, al)));
        v = _mm256_srai_epi32(_mm256_add_epi32(v, half), 16);
        __m128i z = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        _mm_storel_epi64((__m128i *)(d + x), _mm_packus_epi16(z, z));
    }
    return x;
}
#endif

#ifdef VEC4
/* One pixel from its own place, 4x4 taps in one go */
static inline int pix4(const uint8_t *p, int s, int X, int Y) {
    const uint8_t *q = p + ((Y >> 6) - 1) * s + (X >> 6) - 1;
    int32_t a, b, c, d;
    memcpy(&a, q, 4); memcpy(&b, q + s, 4); memcpy(&c, q + 2 * s, 4); memcpy(&d, q + 3 * s, 4);
    __m128i r = _mm_maddubs_epi16(_mm_setr_epi32(a, b, c, d), _mm_set1_epi32(WX[X & 63]));
    r = _mm_hadd_epi16(r, r);
    r = _mm_madd_epi16(r, _mm_unpacklo_epi32(_mm_cvtsi32_si128(WY01[Y & 63]), _mm_cvtsi32_si128(WY23[Y & 63])));
    return _mm_cvtsi128_si32(r) + _mm_extract_epi32(r, 1);
}
/* 8 pixels at 1/4096 scale into lo, hi */
static inline void fetch4(const uint8_t *p, int s, const int *X, const int *Y, __m128i *lo, __m128i *hi) {
    int x0 = X[4] - 256, y0 = Y[4], far = 0;
    for (int i = 0; i < 8; i++) far |= (abs(X[i] - x0 - 64 * i) > 3) | (abs(Y[i] - y0) > 3);
    if (far) {
        int v[8];
        for (int i = 0; i < 8; i++) v[i] = pix4(p, s, X[i], Y[i]);
        *lo = _mm_loadu_si128((const __m128i *)v);
        *hi = _mm_loadu_si128((const __m128i *)(v + 4));
        return;
    }
    const uint8_t *q = p + (y0 >> 6) * s + (x0 >> 6);
    const int fx = x0 & 63, fy = y0 & 63;
    if (!(fx | fy)) {
        __m128i a = _mm_loadl_epi64((const __m128i *)q);
        *lo = _mm_slli_epi32(_mm_cvtepu8_epi32(a), 12);
        *hi = _mm_slli_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(a, 4)), 12);
        return;
    }
    q -= s + 1;
    const __m128i wa = _mm_set1_epi16((int16_t)((uint8_t)WT[fx][0] | (uint8_t)WT[fx][1] << 8));
    const __m128i wb = _mm_set1_epi16((int16_t)((uint8_t)WT[fx][2] | (uint8_t)WT[fx][3] << 8));
    __m128i r[4];
    for (int j = 0; j < 4; j++, q += s) {
        __m128i p0 = _mm_loadl_epi64((const __m128i *)q), p1 = _mm_loadl_epi64((const __m128i *)(q + 1));
        __m128i p2 = _mm_loadl_epi64((const __m128i *)(q + 2)), p3 = _mm_loadl_epi64((const __m128i *)(q + 3));
        r[j] = _mm_add_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(p0, p1), wa), _mm_maddubs_epi16(_mm_unpacklo_epi8(p2, p3), wb));
    }
    const __m128i ya = _mm_set1_epi32(WY01[fy]), yb = _mm_set1_epi32(WY23[fy]);
    *lo = _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(r[0], r[1]), ya), _mm_madd_epi16(_mm_unpacklo_epi16(r[2], r[3]), yb));
    *hi = _mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(r[0], r[1]), ya), _mm_madd_epi16(_mm_unpackhi_epi16(r[2], r[3]), yb));
}
static int row_sse(uint8_t *d, int w, const uint8_t *a, const uint8_t *b, int s,
                   const int *X0, const int *Y0, const int *X1, const int *Y1, const int *A) {
    const __m128i half = _mm_set1_epi32(32768), full = _mm_set1_epi32(256);
    int x = 0;
    for (; x + 8 <= w; x += 8) {
        __m128i p[2], q[2], v[2];
        fetch4(a, s, X0 + x, Y0 + x, p, p + 1);
        fetch4(b, s, X1 + x, Y1 + x, q, q + 1);
        for (int i = 0; i < 2; i++) {
            __m128i al = _mm_loadu_si128((const __m128i *)(A + x + 4 * i));
            v[i] = _mm_add_epi32(_mm_mullo_epi32(_mm_srai_epi32(p[i], 4), al), _mm_mullo_epi32(_mm_srai_epi32(q[i], 4), _mm_sub_epi32(full, al)));
            v[i] = _mm_srai_epi32(_mm_add_epi32(v[i], half), 16);
        }
        __m128i z = _mm_packs_epi32(v[0], v[1]);
        _mm_storel_epi64((__m128i *)(d + x), _mm_packus_epi16(z, z));
    }
    return x;
}
#endif

/* Positions for one row, from the coarse motion field */
static void row_place(int W, int H, int y, const float *restrict m, int fw, int fh, const int *restrict ci, const float *restrict cf,
                             float t, float sx, float sy, int *restrict X0, int *restrict Y0, int *restrict X1, int *restrict Y1, int *restrict A,
                             float *restrict line) {
    float gy = clampf((y + .5f) * fh / H - .5f, 0, fh - 1);
    int r = (int)gy, r2 = r + 1 < fh ? r + 1 : r;
    float k = gy - r;
    for (int c = 0; c < 3; c++) {
        const float *a = m + c * fw * fh + r * fw, *b = m + c * fw * fh + r2 * fw;
        float *d = line + c * (fw + 1);
#pragma omp simd
        for (int x = 0; x < fw; x++) d[x] = a[x] + (b[x] - a[x]) * k;
        d[fw] = d[fw - 1];
    }
    const float *lx = line, *ly = line + fw + 1, *la = line + 2 * (fw + 1);
    const float x_hi = (W + 1) * 64.f, y_hi = (H + 1) * 64.f, y64 = y * 64.f;
    const float ax = -t * sx * 64, bx = (1 - t) * sx * 64, ay = -t * sy * 64, by = (1 - t) * sy * 64;
#pragma omp simd
    for (int x = 0; x < W; x++) {
        int i = ci[x];
        float f = cf[x], u = lx[i] + (lx[i + 1] - lx[i]) * f, v = ly[i] + (ly[i + 1] - ly[i]) * f, w = la[i] + (la[i + 1] - la[i]) * f;
        X0[x] = (int)(clampf(x * 64.f + ax * u, -128.f, x_hi) + PAD * 64 + .5f);
        Y0[x] = (int)(clampf(y64 + ay * v, -128.f, y_hi) + PAD * 64 + .5f);
        X1[x] = (int)(clampf(x * 64.f + bx * u, -128.f, x_hi) + PAD * 64 + .5f);
        Y1[x] = (int)(clampf(y64 + by * v, -128.f, y_hi) + PAD * 64 + .5f);
        A[x] = (int)(w * 256.f + .5f);
    }
}

/* Warp padded planes a and b to time t and blend. sx, sy: plane pixels per unit of field motion. */
int sm_warp(const uint8_t *a, const uint8_t *b, int W, int H, const float *m, int fw, int fh, float t, float sx, float sy, uint8_t *dst) {
    int *buf = malloc(sizeof(int) * 7 * (size_t)(W + 8) + sizeof(float) * 3 * (size_t)(fw + 1));
    if (!buf) return 1;
    int *X0 = buf, *Y0 = X0 + W + 8, *X1 = Y0 + W + 8, *Y1 = X1 + W + 8, *A = Y1 + W + 8, *ci = A + W + 8;
    float *cf = (float *)(ci + W + 8), *line = cf + W + 8;
    const int s = W + 2 * PAD;
    for (int x = 0; x < W; x++) {
        float g = clampf((x + .5f) * fw / W - .5f, 0, fw - 1);
        ci[x] = (int)g;
        cf[x] = g - ci[x];
    }
    for (int y = 0; y < H; y++) {
        int x = 0;
        row_place(W, H, y, m, fw, fh, ci, cf, t, sx, sy, X0, Y0, X1, Y1, A, line);
#ifdef VEC
        x = row_avx2(dst + y * W, W, a, b, s, X0, Y0, X1, Y1, A);
#elif defined(VEC4)
        x = row_sse(dst + y * W, W, a, b, s, X0, Y0, X1, Y1, A);
#endif
        row_plain(dst + y * W, x, W, a, b, s, X0, Y0, X1, Y1, A);
    }
    free(buf);
    return 0;
}

/* Average n equal-sized buffers (motion blur) */
int sm_average(const uint8_t **src, int n, long size, uint8_t *restrict dst) {
    uint16_t acc[4096];
    const uint32_t k = (65536 + n / 2) / n;
    for (long i = 0; i < size; i += 4096) {
        const int m = size - i < 4096 ? (int)(size - i) : 4096;
        memset(acc, 0, sizeof acc);
        for (int j = 0; j < n; j++) {
            const uint8_t *p = src[j] + i;
#pragma omp simd
            for (int x = 0; x < m; x++) acc[x] += p[x];
        }
#pragma omp simd
        for (int x = 0; x < m; x++) { uint32_t v = (acc[x] * k + 32768) >> 16; dst[i + x] = v > 255 ? 255 : v; }
    }
    return 0;
}

/* ---- camera shake ---- */
static inline int mirror(int v, int m) { v = abs(v); return m - abs(m - v); }      /* m = last position */

/* Average n moved copies of a padded plane. mat: n rows of 6 doubles, output pixel -> source pixel. */
int sm_shake(const uint8_t *p, int W, int H, const double *mat, int n, uint8_t *dst) {
    const int s = W + 2 * PAD, xm = (W - 1) << 14, ym = (H - 1) << 14;     /* 18.14 fixed point */
    int32_t *acc = malloc(sizeof(int32_t) * (size_t)(W + 8));
    if (!acc) return 1;
    const uint8_t *o0 = p + PAD * s + PAD;
    const float k = 1.f / (4096.f * n);
    for (int y = 0; y < H; y++) {
        memset(acc, 0, sizeof(int32_t) * (size_t)(W + 8));
        for (int j = 0; j < n; j++) {
            const double *m = mat + 6 * j;
            int X = (int)lrint((m[1] * y + m[2]) * 16384), Y = (int)lrint((m[4] * y + m[5]) * 16384);
            const int dx = (int)lrint(m[0] * 16384), dy = (int)lrint(m[3] * 16384);
            int x = 0;
#ifdef VEC
            const __m256i idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), S = _mm256_set1_epi32(s), one = _mm256_set1_epi16(1);
            const __m256i XM = _mm256_set1_epi32(xm), YM = _mm256_set1_epi32(ym), c63 = _mm256_set1_epi32(63), c64 = _mm256_set1_epi32(64);
            __m256i vx = _mm256_add_epi32(_mm256_set1_epi32(X), _mm256_mullo_epi32(idx, _mm256_set1_epi32(dx)));
            __m256i vy = _mm256_add_epi32(_mm256_set1_epi32(Y), _mm256_mullo_epi32(idx, _mm256_set1_epi32(dy)));
            const __m256i sx = _mm256_set1_epi32(dx * 8), sy = _mm256_set1_epi32(dy * 8);
            const __m256i pad = _mm256_set1_epi32(PAD << 6), half = _mm256_set1_epi32(128);
            for (; x < W; x += 8) {
                __m256i a = _mm256_sub_epi32(XM, _mm256_abs_epi32(_mm256_sub_epi32(XM, _mm256_abs_epi32(vx))));
                __m256i b = _mm256_sub_epi32(YM, _mm256_abs_epi32(_mm256_sub_epi32(YM, _mm256_abs_epi32(vy))));
                a = _mm256_srai_epi32(_mm256_add_epi32(_mm256_max_epi32(a, _mm256_setzero_si256()), half), 8);
                b = _mm256_srai_epi32(_mm256_add_epi32(_mm256_max_epi32(b, _mm256_setzero_si256()), half), 8);
                __m256i v;
                if (n == 1) {                       /* one sharp copy: bicubic */
                    v = fetch8(p, S, s, _mm256_add_epi32(a, pad), _mm256_add_epi32(b, pad));
                } else {                            /* blurred anyway: bilinear */
                    __m256i fx = _mm256_and_si256(a, c63), fy = _mm256_and_si256(b, c63);
                    __m256i o = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srai_epi32(b, 6), S), _mm256_srai_epi32(a, 6));
                    __m256i wx = _mm256_or_si256(_mm256_sub_epi32(c64, fx), _mm256_slli_epi32(fx, 8));
                    __m256i r0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_i32gather_epi32((const int *)o0, o, 1), wx), one);
                    __m256i r1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_i32gather_epi32((const int *)(o0 + s), o, 1), wx), one);
                    v = _mm256_madd_epi16(_mm256_or_si256(r0, _mm256_slli_epi32(r1, 16)),
                                          _mm256_or_si256(_mm256_sub_epi32(c64, fy), _mm256_slli_epi32(fy, 16)));
                }
                _mm256_storeu_si256((__m256i *)(acc + x), _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(acc + x)), v));
                vx = _mm256_add_epi32(vx, sx);
                vy = _mm256_add_epi32(vy, sy);
            }
#else
            for (; x < W; x++, X += dx, Y += dy) {
                int a = mirror(X, xm), b = mirror(Y, ym);
                a = ((a < 0 ? 0 : a) + 128) >> 8;
                b = ((b < 0 ? 0 : b) + 128) >> 8;
                if (n == 1) { acc[x] = pix(p, s, a + (PAD << 6), b + (PAD << 6)); continue; }
                const uint8_t *q = o0 + (b >> 6) * s + (a >> 6);
                const int fx = a & 63, fy = b & 63;
#ifdef VEC4
                __m128i v = _mm_unpacklo_epi16(_mm_cvtsi32_si128(q[0] | q[1] << 8), _mm_cvtsi32_si128(q[s] | q[s + 1] << 8));
                v = _mm_maddubs_epi16(v, _mm_set1_epi16((short)((64 - fx) | fx << 8)));
                acc[x] += _mm_cvtsi128_si32(_mm_madd_epi16(v, _mm_cvtsi32_si128((64 - fy) | fy << 16)));
                continue;
#endif
                acc[x] += (q[0] * (64 - fx) + q[1] * fx) * (64 - fy) + (q[s] * (64 - fx) + q[s + 1] * fx) * fy;
            }
#endif
        }
        uint8_t *d = dst + (size_t)y * W;
#pragma omp simd
        for (int x = 0; x < W; x++) d[x] = (uint8_t)(clampf(acc[x] * k, 0.f, 255.f) + .5f);
    }
    free(acc);
    return 0;
}

/* Red from the left, blue from the right, green in place. I420 (BT.709, limited range) in and out. */
int sm_split(const uint8_t *src, int W, int H, int d, uint8_t *dst) {
    const int cw = W / 2, m = W + 2 * d;
    float *buf = malloc(sizeof(float) * (size_t)(3 * m + 6 * W));
    if (!buf) return 1;
    float *yy = buf + d, *uu = yy + m, *vv = uu + m, *rgb = buf + 3 * m;
    const uint8_t *U = src + (size_t)W * H, *V = U + (size_t)cw * (H / 2);
    uint8_t *DU = dst + (size_t)W * H, *DV = DU + (size_t)cw * (H / 2);
    for (int y = 0; y < H; y++) {
        const uint8_t *a = src + (size_t)y * W, *u = U + (size_t)(y / 2) * cw, *v = V + (size_t)(y / 2) * cw;
        for (int x = 0; x < W; x++) { yy[x] = 1.16438f * (a[x] - 16.f); uu[x] = u[x / 2] - 128.f; vv[x] = v[x / 2] - 128.f; }
        for (int x = 1; x <= d; x++) {
            yy[-x] = yy[x]; uu[-x] = uu[x]; vv[-x] = vv[x];
            yy[W - 1 + x] = yy[W - 1 - x]; uu[W - 1 + x] = uu[W - 1 - x]; vv[W - 1 + x] = vv[W - 1 - x];
        }
        float *r = rgb + (y & 1) * 3 * W, *g = r + W, *b = g + W;
        uint8_t *o = dst + (size_t)y * W;
#pragma omp simd
        for (int x = 0; x < W; x++) {
            r[x] = clampf(yy[x - d] + 1.79274f * vv[x - d], 0.f, 255.f);
            g[x] = clampf(yy[x] - .21325f * uu[x] - .53291f * vv[x], 0.f, 255.f);
            b[x] = clampf(yy[x + d] + 2.11240f * uu[x + d], 0.f, 255.f);
            o[x] = (uint8_t)(16.5f + .18259f * r[x] + .61423f * g[x] + .06201f * b[x]);
        }
        if (y & 1) {
            uint8_t *du = DU + (size_t)(y / 2) * cw, *dv = DV + (size_t)(y / 2) * cw;
            const float *e = rgb, *f = rgb + 3 * W;
#pragma omp simd
            for (int x = 0; x < cw; x++) {
                float R = .25f * (e[2 * x] + e[2 * x + 1] + f[2 * x] + f[2 * x + 1]);
                float G = .25f * (e[W + 2 * x] + e[W + 2 * x + 1] + f[W + 2 * x] + f[W + 2 * x + 1]);
                float B = .25f * (e[2 * W + 2 * x] + e[2 * W + 2 * x + 1] + f[2 * W + 2 * x] + f[2 * W + 2 * x + 1]);
                du[x] = (uint8_t)(128.5f - .10064f * R - .33857f * G + .43922f * B);
                dv[x] = (uint8_t)(128.5f + .43922f * R - .39894f * G - .04027f * B);
            }
        }
    }
    free(buf);
    return 0;
}

/* ---- 4K enhancement ---- */

/* Colour and light in one pass over a source frame. ylut: brightness in 1/256 steps; cg: chroma gain
 * (256 = same) and uo, vo: chroma shift in 1/256, all per input brightness. Ordered dither hides banding. */
void sm_grade(const uint8_t *src, int W, int H, const int32_t *ylut, const int32_t *cg, const int32_t *uo, const int32_t *vo, uint8_t *dst) {
    static const int D[4][4] = {{8, 136, 40, 168}, {200, 72, 232, 104}, {56, 184, 24, 152}, {248, 120, 216, 88}};
    const int cw = W / 2, ch = H / 2;
    const uint8_t *U = src + (size_t)W * H, *V = U + (size_t)cw * ch;
    uint8_t *DU = dst + (size_t)W * H, *DV = DU + (size_t)cw * ch;
    for (int y = 0; y < H; y++) {
        const uint8_t *a = src + (size_t)y * W;
        uint8_t *o = dst + (size_t)y * W;
        const int *d = D[y & 3];
        for (int x = 0; x < W; x++) o[x] = (uint8_t)((ylut[a[x]] + d[x & 3]) >> 8);
    }
    for (int y = 0; y < ch; y++) {
        const uint8_t *a = src + (size_t)(2 * y) * W, *b = a + W, *u = U + (size_t)y * cw, *v = V + (size_t)y * cw;
        uint8_t *p = DU + (size_t)y * cw, *q = DV + (size_t)y * cw;
        for (int x = 0; x < cw; x++) {
            const int l = (a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) >> 2, g = cg[l];
            int i = (128 * 256 + (u[x] - 128) * g + uo[l] + 128) >> 8, j = (128 * 256 + (v[x] - 128) * g + vo[l] + 128) >> 8;
            p[x] = i < 16 ? 16 : i > 240 ? 240 : i;
            q[x] = j < 16 ? 16 : j > 240 ? 240 : j;
        }
    }
}

/* Where one row looks in a key frame, and how much to trust it (0..256) */
static void row_from(int W, int H, int y, const float *restrict m, int fw, int fh, const int *restrict ci, const float *restrict cf,
                     int *restrict X, int *restrict Y, int *restrict A, float *restrict line) {
    const float sx = (float)W / fw * 64.f, sy = (float)H / fh * 64.f;
    const float gy = clampf((y + .5f) * fh / H - .5f, 0, fh - 1);
    const int r = (int)gy, r2 = r + 1 < fh ? r + 1 : r;
    const float k = gy - r, xh = (W + 1) * 64.f, yh = (H + 1) * 64.f;
    for (int c = 0; c < 3; c++) {
        const float *a = m + c * fw * fh + r * fw, *b = m + c * fw * fh + r2 * fw;
        float *d = line + c * (fw + 1);
#pragma omp simd
        for (int x = 0; x < fw; x++) d[x] = a[x] + (b[x] - a[x]) * k;
        d[fw] = d[fw - 1];
    }
    const float *lx = line, *ly = line + fw + 1, *la = line + 2 * (fw + 1);
#pragma omp simd
    for (int x = 0; x < W; x++) {
        const int i = ci[x];
        const float f = cf[x];
        X[x] = (int)(clampf(x * 64.f + sx * (lx[i] + (lx[i + 1] - lx[i]) * f), -128.f, xh) + PAD * 64 + .5f);
        Y[x] = (int)(clampf(y * 64.f + sy * (ly[i] + (ly[i + 1] - ly[i]) * f), -128.f, yh) + PAD * 64 + .5f);
        A[x] = (int)((la[i] + (la[i + 1] - la[i]) * f) * 256.f + .5f);
    }
}

/* Fine detail carried from up to two AI key frames onto one enlarged frame.
 * soft: the enlarged frame without its own fine detail; own: with it (both W*H).
 * da, db: padded detail planes, 128 = none (db may be 0). ma, mb: 3 field planes: dx, dy, trust.
 * Where trust runs out the frame's own detail comes back, so nothing is ever invented there. */
int sm_carry(const uint8_t *soft, const uint8_t *own, int W, int H, const uint8_t *da, const float *ma,
             const uint8_t *db, const float *mb, int fw, int fh, uint8_t *dst) {
    int *buf = malloc(sizeof(int) * 8 * (size_t)(W + 8) + sizeof(float) * 3 * (size_t)(fw + 1));
    if (!buf) return 1;
    const int q = W + 8, s = W + 2 * PAD;
    int *X0 = buf, *Y0 = X0 + q, *A = Y0 + q, *X1 = A + q, *Y1 = X1 + q, *B = Y1 + q, *ci = B + q;
    float *cf = (float *)(ci + q), *line = cf + q;
    for (int x = 0; x < W; x++) {
        float g = clampf((x + .5f) * fw / W - .5f, 0, fw - 1);
        ci[x] = (int)g;
        cf[x] = g - ci[x];
    }
    memset(B, 0, sizeof(int) * (size_t)q);
    for (int y = 0; y < H; y++) {
        const uint8_t *so = soft + (size_t)y * W, *ow = own + (size_t)y * W;
        uint8_t *d = dst + (size_t)y * W;
        row_from(W, H, y, ma, fw, fh, ci, cf, X0, Y0, A, line);
        if (db) row_from(W, H, y, mb, fw, fh, ci, cf, X1, Y1, B, line);
        int x = 0;
#if defined(VEC)
        const __m256i S = _mm256_set1_epi32(s), half = _mm256_set1_epi32(32768), full = _mm256_set1_epi32(256), mid = _mm256_set1_epi32(128 << 8);
        const __m256i step = _mm256_setr_epi32(-256, -192, -128, -64, 0, 64, 128, 192);
        for (; x + 8 <= W; x += 8) {
            __m256i a = _mm256_loadu_si256((const __m256i *)(A + x)), b = _mm256_loadu_si256((const __m256i *)(B + x)), v = half;
            if (!_mm256_testz_si256(a, a)) {
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(X0 + x)), y0 = _mm256_loadu_si256((const __m256i *)(Y0 + x));
                __m256i p = together(x0, y0, X0[x + 4], Y0[x + 4], step) ? fetch_run(da, s, X0[x + 4] - 256, Y0[x + 4]) : fetch8(da, S, s, x0, y0);
                v = _mm256_add_epi32(v, _mm256_mullo_epi32(_mm256_sub_epi32(_mm256_srai_epi32(p, 4), mid), a));
            }
            if (!_mm256_testz_si256(b, b)) {
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(X1 + x)), y0 = _mm256_loadu_si256((const __m256i *)(Y1 + x));
                __m256i p = together(x0, y0, X1[x + 4], Y1[x + 4], step) ? fetch_run(db, s, X1[x + 4] - 256, Y1[x + 4]) : fetch8(db, S, s, x0, y0);
                v = _mm256_add_epi32(v, _mm256_mullo_epi32(_mm256_sub_epi32(_mm256_srai_epi32(p, 4), mid), b));
            }
            __m256i t = _mm256_add_epi32(a, b);
            __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(so + x))), f = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(ow + x)));
            __m256i c = _mm256_add_epi32(_mm256_mullo_epi32(e, t), _mm256_mullo_epi32(f, _mm256_sub_epi32(full, t)));
            v = _mm256_srai_epi32(_mm256_add_epi32(v, _mm256_slli_epi32(c, 8)), 16);
            __m128i z = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            _mm_storel_epi64((__m128i *)(d + x), _mm_packus_epi16(z, z));
        }
#elif defined(VEC4)
        const __m128i half = _mm_set1_epi32(32768), full = _mm_set1_epi32(256), mid = _mm_set1_epi32(128 << 8);
        for (; x + 8 <= W; x += 8) {
            __m128i p[2], g[2], v[2];
            int an = 0, bn = 0;
            for (int i = 0; i < 8; i++) { an |= A[x + i]; bn |= B[x + i]; }
            if (an) fetch4(da, s, X0 + x, Y0 + x, p, p + 1); else p[0] = p[1] = _mm_set1_epi32(128 << 12);
            if (bn) fetch4(db, s, X1 + x, Y1 + x, g, g + 1); else g[0] = g[1] = _mm_set1_epi32(128 << 12);
            for (int i = 0; i < 2; i++) {
                __m128i a = _mm_loadu_si128((const __m128i *)(A + x + 4 * i)), b = _mm_loadu_si128((const __m128i *)(B + x + 4 * i)), t = _mm_add_epi32(a, b);
                __m128i w = _mm_add_epi32(_mm_mullo_epi32(_mm_sub_epi32(_mm_srai_epi32(p[i], 4), mid), a), _mm_mullo_epi32(_mm_sub_epi32(_mm_srai_epi32(g[i], 4), mid), b));
                int32_t e, f;
                memcpy(&e, so + x + 4 * i, 4); memcpy(&f, ow + x + 4 * i, 4);
                __m128i c = _mm_add_epi32(_mm_mullo_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(e)), t), _mm_mullo_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(f)), _mm_sub_epi32(full, t)));
                v[i] = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(w, half), _mm_slli_epi32(c, 8)), 16);
            }
            __m128i z = _mm_packs_epi32(v[0], v[1]);
            _mm_storel_epi64((__m128i *)(d + x), _mm_packus_epi16(z, z));
        }
#endif
        for (; x < W; x++) {
            int v = 32768 + ((so[x] * (A[x] + B[x]) + ow[x] * (256 - A[x] - B[x])) << 8);
            if (A[x]) v += ((pix(da, s, X0[x], Y0[x]) >> 4) - (128 << 8)) * A[x];
            if (B[x]) v += ((pix(db, s, X1[x], Y1[x]) >> 4) - (128 << 8)) * B[x];
            v >>= 16;
            d[x] = v < 0 ? 0 : v > 255 ? 255 : v;
        }
    }
    free(buf);
    return 0;
}
