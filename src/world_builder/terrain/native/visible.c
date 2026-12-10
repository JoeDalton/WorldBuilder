/* Asteroid fields' visible pass (world_builder.asteroids.population
 * Population.visible, issue #14): per frame, over the rocks held, those big
 * enough on screen and within their class's limit, inside some view, at the
 * coarsest level of detail whose error stays under the limit (with
 * hysteresis), grouped by (prototype, level). The numpy reference's
 * arithmetic in its order, so both choose the same rocks.
 *
 * The rocks are walked by blocks of cells, not slot by slot: each class's
 * slots in its cell index's order, whose keys run block by block (a block
 * KEY_BLOCK cells a side: population._cell_keys), and a block whose box
 * proves that none of its rocks can be drawn nor near is passed over whole
 * (each rock's test was 1.2 ms a frame over a ring's 140,000, 0.2 % of them
 * in view; a row of cells held 1.2 rocks). Every other rock is tested as
 * before, and the slots drawn come out in slot order within a bucket, as
 * the slot by slot pass gave them.
 *
 * Plain C99; built into the noise library without floating-point
 * contraction (scripts/build_native.sh). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WB_API __declspec(dllexport)
#else
#define WB_API __attribute__((visibility("default")))
#endif

/* population.SLOT_DTYPE: what the pass reads of a rock held. */
typedef struct {
  double centre[3];
  double radius;
  int32_t cls;
  int32_t proto;
} WbSlot;

/* A block's cells a side (population.KEY_BLOCK), its bits per axis, the
 * bits of a cell within it. */
#define BLOCK_BITS 3
#define BLOCK_CELLS (1 << BLOCK_BITS)
#define LOCAL_BITS (3 * BLOCK_BITS)
/* A box's tests err this much on the side of testing its rocks. */
#define REL_SLACK 1e-9

typedef struct {
  const WbSlot *slots;
  const uint8_t *ready, *hidden;
  int8_t *lod;
  const double *camera, *planes, *errors, *limits;
  int32_t views, levels;
  double ppr, min_px, lod_error_px, hysteresis, near_radius, near_factor;
  uint64_t *drawn_bits;
  int32_t *bucket_of;
  int64_t *near, *counts;
  int64_t drawn, range, close;
} Pass;

/* One rock: the slot by slot pass's test, in its order. */
static void rock(Pass *p, int64_t i) {
  const WbSlot *r = p->slots + i;
  double x, y, z, dist, scale;
  int inside = 0, v, k, l, chosen, previous, levels = p->levels;
  int32_t b;
  x = r->centre[0] - p->camera[0];
  y = r->centre[1] - p->camera[1];
  z = r->centre[2] - p->camera[2];
  dist = sqrt(x * x + y * y + z * z);
  if (r->radius >= p->near_radius && dist < p->near_factor * r->radius)
    p->near[p->close++] = i;
  if (!p->ready[i] || (p->hidden && p->hidden[i])) return;
  scale = r->radius * p->ppr / (dist > 1e-6 ? dist : 1e-6);
  if (!(2.0 * scale >= p->min_px) || !(dist <= p->limits[r->cls])) return;
  p->range++;
  for (v = 0; v < p->views && !inside; v++) {
    const double *q = p->planes + 12 * v;
    inside = 1;
    for (k = 0; k < 4; k++) {
      const double *m = q + 3 * k;
      if (x * m[0] + y * m[1] + z * m[2] < -r->radius) {
        inside = 0;
        break;
      }
    }
  }
  if (!inside) return;
  previous = p->lod[i];
  chosen = levels - 1;
  for (l = 0; l < levels; l++) {
    double pixels = p->errors[(int64_t)r->proto * levels + l] * scale;
    int fits = pixels <= p->lod_error_px;
    if (l < previous) fits = fits && pixels * p->hysteresis <= p->lod_error_px;
    if (l == levels - 1) fits = 1;
    if (fits) {
      chosen = l;
      break;
    }
  }
  p->lod[i] = (int8_t)chosen;
  b = r->proto * levels + chosen;
  p->bucket_of[i] = b;
  p->drawn_bits[i >> 6] |= (uint64_t)1 << (i & 63);
  p->counts[b]++;
  p->drawn++;
}

/* The box [lo, hi] (relative to the camera): its nearest and farthest
 * distances to the camera. */
static void box_distances(const double *lo, const double *hi, double *near,
                          double *far) {
  double n = 0.0, f = 0.0, d;
  int a;
  for (a = 0; a < 3; a++) {
    d = lo[a] > 0.0 ? lo[a] : (hi[a] < 0.0 ? -hi[a] : 0.0);
    n += d * d;
    d = fabs(lo[a]) > fabs(hi[a]) ? fabs(lo[a]) : fabs(hi[a]);
    f += d * d;
  }
  *near = sqrt(n);
  *far = sqrt(f);
}

/* Whether every point of the box lies more than *reach* behind some side
 * plane of every view (a rock of radius <= reach centred there is in none). */
static int box_outside(const Pass *p, const double *lo, const double *hi,
                       double reach) {
  int v, k, a;
  for (v = 0; v < p->views; v++) {
    const double *q = p->planes + 12 * v;
    int out = 0;
    for (k = 0; k < 4 && !out; k++) {
      const double *m = q + 3 * k;
      double most = 0.0;
      for (a = 0; a < 3; a++) most += m[a] > 0.0 ? hi[a] * m[a] : lo[a] * m[a];
      out = most < -reach;
    }
    if (!out) return 0;
  }
  return 1;
}

static uint32_t lowest_bit(uint64_t word) {
  uint32_t bit = 0;
  while (!(word & 1)) {
    word >>= 1;
    bit++;
  }
  return bit;
}

/* slots: (n,) what is held of each slot; ready: (n,) on the GPU; hidden:
 * (n,) drawn as terrain (NULL: none); lod: (n,) each slot's level, in and
 * out (-1: none yet); planes: (views, 4, 3) inward normals through the
 * camera; errors: (prototypes, levels) in units of the radius; limits:
 * (classes,) no rock of a class farther.
 *
 * The rocks held, by class: keys[c] (lengths[c],) the class's cell keys,
 * sorted (population._cell_keys: a block's index, row-major, then the cell
 * within it), keyed[c] the slot of each; boxes (classes, 6): the class's
 * first cell and its blocks' count along x, y, z; sizes (classes, 3): its
 * cells' edge, its least and its greatest radius. count_range: whether *in_range is wanted (every rock that
 * may be within its distance tested: no group passed over for being out of
 * view only).
 *
 * Scratch: drawn_bits ((n + 63) / 64,) all zero, left zero; bucket_of (n,);
 * next (prototypes * levels,).
 *
 * out: (n,) the slots drawn, grouped by bucket (prototype * levels +
 * level), in slot order within one; counts: (prototypes * levels,). near:
 * (n,) the live slots of radius >= near_radius closer than near_factor
 * radii, in slot order, their count in *near_count. Returns the slots
 * drawn, the rocks in range (any view) in *in_range (when count_range). */
WB_API int64_t wb_asteroid_visible(
    const WbSlot *slots, const uint8_t *ready, const uint8_t *hidden, int64_t n,
    int8_t *lod, const double *camera, const double *planes, int32_t views,
    double ppr, double min_px, double lod_error_px, double hysteresis,
    const double *errors, int32_t prototypes, int32_t levels,
    const double *limits, double near_radius, double near_factor,
    int32_t classes, const int64_t *const *keys, const int64_t *const *keyed,
    const int64_t *lengths, const int64_t *boxes, const double *sizes,
    int32_t count_range, uint64_t *drawn_bits, int32_t *bucket_of,
    int64_t *next, int64_t *near, int64_t *near_count, int64_t *out,
    int64_t *counts, int64_t *in_range) {
  Pass p;
  int64_t buckets = (int64_t)prototypes * levels, b, w, words, at, i, j;
  int32_t c;
  p.slots = slots;
  p.ready = ready;
  p.hidden = hidden;
  p.lod = lod;
  p.camera = camera;
  p.planes = planes;
  p.errors = errors;
  p.limits = limits;
  p.views = views;
  p.levels = levels;
  p.ppr = ppr;
  p.min_px = min_px;
  p.lod_error_px = lod_error_px;
  p.hysteresis = hysteresis;
  p.near_radius = near_radius;
  p.near_factor = near_factor;
  p.drawn_bits = drawn_bits;
  p.bucket_of = bucket_of;
  p.near = near;
  p.counts = counts;
  p.drawn = p.range = p.close = 0;
  for (b = 0; b < buckets; b++) counts[b] = 0;
  for (c = 0; c < classes; c++) {
    const int64_t *key = keys[c], *slot = keyed[c], *box = boxes + 6 * c;
    const double cell = sizes[3 * c], lo_r = sizes[3 * c + 1],
                 hi_r = sizes[3 * c + 2];
    const int64_t sy = box[4], sz = box[5], length = lengths[c];
    /* No rock of the class farther is in range; none nearer is out. */
    double reach_hi = min_px > 0.0 ? 2.0 * hi_r * ppr / min_px : INFINITY;
    double reach_lo = min_px > 0.0 ? 2.0 * lo_r * ppr / min_px : INFINITY;
    double out_of_range = reach_hi < limits[c] ? reach_hi : limits[c];
    double all_in_range = reach_lo < limits[c] ? reach_lo : limits[c];
    double near_reach = hi_r >= near_radius ? near_factor * hi_r : -1.0;
    i = 0;
    while (i < length) {
      int64_t block = key[i] >> LOCAL_BITS, bx, by, bz, t;
      double lo[3], hi[3], slack, nearest, farthest, edge;
      int a, test;
      j = i + 1;
      while (j < length && (key[j] >> LOCAL_BITS) == block) j++;
      bz = block % sz;
      t = block / sz;
      by = t % sy;
      bx = t / sy;
      edge = BLOCK_CELLS * cell;
      lo[0] = (double)(box[0] + bx * BLOCK_CELLS) * cell;
      lo[1] = (double)(box[1] + by * BLOCK_CELLS) * cell;
      lo[2] = (double)(box[2] + bz * BLOCK_CELLS) * cell;
      slack = 1e-6 * cell;
      for (a = 0; a < 3; a++) {
        double s;
        hi[a] = lo[a] + edge;
        s = slack + REL_SLACK * (fabs(lo[a]) + fabs(hi[a]));
        lo[a] = lo[a] - camera[a] - s - REL_SLACK * fabs(camera[a]);
        hi[a] = hi[a] - camera[a] + s + REL_SLACK * fabs(camera[a]);
      }
      box_distances(lo, hi, &nearest, &farthest);
      if (nearest * (1.0 - REL_SLACK) < near_reach) {
        test = 1; /* a rock near: the box tells nothing */
      } else if (nearest * (1.0 - REL_SLACK) > out_of_range) {
        test = 0; /* none in range */
      } else if (box_outside(&p, lo, hi, hi_r * (1.0 + REL_SLACK))) {
        /* in no view: only their count in range wanted */
        if (!count_range) {
          test = 0;
        } else if (farthest * (1.0 + REL_SLACK) < all_in_range &&
                   farthest > 1e-6) {
          int64_t k;
          for (k = i; k < j; k++) {
            int64_t s = slot[k];
            p.range += ready[s] && !(hidden && hidden[s]);
          }
          test = 0;
        } else {
          test = 1;
        }
      } else {
        test = 1;
      }
      if (test) {
        int64_t k;
        for (k = i; k < j; k++) rock(&p, slot[k]);
      }
      i = j;
    }
  }
  /* The slots drawn in slot order, by a counting sort on their buckets. */
  for (b = 0, at = 0; b < buckets; b++) {
    next[b] = at;
    at += counts[b];
  }
  words = (n + 63) / 64;
  for (w = 0; w < words; w++) {
    uint64_t word = drawn_bits[w];
    while (word) {
      int64_t s = w * 64 + lowest_bit(word);
      out[next[bucket_of[s]]++] = s;
      word &= word - 1;
    }
    drawn_bits[w] = 0;
  }
  /* The rocks near in slot order (a handful). */
  for (i = 1; i < p.close; i++) {
    int64_t s = near[i];
    for (j = i - 1; j >= 0 && near[j] > s; j--) near[j + 1] = near[j];
    near[j + 1] = s;
  }
  *in_range = p.range;
  *near_count = p.close;
  return p.drawn;
}
