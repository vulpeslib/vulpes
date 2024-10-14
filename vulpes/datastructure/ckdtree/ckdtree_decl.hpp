#ifndef CKDTREE_CPP_DECL
#define CKDTREE_CPP_DECL

// code is **very heavily** inspired by scipy
// see:
// https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html
// https://github.com/scipy/scipy/tree/main/scipy/spatial/ckdtree/src

// 2024-09-19, commit 431dcf3

// Most notable differences:
// - the space dimension is specified as a template parameter
// - `_less`, `_greater` are removed from `ckdtreenode` to save space
// - `p` norm and periodic bounding box are passed as template parameters

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ios>
#include <new>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

#define tree_buffer_root(buf) (&(buf)[0][0])
#define CKDTREE_LIKELY(x) __builtin_expect(!!(x), 1)
#define CKDTREE_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define CKDTREE_PREFETCH(x, rw, loc) __builtin_prefetch((x), (rw), (loc))
#define ckdtree_fmax(x, y) std::max(x, y)
#define ckdtree_fmin(x, y) std::min(x, y)
#define ckdtree_fabs(x) std::abs(x)

namespace scipy {
using ckdtree_intp_t = intptr_t;

struct coo_entry {
  ckdtree_intp_t i;
  ckdtree_intp_t j;
  double v;
};

struct ordered_pair {
  ckdtree_intp_t i;
  ckdtree_intp_t j;

  bool operator==(const ordered_pair &other) const {
    return (i == other.i) && (j == other.j);
  }
};

inline void add_ordered_pair(std::vector<ordered_pair> *results,
                             const ckdtree_intp_t i, const ckdtree_intp_t j) {
  if (i > j) {
    ordered_pair p = {j, i};
    results->push_back(p);
  } else {
    ordered_pair p = {i, j};
    results->push_back(p);
  }
}

struct ckdtreenode {
  ckdtree_intp_t split_dim;
  ckdtree_intp_t children;
  double split;
  ckdtree_intp_t start_idx;
  ckdtree_intp_t end_idx;
  ckdtreenode *less;
  ckdtreenode *greater;
};

template <ckdtree_intp_t Dim>
struct ckdtree {
  static constexpr ckdtree_intp_t m = Dim;
  // tree structure
  std::vector<ckdtreenode> *tree_buffer;
  ckdtreenode *ctree;
  // meta data
  const double *raw_data;
  ckdtree_intp_t n;
  ckdtree_intp_t leafsize;
  double *raw_maxes;
  double *raw_mins;
  ckdtree_intp_t *raw_indices;
  double *raw_boxsize_data;
};

/* Build methods in C++ for better speed and GIL release */

template <ckdtree_intp_t Dim>
static ckdtree_intp_t build_ckdtree(ckdtree<Dim> *self,
                                    ckdtree_intp_t start_idx, intptr_t end_idx,
                                    double *maxes, double *mins,
                                    const int _median, const int _compact) {
  const ckdtree_intp_t m = self->m;
  const double *data = self->raw_data;
  ckdtree_intp_t *indices = (intptr_t *)(self->raw_indices);

  ckdtreenode new_node = {}, *n, *root;
  ckdtree_intp_t node_index, less, greater;
  ckdtree_intp_t i, j, p, d;
  double size, split, minval, maxval;

  /* put a new node into the node stack */
  self->tree_buffer->push_back(new_node);
  node_index = self->tree_buffer->size() - 1;
  root = tree_buffer_root(self->tree_buffer);
  n = root + node_index;
  memset(n, 0, sizeof(n[0]));

  n->start_idx = start_idx;
  n->end_idx = end_idx;
  n->children = end_idx - start_idx;

  if (end_idx - start_idx <= self->leafsize) {
    /* below brute force limit, return leafnode */
    n->split_dim = -1;
    return node_index;
  } else {
    if (_compact) {
      /* Recompute hyperrectangle bounds. This should lead to a more
       * compact kd-tree but comes at the expense of larger construction
       * time. However, construction time is usually dwarfed by the
       * query time by orders of magnitude.
       */
      const double *tmp_data_point;
      tmp_data_point = data + indices[start_idx] * m;
      for (i = 0; i < m; ++i) {
        maxes[i] = tmp_data_point[i];
        mins[i] = tmp_data_point[i];
      }
      for (j = start_idx + 1; j < end_idx; ++j) {
        tmp_data_point = data + indices[j] * m;
        for (i = 0; i < m; ++i) {
          double tmp = tmp_data_point[i];
          maxes[i] = maxes[i] > tmp ? maxes[i] : tmp;
          mins[i] = mins[i] < tmp ? mins[i] : tmp;
        }
      }
    }

    /* split on the dimension with largest spread */
    d = 0;
    size = 0;
    for (i = 0; i < m; ++i) {
      if (maxes[i] - mins[i] > size) {
        d = i;
        size = maxes[i] - mins[i];
      }
    }
    maxval = maxes[d];
    minval = mins[d];
    if (maxval == minval) {
      /* all points are identical; warn user?
       * return leafnode
       */
      n->split_dim = -1;
      return node_index;
    }

    /* construct new inner node */
    auto index_compare = [=](ckdtree_intp_t a, ckdtree_intp_t b) {
      const double point_a = data[a * m + d];
      const double point_b = data[b * m + d];
      return point_a < point_b;
    };

    auto partition_pivot = [=](ckdtree_intp_t *first, ckdtree_intp_t *last,
                               double pivot) {
      const auto partition_ptr = std::partition(
          first, last,
          [&](ckdtree_intp_t a) { return !(data[a * m + d] >= pivot); });
      return partition_ptr - indices;
    };

    if (_median) {
      /* split on median to create a balanced tree
       * adopted from scikit-learn
       */
      const auto n_points = end_idx - start_idx;
      auto *node_indices = indices + start_idx;
      auto mid = node_indices + n_points / 2;
      std::nth_element(node_indices, mid, node_indices + n_points,
                       index_compare);

      split = data[*mid * m + d];
      p = partition_pivot(node_indices, mid, split);
    } else {
      /* split with the sliding midpoint rule */
      split = (maxval + minval) / 2;

      p = partition_pivot(indices + start_idx, indices + end_idx, split);
    }

    /* slide midpoint if necessary */
    if (p == start_idx) {
      /* no points less than split */
      auto min_idx = *std::min_element(indices + start_idx, indices + end_idx,
                                       index_compare);
      split = std::nextafter(data[min_idx * m + d], HUGE_VAL);
      p = partition_pivot(indices + start_idx, indices + end_idx, split);
    } else if (p == end_idx) {
      /* no points greater than split */
      auto max_idx = *std::max_element(indices + start_idx, indices + end_idx,
                                       index_compare);
      split = data[max_idx * m + d];
      p = partition_pivot(indices + start_idx, indices + end_idx, split);
    }

    if (p == start_idx || p == end_idx) {
      // All children are equal in this dimension, try again with new bounds
      assert(!_compact);
      self->tree_buffer->pop_back();
      std::vector<double> tmp_bounds(2 * m);
      double *tmp_mins = &tmp_bounds[0];
      std::copy_n(mins, m, tmp_mins);
      double *tmp_maxes = &tmp_bounds[m];
      std::copy_n(maxes, m, tmp_maxes);

      const auto fixed_val = data[indices[start_idx] * m + d];
      tmp_mins[d] = fixed_val;
      tmp_maxes[d] = fixed_val;

      return build_ckdtree<Dim>(self, start_idx, end_idx, tmp_maxes, tmp_mins,
                                _median, _compact);
    }

    if (_compact) {
      less = build_ckdtree(self, start_idx, p, maxes, mins, _median, _compact);
      greater = build_ckdtree(self, p, end_idx, maxes, mins, _median, _compact);
    } else {
      std::vector<double> tmp(m);
      double *mids = &tmp[0];

      for (i = 0; i < m; ++i) mids[i] = maxes[i];
      mids[d] = split;
      less = build_ckdtree(self, start_idx, p, mids, mins, _median, _compact);

      for (i = 0; i < m; ++i) mids[i] = mins[i];
      mids[d] = split;
      greater = build_ckdtree(self, p, end_idx, maxes, mids, _median, _compact);
    }

    /* recompute n because std::vector can
     * reallocate its internal buffer
     */
    root = tree_buffer_root(self->tree_buffer);
    n = root + node_index;
    /* fill in entries */
    n->less = reinterpret_cast<decltype(n->less)>(less);
    n->greater = reinterpret_cast<decltype(n->greater)>(greater);
    n->split_dim = d;
    n->split = split;

    return node_index;
  }
}

/* Interval arithmetic
 * ===================
 */

struct Rectangle {
  const ckdtree_intp_t m;

  /* the last const is to allow const Rectangle to use these functions;
   * also notice we had to mark buf mutable to avoid writing non const version
   * of the same accessors. */
  double *maxes() const { return &buf[0]; }
  double *mins() const { return &buf[0] + m; }

  Rectangle(const ckdtree_intp_t _m, const double *_mins, const double *_maxes)
      : m(_m), buf(2 * m) {
    /* copy array data */
    /* FIXME: use std::vector ? */
    std::memcpy((void *)mins(), (void *)_mins, m * sizeof(double));
    std::memcpy((void *)maxes(), (void *)_maxes, m * sizeof(double));
  };

  Rectangle(const Rectangle &rect) : m(rect.m), buf(rect.buf) {};

 private:
  mutable std::vector<double> buf;
};

/*
 * Rectangle-to-rectangle distance tracker
 * =======================================
 *
 * The logical unit that repeats over and over is to keep track of the
 * maximum and minimum distances between points in two hyperrectangles
 * as these rectangles are successively split.
 *
 * Example
 * -------
 * node1 encloses points in rect1, node2 encloses those in rect2
 *
 * cdef RectRectDistanceTracker dist_tracker
 * dist_tracker = RectRectDistanceTracker(rect1, rect2, p)
 *
 * ...
 *
 * if dist_tracker.min_distance < ...:
 *     ...
 *
 * dist_tracker.push_less_of(1, node1)
 * do_something(node1.less, dist_tracker)
 * dist_tracker.pop()
 *
 * dist_tracker.push_greater_of(1, node1)
 * do_something(node1.greater, dist_tracker)
 * dist_tracker.pop()
 *
 * Notice that Point is just a reduced case of Rectangle where
 * mins == maxes.
 *
 */

struct RR_stack_item {
  ckdtree_intp_t which;
  ckdtree_intp_t split_dim;
  double min_along_dim;
  double max_along_dim;
  double min_distance;
  double max_distance;
};

const ckdtree_intp_t LESS = 1;
const ckdtree_intp_t GREATER = 2;

template <typename MinMaxDist, ckdtree_intp_t Dim>
struct RectRectDistanceTracker {
  const ckdtree<Dim> *tree;
  Rectangle rect1;
  Rectangle rect2;
  double p;
  double epsfac;
  double upper_bound;
  double min_distance;
  double max_distance;

  ckdtree_intp_t stack_size;
  ckdtree_intp_t stack_max_size;
  std::vector<RR_stack_item> stack_arr;
  RR_stack_item *stack;

  /* if min/max distance / adjustment is less than this,
   * we believe the incremental tracking is inaccurate */
  double inaccurate_distance_limit;

  void _resize_stack(const ckdtree_intp_t new_max_size) {
    stack_arr.resize(new_max_size);
    stack = &stack_arr[0];
    stack_max_size = new_max_size;
  };

  RectRectDistanceTracker(const ckdtree<Dim> *_tree, const Rectangle &_rect1,
                          const Rectangle &_rect2, const double _p,
                          const double eps, const double _upper_bound)
      : tree(_tree), rect1(_rect1), rect2(_rect2), stack_arr(8) {
    if (rect1.m != rect2.m) {
      const char *msg = "rect1 and rect2 have different dimensions";
      throw std::invalid_argument(msg);  // raises ValueError
    }

    p = _p;

    /* internally we represent all distances as distance ** p */
    if (CKDTREE_LIKELY(p == 2.0))
      upper_bound = _upper_bound * _upper_bound;
    else if ((!std::isinf(p)) && (!std::isinf(_upper_bound)))
      upper_bound = std::pow(_upper_bound, p);
    else
      upper_bound = _upper_bound;

    /* fiddle approximation factor */
    if (CKDTREE_LIKELY(p == 2.0)) {
      double tmp = 1. + eps;
      epsfac = 1. / (tmp * tmp);
    } else if (eps == 0.)
      epsfac = 1.;
    else if (std::isinf(p))
      epsfac = 1. / (1. + eps);
    else
      epsfac = 1. / std::pow((1. + eps), p);

    stack = &stack_arr[0];
    stack_max_size = 8;
    stack_size = 0;

    /* Compute initial min and max distances */
    MinMaxDist::rect_rect_p(tree, rect1, rect2, p, &min_distance,
                            &max_distance);
    if (std::isinf(max_distance)) {
      const char *msg =
          "Encountering floating point overflow. "
          "The value of p too large for this dataset; "
          "For such large p, consider using the special case p=np.inf . ";
      throw std::invalid_argument(msg);  // raises ValueError
    }
    inaccurate_distance_limit = max_distance;
  };

  void push(const ckdtree_intp_t which, const intptr_t direction,
            const ckdtree_intp_t split_dim, const double split_val) {
    const double p = this->p;
    /* subnomial is 1 if round-off is expected to taint the incremental distance
     * tracking. in that case we always recompute the distances. Recomputing
     * costs more calls to pow, thus if the round-off error does not seem to
     * wipe out the value, then we still do the incremental update.
     * */
    int subnomial = 0;

    Rectangle *rect;
    if (which == 1)
      rect = &rect1;
    else
      rect = &rect2;

    /* push onto stack */
    if (stack_size == stack_max_size) _resize_stack(stack_max_size * 2);

    RR_stack_item *item = &stack[stack_size];
    ++stack_size;
    item->which = which;
    item->split_dim = split_dim;
    item->min_distance = min_distance;
    item->max_distance = max_distance;
    item->min_along_dim = rect->mins()[split_dim];
    item->max_along_dim = rect->maxes()[split_dim];

    /* update min/max distances */
    double min1, max1;
    double min2, max2;

    MinMaxDist::interval_interval_p(tree, rect1, rect2, split_dim, p, &min1,
                                    &max1);

    if (direction == LESS)
      rect->maxes()[split_dim] = split_val;
    else
      rect->mins()[split_dim] = split_val;

    MinMaxDist::interval_interval_p(tree, rect1, rect2, split_dim, p, &min2,
                                    &max2);

    subnomial = subnomial || (min_distance < inaccurate_distance_limit ||
                              max_distance < inaccurate_distance_limit);

    subnomial = subnomial || ((min1 != 0 && min1 < inaccurate_distance_limit) ||
                              max1 < inaccurate_distance_limit);
    subnomial = subnomial || ((min2 != 0 && min2 < inaccurate_distance_limit) ||
                              max2 < inaccurate_distance_limit);
    subnomial = subnomial || (min_distance < inaccurate_distance_limit ||
                              max_distance < inaccurate_distance_limit);

    if (CKDTREE_UNLIKELY(subnomial)) {
      MinMaxDist::rect_rect_p(tree, rect1, rect2, p, &min_distance,
                              &max_distance);
    } else {
      min_distance += (min2 - min1);
      max_distance += (max2 - max1);
    }
  };

  inline void push_less_of(const ckdtree_intp_t which,
                           const ckdtreenode *node) {
    push(which, LESS, node->split_dim, node->split);
  };

  inline void push_greater_of(const ckdtree_intp_t which,
                              const ckdtreenode *node) {
    push(which, GREATER, node->split_dim, node->split);
  };

  inline void pop() {
    /* pop from stack */
    --stack_size;

    /* assert stack_size >= 0 */
    if (CKDTREE_UNLIKELY(stack_size < 0)) {
      const char *msg = "Bad stack size. This error should never occur.";
      throw std::logic_error(msg);
    }

    RR_stack_item *item = &stack[stack_size];
    min_distance = item->min_distance;
    max_distance = item->max_distance;

    if (item->which == 1) {
      rect1.mins()[item->split_dim] = item->min_along_dim;
      rect1.maxes()[item->split_dim] = item->max_along_dim;
    } else {
      rect2.mins()[item->split_dim] = item->min_along_dim;
      rect2.maxes()[item->split_dim] = item->max_along_dim;
    }
  };
};

template <typename Dist1D, ckdtree_intp_t Dim>
struct BaseMinkowskiDistPp {
  /* 1-d pieces
   * These should only be used if p != infinity
   */

  static inline void interval_interval_p(const ckdtree<Dim> *tree,
                                         const Rectangle &rect1,
                                         const Rectangle &rect2,
                                         const ckdtree_intp_t k, const double p,
                                         double *min, double *max) {
    /* Compute the minimum/maximum distance along dimension k between points in
     * two hyperrectangles.
     */
    Dist1D::interval_interval(tree, rect1, rect2, k, min, max);
    *min = std::pow(*min, p);
    *max = std::pow(*max, p);
  }

  static inline void rect_rect_p(const ckdtree<Dim> *tree,
                                 const Rectangle &rect1, const Rectangle &rect2,
                                 const double p, double *min, double *max) {
    *min = 0.;
    *max = 0.;
    for (ckdtree_intp_t i = 0; i < rect1.m; ++i) {
      double min_, max_;

      Dist1D::interval_interval(tree, rect1, rect2, i, &min_, &max_);

      *min += std::pow(min_, p);
      *max += std::pow(max_, p);
    }
  }

  static inline double point_point_p(const ckdtree<Dim> *tree, const double *x,
                                     const double *y, const double p,
                                     const ckdtree_intp_t k,
                                     const double upperbound) {
    /*
     * Compute the distance between x and y
     *
     * Computes the Minkowski p-distance to the power p between two points.
     * If the distance**p is larger than upperbound, then any number larger
     * than upperbound may be returned (the calculation is truncated).
     */

    ckdtree_intp_t i;
    double r, r1;
    r = 0;
    for (i = 0; i < k; ++i) {
      r1 = Dist1D::point_point(tree, x, y, i);
      r += std::pow(r1, p);
      if (r > upperbound) return r;
    }
    return r;
  }

  static inline double distance_p(const double s, const double p) {
    return std::pow(s, p);
  }
};

template <typename Dist1D, ckdtree_intp_t Dim>
struct BaseMinkowskiDistP1 : public BaseMinkowskiDistPp<Dist1D, Dim> {
  static inline void interval_interval_p(const ckdtree<Dim> *tree,
                                         const Rectangle &rect1,
                                         const Rectangle &rect2,
                                         const ckdtree_intp_t k, const double p,
                                         double *min, double *max) {
    /* Compute the minimum/maximum distance along dimension k between points in
     * two hyperrectangles.
     */
    Dist1D::interval_interval(tree, rect1, rect2, k, min, max);
  }

  static inline void rect_rect_p(const ckdtree<Dim> *tree,
                                 const Rectangle &rect1, const Rectangle &rect2,
                                 const double p, double *min, double *max) {
    *min = 0.;
    *max = 0.;
    for (ckdtree_intp_t i = 0; i < rect1.m; ++i) {
      double min_, max_;

      Dist1D::interval_interval(tree, rect1, rect2, i, &min_, &max_);

      *min += min_;
      *max += max_;
    }
  }

  static inline double point_point_p(const ckdtree<Dim> *tree, const double *x,
                                     const double *y, const double,
                                     const ckdtree_intp_t k,
                                     const double upperbound) {
    ckdtree_intp_t i;
    double r;
    r = 0;
    for (i = 0; i < k; ++i) {
      r += Dist1D::point_point(tree, x, y, i);
      if (r > upperbound) return r;
    }
    return r;
  }

  static inline double distance_p(const double s, const double) { return s; }
};

template <typename Dist1D, ckdtree_intp_t Dim>
struct BaseMinkowskiDistPinf : public BaseMinkowskiDistPp<Dist1D, Dim> {
  static inline void interval_interval_p(const ckdtree<Dim> *tree,
                                         const Rectangle &rect1,
                                         const Rectangle &rect2,
                                         const ckdtree_intp_t k, double p,
                                         double *min, double *max) {
    return rect_rect_p(tree, rect1, rect2, p, min, max);
  }

  static inline void rect_rect_p(const ckdtree<Dim> *tree,
                                 const Rectangle &rect1, const Rectangle &rect2,
                                 const double p, double *min, double *max) {
    *min = 0.;
    *max = 0.;
    for (ckdtree_intp_t i = 0; i < rect1.m; ++i) {
      double min_, max_;

      Dist1D::interval_interval(tree, rect1, rect2, i, &min_, &max_);

      *min = ckdtree_fmax(*min, min_);
      *max = ckdtree_fmax(*max, max_);
    }
  }

  static inline double point_point_p(const ckdtree<Dim> *tree, const double *x,
                                     const double *y, const double,
                                     const ckdtree_intp_t k,
                                     const double upperbound) {
    ckdtree_intp_t i;
    double r;
    r = 0;
    for (i = 0; i < k; ++i) {
      r = ckdtree_fmax(r, Dist1D::point_point(tree, x, y, i));
      if (r > upperbound) return r;
    }
    return r;
  }
  static inline double distance_p(const double s, const double) { return s; }
};

template <typename Dist1D, ckdtree_intp_t Dim>
struct BaseMinkowskiDistP2 : public BaseMinkowskiDistPp<Dist1D, Dim> {
  static inline void interval_interval_p(const ckdtree<Dim> *tree,
                                         const Rectangle &rect1,
                                         const Rectangle &rect2,
                                         const ckdtree_intp_t k, const double,
                                         double *min, double *max) {
    /* Compute the minimum/maximum distance along dimension k between points in
     * two hyperrectangles.
     */
    Dist1D::interval_interval(tree, rect1, rect2, k, min, max);
    *min *= *min;
    *max *= *max;
  }

  static inline void rect_rect_p(const ckdtree<Dim> *tree,
                                 const Rectangle &rect1, const Rectangle &rect2,
                                 const double, double *min, double *max) {
    *min = 0.;
    *max = 0.;
    for (ckdtree_intp_t i = 0; i < rect1.m; ++i) {
      double min_, max_;

      Dist1D::interval_interval(tree, rect1, rect2, i, &min_, &max_);
      min_ *= min_;
      max_ *= max_;

      *min += min_;
      *max += max_;
    }
  }
  static inline double

  point_point_p(const ckdtree<Dim> *tree, const double *x, const double *y,
                const double, const ckdtree_intp_t k, const double upperbound) {
    ckdtree_intp_t i;
    double r;
    r = 0;
    for (i = 0; i < k; ++i) {
      double r1 = Dist1D::point_point(tree, x, y, i);
      r += r1 * r1;
      if (r > upperbound) return r;
    }
    return r;
  }
  static inline double distance_p(const double s, const double) {
    return s * s;
  }
};

template <ckdtree_intp_t Dim>
struct PlainDist1D {
  static inline double side_distance_from_min_max(const ckdtree<Dim> *,
                                                  const double x,
                                                  const double min,
                                                  const double max,
                                                  const ckdtree_intp_t) {
    double s, t;
    s = 0;
    t = x - max;
    if (t > s) {
      s = t;
    } else {
      t = min - x;
      if (t > s) s = t;
    }
    return s;
  }
  static inline void interval_interval(const ckdtree<Dim> *,
                                       const Rectangle &rect1,
                                       const Rectangle &rect2,
                                       const ckdtree_intp_t k, double *min,
                                       double *max) {
    /* Compute the minimum/maximum distance along dimension k between points in
     * two hyperrectangles.
     */
    *min = ckdtree_fmax(0., fmax(rect1.mins()[k] - rect2.maxes()[k],
                                 rect2.mins()[k] - rect1.maxes()[k]));
    *max = ckdtree_fmax(rect1.maxes()[k] - rect2.mins()[k],
                        rect2.maxes()[k] - rect1.mins()[k]);
  }

  static inline double point_point(const ckdtree<Dim> *, const double *x,
                                   const double *y, const ckdtree_intp_t k) {
    return ckdtree_fabs(x[k] - y[k]);
  }
};

template <ckdtree_intp_t Dim>
using MinkowskiDistPp = BaseMinkowskiDistPp<PlainDist1D<Dim>, Dim>;
template <ckdtree_intp_t Dim>
using MinkowskiDistPinf = BaseMinkowskiDistPinf<PlainDist1D<Dim>, Dim>;
template <ckdtree_intp_t Dim>
using MinkowskiDistP1 = BaseMinkowskiDistP1<PlainDist1D<Dim>, Dim>;
template <ckdtree_intp_t Dim>
using NonOptimizedMinkowskiDistP2 = BaseMinkowskiDistP2<PlainDist1D<Dim>, Dim>;

/*
 * Measuring distances
 * ===================
 */
inline double sqeuclidean_distance_double(const double *u, const double *v,
                                          ckdtree_intp_t n) {
  double s;
  ckdtree_intp_t i = 0;
  // manually unrolled loop, might be vectorized
  double acc[4] = {0., 0., 0., 0.};
  for (; i + 4 <= n; i += 4) {
    double _u[4] = {u[i], u[i + 1], u[i + 2], u[i + 3]};
    double _v[4] = {v[i], v[i + 1], v[i + 2], v[i + 3]};
    double diff[4] = {_u[0] - _v[0], _u[1] - _v[1], _u[2] - _v[2],
                      _u[3] - _v[3]};
    acc[0] += diff[0] * diff[0];
    acc[1] += diff[1] * diff[1];
    acc[2] += diff[2] * diff[2];
    acc[3] += diff[3] * diff[3];
  }
  s = acc[0] + acc[1] + acc[2] + acc[3];
  if (i < n) {
    for (; i < n; ++i) {
      double d = u[i] - v[i];
      s += d * d;
    }
  }
  return s;
}

template <ckdtree_intp_t Dim>
struct MinkowskiDistP2 : NonOptimizedMinkowskiDistP2<Dim> {
  static inline double point_point_p(const ckdtree<Dim> *tree, const double *x,
                                     const double *y, const double p,
                                     const ckdtree_intp_t k,
                                     const double upperbound) {
    return sqeuclidean_distance_double(x, y, k);
  }
};

template <ckdtree_intp_t Dim>
struct BoxDist1D {
  static inline void _interval_interval_1d(double min, double max,
                                           double *realmin, double *realmax,
                                           const double full,
                                           const double half) {
    /* Minimum and maximum distance of two intervals in a periodic box
     *
     * min and max is the nonperiodic distance between the near
     * and far edges.
     *
     * full and half are the box size and 0.5 * box size.
     *
     * value is returned in realmin and realmax;
     *
     * This function is copied from kdcount, and the convention
     * of is that
     *
     * min = rect1.min - rect2.max
     * max = rect1.max - rect2.min = - (rect2.min - rect1.max)
     *
     * We will fix the convention later.
     * */
    if (CKDTREE_UNLIKELY(full <= 0)) {
      /* A non-periodic dimension */
      /* \/     */
      if (max <= 0 || min >= 0) {
        /* do not pass though 0 */
        min = ckdtree_fabs(min);
        max = ckdtree_fabs(max);
        if (min < max) {
          *realmin = min;
          *realmax = max;
        } else {
          *realmin = max;
          *realmax = min;
        }
      } else {
        min = ckdtree_fabs(min);
        max = ckdtree_fabs(max);
        *realmax = ckdtree_fmax(max, min);
        *realmin = 0;
      }
      /* done with non-periodic dimension */
      return;
    }
    if (max <= 0 || min >= 0) {
      /* do not pass through 0 */
      min = ckdtree_fabs(min);
      max = ckdtree_fabs(max);
      if (min > max) {
        double t = min;
        min = max;
        max = t;
      }
      if (max < half) {
        /* all below half*/
        *realmin = min;
        *realmax = max;
      } else if (min > half) {
        /* all above half */
        *realmax = full - min;
        *realmin = full - max;
      } else {
        /* min below, max above */
        *realmax = half;
        *realmin = ckdtree_fmin(min, full - max);
      }
    } else {
      /* pass though 0 */
      min = -min;
      if (min > max) max = min;
      if (max > half) max = half;
      *realmax = max;
      *realmin = 0;
    }
  }
  static inline void interval_interval(const ckdtree<Dim> *tree,
                                       const Rectangle &rect1,
                                       const Rectangle &rect2,
                                       const ckdtree_intp_t k, double *min,
                                       double *max) {
    /* Compute the minimum/maximum distance along dimension k between points in
     * two hyperrectangles.
     */
    _interval_interval_1d(rect1.mins()[k] - rect2.maxes()[k],
                          rect1.maxes()[k] - rect2.mins()[k], min, max,
                          tree->raw_boxsize_data[k],
                          tree->raw_boxsize_data[k + rect1.m]);
  }

  static inline double point_point(const ckdtree<Dim> *tree, const double *x,
                                   const double *y, const ckdtree_intp_t k) {
    double r1;
    r1 = wrap_distance(x[k] - y[k], tree->raw_boxsize_data[k + tree->m],
                       tree->raw_boxsize_data[k]);
    r1 = ckdtree_fabs(r1);
    return r1;
  }

  static inline double wrap_position(const double x, const double boxsize) {
    if (boxsize <= 0) return x;
    const double r = std::floor(x / boxsize);
    double x1 = x - r * boxsize;
    /* ensure result is within the box. */
    while (x1 >= boxsize) x1 -= boxsize;
    while (x1 < 0) x1 += boxsize;
    return x1;
  }

  static inline double side_distance_from_min_max(const ckdtree<Dim> *tree,
                                                  const double x,
                                                  const double min,
                                                  const double max,
                                                  const ckdtree_intp_t k) {
    double s, t, tmin, tmax;
    double fb = tree->raw_boxsize_data[k];
    double hb = tree->raw_boxsize_data[k + tree->m];

    if (fb <= 0) {
      /* non-periodic dimension */
      s = PlainDist1D<Dim>::side_distance_from_min_max(tree, x, min, max, k);
      return s;
    }

    /* periodic */
    s = 0;
    tmax = x - max;
    tmin = x - min;
    /* is the test point in this range */
    if (CKDTREE_LIKELY(tmax < 0 && tmin > 0)) {
      /* yes. min distance is 0 */
      return 0;
    }

    /* no */
    tmax = ckdtree_fabs(tmax);
    tmin = ckdtree_fabs(tmin);

    /* make tmin the closer edge */
    if (tmin > tmax) {
      t = tmin;
      tmin = tmax;
      tmax = t;
    }

    /* both edges are less than half a box. */
    /* no wrapping, use the closer edge */
    if (tmax < hb) return tmin;

    /* both edge are more than half a box. */
    /* wrapping on both edge, use the
     * wrapped further edge */
    if (tmin > hb) return fb - tmax;

    /* the further side is wrapped */
    tmax = fb - tmax;
    if (tmin > tmax) return tmax;
    return tmin;
  }

 private:
  static inline double wrap_distance(const double x, const double hb,
                                     const double fb) {
    double x1;
    if (CKDTREE_UNLIKELY(x < -hb))
      x1 = fb + x;
    else if (CKDTREE_UNLIKELY(x > hb))
      x1 = x - fb;
    else
      x1 = x;
#if 0
        printf("ckdtree_fabs_b x : %g x1 %g\n", x, x1);
#endif
    return x1;
  }
};

/*
 * Priority queue
 * ==============
 */

union heapcontents {
  ckdtree_intp_t intdata;
  void *ptrdata;
};

struct heapitem {
  double priority;
  heapcontents contents;
};

struct heap {
  std::vector<heapitem> _heap;
  ckdtree_intp_t n;
  ckdtree_intp_t space;

  heap(ckdtree_intp_t initial_size) : _heap(initial_size) {
    space = initial_size;
    n = 0;
  }

  inline void push(heapitem &item) {
    ckdtree_intp_t i;
    heapitem t;
    n++;

    if (n > space) _heap.resize(2 * space + 1);
    space = _heap.size();

    i = n - 1;
    _heap[i] = item;
    while ((i > 0) && (_heap[i].priority < _heap[(i - 1) / 2].priority)) {
      t = _heap[(i - 1) / 2];
      _heap[(i - 1) / 2] = _heap[i];
      _heap[i] = t;
      i = (i - 1) / 2;
    }
  }

  inline heapitem peek() { return _heap[0]; }

  inline void remove() {
    heapitem t;
    ckdtree_intp_t i, j, k, l, nn;
    _heap[0] = _heap[n - 1];
    n--;
    /*
     * No point in freeing up space as the heap empties.
     * The whole heap gets deallocated at the end of any
     * query below. Just keep the space to avoid unnecessary
     * reallocs.
     */
    nn = n;
    i = 0;
    j = 1;
    k = 2;
    while (((j < nn) && (_heap[i].priority > _heap[j].priority)) ||
           ((k < nn) && (_heap[i].priority > _heap[k].priority))) {
      if ((k < nn) && (_heap[j].priority > _heap[k].priority))
        l = k;
      else
        l = j;
      t = _heap[l];
      _heap[l] = _heap[i];
      _heap[i] = t;
      i = l;
      j = 2 * i + 1;
      k = 2 * i + 2;
    }
  }

  inline heapitem pop() {
    heapitem it = _heap[0];
    remove();
    return it;
  }
};

/*
 * nodeinfo
 * ========
 */

struct nodeinfo {
  const ckdtreenode *node;
  ckdtree_intp_t m;
  double min_distance; /* full min distance */
  double buf[1];       // the good old struct hack
  /* accessors to 'packed' attributes */
  inline double *side_distances() {
    /* min distance to the query per side; we
     * update this as the query is proceeded */
    return buf;
  }
  inline double *maxes() { return buf + m; }
  inline double *mins() { return buf + 2 * m; }

  inline void init_box(const struct nodeinfo *from) {
    std::memcpy(buf, from->buf, sizeof(double) * (3 * m));
    min_distance = from->min_distance;
  }

  inline void init_plain(const struct nodeinfo *from) {
    /* skip copying min and max, because we only need side_distance array in
     * this case. */
    std::memcpy(buf, from->buf, sizeof(double) * m);
    min_distance = from->min_distance;
  }

  inline void update_side_distance(const int d, const double new_side_distance,
                                   const double p) {
    if (CKDTREE_UNLIKELY(std::isinf(p))) {
      min_distance = ckdtree_fmax(min_distance, new_side_distance);
    } else {
      min_distance += new_side_distance - side_distances()[d];
    }
    side_distances()[d] = new_side_distance;
  }
};

/*
 * Memory pool for nodeinfo structs
 * ================================
 */

struct nodeinfo_pool {
  std::vector<char *> pool;

  ckdtree_intp_t alloc_size;
  ckdtree_intp_t arena_size;
  ckdtree_intp_t m;
  char *arena;
  char *arena_ptr;

  nodeinfo_pool(ckdtree_intp_t m) {
    alloc_size = sizeof(nodeinfo) + (3 * m - 1) * sizeof(double);
    alloc_size = 64 * (alloc_size / 64) + 64;
    arena_size = 4096 * ((64 * alloc_size) / 4096) + 4096;
    arena = new char[arena_size];
    arena_ptr = arena;
    pool.push_back(arena);
    this->m = m;
  }

  ~nodeinfo_pool() {
    for (ckdtree_intp_t i = pool.size() - 1; i >= 0; --i) delete[] pool[i];
  }

  inline nodeinfo *allocate() {
    nodeinfo *ni1;
    ckdtree_intp_t m1 = (ckdtree_intp_t)arena_ptr;
    ckdtree_intp_t m0 = (ckdtree_intp_t)arena;
    if ((arena_size - (ckdtree_intp_t)(m1 - m0)) < alloc_size) {
      arena = new char[arena_size];
      arena_ptr = arena;
      pool.push_back(arena);
    }
    ni1 = (nodeinfo *)arena_ptr;
    ni1->m = m;
    arena_ptr += alloc_size;
    return ni1;
  }
};

/* k-nearest neighbor search for a single point x */
template <typename MinMaxDist, ckdtree_intp_t Dim, double p,
          bool Periodic = false>
static void query_single_point(const ckdtree<Dim> *self,
                               double *result_distances,
                               ckdtree_intp_t *result_indices, const double *x,
                               const ckdtree_intp_t *k, const ckdtree_intp_t nk,
                               const ckdtree_intp_t kmax, const double eps,
                               double distance_upper_bound) {
  static double inf = strtod("INF", NULL);

  /* memory pool to allocate and automatically reclaim nodeinfo structs */
  nodeinfo_pool nipool(self->m);

  /*
   * priority queue for chasing nodes
   * entries are:
   *  - minimum distance between the cell and the target
   *  - distances between the nearest side of the cell and the target
   *    the head node of the cell
   */
  heap q(12);

  /*
   *  priority queue for chasing nodes
   *  entries are:
   *   - minimum distance between the cell and the target
   *   - distances between the nearest side of the cell and the target
   *     the head node of the cell
   */
  heap neighbors(kmax);

  ckdtree_intp_t i;
  const ckdtree_intp_t m = self->m;
  nodeinfo *ni1;
  nodeinfo *ni2;
  double d;
  double epsfac;
  heapitem it, it2, neighbor;
  const ckdtreenode *node;
  const ckdtreenode *inode;

  /* set up first nodeifo */
  ni1 = nipool.allocate();
  ni1->node = self->ctree;

  /* initialize first node, update min_distance */
  ni1->min_distance = 0;

  for (i = 0; i < m; ++i) {
    ni1->mins()[i] = self->raw_mins[i];
    ni1->maxes()[i] = self->raw_maxes[i];

    double side_distance;
    if (Periodic) {
      side_distance = BoxDist1D<Dim>::side_distance_from_min_max(
          self, x[i], self->raw_mins[i], self->raw_maxes[i], i);
    } else {
      side_distance = PlainDist1D<Dim>::side_distance_from_min_max(
          self, x[i], self->raw_mins[i], self->raw_maxes[i], i);
    }
    side_distance = MinMaxDist::distance_p(side_distance, p);

    ni1->side_distances()[i] = 0;
    ni1->update_side_distance(i, side_distance, p);
  }

  /* fiddle approximation factor */
  if constexpr (CKDTREE_LIKELY(p == 2.0)) {
    double tmp = 1. + eps;
    epsfac = 1. / (tmp * tmp);
  } else if (eps == 0.)
    epsfac = 1.;
  else if constexpr (std::isinf(p))
    epsfac = 1. / (1. + eps);
  else
    epsfac = 1. / std::pow((1. + eps), p);

  /* internally we represent all distances as distance**p */
  if constexpr (CKDTREE_LIKELY(p == 2.0)) {
    double tmp = distance_upper_bound;
    distance_upper_bound = tmp * tmp;
  } else if ((!std::isinf(p)) && (!std::isinf(distance_upper_bound)))
    distance_upper_bound = std::pow(distance_upper_bound, p);

  for (;;) {
    if (ni1->node->split_dim == -1) {
      node = ni1->node;

      /* brute-force */
      {
        const ckdtree_intp_t start_idx = node->start_idx;
        const ckdtree_intp_t end_idx = node->end_idx;
        const double *data = self->raw_data;
        const ckdtree_intp_t *indices = self->raw_indices;

        CKDTREE_PREFETCH(data + indices[start_idx] * m, 0, m);
        if (start_idx < end_idx - 1)
          CKDTREE_PREFETCH(data + indices[start_idx + 1] * m, 0, m);

        for (i = start_idx; i < end_idx; ++i) {
          if (i < end_idx - 2)
            CKDTREE_PREFETCH(data + indices[i + 2] * m, 0, m);

          d = MinMaxDist::point_point_p(self, data + indices[i] * m, x, p, m,
                                        distance_upper_bound);
          if (d < distance_upper_bound) {
            /* replace furthest neighbor */
            if (neighbors.n == kmax) neighbors.remove();
            neighbor.priority = -d;
            neighbor.contents.intdata = indices[i];
            neighbors.push(neighbor);

            /* adjust upper bound for efficiency */
            if (neighbors.n == kmax)
              distance_upper_bound = -neighbors.peek().priority;
          }
        }
      }
      /* done with this node, get another */
      if (q.n == 0) {
        /* no more nodes to visit */
        break;
      } else {
        it = q.pop();
        ni1 = (nodeinfo *)(it.contents.ptrdata);
      }

    } else {
      inode = ni1->node;
      const ckdtree_intp_t split_dim = inode->split_dim;
      const double split = inode->split;

      /*
       * we don't push cells that are too far onto the queue at all,
       * but since the distance_upper_bound decreases, we might get
       * here even if the cell's too far
       */
      if (ni1->min_distance > distance_upper_bound * epsfac) {
        /* since this is the nearest cell, we're done, bail out */
        break;
      }
      // set up children for searching
      // ni2 will be pushed to the queue

      ni2 = nipool.allocate();

      if constexpr (!Periodic) {
        /*
         * non periodic : the 'near' node is know from the
         * relative distance to the split, and
         * has the same distance as the parent node.
         *
         * we set ni1 to 'near', and set ni2 to 'far'.
         * we only recalculate the distance of 'far' later.
         *
         * This code branch doesn't use min and max.
         */
        ni2->init_plain(ni1);

        double side_distance;

        if (x[split_dim] < split) {
          ni1->node = inode->less;
          ni2->node = inode->greater;
          side_distance = split - x[split_dim];
        } else {
          ni1->node = inode->greater;
          ni2->node = inode->less;
          side_distance = x[split_dim] - split;
        }

        side_distance = MinMaxDist::distance_p(side_distance, p);

        ni2->update_side_distance(split_dim, side_distance, p);
      } else {
        /*
         * for periodic queries, we do not know which node is closer.
         * thus re-calculate ni1 and ni2 both.
         *
         * this branch we need to keep track of mins and maxes;
         */
        ni2->init_box(ni1);

        double side_distance;

        ni1->maxes()[split_dim] = split;
        ni1->node = inode->less;

        side_distance = BoxDist1D<Dim>::side_distance_from_min_max(
            self, x[split_dim], ni1->mins()[split_dim], ni1->maxes()[split_dim],
            split_dim);
        side_distance = MinMaxDist::distance_p(side_distance, p);

        ni1->update_side_distance(split_dim, side_distance, p);

        ni2->mins()[split_dim] = split;
        ni2->node = inode->greater;

        side_distance = BoxDist1D<Dim>::side_distance_from_min_max(
            self, x[split_dim], ni2->mins()[split_dim], ni2->maxes()[split_dim],
            split_dim);
        side_distance = MinMaxDist::distance_p(side_distance, p);

        ni2->update_side_distance(split_dim, side_distance, p);
      }

      /* Ensure ni1 is closer than ni2 */
      if (ni1->min_distance > ni2->min_distance) {
        {
          nodeinfo *tmp;
          tmp = ni1;
          ni1 = ni2;
          ni2 = tmp;
        }
      }

      /*
       * near child is at the same or closer than the distance as the current
       * node we're going here next, so no point pushing it on the queue no need
       * to recompute the distance or the side_distances
       */

      /*
       * far child can be further
       * push it on the queue if it's near enough
       */

      if (ni2->min_distance <= distance_upper_bound * epsfac) {
        it2.priority = ni2->min_distance;
        it2.contents.ptrdata = (void *)ni2;
        q.push(it2);
      }
    }
  }

  /* heapsort */
  std::vector<heapitem> sorted_neighbors(kmax);
  ckdtree_intp_t nnb = neighbors.n;
  for (i = neighbors.n - 1; i >= 0; --i) {
    sorted_neighbors[i] = neighbors.pop();
  }

  /* fill output arrays with sorted neighbors */
  for (i = 0; i < nk; ++i) {
    if (CKDTREE_UNLIKELY(k[i] - 1 >= nnb)) {
      result_indices[i] = self->n;
      result_distances[i] = inf;
    } else {
      neighbor = sorted_neighbors[k[i] - 1];
      result_indices[i] = neighbor.contents.intdata;
      if constexpr (CKDTREE_LIKELY(p == 2.0)) {
        result_distances[i] = std::sqrt(-neighbor.priority);
      } else if constexpr ((p == 1.) || (std::isinf(p)))
        result_distances[i] = -neighbor.priority;
      else
        result_distances[i] = std::pow((-neighbor.priority), (1. / p));
    }
  }
}

/* Query n points for their k nearest neighbors */

template <ckdtree_intp_t Dim, double p, bool Periodic = false>
int query_knn(const ckdtree<Dim> *self, double *dd, ckdtree_intp_t *ii,
              const double *xx, const ckdtree_intp_t n, const ckdtree_intp_t *k,
              const ckdtree_intp_t nk, const ckdtree_intp_t kmax,
              const double eps, const double distance_upper_bound) {
#define HANDLE_KNN(cond, kls)                                                  \
  if constexpr (cond) {                                                        \
    query_single_point<kls, Dim, p, Periodic>(                                 \
        self, dd_row, ii_row, xx_row, k, nk, kmax, eps, distance_upper_bound); \
  } else

  ckdtree_intp_t m = self->m;
  ckdtree_intp_t i;

  using MinkowskiDistP2 = BaseMinkowskiDistP2<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistP1 = BaseMinkowskiDistP1<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistPinf = BaseMinkowskiDistPinf<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistPp = BaseMinkowskiDistPp<PlainDist1D<Dim>, Dim>;

  using BoxMinkowskiDistP2 = BaseMinkowskiDistP2<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistP1 = BaseMinkowskiDistP1<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistPinf = BaseMinkowskiDistPinf<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistPp = BaseMinkowskiDistPp<BoxDist1D<Dim>, Dim>;

  if constexpr (!Periodic) {
    for (i = 0; i < n; ++i) {
      double *dd_row = dd + (i * nk);
      ckdtree_intp_t *ii_row = ii + (i * nk);
      const double *xx_row = xx + (i * m);
      HANDLE_KNN(p == 2.0, MinkowskiDistP2)
      HANDLE_KNN(p == 1.0, MinkowskiDistP1)
      HANDLE_KNN(std::isinf(p), MinkowskiDistPinf)
      HANDLE_KNN(1, MinkowskiDistPp) {}
    }
  } else {
    std::vector<double> row(m);
    double *xx_row = &row[0];
    int j;
    for (i = 0; i < n; ++i) {
      double *dd_row = dd + (i * nk);
      ckdtree_intp_t *ii_row = ii + (i * nk);
      const double *old_xx_row = xx + (i * m);
      for (j = 0; j < m; ++j) {
        xx_row[j] = BoxDist1D<Dim>::wrap_position(old_xx_row[j],
                                                  self->raw_boxsize_data[j]);
      }
      HANDLE_KNN(p == 2.0, BoxMinkowskiDistP2)
      HANDLE_KNN(p == 1.0, BoxMinkowskiDistP1)
      HANDLE_KNN(std::isinf(p), BoxMinkowskiDistPinf)
      HANDLE_KNN(1, BoxMinkowskiDistPp) {}
    }
  }
  return 0;
}

// ============================================================================

template <ckdtree_intp_t Dim>
static void traverse_no_checking_query_ball_point(
    const ckdtree<Dim> *self, const int return_length,
    std::vector<ckdtree_intp_t> &results, const ckdtreenode *node) {
  const ckdtree_intp_t *indices = self->raw_indices;
  const ckdtreenode *lnode;
  ckdtree_intp_t i;

  if (node->split_dim == -1) { /* leaf node */
    lnode = node;
    const ckdtree_intp_t start = lnode->start_idx;
    const ckdtree_intp_t end = lnode->end_idx;
    for (i = start; i < end; ++i) {
      if (return_length) {
        results[0]++;
      } else {
        results.push_back(indices[i]);
      }
    }
  } else {
    traverse_no_checking_query_ball_point(self, return_length, results,
                                          node->less);
    traverse_no_checking_query_ball_point(self, return_length, results,
                                          node->greater);
  }
}

template <ckdtree_intp_t Dim, typename MinMaxDist>
static void traverse_checking_query_ball_point(
    const ckdtree<Dim> *self, const int return_length,
    std::vector<ckdtree_intp_t> &results, const ckdtreenode *node,
    RectRectDistanceTracker<MinMaxDist, Dim> *tracker) {
  const ckdtreenode *lnode;
  double d;
  ckdtree_intp_t i;

  if (tracker->min_distance > tracker->upper_bound * tracker->epsfac) {
    return;
  } else if (tracker->max_distance < tracker->upper_bound / tracker->epsfac) {
    traverse_no_checking_query_ball_point(self, return_length, results, node);
  } else if (node->split_dim == -1) { /* leaf node */

    /* brute-force */
    lnode = node;
    const double p = tracker->p;
    const double tub = tracker->upper_bound;
    const double *tpt = tracker->rect1.mins();
    const double *data = self->raw_data;
    const ckdtree_intp_t *indices = self->raw_indices;
    const ckdtree_intp_t m = self->m;
    const ckdtree_intp_t start = lnode->start_idx;
    const ckdtree_intp_t end = lnode->end_idx;

    CKDTREE_PREFETCH(data + indices[start] * m, 0, m);
    if (start < end - 1) CKDTREE_PREFETCH(data + indices[start + 1] * m, 0, m);

    for (i = start; i < end; ++i) {
      if (i < end - 2) CKDTREE_PREFETCH(data + indices[i + 2] * m, 0, m);

      d = MinMaxDist::point_point_p(self, data + indices[i] * m, tpt, p, m,
                                    tub);

      if (d <= tub) {
        if (return_length) {
          results[0]++;
        } else {
          results.push_back((ckdtree_intp_t)indices[i]);
        }
      }
    }
  } else {
    tracker->push_less_of(2, node);
    traverse_checking_query_ball_point(self, return_length, results, node->less,
                                       tracker);
    tracker->pop();

    tracker->push_greater_of(2, node);
    traverse_checking_query_ball_point(self, return_length, results,
                                       node->greater, tracker);
    tracker->pop();
  }
}

template <ckdtree_intp_t Dim, double p, bool Periodic = false>
int query_ball_point(const ckdtree<Dim> *self, const double *x, const double *r,
                     const double eps, const ckdtree_intp_t n_queries,
                     std::vector<ckdtree_intp_t> *results,
                     const bool return_length, const bool sort_output) {
#define HANDLE_QBP(cond, kls)                                            \
  if constexpr (cond) {                                                  \
    if (return_length) results[i].push_back(0);                          \
    RectRectDistanceTracker<kls, Dim> tracker(self, point, rect, p, eps, \
                                              r[i]);                     \
    traverse_checking_query_ball_point(self, return_length, results[i],  \
                                       self->ctree, &tracker);           \
  } else

  using MinkowskiDistP2 = BaseMinkowskiDistP2<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistP1 = BaseMinkowskiDistP1<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistPinf = BaseMinkowskiDistPinf<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistPp = BaseMinkowskiDistPp<PlainDist1D<Dim>, Dim>;

  using BoxMinkowskiDistP2 = BaseMinkowskiDistP2<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistP1 = BaseMinkowskiDistP1<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistPinf = BaseMinkowskiDistPinf<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistPp = BaseMinkowskiDistPp<BoxDist1D<Dim>, Dim>;

  for (ckdtree_intp_t i = 0; i < n_queries; ++i) {
    const ckdtree_intp_t m = self->m;
    Rectangle rect(m, self->raw_mins, self->raw_maxes);
    if constexpr (!Periodic) {
      Rectangle point(m, x + i * m, x + i * m);
      HANDLE_QBP(p == 2.0, MinkowskiDistP2)
      HANDLE_QBP(p == 1.0, MinkowskiDistP1)
      HANDLE_QBP(std::isinf(p), MinkowskiDistPinf)
      HANDLE_QBP(1, MinkowskiDistPp) {}
    } else {
      Rectangle point(m, x + i * m, x + i * m);
      int j;
      for (j = 0; j < m; ++j) {
        point.maxes()[j] = point.mins()[j] = BoxDist1D<Dim>::wrap_position(
            point.mins()[j], self->raw_boxsize_data[j]);
      }
      HANDLE_QBP(p == 2.0, BoxMinkowskiDistP2)
      HANDLE_QBP(p == 1.0, BoxMinkowskiDistP1)
      HANDLE_QBP(std::isinf(p), BoxMinkowskiDistPinf)
      HANDLE_QBP(1, BoxMinkowskiDistPp) {}
    }

    if (!return_length && sort_output) {
      std::sort(results[i].begin(), results[i].end());
    }
  }
  return 0;
}

// ============================================================================

template <ckdtree_intp_t Dim>
static void traverse_no_checking_query_pairs(const ckdtree<Dim> *self,
                                             std::vector<ordered_pair> *results,
                                             const ckdtreenode *node1,
                                             const ckdtreenode *node2) {
  const ckdtreenode *lnode1;
  const ckdtreenode *lnode2;
  ckdtree_intp_t i, j, min_j;
  const ckdtree_intp_t *indices = self->raw_indices;

  if (node1->split_dim == -1) { /* leaf node */
    lnode1 = node1;

    if (node2->split_dim == -1) { /* leaf node */
      lnode2 = node2;

      const ckdtree_intp_t start1 = lnode1->start_idx;
      const ckdtree_intp_t start2 = lnode2->start_idx;
      const ckdtree_intp_t end1 = lnode1->end_idx;
      const ckdtree_intp_t end2 = lnode2->end_idx;

      for (i = start1; i < end1; ++i) {
        /* Special care here to avoid duplicate pairs */
        if (node1 == node2)
          min_j = i + 1;
        else
          min_j = start2;

        for (j = min_j; j < end2; ++j)
          add_ordered_pair(results, indices[i], indices[j]);
      }
    } else {
      traverse_no_checking_query_pairs(self, results, node1, node2->less);
      traverse_no_checking_query_pairs(self, results, node1, node2->greater);
    }
  } else {
    if (node1 == node2) {
      /*
       * Avoid traversing (node1->less, node2->greater) and
       * (node1->greater, node2->less) (it's the same node pair twice
       * over, which is the source of the complication in the
       * original KDTree.query_pairs)
       */
      traverse_no_checking_query_pairs(self, results, node1->less, node2->less);
      traverse_no_checking_query_pairs(self, results, node1->less,
                                       node2->greater);
      traverse_no_checking_query_pairs(self, results, node1->greater,
                                       node2->greater);
    } else {
      traverse_no_checking_query_pairs(self, results, node1->less, node2);
      traverse_no_checking_query_pairs(self, results, node1->greater, node2);
    }
  }
}

template <ckdtree_intp_t Dim, typename MinMaxDist>
static void traverse_checking_query_pairs(
    const ckdtree<Dim> *self, std::vector<ordered_pair> *results,
    const ckdtreenode *node1, const ckdtreenode *node2,
    RectRectDistanceTracker<MinMaxDist, Dim> *tracker) {
  const ckdtreenode *lnode1;
  const ckdtreenode *lnode2;
  double d;
  ckdtree_intp_t i, j, min_j;

  if (tracker->min_distance > tracker->upper_bound * tracker->epsfac)
    return;
  else if (tracker->max_distance < tracker->upper_bound / tracker->epsfac)
    traverse_no_checking_query_pairs(self, results, node1, node2);
  else if (node1->split_dim == -1) { /* 1 is leaf node */
    lnode1 = node1;

    if (node2->split_dim == -1) { /* 1 & 2 are leaves */
      lnode2 = node2;

      /* brute-force */
      const double p = tracker->p;
      const double tub = tracker->upper_bound;
      const double *data = self->raw_data;
      const double epsfac = tracker->epsfac;
      const ckdtree_intp_t *indices = self->raw_indices;
      const ckdtree_intp_t m = self->m;
      const ckdtree_intp_t start1 = lnode1->start_idx;
      const ckdtree_intp_t start2 = lnode2->start_idx;
      const ckdtree_intp_t end1 = lnode1->end_idx;
      const ckdtree_intp_t end2 = lnode2->end_idx;

      CKDTREE_PREFETCH(data + indices[start1] * m, 0, m);
      if (start1 < end1 - 1)
        CKDTREE_PREFETCH(data + indices[start1 + 1] * m, 0, m);

      for (i = start1; i < end1; ++i) {
        if (i < end1 - 2) CKDTREE_PREFETCH(data + indices[i + 2] * m, 0, m);

        /* Special care here to avoid duplicate pairs */
        if (node1 == node2)
          min_j = i + 1;
        else
          min_j = start2;

        if (min_j < end2) CKDTREE_PREFETCH(data + indices[min_j] * m, 0, m);
        if (min_j < end2 - 1)
          CKDTREE_PREFETCH(data + indices[min_j + 1] * m, 0, m);

        for (j = min_j; j < end2; ++j) {
          if (j < end2 - 2) CKDTREE_PREFETCH(data + indices[j + 2] * m, 0, m);

          d = MinMaxDist::point_point_p(self, data + indices[i] * m,
                                        data + indices[j] * m, p, m, tub);

          if (d <= tub / epsfac)
            add_ordered_pair(results, indices[i], indices[j]);
        }
      }
    } else { /* 1 is a leaf node, 2 is inner node */
      tracker->push_less_of(2, node2);
      traverse_checking_query_pairs(self, results, node1, node2->less, tracker);
      tracker->pop();

      tracker->push_greater_of(2, node2);
      traverse_checking_query_pairs(self, results, node1, node2->greater,
                                    tracker);
      tracker->pop();
    }
  } else {                        /* 1 is an inner node */
    if (node2->split_dim == -1) { /* 1 is an inner node, 2 is a leaf node */
      tracker->push_less_of(1, node1);
      traverse_checking_query_pairs(self, results, node1->less, node2, tracker);
      tracker->pop();

      tracker->push_greater_of(1, node1);
      traverse_checking_query_pairs(self, results, node1->greater, node2,
                                    tracker);
      tracker->pop();
    } else { /* 1 and 2 are inner nodes */
      tracker->push_less_of(1, node1);
      tracker->push_less_of(2, node2);
      traverse_checking_query_pairs(self, results, node1->less, node2->less,
                                    tracker);
      tracker->pop();

      tracker->push_greater_of(2, node2);
      traverse_checking_query_pairs(self, results, node1->less, node2->greater,
                                    tracker);
      tracker->pop();
      tracker->pop();

      tracker->push_greater_of(1, node1);
      if (node1 != node2) {
        /*
         * Avoid traversing (node1->less, node2->greater) and
         * (node1->greater, node2->less) (it's the same node pair
         * twice over, which is the source of the complication in
         * the original KDTree.query_pairs)
         */
        tracker->push_less_of(2, node2);
        traverse_checking_query_pairs(self, results, node1->greater,
                                      node2->less, tracker);
        tracker->pop();
      }
      tracker->push_greater_of(2, node2);
      traverse_checking_query_pairs(self, results, node1->greater,
                                    node2->greater, tracker);
      tracker->pop();
      tracker->pop();
    }
  }
}

template <ckdtree_intp_t Dim, double p, bool Periodic = false>
int query_pairs(const ckdtree<Dim> *self, const double r, const double eps,
                std::vector<ordered_pair> *results) {
#define HANDLE_PAIRS(cond, kls)                                            \
  if constexpr (cond) {                                                    \
    RectRectDistanceTracker<kls, Dim> tracker(self, r1, r2, p, eps, r);    \
    traverse_checking_query_pairs(self, results, self->ctree, self->ctree, \
                                  &tracker);                               \
  } else

  using MinkowskiDistP2 = BaseMinkowskiDistP2<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistP1 = BaseMinkowskiDistP1<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistPinf = BaseMinkowskiDistPinf<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistPp = BaseMinkowskiDistPp<PlainDist1D<Dim>, Dim>;

  using BoxMinkowskiDistP2 = BaseMinkowskiDistP2<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistP1 = BaseMinkowskiDistP1<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistPinf = BaseMinkowskiDistPinf<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistPp = BaseMinkowskiDistPp<BoxDist1D<Dim>, Dim>;

  Rectangle r1(self->m, self->raw_mins, self->raw_maxes);
  Rectangle r2(self->m, self->raw_mins, self->raw_maxes);

  if constexpr (!Periodic) {
    HANDLE_PAIRS(p == 2.0, MinkowskiDistP2)
    HANDLE_PAIRS(p == 1.0, MinkowskiDistP1)
    HANDLE_PAIRS(std::isinf(p), MinkowskiDistPinf)
    HANDLE_PAIRS(1, MinkowskiDistPp) {}
  } else {
    HANDLE_PAIRS(p == 2.0, BoxMinkowskiDistP2)
    HANDLE_PAIRS(p == 1.0, BoxMinkowskiDistP1)
    HANDLE_PAIRS(std::isinf(p), BoxMinkowskiDistPinf)
    HANDLE_PAIRS(1, BoxMinkowskiDistPp) {}
  }

  return 0;
}

// ============================================================================

template <ckdtree_intp_t Dim>

static void traverse_no_checking_query_ball_tree(
    const ckdtree<Dim> *self, const ckdtree<Dim> *other,
    std::vector<ckdtree_intp_t> *results, const ckdtreenode *node1,
    const ckdtreenode *node2) {
  const ckdtreenode *lnode1;
  const ckdtreenode *lnode2;
  const ckdtree_intp_t *sindices = self->raw_indices;
  const ckdtree_intp_t *oindices = other->raw_indices;
  ckdtree_intp_t i, j;

  if (node1->split_dim == -1) { /* leaf node */
    lnode1 = node1;

    if (node2->split_dim == -1) { /* leaf node */
      lnode2 = node2;

      const ckdtree_intp_t start1 = lnode1->start_idx;
      const ckdtree_intp_t start2 = lnode2->start_idx;
      const ckdtree_intp_t end1 = lnode1->end_idx;
      const ckdtree_intp_t end2 = lnode2->end_idx;

      for (i = start1; i < end1; ++i) {
        auto &results_i = results[sindices[i]];
        for (j = start2; j < end2; ++j) results_i.push_back(oindices[j]);
      }
    } else {
      traverse_no_checking_query_ball_tree(self, other, results, node1,
                                           node2->less);
      traverse_no_checking_query_ball_tree(self, other, results, node1,
                                           node2->greater);
    }
  } else {
    traverse_no_checking_query_ball_tree(self, other, results, node1->less,
                                         node2);
    traverse_no_checking_query_ball_tree(self, other, results, node1->greater,
                                         node2);
  }
}

template <ckdtree_intp_t Dim, typename MinMaxDist>
static void traverse_checking_query_ball_tree(
    const ckdtree<Dim> *self, const ckdtree<Dim> *other,
    std::vector<ckdtree_intp_t> *results, const ckdtreenode *node1,
    const ckdtreenode *node2,
    RectRectDistanceTracker<MinMaxDist, Dim> *tracker) {
  const ckdtreenode *lnode1;
  const ckdtreenode *lnode2;
  double d;
  ckdtree_intp_t i, j;

  if (tracker->min_distance > tracker->upper_bound * tracker->epsfac)
    return;
  else if (tracker->max_distance < tracker->upper_bound / tracker->epsfac)
    traverse_no_checking_query_ball_tree(self, other, results, node1, node2);
  else if (node1->split_dim == -1) { /* 1 is leaf node */
    lnode1 = node1;

    if (node2->split_dim == -1) { /* 1 & 2 are leaves */

      /* brute-force */
      lnode2 = node2;
      const double p = tracker->p;
      const double tub = tracker->upper_bound;
      const double tmd = tracker->max_distance;
      const double *sdata = self->raw_data;
      const ckdtree_intp_t *sindices = self->raw_indices;
      const double *odata = other->raw_data;
      const ckdtree_intp_t *oindices = other->raw_indices;
      const ckdtree_intp_t m = self->m;
      const ckdtree_intp_t start1 = lnode1->start_idx;
      const ckdtree_intp_t start2 = lnode2->start_idx;
      const ckdtree_intp_t end1 = lnode1->end_idx;
      const ckdtree_intp_t end2 = lnode2->end_idx;

      CKDTREE_PREFETCH(sdata + sindices[start1] * m, 0, m);

      if (start1 < end1 - 1)
        CKDTREE_PREFETCH(sdata + sindices[start1 + 1] * m, 0, m);

      for (i = start1; i < end1; ++i) {
        if (i < end1 - 2) CKDTREE_PREFETCH(sdata + sindices[i + 2] * m, 0, m);

        CKDTREE_PREFETCH(odata + oindices[start2] * m, 0, m);

        if (start2 < end2 - 1)
          CKDTREE_PREFETCH(odata + oindices[start2 + 1] * m, 0, m);

        auto &results_i = results[sindices[i]];

        for (j = start2; j < end2; ++j) {
          if (j < end2 - 2) CKDTREE_PREFETCH(odata + oindices[j + 2] * m, 0, m);

          d = MinMaxDist::point_point_p(self, sdata + sindices[i] * m,
                                        odata + oindices[j] * m, p, m, tmd);

          if (d <= tub) results_i.push_back(other->raw_indices[j]);
        }
      }

    } else { /* 1 is a leaf node, 2 is inner node */

      tracker->push_less_of(2, node2);
      traverse_checking_query_ball_tree(self, other, results, node1,
                                        node2->less, tracker);
      tracker->pop();

      tracker->push_greater_of(2, node2);
      traverse_checking_query_ball_tree(self, other, results, node1,
                                        node2->greater, tracker);
      tracker->pop();
    }
  } else {                        /* 1 is an inner node */
    if (node2->split_dim == -1) { /* 1 is an inner node, 2 is a leaf node */
      tracker->push_less_of(1, node1);
      traverse_checking_query_ball_tree(self, other, results, node1->less,
                                        node2, tracker);
      tracker->pop();

      tracker->push_greater_of(1, node1);
      traverse_checking_query_ball_tree(self, other, results, node1->greater,
                                        node2, tracker);
      tracker->pop();
    } else { /* 1 & 2 are inner nodes */

      tracker->push_less_of(1, node1);
      tracker->push_less_of(2, node2);
      traverse_checking_query_ball_tree(self, other, results, node1->less,
                                        node2->less, tracker);
      tracker->pop();

      tracker->push_greater_of(2, node2);
      traverse_checking_query_ball_tree(self, other, results, node1->less,
                                        node2->greater, tracker);
      tracker->pop();
      tracker->pop();

      tracker->push_greater_of(1, node1);
      tracker->push_less_of(2, node2);
      traverse_checking_query_ball_tree(self, other, results, node1->greater,
                                        node2->less, tracker);
      tracker->pop();

      tracker->push_greater_of(2, node2);
      traverse_checking_query_ball_tree(self, other, results, node1->greater,
                                        node2->greater, tracker);
      tracker->pop();
      tracker->pop();
    }
  }
}

template <ckdtree_intp_t Dim, double p, bool Periodic = false>
int query_ball_tree(const ckdtree<Dim> *self, const ckdtree<Dim> *other,
                    const double r, const double eps,
                    std::vector<ckdtree_intp_t> *results) {
#define HANDLE_TREE(cond, kls)                                           \
  if constexpr (cond) {                                                  \
    RectRectDistanceTracker<kls, Dim> tracker(self, r1, r2, p, eps, r);  \
    traverse_checking_query_ball_tree(self, other, results, self->ctree, \
                                      other->ctree, &tracker);           \
  } else

  using MinkowskiDistP2 = BaseMinkowskiDistP2<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistP1 = BaseMinkowskiDistP1<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistPinf = BaseMinkowskiDistPinf<PlainDist1D<Dim>, Dim>;
  using MinkowskiDistPp = BaseMinkowskiDistPp<PlainDist1D<Dim>, Dim>;

  using BoxMinkowskiDistP2 = BaseMinkowskiDistP2<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistP1 = BaseMinkowskiDistP1<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistPinf = BaseMinkowskiDistPinf<BoxDist1D<Dim>, Dim>;
  using BoxMinkowskiDistPp = BaseMinkowskiDistPp<BoxDist1D<Dim>, Dim>;

  Rectangle r1(self->m, self->raw_mins, self->raw_maxes);
  Rectangle r2(other->m, other->raw_mins, other->raw_maxes);

  if constexpr (!Periodic) {
    HANDLE_TREE(p == 2.0, MinkowskiDistP2)
    HANDLE_TREE(p == 1.0, MinkowskiDistP1)
    HANDLE_TREE(std::isinf(p), MinkowskiDistPinf)
    HANDLE_TREE(1, MinkowskiDistPp) {}
  } else {
    HANDLE_TREE(p == 2.0, BoxMinkowskiDistP2)
    HANDLE_TREE(p == 1.0, BoxMinkowskiDistP1)
    HANDLE_TREE(std::isinf(p), BoxMinkowskiDistPinf)
    HANDLE_TREE(1, BoxMinkowskiDistPp) {}
  }

  for (ckdtree_intp_t i = 0; i < self->n; ++i) {
    std::sort(results[i].begin(), results[i].end());
  }

  return 0;
}

}  // namespace scipy
#endif
