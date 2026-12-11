#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Exact_spherical_kernel_3.h>
#include <CGAL/Fixed_alpha_shape_3.h>
#include <CGAL/Fixed_alpha_shape_cell_base_3.h>
#include <CGAL/Fixed_alpha_shape_vertex_base_3.h>
#include <CGAL/Regular_triangulation_3.h>
#include <CGAL/Triangulation_cell_base_with_info_3.h>
#include <CGAL/iterator.h>
#include <CGAL/number_utils.h>

#include <SBL/GT/Spherical_kernel_extension_3.hpp>
#include <SBL/GT/Union_of_balls_boundary_3_builder.hpp>
#include <SBL/GT/Union_of_balls_boundary_3_data_structure.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace py = pybind11;

namespace {

using Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;
using Regular_vertex_base = CGAL::Regular_triangulation_vertex_base_3<Kernel>;
using Alpha_vertex_base =
    CGAL::Fixed_alpha_shape_vertex_base_3<Kernel, Regular_vertex_base>;
using Regular_cell_base = CGAL::Regular_triangulation_cell_base_3<Kernel>;
using Alpha_cell_base =
    CGAL::Fixed_alpha_shape_cell_base_3<Kernel, Regular_cell_base>;
using Indexed_cell_base =
    CGAL::Triangulation_cell_base_with_info_3<std::size_t, Kernel,
                                              Alpha_cell_base>;
using Triangulation_data_structure =
    CGAL::Triangulation_data_structure_3<Alpha_vertex_base, Indexed_cell_base>;
using Triangulation =
    CGAL::Regular_triangulation_3<Kernel, Triangulation_data_structure>;
using Alpha_complex = CGAL::Fixed_alpha_shape_3<Triangulation>;
using Weighted_point = Triangulation::Weighted_point;
using Point_3 = Triangulation::Bare_point;
using Vertex_handle = Alpha_complex::Vertex_handle;
using Cell_handle = Alpha_complex::Cell_handle;
using Facet = Alpha_complex::Facet;
using Edge = Alpha_complex::Edge;

using Boundary =
    SBL::GT::T_Union_of_balls_boundary_3_data_structure<Alpha_complex>;
using Boundary_builder =
    SBL::GT::T_Union_of_balls_boundary_3_builder<Boundary, Kernel::FT>;

// SBL's inexact spherical reconstruction can classify a boundary vertex as
// valid while subsequently finding no common point for its three supporting
// spheres. Use its exact mode for patch areas and circular arcs so full
// molecular assemblies do not depend on that inconsistent reconstruction.
using Spherical_kernel = CGAL::Exact_spherical_kernel_3;
using Spherical_extension =
    SBL::GT::T_Spherical_kernel_extension_3<Spherical_kernel>;
struct Vector_3d {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

Vector_3d operator+(const Vector_3d &lhs, const Vector_3d &rhs) {
  return {lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z};
}

Vector_3d operator-(const Vector_3d &lhs, const Vector_3d &rhs) {
  return {lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z};
}

Vector_3d operator*(double scalar, const Vector_3d &vector) {
  return {scalar * vector.x, scalar * vector.y, scalar * vector.z};
}

double norm(const Vector_3d &vector) {
  return std::sqrt(vector.x * vector.x + vector.y * vector.y +
                   vector.z * vector.z);
}

double dot(const Vector_3d &lhs, const Vector_3d &rhs) {
  return lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z;
}

Vector_3d cross(const Vector_3d &lhs, const Vector_3d &rhs) {
  return {lhs.y * rhs.z - lhs.z * rhs.y,
          lhs.z * rhs.x - lhs.x * rhs.z,
          lhs.x * rhs.y - lhs.y * rhs.x};
}

Vector_3d normalized(const Vector_3d &vector) {
  const double length = norm(vector);
  if (!(length > 0.0)) {
    throw std::runtime_error("cannot normalize a zero-length vector");
  }
  return (1.0 / length) * vector;
}

template <class Point>
Vector_3d to_vector(const Point &point) {
  return {CGAL::to_double(point.x()), CGAL::to_double(point.y()),
          CGAL::to_double(point.z())};
}

struct Handle_hash {
  template <class Handle> std::size_t operator()(const Handle &handle) const {
    return std::hash<const void *>{}(
        static_cast<const void *>(handle.operator->()));
  }
};

// Maps a triangulation vertex back to the first input atom with the same
// center and weight.
class Atom_lookup {
public:
  void add(const Weighted_point &point, std::int64_t index) {
    index_.emplace(key(point), index);
  }

  std::int64_t operator()(const Vertex_handle &vertex) const {
    return index_.at(key(vertex->point()));
  }

private:
  using Key = std::array<double, 4>;

  struct Key_hash {
    std::size_t operator()(const Key &key) const {
      std::size_t hash = 0;
      for (const double value : key) {
        hash = hash * 1000003u ^ std::hash<double>{}(value);
      }
      return hash;
    }
  };

  static Key key(const Weighted_point &point) {
    return {CGAL::to_double(point.point().x()),
            CGAL::to_double(point.point().y()),
            CGAL::to_double(point.point().z()),
            CGAL::to_double(point.weight())};
  }

  std::unordered_map<Key, std::int64_t, Key_hash> index_;
};

struct Edge_geometry {
  double shared_arc_length = 0.0;
  std::int64_t arc_count = 0;
  Vector_3d source_integrated_conormal;
  Vector_3d target_integrated_conormal;
};

// One boundary arc shared by two patches, with source < target and the arc's
// vector area on each patch's sphere.
struct Patch_arc {
  int source;
  int target;
  double length;
  Vector_3d source_vector_area;
  Vector_3d target_vector_area;
};

// A boundary arc between two patches, running from the source to the target
// boundary point counterclockwise about the axis from the first patch's sphere
// center to the second's, so the second patch lies on its left. Full circles
// have no boundary points (-1) and a sweep of 2 pi. `cut` marks an arc of a
// cutting plane between two pieces of a split patch.
struct Boundary_arc {
  int first;
  int second;
  std::int64_t source;
  std::int64_t target;
  double sweep;
  bool cut = false;
};

struct Patch_graph {
  std::vector<double> area;
  std::vector<Vector_3d> sphere_center;
  std::vector<double> radius;
  std::vector<std::int64_t> atom_index;
  std::vector<std::int64_t> cycle_count;
  std::vector<Vector_3d> normal_moment;
  std::vector<Patch_arc> arcs;
  std::vector<Vector_3d> boundary_points;
  std::vector<Boundary_arc> boundary_arcs;
  // Patch of the unsplit graph each patch comes from; set by the split.
  std::vector<std::int64_t> parent;

  int add_patch(double patch_area, const Vertex_handle &vertex, double alpha,
                std::int64_t atom, std::int64_t cycles) {
    const double squared_radius =
        CGAL::to_double(vertex->point().weight()) + alpha;
    area.push_back(patch_area);
    sphere_center.push_back(to_vector(vertex->point().point()));
    radius.push_back(std::sqrt(std::max(0.0, squared_radius)));
    atom_index.push_back(atom);
    cycle_count.push_back(cycles);
    normal_moment.emplace_back();
    return static_cast<int>(area.size()) - 1;
  }
};

constexpr double kPi = 3.14159265358979323846;

// Patch areas and arc lengths on the SBL boundary, from its exact points,
// circles and signs. Angles use atan2, which stays accurate near 0 and pi where
// acos loses about 1e-8 rad, more than the whole area of a sliver patch.
class Boundary_measures {
public:
  explicit Boundary_measures(const Boundary &boundary) : boundary_(boundary) {}

  // Gauss-Bonnet on a sphere with one disk removed per boundary cycle.
  double area(const Boundary::Face_handle &face) {
    const double squared_radius = CGAL::to_double(
        boundary_.template get_supporting_sphere<Spherical_kernel>(face)
            .squared_radius());
    if (face->is_full_sphere()) {
      return 4.0 * kPi * squared_radius;
    }
    int cycle_count = 1;
    double boundary_sum = turning_angles(face->halfedge()) +
                          integrated_geodesic_curvature(face->halfedge());
    for (auto hole = boundary_.holes_begin(face);
         hole != boundary_.holes_end(face); ++hole) {
      cycle_count += 1;
      boundary_sum +=
          turning_angles(*hole) + integrated_geodesic_curvature(*hole);
    }
    return squared_radius * (2.0 * kPi * (2 - cycle_count) - boundary_sum);
  }

  std::int64_t cycle_count(const Boundary::Face_handle &face) const {
    if (face->is_full_sphere()) {
      return 0;
    }
    return 1 + std::distance(boundary_.holes_begin(face),
                             boundary_.holes_end(face));
  }

  double arc_length(const Boundary::Halfedge_handle &halfedge) {
    if (halfedge->is_degenerated()) {
      return 0.0;
    }
    const auto circle =
        boundary_.template get_supporting_circle<Spherical_kernel>(halfedge);
    return arc_angle(halfedge, circle) *
           std::sqrt(std::max(0.0, CGAL::to_double(circle.squared_radius())));
  }

private:
  using Halfedge_handle = Boundary::Halfedge_handle;

  // Next halfedge of the cycle, skipping the points where two balls touch.
  static Halfedge_handle next(Halfedge_handle halfedge) {
    const Halfedge_handle begin = halfedge;
    do {
      halfedge = halfedge->next();
    } while (halfedge->is_degenerated() && halfedge != begin);
    return halfedge;
  }

  static double angle(const Vector_3d &first, const Vector_3d &second) {
    return std::atan2(norm(cross(first, second)), dot(first, second));
  }

  double turning_angles(const Halfedge_handle &halfedge) {
    if (halfedge->is_full_circle()) {
      return 0.0;
    }
    const Halfedge_handle first = next(halfedge);
    Halfedge_handle current = first;
    double sum = 0.0;
    do {
      if (current->is_degenerated_full_circle()) {
        current = next(current);
        sum += kPi;
      } else {
        const Vector_3d incoming = tangent(current, current->vertex());
        current = next(current);
        sum += angle(incoming, tangent(current, current->opposite()->vertex()));
      }
    } while (current != first);
    return sum;
  }

  double integrated_geodesic_curvature(const Halfedge_handle &halfedge) {
    const Halfedge_handle first = next(halfedge);
    if (first->is_degenerated()) {
      return -2.0 * kPi;
    }
    Halfedge_handle current = first;
    double sum = 0.0;
    do {
      sum += arc_length(current) * geodesic_curvature(current);
      current = next(current);
    } while (current != first);
    return sum;
  }

  // Positive when the face lies on the smaller part of its sphere.
  double geodesic_curvature(const Halfedge_handle &halfedge) const {
    const auto circle =
        boundary_.template get_supporting_circle<Spherical_kernel>(halfedge);
    const auto face = boundary_.template get_supporting_sphere<Spherical_kernel>(
        halfedge->face());
    const auto opposite =
        boundary_.template get_supporting_sphere<Spherical_kernel>(
            halfedge->opposite()->face());
    const double curvature = std::sqrt(CGAL::to_double(
        CGAL::squared_distance(circle.center(), face.center()) /
        (circle.squared_radius() * face.squared_radius())));
    const bool smallest_part =
        !halfedge->is_degenerated_full_circle() &&
        (circle.center() - face.center()) *
                (circle.center() - opposite.center()) >=
            0 &&
        face.squared_radius() < opposite.squared_radius();
    return smallest_part ? curvature : -curvature;
  }

  double arc_angle(const Halfedge_handle &halfedge,
                   const Spherical_kernel::Circle_3 &circle) {
    if (halfedge->is_full_circle() || halfedge->is_degenerated_full_circle()) {
      return 2.0 * kPi;
    }
    const Vector_3d center = to_vector(circle.center());
    const double sweep = angle(point(halfedge->opposite()->vertex()) - center,
                               point(halfedge->vertex()) - center);
    const CGAL::Sign largest = Spherical_extension::Is_largest_circular_arc_3()(
        boundary_.template get_circular_arc<Spherical_kernel>(halfedge),
        boundary_.template get_supporting_sphere<Spherical_kernel>(
            halfedge->face()),
        boundary_.template get_supporting_sphere<Spherical_kernel>(
            halfedge->opposite()->face()));
    return largest == CGAL::NEGATIVE ? 2.0 * kPi - sweep : sweep;
  }

  // Tangent of the halfedge's circle at a vertex, oriented as SBL's
  // Construct_tangent_vector_3.
  Vector_3d tangent(const Halfedge_handle &halfedge,
                    const Boundary::Vertex_handle &vertex) {
    const auto face = boundary_.template get_supporting_sphere<Spherical_kernel>(
        halfedge->face());
    const auto opposite =
        boundary_.template get_supporting_sphere<Spherical_kernel>(
            halfedge->opposite()->face());
    const auto circle =
        boundary_.template get_supporting_circle<Spherical_kernel>(halfedge);
    return cross(point(vertex) - to_vector(circle.center()),
                 to_vector(opposite.center()) - to_vector(face.center()));
  }

  const Vector_3d &point(const Boundary::Vertex_handle &vertex) {
    const auto [it, inserted] = points_.try_emplace(vertex);
    if (inserted) {
      it->second = to_vector(
          boundary_.template get_point<Spherical_kernel>(vertex));
    }
    return it->second;
  }

  const Boundary &boundary_;
  std::unordered_map<Boundary::Vertex_handle, Vector_3d, Handle_hash> points_;
};

Vector_3d circular_arc_vector_area(
    const Boundary &boundary, const Boundary::Halfedge_handle &halfedge,
    const Vector_3d &sphere_center) {
  const auto arc =
      boundary.template get_circular_arc<Spherical_kernel>(halfedge);
  const auto circle = arc.supporting_circle();
  const auto opposite_sphere =
      boundary.template get_supporting_sphere<Spherical_kernel>(
          halfedge->opposite()->face());
  const Vector_3d axis =
      normalized(sphere_center - to_vector(opposite_sphere.center()));
  const double radius =
      std::sqrt(std::max(0.0, CGAL::to_double(circle.squared_radius())));

  if (arc.is_full()) {
    return (2.0 * std::acos(-1.0) * radius * radius) * axis;
  }

  const Vector_3d circle_center = to_vector(circle.center()) - sphere_center;
  const Vector_3d source =
      normalized(to_vector(arc.target()) - sphere_center - circle_center);
  const Vector_3d target =
      normalized(to_vector(arc.source()) - sphere_center - circle_center);
  double angle = std::atan2(dot(axis, cross(source, target)),
                            std::clamp(dot(source, target), -1.0, 1.0));
  if (angle <= 0.0) {
    angle += 2.0 * std::acos(-1.0);
  }
  const Vector_3d u = source;
  const Vector_3d v = cross(axis, u);
  return radius * ((std::cos(angle) - 1.0) * cross(circle_center, u) +
                   std::sin(angle) * cross(circle_center, v)) +
         (radius * radius * angle) * axis;
}

// Patch graph read from the SBL union-of-balls boundary with exact spherical
// geometry.
Patch_graph exact_patch_graph(Alpha_complex &alpha_complex, double alpha,
                              const Atom_lookup &atom_index) {
  Boundary boundary(alpha_complex);
  Boundary_builder builder;
  builder(boundary, 2);

  Boundary_measures measures(boundary);

  Patch_graph graph;
  std::unordered_map<Boundary::Face_handle, int, Handle_hash> patch_index;
  for (auto face_it = boundary.faces_begin(); face_it != boundary.faces_end();
       ++face_it) {
    Boundary::Face_handle face = face_it;
    if (!face->is_exterior() || face->is_degenerated()) {
      continue;
    }
    const auto vertex = face->get_dual_simplex();
    patch_index.emplace(face, graph.add_patch(measures.area(face), vertex,
                                              alpha, atom_index(vertex),
                                              measures.cycle_count(face)));
  }

  for (auto halfedge_it = boundary.halfedges_begin();
       halfedge_it != boundary.halfedges_end(); ++halfedge_it) {
    Boundary::Halfedge_handle halfedge = halfedge_it;
    if (halfedge->is_degenerated()) {
      continue;
    }

    const auto source_it = patch_index.find(halfedge->face());
    Vector_3d source_vector_area;
    if (source_it != patch_index.end()) {
      source_vector_area = circular_arc_vector_area(
          boundary, halfedge, graph.sphere_center[source_it->second]);
      graph.normal_moment[source_it->second] =
          graph.normal_moment[source_it->second] + 0.5 * source_vector_area;
    }
    const auto target_it = patch_index.find(halfedge->opposite()->face());
    if (source_it == patch_index.end() || target_it == patch_index.end()) {
      continue;
    }

    const int source = source_it->second;
    const int target = target_it->second;
    if (source >= target) {
      continue;
    }

    const double length = measures.arc_length(halfedge);
    if (!(length > 0.0) || !std::isfinite(length)) {
      continue;
    }
    graph.arcs.push_back(
        {source, target, length, source_vector_area,
         circular_arc_vector_area(boundary, halfedge->opposite(),
                                  graph.sphere_center[target])});
  }
  return graph;
}

// Double-precision signs smaller than this, relative to their operands, are
// decided by the exact spherical kernel.
constexpr double kRelativeTolerance = 1e-9;
constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

struct Sphere_d {
  Vector_3d center;
  double squared_radius = 0.0;
};

struct Circle_d {
  Vector_3d center;
  double squared_radius = 0.0;
};

Sphere_d inflated_sphere(const Vertex_handle &vertex, double alpha) {
  return {to_vector(vertex->point().point()),
          CGAL::to_double(vertex->point().weight()) + alpha};
}

Circle_d intersection_circle(const Sphere_d &first, const Sphere_d &second) {
  const Vector_3d offset = second.center - first.center;
  const double squared_distance = dot(offset, offset);
  const double lambda =
      0.5 * (squared_distance + first.squared_radius - second.squared_radius) /
      squared_distance;
  return {first.center + lambda * offset,
          first.squared_radius - lambda * lambda * squared_distance};
}

Spherical_kernel::Sphere_3 exact_sphere(const Vertex_handle &vertex,
                                        double alpha) {
  const auto &point = vertex->point().point();
  return Spherical_kernel::Sphere_3(
      Spherical_kernel::Point_3(point.x(), point.y(), point.z()),
      Spherical_kernel::FT(CGAL::to_double(vertex->point().weight()) + alpha));
}

// Geodesic curvature of a boundary circle on the face sphere, positive when the
// face lies on the smaller part of the sphere (SBL convention).
double geodesic_curvature(const Sphere_d &face, const Sphere_d &opposite,
                          const Circle_d &circle) {
  const Vector_3d to_face = circle.center - face.center;
  const double curvature = std::sqrt(
      dot(to_face, to_face) / (circle.squared_radius * face.squared_radius));
  const bool smallest_part =
      dot(to_face, circle.center - opposite.center) >= 0.0 &&
      face.squared_radius < opposite.squared_radius;
  return smallest_part ? curvature : -curvature;
}

// Vector area swept on the face sphere by the boundary arc ending at `start`
// and starting at `end`, as in circular_arc_vector_area.
Vector_3d arc_vector_area(const Sphere_d &face, const Sphere_d &opposite,
                          const Circle_d &circle, const Vector_3d &start,
                          const Vector_3d &end) {
  const Vector_3d axis = normalized(face.center - opposite.center);
  const double radius = std::sqrt(std::max(0.0, circle.squared_radius));
  const Vector_3d circle_center = circle.center - face.center;
  const Vector_3d source = normalized(start - circle.center);
  const Vector_3d target = normalized(end - circle.center);
  double angle = std::atan2(dot(axis, cross(source, target)),
                            std::clamp(dot(source, target), -1.0, 1.0));
  if (angle <= 0.0) {
    angle += 2.0 * kPi;
  }
  const Vector_3d u = source;
  const Vector_3d v = cross(axis, u);
  return radius * ((std::cos(angle) - 1.0) * cross(circle_center, u) +
                   std::sin(angle) * cross(circle_center, v)) +
         (radius * radius * angle) * axis;
}

Vector_3d full_circle_vector_area(const Sphere_d &face,
                                  const Sphere_d &opposite,
                                  const Circle_d &circle) {
  return (2.0 * kPi * std::max(0.0, circle.squared_radius)) *
         normalized(face.center - opposite.center);
}

class Disjoint_sets {
public:
  explicit Disjoint_sets(std::size_t size = 0) { resize(size); }

  void resize(std::size_t size) {
    const std::size_t old_size = parent_.size();
    parent_.resize(size);
    std::iota(parent_.begin() + old_size, parent_.end(), old_size);
  }

  std::size_t size() const { return parent_.size(); }

  std::size_t find(std::size_t item) {
    while (parent_[item] != item) {
      parent_[item] = parent_[parent_[item]];
      item = parent_[item];
    }
    return item;
  }

  void unite(std::size_t first, std::size_t second) {
    first = find(first);
    second = find(second);
    if (first != second) {
      parent_[std::max(first, second)] = std::min(first, second);
    }
  }

private:
  std::vector<std::size_t> parent_;
};

// Patch graph built straight from the alpha complex with the conventions of
// SBL's union-of-balls boundary: a boundary vertex on the exterior side of each
// regular facet and on both sides of each singular facet, one arc per run of
// exterior cells around a boundary edge, one face per connected set of exterior
// cells around a boundary vertex, and Gauss-Bonnet face areas. Geometry is
// evaluated in double precision, with the exact spherical kernel deciding
// uncertain signs. Tangent configurations, which SBL marks as degenerated, are
// left to the exact path.
class Direct_patch_graph_builder {
public:
  Direct_patch_graph_builder(Alpha_complex &alpha_complex, double alpha)
      : alpha_complex_(alpha_complex), alpha_(alpha) {}

  std::optional<Patch_graph> build(const Atom_lookup &atom_index) {
    if (alpha_complex_.dimension() != 3) {
      return std::nullopt;
    }
    index_cells();
    if (!build_faces() || !build_arcs() || !add_turning_angles()) {
      return std::nullopt;
    }
    count_cycles();
    return patch_graph(atom_index);
  }

private:
  struct Face {
    Vertex_handle vertex;
    bool is_full_sphere;
    bool is_exterior;
    int cycle_count = 0;
    double turning_angle_sum = 0.0;
    double geodesic_curvature_sum = 0.0;
    Vector_3d normal_moment;
  };

  // A boundary arc and its two sides. A node identifies a boundary vertex on
  // one face, and links the arc into that face's boundary cycles.
  struct Arc {
    std::size_t first_face;
    std::size_t second_face;
    double length;
    Vector_3d first_vector_area;
    Vector_3d second_vector_area;
    std::size_t first_node = kNone;
    std::size_t second_node = kNone;
    std::size_t source_point = kNone;
    std::size_t target_point = kNone;
    double sweep = 2.0 * kPi;
  };

  // A corner is a vertex of a cell and a slot is a facet seen from one of its
  // two cells, which locates a boundary vertex.
  static std::size_t corner(const Cell_handle &cell, int vertex) {
    return 4 * cell->info() + static_cast<std::size_t>(vertex);
  }

  static std::size_t slot(const Cell_handle &cell, int facet) {
    return 4 * cell->info() + static_cast<std::size_t>(facet);
  }

  std::size_t node(const Cell_handle &cell, int facet,
                   const Vertex_handle &vertex) {
    return 4 * boundary_vertex(cell, facet) +
           static_cast<std::size_t>(cell->index(vertex));
  }

  bool is_exterior(const Cell_handle &cell) const {
    return alpha_complex_.classify(cell) == Alpha_complex::EXTERIOR;
  }

  void index_cells() {
    std::size_t count = 0;
    for (auto cell = alpha_complex_.all_cells_begin();
         cell != alpha_complex_.all_cells_end(); ++cell) {
      cell->info() = count++;
    }
    cell_count_ = count;
    face_of_corner_.assign(4 * cell_count_, kNone);
    boundary_vertex_of_slot_.assign(4 * cell_count_, kNone);
  }

  bool is_reduced_to_point(const Vertex_handle &vertex) const {
    return Kernel::Compare_weighted_squared_radius_3()(vertex->point(),
                                                       alpha_) == CGAL::EQUAL;
  }

  bool build_faces() {
    // Exterior cells joined across exterior facets form the voids; restricted
    // to the cells around one vertex they form the faces on its sphere.
    Disjoint_sets voids(cell_count_);
    Disjoint_sets corners(4 * cell_count_);
    for (auto cell = alpha_complex_.all_cells_begin();
         cell != alpha_complex_.all_cells_end(); ++cell) {
      for (int facet = 0; facet < 4; ++facet) {
        const Cell_handle neighbor = cell->neighbor(facet);
        if (neighbor->info() < cell->info()) {
          continue;
        }
        const auto type = alpha_complex_.classify(Facet(cell, facet));
        if (type == Alpha_complex::REGULAR || type == Alpha_complex::SINGULAR) {
          boundary_facets_.emplace_back(cell, facet);
        }
        if (type != Alpha_complex::EXTERIOR) {
          continue;
        }
        voids.unite(cell->info(), neighbor->info());
        for (int k = 1; k < 4; ++k) {
          const int vertex = (facet + k) % 4;
          corners.unite(corner(cell, vertex),
                        corner(neighbor, neighbor->index(cell->vertex(vertex))));
        }
      }
    }
    const std::size_t outside =
        voids.find(alpha_complex_.infinite_cell()->info());

    for (auto cell = alpha_complex_.all_cells_begin();
         cell != alpha_complex_.all_cells_end(); ++cell) {
      if (!is_exterior(cell)) {
        continue;
      }
      for (int vertex = 0; vertex < 4; ++vertex) {
        const Vertex_handle sphere = cell->vertex(vertex);
        if (alpha_complex_.is_infinite(sphere) ||
            alpha_complex_.classify(sphere) != Alpha_complex::REGULAR) {
          continue;
        }
        const std::size_t root = corners.find(corner(cell, vertex));
        if (face_of_corner_[root] == kNone) {
          if (is_reduced_to_point(sphere)) {
            return false;
          }
          face_of_corner_[root] = faces_.size();
          faces_.push_back({sphere, false, voids.find(cell->info()) == outside});
        }
        face_of_corner_[corner(cell, vertex)] = face_of_corner_[root];
      }
    }

    for (auto vertex = alpha_complex_.finite_vertices_begin();
         vertex != alpha_complex_.finite_vertices_end(); ++vertex) {
      if (alpha_complex_.classify(vertex) != Alpha_complex::SINGULAR) {
        continue;
      }
      if (is_reduced_to_point(vertex)) {
        return false;
      }
      faces_.push_back(
          {vertex, true, voids.find(vertex->cell()->info()) == outside});
    }
    return true;
  }

  static std::uint8_t edge_bit(int first, int second) {
    static constexpr std::uint8_t bits[4][4] = {
        {0, 1, 2, 4}, {1, 0, 8, 16}, {2, 8, 0, 32}, {4, 16, 32, 0}};
    return bits[first][second];
  }

  // Collects the cells around an edge and marks the edge as visited in each.
  void collect_ring(const Cell_handle &cell, int first, int second) {
    const Vertex_handle first_vertex = cell->vertex(first);
    const Vertex_handle second_vertex = cell->vertex(second);
    ring_.clear();
    auto circulator = alpha_complex_.incident_cells(cell, first, second);
    const auto start = circulator;
    do {
      visited_edges_[circulator->info()] |= edge_bit(
          circulator->index(first_vertex), circulator->index(second_vertex));
      ring_.push_back(circulator);
    } while (++circulator != start);
  }

  bool has_degenerate_circle(const Cell_handle &cell, int first,
                             int second) const {
    return Kernel::Compare_weighted_squared_radius_3()(
               cell->vertex(first)->point(), cell->vertex(second)->point(),
               alpha_) == CGAL::EQUAL;
  }

  bool build_arcs() {
    visited_edges_.assign(cell_count_, 0);
    // The edges of regular and singular facets are the regular edges.
    for (const Facet &facet : boundary_facets_) {
      for (int k = 1; k < 3; ++k) {
        for (int l = k + 1; l < 4; ++l) {
          const int first = (facet.second + k) % 4;
          const int second = (facet.second + l) % 4;
          if (visited_edges_[facet.first->info()] & edge_bit(first, second)) {
            continue;
          }
          if (has_degenerate_circle(facet.first, first, second) ||
              !add_regular_edge(facet.first, first, second)) {
            return false;
          }
        }
      }
    }

    // A singular edge lies in no facet of the complex: all cells around it are
    // exterior and its two spheres meet.
    for (auto cell = alpha_complex_.all_cells_begin();
         cell != alpha_complex_.all_cells_end(); ++cell) {
      if (!is_exterior(cell)) {
        continue;
      }
      for (int first = 0; first < 3; ++first) {
        for (int second = first + 1; second < 4; ++second) {
          if (visited_edges_[cell->info()] & edge_bit(first, second)) {
            continue;
          }
          const Vertex_handle first_vertex = cell->vertex(first);
          const Vertex_handle second_vertex = cell->vertex(second);
          if (alpha_complex_.is_infinite(first_vertex) ||
              alpha_complex_.is_infinite(second_vertex) ||
              alpha_complex_.classify(first_vertex) != Alpha_complex::REGULAR ||
              alpha_complex_.classify(second_vertex) != Alpha_complex::REGULAR ||
              Kernel::Compare_weighted_squared_radius_3()(
                  first_vertex->point(), second_vertex->point(), alpha_) ==
                  CGAL::LARGER) {
            continue;
          }
          collect_ring(cell, first, second);
          if (alpha_complex_.classify(Edge(cell, first, second)) !=
              Alpha_complex::SINGULAR) {
            continue;
          }
          if (has_degenerate_circle(cell, first, second)) {
            return false;
          }
          add_full_circle(cell, first, second);
        }
      }
    }
    return true;
  }

  bool add_regular_edge(const Cell_handle &cell, int first_index,
                        int second_index) {
    const Vertex_handle first = cell->vertex(first_index);
    const Vertex_handle second = cell->vertex(second_index);
    collect_ring(cell, first_index, second_index);

    // Position k is the facet between ring[k - 1] and ring[k]. An arc begins
    // where the ring enters the exterior and ends where it leaves it; a
    // singular facet does both.
    const std::size_t n = ring_.size();
    begins_.assign(n, 0);
    ends_.assign(n, 0);
    for (std::size_t k = 0; k < n; ++k) {
      const Cell_handle last = ring_[(k + n - 1) % n];
      const Cell_handle next = ring_[k];
      const bool singular =
          alpha_complex_.classify(Facet(last, last->index(next))) ==
          Alpha_complex::SINGULAR;
      begins_[k] = singular || (!is_exterior(last) && is_exterior(next));
      ends_[k] = singular || (is_exterior(last) && !is_exterior(next));
    }
    const std::size_t first_begin =
        std::find(begins_.begin(), begins_.end(), 1) - begins_.begin();
    if (first_begin == n) {
      return false;
    }

    std::size_t k = first_begin;
    do {
      const std::size_t begin = k;
      k = (begin + 1) % n;
      while (!ends_[k]) {
        k = (k + 1) % n;
      }
      const Cell_handle begin_cell = ring_[begin];
      const Cell_handle end_cell = ring_[(k + n - 1) % n];
      add_arc(first, second, begin_cell,
              begin_cell->index(ring_[(begin + n - 1) % n]), end_cell,
              end_cell->index(ring_[k]));
      while (!begins_[k]) {
        k = (k + 1) % n;
      }
    } while (k != first_begin);
    return true;
  }

  void add_full_circle(const Cell_handle &cell, int first_index,
                       int second_index) {
    const Sphere_d first = inflated_sphere(cell->vertex(first_index), alpha_);
    const Sphere_d second = inflated_sphere(cell->vertex(second_index), alpha_);
    const Circle_d first_circle = intersection_circle(first, second);
    const Circle_d second_circle = intersection_circle(second, first);

    Arc arc;
    arc.first_face = face_of_corner_[corner(cell, first_index)];
    arc.second_face = face_of_corner_[corner(cell, second_index)];
    arc.length = 2.0 * kPi * std::sqrt(std::max(0.0, first_circle.squared_radius));
    arc.first_vector_area = full_circle_vector_area(first, second, first_circle);
    arc.second_vector_area =
        full_circle_vector_area(second, first, second_circle);
    add_to_faces(arc, first, second, first_circle, second_circle);
    faces_[arc.first_face].cycle_count += 1;
    faces_[arc.second_face].cycle_count += 1;
    arcs_.push_back(arc);
  }

  // The arc of the circle between the first and second spheres that runs from
  // the boundary vertex of the begin slot to that of the end slot, on the face
  // of the first sphere; the second sphere's face sees it reversed.
  void add_arc(const Vertex_handle &first_vertex,
               const Vertex_handle &second_vertex, const Cell_handle &begin_cell,
               int begin_facet, const Cell_handle &end_cell, int end_facet) {
    const Sphere_d first = inflated_sphere(first_vertex, alpha_);
    const Sphere_d second = inflated_sphere(second_vertex, alpha_);
    const Circle_d first_circle = intersection_circle(first, second);
    const Circle_d second_circle = intersection_circle(second, first);
    const Vector_3d source = point(begin_cell, begin_facet);
    const Vector_3d target = point(end_cell, end_facet);

    const Vector_3d from = source - first_circle.center;
    const Vector_3d to = target - first_circle.center;
    const Vector_3d axis = second.center - first.center;
    const double angle = std::atan2(norm(cross(from, to)), dot(from, to));
    const double orientation = dot(cross(from, to), axis);
    CGAL::Sign sign;
    if (std::abs(orientation) >
        kRelativeTolerance * norm(from) * norm(to) * norm(axis)) {
      sign = orientation > 0.0 ? CGAL::POSITIVE : CGAL::NEGATIVE;
    } else {
      sign = exact_arc_orientation(first_vertex, second_vertex, begin_cell,
                                   begin_facet, end_cell, end_facet);
    }
    const double sweep = sign == CGAL::NEGATIVE ? 2.0 * kPi - angle : angle;

    Arc arc;
    arc.first_face =
        face_of_corner_[corner(begin_cell, begin_cell->index(first_vertex))];
    arc.second_face =
        face_of_corner_[corner(begin_cell, begin_cell->index(second_vertex))];
    arc.length =
        sweep * std::sqrt(std::max(0.0, first_circle.squared_radius));
    arc.source_point = boundary_vertex(begin_cell, begin_facet);
    arc.target_point = boundary_vertex(end_cell, end_facet);
    arc.sweep = sweep;
    arc.first_vector_area =
        arc_vector_area(first, second, first_circle, target, source);
    arc.second_vector_area =
        arc_vector_area(second, first, second_circle, source, target);
    add_to_faces(arc, first, second, first_circle, second_circle);

    arc.first_node = node(begin_cell, begin_facet, first_vertex);
    arc.second_node = node(begin_cell, begin_facet, second_vertex);
    boundary_cycles_.unite(arc.first_node,
                           node(end_cell, end_facet, first_vertex));
    boundary_cycles_.unite(arc.second_node,
                           node(end_cell, end_facet, second_vertex));
    arcs_.push_back(arc);
  }

  void add_to_faces(const Arc &arc, const Sphere_d &first,
                    const Sphere_d &second, const Circle_d &first_circle,
                    const Circle_d &second_circle) {
    Face &first_face = faces_[arc.first_face];
    Face &second_face = faces_[arc.second_face];
    first_face.geodesic_curvature_sum +=
        arc.length * geodesic_curvature(first, second, first_circle);
    second_face.geodesic_curvature_sum +=
        arc.length * geodesic_curvature(second, first, second_circle);
    first_face.normal_moment =
        first_face.normal_moment + 0.5 * arc.first_vector_area;
    second_face.normal_moment =
        second_face.normal_moment + 0.5 * arc.second_vector_area;
  }

  bool add_turning_angles() {
    for (const Facet &facet : boundary_facets_) {
      const Cell_handle cell = facet.first;
      const Facet mirror = alpha_complex_.mirror_facet(facet);
      if (alpha_complex_.classify(facet) == Alpha_complex::REGULAR) {
        const Facet exposed = is_exterior(cell) ? facet : mirror;
        add_turning_angles(exposed.first, exposed.second);
        continue;
      }
      if (Kernel::Compare_weighted_squared_radius_3()(
              cell->vertex((facet.second + 1) % 4)->point(),
              cell->vertex((facet.second + 2) % 4)->point(),
              cell->vertex((facet.second + 3) % 4)->point(),
              alpha_) == CGAL::EQUAL) {
        return false;
      }
      add_turning_angles(cell, facet.second);
      add_turning_angles(mirror.first, mirror.second);
    }
    return true;
  }

  // Exterior angle, on each of the three face boundaries through a boundary
  // vertex, between the two circles meeting there.
  void add_turning_angles(const Cell_handle &cell, int facet) {
    const Vector_3d at = point(cell, facet);
    for (int k = 0; k < 3; ++k) {
      const int face_vertex = (facet + 1 + k) % 4;
      const Sphere_d face = inflated_sphere(cell->vertex(face_vertex), alpha_);
      const Vector_3d first = tangent(
          face,
          inflated_sphere(cell->vertex((facet + 1 + (k + 1) % 3) % 4), alpha_),
          at);
      const Vector_3d second = tangent(
          face,
          inflated_sphere(cell->vertex((facet + 1 + (k + 2) % 3) % 4), alpha_),
          at);
      faces_[face_of_corner_[corner(cell, face_vertex)]].turning_angle_sum +=
          std::atan2(norm(cross(first, second)), dot(first, second));
    }
  }

  static Vector_3d tangent(const Sphere_d &face, const Sphere_d &opposite,
                           const Vector_3d &at) {
    return cross(at - intersection_circle(face, opposite).center,
                 opposite.center - face.center);
  }

  void count_cycles() {
    std::vector<char> counted(boundary_cycles_.size(), 0);
    for (const Arc &arc : arcs_) {
      if (arc.first_node == kNone) {
        continue;
      }
      for (const auto &[face, node] :
           {std::pair{arc.first_face, arc.first_node},
            std::pair{arc.second_face, arc.second_node}}) {
        const std::size_t root = boundary_cycles_.find(node);
        if (!counted[root]) {
          counted[root] = 1;
          faces_[face].cycle_count += 1;
        }
      }
    }
  }

  Patch_graph patch_graph(const Atom_lookup &atom_index) const {
    Patch_graph graph;
    std::vector<int> patch_of_face(faces_.size(), -1);
    for (std::size_t i = 0; i < faces_.size(); ++i) {
      const Face &face = faces_[i];
      if (!face.is_exterior) {
        continue;
      }
      const double squared_radius =
          CGAL::to_double(face.vertex->point().weight()) + alpha_;
      // Gauss-Bonnet on a sphere with one disk removed per boundary cycle.
      const double area =
          face.is_full_sphere
              ? 4.0 * kPi * squared_radius
              : squared_radius * (2.0 * kPi * (2 - face.cycle_count) -
                                  face.turning_angle_sum -
                                  face.geodesic_curvature_sum);
      patch_of_face[i] =
          graph.add_patch(area, face.vertex, alpha_, atom_index(face.vertex),
                          face.is_full_sphere ? 0 : face.cycle_count);
      graph.normal_moment.back() = face.normal_moment;
    }

    graph.boundary_points = points_;
    const auto point_index = [](std::size_t point) {
      return point == kNone ? std::int64_t{-1}
                            : static_cast<std::int64_t>(point);
    };
    for (const Arc &arc : arcs_) {
      const int first = patch_of_face[arc.first_face];
      const int second = patch_of_face[arc.second_face];
      if (first < 0 || second < 0 || !(arc.length > 0.0) ||
          !std::isfinite(arc.length)) {
        continue;
      }
      graph.boundary_arcs.push_back({first, second,
                                     point_index(arc.source_point),
                                     point_index(arc.target_point), arc.sweep});
      if (first < second) {
        graph.arcs.push_back({first, second, arc.length, arc.first_vector_area,
                              arc.second_vector_area});
      } else {
        graph.arcs.push_back({second, first, arc.length,
                              arc.second_vector_area, arc.first_vector_area});
      }
    }
    return graph;
  }

  // Index of the boundary vertex in a slot, created with its point and its
  // three boundary cycle nodes on first use.
  std::size_t boundary_vertex(const Cell_handle &cell, int facet) {
    std::size_t &index = boundary_vertex_of_slot_[slot(cell, facet)];
    if (index == kNone) {
      index = points_.size();
      points_.push_back(compute_point(cell, facet));
      boundary_cycles_.resize(4 * points_.size());
    }
    return index;
  }

  Vector_3d point(const Cell_handle &cell, int facet) {
    return points_[boundary_vertex(cell, facet)];
  }

  // Intersection of the facet's three spheres on the side of the cell, as in
  // SBL's get_point.
  Vector_3d compute_point(const Cell_handle &cell, int facet) {
    const Sphere_d first =
        inflated_sphere(cell->vertex((facet + 1) % 4), alpha_);
    const Sphere_d second =
        inflated_sphere(cell->vertex((facet + 2) % 4), alpha_);
    const Sphere_d third =
        inflated_sphere(cell->vertex((facet + 3) % 4), alpha_);
    const Vector_3d u = second.center - first.center;
    const Vector_3d w = third.center - first.center;
    const Vector_3d normal = cross(u, w);
    const double squared_normal = dot(normal, normal);
    if (squared_normal > kRelativeTolerance * dot(u, u) * dot(w, w)) {
      // Foot of the radical line of the three spheres in the plane of their
      // centers.
      const double a =
          0.5 * (dot(u, u) + first.squared_radius - second.squared_radius);
      const double b =
          0.5 * (dot(w, w) + first.squared_radius - third.squared_radius);
      const Vector_3d offset = (1.0 / squared_normal) *
                               (a * cross(w, normal) + b * cross(normal, u));
      const double squared_height = first.squared_radius - dot(offset, offset);
      const bool is_mirror = alpha_complex_.is_infinite(cell);
      const Facet reference_facet =
          is_mirror ? alpha_complex_.mirror_facet(Facet(cell, facet))
                    : Facet(cell, facet);
      const Vector_3d reference = to_vector(
          reference_facet.first->vertex(reference_facet.second)->point().point());
      const double side = (is_mirror ? -1.0 : 1.0) *
                          dot(normal, reference - first.center);
      if (squared_height > kRelativeTolerance * first.squared_radius &&
          std::abs(side) > kRelativeTolerance * std::sqrt(squared_normal) *
                               norm(reference - first.center)) {
        const double height = std::sqrt(squared_height / squared_normal);
        const Vector_3d foot = first.center + offset;
        return side > 0.0 ? foot + height * normal : foot - height * normal;
      }
    }
    return to_vector(exact_point(cell, facet));
  }

  Spherical_kernel::Circular_arc_point_3 exact_point(const Cell_handle &cell,
                                                     int facet) const {
    const auto first = exact_sphere(cell->vertex((facet + 1) % 4), alpha_);
    const auto second = exact_sphere(cell->vertex((facet + 2) % 4), alpha_);
    const auto third = exact_sphere(cell->vertex((facet + 3) % 4), alpha_);
    using Intersection =
        std::pair<Spherical_kernel::Circular_arc_point_3, unsigned>;
    std::vector<Intersection> intersections;
    Spherical_kernel::Intersect_3()(
        first, second, third,
        CGAL::dispatch_or_drop_output<Intersection>(
            std::back_inserter(intersections)));
    if (intersections.empty() || intersections.size() > 2) {
      throw std::runtime_error("boundary vertex spheres do not meet in a point");
    }
    if (intersections.size() == 1) {
      return intersections[0].first;
    }

    const bool is_mirror = alpha_complex_.is_infinite(cell);
    const Facet reference_facet =
        is_mirror ? alpha_complex_.mirror_facet(Facet(cell, facet))
                  : Facet(cell, facet);
    const auto &reference =
        reference_facet.first->vertex(reference_facet.second)->point().point();
    const Spherical_kernel::Plane_3 plane(first.center(), second.center(),
                                          third.center());
    const auto &candidate = intersections[0].first;
    const auto candidate_side = candidate.x() * plane.a() +
                                candidate.y() * plane.b() +
                                candidate.z() * plane.c() + plane.d();
    Spherical_kernel::FT reference_side =
        Spherical_kernel::FT(reference.x()) * plane.a() +
        Spherical_kernel::FT(reference.y()) * plane.b() +
        Spherical_kernel::FT(reference.z()) * plane.c() + plane.d();
    if (is_mirror) {
      reference_side = -reference_side;
    }
    return reference_side * candidate_side > 0 ? candidate
                                               : intersections[1].first;
  }

  CGAL::Sign exact_arc_orientation(const Vertex_handle &first_vertex,
                                   const Vertex_handle &second_vertex,
                                   const Cell_handle &begin_cell,
                                   int begin_facet, const Cell_handle &end_cell,
                                   int end_facet) {
    const auto first = exact_sphere(first_vertex, alpha_);
    const auto second = exact_sphere(second_vertex, alpha_);
    const auto circle = std::get<Spherical_kernel::Circle_3>(
        *Spherical_kernel::Intersect_3()(first, second));
    const auto source = exact_point(begin_cell, begin_facet);
    const auto target = exact_point(end_cell, end_facet);
    const Spherical_kernel::Circular_arc_3 arc =
        source != target
            ? Spherical_kernel::Circular_arc_3(circle, source, target)
            : Spherical_kernel::Circular_arc_3(circle, source);
    return CGAL::get_certain(
        Spherical_extension::Is_largest_circular_arc_3()(arc, first, second));
  }

  Alpha_complex &alpha_complex_;
  double alpha_;
  std::size_t cell_count_ = 0;
  std::vector<Face> faces_;
  std::vector<Arc> arcs_;
  std::vector<Facet> boundary_facets_;
  std::vector<Cell_handle> ring_;
  std::vector<char> begins_;
  std::vector<char> ends_;
  std::vector<std::uint8_t> visited_edges_;
  std::vector<std::size_t> face_of_corner_;
  std::vector<std::size_t> boundary_vertex_of_slot_;
  std::vector<Vector_3d> points_;
  Disjoint_sets boundary_cycles_;
};

// Splitting of patches with two or more boundary cycles. On such a patch (a
// ring, or a patch with holes) the cycles' contributions to the vector area
// partly cancel, so its normal and centre are poor. Each one is cut by planes
// through its sphere center:
// - a border direction points from the sphere center to the middle of the hole
//   the border encloses (the hole's normalized vector area);
// - with two borders, the patch is cut by the plane through both directions
//   (normal d1 x d2) and by the perpendicular plane between them (normal along
//   d1 - d2), into four pieces;
// - with three or more, a piece is cut while it holds two or more borders (a
//   whole hole inside it, or two holes before the first cut), by the plane
//   through the two most perpendicular directions of its inside holes, paired
//   after the first cut with the holes it crosses as well; at most six cuts
//   per piece.
// Pieces are measured from their boundary arcs: area by Gauss-Bonnet, vector
// area by Stokes, and each boundary arc is split at the cuts and assigned to
// the piece on its side. A piece that a hole separates into several components
// gives one patch per component. Two pieces of the same patch share an edge as
// long as their cut.
namespace splitting {

// Crossings closer than this (radians) to an arc end, or to a crossing of
// another patch's cut, are taken at that point.
constexpr double kEndpointTolerance = 1e-11;
constexpr int kSamplesPerArc = 16;
constexpr double kTwoPi = 2.0 * kPi;

Vector_3d perpendicular(const Vector_3d &axis) {
  const Vector_3d reference =
      std::abs(axis.y) < 0.9 ? Vector_3d{0.0, 1.0, 0.0} : Vector_3d{1.0, 0.0, 0.0};
  return normalized(cross(axis, reference));
}

double wrap(double angle) {
  angle = std::fmod(angle, kTwoPi);
  return angle < 0.0 ? angle + kTwoPi : angle;
}

// Circular arc running counterclockwise about `axis` from `u` by `sweep`.
struct Circle_arc {
  Vector_3d center;
  double radius = 0.0;
  Vector_3d axis;
  Vector_3d u;
  Vector_3d v;
  double sweep = 0.0;

  Circle_arc() = default;
  Circle_arc(const Vector_3d &center_, double radius_, const Vector_3d &axis_,
             const Vector_3d &start, double sweep_)
      : center(center_), radius(radius_), axis(axis_), u(start),
        v(cross(axis_, start)), sweep(sweep_) {}

  Vector_3d direction(double angle) const {
    return std::cos(angle) * u + std::sin(angle) * v;
  }
  Vector_3d point(double angle) const {
    return center + radius * direction(angle);
  }
  Vector_3d tangent(double angle) const {
    return (-std::sin(angle)) * u + std::cos(angle) * v;
  }
  Circle_arc piece(double start, double stop) const {
    return {center, radius, axis, direction(start), stop - start};
  }
  Circle_arc reversed() const {
    return {center, radius, -1.0 * axis, direction(sweep), sweep};
  }
  // Integral of (X - origin) x dX along the arc.
  Vector_3d moment(const Vector_3d &origin) const {
    const Vector_3d chord = (std::cos(sweep) - 1.0) * u + std::sin(sweep) * v;
    return radius * cross(center - origin, chord) +
           (radius * radius * sweep) * axis;
  }
  // (solution, angle) where the arc meets the plane through `origin`.
  std::vector<std::pair<int, double>>
  plane_crossings(const Vector_3d &origin, const Vector_3d &normal) const {
    const double offset = dot(center - origin, normal);
    const double b = radius * dot(u, normal);
    const double c = radius * dot(v, normal);
    const double amplitude = std::hypot(b, c);
    std::vector<std::pair<int, double>> crossings;
    if (amplitude <= std::abs(offset)) {
      return crossings;
    }
    const double base = std::atan2(c, b);
    const double half = std::acos(-offset / amplitude);
    const double angles[2] = {base + half, base - half};
    for (int solution = 0; solution < 2; ++solution) {
      double angle = wrap(angles[solution]);
      if (angle > sweep + kEndpointTolerance) {
        if (kTwoPi - angle <= kEndpointTolerance) {
          angle = 0.0;
        } else {
          continue;
        }
      }
      crossings.emplace_back(solution, std::min(angle, sweep));
    }
    return crossings;
  }
  // Minimum of (X - origin) . normal over the arc.
  double minimum_along(const Vector_3d &origin, const Vector_3d &normal) const {
    const double offset = dot(center - origin, normal);
    const double b = radius * dot(u, normal);
    const double c = radius * dot(v, normal);
    double lowest = std::min(offset + b, offset + b * std::cos(sweep) +
                                             c * std::sin(sweep));
    const double critical = wrap(std::atan2(c, b) + kPi);
    if (critical <= sweep) {
      lowest = std::min(lowest, offset + b * std::cos(critical) +
                                    c * std::sin(critical));
    }
    return lowest;
  }
};

// Boundary point keys: {kind, ...} with kinds vertex {0, point}, loop of a full
// circle {1, arc}, cut crossing {2, arc, patch, plane, solution}, meeting of two
// cuts {3, patch, plane, plane, sign}, cut circle without breaks {4, patch,
// plane}.
using Key = std::array<std::int64_t, 6>;

Key key(std::int64_t kind, std::int64_t a, std::int64_t b = 0,
        std::int64_t c = 0, std::int64_t d = 0, std::int64_t e = 0) {
  return {kind, a, b, c, d, e};
}

// A piece of boundary with the region on its left, and the level of its circle
// on the unit sphere (its integrated geodesic curvature is sweep * level).
struct Boundary_piece {
  Circle_arc arc;
  Key start;
  Key end;
  double level;
};

std::vector<std::vector<std::size_t>>
boundary_cycles(const std::vector<Boundary_piece> &boundary) {
  std::map<Key, std::size_t> by_start;
  for (std::size_t i = 0; i < boundary.size(); ++i) {
    if (!by_start.emplace(boundary[i].start, i).second) {
      throw std::runtime_error("two boundary pieces start at the same point");
    }
  }
  std::vector<char> seen(boundary.size(), 0);
  std::vector<std::vector<std::size_t>> cycles;
  for (std::size_t first = 0; first < boundary.size(); ++first) {
    if (seen[first]) {
      continue;
    }
    std::vector<std::size_t> cycle;
    std::size_t current = first;
    while (!seen[current]) {
      seen[current] = 1;
      cycle.push_back(current);
      const auto following = by_start.find(boundary[current].end);
      if (following == by_start.end()) {
        throw std::runtime_error("a boundary piece has no successor");
      }
      current = following->second;
    }
    if (current != first) {
      throw std::runtime_error("boundary pieces do not close into cycles");
    }
    cycles.push_back(std::move(cycle));
  }
  return cycles;
}

double turning_angle(const Circle_arc &incoming, const Circle_arc &outgoing,
                     const Vector_3d &sphere_center) {
  const Vector_3d outward = incoming.point(incoming.sweep) - sphere_center;
  const Vector_3d t_in = incoming.tangent(incoming.sweep);
  const Vector_3d t_out = outgoing.tangent(0.0);
  return std::atan2(dot(outward, cross(t_in, t_out)),
                    norm(outward) * dot(t_in, t_out));
}

// Area of the region left of the cycles, assumed connected, in units of R^2.
double gauss_bonnet(const std::vector<Boundary_piece> &boundary,
                    const std::vector<std::vector<std::size_t>> &cycles,
                    const Vector_3d &sphere_center) {
  double turning = 0.0;
  double curvature = 0.0;
  for (const auto &cycle : cycles) {
    for (std::size_t k = 0; k < cycle.size(); ++k) {
      turning += turning_angle(boundary[cycle[k]].arc,
                               boundary[cycle[(k + 1) % cycle.size()]].arc,
                               sphere_center);
      curvature += boundary[cycle[k]].arc.sweep * boundary[cycle[k]].level;
    }
  }
  return kTwoPi * (2.0 - static_cast<double>(cycles.size())) - turning -
         curvature;
}

// Cut planes through the sphere center and the tree of pieces they make.
class Cut_plan {
public:
  struct Node {
    int plane = -1;
    int plus = -1;
    int minus = -1;
    int leaf = -1;
  };

  std::vector<Vector_3d> normals;
  std::vector<Node> nodes;
  int leaf_count = 0;
  int root = -1;

  using Inside = std::function<bool(int, const Vector_3d &, int)>;
  using Crossed =
      std::function<bool(int, const std::vector<std::pair<Vector_3d, int>> &)>;

  Cut_plan(const std::vector<Vector_3d> &directions, Inside inside,
           Crossed crossed)
      : directions_(directions), inside_(std::move(inside)),
        crossed_(std::move(crossed)) {
    root = directions.size() == 2 ? two_borders() : split({});
  }

  // Node holding `offset` (point minus sphere center) below `start`: a leaf,
  // or the first node cut by `stop`.
  int walk(const Vector_3d &offset, int stop = -1, int start = -1) const {
    int current = start < 0 ? root : start;
    while (nodes[current].leaf < 0) {
      const Node &node = nodes[current];
      if (node.plane == stop) {
        return current;
      }
      current = dot(offset, normals[node.plane]) > 0.0 ? node.plus : node.minus;
    }
    return current;
  }

private:
  int add_leaf() {
    nodes.push_back({-1, -1, -1, leaf_count++});
    return static_cast<int>(nodes.size()) - 1;
  }

  int add_cut(int plane, int plus, int minus) {
    nodes.push_back({plane, plus, minus, -1});
    return static_cast<int>(nodes.size()) - 1;
  }

  int register_plane(const Vector_3d &normal) {
    for (std::size_t i = 0; i < normals.size(); ++i) {
      if (norm(cross(normal, normals[i])) < 1e-9) {
        return static_cast<int>(i);
      }
    }
    normals.push_back(normal);
    return static_cast<int>(normals.size()) - 1;
  }

  int two_borders() {
    const Vector_3d &first = directions_[0];
    const Vector_3d &second = directions_[1];
    Vector_3d normal = cross(first, second);
    if (norm(normal) < 1e-9) {
      normal = perpendicular(first);
    }
    const int through = register_plane(normalized(normal));
    const Vector_3d difference = first - second;
    if (norm(difference) < 1e-9) {
      const int plus = add_leaf();
      const int minus = add_leaf();
      return add_cut(through, plus, minus);
    }
    const int between = register_plane(normalized(difference));
    const int plus_plus = add_leaf();
    const int plus_minus = add_leaf();
    const int plus = add_cut(between, plus_plus, plus_minus);
    const int minus_plus = add_leaf();
    const int minus_minus = add_leaf();
    const int minus = add_cut(between, minus_plus, minus_minus);
    return add_cut(through, plus, minus);
  }

  int split(const std::vector<std::pair<int, int>> &constraints) {
    std::vector<std::pair<Vector_3d, int>> signed_planes;
    for (const auto &[plane, side] : constraints) {
      signed_planes.emplace_back(normals[plane], side);
    }
    const int hole_count = static_cast<int>(directions_.size());
    std::vector<int> inside;
    std::vector<int> crossed;
    for (int hole = 0; hole < hole_count; ++hole) {
      bool all = true;
      for (const auto &[normal, side] : signed_planes) {
        all = all && inside_(hole, normal, side);
      }
      if (all) {
        inside.push_back(hole);
      }
    }
    if (!constraints.empty()) {
      for (int hole = 0; hole < hole_count; ++hole) {
        if (std::find(inside.begin(), inside.end(), hole) == inside.end() &&
            crossed_(hole, signed_planes)) {
          crossed.push_back(hole);
        }
      }
    }
    if (inside.size() + (constraints.empty() ? 0 : 1) < 2) {
      return add_leaf();
    }

    std::vector<std::pair<int, int>> pairs;
    if (constraints.empty()) {
      for (std::size_t i = 0; i < inside.size(); ++i) {
        for (std::size_t j = i + 1; j < inside.size(); ++j) {
          pairs.emplace_back(inside[i], inside[j]);
        }
      }
    } else {
      std::vector<int> partners = inside;
      partners.insert(partners.end(), crossed.begin(), crossed.end());
      for (const int h : inside) {
        for (const int k : partners) {
          if (k != h) {
            pairs.emplace_back(h, k);
          }
        }
      }
    }
    Vector_3d normal;
    Vector_3d anchor;
    if (!pairs.empty()) {
      double best = -1.0;
      for (const auto &[h, k] : pairs) {
        const double spread = norm(cross(directions_[h], directions_[k]));
        if (spread > best) {
          best = spread;
          normal = cross(directions_[h], directions_[k]);
          anchor = directions_[h];
        }
      }
    } else {
      normal = cross(directions_[inside[0]], normals[constraints.back().first]);
      anchor = directions_[inside[0]];
    }
    if (norm(normal) < 1e-9) {
      normal = perpendicular(anchor);
    }
    const int plane = register_plane(normalized(normal));
    for (const auto &[existing, side] : constraints) {
      if (existing == plane) {
        return add_leaf();
      }
    }
    auto plus_constraints = constraints;
    plus_constraints.emplace_back(plane, 1);
    const int plus = split(plus_constraints);
    auto minus_constraints = constraints;
    minus_constraints.emplace_back(plane, -1);
    const int minus = split(minus_constraints);
    return add_cut(plane, plus, minus);
  }

  std::vector<Vector_3d> directions_;
  Inside inside_;
  Crossed crossed_;
};

// One side of an edge contribution: an unsplit patch (leaf -1), or a boundary
// piece of a split patch's leaf.
struct Side {
  int patch;
  int leaf;
  std::size_t position;
};

struct Contribution {
  Side first;
  Side second;
  double length;
  Vector_3d first_vector_area;
  Vector_3d second_vector_area;
  Key from;
  Key to;
  Vector_3d from_point;
  Vector_3d to_point;
  double sweep;
  bool cut;
};

struct Crossing {
  double angle;
  Key point;
  int patch;
  int plane;
};

struct Split_patch {
  std::optional<Cut_plan> plan;
  std::vector<Vector_3d> border_points;
  std::vector<std::pair<std::size_t, int>> halfedges;
  std::vector<std::vector<Boundary_piece>> leaves;
};

class Splitter {
public:
  explicit Splitter(const Patch_graph &graph) : graph_(graph) {}

  Patch_graph run() {
    const std::size_t patch_count = graph_.area.size();
    split_index_.assign(patch_count, -1);
    for (std::size_t p = 0; p < patch_count; ++p) {
      if (graph_.cycle_count[p] >= 2) {
        split_index_[p] = static_cast<int>(patches_.size());
        patches_.emplace_back();
        split_patches_.push_back(static_cast<int>(p));
      }
    }
    collect_arcs();
    for (std::size_t s = 0; s < split_patches_.size(); ++s) {
      plan(split_patches_[s]);
      find_crossings(split_patches_[s]);
    }
    merge_crossings();
    divide_arcs();
    for (const int patch : split_patches_) {
      add_cuts(patch);
    }
    return assemble();
  }

private:
  bool is_split(int patch) const { return split_index_[patch] >= 0; }
  Split_patch &cut(int patch) { return patches_[split_index_[patch]]; }
  const Vector_3d &center(int patch) const { return graph_.sphere_center[patch]; }
  double radius(int patch) const { return graph_.radius[patch]; }

  // Every arc touching a split patch, from its source with the second patch on
  // its left.
  void collect_arcs() {
    for (std::size_t i = 0; i < graph_.boundary_arcs.size(); ++i) {
      const Boundary_arc &arc = graph_.boundary_arcs[i];
      if (!is_split(arc.first) && !is_split(arc.second)) {
        continue;
      }
      const Vector_3d offset = center(arc.second) - center(arc.first);
      const double distance = norm(offset);
      const Vector_3d axis = (1.0 / distance) * offset;
      const double ratio = 0.5 *
                           (distance * distance + radius(arc.first) * radius(arc.first) -
                            radius(arc.second) * radius(arc.second)) /
                           (distance * distance);
      const Vector_3d circle_center = center(arc.first) + ratio * offset;
      const double circle_radius = std::sqrt(radius(arc.first) * radius(arc.first) -
                                             ratio * ratio * distance * distance);
      Vector_3d start;
      std::pair<Key, Key> ends;
      if (arc.source >= 0) {
        start = normalized(graph_.boundary_points[arc.source] - circle_center);
        ends = {key(0, arc.source), key(0, arc.target)};
      } else {
        start = perpendicular(axis);
        const auto arc_id = static_cast<std::int64_t>(arcs_.size());
        ends = {key(1, arc_id), key(1, arc_id)};
      }
      const std::size_t local = arcs_.size();
      arcs_.emplace_back(circle_center, circle_radius, axis, start, arc.sweep);
      arc_patch_.emplace_back(arc.first, arc.second);
      arc_ends_.push_back(ends);
      if (is_split(arc.first)) {
        cut(arc.first).halfedges.emplace_back(local, 0);
      }
      if (is_split(arc.second)) {
        cut(arc.second).halfedges.emplace_back(local, 1);
      }
    }
    crossings_.resize(arcs_.size());
  }

  void plan(int patch) {
    Split_patch &split = cut(patch);
    const Vector_3d &c = center(patch);
    const double r = radius(patch);
    std::vector<Boundary_piece> boundary;
    for (const auto &[local, side] : split.halfedges) {
      const Circle_arc &arc = arcs_[local];
      const auto &[start, end] = arc_ends_[local];
      if (side == 1) {
        boundary.push_back({arc, start, end, dot(arc.center - c, arc.axis) / r});
      } else {
        boundary.push_back(
            {arc.reversed(), end, start, -dot(arc.center - c, arc.axis) / r});
      }
    }
    const auto cycles = boundary_cycles(boundary);
    if (static_cast<std::int64_t>(cycles.size()) != graph_.cycle_count[patch]) {
      throw std::runtime_error("patch boundary cycles disagree with the cycle count");
    }

    std::vector<Vector_3d> directions;
    std::vector<double> hole_areas;
    for (const auto &cycle : cycles) {
      Vector_3d moment;
      std::vector<Boundary_piece> hole;
      for (const std::size_t i : cycle) {
        moment = moment + boundary[i].arc.moment(c);
        hole.push_back(boundary[i]);
      }
      if (!(norm(moment) > 0.0)) {
        throw std::runtime_error("a hole has zero vector area");
      }
      directions.push_back((-1.0 / norm(moment)) * moment);
      std::vector<std::size_t> order(hole.size());
      std::iota(order.begin(), order.end(), std::size_t{0});
      hole_areas.push_back(4.0 * kPi - gauss_bonnet(hole, {order}, c));
      split.border_points.push_back(boundary[cycle[0]].arc.point(0.0) - c);
    }

    // A hole lies in an open half-space when its border does and it is
    // smaller than a hemisphere.
    auto inside = [boundary, cycles, hole_areas, c](int hole, const Vector_3d &normal,
                                                     int side) {
      if (!(hole_areas[hole] < kTwoPi)) {
        return false;
      }
      for (const std::size_t i : cycles[hole]) {
        if (!(boundary[i].arc.minimum_along(c, side * normal) > 0.0)) {
          return false;
        }
      }
      return true;
    };
    auto samples = std::make_shared<std::map<int, std::vector<Vector_3d>>>();
    auto crossed = [boundary, cycles, c, samples](
                       int hole, const std::vector<std::pair<Vector_3d, int>> &planes) {
      auto found = samples->find(hole);
      if (found == samples->end()) {
        std::vector<Vector_3d> points;
        for (const std::size_t i : cycles[hole]) {
          const Circle_arc &arc = boundary[i].arc;
          for (int k = 0; k < kSamplesPerArc; ++k) {
            const double fraction = static_cast<double>(k) / (kSamplesPerArc - 1);
            points.push_back(arc.point(fraction * arc.sweep) - c);
          }
        }
        found = samples->emplace(hole, std::move(points)).first;
      }
      for (const Vector_3d &point : found->second) {
        bool all = true;
        for (const auto &[normal, side] : planes) {
          all = all && side * dot(point, normal) > 0.0;
        }
        if (all) {
          return true;
        }
      }
      return false;
    };
    split.plan.emplace(directions, inside, crossed);
  }

  void find_crossings(int patch) {
    Split_patch &split = cut(patch);
    const auto &normals = split.plan->normals;
    for (const auto &[local, side] : split.halfedges) {
      const Circle_arc &arc = arcs_[local];
      const auto &[start, end] = arc_ends_[local];
      for (std::size_t plane = 0; plane < normals.size(); ++plane) {
        for (const auto &[solution, angle] :
             arc.plane_crossings(center(patch), normals[plane])) {
          Key point = key(2, static_cast<std::int64_t>(local), patch,
                          static_cast<std::int64_t>(plane), solution);
          if (start[0] == 0) {
            if (angle <= kEndpointTolerance) {
              point = start;
            } else if (angle >= arc.sweep - kEndpointTolerance) {
              point = end;
            }
          }
          crossings_[local].push_back(
              {angle, point, patch, static_cast<int>(plane)});
        }
      }
    }
  }

  // Three spheres meeting pairwise in full circles give each of their patches
  // the same cut, the plane through the three centres, so two patches cross
  // their shared circle at one point.
  void merge_crossings() {
    for (std::size_t local = 0; local < arcs_.size(); ++local) {
      const bool full_circle = arc_ends_[local].first[0] == 1;
      auto &crossings = crossings_[local];
      for (std::size_t i = 0; i < crossings.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
          if (crossings[i].patch == crossings[j].patch) {
            continue;
          }
          double gap = std::abs(crossings[i].angle - crossings[j].angle);
          if (full_circle) {
            gap = std::min(gap, kTwoPi - gap);
          }
          if (gap <= kEndpointTolerance) {
            const Key shared = std::min(crossings[i].point, crossings[j].point);
            crossings[i].point = shared;
            crossings[j].point = shared;
          }
        }
      }
    }
  }

  Side attach(int patch, const Vector_3d &middle, Boundary_piece piece) {
    if (!is_split(patch)) {
      return {patch, -1, 0};
    }
    Split_patch &split = cut(patch);
    const int leaf =
        split.plan->nodes[split.plan->walk(middle - center(patch))].leaf;
    if (static_cast<int>(split.leaves.size()) <= leaf) {
      split.leaves.resize(leaf + 1);
    }
    split.leaves[leaf].push_back(std::move(piece));
    return {patch, leaf, split.leaves[leaf].size() - 1};
  }

  void divide_arcs() {
    for (std::size_t local = 0; local < arcs_.size(); ++local) {
      const Circle_arc &arc = arcs_[local];
      const auto [first, second] = arc_patch_[local];
      const auto &[start, end] = arc_ends_[local];
      // Only crossings where their plane cuts the patch end a cut.
      std::map<Key, double> breaks;
      for (const Crossing &crossing : crossings_[local]) {
        const Cut_plan &plan = *cut(crossing.patch).plan;
        const Vector_3d offset = arc.point(crossing.angle) - center(crossing.patch);
        if (plan.nodes[plan.walk(offset, crossing.plane)].leaf < 0) {
          breaks.emplace(crossing.point, crossing.angle);
        }
      }
      const bool has_vertices = start[0] == 0;
      if (has_vertices) {
        breaks[start] = 0.0;
        breaks[end] = arc.sweep;
      }
      std::vector<std::pair<Key, double>> ordered(breaks.begin(), breaks.end());
      std::stable_sort(ordered.begin(), ordered.end(),
                       [](const auto &a, const auto &b) { return a.second < b.second; });
      std::vector<std::pair<std::pair<Key, double>, std::pair<Key, double>>> spans;
      if (has_vertices) {
        for (std::size_t k = 0; k + 1 < ordered.size(); ++k) {
          spans.emplace_back(ordered[k], ordered[k + 1]);
        }
      } else if (!ordered.empty()) {
        for (std::size_t k = 0; k < ordered.size(); ++k) {
          auto following = ordered[(k + 1) % ordered.size()];
          if (k + 1 == ordered.size()) {
            following.second += kTwoPi;
          }
          spans.emplace_back(ordered[k], following);
        }
      } else {
        spans.push_back({{start, 0.0}, {end, kTwoPi}});
      }

      const double first_level =
          -dot(arc.center - center(first), arc.axis) / radius(first);
      const double second_level =
          dot(arc.center - center(second), arc.axis) / radius(second);
      for (const auto &[from, to] : spans) {
        const Circle_arc piece = arc.piece(from.second, to.second);
        const Circle_arc reverse = piece.reversed();
        const Vector_3d middle = arc.point(0.5 * (from.second + to.second));
        const Side first_side =
            attach(first, middle, {reverse, to.first, from.first, first_level});
        const Side second_side =
            attach(second, middle, {piece, from.first, to.first, second_level});
        contributions_.push_back({first_side, second_side,
                                  arc.radius * piece.sweep,
                                  reverse.moment(center(first)),
                                  piece.moment(center(second)), from.first,
                                  to.first, arc.point(from.second),
                                  arc.point(to.second), piece.sweep, false});
      }
    }
  }

  // Boundary pieces and edges along each cut circle inside the patch.
  void add_cuts(int patch) {
    Split_patch &split = cut(patch);
    const Cut_plan &plan = *split.plan;
    const auto &normals = plan.normals;
    const Vector_3d &c = center(patch);
    const double r = radius(patch);

    // Points where two cut circles meet; coincident ones share a key.
    std::vector<std::pair<Vector_3d, Key>> junctions;
    for (std::size_t a = 0; a < normals.size(); ++a) {
      for (std::size_t b = a + 1; b < normals.size(); ++b) {
        const Vector_3d direction = cross(normals[a], normals[b]);
        const double length = norm(direction);
        if (length < 1e-9) {
          continue;
        }
        for (const int sign : {1, -1}) {
          const Vector_3d offset = (r * sign / length) * direction;
          Key point = key(3, patch, static_cast<std::int64_t>(a),
                          static_cast<std::int64_t>(b), sign);
          for (const auto &[at, known] : junctions) {
            if (norm(at - offset) < 1e-9 * r) {
              point = known;
              break;
            }
          }
          junctions.emplace_back(offset, point);
        }
      }
    }

    for (std::size_t plane = 0; plane < normals.size(); ++plane) {
      const Vector_3d &normal = normals[plane];
      const Circle_arc circle(c, r, normal, perpendicular(normal), kTwoPi);
      const auto angle_of = [&](const Vector_3d &point) {
        const Vector_3d offset = point - c;
        return wrap(std::atan2(dot(offset, circle.v), dot(offset, circle.u)));
      };

      struct Break {
        double angle;
        Key point;
        int events = 0;
        int entering = 0;
      };
      std::map<Key, Break> by_point;
      for (const auto &[local, side] : split.halfedges) {
        const Circle_arc &arc = arcs_[local];
        const Vector_3d axis = side == 1 ? arc.axis : -1.0 * arc.axis;
        for (const Crossing &crossing : crossings_[local]) {
          if (crossing.patch != patch || crossing.plane != static_cast<int>(plane)) {
            continue;
          }
          const Vector_3d at = arc.point(crossing.angle);
          auto found = by_point.find(crossing.point);
          if (found == by_point.end()) {
            found = by_point.emplace(crossing.point, Break{angle_of(at), crossing.point}).first;
          }
          found->second.events += 1;
          found->second.entering += dot(cross(normal, at - c), axis) > 0.0;
        }
      }
      const bool has_events = !by_point.empty();
      for (const auto &[offset, point] : junctions) {
        if (std::abs(dot(offset, normal)) < 1e-9 * r && !by_point.count(point)) {
          by_point.emplace(point, Break{angle_of(c + offset), point});
        }
      }
      std::vector<Break> breaks;
      for (const auto &[point, entry] : by_point) {
        breaks.push_back(entry);
      }
      std::stable_sort(breaks.begin(), breaks.end(),
                       [](const Break &a, const Break &b) { return a.angle < b.angle; });

      bool state;
      if (has_events) {
        state = false;
        for (const Break &entry : breaks) {
          if (entry.events) {
            state = entry.entering == entry.events;
          }
        }
      } else {
        // Without crossings the cut circle lies in the patch when borders lie
        // on both of its sides, or when the patch exceeds a hemisphere.
        bool positive = false;
        bool negative = false;
        for (const Vector_3d &offset : split.border_points) {
          (dot(offset, normal) > 0.0 ? positive : negative) = true;
        }
        state = (positive && negative) || graph_.area[patch] > kTwoPi * r * r;
      }

      struct Span {
        Key from;
        double start;
        Key to;
        double stop;
        bool inside;
      };
      std::vector<Span> spans;
      if (breaks.empty()) {
        const Key loop = key(4, patch, static_cast<std::int64_t>(plane));
        spans.push_back({loop, 0.0, loop, kTwoPi, state});
      } else {
        for (std::size_t k = 0; k < breaks.size(); ++k) {
          const Break &entry = breaks[k];
          if (entry.events) {
            const bool entering = entry.entering == entry.events;
            const bool leaving = entry.entering == 0;
            if ((entering || leaving) && state == entering) {
              throw std::runtime_error("a cut crosses the patch boundary inconsistently");
            }
            state = entering;
          }
          const Break &following = breaks[(k + 1) % breaks.size()];
          const double stop =
              following.angle + (k + 1 == breaks.size() ? kTwoPi : 0.0);
          spans.push_back({entry.point, entry.angle, following.point, stop, state});
        }
      }

      for (const Span &span : spans) {
        if (!span.inside || !(span.stop > span.start)) {
          continue;
        }
        const Vector_3d middle = r * circle.direction(0.5 * (span.start + span.stop));
        const int instance = plan.walk(middle, static_cast<int>(plane));
        if (plan.nodes[instance].leaf >= 0) {
          continue;
        }
        const int plus = plan.nodes[plan.walk(middle, -1, plan.nodes[instance].plus)].leaf;
        const int minus = plan.nodes[plan.walk(middle, -1, plan.nodes[instance].minus)].leaf;
        const Circle_arc piece = circle.piece(span.start, span.stop);
        const Circle_arc reverse = piece.reversed();
        const int needed = std::max(plus, minus) + 1;
        if (static_cast<int>(split.leaves.size()) < needed) {
          split.leaves.resize(needed);
        }
        split.leaves[plus].push_back({piece, span.from, span.to, 0.0});
        split.leaves[minus].push_back({reverse, span.to, span.from, 0.0});
        contributions_.push_back({{patch, plus, split.leaves[plus].size() - 1},
                                  {patch, minus, split.leaves[minus].size() - 1},
                                  r * piece.sweep, piece.moment(c), reverse.moment(c),
                                  span.from, span.to, piece.point(0.0),
                                  piece.point(piece.sweep), piece.sweep, true});
      }
    }
  }

  Patch_graph assemble() {
    struct Piece {
      int leaf;
      int component;
      double area;
      Vector_3d moment;
      std::int64_t cycles;
    };
    // component[split index][leaf][boundary position]
    std::vector<std::vector<std::vector<int>>> component(patches_.size());
    std::vector<std::vector<Piece>> pieces(patches_.size());
    for (std::size_t s = 0; s < patches_.size(); ++s) {
      const int patch = split_patches_[s];
      const Vector_3d &c = center(patch);
      const double r = radius(patch);
      const auto &leaves = patches_[s].leaves;
      component[s].resize(leaves.size());
      double total = 0.0;
      for (std::size_t leaf = 0; leaf < leaves.size(); ++leaf) {
        const auto &boundary = leaves[leaf];
        if (boundary.empty()) {
          continue;
        }
        const auto cycles = boundary_cycles(boundary);
        auto &labels = component[s][leaf];
        labels.assign(boundary.size(), 0);
        std::vector<std::vector<std::vector<std::size_t>>> groups;
        // Gauss-Bonnet assuming one component falls short by 4 pi per extra
        // one; a disconnected piece is split when each component has one
        // boundary cycle.
        const double area = gauss_bonnet(boundary, cycles, c);
        if (area > 0.0) {
          groups.push_back(cycles);
        } else {
          const auto extra = static_cast<std::size_t>(std::ceil(-area / (4.0 * kPi)));
          if (extra + 1 != cycles.size()) {
            throw std::runtime_error(
                "a disconnected piece has components with several boundary cycles");
          }
          for (std::size_t k = 0; k < cycles.size(); ++k) {
            groups.push_back({cycles[k]});
            for (const std::size_t i : cycles[k]) {
              labels[i] = static_cast<int>(k);
            }
          }
        }
        for (std::size_t k = 0; k < groups.size(); ++k) {
          std::vector<Boundary_piece> own;
          Vector_3d moment;
          std::vector<std::vector<std::size_t>> local_cycles;
          for (const auto &cycle : groups[k]) {
            std::vector<std::size_t> local;
            for (const std::size_t i : cycle) {
              local.push_back(own.size());
              own.push_back(boundary[i]);
              moment = moment + boundary[i].arc.moment(c);
            }
            local_cycles.push_back(std::move(local));
          }
          const double piece_area = r * r * gauss_bonnet(own, local_cycles, c);
          if (!(piece_area > 0.0)) {
            throw std::runtime_error("a piece of a split patch has no area");
          }
          total += piece_area;
          pieces[s].push_back({static_cast<int>(leaf), static_cast<int>(k),
                               piece_area, 0.5 * moment,
                               static_cast<std::int64_t>(groups[k].size())});
        }
      }
      if (std::abs(total - graph_.area[patch]) > 1e-7 * graph_.area[patch] + 1e-9) {
        throw std::runtime_error("the pieces of a split patch do not cover its area");
      }
    }

    Patch_graph output;
    std::vector<std::int64_t> new_index(graph_.area.size(), -1);
    std::vector<std::map<std::pair<int, int>, int>> piece_index(patches_.size());
    for (std::size_t p = 0; p < graph_.area.size(); ++p) {
      if (!is_split(static_cast<int>(p))) {
        new_index[p] = static_cast<std::int64_t>(output.area.size());
        output.area.push_back(graph_.area[p]);
        output.sphere_center.push_back(graph_.sphere_center[p]);
        output.radius.push_back(graph_.radius[p]);
        output.atom_index.push_back(graph_.atom_index[p]);
        output.cycle_count.push_back(graph_.cycle_count[p]);
        output.normal_moment.push_back(graph_.normal_moment[p]);
        output.parent.push_back(static_cast<std::int64_t>(p));
        continue;
      }
      const int s = split_index_[p];
      auto ordered = pieces[s];
      std::sort(ordered.begin(), ordered.end(), [](const Piece &a, const Piece &b) {
        return std::tie(a.leaf, a.component) < std::tie(b.leaf, b.component);
      });
      for (const Piece &piece : ordered) {
        piece_index[s][{piece.leaf, piece.component}] =
            static_cast<int>(output.area.size());
        output.area.push_back(piece.area);
        output.sphere_center.push_back(graph_.sphere_center[p]);
        output.radius.push_back(graph_.radius[p]);
        output.atom_index.push_back(graph_.atom_index[p]);
        output.cycle_count.push_back(piece.cycles);
        output.normal_moment.push_back(piece.moment);
        output.parent.push_back(static_cast<std::int64_t>(p));
      }
    }

    // Boundary points of the split graph, one per distinct key; loops of full
    // circles and of unbroken cut circles have none.
    std::map<Key, std::int64_t> point_of_key;
    const auto point = [&](const Key &at, const Vector_3d &position) {
      if (at[0] == 1 || at[0] == 4) {
        return std::int64_t{-1};
      }
      const auto [found, inserted] = point_of_key.emplace(
          at, static_cast<std::int64_t>(output.boundary_points.size()));
      if (inserted) {
        output.boundary_points.push_back(position);
      }
      return found->second;
    };

    for (std::size_t i = 0; i < graph_.arcs.size(); ++i) {
      const Patch_arc &arc = graph_.arcs[i];
      if (!is_split(arc.source) && !is_split(arc.target)) {
        output.arcs.push_back({static_cast<int>(new_index[arc.source]),
                               static_cast<int>(new_index[arc.target]),
                               arc.length, arc.source_vector_area,
                               arc.target_vector_area});
        const Boundary_arc &boundary = graph_.boundary_arcs[i];
        const auto end = [&](std::int64_t index) {
          return index < 0 ? std::int64_t{-1}
                           : point(key(0, index), graph_.boundary_points[index]);
        };
        output.boundary_arcs.push_back(
            {static_cast<int>(new_index[boundary.first]),
             static_cast<int>(new_index[boundary.second]), end(boundary.source),
             end(boundary.target), boundary.sweep});
      }
    }
    const auto resolve = [&](const Side &side) {
      if (side.leaf < 0) {
        return static_cast<int>(new_index[side.patch]);
      }
      const int s = split_index_[side.patch];
      return piece_index[s].at({side.leaf, component[s][side.leaf][side.position]});
    };
    for (const Contribution &contribution : contributions_) {
      const int first = resolve(contribution.first);
      const int second = resolve(contribution.second);
      output.boundary_arcs.push_back(
          {first, second, point(contribution.from, contribution.from_point),
           point(contribution.to, contribution.to_point), contribution.sweep,
           contribution.cut});
      if (first < second) {
        output.arcs.push_back({first, second, contribution.length,
                               contribution.first_vector_area,
                               contribution.second_vector_area});
      } else {
        output.arcs.push_back({second, first, contribution.length,
                               contribution.second_vector_area,
                               contribution.first_vector_area});
      }
    }
    return output;
  }

  const Patch_graph &graph_;
  std::vector<int> split_index_;
  std::vector<int> split_patches_;
  std::vector<Split_patch> patches_;
  std::vector<Circle_arc> arcs_;
  std::vector<std::pair<int, int>> arc_patch_;
  std::vector<std::pair<Key, Key>> arc_ends_;
  std::vector<std::vector<Crossing>> crossings_;
  std::vector<Contribution> contributions_;
};

} // namespace splitting

py::dict patch_graph_to_dict(const Patch_graph &graph) {
  const std::size_t patch_count = graph.area.size();
  py::array_t<double> patch_areas(patch_count);
  py::array_t<double> patch_centers(
      std::vector<py::ssize_t>{static_cast<py::ssize_t>(patch_count), 3});
  py::array_t<double> patch_sphere_centers(
      std::vector<py::ssize_t>{static_cast<py::ssize_t>(patch_count), 3});
  py::array_t<double> patch_area_centroids(
      std::vector<py::ssize_t>{static_cast<py::ssize_t>(patch_count), 3});
  py::array_t<double> patch_normals(
      std::vector<py::ssize_t>{static_cast<py::ssize_t>(patch_count), 3});
  py::array_t<bool> patch_normal_validity(patch_count);
  py::array_t<double> patch_radii(patch_count);
  py::array_t<std::int64_t> patch_atom_indices(patch_count);
  py::array_t<std::int64_t> patch_cycle_counts(patch_count);
  auto area_out = patch_areas.mutable_unchecked<1>();
  auto center_out = patch_centers.mutable_unchecked<2>();
  auto sphere_center_out = patch_sphere_centers.mutable_unchecked<2>();
  auto area_centroid_out = patch_area_centroids.mutable_unchecked<2>();
  auto normal_out = patch_normals.mutable_unchecked<2>();
  auto normal_valid_out = patch_normal_validity.mutable_unchecked<1>();
  auto radius_out = patch_radii.mutable_unchecked<1>();
  auto atom_out = patch_atom_indices.mutable_unchecked<1>();
  auto cycle_out = patch_cycle_counts.mutable_unchecked<1>();

  for (std::size_t i = 0; i < patch_count; ++i) {
    const Vector_3d &sphere_center = graph.sphere_center[i];
    const Vector_3d &normal_moment = graph.normal_moment[i];
    const double moment_norm = norm(normal_moment);
    const bool normal_valid = moment_norm > 1e-12 * graph.area[i];
    const Vector_3d normal =
        normal_valid ? (1.0 / moment_norm) * normal_moment : Vector_3d{};
    const Vector_3d area_centroid =
        sphere_center + (graph.radius[i] / graph.area[i]) * normal_moment;
    const Vector_3d patch_center =
        normal_valid ? sphere_center + graph.radius[i] * normal
                     : sphere_center;

    area_out(i) = graph.area[i];
    radius_out(i) = graph.radius[i];
    atom_out(i) = graph.atom_index[i];
    cycle_out(i) = graph.cycle_count[i];
    sphere_center_out(i, 0) = sphere_center.x;
    sphere_center_out(i, 1) = sphere_center.y;
    sphere_center_out(i, 2) = sphere_center.z;
    center_out(i, 0) = patch_center.x;
    center_out(i, 1) = patch_center.y;
    center_out(i, 2) = patch_center.z;
    area_centroid_out(i, 0) = area_centroid.x;
    area_centroid_out(i, 1) = area_centroid.y;
    area_centroid_out(i, 2) = area_centroid.z;
    normal_out(i, 0) = normal.x;
    normal_out(i, 1) = normal.y;
    normal_out(i, 2) = normal.z;
    normal_valid_out(i) = normal_valid;
  }

  std::vector<std::size_t> order(graph.arcs.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t lhs, std::size_t rhs) {
                     return std::tie(graph.arcs[lhs].source,
                                     graph.arcs[lhs].target) <
                            std::tie(graph.arcs[rhs].source,
                                     graph.arcs[rhs].target);
                   });
  std::vector<std::pair<int, int>> endpoints;
  std::vector<Edge_geometry> edges;
  for (const std::size_t index : order) {
    const Patch_arc &arc = graph.arcs[index];
    if (endpoints.empty() ||
        endpoints.back() != std::make_pair(arc.source, arc.target)) {
      endpoints.emplace_back(arc.source, arc.target);
      edges.emplace_back();
    }
    Edge_geometry &edge = edges.back();
    edge.shared_arc_length += arc.length;
    edge.arc_count += 1;
    edge.source_integrated_conormal =
        edge.source_integrated_conormal +
        (-1.0 / graph.radius[arc.source]) * arc.source_vector_area;
    edge.target_integrated_conormal =
        edge.target_integrated_conormal +
        (-1.0 / graph.radius[arc.target]) * arc.target_vector_area;
  }

  const std::size_t edge_count = edges.size();
  py::array_t<std::int64_t> edge_indices(
      std::vector<py::ssize_t>{2, static_cast<py::ssize_t>(edge_count)});
  py::array_t<double> shared_arc_lengths(edge_count);
  py::array_t<double> integrated_conormals(std::vector<py::ssize_t>{
      2, static_cast<py::ssize_t>(edge_count), 3});
  py::array_t<std::int64_t> arc_counts(edge_count);
  auto edge_out = edge_indices.mutable_unchecked<2>();
  auto length_out = shared_arc_lengths.mutable_unchecked<1>();
  auto conormal_out = integrated_conormals.mutable_unchecked<3>();
  auto count_out = arc_counts.mutable_unchecked<1>();

  for (std::size_t edge_id = 0; edge_id < edge_count; ++edge_id) {
    const Edge_geometry &geometry = edges[edge_id];
    edge_out(0, edge_id) = endpoints[edge_id].first;
    edge_out(1, edge_id) = endpoints[edge_id].second;
    length_out(edge_id) = geometry.shared_arc_length;
    conormal_out(0, edge_id, 0) = geometry.source_integrated_conormal.x;
    conormal_out(0, edge_id, 1) = geometry.source_integrated_conormal.y;
    conormal_out(0, edge_id, 2) = geometry.source_integrated_conormal.z;
    conormal_out(1, edge_id, 0) = geometry.target_integrated_conormal.x;
    conormal_out(1, edge_id, 1) = geometry.target_integrated_conormal.y;
    conormal_out(1, edge_id, 2) = geometry.target_integrated_conormal.z;
    count_out(edge_id) = geometry.arc_count;
  }

  py::dict output;
  output["patch_area"] = std::move(patch_areas);
  output["patch_center"] = std::move(patch_centers);
  output["patch_sphere_center"] = std::move(patch_sphere_centers);
  output["patch_area_centroid"] = std::move(patch_area_centroids);
  output["patch_normal"] = std::move(patch_normals);
  output["patch_normal_valid"] = std::move(patch_normal_validity);
  output["patch_radius"] = std::move(patch_radii);
  output["patch_atom_index"] = std::move(patch_atom_indices);
  output["patch_cycle_count"] = std::move(patch_cycle_counts);
  output["edge_index"] = std::move(edge_indices);
  output["shared_arc_length"] = std::move(shared_arc_lengths);
  output["integrated_conormal"] = std::move(integrated_conormals);
  output["arc_count"] = std::move(arc_counts);
  if (!graph.parent.empty()) {
    py::array_t<std::int64_t> parents(patch_count);
    auto parent_out = parents.mutable_unchecked<1>();
    for (std::size_t i = 0; i < patch_count; ++i) {
      parent_out(i) = graph.parent[i];
    }
    output["patch_parent"] = std::move(parents);
  }

  // The cell complex: every arc on its own, and the corners where arcs end,
  // numbered over the corners some arc uses. The exact path keeps no boundary
  // arcs, so it has none.
  if (graph.boundary_arcs.size() == graph.arcs.size()) {
    const std::size_t arc_total = graph.arcs.size();
    std::vector<std::int64_t> corner_of_point(graph.boundary_points.size(), -1);
    std::vector<std::size_t> corner_points;
    const auto corner = [&](std::int64_t point) {
      if (point < 0) {
        return std::int64_t{-1};
      }
      std::int64_t &id = corner_of_point[static_cast<std::size_t>(point)];
      if (id < 0) {
        id = static_cast<std::int64_t>(corner_points.size());
        corner_points.push_back(static_cast<std::size_t>(point));
      }
      return id;
    };
    py::array_t<std::int64_t> arc_patch(
        std::vector<py::ssize_t>{2, static_cast<py::ssize_t>(arc_total)});
    py::array_t<std::int64_t> arc_corner(
        std::vector<py::ssize_t>{2, static_cast<py::ssize_t>(arc_total)});
    py::array_t<double> arc_length(arc_total);
    py::array_t<double> arc_sweep(arc_total);
    py::array_t<bool> arc_is_cut(arc_total);
    auto arc_patch_out = arc_patch.mutable_unchecked<2>();
    auto arc_corner_out = arc_corner.mutable_unchecked<2>();
    auto arc_length_out = arc_length.mutable_unchecked<1>();
    auto arc_sweep_out = arc_sweep.mutable_unchecked<1>();
    auto arc_cut_out = arc_is_cut.mutable_unchecked<1>();
    for (std::size_t i = 0; i < arc_total; ++i) {
      const Boundary_arc &arc = graph.boundary_arcs[i];
      arc_patch_out(0, i) = arc.first;
      arc_patch_out(1, i) = arc.second;
      arc_corner_out(0, i) = corner(arc.source);
      arc_corner_out(1, i) = corner(arc.target);
      arc_length_out(i) = graph.arcs[i].length;
      arc_sweep_out(i) = arc.sweep;
      arc_cut_out(i) = arc.cut;
    }
    py::array_t<double> corner_positions(std::vector<py::ssize_t>{
        static_cast<py::ssize_t>(corner_points.size()), 3});
    auto corner_out = corner_positions.mutable_unchecked<2>();
    for (std::size_t c = 0; c < corner_points.size(); ++c) {
      const Vector_3d &at = graph.boundary_points[corner_points[c]];
      corner_out(c, 0) = at.x;
      corner_out(c, 1) = at.y;
      corner_out(c, 2) = at.z;
    }
    output["arc_patch"] = std::move(arc_patch);
    output["arc_corner"] = std::move(arc_corner);
    output["arc_length"] = std::move(arc_length);
    output["arc_sweep"] = std::move(arc_sweep);
    output["arc_is_cut"] = std::move(arc_is_cut);
    output["corner_point"] = std::move(corner_positions);
  }
  return output;
}

py::dict compute_patch_graph_from_atoms(
    const py::array_t<float, py::array::c_style | py::array::forcecast>
        &positions,
    const py::array_t<float, py::array::c_style | py::array::forcecast>
        &radii,
    double alpha, double probe_radius, bool exact, bool split_borders) {
  if (exact && split_borders) {
    throw std::invalid_argument(
        "split_borders needs the direct construction; set exact=False");
  }
  const auto position = positions.unchecked<2>();
  const auto radius = radii.unchecked<1>();
  if (position.ndim() != 2 || position.shape(1) != 3) {
    throw std::invalid_argument("positions must have shape (N, 3)");
  }
  if (radius.ndim() != 1 || radius.shape(0) != position.shape(0)) {
    throw std::invalid_argument("radii must have shape (N,)");
  }
  if (!std::isfinite(alpha) || !std::isfinite(probe_radius)) {
    throw std::invalid_argument("alpha and probe_radius must be finite");
  }

  const std::size_t atom_count = static_cast<std::size_t>(position.shape(0));
  std::vector<Weighted_point> weighted_points;
  Atom_lookup atom_index;
  weighted_points.reserve(atom_count);

  for (std::size_t i = 0; i < atom_count; ++i) {
    const double x = static_cast<double>(position(i, 0));
    const double y = static_cast<double>(position(i, 1));
    const double z = static_cast<double>(position(i, 2));
    const double inflated_radius =
        static_cast<double>(radius(i)) + probe_radius;
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
        !std::isfinite(inflated_radius) || inflated_radius <= 0.0) {
      throw std::invalid_argument(
          "positions must be finite and radii + probe_radius must be positive");
    }
    weighted_points.emplace_back(Point_3(x, y, z),
                                 inflated_radius * inflated_radius);
    atom_index.add(weighted_points.back(), static_cast<std::int64_t>(i));
  }

  if (atom_count == 0) {
    return patch_graph_to_dict(Patch_graph{});
  }

  Triangulation triangulation(weighted_points.begin(), weighted_points.end());
  Alpha_complex alpha_complex(triangulation, alpha);
  if (!exact) {
    const auto graph =
        Direct_patch_graph_builder(alpha_complex, alpha).build(atom_index);
    if (graph) {
      return patch_graph_to_dict(split_borders ? splitting::Splitter(*graph).run()
                                               : *graph);
    }
  }
  if (split_borders) {
    throw std::runtime_error(
        "the atoms contain tangent spheres, which only the exact construction "
        "handles, and it does not split borders");
  }
  return patch_graph_to_dict(
      exact_patch_graph(alpha_complex, alpha, atom_index));
}

} // namespace

PYBIND11_MODULE(cgal_patch_graph, module) {
  module.doc() =
      "Spherical-patch graph extraction from an SBL union-of-balls boundary.";
  module.def(
      "compute_patch_graph_from_atoms", &compute_patch_graph_from_atoms,
      py::arg("positions"), py::arg("radii"), py::arg("alpha"),
      py::arg("probe_radius") = 1.4, py::arg("exact") = false,
      py::arg("split_borders") = false,
      R"doc(
Construct the exposed spherical-patch graph of a union of inflated balls.

The returned graph uses one node per connected exterior SBL boundary face.
`edge_index` contains each undirected adjacent patch pair once. Multiple
boundary arcs between a pair are summed in `shared_arc_length`, and their
number is returned in `arc_count`.

By default the graph is built directly from the alpha complex in double
precision, with exact predicates for uncertain signs. `exact=True` builds the
SBL boundary with the exact spherical kernel and measures arcs and areas from
its exact points; it is also used when the complex contains tangent spheres.

Returns a dict containing:
  patch_area:        float64 [N]
  patch_center:      float64 [N, 3] representative points on the spheres
  patch_sphere_center: float64 [N, 3] supporting-sphere centers
  patch_area_centroid: float64 [N, 3] Euclidean surface-area centroids
  patch_normal:      float64 [N, 3] normalized area-normal moments
  patch_normal_valid: bool [N]
  patch_radius:      float64 [N]
  patch_atom_index:  int64 [N]
  patch_cycle_count: int64 [N] boundary cycles of each patch (0 for a sphere)
  edge_index:        int64 [2, E], one entry per undirected pair
  shared_arc_length: float64 [E]
  integrated_conormal: float64 [2, E, 3], outward for each endpoint
  arc_count:         int64 [E]

`split_borders=True` (direct construction only) cuts every patch with two or
more boundary cycles into pieces, each with its own area, normal and edges, and
adds the index of each node's patch in the unsplit graph:
  patch_parent:      int64 [N]

The direct construction also returns the cell complex of the boundary: every
arc on its own (A of them, with the cut arcs of split patches) and the corners
where arcs end (C of them, where three or more patches meet):
  arc_patch:         int64 [2, A] the two patches each arc separates
  arc_corner:        int64 [2, A] its end corners, -1 for a closed circle
  arc_length:        float64 [A]
  arc_sweep:         float64 [A] angle swept on its circle
  arc_is_cut:        bool [A] true for an arc of a cutting plane
  corner_point:      float64 [C, 3]
)doc");
}
