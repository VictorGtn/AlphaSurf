// Algorithm 2 (tufted alpha-complex surface) extended with the 1-dimensional
// stratum: SINGULAR edges of the alpha complex, i.e. edges that belong to the
// complex but are a face of no triangle of it.
//
// Those edges carry the thin necks that the 2-skeleton alone cannot represent,
// so dropping them splits a dumbbell-shaped molecule into two components. They
// are returned alongside the mesh, in the same (tufted) vertex index space, so
// a caller can assemble a mixed-dimensional Laplacian: cotangent weights on
// triangle-supported edges, 1/length on these.
//
// This file duplicates the algo2 pipeline on purpose. cgal_alpha_bindings_algo2.cpp
// stays byte-identical so the production surface path is unaffected.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Fixed_alpha_shape_3.h>
#include <CGAL/Fixed_alpha_shape_cell_base_3.h>
#include <CGAL/Fixed_alpha_shape_vertex_base_3.h>
#include <CGAL/Regular_triangulation_3.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

typedef CGAL::Exact_predicates_inexact_constructions_kernel K;
typedef CGAL::Regular_triangulation_vertex_base_3<K> Vbb;
typedef CGAL::Fixed_alpha_shape_vertex_base_3<K, Vbb> Vb;
typedef CGAL::Regular_triangulation_cell_base_3<K> Rcb;
typedef CGAL::Fixed_alpha_shape_cell_base_3<K, Rcb> Cb;
typedef CGAL::Triangulation_data_structure_3<Vb, Cb> Tds;
typedef CGAL::Regular_triangulation_3<K, Tds> Triangulation;
typedef CGAL::Fixed_alpha_shape_3<Triangulation> Fixed_alpha_shape;

typedef Triangulation::Weighted_point Weighted_point;
typedef Triangulation::Bare_point Point_3;
typedef Fixed_alpha_shape::Vertex_handle Vertex_handle;
typedef Fixed_alpha_shape::Cell_handle Cell_handle;
typedef Fixed_alpha_shape::Facet Facet;
typedef Fixed_alpha_shape::Edge Edge;
typedef Fixed_alpha_shape::Cell_circulator Cell_circulator;

struct PtrHash {
  template <typename T> size_t operator()(T const &p) const {
    return std::hash<void *>{}(p.operator->());
  }
};

struct PtrTripleHash {
  size_t operator()(
      const std::tuple<Vertex_handle, Vertex_handle, Vertex_handle> &t) const {
    size_t h1 = std::hash<void *>{}(std::get<0>(t).operator->());
    size_t h2 =
        std::hash<void *>{}(std::get<1>(t).operator->()) * 2654435761ULL;
    size_t h3 = std::hash<void *>{}(std::get<2>(t).operator->()) * 40503ULL;
    return h1 ^ h2 ^ h3;
  }
};

typedef std::tuple<Vertex_handle, Vertex_handle, Vertex_handle> TriKeyVH;

static TriKeyVH make_tri_key(Vertex_handle a, Vertex_handle b,
                             Vertex_handle c) {
  std::array<Vertex_handle, 3> arr = {a, b, c};
  std::sort(arr.begin(), arr.end());
  return {arr[0], arr[1], arr[2]};
}

struct UFInt {
  std::vector<int> p;
  std::vector<uint8_t> r;

  int make_set() {
    int i = static_cast<int>(p.size());
    p.push_back(i);
    r.push_back(0);
    return i;
  }

  int find(int x) {
    while (p[x] != x) {
      p[x] = p[p[x]];
      x = p[x];
    }
    return x;
  }

  void unite(int a, int b) {
    a = find(a);
    b = find(b);
    if (a == b)
      return;
    if (r[a] < r[b])
      std::swap(a, b);
    p[b] = a;
    if (r[a] == r[b])
      r[a]++;
  }
};

py::dict compute_alpha_complex_algo2_wire_from_atoms(
    py::array_t<float> positions, py::array_t<float> radii, float alpha,
    float probe_radius = 1.4f) {
  auto pos = positions.unchecked<2>();
  auto rad = radii.unchecked<1>();
  if (pos.shape(1) != 3)
    throw std::invalid_argument("positions must have shape (N, 3)");
  size_t n_atoms = pos.shape(0);
  if (rad.shape(0) != n_atoms)
    throw std::invalid_argument("radii must have shape (N,)");

  try {
    std::vector<Weighted_point> wpoints;
    wpoints.reserve(n_atoms);
    for (size_t i = 0; i < n_atoms; ++i) {
      const double r =
          static_cast<double>(rad(i)) + static_cast<double>(probe_radius);
      wpoints.emplace_back(Point_3(pos(i, 0), pos(i, 1), pos(i, 2)), r * r);
    }

    Triangulation T(wpoints.begin(), wpoints.end());
    Fixed_alpha_shape A(T, alpha);

    // ------------------------------------------------------------------------
    // Global exterior-from-infinity mask on EXTERIOR cells
    // ------------------------------------------------------------------------
    std::unordered_map<Cell_handle, Cell_handle, PtrHash> uf_ext;
    std::vector<Cell_handle> exterior_cells;
    exterior_cells.reserve(1024);

    auto uf_ext_find = [&](Cell_handle x) {
      while (uf_ext[x] != x) {
        uf_ext[x] = uf_ext[uf_ext[x]];
        x = uf_ext[x];
      }
      return x;
    };
    auto uf_ext_union = [&](Cell_handle a, Cell_handle b) {
      a = uf_ext_find(a);
      b = uf_ext_find(b);
      if (a != b)
        uf_ext[a] = b;
    };

    Cell_handle inf_seed = nullptr;
    bool has_inf = false;
    for (auto cit = A.all_cells_begin(); cit != A.all_cells_end(); ++cit) {
      if (A.classify(cit) == Fixed_alpha_shape::EXTERIOR) {
        uf_ext[cit] = cit;
        exterior_cells.push_back(cit);
        if (!has_inf && A.is_infinite(cit)) {
          inf_seed = cit;
          has_inf = true;
        }
      }
    }

    if (has_inf) {
      for (Cell_handle c : exterior_cells) {
        if (A.is_infinite(c))
          uf_ext_union(inf_seed, c);
      }
    }

    for (auto fit = A.finite_facets_begin(); fit != A.finite_facets_end();
         ++fit) {
      if (A.classify(*fit) == Fixed_alpha_shape::EXTERIOR) {
        Cell_handle c1 = fit->first;
        Cell_handle c2 = c1->neighbor(fit->second);
        if (uf_ext.find(c1) != uf_ext.end() &&
            uf_ext.find(c2) != uf_ext.end()) {
          uf_ext_union(c1, c2);
        }
      }
    }

    std::unordered_set<Cell_handle, PtrHash> outside_cells;
    if (has_inf) {
      Cell_handle inf_root = uf_ext_find(inf_seed);
      for (Cell_handle c : exterior_cells) {
        if (uf_ext_find(c) == inf_root)
          outside_cells.insert(c);
      }
    }

    auto is_outside = [&](Cell_handle c) -> bool {
      return outside_cells.count(c) > 0;
    };

    auto is_boundary_facet = [&](const Facet &f) -> bool {
      Cell_handle c1 = f.first;
      Cell_handle c2 = c1->neighbor(f.second);
      const bool out1 = is_outside(c1);
      const bool out2 = is_outside(c2);

      if (out1 != out2)
        return true;

      if (out1 && out2 && A.classify(f) == Fixed_alpha_shape::SINGULAR)
        return true;

      return false;
    };

    // ------------------------------------------------------------------------
    // Step 0: collect boundary facets and base boundary vertices
    // ------------------------------------------------------------------------
    std::vector<Facet> boundary_facets;
    boundary_facets.reserve(4096);

    std::unordered_set<Vertex_handle, PtrHash> boundary_vertices;
    boundary_vertices.reserve(2048);

    std::unordered_set<TriKeyVH, PtrTripleHash> boundary_tri_keys;
    boundary_tri_keys.reserve(4096);

    for (auto fit = A.finite_facets_begin(); fit != A.finite_facets_end();
         ++fit) {
      if (!is_boundary_facet(*fit))
        continue;

      boundary_facets.push_back(*fit);

      Cell_handle c = fit->first;
      int opp = fit->second;
      std::array<Vertex_handle, 3> tv;
      int k = 0;
      for (int i = 0; i < 4; ++i)
        if (i != opp)
          tv[k++] = c->vertex(i);

      boundary_vertices.insert(tv[0]);
      boundary_vertices.insert(tv[1]);
      boundary_vertices.insert(tv[2]);
      boundary_tri_keys.insert(make_tri_key(tv[0], tv[1], tv[2]));
    }

    // ------------------------------------------------------------------------
    // Step 1-2: per-vertex local UF on incident outside cells, separated by
    // non-EXTERIOR shared facets
    // ------------------------------------------------------------------------
    std::unordered_set<Vertex_handle, PtrHash> multi_patch_vertices;
    multi_patch_vertices.reserve(512);

    std::unordered_map<Vertex_handle, std::vector<int>, PtrHash>
        comp_ids_per_vertex;
    comp_ids_per_vertex.reserve(512);

    std::unordered_map<Vertex_handle, UFInt, PtrHash> local_uf_map;
    local_uf_map.reserve(512);

    std::unordered_map<Vertex_handle,
                       std::unordered_map<Cell_handle, int, PtrHash>, PtrHash>
        outside_cell_to_local_id;
    outside_cell_to_local_id.reserve(512);

    struct IntPairHash {
      size_t operator()(const std::pair<Vertex_handle, int> &p) const {
        return std::hash<void *>{}(p.first.operator->()) ^
               (std::hash<int>{}(p.second) * 2654435761ULL);
      }
    };
    std::unordered_map<std::pair<Vertex_handle, int>, int, IntPairHash>
        clone_index_for_comp;

    std::vector<Vertex_handle> tilde_V;
    tilde_V.reserve(boundary_vertices.size() + 1024);

    std::unordered_map<Vertex_handle, int, PtrHash> base_v_to_idx;
    base_v_to_idx.reserve(boundary_vertices.size());

    for (Vertex_handle v : boundary_vertices) {
      std::vector<Cell_handle> inc_cells;
      A.incident_cells(v, std::back_inserter(inc_cells));

      std::vector<Cell_handle> ext_inc_cells;
      ext_inc_cells.reserve(inc_cells.size());
      for (Cell_handle c : inc_cells) {
        if (A.classify(c) == Fixed_alpha_shape::EXTERIOR && is_outside(c))
          ext_inc_cells.push_back(c);
      }

      if (ext_inc_cells.empty()) {
        base_v_to_idx[v] = static_cast<int>(tilde_V.size());
        tilde_V.push_back(v);
        continue;
      }

      UFInt ufl;
      std::unordered_map<Cell_handle, int, PtrHash> id_of_cell;
      id_of_cell.reserve(ext_inc_cells.size());

      for (Cell_handle c : ext_inc_cells) {
        int id = ufl.make_set();
        id_of_cell[c] = id;
      }

      for (Cell_handle c : ext_inc_cells) {
        for (int i = 0; i < 4; ++i) {
          if (c->vertex(i) == v)
            continue;

          Cell_handle n = c->neighbor(i);
          auto itn = id_of_cell.find(n);
          if (itn == id_of_cell.end())
            continue;

          Facet f(c, i);
          if (A.classify(f) == Fixed_alpha_shape::EXTERIOR) {
            ufl.unite(id_of_cell[c], itn->second);
          }
        }
      }

      std::unordered_set<int> roots;
      for (auto &kv : id_of_cell)
        roots.insert(ufl.find(kv.second));

      if (roots.size() <= 1) {
        base_v_to_idx[v] = static_cast<int>(tilde_V.size());
        tilde_V.push_back(v);
      } else {
        multi_patch_vertices.insert(v);
        local_uf_map[v] = std::move(ufl);

        std::vector<int> roots_vec(roots.begin(), roots.end());
        comp_ids_per_vertex[v] = roots_vec;
        outside_cell_to_local_id[v] = id_of_cell;

        for (int r : roots_vec) {
          int idx = static_cast<int>(tilde_V.size());
          tilde_V.push_back(v);
          clone_index_for_comp[{v, r}] = idx;
        }
      }
    }

    // ------------------------------------------------------------------------
    // Step 3: rebuild faces
    // ------------------------------------------------------------------------
    std::vector<std::array<int, 3>> tilde_F;
    std::vector<uint8_t> face_types;
    tilde_F.reserve(boundary_facets.size() * 2);
    face_types.reserve(boundary_facets.size() * 2);

    struct TriExact {
      int a, b, c;
      bool operator==(const TriExact &o) const {
        return a == o.a && b == o.b && c == o.c;
      }
    };
    struct TriExactHash {
      size_t operator()(const TriExact &t) const {
        size_t h1 = static_cast<size_t>(t.a);
        size_t h2 = static_cast<size_t>(t.b) * 2654435761ULL;
        size_t h3 = static_cast<size_t>(t.c) * 40503ULL;
        return h1 ^ h2 ^ h3;
      }
    };
    std::unordered_set<TriExact, TriExactHash> seen_tri_exact;
    seen_tri_exact.reserve(boundary_facets.size() * 2);

    auto add_tri = [&](int a, int b, int c, uint8_t t) {
      TriExact key{a, b, c};
      if (key.a > key.b) std::swap(key.a, key.b);
      if (key.b > key.c) std::swap(key.b, key.c);
      if (key.a > key.b) std::swap(key.a, key.b);
      if (seen_tri_exact.insert(key).second) {
        tilde_F.push_back({a, c, b});
        face_types.push_back(t);
      }
    };

    auto oriented_face_indices_from_outside =
        [&](const Facet &f) -> std::array<Vertex_handle, 3> {
      Cell_handle c1 = f.first;
      Cell_handle c2 = c1->neighbor(f.second);
      Cell_handle ext_cell = is_outside(c1) ? c1 : c2;

      int opp_ext = (ext_cell == c1) ? f.second : c2->index(c1);
      int idx1 = (opp_ext + 1) & 3;
      int idx2 = (opp_ext + 2) & 3;
      int idx3 = (opp_ext + 3) & 3;
      if ((opp_ext % 2) == 1)
        std::swap(idx2, idx3);

      return {ext_cell->vertex(idx1), ext_cell->vertex(idx2),
              ext_cell->vertex(idx3)};
    };

    for (const Facet &f : boundary_facets) {
      auto vv = oriented_face_indices_from_outside(f);

      bool touches_multi = multi_patch_vertices.count(vv[0]) ||
                           multi_patch_vertices.count(vv[1]) ||
                           multi_patch_vertices.count(vv[2]);

      Cell_handle c1 = f.first;
      Cell_handle c2 = c1->neighbor(f.second);

      std::vector<Cell_handle> candidate_outside_cells;
      candidate_outside_cells.reserve(2);

      if (is_outside(c1))
        candidate_outside_cells.push_back(c1);
      if (is_outside(c2) && c2 != c1)
        candidate_outside_cells.push_back(c2);

      if (candidate_outside_cells.empty())
        continue;

      {
        std::unordered_set<Cell_handle, PtrHash> seen_cells;
        std::vector<Cell_handle> uniq;
        uniq.reserve(candidate_outside_cells.size());
        for (Cell_handle c_ext : candidate_outside_cells) {
          if (seen_cells.insert(c_ext).second)
            uniq.push_back(c_ext);
        }
        candidate_outside_cells.swap(uniq);
      }

      Cell_handle oriented_cell = is_outside(c1) ? c1 : c2;

      for (Cell_handle c_ext : candidate_outside_cells) {
        int out_idx[3];
        bool ok = true;

        for (int i = 0; i < 3; ++i) {
          Vertex_handle v = vv[i];
          if (!multi_patch_vertices.count(v)) {
            auto it = base_v_to_idx.find(v);
            if (it == base_v_to_idx.end()) {
              int idx = static_cast<int>(tilde_V.size());
              tilde_V.push_back(v);
              base_v_to_idx[v] = idx;
              out_idx[i] = idx;
            } else {
              out_idx[i] = it->second;
            }
            continue;
          }

          auto ituf = local_uf_map.find(v);
          if (ituf == local_uf_map.end()) {
            ok = false;
            break;
          }

          auto it_map = outside_cell_to_local_id.find(v);
          if (it_map == outside_cell_to_local_id.end()) {
            ok = false;
            break;
          }

          auto itid = it_map->second.find(c_ext);
          if (itid == it_map->second.end()) {
            ok = false;
            break;
          }

          int root = ituf->second.find(itid->second);
          auto itclone = clone_index_for_comp.find({v, root});
          if (itclone == clone_index_for_comp.end()) {
            ok = false;
            break;
          }
          out_idx[i] = itclone->second;
        }

        if (!ok)
          continue;

        if (c_ext != oriented_cell) {
          std::swap(out_idx[1], out_idx[2]);
        }

        add_tri(out_idx[0], out_idx[1], out_idx[2], touches_multi ? 2 : 0);
      }
    }

    // ------------------------------------------------------------------------
    // Step 4: SINGULAR edges (the 1-stratum)
    //
    // An edge classified SINGULAR belongs to the alpha complex but is a face of
    // no triangle of it, so every incident cell is EXTERIOR. Each incident cell
    // that is reachable from infinity witnesses one way the edge attaches to
    // the exterior surface; resolving both endpoints through that same cell,
    // using the union-find the tufting step already built, picks the clone the
    // wire must glue to. Edges whose whole cell ring sits in a sealed interior
    // void resolve to nothing and are dropped, matching the interior-pocket
    // removal applied to the 2-skeleton.
    // ------------------------------------------------------------------------
    std::unordered_map<Vertex_handle, int, PtrHash> wire_v_to_idx;

    auto resolve_endpoint = [&](Vertex_handle v, Cell_handle c) -> int {
      if (multi_patch_vertices.count(v)) {
        auto ituf = local_uf_map.find(v);
        auto it_map = outside_cell_to_local_id.find(v);
        if (ituf == local_uf_map.end() || it_map == outside_cell_to_local_id.end())
          return -1;
        auto itid = it_map->second.find(c);
        if (itid == it_map->second.end())
          return -1;
        int root = ituf->second.find(itid->second);
        auto itclone = clone_index_for_comp.find({v, root});
        return itclone == clone_index_for_comp.end() ? -1 : itclone->second;
      }

      auto it = base_v_to_idx.find(v);
      if (it != base_v_to_idx.end())
        return it->second;

      auto itw = wire_v_to_idx.find(v);
      if (itw != wire_v_to_idx.end())
        return itw->second;

      int idx = static_cast<int>(tilde_V.size());
      tilde_V.push_back(v);
      wire_v_to_idx[v] = idx;
      return idx;
    };

    std::vector<std::array<int, 2>> wire_E;
    std::unordered_set<int64_t> seen_wire;
    int64_t n_singular_edges = 0;
    int64_t n_dropped_interior = 0;

    for (auto eit = A.finite_edges_begin(); eit != A.finite_edges_end(); ++eit) {
      if (A.classify(*eit) != Fixed_alpha_shape::SINGULAR)
        continue;
      n_singular_edges++;

      Vertex_handle u = eit->first->vertex(eit->second);
      Vertex_handle w = eit->first->vertex(eit->third);

      bool attached = false;
      Cell_circulator cc = A.incident_cells(*eit);
      if (cc != nullptr) {
        Cell_circulator done = cc;
        do {
          Cell_handle c = cc;
          if (!A.is_infinite(c) && is_outside(c)) {
            int iu = resolve_endpoint(u, c);
            int iw = resolve_endpoint(w, c);
            if (iu >= 0 && iw >= 0 && iu != iw) {
              int a = std::min(iu, iw);
              int b = std::max(iu, iw);
              if (seen_wire.insert(static_cast<int64_t>(a) * 2147483647LL + b)
                      .second) {
                wire_E.push_back({a, b});
              }
              attached = true;
            }
          }
        } while (++cc != done);
      }

      if (!attached)
        n_dropped_interior++;
    }

    // ------------------------------------------------------------------------
    // compact vertices actually used by a face or a wire edge
    // ------------------------------------------------------------------------
    std::vector<int> old_to_new(tilde_V.size(), -1);
    std::vector<Vertex_handle> final_V;
    final_V.reserve(tilde_V.size());

    auto keep_vertex = [&](int ov) {
      if (old_to_new[ov] == -1) {
        old_to_new[ov] = static_cast<int>(final_V.size());
        final_V.push_back(tilde_V[ov]);
      }
    };

    for (const auto &tr : tilde_F)
      for (int k = 0; k < 3; ++k)
        keep_vertex(tr[k]);

    for (const auto &e : wire_E) {
      keep_vertex(e[0]);
      keep_vertex(e[1]);
    }

    py::array_t<float> vout({final_V.size(), static_cast<size_t>(3)});
    auto vb = vout.mutable_unchecked<2>();
    for (size_t i = 0; i < final_V.size(); ++i) {
      auto pt = final_V[i]->point().point();
      vb(i, 0) = static_cast<float>(pt.x());
      vb(i, 1) = static_cast<float>(pt.y());
      vb(i, 2) = static_cast<float>(pt.z());
    }

    py::array_t<int32_t> fout({tilde_F.size(), static_cast<size_t>(3)});
    auto fb = fout.mutable_unchecked<2>();
    for (size_t i = 0; i < tilde_F.size(); ++i) {
      fb(i, 0) = old_to_new[tilde_F[i][0]];
      fb(i, 1) = old_to_new[tilde_F[i][1]];
      fb(i, 2) = old_to_new[tilde_F[i][2]];
    }

    py::array_t<int32_t> eout({wire_E.size(), static_cast<size_t>(2)});
    auto eb = eout.mutable_unchecked<2>();
    for (size_t i = 0; i < wire_E.size(); ++i) {
      eb(i, 0) = old_to_new[wire_E[i][0]];
      eb(i, 1) = old_to_new[wire_E[i][1]];
    }

    py::array_t<uint8_t> tout({tilde_F.size()});
    auto tb = tout.mutable_unchecked<1>();
    for (size_t i = 0; i < tilde_F.size(); ++i)
      tb(i) = face_types[i];

    // Vertices carried only by the wire: no incident triangle, so curvature and
    // normals are undefined on them and the caller must mask them.
    std::vector<int32_t> wire_only;
    for (auto &kv : wire_v_to_idx) {
      int nv = old_to_new[kv.second];
      if (nv >= 0)
        wire_only.push_back(nv);
    }
    std::sort(wire_only.begin(), wire_only.end());

    py::array_t<int32_t> wout({wire_only.size()});
    auto wb = wout.mutable_unchecked<1>();
    for (size_t i = 0; i < wire_only.size(); ++i)
      wb(i) = wire_only[i];

    py::dict out;
    out["verts"] = vout;
    out["faces"] = fout;
    out["wire_edges"] = eout;
    out["face_types"] = tout;
    out["wire_only_verts"] = wout;
    out["n_singular_edges"] = n_singular_edges;
    out["n_singular_edges_dropped"] = n_dropped_interior;
    return out;
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("CGAL Error (algo2_wire): ") +
                             e.what());
  }
}

PYBIND11_MODULE(cgal_alpha_algo2_wire, m) {
  m.doc() = "Algorithm 2 tufted alpha-complex surface plus the SINGULAR-edge "
            "1-stratum, in a shared vertex index space";

  m.def("compute_alpha_complex_algo2_wire_from_atoms",
        &compute_alpha_complex_algo2_wire_from_atoms, py::arg("positions"),
        py::arg("radii"), py::arg("alpha"), py::arg("probe_radius") = 1.4f,
        R"doc(
Build the tufted alpha-complex surface and its singular-edge wires.

Returns a dict:
  verts                   (V, 3) float32
  faces                   (F, 3) int32
  wire_edges              (E, 2) int32, endpoints in the same index space as faces
  face_types              (F,)   uint8, 0 original / 2 rebuilt for a multi-patch vertex
  wire_only_verts         (W,)   int32, vertices with no incident triangle
  n_singular_edges        int,   SINGULAR edges seen before exterior filtering
  n_singular_edges_dropped int,  those whose cell ring lies in a sealed void
)doc");
}
