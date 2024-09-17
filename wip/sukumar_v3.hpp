#pragma once

#include <Eigen/Core>
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>

#include "sukumar_v1.hpp"

// avoid reallocation

std::vector<std::vector<double>> computeIntegrals_V3(
    const Polyhedron& polyhedron, size_t max_order) {
  int number_of_verts = polyhedron.coords.size();
  int number_of_edges = polyhedron.edges.size();
  int number_of_faces = polyhedron.faces.size();
  // Create data structures to store integrals ////////////////////////////////
  Profiler::start("V3-Edge-quantities");
  // Edge quantities //////////////////////////////////////////////////////////
  // vector tangent to edge
  std::vector<std::array<double, 3>> edges_t(number_of_edges);
  // signed distance from 1st vert to x0
  std::vector<double> edges_d1(number_of_edges);
  // signed distance from 2nd vert to x0
  std::vector<double> edges_d2(number_of_edges);
  // vector from origin to closest point on edge
  std::vector<std::array<double, 3>> edges_x0(number_of_edges);
  // Edge quantity computations ///////////////////////////////////////////////
  for (int e = 0; e < number_of_edges; ++e) {
    auto edge_t_norm = 0.0;
    for (int i = 0; i < 3; ++i) {
      edges_t[e][i] = polyhedron.coords[polyhedron.edges[e][0]][i] -
                      polyhedron.coords[polyhedron.edges[e][1]][i];
      edge_t_norm = edge_t_norm + edges_t[e][i] * edges_t[e][i];
    }
    edge_t_norm = std::sqrt(edge_t_norm);
    for (int i = 0; i < 3; ++i) {
      edges_t[e][i] = edges_t[e][i] / edge_t_norm;
      edges_d1[e] =
          edges_d1[e] +
          edges_t[e][i] * polyhedron.coords[polyhedron.edges[e][0]][i];
      edges_d2[e] =
          edges_d2[e] -
          edges_t[e][i] * polyhedron.coords[polyhedron.edges[e][1]][i];
    }
    for (int i = 0; i < 3; ++i) {
      edges_x0[e][i] = polyhedron.coords[polyhedron.edges[e][0]][i] -
                       edges_d1[e] * edges_t[e][i];
    }
  }
  Profiler::stop("V3-Edge-quantities");
  Profiler::start("V3-Face-quantities");
  // Face quantities //////////////////////////////////////////////////////////
  // signed distance from x0 on face to edge line
  std::vector<std::vector<double>> faces_edges_d(number_of_faces);
  // vector from origin to closest point on face
  std::vector<std::array<double, 3>> faces_x0(number_of_faces);
  // signed distance from origin to face
  std::vector<double> faces_d(number_of_faces);
  // Face quantity computations ///////////////////////////////////////////////
  for (int f = 0; f < number_of_faces; ++f) {
    int number_of_face_edges = polyhedron.faces[f].size();
    std::vector<std::array<double, 3>> face_edges_t(number_of_face_edges);
    for (int e = 0; e < number_of_face_edges; ++e) {
      auto v_curr = polyhedron.edges[polyhedron.faces[f][e]][0];
      auto v_next = polyhedron.edges[polyhedron.faces[f][e]][1];
      faces_x0[f][0] =
          faces_x0[f][0] +
          static_cast<double>(polyhedron.faces_dir[f][e]) *
              (polyhedron.coords[v_curr][1] - polyhedron.coords[v_next][1]) *
              (polyhedron.coords[v_curr][2] + polyhedron.coords[v_next][2]);
      faces_x0[f][1] =
          faces_x0[f][1] +
          static_cast<double>(polyhedron.faces_dir[f][e]) *
              (polyhedron.coords[v_curr][2] - polyhedron.coords[v_next][2]) *
              (polyhedron.coords[v_curr][0] + polyhedron.coords[v_next][0]);
      faces_x0[f][2] =
          faces_x0[f][2] +
          static_cast<double>(polyhedron.faces_dir[f][e]) *
              (polyhedron.coords[v_curr][0] - polyhedron.coords[v_next][0]) *
              (polyhedron.coords[v_curr][1] + polyhedron.coords[v_next][1]);
      face_edges_t[e][0] =
          static_cast<double>(polyhedron.faces_dir[f][e]) *
          (polyhedron.coords[v_next][0] - polyhedron.coords[v_curr][0]);
      face_edges_t[e][1] =
          static_cast<double>(polyhedron.faces_dir[f][e]) *
          (polyhedron.coords[v_next][1] - polyhedron.coords[v_curr][1]);
      face_edges_t[e][2] =
          static_cast<double>(polyhedron.faces_dir[f][e]) *
          (polyhedron.coords[v_next][2] - polyhedron.coords[v_curr][2]);
      auto face_edge_t_norm =
          std::sqrt(face_edges_t[e][0] * face_edges_t[e][0] +
                    face_edges_t[e][1] * face_edges_t[e][1] +
                    face_edges_t[e][2] * face_edges_t[e][2]);
      face_edges_t[e][0] /= face_edge_t_norm;
      face_edges_t[e][1] /= face_edge_t_norm;
      face_edges_t[e][2] /= face_edge_t_norm;
    }
    auto face_x0_norm = std::sqrt(faces_x0[f][0] * faces_x0[f][0] +
                                  faces_x0[f][1] * faces_x0[f][1] +
                                  faces_x0[f][2] * faces_x0[f][2]);
    faces_x0[f][0] /= face_x0_norm;
    faces_x0[f][1] /= face_x0_norm;
    faces_x0[f][2] /= face_x0_norm;
    std::vector<std::array<double, 3>> face_edges_n(number_of_face_edges);
    for (int e = 0; e < number_of_face_edges; ++e) {
      face_edges_n[e][0] = face_edges_t[e][1] * faces_x0[f][2] -
                           face_edges_t[e][2] * faces_x0[f][1];
      face_edges_n[e][1] = face_edges_t[e][2] * faces_x0[f][0] -
                           face_edges_t[e][0] * faces_x0[f][2];
      face_edges_n[e][2] = face_edges_t[e][0] * faces_x0[f][1] -
                           face_edges_t[e][1] * faces_x0[f][0];
    }
    auto v_0 = polyhedron.edges[polyhedron.faces[f][0]][0];
    faces_d[f] = faces_x0[f][0] * polyhedron.coords[v_0][0] +
                 faces_x0[f][1] * polyhedron.coords[v_0][1] +
                 faces_x0[f][2] * polyhedron.coords[v_0][2];
    faces_x0[f][0] *= faces_d[f];
    faces_x0[f][1] *= faces_d[f];
    faces_x0[f][2] *= faces_d[f];
    faces_edges_d[f].resize(number_of_face_edges);
    for (int e = 0; e < number_of_face_edges; ++e) {
      auto e_curr = polyhedron.faces[f][e];
      faces_edges_d[f][e] =
          (edges_x0[e_curr][0] - faces_x0[f][0]) * face_edges_n[e][0] +
          (edges_x0[e_curr][1] - faces_x0[f][1]) * face_edges_n[e][1] +
          (edges_x0[e_curr][2] - faces_x0[f][2]) * face_edges_n[e][2];
    }
  }
  Profiler::stop("V3-Face-quantities");
  Profiler::start("V3-Mono-quantities");
  std::vector<double> vert_vals(number_of_verts);

  int degd = max_order + 1;
  Eigen::Tensor<double, 4> edge_ints(degd, degd, degd, number_of_edges);
  Eigen::Tensor<double, 4> face_ints(degd, degd, degd, number_of_faces);
  Eigen::Tensor<double, 3> integrals(degd, degd, degd);
  edge_ints.setZero();
  face_ints.setZero();
  integrals.setZero();
  // Loop over monomial orders ////////////////////////////////////////////////
  for (int xp = 0; xp < degd; ++xp) {
    // Loop over powers of x //////////////////////////////////////////////////
    for (int yp = 0; yp < degd; ++yp) {
      // Loop over powers of z ////////////////////////////////////////////////
      for (int zp = 0; zp < degd; ++zp) {
        const double alpha = xp + yp + zp;
        // Compute monomial values at vertices ////////////////////////////////
        for (size_t v = 0; v < polyhedron.coords.size(); ++v) {
          vert_vals[v] = upow(polyhedron.coords[v][0], (unsigned)xp) *
                         upow(polyhedron.coords[v][1], (unsigned)yp) *
                         upow(polyhedron.coords[v][2], (unsigned)zp);
        }
        // Integrate monomial on edges ////////////////////////////////////////
        for (int e = 0; e < number_of_edges; ++e) {
          edge_ints(xp, yp, zp, e) =
              (vert_vals[polyhedron.edges[e][0]] * edges_d1[e] +
               vert_vals[polyhedron.edges[e][1]] * edges_d2[e]) /
              (alpha + 1.0);
        }
        if (xp > 0) {
          for (int e = 0; e < number_of_edges; ++e) {
            edge_ints(xp, yp, zp, e) +=
                static_cast<double>(xp) * edges_x0[e][0] *
                edge_ints(xp - 1, yp, zp, e) / (alpha + 1.0);
          }
        }
        if (yp > 0) {
          for (int e = 0; e < number_of_edges; ++e) {
            edge_ints(xp, yp, zp, e) +=
                static_cast<double>(yp) * edges_x0[e][1] *
                edge_ints(xp, yp - 1, zp, e) / (alpha + 1.0);
          }
        }
        if (zp > 0) {
          for (int e = 0; e < number_of_edges; ++e) {
            edge_ints(xp, yp, zp, e) +=
                static_cast<double>(zp) * edges_x0[e][2] *
                edge_ints(xp, yp, zp - 1, e) / (alpha + 1.0);
          }
        }
        // Integrate monomial on faces ////////////////////////////////////////
        for (int f = 0; f < number_of_faces; ++f) {
          for (size_t e = 0; e < polyhedron.faces[f].size(); ++e) {
            int e_curr = polyhedron.faces[f][e];
            face_ints(xp, yp, zp, f) += faces_edges_d[f][e] *
                                        edge_ints(xp, yp, zp, e_curr) /
                                        (alpha + 2.0);
          }
        }
        if (xp > 0) {
          for (int f = 0; f < number_of_faces; ++f) {
            face_ints(xp, yp, zp, f) +=
                static_cast<double>(xp) * faces_x0[f][0] *
                face_ints(xp - 1, yp, zp, f) / (alpha + 2.0);
          }
        }
        if (yp > 0) {
          for (int f = 0; f < number_of_faces; ++f) {
            face_ints(xp, yp, zp, f) +=
                static_cast<double>(yp) * faces_x0[f][1] *
                face_ints(xp, yp - 1, zp, f) / (alpha + 2.0);
          }
        }
        if (zp > 0) {
          for (int f = 0; f < number_of_faces; ++f) {
            face_ints(xp, yp, zp, f) +=
                static_cast<double>(zp) * faces_x0[f][2] *
                face_ints(xp, yp, zp - 1, f) / (alpha + 2.0);
          }
        }
        // Integrate monomial over polyhedron /////////////////////////////////
        for (int f = 0; f < number_of_faces; ++f) {
          integrals(xp, yp, zp) +=
              faces_d[f] * face_ints(xp, yp, zp, f) / (alpha + 3.0);
        }
      }
    }
  }
  Profiler::stop("V3-Mono-quantities");

  std::vector<std::vector<double>> integrals_(1);
  for(long int i = 0; i < integrals.size(); ++i)
    integrals_.back().push_back(integrals.data()[i]);
  return integrals_;
}