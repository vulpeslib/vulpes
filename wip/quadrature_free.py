#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import itertools
import time
import copy

EPS = 1e-14
DIM = 3


def dist(entity, point):
    if entity.dim == 0:
        entity_point = entity.vertexes[entity.point_ids[0]]
        return np.linalg.norm(point - entity_point, 2)
    elif entity.dim == 1:
        line_point1 = entity.vertexes[entity.point_ids[0]]
        line_point2 = entity.vertexes[entity.point_ids[1]]
        # https://math.stackexchange.com/questions/1905533/find-perpendicular-distance-from-point-to-line-in-3d
        d = (line_point2 - line_point1) / \
            np.linalg.norm(line_point2 - line_point1, 2)
        v = point - line_point1
        t = np.dot(v, d)
        P = line_point1 + t * d
        return np.linalg.norm(P - point)
    elif entity.dim == 2:
        # TODO: here we define the plane with the first three points
        # probably would be more stable using a least squares approach
        # on all the points defining the face
        p1 = entity.vertexes[entity.point_ids[0]]
        p2 = entity.vertexes[entity.point_ids[1]]
        p3 = entity.vertexes[entity.point_ids[2]]

        v1 = p2 - p1
        v2 = p3 - p1

        # Compute the normal vector of the plane
        normal_vector = np.cross(v1, v2)
        normal_vector /= np.linalg.norm(normal_vector)

        # Distance from point to plane
        return np.abs(np.dot(point - p1, normal_vector))

    else:
        raise ValueError("Cannot compute distance between 3D entity and point")


def dist_edge(line_point1, line_point2, point):
    # https://math.stackexchange.com/questions/1905533/find-perpendicular-distance-from-point-to-line-in-3d
    d = (line_point2 - line_point1) / \
        np.linalg.norm(line_point2 - line_point1, 2)
    v = point - line_point1
    t = np.dot(v, d)
    P = line_point1 + t * d
    return np.linalg.norm(P - point)


def dist_face(p1, p2, p3, point):
    v1 = p2 - p1
    v2 = p3 - p1

    # Compute the normal vector of the plane
    normal_vector = np.cross(v1, v2)
    normal_vector /= np.linalg.norm(normal_vector)

    # Distance from point to plane
    return np.abs(np.dot(point - p1, normal_vector))


def compute_integrals(entity, degree, integrals):
    point_origin_id = entity.point_ids[0]
    point_origin = entity.vertexes[point_origin_id]

    if entity.dim == 0:
        integrals[(0, point_origin_id)] = np.zeros((degree + 1,)*DIM)
        for i in range(degree + 1):
            for j in range(degree + 1):
                for k in range(degree + 1):
                    integrals[(0, point_origin_id)][i, j, k] = point_origin[0]**i * \
                        point_origin[1]**j * point_origin[2]**k
        return

    for sub_entity in entity.sub_entities:
        sub_integral_key = (entity.dim - 1, *sub_entity.point_ids)
        # TODO: distance can be cached
        # if dist(sub_entity, point_origin) > EPS and sub_integral_key not in integrals:
        compute_integrals(sub_entity, degree, integrals)

    integral_key = (entity.dim, *entity.point_ids)
    integrals[integral_key] = np.zeros((degree + 1,)*DIM)
    all_monomials = list(itertools.product(*[list(range(degree+1))]*DIM))
    all_monomials.sort(key=lambda x: sum(x))
    # TODO: do not cache monomials?
    # https://stackoverflow.com/questions/13988197/how-to-iterate-through-array-combinations-with-constant-sum-efficiently
    for monomial in all_monomials:
        monomial = np.array(monomial)
        for sub_entity in entity.sub_entities:
            # if point_origin_id in sub_entity.point_ids:
            #     continue
            sub_integral_key = (entity.dim - 1, *sub_entity.point_ids)
            integrals[integral_key][*monomial] += integrals[sub_integral_key][*
                                                                              monomial] * dist(sub_entity, point_origin)

        for j in range(DIM):
            gradient_monomial = np.copy(monomial)
            if gradient_monomial[j] > 0:
                gradient_monomial[j] -= 1
                integrals[integral_key][*monomial] += monomial[j] * \
                    point_origin[j] * \
                    integrals[integral_key][*gradient_monomial]
            # else: gradient of 1 is 0, add nothing
        integrals[integral_key][*monomial] /= entity.dim + sum(monomial)


def compute_integrals_v2(mesh_element, degree):
    I_edges = []
    I_faces = [np.zeros((deg+1,)*3) for _ in range(len(mesh_element.faces))]
    I_vol = np.zeros((deg+1,)*3)
    I = {}

    # TODO: is it possible to lift the ijk loop in the most outer part
    for ei, edge in enumerate(mesh_element.edges):
        I_edges.append(np.zeros((deg+1,)*3))
        p1 = mesh_element.vertexes[edge[0], :]
        p2 = mesh_element.vertexes[edge[1], :]
        p_F, p_other = p1, p2
        d = np.linalg.norm(p1 - p2, 2)

        f1 = mesh_element.edges_to_faces[ei][0]
        f2 = mesh_element.edges_to_faces[ei][1]
        for i in range(deg + 1):
            for j in range(deg + 1):
                for k in range(deg + 1):
                    Ibd = d * p_other[0] ** i * \
                        p_other[1] ** j * p_other[2] ** k
                    Ix = i * p_F[0] * I_edges[-1][i - 1, j, k] if i > 0 else 0
                    Iy = j * p_F[1] * I_edges[-1][i, j - 1, k] if j > 0 else 0
                    Iz = k * p_F[2] * I_edges[-1][i, j, k - 1] if k > 0 else 0
                    I_tmp = (Ibd + Ix + Iy + Iz) / (i + j + k + 1)
                    I_edges[-1][i, j, k] = I_tmp
                    # debug
                    I[(1, *edge)] = I_edges[-1]

                    # TODO: evaluate to do this in the next loop
                    # (I think doing it right here is better)
                    p_F1 = mesh_element.vertexes[mesh_element.faces[f1][0], :]
                    p_F2 = mesh_element.vertexes[mesh_element.faces[f2][0], :]
                    dist1 = dist_edge(p1, p2, p_F1)
                    dist2 = dist_edge(p1, p2, p_F2)
                    I_faces[f1][i, j, k] += I_tmp * dist1 / (i + j + k + 2)
                    I_faces[f2][i, j, k] += I_tmp * dist2 / (i + j + k + 2)

    x_F_vol = mesh_element.vertexes[0, :]
    for fi, face in enumerate(mesh_element.faces):
        p_F = mesh_element.vertexes[face[0], :]
        for i in range(deg + 1):
            for j in range(deg + 1):
                for k in range(deg + 1):
                    Ix = i * p_F[0] * I_faces[fi][i - 1, j, k] if i > 0 else 0
                    Iy = j * p_F[1] * I_faces[fi][i, j - 1, k] if j > 0 else 0
                    Iz = k * p_F[2] * I_faces[fi][i, j, k - 1] if k > 0 else 0
                    I_face_tmp = (Ix + Iy + Iz) / (i + j + k + 2)
                    I_faces[fi][i, j, k] += I_face_tmp

                    p1 = mesh_element.vertexes[face[0], :]
                    p2 = mesh_element.vertexes[face[1], :]
                    p3 = mesh_element.vertexes[face[2], :]

                    d_face = dist_face(p1, p2, p3, x_F_vol)

                    if 0 in face:
                        continue
                    I_vol[i, j, k] += d_face * \
                        I_faces[fi][i, j, k] / (i + j + k + 3)

        I[(2, *face)] = I_faces[fi]

    for i in range(deg + 1):
        for j in range(deg + 1):
            for k in range(deg + 1):
                Ix = i * x_F_vol[0] * I_vol[i - 1, j, k] if i > 0 else 0
                Iy = j * x_F_vol[1] * I_vol[i, j - 1, k] if j > 0 else 0
                Iz = k * x_F_vol[2] * I_vol[i, j, k - 1] if k > 0 else 0
                I_vol[i, j, k] += (Ix + Iy + Iz) / (i + j + k + 3)
    I[(3, *range(mesh_element.vertexes.shape[0]))] = I_vol

    return I, I_vol, I_faces, I_edges


def compute_integrals_v3(mesh_element, degree):
    I_edges = [np.zeros((deg+1,)*3) for _ in range(len(mesh_element.edges))]
    I_faces = [np.zeros((deg+1,)*3) for _ in range(len(mesh_element.faces))]
    I_vol = np.zeros((deg+1,)*3)
    I = {}

    x_F_vol = mesh_element.vertexes[0, :]

    ds = []
    for ei, edge in enumerate(mesh_element.edges):
        p1 = mesh_element.vertexes[edge[0], :]
        p2 = mesh_element.vertexes[edge[1], :]
        d = np.linalg.norm(p1 - p2, 2)

        f1 = mesh_element.edges_to_faces[ei][0]
        f2 = mesh_element.edges_to_faces[ei][1]
        p_F1 = mesh_element.vertexes[mesh_element.faces[f1][0], :]
        p_F2 = mesh_element.vertexes[mesh_element.faces[f2][0], :]
        dist1 = dist_edge(p1, p2, p_F1)
        dist2 = dist_edge(p1, p2, p_F2)
        ds.append((d, dist1, dist2))

    ds_face = []
    for fi, face in enumerate(mesh_element.faces):
        p1 = mesh_element.vertexes[face[0], :]
        p2 = mesh_element.vertexes[face[1], :]
        p3 = mesh_element.vertexes[face[2], :]

        d_face = dist_face(p1, p2, p3, x_F_vol)
        ds_face.append(d_face)

    for i in range(deg + 1):
        for j in range(deg + 1):
            for k in range(deg + 1):
                for ei, edge in enumerate(mesh_element.edges):
                    p1 = mesh_element.vertexes[edge[0], :]
                    p2 = mesh_element.vertexes[edge[1], :]
                    p_F, p_other = p1, p2

                    f1 = mesh_element.edges_to_faces[ei][0]
                    f2 = mesh_element.edges_to_faces[ei][1]

                    I_tmp = ds[ei][0] * p_other[0] ** i * \
                        p_other[1] ** j * p_other[2] ** k

                    if i > 0:
                        I_tmp += i * p_F[0] * I_edges[ei][i - 1, j, k]
                    if j > 0:
                        I_tmp += j * p_F[1] * I_edges[ei][i, j - 1, k]
                    if k > 0:
                        I_tmp += k * p_F[2] * I_edges[ei][i, j, k - 1]
                    I_tmp /= i + j + k + 1
                    I_edges[ei][i, j, k] = I_tmp
                    I_faces[f1][i, j, k] += I_tmp * ds[ei][1] / (i + j + k + 2)
                    I_faces[f2][i, j, k] += I_tmp * ds[ei][2] / (i + j + k + 2)

                for fi, face in enumerate(mesh_element.faces):
                    p_F = mesh_element.vertexes[face[0], :]
                    I_face_tmp = 0.0
                    if i > 0:
                        I_face_tmp += i * p_F[0] * I_faces[fi][i - 1, j, k]
                    if j > 0:
                        I_face_tmp += j * p_F[1] * I_faces[fi][i, j - 1, k]
                    if k > 0:
                        I_face_tmp += k * p_F[2] * I_faces[fi][i, j, k - 1]
                    I_face_tmp /= i + j + k + 2
                    I_faces[fi][i, j, k] += I_face_tmp

                    if 0 not in face:
                        I_vol[i, j, k] += ds_face[fi] * \
                            I_faces[fi][i, j, k] / (i + j + k + 3)

                I_vol_tmp = 0.0
                if i > 0:
                    I_vol_tmp += i * x_F_vol[0] * I_vol[i - 1, j, k]
                if j > 0:
                    I_vol_tmp += j * x_F_vol[1] * I_vol[i, j - 1, k]
                if k > 0:
                    I_vol_tmp += k * x_F_vol[2] * I_vol[i, j, k - 1]
                I_vol[i, j, k] += I_vol_tmp / (i + j + k + 3)

    I[(3, *range(mesh_element.vertexes.shape[0]))] = I_vol
    for fi, face in enumerate(mesh_element.faces):
        I[(2, *face)] = I_faces[fi]

    return I, I_vol, I_faces, None


def compute_integrals_v4(mesh_element, degree):
    I_edges = [np.zeros((deg+1,)*3) for _ in range(len(mesh_element.edges))]
    I_faces = [np.zeros((deg+1,)*3) for _ in range(len(mesh_element.faces))]
    I_vol = np.zeros((deg+1,)*3)
    I = {}

    ds_face = []
    norm_faces = []
    for fi, face in enumerate(mesh_element.faces):
        p1 = mesh_element.vertexes[face[0], :]
        p2 = mesh_element.vertexes[face[1], :]
        p3 = mesh_element.vertexes[face[2], :]

        v1 = p2 - p1
        v2 = p3 - p1

        normal_vector = np.cross(v1, v2)
        normal_vector /= np.linalg.norm(normal_vector)
        
        print(fi, p1, p2, p3, v1, v2, normal_vector)

        norm_faces.append(normal_vector)
        ds_face.append(np.dot(p1, normal_vector))

    ds = []
    bi_F1s = []
    bi_F2s = []
    for ei, edge in enumerate(mesh_element.edges):
        p1 = mesh_element.vertexes[edge[0], :]
        p2 = mesh_element.vertexes[edge[1], :]
        d = np.linalg.norm(p1 - p2, 2)

        f1 = mesh_element.edges_to_faces[ei][0]
        f2 = mesh_element.edges_to_faces[ei][1]
        p_F1 = mesh_element.vertexes[mesh_element.faces[f1][0], :]
        p_F2 = mesh_element.vertexes[mesh_element.faces[f2][0], :]
        ds.append(d)

        # I assume that f1 has the correct order, while f2 has the reverse
        norm_edge_1 = np.cross(p2 - p1, norm_faces[f1])
        bi_F1s.append(np.dot(p1 - p_F1, norm_edge_1) /
                      np.linalg.norm(norm_edge_1, 2))
        norm_edge_2 = np.cross(p1 - p2, norm_faces[f2])
        bi_F2s.append(np.dot(p1 - p_F2, norm_edge_2) /
                      np.linalg.norm(norm_edge_2, 2))

    for i in range(deg + 1):
        for j in range(deg + 1):
            for k in range(deg + 1):
                for ei, edge in enumerate(mesh_element.edges):
                    p1 = mesh_element.vertexes[edge[0], :]
                    p2 = mesh_element.vertexes[edge[1], :]
                    p_F, p_other = p1, p2

                    f1 = mesh_element.edges_to_faces[ei][0]
                    f2 = mesh_element.edges_to_faces[ei][1]

                    I_tmp = ds[ei] * p_other[0] ** i * \
                        p_other[1] ** j * p_other[2] ** k

                    if i > 0:
                        I_tmp += i * p_F[0] * I_edges[ei][i - 1, j, k]
                    if j > 0:
                        I_tmp += j * p_F[1] * I_edges[ei][i, j - 1, k]
                    if k > 0:
                        I_tmp += k * p_F[2] * I_edges[ei][i, j, k - 1]
                    I_tmp /= i + j + k + 1
                    I_edges[ei][i, j, k] = I_tmp
                    I_faces[f1][i, j, k] += I_tmp * \
                        bi_F1s[ei] / (i + j + k + 2)
                    I_faces[f2][i, j, k] += I_tmp * \
                        bi_F2s[ei] / (i + j + k + 2)

                for fi, face in enumerate(mesh_element.faces):
                    p_F = mesh_element.vertexes[face[0], :]
                    I_face_tmp = 0.0
                    if i > 0:
                        I_face_tmp += i * p_F[0] * I_faces[fi][i - 1, j, k]
                    if j > 0:
                        I_face_tmp += j * p_F[1] * I_faces[fi][i, j - 1, k]
                    if k > 0:
                        I_face_tmp += k * p_F[2] * I_faces[fi][i, j, k - 1]
                    
                    print(p_F)
                    print(I_faces[fi][i - 1, j, k], I_faces[fi][i, j - 1, k],  I_faces[fi][i, j, k - 1], "||")
                    print(I_face_tmp)
                    I_face_tmp /= i + j + k + 2
                    I_faces[fi][i, j, k] += I_face_tmp
                    
                    print("VOL", i, j, k, ds_face[fi], I_faces[fi][i, j, k]  )
                    I_vol[i, j, k] += ds_face[fi] * \
                        I_faces[fi][i, j, k] / (i + j + k + 3)

    I[(3, *range(mesh_element.vertexes.shape[0]))] = I_vol
    for fi, face in enumerate(mesh_element.faces):
        I[(2, *face)] = I_faces[fi]

    return I, I_vol, I_faces, I_edges


class VolumeEntity():
    def __init__(self, vertexes, faces):
        vertexes = np.array(vertexes).astype(np.float64)
        faces = np.array(faces).astype(np.int64)

        self.dim = 3
        self.vertexes = vertexes
        self.point_ids = list(range(len(vertexes)))
        self.sub_entities = [FaceEntity(vertexes, f) for f in faces]


class FaceEntity():
    def __init__(self, vertexes, face):
        self.dim = 2
        self.vertexes = vertexes
        self.point_ids = face
        self.sub_entities = []
        for i in range(len(face)-1):
            self.sub_entities.append(EdgeEntity(
                vertexes, (face[i], face[i+1])))


class EdgeEntity():
    def __init__(self, vertexes, edge):
        self.dim = 1
        self.vertexes = vertexes
        self.point_ids = edge
        self.sub_entities = [
            PointEntity(vertexes, edge[0]),
            PointEntity(vertexes, edge[1])
        ]


class PointEntity():
    def __init__(self, vertexes, point):
        self.dim = 0
        self.vertexes = vertexes
        self.point_ids = [point]


class MeshElement():
    def __init__(self, vertexes, faces):
        self.vertexes = np.array(vertexes).astype(np.float64)
        self.faces = [np.array(face).astype(np.int64) for face in faces]

        self.dim = 3
        self.point_ids = list(range(len(vertexes)))
        self.edges = []
        edges_to_faces_tmp = []
        for fi, face in enumerate(faces):
            for i in range(len(face)):
                unordered_edge = (face[i], face[(i+1) % len(face)])
                edge = tuple(sorted(unordered_edge))
                self.edges.append(edge)
                edges_to_faces_tmp.append((edge, fi, unordered_edge == edge))
        self.edges = np.array(list(set(self.edges)), dtype=np.int64)

        self.edges_to_faces = [[(), ()] for _ in range(self.edges.shape[0])]
        for idx, (edge, fi, ordered) in enumerate(edges_to_faces_tmp):
            edge_idx = np.where(np.all(self.edges == edge, axis=1))[0][0]
            if ordered:
                self.edges_to_faces[edge_idx][0] = fi
            else:
                self.edges_to_faces[edge_idx][1] = fi

        for row in self.edges_to_faces:
            assert len(row) == 2
            assert row[0] != ()
            assert row[1] != ()

        faces_tmp = copy.deepcopy(faces)
        faces_table = -np.ones(len(self.faces), dtype=np.int64)
        while len(faces_tmp):
            table = np.zeros(self.vertexes.shape[0], dtype=np.int64)
            for face in faces_tmp:
                for vtx in face:
                    table[vtx] += 1

            idx0 = np.argmax(table)
            
            for j, face in enumerate(self.faces):
                if np.any(face == idx0):
                    faces_table[j] = idx0
            faces_tmp = [face for face in faces_tmp if not np.any(face == idx0)]
        print("XF table [for each face]:", faces_table)

        edges_to_compute = []
        for fi, face in enumerate(faces):
            face_edges = []
            for i in range(len(face) - 1):
                face_edges.append(tuple(sorted((face[i], face[i+1]))))
            face_edges.append(tuple(sorted((face[-1], face[0]))))
            face_edges = [e for e in face_edges if e[0] !=
                          faces_table[fi] and e[1] != faces_table[fi]]
            edges_to_compute += face_edges
        edges_to_compute = list(set(edges_to_compute))
        reduction = len(edges_to_compute)/self.edges.shape[0]
        print(f"Edges to compute {reduction*100}%:", edges_to_compute)


tetra_1 = (
    [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
    [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
)
tetra_2 = (
    [(10, 10, 10), (11, 10, 10), (10, 11, 10), (10, 10, 11)],
    [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
)
tetra_3 = (
    [(-1, -1, -1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)],
    [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
)
hexa_1 = (
    [
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)
    ],
    [
        (0, 2, 4, 1), (0, 3, 5, 2), (0, 1, 6, 3),
        (7, 5, 3, 6), (7, 4, 2, 5), (7, 6, 1, 4)
    ]
)

C_1 = (
    [
        (0.0, 0.0, 0.0),
        (0.0, 3.0, 0.0),
        (2.0, 3.0, 0.0),
        (2.0, 2.0, 0.0),
        (1.0, 2.0, 0.0),
        (1.0, 1.0, 0.0),
        (2.0, 1.0, 0.0),
        (2.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 3.0, 1.0),
        (2.0, 3.0, 1.0),
        (2.0, 2.0, 1.0),
        (1.0, 2.0, 1.0),
        (1.0, 1.0, 1.0),
        (2.0, 1.0, 1.0),
        (2.0, 0.0, 1.0),
    ],
    [
        (0, 1, 2, 3, 4, 5, 6, 7),
        (15, 14, 13, 12, 11, 10, 9, 8),
        (0, 8, 9, 1),
        (8, 0, 7, 15),
        (15, 7, 6, 14),
        (5, 13, 14, 6),
        (12, 13, 5, 4),
        (11, 12, 4, 3),
        (10, 11, 3, 2),
        (9, 10, 2, 1),
    ]
)

C_2 = (
    [
          (0.5, 0.5, 0.3),
          (0.5, 3.5, 0.3),
          (2.5, 3.5, 0.3),
          (2.5, 2.5, 0.3),
          (1.5, 2.5, 0.3),
          (1.5, 1.5, 0.3),
          (2.5, 1.5, 0.3),
          (2.5, 0.5, 0.3),
          (0.5, 0.5, 1.3),
          (0.5, 3.5, 1.3),
          (2.5, 3.5, 1.3),
          (2.5, 2.5, 1.3),
          (1.5, 2.5, 1.3),
          (1.5, 1.5, 1.3),
          (2.5, 1.5, 1.3),
          (2.5, 0.5, 1.3),
    ],
    [
        (0, 1, 2, 3, 4, 5, 6, 7),
        (15, 14, 13, 12, 11, 10, 9, 8),
        (0, 8, 9, 1),
        (8, 0, 7, 15),
        (15, 7, 6, 14),
        (5, 13, 14, 6),
        (12, 13, 5, 4),
        (11, 12, 4, 3),
        (10, 11, 3, 2),
        (9, 10, 2, 1),
    ]
)

deg = 2

geom = C_2

t0 = time.time()
I = {}
#compute_integrals(VolumeEntity(*geom), deg, I)
dt = time.time() - t0
print("Elapsed: ", dt)

I2, I_vol, I_faces, I_edges = compute_integrals_v4(MeshElement(*geom), deg)

for key in I2:
    if key in I:
        err = np.abs(I2[key] - I[key])
        mgn = np.abs(I2[key]) + np.abs(I[key])
        mgn = np.where(mgn == 0, 1e-16, mgn)
        print(f"{key}, {np.max(err):.4e}, {np.max(err / mgn):.4e}")
        assert min(np.max(err), np.max(err / mgn)) < 1e-15
