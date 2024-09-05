#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import itertools
import time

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
        d = (line_point2 - line_point1) / np.linalg.norm(line_point2 - line_point1, 2)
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
    

def compute_integrals(entity, degree, integrals):
    point_origin_id = entity.point_ids[0]
    point_origin = entity.vertexes[point_origin_id]

    if entity.dim == 0:
        integrals[(0, point_origin_id)] = np.zeros((degree + 1,)*DIM)
        for i in range(degree + 1):
            for j in range(degree + 1):
                for k in range(degree + 1):
                    integrals[(0, point_origin_id)][i, j, k] = point_origin[0]**i * point_origin[1]**j * point_origin[2]**k
        return 

    for sub_entity in entity.sub_entities:
        sub_integral_key = (entity.dim - 1, *sub_entity.point_ids)
        # TODO: distance can be cached
        if dist(sub_entity, point_origin) > EPS and sub_integral_key not in integrals:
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
            if point_origin_id in sub_entity.point_ids:
                continue
            sub_integral_key = (entity.dim - 1, *sub_entity.point_ids)
            integrals[integral_key][*monomial] += integrals[sub_integral_key][*monomial] * dist(sub_entity, point_origin)

        for j in range(DIM):
            gradient_monomial = np.copy(monomial)
            if gradient_monomial[j] > 0:
                gradient_monomial[j] -= 1
                integrals[integral_key][*monomial] += monomial[j] * point_origin[j] * integrals[integral_key][*gradient_monomial]
            # else: gradient of 1 is 0, add nothing
        integrals[integral_key][*monomial] /= entity.dim + sum(monomial)
        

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
            self.sub_entities.append(EdgeEntity(vertexes, (face[i], face[i+1])))
        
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

# TODO: define entities
tetra_1 = VolumeEntity(
    [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
    [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)]
)
tetra_2 = VolumeEntity(
    [(10, 10, 10), (11, 10, 10), (10, 11, 10), (10, 10, 11)],
    [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)]
)
tetra_3 = VolumeEntity(
    [(-1, -1, -1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)],
    [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)]
)
hexa_1 = VolumeEntity(
    [
     (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 
     (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)
    ],
    [
     (0, 1, 4, 2), (0, 2, 5, 4), (0, 3, 6, 1), 
     (7, 6, 3, 5), (7, 5, 2, 4), (7, 4, 1, 6)
    ]  
)

deg = 4

t0 = time.time()
I = {}
compute_integrals(tetra_3, deg, I)
dt = time.time() - t0
print("Elapsed: ", dt)

for i in range(deg+1):
    for j in range(deg+1):
        for k in range(deg+1):
            print(i, j, k, I[(3, 0, 1, 2, 3)][i][j][k])


















