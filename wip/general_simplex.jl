using LinearAlgebra
using StaticArrays

export TnScheme
"""
    TnScheme

A numerical quadrature scheme. Schemes are created by calling
`grundmann_moeller`, and evaluated with an integration kernel function
by calling `integrate.
"""
struct TnScheme{N,T}
    name::String
    dim::Int
    weights::Vector{T}
    points::Vector{SVector{N,T}}
    degree::Int
    source::Dict
end

export integrate
"""
    integrate(fun, scheme)
    integrate(fun, scheme, vertices::AbstractVector)
    integrate(fun, scheme, vertices::AbstractMatrix)

# Arguments
- `fun`: integrand, should accept an `SVector` as argument
- `scheme`: quadrature scheme
- `vertices`: vertices of the simplex

The vertices need to be passed either as a vector-of-vectors or as a
matrix. In the first case, there need to be `D+1` points with `D`
coordinates each. In the second case, the matrix needs to have size
`D`×`D+1`.

If the vertices are omitted, the function is called with barycentric
coordinates instead.
"""
integrate
@inbounds function integrate(fun, scheme::TnScheme{N,T}) where {N,T}
    @assert N > 0

    ws = scheme.weights
    ps = scheme.points
    @assert length(ws) == length(ps)

    p1 = ps[1]
    R = typeof(ws[1] * fun(p1))

    s = zero(R)
    @simd for i in 1:length(ws)
        w = ws[i]
        p = ps[i]
        s += w * fun(p)
    end

    return s / factorial(N - 1)
end

@inbounds function integrate(fun, scheme::TnScheme{N,T},
                             vertices::SMatrix{D,N,U}) where {N,T,D,U}
    @assert N > 0
    @assert N >= D + 1

    ws = scheme.weights
    ps = scheme.points
    @assert length(ws) == length(ps)

    p1 = ps[1]
    x1 = (vertices * p1)::SVector{D}
    X = typeof(x1)
    R = typeof(ws[1] * fun(x1))

    s = zero(R)
    @simd for i in 1:length(ws)
        w = ws[i]
        p = ps[i]
        x = vertices * p
        s += w * fun(x)
    end

    # If `U` is an integer type, then Linearalgebra.det converts to
    # floating-point values; we might want a different type
    vol = R(calc_vol(vertices)) / factorial(N - 1)
    return vol * s
end
function integrate(fun, scheme::TnScheme, vertices::SMatrix)
    return error("Wrong dimension for vertices matrix")
end
@inbounds function integrate(fun, scheme::TnScheme{N,T},
                             vertices::SVector{N,SVector{D,U}}) where {N,T,D,U}
    return integrate(fun, scheme,
                     SMatrix{D,N,U}(vertices[n][d] for d in 1:D, n in 1:N))
end
function integrate(fun, scheme, vertices::SVector{N,<:SVector}) where {N}
    return error("Wrong dimension for vertices array")
end
function integrate(kernel, scheme::TnScheme{N},
                   vertices::AbstractVector) where {N}
    @assert length(vertices) == N
    @assert N > 0
    D = length(vertices[1])
    @assert N >= D + 1
    vertices′ = SVector{N}(map(SVector{D}, vertices))
    return integrate(kernel, scheme, vertices′)
end
function integrate(kernel, scheme::TnScheme{N},
                   vertices::AbstractMatrix) where {N}
    @assert size(vertices, 1) == N
    @assert N > 0
    D = size(vertices, 2)
    @assert N >= D + 1
    vertices′ = SMatrix{N,D}(vertices)'
    return integrate(kernel, scheme, vertices′)
end

@inbounds function calc_vol(vertices::SMatrix{D,N,T}) where {D,N,T}
    @assert N == D + 1
    X = SMatrix{D,D,T}(vertices[i, j + 1] - vertices[i, 1]
                       for i in 1:D, j in 1:D)
    vol = det(X)
    return vol
end

################################################################################

const source = Dict(:authors => ["A. Grundmann", "H. M. Möller"],
                    :title => "Invariant integration formulas for the n-simplex by combinatorial methods",
                    :journal => "SIAM J. Numer. Anal.", :volume => "15",
                    :year => "1978", :pages => "282-290",
                    :url => "https://doi.org/10.1137/0715019")

export grundmann_moeller
"""
    grundmann_moeller(::Type{T}, ::Val{D}, degree)

# Arguments
- `T`: desired floating point type
- `D`: dimension
- `degree`: desired polynomial degree of accuracy (must be odd)
"""
function grundmann_moeller(::Type{T}, ::Val{D}, degree::Int) where {T,D}
    D::Int
    @assert degree ≥ 0
    @assert isodd(degree)

    N = D + 1

    order = (degree - 1) ÷ 2

    exponents = get_all_exponents(Val(N), order)

    weights = Vector{T}()
    points = Vector{SVector{N,T}}()
    for i in 0:order
        w = T((-1)^i) * big(degree + D - 2 * i)^degree / (big(2)^(2 * order) *
             factorial(big(i)) *
             factorial(big(degree + D - i)))
        for part in exponents[order - i + 1]
            push!(weights, w)
            push!(points, map(p -> T(2 * p + 1) / (degree + D - 2 * i), part))
        end
    end
    weights /= sum(weights)

    name = "Grundmann-Möller(dim=$D, $degree)"
    return TnScheme{N,T}(name, D, weights, points, degree, source)
end

"""
Get all exponent combinations of dimension `dim` and maximum degree
`max_degree`. This method is actually meant for evaluating all
polynomials with these exponents. This problem is similar to the
weak_compositions, e.g.,
<https://stackoverflow.com/a/36748940/353337>. The solution here,
however, only ever adds 1, making it better suited for a possible
extension with actual polynomial evaluation.
"""
function get_all_exponents(::Val{D}, max_degree::Int) where {D}
    # Initialization, level 0
    exponents = [SVector{D,Int}(0 for d in 1:D)]

    all_exponents = Vector{SVector{D,Int}}[]
    push!(all_exponents, exponents)
    for _ in 1:max_degree
        exponents = augment(exponents)
        push!(all_exponents, exponents)
    end

    return all_exponents::Vector{Vector{SVector{D,Int}}}
end

"""
This function takes the values and exponents of a given monomial
level, e.g., [(1,0,0), (0,1,0), (0,0,1)], and augments them by one
level, i.e., [(2,0,0), (1,1,0), (1,0,1), (0,2,0), (0,1,1), (0,0,2)].
The method works for all dimensions and is based on the observation
that the augmentation can happen by
    1. adding 1 to all exponents from the previous level (i.e.,
       multiplication with x[0]),
    2. adding 1 to the second exponent of all exponent tuples where
       ex[0]==0 (i.e., multiplication with x[1]),
    3. adding 1 to the third exponent of all exponent tuples where
       ex[0]==0, ex[1]=0 (i.e., multiplication with x[2]),
etc. The function call is recursive.
"""
function augment(exponents::Vector{SVector{D,Int}}) where {D}
    if length(exponents) == 0 || D == 0
        return Vector{SVector{D,Int}}()
    end

    idx_leading_zero = [k for k in 1:length(exponents) if exponents[k][1] == 0]
    exponents_with_leading_zero = [popfirst(exponents[k])
                                   for k in idx_leading_zero]

    out1 = augment(exponents_with_leading_zero)
    # increment leading exponent by 1
    out = [SVector(e[1] + 1, popfirst(e)...) for e in exponents]
    append!(out, [SVector(0, e...) for e in out1])

    return out
end

"""
    simplexquad([::Type{T},] N::Int, n::Int)
    simplexquad(N::Int, vert::AbstractMatrix)

Construct Gauss points and weights for an `n`-dimensional simplex
domain with vertices specified by the `n*(n-1)` matrix `vert`, where
each row contains the coordinates `(x1,...,xn)` for a vertex. The
order of the quadrature scheme in each dimension must be the same in
this implementation.

# Arguments
- `N`: Number of quadrature points
- `T`: Return type (defaults to Float64)
- `n`: Number of dimensions
- `vert`: matrix of simplex vertex coordinates

# Result
- `X`: Matrix of quadrature points, where each row contains the
  coordinates for a point
- `W`: Array of quadrature weights

# Sample Usage:

    X, W = simplexquad(n, vert)     # Specify the vertices
    X, W = simplexquad(T, n, dim)   # Specify the dimension and use unit simplex

`X` will be a matrix for which the `j`th column are the grid points in
each coordinate `xj`.

To integrate a function `f`, use e.g.

    sum(W[i] * f(X[i,:]) for i in 1:length(W))

Note: The standard `n`-dimensional simplex has vertices specified
`vert = diagm(n+1, n, ones(n))
"""
simplexquad

function simplexquad(::Type{T}, N::Int, n::Int) where {T}
    m = n + 1
    vert = diagm(m, n, ones(T, n))
    return simplexquad(N, vert)
end
simplexquad(N::Int, n::Int) = simplexquad(float(Int), N, n)

function simplexquad(N::Int, vert::AbstractMatrix{T}) where {T}
    N <= 0 && @error "Number of Gauss points must be a natural number"

    m, n = size(vert)
    m != n + 1 &&
        @error "The matrix of vertices must have n+1 rows and n columns"

    Nn = N^n
    if n == 1
        # The 1-D simplex is only an interval
        q, w = rquad(T, N, 0)
        len = diff(vert; dims = 1)
        X = vert[1] .+ len[1] * q
        W = abs.(len[1]) * w
        X = reshape(X, :, 1)
    else
        # Find quadrature rules for higher dimensional domains
        q = Array{Vector}(undef, n)
        w = Array{Vector}(undef, n)
        for k in 1:n
            q[k], w[k] = rquad(T, N, n - k)
        end
        Q = ndgrid(q...)
        q = reshape(cat(Q...; dims = n), Nn, n)
        W = ndgrid(w...)
        w = reshape(cat(W...; dims = n), Nn, n)
        map = zeros(T, m, m) + I
        map[2:m, 1] .= -1
        c = map * vert
        W = abs(det(c[2:m, :])) * prod(w; dims = 2)
        qp = cumprod(q; dims = 2)
        e = ones(T, Nn, 1)
        X = [e [(1 .- q[:, 1:(n - 1)]) e] .* [e qp[:, 1:(n - 2)] qp[:, n]]] * c
        @assert size(W, 2) == 1
        W = reshape(W, :)
    end

    X::Matrix{T}
    @assert size(X, 2) == n
    W::Vector{T}
    @assert length(W) == size(X, 1)
    return X, W
end

function rquad(::Type{T}, N::Int, k::Int) where {T}
    k1 = k + 1
    k2 = k + 2

    n = collect(1:N)'
    nnk = 2 * n .+ k
    A = [T(k) / k2 repeat([T(k^2)], 1, N) ./ (nnk .* (nnk .+ 2))]

    n = collect(2:N)'
    nnk = nnk[n]
    B1 = T(4) * k1 / (k2 * k2 * (k + 3))

    nk = n .+ k
    nnk2 = nnk .* nnk
    B = T(4) * (n .* nk) .^ 2 ./ (nnk2 .* nnk2 - nnk2)

    ab = [A' [T(2^k1) / k1; B1; B']]
    s = sqrt.(ab[2:N, 2])
    X, V = eigen(SymTridiagonal(ab[1:N, 1], s))
    I = sortperm(X)
    X = X[I]
    x = (X .+ 1) / 2
    w = (T(1) / 2)^k1 * ab[1, 2] * V[1, I] .^ 2

    x::Vector{T}
    @assert length(x) == N
    w::Vector{T}
    @assert length(w) == N
    return x, w
end

# These functions were formerly a part of Julia. License is MIT:
# https://julialang.org/license

ndgrid(v::AbstractVector) = copy(v)

function ndgrid(v1::AbstractVector{T}, v2::AbstractVector{T}) where {T}
    m, n = length(v1), length(v2)
    v1 = reshape(v1, m, 1)
    v2 = reshape(v2, 1, n)
    return (repeat(v1, 1, n), repeat(v2, m, 1))
end

function ndgrid_fill(a, v, s, snext)
    return for j in 1:length(a)
        a[j] = v[div(rem(j - 1, snext), s) + 1]
    end
end

function ndgrid(vs::AbstractVector{T}...) where {T}
    n = length(vs)
    sz = map(length, vs)
    out = ntuple(i -> Array{T}(undef, sz), n)
    s = 1
    for i in 1:n
        a = out[i]::Array
        v = vs[i]
        snext = s * size(a, i)
        ndgrid_fill(a, v, s, snext)
        s = snext
    end
    return out
end


for n in 1:2:61
  scheme = grundmann_moeller(Float64, Val(3), n)
  println(n, " ", length(scheme.weights))
end