# Numerical Quadrature

## n-dimensional Hexahedra

- Quadrature on reference element $[-1, 1]^n$.
- Tensor product of Gauss-Legendre or Gauss-Lobatto.
- Can exploit the vectorization trick in matrix-free to minimize computations:
$$\text{vec}(AXB) = (B^\top \otimes A)\text{vec}(X)$$

### Computations of the points and weights
- The coefficient of the polynomials are computed **exactly** by using `mpq_class` (a class that represent a fraction in arbitrary precision implemented in [GNU GMP](https://gmplib.org/))
- Evaluation of the polynomials is done using the `mpf_class` to handle floating point in arbitrary precision (**WARNING:** precision must be set manually, by default it has few bits)
- Nodes and points are computed using Newton's iterations

## n-dimensional Simplex
- Tabulated literature quadrature rules for low order. 
- General rules for high-order.

The tradeoff is that literature quadrature have less quadrature points, thus are cheaper.

### Tabulated
The quality of the formulae is distinguished upon two characteristics:
- Points are all internal
- Weigts are all positive

We focus on **PI** rule, which are the one that have both properties. They may require more points and thus are more costly but they are more stable.

#### A note on the storage

- Different sources consider different reference triangles, thus a tranformation may be needed.
- To diminish the file size, symmetries may be exploited.
- To maintain maximum accuracy in case of change of precision (e.g. `float64_t` to `float128_t`), the literal suffix of the quadrature points should be changed or you should store them as strings (`const char *` to avoid dynamic allocation)

#### Triangle
At the following link may find a [review](https://www.math.unipd.it/~alvise/SETS_CUBATURE_TRIANGLE/rules_triangle.html) of the quadrature rules.

##### Witherden Vincent
- High accuracy (tested for 38 digits)
- PI
- Lacks a formula for degree 4
- Is our main source

*F.D: Witherden, P.E. Vincent. the identification of symmetric quadrature rules for finite element methods". Computers and Mathematics with Applications 69 (2015) 1232-1241.*

##### Papanicolopulos 


- ZHANG CUI LIU (2009):
- XIAO GIMBUTAS (2010):
- 

#### Tetrahedron



### General

- Grundamm-Moller
- https://github.com/eschnett/SimplexQuad.jl
- Silvester
