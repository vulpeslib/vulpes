# Numerical Quadrature

There are two main approaches to numerical quadrature. 
1. The classical one that employs quadrature nodes and weights choosen in suitable points of a reference shape (a n-simplex or a hypercube). This requires sub-tesselation of the domain if it is not a transformation of a reference shape. 
2. A quadrature free approach that integrates exactly monomials in any polytopal domain.

## n-dimensional hypercube

- Quadrature on reference element \f$[-1, 1]^n\f$.
- Tensor product of [Gauss-Legendre](https://en.wikipedia.org/wiki/Gauss%E2%80%93Legendre_quadrature) or [Gauss-Lobatto](https://en.wikipedia.org/wiki/Gaussian_quadrature#Gauss%E2%80%93Lobatto_rules).
- Can exploit the vectorization trick in matrix-free to minimize computations:
\f[\textnormal{vec}(AXB) = (B^\top \otimes A)\textnormal{vec}(X)\f]

### Computations of the points and weights
- The coefficient of the polynomials are computed **exactly** by using `mpq_class` (a class that represent a fraction in arbitrary precision implemented in [GNU GMP](https://gmplib.org/)) using the recursive formula of [Legendre polynomials](https://en.wikipedia.org/wiki/Legendre_polynomials) (Bonnet’s recursion formula) 
- Evaluation of the polynomials is done using the `mpf_class` to handle floating point in arbitrary precision (**WARNING:** precision must be set manually, by default it has few bits)
- Nodes and points are computed using Newton's iterations

## n-dimensional simplex
We employ the following strategy:
- Tabulated literature quadrature rules for low order. 
- General rules for high-order.

The tradeoff is that literature quadrature have less quadrature points, thus are cheaper, but (by nature) less general.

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
At the following links you may find a review of the quadrature rules
- [Alvise Sommariva web page](http://web.archive.org/web/20240415021756/https://www.math.unipd.it/~alvise/SETS_CUBATURE_TRIANGLE/rules_triangle.html)
- [quad-py legacy](https://github.com/MatteoCaldana/legacy-quadpy)

We mainly use the Witherden-Vincent rules due to their high numerical precision. 

##### Witherden Vincent
Values are computed using [Polyquad](https://github.com/MatteoCaldana/Polyquad).
Tables are available as supplementary data to the paper [link](https://ars.els-cdn.com/content/image/1-s2.0-S0898122115001224-mmc1.zip).
All the rules are PI.

We tested them with all the monomials, they are accurate up to 38 digits.

*F.D: Witherden, P.E. Vincent. the identification of symmetric quadrature rules for finite element methods'. Computers and Mathematics with Applications 69 (2015) 1232-1241. [DOI 10.1016/j.camwa.2015.03.017](https://doi.org/10.1016/j.camwa.2015.03.017)*

##### Hillion
Since the Witherden-Vincent rules lack a formula of order three, for this specific case we use the (internal) Hillion rule. To ensure the best accuracy we apply few iterations of gradient descent in arbitrary precision to the rule (the loss function is the error on the integrations of the monomials, symmetry of the formula is preserved).

*P. Hillion, 'Numerical Integration on a Triangle', International Journal for Numerical Methods in Engineering, Vol. 11, (1977), pp.797-815.*

#### Tetrahedron
For the tetrahedron we employ the Jaśkowiec-Sukumar rules up to degree 20.

*Jaśkowiec, Jan, and N. Sukumar. 'High‐order cubature rules for tetrahedra.' International Journal for Numerical Methods in Engineering 121.11 (2020): 2418-2436. [DOI 10.1002/nme.6313](https://doi.org/10.1002/nme.6313)*


### General integration in the n-dimensional simplex
For the generic n-dimensional Simplex we adopt the Grundamm-Moller formula. Used also in [MFEM](https://github.com/mfem/mfem/blob/master/fem/intrules.hpp).

*A. Grundmann, H. M. Möller, 'Invariant integration formulas for the n-simplex by combinatorial methods', SIAM J. Numer. Anal. 15, 282-290 (1978), [DOI 10.1137/0715019](https://doi.org/10.1137/0715019).*

Other options (not implemented) include the mapping of the Gauss formula on the triangle by means of the Duffy transformation (which is sub-optimal) or the Silvester formula.

*Silvester, P. 'Symmetric quadrature formulae for simplexes.' Mathematics of Computation 24.109 (1970): 95-100, [DOI 10.1090/S0025-5718-1970-0258283-6]( https://doi.org/10.1090/S0025-5718-1970-0258283-6).*

## Quadrature-free
We employ the generalized Stokes theorem to integrate monomials on an arbitrary polytope. Implementations details in 2D and 3D are sligthly different and employ various tricks to be efficient.

References:
- Chin, Eric B., Jean B. Lasserre, and N. Sukumar. 'Numerical integration of homogeneous functions on convex and nonconvex polygons and polyhedra.' Computational Mechanics 56 (2015): 967-981.
- Antonietti, Paola F., Paul Houston, and Giorgio Pennesi. 'Fast numerical integration on polytopic meshes with applications to discontinuous Galerkin finite element methods.' Journal of Scientific Computing 77.3 (2018): 1339-1370.
- Chin, Eric B., and N. Sukumar. 'An efficient method to integrate polynomials over polytopes and curved solids.' Computer Aided Geometric Design 82 (2020): 101914.
- Radley, Thomas J., Paul Houston, and Matthew E. Hubbard. 'Quadrature-free polytopic discontinuous Galerkin methods for transport problems.' arXiv preprint arXiv:2310.10406 (2023).