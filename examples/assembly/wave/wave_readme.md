 # Wave Equation (2D, DG + Leapfrog)

 Author: Francesco Daniele, Matteo Caldana, Nicola De March, Pedro Peixoto

 Numerical Analysis for Partial Differential Equations Project: "Waves and their Boundaries"

 Students: Francesco Barrale, Andrea Cassarà, Samuele Vincenzo Angelone.
 
 Tutors: Pedro Peixoto, Paola Francesca Antonietti

 ---

 ## 1. Governing Equation

 This README describes the 2D wave case on the unit domain $[0,1]^2$.

 We solve the wave equation with propagation speed $c$:

 $$\partial_{tt} u - c^2\,\Delta u = f(x,t), \qquad (x,t) \in \Omega \times (0,T],$$

 with initial conditions:

 $$u(x,0) = u_{\text{exact}}(x,0), \qquad \partial_t u(x,0) = v_{\text{exact}}(x,0),$$

 and with boundary conditions prescribed on the boundary $\partial\Omega$.

 ### 1.1 Dirichlet boundary conditions

 On a Dirichlet boundary $\Gamma_D \subseteq \partial\Omega$, the value of
 the solution is prescribed:

 $$u = g_D(x,t) \qquad \text{on } \Gamma_D \times (0,T].$$

 In the homogeneous case, $g_D = 0$.

 ### 1.2 Neumann boundary conditions

 On a Neumann boundary $\Gamma_N \subseteq \partial\Omega$, the normal
 derivative is prescribed. The wave example uses the normal derivative as
 boundary data:

 $$\frac{\partial u}{\partial n} = g_N(x,t) \qquad \text{on } \Gamma_N \times (0,T].$$

 where $n$ is the outward unit normal. The homogeneous Neumann
 condition is obtained with $g_N = 0$. Thus, the corresponding physical
 flux in the weak form is $c^2 g_N$.

 ### 1.3 Biperiodic boundary conditions

 For a biperiodic domain $\Omega = [0,1]^2$, opposite faces are identified.
 The solution and its normal flux match across each pair of opposite faces:

 $$u(0,y,t) = u(1,y,t), \qquad
   \partial_x u(0,y,t) = \partial_x u(1,y,t),$$

 $$u(x,0,t) = u(x,1,t), \qquad
   \partial_y u(x,0,t) = \partial_y u(x,1,t).$$

 In practice, the periodic mesh connects opposite faces, so they are treated
 as interior faces by the DG assembly and no boundary penalty is added.

 ### 1.4 Mixed boundary conditions

 Mixed boundary conditions assign different types to disjoint portions of the
 boundary:

 $$\partial\Omega = \Gamma_D \cup \Gamma_N \cup \Gamma_P,$$

 where Dirichlet, Neumann and periodic conditions are applied on $\Gamma_D$,
 $\Gamma_N$ and $\Gamma_P$, respectively. The implementation determines the
 condition face by face. For example, `ndnd` means Neumann on the bottom and
 top faces and Dirichlet on the right and left faces; in the order bottom,
 right, top, left.

 The boundary-face encoding used by the wave example is:

 | Character | Boundary condition |
 |-----------|--------------------|
 | `d` | Dirichlet |
 | `n` | Neumann |
 | `p` | Periodic |

 Thus, `dddd`, `nnnn` and `pppp` describe fully Dirichlet, fully Neumann and
 biperiodic configurations, respectively. For periodic directions, the
 opposite faces must be specified consistently. For circular or polygonal meshes it is only possible to choose either `nnnn` or `dddd`

 **Note:** the repository provides only the 2D case for this example; the 3D case is not supported here.

 ---

 ## 2. DG Weak Form

 The spatial discretization uses the symmetric interior penalty Galerkin
 (SIPG) method. Let $\mathcal{T}_h$ be the mesh and let

 $$V_h = \{v_h \in L^2(\Omega):
 v_h|_K \in \mathbb{P}_p(K)\ \text{for every } K \in \mathcal{T}_h\}$$

 be the discontinuous finite element space. The unknown is represented by the
 vector $U_h(t)$ of the degrees of freedom of $u_h(t)$. The semi-discrete
 problem is

 $$M\,\ddot{U}_h(t) + c^2 A_{\mathrm{DG}} U_h(t) = f_h(t).$$

 Here $M$ is the mass matrix, $A_{\mathrm{DG}}$ is the SIPG matrix for the
 spatial operator $-\Delta$, and $f_h(t)$ is the discrete load vector containing
 the volume forcing and the non-homogeneous boundary data. In variational form,
 for every $v_h \in V_h$,

 $$m(\ddot u_h,v_h) + c^2 a_{\mathrm{DG}}(u_h,v_h)
 = f_h(v_h;t),$$

 where $m$ is the mass bilinear form, $a_{\mathrm{DG}}$ is assembled from cell
 and face contributions, and $f_h(v_h;t)$ is the action of the load vector
 $f_h(t)$ on the test function.

 More explicitly, the SIPG bilinear form is decomposed as

 $$a_{\mathrm{DG}}(u_h,v_h) = a_{\mathrm{vol}}(u_h,v_h)
 + \sum_{e\in\mathcal{E}_h^{\mathrm{int}}}a_{\mathrm{int},e}(u_h,v_h)
 + \sum_{e\in\mathcal{E}_h^D}a_{D,e}(u_h,v_h).$$

 Here $\mathcal{E}_h^{\mathrm{int}}$ contains ordinary interior faces and
 periodic face pairings, while $\mathcal{E}_h^D$ contains Dirichlet boundary
 faces. Neumann faces do not contribute to $a_{\mathrm{DG}}$: they enter only
 through the load functional. Consequently, $a_{\mathrm{DG}}$ contains the
 spatial operator and the penalty terms, but not the factor $c^2$; that factor
 multiplies the complete bilinear form in the semi-discrete equation.

 ### 2.1 Meaning of the terms

 The mass bilinear form is

 $$m(u_h,v_h) = \sum_{K\in\mathcal{T}_h}
 \int_K u_h v_h\,dK.$$

 It multiplies the acceleration and gives the matrix $M$. The volume part of
 the spatial bilinear form is

 $$a_{\mathrm{vol}}(u_h,v_h) = \sum_{K\in\mathcal{T}_h}
 \int_K \nabla u_h\cdot\nabla v_h\,dK.$$

 It is the element-wise contribution of $-\Delta u_h$. Since the finite
 element functions are discontinuous across element interfaces, additional
 face terms are needed to couple neighboring cells and to impose boundary
 conditions weakly.

 For an interior face $e=K^-\cap K^+$, let $n^-$ and $n^+$ be the outward
 normals and define

 $$\{\!\{\nabla u\}\!\} = \tfrac12(\nabla u^-+\nabla u^+),
 \qquad [\![u]\!] = u^-n^-+u^+n^+.$$

 The SIPG interface contribution is

 $$a_{\mathrm{int}}(u_h,v_h) = -\int_e
 \{\!\{\nabla u_h\}\!\}\cdot[\![v_h]\!]\,dA
 -\int_e \{\!\{\nabla v_h\}\!\}\cdot[\![u_h]\!]\,dA
 +\int_e \gamma[\![u_h]\!]\cdot[\![v_h]\!]\,dA.$$

 The first two terms are the consistency terms. The last term is the penalty
 term: it controls jumps of the discrete solution and provides stability.

 ### 2.2 Boundary-condition contributions

 The boundary terms depend on the type of each face. The same face-by-face
 classification is used for mixed configurations.

 **Dirichlet faces.** On $\Gamma_D$, $u=g_D$, the SIPG contribution is

 $$a_D(u_h,v_h) = \int_{\Gamma_D}
 \left(-\partial_n u_h\,v_h - \partial_n v_h\,u_h
 + \gamma u_hv_h\right)\,dA,$$

 and the prescribed data contribute

 $$f_D(v_h;t) = c^2\int_{\Gamma_D}
 g_D\left(\gamma v_h-\partial_n v_h\right)\,dA.$$

 Thus Dirichlet data are imposed weakly; no degrees of freedom are directly
 eliminated. For homogeneous Dirichlet data, $g_D=0$ and the right-hand-side
 contribution vanishes.

 **Neumann faces.** On $\Gamma_N$, the normal flux is prescribed. Writing the
 data exposed by the wave test cases as the normal derivative,
 $g_N=\partial_n u$, the contribution in the semi-discrete equation is
 only

 $$f_N(v_h;t) = c^2\int_{\Gamma_N} g_N v_h\,dA.$$

 No Dirichlet consistency or penalty term is added on a Neumann face. For
 homogeneous Neumann data, $g_N=0$.

 **Biperiodic faces.** Opposite boundary faces are identified by the periodic
 mesh. They are treated as interior faces, so the jump, average and penalty
 terms are those of $a_{\mathrm{int}}$ and no external boundary term is added.

 **Mixed faces.** If the boundary is decomposed as

 $$\partial\Omega = \Gamma_D\cup\Gamma_N\cup\Gamma_P,$$

 the contribution on each face is selected according to whether that face
 belongs to $\Gamma_D$, $\Gamma_N$ or the periodic pairing $\Gamma_P$.
 Consequently, the global right-hand side is

 $$f_h(v_h;t) = \sum_{K\in\mathcal{T}_h}\int_K f v_h\,dK
 + f_D(v_h;t)+f_N(v_h;t).$$

 Thus, with the convention used by the test cases,

 $$f_h(v_h;t) = \sum_{K\in\mathcal{T}_h}\int_K f v_h\,dK
 + c^2\int_{\Gamma_D}g_D\left(\gamma v_h-\partial_n v_h\right)\,dA
 + c^2\int_{\Gamma_N}g_Nv_h\,dA.$$

 The volume forcing is not multiplied by $c^2$: it is already the physical
 forcing $f=u_{tt}-c^2\Delta u$ associated with the manufactured solution.

 The penalty coefficient used by the example is

 $$\gamma = \gamma_0\frac{p^2}{h_K}, \qquad \gamma_0=10,$$

 and is active on interior and Dirichlet faces only.

 ### 2.3 Initial conditions and time discretization

 The initial displacement and velocity are projected onto $V_h$ using the
 mass matrix:

 $$[M U_h^0]_i = \int_\Omega u_{\mathrm{exact}}(x,0)\,\phi_i(x)\,dx,$$
 $$[M V_h^0]_i = \int_\Omega v_{\mathrm{exact}}(x,0)\,\phi_i(x)\,dx.$$

 With $V_h=\dot U_h$, the semi-discrete system can be written as

 $$M\dot V_h = L U_h + f_h(t), \qquad L=-c^2A_{\mathrm{DG}}.$$

 The code passes this operator $L$ to `timeintegration::LeapfrogSolver`.
 For a time step $\Delta t$, denote by $U^n$, $V^n$ and $f_h^n$ the numerical
 displacement, velocity and load vector at $t_n$. The first Leapfrog equation
 computes $U^{n+1}$ from

 $$M U^{n+1} =
 \left(M+\frac{\Delta t^2}{2}L\right)U^n
 +\Delta t\,M V^n +\frac{\Delta t^2}{2}f_h^n.$$

 The solver stores the momentum-like vector $W_h=M V_h$. It is updated by
 the centered rule

 $$M V^{n+1} = M V^n + \frac{\Delta t}{2}
 \left[L(U^n+U^{n+1})+f_h^n+f_h^{n+1}\right].$$

 Equivalently, the update for the velocity itself is

 $$V^{n+1} = V^n + \frac{\Delta t}{2}M^{-1}
 \left[L(U^n+U^{n+1})+f_h^n+f_h^{n+1}\right].$$

 The method is explicit with respect to the spatial operator in the update
 conceptually, but because the mass matrix is not diagonal in the modal DG
 representation, each displacement step requires the linear solve with $M$.
 It is second-order accurate in time and uses the forcing at both endpoints of
 the time interval.

 ---

 ## 3. Manufactured Solutions

 ### 3.1 Test case 1

 $$u_{\mathrm{ex}}(x,y,t)=\cos\bigl(2\pi(x+y-\sqrt{2}\,t)\bigr).$$

 $$v_{\mathrm{ex}}(x,y,t)=2\pi\sqrt{2}\,\sin\bigl(2\pi(x+y-\sqrt{2}\,t)\bigr).$$

 $$f(x,y,t)=0.$$

 $$\mathrm{BC}=\texttt{pppp}.$$

 $$u_0(x,y)=\cos\bigl(2\pi(x+y)\bigr), \qquad
 v_0(x,y)=2\pi\sqrt{2}\,\sin\bigl(2\pi(x+y)\bigr).$$

 ### 3.2 Test case 2

 $$u_{\mathrm{ex}}(x,y,t)=\cos(2\pi x)\cos(2\pi y)\cos(2\pi t).$$

 $$v_{\mathrm{ex}}(x,y,t)=-2\pi\cos(2\pi x)\cos(2\pi y)\sin(2\pi t).$$

 $$f(x,y,t)=4\pi^2\cos(2\pi x)\cos(2\pi y)\cos(2\pi t).$$

 $$\mathrm{BC}=\texttt{pppp}.$$

 $$u_0(x,y)=\cos(2\pi x)\cos(2\pi y), \qquad v_0(x,y)=0.$$

 ### 3.3 Test case 3

 $$u_{\mathrm{ex}}(x,y,t)=\sin\bigl(2\pi(x+y-2t)\bigr).$$

 $$v_{\mathrm{ex}}(x,y,t)=-4\pi\cos\bigl(2\pi(x+y-2t)\bigr).$$

 $$f(x,y,t)=-8\pi^2\sin\bigl(2\pi(x+y-2t)\bigr).$$

 $$\mathrm{BC}=\texttt{pppp}.$$

 $$u_0(x,y)=\sin\bigl(2\pi(x+y)\bigr), \qquad
 v_0(x,y)=-4\pi\cos\bigl(2\pi(x+y)\bigr).$$

 ### 3.4 Test case 4

 $$u_{\mathrm{ex}}(x,y,t)=\bigl(\sin(2\pi x)+\cos(4\pi y)\bigr)(1+t^2).$$

 $$v_{\mathrm{ex}}(x,y,t)=2t\bigl(\sin(2\pi x)+\cos(4\pi y)\bigr).$$

 $$f(x,y,t)=2\bigl(\sin(2\pi x)+\cos(4\pi y)\bigr)
 +4\pi^2(1+t^2)\bigl(\sin(2\pi x)+4\cos(4\pi y)\bigr).$$

 $$\mathrm{BC}=\texttt{pppp}.$$

 $$u_0(x,y)=\sin(2\pi x)+\cos(4\pi y), \qquad v_0(x,y)=0.$$

 ### 3.5 Test case 5

 $$u_{\mathrm{ex}}(x,y,t)=\cos(2\pi x)\sin(4\pi y)\cos(2\pi t)
 +\sin(4\pi x)\cos(2\pi y)\sin(2\pi t).$$

 $$v_{\mathrm{ex}}(x,y,t)=-2\pi\cos(2\pi x)\sin(4\pi y)\sin(2\pi t)
 +2\pi\sin(4\pi x)\cos(2\pi y)\cos(2\pi t).$$

 $$f(x,y,t)=16\pi^2\bigl(\cos(2\pi x)\sin(4\pi y)\cos(2\pi t)
 +\sin(4\pi x)\cos(2\pi y)\sin(2\pi t)\bigr).$$

 $$\mathrm{BC}=\texttt{pppp}.$$

 $$u_0(x,y)=\cos(2\pi x)\sin(4\pi y), \qquad
 v_0(x,y)=2\pi\sin(4\pi x)\cos(2\pi y).$$

 ### 3.6 Test case 6

 $$u_{\mathrm{ex}}(x,y,t)=\bigl(\sin(2\pi x)+\cos(4\pi y)+x+2y\bigr)(1+t^2).$$

 $$v_{\mathrm{ex}}(x,y,t)=2t\bigl(\sin(2\pi x)+\cos(4\pi y)+x+2y\bigr).$$

 $$f(x,y,t)=2\bigl(\sin(2\pi x)+\cos(4\pi y)+x+2y\bigr)
 +4\pi^2(1+t^2)\bigl(\sin(2\pi x)+4\cos(4\pi y)\bigr).$$

 $$\mathrm{BC}=\texttt{dddd}, \qquad
 g_D(x,y,t)=\bigl(\sin(2\pi x)+\cos(4\pi y)+x+2y\bigr)(1+t^2).$$

 $$u_0(x,y)=\sin(2\pi x)+\cos(4\pi y)+x+2y, \qquad v_0(x,y)=0.$$

 ### 3.7 Test case 7

 $$u_{\mathrm{ex}}(x,y,t)=\sin(\pi x)\sin(\pi y)(1+t^2).$$

 $$v_{\mathrm{ex}}(x,y,t)=2t\sin(\pi x)\sin(\pi y).$$

 $$f(x,y,t)=2\sin(\pi x)\sin(\pi y)
 +2\pi^2(1+t^2)\sin(\pi x)\sin(\pi y).$$

 $$\mathrm{BC}=\texttt{dddd}, \qquad g_D(x,y,t)=0.$$

 $$u_0(x,y)=\sin(\pi x)\sin(\pi y), \qquad v_0(x,y)=0.$$

 ### 3.8 Test case 8

 $$u_{\mathrm{ex}}(x,y,t)=\cos(\pi x)\cos(\pi y)(1+t^2).$$

 $$v_{\mathrm{ex}}(x,y,t)=2t\cos(\pi x)\cos(\pi y).$$

 $$f(x,y,t)=2\cos(\pi x)\cos(\pi y)
 +2\pi^2(1+t^2)\cos(\pi x)\cos(\pi y).$$

 $$\mathrm{BC}=\texttt{nnnn}, \qquad g_N(x,y,t)=0.$$

 $$u_0(x,y)=\cos(\pi x)\cos(\pi y), \qquad v_0(x,y)=0.$$

 ### 3.9 Test case 9

 $$u_{\mathrm{ex}}(x,y,t)=\bigl(\cos(\pi x)+\cos(\pi y)+x^2+y^2\bigr)(1+t^2).$$

 $$v_{\mathrm{ex}}(x,y,t)=2t\bigl(\cos(\pi x)+\cos(\pi y)+x^2+y^2\bigr).$$

 $$f(x,y,t)=2\bigl(\cos(\pi x)+\cos(\pi y)+x^2+y^2\bigr)
 +\bigl(\pi^2(\cos(\pi x)+\cos(\pi y))-4\bigr)(1+t^2).$$

 $$\mathrm{BC}=\texttt{nnnn},$$

 $$g_N(x,y,t)=\begin{cases}
 (-\pi\sin(\pi x)+2x)(1+t^2), & x=1,\\
 -(-\pi\sin(\pi x)+2x)(1+t^2), & x=0,\\
 (-\pi\sin(\pi y)+2y)(1+t^2), & y=1,\\
 -(-\pi\sin(\pi y)+2y)(1+t^2), & y=0,\\
 0, & \text{otherwise.}
 \end{cases}$$

 $$u_0(x,y)=\cos(\pi x)+\cos(\pi y)+x^2+y^2, \qquad v_0(x,y)=0.$$

 ### 3.10 Test case 10

 $$u_{\mathrm{ex}}(x,y,t)=\sin(\pi x)\cos(\pi y)(1+t^2).$$

 $$v_{\mathrm{ex}}(x,y,t)=2t\sin(\pi x)\cos(\pi y).$$

 $$f(x,y,t)=2\sin(\pi x)\cos(\pi y)
 +2\pi^2(1+t^2)\sin(\pi x)\cos(\pi y).$$

 $$\mathrm{BC}=\texttt{ndnd}, \qquad g_D(x,y,t)=0, \qquad g_N(x,y,t)=0.$$

 $$u_0(x,y)=\sin(\pi x)\cos(\pi y), \qquad v_0(x,y)=0.$$

 ### 3.11 Test case 11

 $$u_{\mathrm{ex}}(x,y,t)=(x^2+y^2)(1+t).$$

 $$v_{\mathrm{ex}}(x,y,t)=x^2+y^2.$$

 $$f(x,y,t)=-4(1+t).$$

 $$\mathrm{BC}=\texttt{dddd}, \qquad g_D(x,y,t)=(x^2+y^2)(1+t).$$

 $$u_0(x,y)=x^2+y^2, \qquad v_0(x,y)=x^2+y^2.$$

 ### 3.12 Test case 12

 $$u_{\mathrm{ex}}(x,y,t)=e^{x/2}\cos(y)\cos(t).$$

 $$v_{\mathrm{ex}}(x,y,t)=-e^{x/2}\cos(y)\sin(t).$$

 $$f(x,y,t)=-\frac14e^{x/2}\cos(y)\cos(t).$$

 $$\mathrm{BC}=\texttt{dddd}, \qquad g_D(x,y,t)=e^{x/2}\cos(y)\cos(t).$$

 $$u_0(x,y)=e^{x/2}\cos(y), \qquad v_0(x,y)=0.$$

 ### 3.13 Test case 13

 $$u_{\mathrm{ex}}(x,y,t)=e^{x/2}\cos(y)\cos(t).$$

 $$v_{\mathrm{ex}}(x,y,t)=-e^{x/2}\cos(y)\sin(t).$$

 $$f(x,y,t)=-\frac14e^{x/2}\cos(y)\cos(t).$$

 $$\mathrm{BC}=\texttt{ndnd},$$

 $$g_N(x,y,t)=\begin{cases}
 0, & y=0,\\
 -e^{1/2}\cos(y)\cos(t), & y=1,\\
 0, & \text{otherwise,}
 \end{cases}$$

 $$g_D(x,y,t)=\begin{cases}
 e^{1/2}\cos(y)\cos(t), & x=1,\\
 \cos(y)\cos(t), & x=0.
 \end{cases}$$

 $$u_0(x,y)=e^{x/2}\cos(y), \qquad v_0(x,y)=0.$$

 ### 3.14 Test case 14

 $$u_{\mathrm{ex}}(x,y,t)=\cos\left(\frac{\pi x}{2}\right)\sin(2\pi y)\cos(\omega t),
 \qquad \omega=\sqrt{\frac{\pi^2}{4}+4\pi^2}.$$

 $$v_{\mathrm{ex}}(x,y,t)=-\omega\cos\left(\frac{\pi x}{2}\right)\sin(2\pi y)\sin(\omega t).$$

 $$f(x,y,t)=0.$$

 $$\mathrm{BC}=\texttt{pdpn}, \qquad g_D(x,y,t)=0, \qquad g_N(x,y,t)=0.$$

 $$u_0(x,y)=\cos\left(\frac{\pi x}{2}\right)\sin(2\pi y), \qquad v_0(x,y)=0.$$

 ### 3.15 Test case 15

 $$u_{\mathrm{ex}}(x,y,t)=\sin(2\pi x)\cos(\pi y)\cos(\omega t),
 \qquad \omega=\pi\sqrt{5}.$$

 $$v_{\mathrm{ex}}(x,y,t)=-\omega\sin(2\pi x)\cos(\pi y)\sin(\omega t).$$

 $$f(x,y,t)=0.$$

 $$\mathrm{BC}=\texttt{npnp}, \qquad g_N(x,y,t)=0.$$

 $$u_0(x,y)=\sin(2\pi x)\cos(\pi y), \qquad v_0(x,y)=0.$$

 ### 3.16 Test case 16

 This case is defined on the unit disk with homogeneous Dirichlet boundary
 conditions. Let $r^2=x^2+y^2$ and $s(x,y)=(1-r^2)^2$. The manufactured
 solution is

 $$u_{\mathrm{ex}}(x,y,t)=s(x,y)\cos(2\pi t),$$

 $$v_{\mathrm{ex}}(x,y,t)=-2\pi s(x,y)\sin(2\pi t),$$

 with $\Delta s=-8+16r^2$ and

 $$f(x,y,t)=\left[-4\pi^2s(x,y)-\Delta s(x,y)\right]\cos(2\pi t).$$

 The configuration is

 $$\mathrm{BC}=\texttt{dddd}, \qquad \texttt{mesh\_kind}=\texttt{circle},
 \qquad g_D=0,$$

 and the initial data are

 $$u_0(x,y)=s(x,y), \qquad v_0(x,y)=0.$$

  ### 3.17 Test case 26: Pentagon mesh

 The mesh is a pentagon, this test has the only purpose of visualizing it and check its generation is correct, the solution, velocity and force are 0:

 $$u_{\mathrm{ex}}(x,y,t)\equiv0,$$
 $$u_{\mathrm{ex}}(x,y,t)\equiv0,$$
 $$f(x,y,t)\equiv0.$$


 All four boundaries are closed with homogeneous
 dirichlet conditions, and the simulation uses a poligonal mesh:

 $$\mathrm{BC}=\texttt{nnnn}, \qquad \texttt{mesh\_kind}=\texttt{polygonal}.$$

   ### 3.18 Test case 27: Concave mesh

 The mesh is a concave polygon, the solution, velocity and force are 0:


 $$u_{\mathrm{ex}}(x,y,t)\equiv0,$$
 $$u_{\mathrm{ex}}(x,y,t)\equiv0,$$
 $$f(x,y,t)\equiv0.$$

 The forcing is zero. All four boundaries are closed with homogeneous
 dirichlet conditions, and the simulation uses a poligonal mesh:

 $$\mathrm{BC}=\texttt{nnnn}, \qquad \texttt{mesh\_kind}=\texttt{polygonal}.$$

   ### 3.18 Test case 28: Complex concave mesh

 The mesh is still a concave polygon, more complex than Test case 27, the solution, velocity and force are 0:


 $$u_{\mathrm{ex}}(x,y,t)\equiv0,$$
 $$u_{\mathrm{ex}}(x,y,t)\equiv0,$$
 $$f(x,y,t)\equiv0.$$

 The forcing is zero. All four boundaries are closed with homogeneous
 dirichlet conditions, and the simulation uses a poligonal mesh:

 $$\mathrm{BC}=\texttt{nnnn}, \qquad \texttt{mesh\_kind}=\texttt{polygonal}.$$


  ### 3.19 Test case 29: Quadrilateral standing wave with Dirichlet boundaries 


 $$u_{\mathrm{ex}}(x, y, t) = \sin(\pi x) \sin(\pi y) \cos(\omega t),
 \qquad \omega=2\pi\sqrt{2},
  \qquad c=2$$

 $$v(x, y, t) = -\omega \sin(\pi x) \sin(\pi y) \sin(\omega t)$$

 $$f(x,y,t)=0.$$

 $$\mathrm{BC}=\texttt{dddd}, \qquad g_d(x,y,t)=0, \qquad \texttt{mesh\_kind}=\texttt{quad}.$$

 $$u_0(x,y)=\sin(\pi x) \sin(\pi y), \qquad v_0(x,y)=0.$$

   ### 3.20 Test case 30: Quadrilateral standing wave with Neumann boundaries 


$$u_{\mathrm{ex}}(x, y, t) = \cos(\pi x) \cos(\pi y) \cos(\omega t),
\qquad \omega = 2\pi\sqrt{2},
\qquad c = 2$$

$$v(x, y, t) = -\omega \cos(\pi x) \cos(\pi y) \sin(\omega t)$$

$$f(x,y,t) = 0$$

$$\mathrm{BC} = \texttt{nnnn}, \qquad g_n(x,y,t) = 0, \qquad \texttt{mesh\_kind}=\texttt{quad}$$

$$u_0(x,y) = \cos(\pi x) \cos(\pi y), \qquad v_0(x,y) = 0$$

   ### 3.21 Test case 31: Quadrilateral standing wave with periodic boundaries 


$$u_{\mathrm{ex}}(x, y, t) = \cos(2\pi x) \cos(2\pi y) \cos(\omega t),
\qquad \omega = 4\pi\sqrt{2},
\qquad c = 2$$

$$v(x, y, t) = -\omega \cos(2\pi x) \cos(2\pi y) \sin(\omega t)$$

$$f(x,y,t) = 0$$

$$\mathrm{BC} = \texttt{pppp}, \qquad \texttt{mesh\_kind}=\texttt{periodic}$$

$$u_0(x,y) = \cos(2\pi x) \cos(2\pi y), \qquad v_0(x,y) = 0$$
 ---

 ## 4. Applications

 Test cases 17--24 are application-oriented simulations. Their initial data
 or boundary data define the experiment, rather than a manufactured solution
 with a known closed-form evolution. For these cases, the exact solution
 stored by the code is either only meaningful at $t=0$ or is a dummy function;
 therefore the reported solution errors should not be interpreted as exact
 discretization errors, except for test case 21.

 ### 4.1 Test case 17: Dam break with a Gaussian pulse

 A Gaussian displacement is initially placed at the centre of a square
 domain:

 $$u(x,y,0)=\exp\left(-\frac{(x-0.5)^2+(y-0.5)^2}{2(0.05)^2}\right),
 \qquad v(x,y,0)=0.$$

 The forcing is zero and homogeneous Dirichlet conditions are imposed:

 $$\mathrm{BC}=\texttt{dddd}, \qquad \texttt{mesh\_kind}=\texttt{tria}.$$

 ### 4.2 Test case 18: Two-peak interference

 Two initially stationary Gaussian pulses are placed at $(0.35,0.5)$ and
 $(0.65,0.5)$, with width parameter $\sigma=0.04$:

 $$u(x,y,0)=\sum_{x_0\in\{0.35,0.65\}}
 \exp\left(-\frac{(x-x_0)^2+(y-0.5)^2}{2\sigma^2}\right),
 \qquad v(x,y,0)=0.$$

 The forcing is zero, with homogeneous Dirichlet boundaries on a triangular
 mesh:

 $$\mathrm{BC}=\texttt{dddd}, \qquad \texttt{mesh\_kind}=\texttt{tria}.$$

 ### 4.3 Test case 19: Gaussian pulse with reflecting walls

 A stationary Gaussian pulse with $\sigma=0.05$ is centred at $(0.5,0.5)$:

 $$u(x,y,0)=\exp\left(-\frac{(x-0.5)^2+(y-0.5)^2}{2(0.05)^2}\right),
 \qquad v(x,y,0)=0.$$

 The forcing is zero and homogeneous Neumann conditions model reflecting
 walls:

 $$\mathrm{BC}=\texttt{nnnn}, \qquad \texttt{mesh\_kind}=\texttt{tria}.$$

 ### 4.4 Test case 20: Mixed sloshing configuration

 A stationary Gaussian pulse with $\sigma=0.06$ is centred at $(0.2,0.5)$:

 $$u(x,y,0)=\exp\left(-\frac{(x-0.2)^2+(y-0.5)^2}{2(0.06)^2}\right),
 \qquad v(x,y,0)=0.$$

 The bottom and top boundaries are Dirichlet, while the right and left
 boundaries are Neumann. In the face order bottom, right, top, left,

 $$\mathrm{BC}=\texttt{dndn}, \qquad \texttt{mesh\_kind}=\texttt{tria}.$$

 ### 4.5 Test case 21: Vibrating circular drumhead

 This case uses the axisymmetric fundamental mode of a circular drumhead:

 $$u_{\mathrm{ex}}(r,t)=J_0(k_{01}r)\cos(k_{01}t),
 \qquad k_{01}=2.404825557695773,$$

 where $J_0$ is the Bessel function of the first kind and $k_{01}$ is its
 first positive zero. The boundary is homogeneous Dirichlet:

 $$\mathrm{BC}=\texttt{dddd}, \qquad \texttt{mesh\_kind}=\texttt{circle},
 \qquad f=0.$$

 This is the only application case in this section with a known exact
 time-dependent solution and meaningful exact-solution errors.

 ### 4.6 Test case 22: Boundary-driven standing waves

 The wave is generated by a time-dependent displacement on the left boundary:

 $$g_D(0,y,t)=\sin(2\pi y)\sin(4\pi t).$$

 The other three boundaries are homogeneous Dirichlet, the interior forcing is
 zero, and the initial state is at rest:

 $$\mathrm{BC}=\texttt{dddd}, \qquad \texttt{mesh\_kind}=\texttt{tria},
 \qquad u_0=0, \quad v_0=0.$$

 ### 4.7 Test case 23: Gaussian pulse in a disk

 A Gaussian displacement is initially centred at the origin of the unit disk:

 $$u(x,y,0)=\exp\left(-40(x^2+y^2)\right), \qquad v(x,y,0)=0.$$

 The forcing is zero and the circular boundary is homogeneous Dirichlet:

 $$\mathrm{BC}=\texttt{dddd}, \qquad \texttt{mesh\_kind}=\texttt{circle}.$$

 ### 4.8 Test case 24: Dam break simulation

 The initial displacement is a step profile, with unit height for x<=0.25 and zero height elsewhere:

 $$u(x,y,0)=
 \begin{cases}
 1, & x\leq 0.125,\\
 0, & x>0.125,
 \end{cases}
 \qquad v(x,y,0)=0.$$

 The forcing is zero. All four boundaries are closed with homogeneous
 Neumann conditions, and the simulation uses a triangular mesh:

 $$\mathrm{BC}=\texttt{nnnn}, \qquad \texttt{mesh\_kind}=\texttt{tria}.$$


  ### 4.9 Test case 25: Lake como simulation

 The mesh is shaped like Lake Como, the initial displacement is a gaussian centered in the south-western (Como) branch of the lake:

 $$u(x,y,0)=0.1 \cdot \exp\left( -\frac{(x - x_0)^2 + (y - y_0)^2}{2\sigma^2} \right)
 \qquad v(x,y,0)=0.$$
 where:
 * $x_0 = 1650$
* $y_0 = 4900$
* $\sigma = 400$
 


 The forcing is zero. All four boundaries are closed with homogeneous
 Neumann conditions, and the simulation uses a poligonal mesh:

 $$\mathrm{BC}=\texttt{nnnn}, \qquad \texttt{mesh\_kind}=\texttt{polygonal}.$$

 The shoreline in `vertices_files/Lake_Como_Vertices.geojson` is the polygon
 `Hylak_id` 1274 of [HydroLAKES](https://www.hydrosheds.org/hydrolakes) v1.0,
 unchanged, licensed under
 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): Messager, M.L.,
 Lehner, B., Grill, G., Nedeva, I., Schmitt, O. (2016), Estimating the volume and
 age of water stored in global lakes using a geo-statistical approach, Nature
 Communications, 7: 13603, https://doi.org/10.1038/ncomms13603. The example reads
 only the outer ring, so the island in the file is not meshed, and it keeps one
 vertex out of 12 (`sampling_stride`).

 ---

 ## 5. Files (folder `examples/assembly/wave`)

 | File | Purpose |
 |------|---------|
 | `wave_2d_main.cpp` | Program entry point for the 2D simulation. It reads the configuration, creates the selected mesh, assembles the DG system, advances the solution with Leapfrog, computes errors and writes convergence results. It can also export the mesh, numerical solution, exact solution and pointwise error as VTK files. |
 | `wave_assembly.hpp` | Defines the class that assembles the DG discretization. It creates the finite-element space and degrees of freedom, builds the mass and SIPG matrices, handles boundary faces, projects the initial displacement and velocity, and supplies the forcing and error calculations used by the driver. |
 | `wave_physics.hpp` | Adapts a selected manufactured test case to the finite-element expressions used by the solver. It provides the exact displacement, exact velocity, forcing term, boundary data and boundary-condition type. |
 | `wave_test_cases.hpp` | Contains the complete list of manufactured test cases. For each case it defines $u_{\mathrm{ex}}$, $v_{\mathrm{ex}}$, $f$, the boundary-data function, the boundary type on each face, the spatial dimension and the wave speed. |
 | `wave_common.hpp` | Contains the configuration and command-line support shared by the wave programs. It defines `WaveConfig`, reads values from JSON, applies command-line overrides, locates the parameter file and prints the available options. |
 | `wave_2d_parameters.json` | Parameter file used by the 2D executable. It selects the test case, DG order, mesh and refinement levels, time step or CFL mode, final time, output directory and VTK export settings. The `*_comment` fields explain the meaning of these options. |
 | `benchmark_wave.py` | Runs a collection of simulations automatically. It combines the requested meshes, polynomial orders, refinement levels, test cases and time-stepping values, creates a JSON file for each run, executes runs in parallel, collects the results in a CSV file and creates convergence plots when the required Python packages are installed. |
 | `benchmark_wave_parameters.json` | Configuration file for `benchmark_wave.py`. It specifies which meshes, orders, refinement levels, test cases and CFL values to use, as well as the base parameter file, executable path, output directory and number of parallel jobs. |
 | `wave_readme.md` | Documentation for the complete wave example. It describes the equation, DG formulation, boundary conditions, manufactured solutions, available files, run commands, parameters, output files and benchmark script. |
 | `TODO_WAVE.txt` | Short list of pending work for the wave example, including documentation updates, moving the wave speed into the test-case data and investigating VTK output errors. |

 The directory may also contain generated or local-only directories:

 | Directory | Purpose |
 |-----------|---------|
 | `output/` | Output directory created by simulations and benchmarks. It contains convergence tables, run-specific configuration files, logs and VTK files. |
 | `__pycache__/` | Local Python bytecode cache created automatically when `benchmark_wave.py` is run. It is not an input to the wave solver. |

 ---

 ## 6. Running

 Run the executable from the `build` directory:

 ```bash
 cd build
 ./wave_2d_main
 ```

 The executable reads its parameters from the JSON configuration described in
 the next chapter.

 ---

 ## 7. Parameters (JSON)

 The file `wave_2d_parameters.json` contains the parameters used by
 `wave_2d_main`. The values in the JSON file are loaded first. Positional
 command-line arguments, when provided, override `order`, `n_lvls` and
 `mesh_kind` in that order.

 | Key | Type | Default (example) | Description |
 |-----|------|-------------------|-------------|
 | `test_number` | int | `12` | Manufactured solution selected from `wave_test_cases.hpp`. |
 | `order` | int | `3` | Polynomial order $p$ of the DG basis. |
 | `n_lvls` | int | `3` | Number of mesh levels used in the convergence study. |
 | `mesh_kind` | string | `tria` | Mesh type: `default` (use the test case mesh), `tria`, `quad`, `periodic`. |
 | `output_path` | string | `output/wave` | Directory where convergence tables and VTK files are written. |
 | `time_step` | double | `1e-3` | Time step used when `use_cfl` is `false`. |
 | `cfl_number` | double | `0.1` | CFL number used to compute the time step when `use_cfl` is `true`. |
 | `use_cfl` | bool | `false` | If `true`, compute the time step from `cfl_number`; otherwise use `time_step`. |
 | `final_time` | double | `0.5` | Final simulation time. |
 | `export_vtk` | bool | `true` | If `true`, export the mesh and solution data in VTK format. |
 | `export_intermediate_steps` | bool | `true` | If `true`, also export intermediate solution snapshots during the simulation. It requires `export_vtk` to be `true`. |
 | `only_final` | bool | `false` | If `true`, run only on the finest mesh and do not compute a convergence table. |

 A complete example is:

 ```json
 {
   "test_number": 12,
   "order": 3,
   "n_lvls": 3,
   "mesh_kind": "default",
   "output_path": "output/wave",
   "time_step": 1e-3,
   "cfl_number": 0.1,
   "use_cfl": false,
   "final_time": 0.5,
   "export_vtk": true,
   "export_intermediate_steps": true,
   "only_final": false
 }
 ```

 The positional command-line overrides are:

 ```text
 [order] [n_lvls] [mesh_kind]
 ```

 For example, `./wave_2d_main wave_2d_parameters.json 2 4 quad` uses order
 `2`, four mesh levels and quadrilateral meshes, while keeping the other JSON
 values unchanged.

 ---

 ## 8. Output

 The output directory is selected with `output_path` in the JSON file. The
 program creates it automatically when VTK export is enabled.

 ### 8.1 Convergence table

 When `only_final` is `false` and more than one mesh level is used, the driver
 writes:

 ```text
 output/wave/convergence_2d_p{order}_{mesh_kind}.csv
 ```

 The table contains the mesh size `h`, the matrix-based L2 error, the
 quadrature-based L2 error, the energy error and the corresponding convergence
 orders.

 ### 8.2 VTK files

 When `export_vtk` is `true`, the driver writes the mesh and solution data in
 VTK format. The mesh file is:

 ```text
 output/wave/wave_2d_p{order}_{mesh_kind}_{index}_mesh.vtu
 ```

 Solution snapshots use the following name:

 ```text
 output/wave/wave_2d_p{order}_{mesh_kind}_{index}_dt{dt}_step{step}.vtu
 ```

 Each solution file contains the numerical solution `u_h`, the exact solution
 `u_exact` and their pointwise difference `u_error`. A snapshot is written at
 the initial time and at the final time. If `export_intermediate_steps` is
 `true`, additional snapshots are written during the simulation.

 ### 8.3 Terminal output

 The program prints the selected parameters, the final time, the propagation
 speed, the mesh size, the L2 and energy errors, the time step and the CFL
 number. It also prints profiler information when the run finishes.

 ---

 ## 9. Benchmark

 The file `benchmark_wave.py` contains a python script that can be used to start runs with different combinations of parameters. In detail, it uses inputs from `benchmark_wave_parameters.json` to build .json files which will be used to start the solver on a specified case with given parameters. Multiruns are built using a cartesian product of the parameters, and therefore the solver is run with all possible combinations of them. Here is the list of keys in the `benchmark_wave_parameters.json` file:


 | Key | Type  | Description |
 |-----|-------|-------------|
 | `meshes` | list of str | List of meshes. Will probably be removed in later versions |
 | `orders` | list of int | List of orders used for the runs |
 | `time_steps` | list of double | List of time steps |
 | ` n_lvls ` | list of int | List of refinement levels. Notice that each run is execute with the `only_final` option, so this selects the only refinement for a specific run |
 | `test_numbers` | list of int | List of test cases from `wave_test_cases.hpp`. Notice that some test cases require a specific mesh, and therefore should not be mixed with the others
 | `cfl_numbers` | list of double | List of CFL numbers |
 | `output_path` | str | Directory for the output files.
 | `base_json` | str | Directory for the base json file that will be overwritten with new parameters. All values unspecified by the multirun will remain the same as the one in this .json file
 | `exe_path` | str | Path to the compiled `wave_2d_main` executable
 | `hide_output` | bool | If false, the python script will print on terminal the `stdout` produced by the solver. True by default
 | `max_parallel_jobs` | int | Number of parallel call to the solver. Each job will handle one run

 All paths are relative to the position of the `benchmark_wave.py` file. To run the python script simply use this command while in the `wave` dir 
 ```bash
python3 benchmark_wave.py
 ```   

### 9.1 Output
Each multirun will create a folder in the selected `output_path` whose name is a timestamp generated when the multirun is started. Inside that folder is possible to find:
- A `_config` folder containing the generated .json files
- A `results.csv` containing all relevant info about a completed run
- A `postrprocessing` folder containing .png files with plots from convergence analysis, if at least one was done    

### 9.2 Example of use
```json
    "meshes": ["periodic"],
    "orders": [1, 2, 3],
    "time_steps": [],
    "n_lvls": [1, 2, 3], 
    "test_numbers": [3, 4],
    "cfl_numbers": [0.1, 0.05, 0.025],
```
Starting a run with these parameters in `benchmark_wave_parameters.json` will launch a total of $3 \cdot 3 \cdot 2 \cdot 3 = 54$ runs whose parameters are a combination of all the listed ones. One major detail is that `cfl_numbers` and `time_step` can't be combined: that means a multirun containing both lists will create two sets of combinations, one using `use_cfl` as true and another with this parameter set to false. In our example, an empty list for `time_steps` means that no run will be started by manually setting the time step. If instead we suppose to insert three values in the time step list we would get double (not three times as many!) runs, to a total of 108

## 10. Help

From the `build` directory, run:

```bash
./wave_2d_main --help
```

The command does not start the simulation. It prints the command syntax, the
available positional arguments and the supported 2D mesh kinds:
`tria`, `quad`, `poly`, `periodic_x`, `periodic_y`, `periodic_xy` and
`periodic`.

 ---





