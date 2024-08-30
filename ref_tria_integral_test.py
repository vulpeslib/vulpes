from scipy import integrate
from fractions import Fraction


def fact(n):
    if n <= 1:
        return 1
    return n * fact(n - 1)


def err(a, b):
    return 2 * abs(a - b) / (abs(a) + abs(b))


N = 9
I1ex_tab = [[0 for _ in range(N)] for _ in range(N)]
I1ex_tab[0][0] = Fraction(2, 1)
for i in range(N):
    for j in range(N):
        f = lambda y, x: x**i * y**j
        I1, I1err = integrate.dblquad(f, -1, 1, -1, lambda x: - x)
        I0, I0err = integrate.dblquad(f, 0, 1, 0, lambda x: 1 - x)

        if not (i == 0 and j == 0):
            Ij = I1ex_tab[i][j - 1] if j > 0 else 0
            Ii = I1ex_tab[i - 1][j] if i > 0 else 0
            Ibdr = (1 - 2 * (j % 2)) * (
                Fraction(1, i + 1) + Fraction(1 - 2 * (i % 2), i + 1)
            )
            I1ex_tab[i][j] = Fraction(1, i + j + 2) * (2 * Ibdr - i * Ii + j * Ij)

        I0ex = fact(i) * fact(j + 1) / (fact(i + j + 2) * (j + 1))
        I1ex = I1ex_tab[i][j].numerator / I1ex_tab[i][j].denominator
        print(
            f"{i} {j} || {I1:+.4e} {I1ex:+.4e} {err(I1, I1ex):+.4e} || {I0:+.4e} {I0ex:+.4e} {err(I0, I0ex):+.4e}"
        )
