import math


def get_ij(n):
    # maybe it is worth to use a float32 (max safe int should be 16777215, ok for all reasonable polynomials degrees)
    s = (math.sqrt(1 + 8 * n) - 1) / 2
    # packing in avx2: https://stackoverflow.com/q/41144668
    s = int(
        math.trunc(s)
    )  # can be done with 1 assembly instruction https://www.felixcloutier.com/x86/cvttsd2si
    ss = s * (s + 1) // 2
    
    # is this really needed? moreover, can be done branchless and packed in avx2
    # ss1 = (s + 1) * (s + 2) // 2
    # if ss1 <= n:
    #     ss = ss1
    #     s += 1
    assert s * (s + 1) // 2 <= n
    assert n < (s + 1) * (s + 2) // 2
    k = n - ss
    i = s - k
    j = k
    return i, j


def sqrt(x):
    return math.sqrt(x)


def get_ijk(n):
    # maybe few newton iterations are cheaper than this monster
    # or use some kind of polynomial approximation of the terms
    pyramid_lvl_f = (
        (sqrt(3) * sqrt(243 * n**2 - 1) + 27 * n) ** (1 / 3) / 3 ** (2 / 3)
        + 1 / (3 ** (1 / 3) * (sqrt(3) * sqrt(243 * n**2 - 1) + 27 * n) ** (1 / 3))
        - 1
        + 2.7e-15
    )
    pyramid_lvl = int(math.trunc(pyramid_lvl_f))

    pyramid_lvl2 = (
        6**(1/3) * n**(1/3)
        - 1
    )
    # pl(pl + 1)(pl + 2)/6 = n (pl == pyramid_lvl)
    # f(x) = x/3 + x^2/2 + x^3/6 - n
    # f'(x) = 1/3 + x + x^2/2
    # f''(x) = x + 1 
    # x1 = x0 - f(x0) / f'(x0) = (6 * n + (2 * x + 3) * x * x)/(3 * x * (x + 2) + 2)
    #                          = x - (x * (x + 1) * (x + 2) - n) / (x * (0.5 * x + 1) + 0.3...)
    # x1 = x0 - 2f(x0)f'(x0)/(2(f'(x0))^2 - f(x0)f''(x0))
    x = pyramid_lvl2
    pyramid_lvl2 = (6 * n + (2 * x + 3) * x * x)/(3 * x * (x + 2) + 2)
    pyramid_lvl2 = int(math.trunc(pyramid_lvl2))

    if pyramid_lvl2 != pyramid_lvl:
        print("WARNING: ", pyramid_lvl, pyramid_lvl2)

    print(pyramid_lvl_f, pyramid_lvl, n)
    assert pyramid_lvl * (pyramid_lvl + 1) * (pyramid_lvl + 2) // 6 <= n
    assert n < (pyramid_lvl + 1) * (pyramid_lvl + 2) * (pyramid_lvl + 3) // 6

    lvl_id = n - pyramid_lvl * (pyramid_lvl + 1) * (pyramid_lvl + 2) // 6

    tria_lvl = (math.sqrt(1 + 8 * lvl_id) - 1) / 2
    tria_lvl = int(math.trunc(tria_lvl))
    k = lvl_id - tria_lvl * (tria_lvl + 1) // 2
    i = tria_lvl - k
    j = k

    return pyramid_lvl, lvl_id, tria_lvl, pyramid_lvl - i - j, i, j


for n in range(1, 100):
    # print(n, get_ij(n))
    print(n, get_ijk(n))
