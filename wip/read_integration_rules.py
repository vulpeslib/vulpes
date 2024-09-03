import copy
import os


def simplify():
    base = "/home/matteo/Downloads/1-s2.0-S0898122115001224-mmc1/expanded/tet/"
    filenames = [
        "2-3.txt",
        "4-6.txt",
        "5-7.txt",
        "6-12.txt",
        "7-15.txt",
        "8-16.txt",
        "9-19.txt",
    ]
    filenames = ["2-4.txt", "3-8.txt", "5-14.txt", "6-24.txt", "7-35.txt", "8-46.txt"]
    for filename in filenames:
        filename = base + filename
        with open(filename, "r") as file:
            data = file.readlines()

        data = [line.strip().split(" ") for line in data]
        data = [[elem for elem in line if elem != ""] for line in data]

        data_sorted = copy.deepcopy(data)
        for i in range(len(data_sorted)):
            line = data_sorted[i]
            pts = line[:-1]
            w = line[-1]
            pts.sort()
            data_sorted[i] = (i, tuple(pts), w)
        data_sorted.sort(key=lambda x: x[1:])

        data_compact = [[data_sorted[0][1:], 0]]
        for i in range(1, len(data_sorted)):
            if data_sorted[i][1:] == data_sorted[i - 1][1:]:
                data_compact[-1][1] += 1
            else:
                data_compact.append([data_sorted[i][1:], 0])

        print(len(data_compact), len(data_sorted))
        for line in data_compact:
            if line[1] == 2:
                assert line[0][0][0] == line[0][0][1] or line[0][0][2] == line[0][0][1]
            print(line)


TEMPLATE = """
QuadratureRule<{dtype:}, 2> RULE_WITHERDEN_VINCENT_{deg:}_{dtype_safe:} = {{
    {{
        {qpts:}
    }},
    {deg:},
}};
"""

if __name__ == "__main__":
    base = "/home/matteo/Downloads/1-s2.0-S0898122115001224-mmc1/expanded/tri/"
    ls = os.listdir(base)

    output = """#pragma once
#include "qrule.hpp"
"""

    for file in ls:
        filename = base + file
        deg = int(file.split("-")[0])
        with open(filename, "r") as fp:
            data = fp.readlines()

        data = [line.strip().split(" ") for line in data]
        data = [[elem for elem in line if elem != ""] for line in data]

        data_str_f64 = "\n".join(
            ["{{" + ",".join(line[:-1]) + "}, " + line[-1] + "}," for line in data]
        )

        rule = TEMPLATE.format(dtype="double", deg=deg, dtype_safe="F64", qpts=data_str_f64)
        output += "\n" + rule + "\n"

        data_str_char = "\n".join(
            ['{{"' + '","'.join(line[:-1]) + '"}, "' + line[-1] + '"},' for line in data]
        )

        rule = TEMPLATE.format(dtype="const char *", deg=deg, dtype_safe="CHAR", qpts=data_str_char)
        output += "\n" + rule + "\n"

    with open("WITHERDEN_VINCENT.hpp", "w") as fp:
        fp.write(output)
