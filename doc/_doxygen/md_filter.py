#!/usr/bin/env python3

## ----------------------------------------------------------------------
##
## Copyright (C) 2024 - 2026 by the Vulpes authors.
## This file is part of Vulpes.
##
## Vulpes is free software; you can redistribute it and/or modify
## it under the terms of the GNU General Public License as published by
## the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## Vulpes is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
## General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
##
## ----------------------------------------------------------------------

# Doxygen input filter for Markdown files.
#
# Converts GitHub/VS Code math syntax into Doxygen formulas, so that the
# same .md file renders correctly both in the editor preview and in Doxygen:
#   ```math ... ```  ->  \f[ ... \f]
#   $$ ... $$        ->  \f[ ... \f]
#   $...$            ->  \f$...\f$
# Headings targeted by in-page links such as [text](#some-heading) get an
# explicit Doxygen label {#some-heading}, since Doxygen does not generate
# GitHub-style anchors.
# Every page title gets a label derived from its path relative to doc/
# (e.g. tutorials/02_Laplacian_Assembly.md -> tutorials_02_Laplacian_Assembly,
# developers-guide/profiling/index.md -> developers_guide_profiling).
# In index.md files, list items linking to other pages, such as
# "- [Title](page.md)", become "\subpage" entries, which nest the linked
# pages under the index in the navigation tree. Other links to pages, such as
# [text](../other/page.md), are redirected to the page instead of the file.
# A line such as
#   <!-- include ../README.md#get-started -->
# is replaced by the content of the given file (path relative to the page),
# starting from the heading whose GitHub-style anchor is given after '#' (or
# from the beginning if no anchor is given) up to the end of the file. This
# lets doc/mainpage.md share sections with README.md. In the included text,
# relative links (e.g. [LICENSE](LICENSE)) are redirected to the file on
# GitHub; relative image paths are kept as they are, so the images must be
# copied next to the generated pages (see run_doxygen.sh).
# In mainpage.md, section headings (## ...) become HTML headings (<h2>...</h2>):
# Doxygen would otherwise list them in the navigation tree, nested under the
# first top-level page instead of under the main page.
# Code blocks and inline code spans are left untouched. The number of lines
# is preserved, so Doxygen warnings still point to the right line (except for
# lines coming from an included file).
#
# usage: md_filter.py <file.md>

import re
import sys
from pathlib import Path

DOC_DIR = Path(__file__).resolve().parent.parent

FENCE = re.compile(r"^\s*(`{3,}|~{3,})\s*(\w*)")
CODE_SPAN = re.compile(r"(`+).*?\1")
INLINE_MATH = re.compile(r"(?<![\\$])\$(?!\$)(.+?)(?<![\\$])\$(?!\$)")
DISPLAY_INLINE = re.compile(r"\$\$(.+?)\$\$")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
PAGE_LINK = re.compile(r"\]\(#([\w-]+)\)")
MD_LINK = re.compile(r"\]\(([^)#\s]+\.md)\)")
SUBPAGE_ITEM = re.compile(r"^(\s*[-*]\s+)\[([^\]]+)\]\(([^)#]+\.md)\)\s*$")
INCLUDE = re.compile(r"^\s*<!--\s*include\s+([^\s#]+)(?:#([\w-]+))?\s*-->\s*$")
RELATIVE_LINK = re.compile(r"(?<!!)\[([^\]]*)\]\((?![a-z]+:|#|@ref)([^)\s]+)\)")
GITHUB_BLOB = "https://github.com/vulpeslib/vulpes/blob/main/"
REPO_DIR = DOC_DIR.parent


def page_label(path):
    try:
        rel = path.resolve().relative_to(DOC_DIR).with_suffix("")
    except ValueError:
        return None
    if rel.name == "index":
        rel = rel.parent
    return re.sub(r"\W", "_", rel.as_posix())


def github_slug(title):
    slug = re.sub(r"[^\w\- ]", "", title.lower())
    return slug.replace(" ", "-")


def add_label(line, targets, title_label):
    m = HEADING.match(line)
    if not m or "{#" in line:
        return line
    if m.group(1) == "#" and title_label:
        label = title_label
    else:
        label = github_slug(m.group(2))
        if label not in targets:
            return line
    return f"{m.group(1)} {m.group(2)} {{#{label}}}\n"


def to_subpage(line, page):
    m = SUBPAGE_ITEM.match(line)
    if not m:
        return line
    label = page_label(page.parent / m.group(3))
    if label is None:
        return line
    return f'{m.group(1)}\\subpage {label} "{m.group(2)}"\n'



def convert_inline(line, page):
    out, pos = [], 0
    for m in CODE_SPAN.finditer(line):
        out.append(convert_text(line[pos:m.start()], page))
        out.append(m.group(0))
        pos = m.end()
    out.append(convert_text(line[pos:], page))
    return "".join(out)


def link_to_page(m, page):
    label = page_label(page.parent / m.group(1))
    return f"](@ref {label})" if label else m.group(0)


def convert_text(text, page):
    text = MD_LINK.sub(lambda m: link_to_page(m, page), text)
    text = DISPLAY_INLINE.sub(lambda m: r"\f[" + m.group(1) + r"\f]", text)
    return INLINE_MATH.sub(lambda m: r"\f$" + m.group(1) + r"\f$", text)


def include_lines(page, target, anchor):
    src = (page.parent / target).resolve()
    with open(src, encoding="utf-8") as f:
        lines = f.readlines()
    if anchor:
        starts = [i for i, line in enumerate(lines)
                  if (m := HEADING.match(line))
                  and github_slug(m.group(2)) == anchor]
        if not starts:
            sys.exit(f"md_filter.py: heading #{anchor} not found in {src}")
        lines = lines[starts[0]:]

    def to_github(m):
        path = (src.parent / m.group(2)).resolve()
        try:
            rel = path.relative_to(REPO_DIR).as_posix()
        except ValueError:
            return m.group(0)
        return f"[{m.group(1)}]({GITHUB_BLOB}{rel})"

    return [RELATIVE_LINK.sub(to_github, line) for line in lines]


def expand_includes(lines, page):
    out = []
    for line in lines:
        m = INCLUDE.match(line)
        if m:
            out.extend(include_lines(page, m.group(1), m.group(2)))
        else:
            out.append(line)
    return out


def html_heading(line):
    m = HEADING.match(line)
    if not m or len(m.group(1)) == 1:
        return line
    n = len(m.group(1))
    return f"<h{n}>{m.group(2)}</h{n}>\n"


def main(path):
    page = Path(path)
    is_mainpage = page.name == "mainpage.md"
    title_label = page_label(page)
    is_index = page.name == "index.md"
    fence = None      # closing marker of the current code block
    math_fence = False
    in_display = False

    with open(path, encoding="utf-8") as f:
        lines = expand_includes(f.readlines(), page)
    targets = set(PAGE_LINK.findall("".join(lines)))

    for line in lines:
        stripped = line.strip()

        if fence is not None:
            if stripped.startswith(fence) and stripped.strip(fence[0]) == "":
                line = "\\f]\n" if math_fence else line
                fence, math_fence = None, False
            sys.stdout.write(line)
            continue

        m = FENCE.match(line)
        if m and not in_display:
            fence = m.group(1)
            math_fence = m.group(2) == "math"
            sys.stdout.write("\\f[\n" if math_fence else line)
            continue

        if stripped == "$$":
            sys.stdout.write("\\f]\n" if in_display else "\\f[\n")
            in_display = not in_display
            continue

        if in_display:
            sys.stdout.write(line)
            continue

        if is_mainpage:
            line = html_heading(line)
        elif line.startswith("# ") and title_label:
            line = add_label(line, targets, title_label)
            title_label = None
        else:
            line = add_label(line, targets, None)
        if is_index:
            line = to_subpage(line, page)
        sys.stdout.write(convert_inline(line, page))


if __name__ == "__main__":
    main(sys.argv[1])
