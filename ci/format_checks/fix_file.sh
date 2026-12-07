#!/bin/bash
## ---------------------------------------------------------------------
## Copyright (C) 2024 - 2026 by the Vulpes authors.
##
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
## along with Vulpes.  If not, see <http://www.gnu.org/licenses/>.
## ---------------------------------------------------------------------

## Author: Franco Dassi <franco.dassi@unimib.it>
## Author: Matteo Caldana <matteo.caldana@polimi.it>

# at most, on which line the sentence "Copyright (C)" may appear
COPYRIGHT_LINE_LIMIT=5

# take as input the file to be fixed and the commit to be used as reference
filenamein="$1"

if [ -z "$2" ]; then
    reference_commit="HEAD"
else
    reference_commit="$2"
fi

###############################################################################

basedir=$(git rev-parse --show-toplevel)

echo "Format and update copyright and authorship of file $filenamein with respect to commit $reference_commit"

# 1. format file depending on extension
$basedir/ci/format_checks/fix_file_indentation.sh $filenamein
#    find diff status
diff=$(git diff $reference_commit -- $filenamein)

# 2. check if copyright header, if not present add and issue warning
#                               if present check if it is has changes, if yes update year
copyright=$(head -n $COPYRIGHT_LINE_LIMIT $filenamein | grep "Copyright (C) 2024")
if [ -z "$copyright" ]; then
    echo "    WARNING: copyright not found!"
    $basedir/ci/format_checks/put_copyright_header.sh $filenamein
else
    if [ ! -z "$diff" ]; then
        correct_copyright_year="Copyright (C) 2024 - $(date +%Y)"
        correct_copyright_year_present=$(head -n $COPYRIGHT_LINE_LIMIT $filenamein | grep "$correct_copyright_year")
        if [ -z "$correct_copyright_year_present" ]; then
            echo "    Updating copyright year"
            sed -i "0,/Copyright (C) 2024 - [0-9]\{4\}/s//$correct_copyright_year/" $filenamein
        fi
    fi
fi

# 3. check if author, if not present add current user and issue warning
#                     if present check if it is has changes, if yes add also current user
authors=$(head -n 40 $filenamein | grep -P "^[/#]+ Author: [\w ]+ <[^@]+@[^@]+\.[^@]+>$")

end_of_copyright_match="-{65}"
end_of_copyright=$(grep -nE -- "$end_of_copyright_match" $filenamein | sed -n '2 p')
line_num=$(echo "$end_of_copyright" | grep -oE "^[0-9]+")
line_num_1=$((line_num + 1))
comment_char=$(echo "$end_of_copyright" | grep -oE "[/#]+")
this_author="$comment_char Author: $VULPESDEVELOPERNAME <$VULPESDEVELOPEREMAIL>"

if [ -z "$authors" ]; then
    echo "    WARNING: author not found!"
    echo "AUTHOR ${this_author}"
    echo "FILENAME ${filenamein}"
    cat ${filenamein}
    {
        head -n "$line_num" $filenamein
        printf "\n$this_author\n\n"
        tail -n+"$line_num_1" $filenamein
    } >$filenamein.tmp
    mv $filenamein.tmp $filenamein
else
    if [ ! -z "$diff" ]; then
        line_num_1=$((line_num_1 + $(echo "$authors" | wc -l) + 1))
        authors_new=$(printf "$authors\n$this_author\n" | sort | uniq)
        if [ "$authors" != "$authors_new" ]; then
            echo "    Adding author"
            {
                head -n "$line_num" $filenamein
                printf "\n$authors_new\n"
                tail -n+"$line_num_1" $filenamein
            } >$filenamein.tmp
            mv $filenamein.tmp $filenamein
        fi
    fi
fi

# 4. check the presence of CRLF, Tab and non-ASCII characters
if grep -q $'\r' "$filenamein"; then
    echo "    ERROR: The file has CRLF characters. LF is required, manual intervention needed."
    exit 1
fi

if grep -q $'\t' "$filenamein"; then
    echo "    ERROR: The file has Tab characters. Space is required, manual intervention needed."
    exit 1
fi

if grep -nP '[^\x00-\x7F]' "$filenamein"; then
    echo "    ERROR: The file has non-ASCII characters. Manual intervention needed."
    exit 1
fi
