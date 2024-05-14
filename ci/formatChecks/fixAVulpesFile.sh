#!/bin/bash
## ---------------------------------------------------------------------
## Copyright (C) 2019 - 2024 by the vulpes authors.
##
## This file is part of vulpes.
##
## vulpes is free software; you can redistribute it and/or modify
## it under the terms of the GNU Lesser General Public License as published by
## the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## vulpes is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
## Lesser General Public License for more details.
##
## You should have received a copy of the GNU Lesser General Public License
## along with vulpes.  If not, see <http://www.gnu.org/licenses/>.
## ---------------------------------------------------------------------

# Author: Franco Dassi <franco.dassi@unimib.it>

FILENAMEIN="$1"

echo "Fixing the code alignement of the file $FILENAMEIN"
source fixOneFileIndentation.sh $FILENAMEIN

source checkCopyrightHeader.sh $FILENAMEIN
if [[ "$COPYRIGHTFOUND" -eq 0 ]]; then
	echo "Fixing the copyright header of the file $FILENAMEIN"
	./putCopyrightHeader.sh $FILENAMEIN
else
	echo "Found the header in the file $FILENAMEIN"
fi

source checkAuthor.sh $FILENAMEIN
if [[ "$AUTHORFOUND" -eq 0 ]]; then
	echo "Put the author of the file $FILENAMEIN"
	./putAuthor.sh $FILENAMEIN
else
	echo "The author ${SURNAME}, $NAME with the email $MAIL, was already in the file"
fi

 