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

if [[ -z "${VULPESDEVELOPERNAME}" ]]; then
  echo "You have to define the enviroment variable VULPESDEVELOPERNAME to use the script putCopyRightHeaders.sh"
  exit;
else
  NAME="${VULPESDEVELOPERNAME}"
fi

if [[ -z "${VULPESDEVELOPERSURNAME}" ]]; then
  echo "You have to define the enviroment variable VULPESDEVELOPERSURNAME to use the script putCopyRightHeaders.sh"
  exit;
else
  SURNAME="${VULPESDEVELOPERSURNAME}"
fi

if [[ -z "${VULPESDEVELOPEREMAIL}" ]]; then
  echo "You have to define the enviroment variable VULPESDEVELOPEREMAIL to use the script putCopyRightHeaders.sh"
  exit;
else
  MAIL="${VULPESDEVELOPEREMAIL}"
fi


FINDAUTHOR[0]=$(grep -c "${NAME}" $FILENAMEIN)
FINDAUTHOR[1]=$(grep -c "${SURNAME}" $FILENAMEIN)
FINDAUTHOR[2]=$(grep -c "${MAIL}" $FILENAMEIN)

AUTHORFOUND="1"
for i in {0..2} 
do
	if [[ "${FINDAUTHOR[$i]}"  -eq 0 ]]; then
		AUTHORFOUND="0"
		break
	fi
done

