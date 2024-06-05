#!/bin/bash
## ---------------------------------------------------------------------
## Copyright (C) 2024 - 2024 by the vulpes authors.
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

FINDCOPYRIGHT[0]=$(grep -c "// This file is part of vulpes." $FILENAMEIN)
FINDCOPYRIGHT[1]=$(grep -c "//" $FILENAMEIN)
FINDCOPYRIGHT[2]=$(grep -c "// vulpes is free software; you can redistribute it and/or modify" $FILENAMEIN)
FINDCOPYRIGHT[3]=$(grep -c "// it under the terms of the GNU Lesser General Public License as published by" $FILENAMEIN)
FINDCOPYRIGHT[4]=$(grep -c "// the Free Software Foundation, either version 3 of the License, or" $FILENAMEIN)
FINDCOPYRIGHT[5]=$(grep -c "// (at your option) any later version." $FILENAMEIN)
FINDCOPYRIGHT[6]=$(grep -c "//" $FILENAMEIN)
FINDCOPYRIGHT[7]=$(grep -c "// vulpes is distributed in the hope that it will be useful," $FILENAMEIN)
FINDCOPYRIGHT[8]=$(grep -c "// but WITHOUT ANY WARRANTY; without even the implied warranty of" $FILENAMEIN)
FINDCOPYRIGHT[9]=$(grep -c "// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU" $FILENAMEIN)
FINDCOPYRIGHT[10]=$(grep -c "// Lesser General Public License for more details." $FILENAMEIN)
FINDCOPYRIGHT[11]=$(grep -c "//" $FILENAMEIN)
FINDCOPYRIGHT[12]=$(grep -c "// You should have received a copy of the GNU Lesser General Public License" $FILENAMEIN)
FINDCOPYRIGHT[13]=$(grep -c "// along with vulpes.  If not, see <http://www.gnu.org/licenses/>." $FILENAMEIN)

COPYRIGHTFOUND="1"
for i in {0..13} 
do
	if [[ "${FINDCOPYRIGHT[$i]}"  -eq 0 ]]; then
		COPYRIGHTFOUND="0"
		break
	fi
done

