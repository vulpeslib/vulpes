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
FILENAMETMP="$1.back"
HEADERFILE="$1.head"

echo "// ------------------------------------------------------------------------------" >> ${HEADERFILE}
echo "//" >> ${HEADERFILE}
echo "// Copyright (C) 2024 - 2024 by the vulpes authors." >> ${HEADERFILE}
echo "// This file is part of vulpes." >> ${HEADERFILE}
echo "//" >> ${HEADERFILE}
echo "// vulpes is free software; you can redistribute it and/or modify" >> ${HEADERFILE}
echo "// it under the terms of the GNU Lesser General Public License as published by" >> ${HEADERFILE}
echo "// the Free Software Foundation, either version 3 of the License, or" >> ${HEADERFILE}
echo "// (at your option) any later version." >> ${HEADERFILE}
echo "//" >> ${HEADERFILE}
echo "// vulpes is distributed in the hope that it will be useful," >> ${HEADERFILE}
echo "// but WITHOUT ANY WARRANTY; without even the implied warranty of" >> ${HEADERFILE}
echo "// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU" >> ${HEADERFILE}
echo "// Lesser General Public License for more details." >> ${HEADERFILE}
echo "//" >> ${HEADERFILE}
echo "// You should have received a copy of the GNU Lesser General Public License" >> ${HEADERFILE}
echo "// along with vulpes.  If not, see <http://www.gnu.org/licenses/>." >> ${HEADERFILE}
echo "// ------------------------------------------------------------------------------" >> ${HEADERFILE}
echo "" >> ${HEADERFILE}

cat ${HEADERFILE} ${FILENAMEIN} > ${FILENAMETMP}
mv ${FILENAMETMP} ${FILENAMEIN}
rm ${HEADERFILE} 