#!/bin/bash
# stands in for ssh in the rehearsal: runs the last argument here, with /home/nvidia mapped to a local fake tree
c="${@: -1}"; eval "${c//\/home\/nvidia/\/f\/TanitAD-scratch\/bevtrial\/fake\/home\/nvidia}"
