#!/bin/sh
# strict IEEE-754 build: no fused multiply-add, no fast-math
gcc -O2 -ffp-contract=off -shared -fPIC -o libchaos2.so chaos2.c -lm
