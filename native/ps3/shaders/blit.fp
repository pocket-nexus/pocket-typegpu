!!FP2.0
# Fullscreen quad blit FP (RSX hardware bilinear upscale)
#var sampler2D uSrc : : texunit 0 : -1 : 1
TEX R0, f[TEX0], texture[0], 2D;
MOV o[COLR], R0;
END
