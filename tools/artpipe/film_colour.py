"""Keep the colours of a film the same when it is written and read again.

An MP4 without tags leaves the player to guess the matrix from the size of the picture: read as HD, greens come out four
levels too dark. ffmpeg's quick conversion to RGB takes another level or two of green at every pass through a chain."""

ACCURATE = "accurate_rnd+full_chroma_int+full_chroma_inp+bicubic"
# Output options for a command that turns film frames into pictures.
READ = ("-sws_flags", ACCURATE)
# End of the -vf chain of a command that encodes RGB pictures.
WRITE = (f"scale=out_color_matrix=bt709:out_range=tv:flags={ACCURATE},format=yuv420p,"
         "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv")
