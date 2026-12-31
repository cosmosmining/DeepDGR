# Patches to external tools

`cu-gr-2_deepdgr.diff`: changes made to the CUGR2 fork https://github.com/wadmes/cu-gr-2 at commit
`f7ec42df5c9f63d41c9899b91b03d5b2131d193c` (what each hunk does: `EXTERNALS.md`, "The cu-gr-2 patch"). Apply with

    git -C "$CUGR2_DIR" checkout f7ec42df5c9f63d41c9899b91b03d5b2131d193c
    git -C "$CUGR2_DIR" apply patches/cu-gr-2_deepdgr.diff

or run `scripts/setup_cugr2.sh`. The patch contains context lines of CUGR 2.0 source code, which is distributed
under the CUGR 2.0 licence (CU-SD, "Copyright (c) 2023 by The Chinese University of Hong Kong"); that licence text
is reproduced at the end of `LICENSE` ("PORTIONS LICENSED AS FOLLOWS") and applies to those lines.
