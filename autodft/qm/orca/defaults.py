"""Default ORCA input headers for common calculation types.

Also holds the wB97X-D3/def2-SVP, QZVPD and GFN2-xTB alternates and the
``SEED_HEADERS`` rows a fresh database is seeded with.
"""

# Selects g-xTB in a "! XTB" job (the patched xtb of the -gxtb ORCA builds).
GXTB_BLOCK = (
    "%xtb\n"
    '  XTBInputString "--gxtb"\n'
    "end\n"
)

# Method only: grid, convergence, RI, solvation, cores and memory are Advanced settings.
# Conformer search at g-xTB through ORCA's GOAT driver: the bare "!GOAT XTB"
# tag plus ``%xtb XTBInputString "--gxtb" end``.
DEFAULT_HEADER_CONFSEARCH = (
    "!GOAT XTB\n"
    + GXTB_BLOCK
    + "%GOAT\n"
    "MAXEN 10.0\n"
    "ENDIFF 0.2\n"
    "RMSD 0.15\n"
    "FREEZECISTRANS TRUE\n"
    "CONFDEGEN AUTO\n"
    "END\n"
)

# Composite: its own basis (def2-mTZVPP), RI-J auxiliary basis, D4 and gCP.
R2SCAN3C_HEADER = "!r2SCAN-3c\n"

DEFAULT_HEADER_OPTIMIZATION = R2SCAN3C_HEADER

# The optimisation default before r2SCAN-3c, kept as an alternate.
WB97XD3_SVP_HEADER = "!wB97X-D3 def2-SVP\n"

DEFAULT_HEADER_SINGLEPOINT = "!wB97X-D3 def2-TZVP\n"


# The larger basis, kept as the alternate singlepoint row.
QZVPD_HEADER_SINGLEPOINT = "!wB97X-D3 def2-QZVPD\n"


# The same conformer search at GFN2-xTB, kept as the alternate.
GFN2_HEADER_CONFSEARCH = (
    "!GOAT XTB2\n"
    "%GOAT\n"
    "MAXEN 10.0\n"
    "ENDIFF 0.2\n"
    "RMSD 0.15\n"
    "FREEZECISTRANS TRUE\n"
    "CONFDEGEN AUTO\n"
    "END\n"
)

# Headers seeded into a fresh ``computation_headers`` table; init_db() adds
# any missing ones to an existing table. Each entry is shown in
# the dashboard's Headers manager and the kind-filtered submission
# dropdowns.
SEED_HEADERS = [
    {
        "kind": "confsearch",
        "description": "GOAT GFN2-xTB conformer ensemble",
        "header_text": GFN2_HEADER_CONFSEARCH,
    },
    {
        "kind": "confsearch",
        "description": "GOAT g-xTB conformer ensemble",
        "header_text": DEFAULT_HEADER_CONFSEARCH,
    },
    {
        "kind": "singlepoint",
        "description": "wB97X-D3 / def2-QZVPD",
        "header_text": QZVPD_HEADER_SINGLEPOINT,
    },
    {
        "kind": "optimization",
        "description": "wB97X-D3 / def2-SVP",
        "header_text": WB97XD3_SVP_HEADER,
    },
    {
        "kind": "optimization",
        "description": "wB97X-D3 / def2-TZVP",
        "header_text": DEFAULT_HEADER_SINGLEPOINT,
    },
    {
        "kind": "singlepoint",
        "description": "wB97X-D3 / def2-TZVP",
        "header_text": DEFAULT_HEADER_SINGLEPOINT,
    },
    {
        "kind": "optimization",
        "description": "r2SCAN-3c",
        "header_text": R2SCAN3C_HEADER,
    },
]
